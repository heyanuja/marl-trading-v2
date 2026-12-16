// Browser inference for the exported actors. See tests/test_browser_engine.py
// for numerical comparisons against the PyTorch policy and NumPy market.
const Engine = (() => {
  "use strict";
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const times = (n, fn) => Array.from({length: n}, (_, i) => fn(i));
  const clip = x => Math.max(-1, Math.min(1, x));
  const ratio = (available, wanted) => wanted > available ? available / wanted : 1;
  const f32 = Math.fround;

  function linear(layer, x, tanh = true) {
    const [weights, bias] = layer;
    return weights.map((row, i) => {
      let z = bias[i];
      for (let j = 0; j < x.length; j++) z += row[j] * x[j];
      return f32(tanh ? Math.tanh(z) : z);
    });
  }

  function act(model, obs) {
    const encoded = obs.map(x => linear(model.encode, x));
    const context = encoded[0].map((_, i) => f32(sum(encoded.map(row => row[i])) / obs.length));
    return encoded.map((x, j) => {
      const h = linear(model.actor, x.concat(context));
      const adjustment = linear(model.out, h, false)[0];
      return f32(Math.tanh(f32(adjustment + model.prior * obs[j][14])));
    });
  }

  function simulate(tape, models, cfg) {
    const {prices, depth} = tape;
    const n = prices[0].length, steps = prices.length - 1;
    const start = cfg.initial_wealth, sleeve = start / (n + 1);
    const zeros = () => times(n, () => 0);
    const empty = () => ({
      cash: sleeve, units: prices[0].map(p => sleeve / p), nav: start, peak: start,
      dd: 0, maxDD: 0, cost: 0, turnover: 0, filled: 0, wanted: 0,
      buyUsage: zeros(), sellUsage: zeros(), lastFill: zeros(), trades: [],
    });
    const history = [{t: 0, prices: prices[0], accounts: times(6, empty)}];
    const fast = zeros(), slow = zeros(), cov = zeros(), last = zeros();
    const variance = times(n, () => 1), lag = times(n, () => 1);
    const fixed = cfg.fee_bps + cfg.half_spread_bps;
    const reserve = 1 + (fixed + cfg.impact_bps) / 10000;

    for (let t = 0; t < steps; t++) {
      const before = history[t].accounts;
      const p = prices[t], next = prices[t + 1];
      const capacity = depth[t].map(x => x * start * cfg.depth);
      const beta = clip(sum(cov) / (sum(lag) + 0.1 * n));
      const forecast = last.map(x => f32(x * beta));
      const actions = models.map((model, i) => {
        const a = before[i];
        return act(model, p.map((price, j) => [
          a.units[j] * price / a.nav, a.cash / a.nav, last[j], fast[j], slow[j],
          Math.sqrt(variance[j]), cov[j] / (variance[j] + 0.2), capacity[j] / start,
          a.buyUsage[j], a.sellUsage[j], a.lastFill[j], fixed / 10, cfg.impact_bps / 20,
          1 - t / steps, forecast[j],
        ].map(f32)));
      });
      const signal = fast.map(x => f32(Math.tanh(f32(x))));
      actions.push(signal, signal.map(x => -x), forecast.map(x => f32(Math.tanh(2 * x))), zeros());

      function fill(requests) {
        const total = p.map((_, j) => sum(requests.map(row => row[j])));
        return requests.map(row => row.map((request, j) => {
          const volume = cfg.shared ? total[j] : request;
          const usage = Math.min(volume / capacity[j], 1);
          const amount = request * ratio(capacity[j], volume);
          const cost = amount * (fixed + cfg.impact_bps * usage) / 10000;
          return {amount, cost, usage, request};
        }));
      }

      const budget = before.map(a => a.nav * cfg.max_order);
      const asks = actions.map((row, i) => row.map((x, j) =>
        Math.min(Math.max(0, -x * budget[i]), before[i].units[j] * p[j])));
      const sold = fill(asks);
      const balance = before.map((a, i) => a.cash + sum(sold[i].map(f => f.amount - f.cost)));
      const bids = actions.map((row, i) => {
        const requested = row.map(x => Math.max(0, x * budget[i]));
        const scale = ratio(balance[i], sum(requested) * reserve);
        return requested.map(x => x * scale);
      });
      const bought = fill(bids);

      const accounts = before.map((a, i) => {
        const cash = Math.max(0, balance[i] - sum(bought[i].map(f => f.amount + f.cost)));
        const trades = p.map((price, j) => {
          const buy = bought[i][j], sell = sold[i][j];
          const amount = buy.amount - sell.amount, cost = buy.cost + sell.cost;
          const requested = buy.request - sell.request;
          return {j, price, amount, cost, requested, action: actions[i][j], forecast: forecast[j]};
        });
        const units = p.map((price, j) =>
          Math.max(0, a.units[j] * price - sold[i][j].amount + bought[i][j].amount) / price);
        const nav = cash + sum(next.map((price, j) => units[j] * price));
        const peak = Math.max(nav, a.peak), dd = 1 - nav / peak;
        const volume = sum(trades.map(f => Math.abs(f.amount)));
        return {
          cash, units, nav, peak, dd, maxDD: Math.max(dd, a.maxDD), trades,
          cost: a.cost + sum(trades.map(f => f.cost)),
          turnover: a.turnover + volume / a.nav, filled: a.filled + volume,
          wanted: a.wanted + sum(trades.map(f => Math.abs(f.requested))),
          lastFill: trades.map(f => f.amount / budget[i]),
          buyUsage: bought[i].map(f => f.usage), sellUsage: sold[i].map(f => f.usage),
        };
      });
      history.push({t: t + 1, prices: next, accounts, capacity});
      p.forEach((price, j) => {
        const move = 100 * Math.log(next[j] / price);
        lag[j] = 0.9 * lag[j] + 0.1 * last[j] ** 2;
        cov[j] = 0.9 * cov[j] + 0.1 * move * last[j];
        variance[j] = 0.9 * variance[j] + 0.1 * move ** 2;
        fast[j] = 0.55 * fast[j] + 0.45 * move;
        slow[j] = 0.9 * slow[j] + 0.1 * move;
        last[j] = move;
      });
    }
    return history;
  }

  // Apply a permanent change to mid-prices after an unexpected one-step shock.
  // Quoted depth contracts only after that move has been observed.
  function stress(tape, at, size) {
    if (!size) return tape;
    return {
      prices: tape.prices.map((row, t) => t < at ? row : row.map(p => p * (1 - size))),
      depth: tape.depth.map((row, t) => t < at || t >= at + 8 ? row : row.map(d => d * 0.25)),
    };
  }
  return {simulate, stress};
})();
if (typeof module !== "undefined") module.exports = Engine;
