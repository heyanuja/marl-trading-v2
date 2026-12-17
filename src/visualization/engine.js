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
      return f32(Math.tanh(f32(adjustment + model.prior * obs[j].at(model.priorIndex ?? 14))));
    });
  }

  const phi = [-0.45, 0, 0.45];
  const transition = [[.955,.020,.025], [.008,.984,.008], [.025,.020,.955]];
  const expected = (prob, values) => sum(prob.map((p, i) => p * values[i]));
  const delayedPhi = phi.map((p, i) => p * expected(transition[i], phi));
  const projections = [phi, delayedPhi];
  for (let k = 2; k <= 4; k++) {
    projections.push(phi.map((p,i) => p * expected(transition[i], projections[k-1])));
  }
  function horizonForecast(beliefs, delay, remaining) {
    const coefficients = projections.slice(delay, Math.min(remaining, delay+4));
    return expected(beliefs, phi.map((_,i) => sum(coefficients.map(c => c[i]))));
  }
  const gate = (action, band) => Math.sign(action) * Math.min(1, Math.max(0, Math.abs(action) - band) / (1 - band));

  function updateBeliefs(prior, prev, move, variance) {
    const robust = (x, j) => Math.max(-3, Math.min(3, x / Math.sqrt(variance[j])));
    const x = prev.map(robust), y = move.map(robust);
    const common = sum(x) / (3 + x.length);
    const precision = x.map(v => (v - common) / .75);
    const cross = expected(precision, y), energy = expected(precision, x);
    const logits = phi.map((p, i) => Math.log(prior[i]) + p * cross - 0.5 * p ** 2 * energy);
    const mass = logits.map(x => Math.exp(x - Math.max(...logits)));
    return phi.map((_, j) => sum(mass.map((v, i) => v * transition[i][j])) / sum(mass));
  }

  // Orders are in dollars at the current mid. All accounts clear simultaneously.
  function auction(before, p, capacity, actions, cfg, crossing) {
    const fixed = cfg.fee_bps + cfg.half_spread_bps;
    const cap = (fixed + cfg.impact_bps) / 10000;
    const totals = rows => p.map((_, j) => sum(rows.map(row => row[j])));
    const budget = before.map(a => a.nav * cfg.max_order);
    const asks = actions.map((row, i) => row.map((x, j) =>
      Math.min(Math.max(0, -x * budget[i]), before[i].units[j] * p[j])));
    const supply = totals(asks);
    function fill(requests, total, matched) {
      return requests.map(row => row.map((request, j) => {
        const crossed = total[j] > 0 ? request * (matched[j] / total[j]) : 0;
        const outside = request - crossed;
        const volume = cfg.shared ? total[j] - matched[j] : outside;
        const usage = Math.min(volume / capacity[j], 1);
        const amount = outside * ratio(capacity[j], volume);
        const cost = (amount * (fixed + cfg.impact_bps * usage) + crossed * cfg.fee_bps) / 10000;
        return {amount:amount + crossed, crossed, cost, usage, request};
      }));
    }
    const cross = crossing && cfg.shared;
    let sold = cross ? null : fill(asks, supply, p.map(() => 0));
    const bids = actions.map((row, i) => {
      const proceeds = cross
        ? sum(asks[i].map((v,j) => v * ratio(capacity[j], supply[j]) * (1 - cap)))
        : sum(sold[i].map(f => f.amount - f.cost));
      const requested = row.map(x => Math.max(0, x * budget[i]));
      const scale = ratio(before[i].cash + proceeds, sum(requested) * (1 + cap));
      return requested.map(x => x * scale);
    });
    const demand = totals(bids);
    const matched = demand.map((v,j) => cross ? Math.min(v, supply[j]) : 0);
    if (cross) sold = fill(asks, supply, matched);
    return {sold, bought:fill(bids, demand, matched), budget};
  }

  // Only committed quotes enter this object. No future path is held by the session.
  function session(first, steps, models, cfg, options = {}) {
    const {challenger, delay = 0, crossing = !!challenger, guest = false, warmup = [], rule = false} = options;
    const {refill = 1, horizon = false, mix = "none", partner} = options;
    if (mix !== "none" && (!challenger || !partner || horizon || rule || !["adaptive","equal"].includes(mix))) {
      throw new Error("Choose both fitted policies for a blend");
    }
    if (!(refill > 0 && refill <= 1) || (refill !== 1 && !cfg.shared)) {
      throw new Error("Partial refill requires shared liquidity and a fraction in (0,1]");
    }
    const n = first.length, count = 6 + Number(!!challenger) + Number(guest);
    let available = times(n, () => 1);
    const start = cfg.initial_wealth, sleeve = start / (n + 1);
    const zeros = () => times(n, () => 0);
    const empty = () => ({
      cash: sleeve, units: first.map(p => sleeve / p), nav: start, peak: start,
      dd: 0, maxDD: 0, cost: 0, turnover: 0, filled: 0, wanted: 0, crossed: 0,
      buyUsage: zeros(), sellUsage: zeros(), lastFill: zeros(), trades: [],
    });
    const fast = zeros(), slow = zeros(), cov = zeros(), last = zeros();
    const variance = times(n, () => 1), lag = times(n, () => 1), scale = times(n, () => 1);
    const fixed = cfg.fee_bps + cfg.half_spread_bps;
    let beliefs = [.25, .5, .25];
    function observe(previous, next) {
      const moves = previous.map((v,j) => 100 * Math.log(next[j] / v));
      if (challenger) beliefs = updateBeliefs(beliefs, last, moves, scale);
      moves.forEach((move, j) => {
        lag[j] = .9 * lag[j] + .1 * last[j] ** 2;
        cov[j] = .9 * cov[j] + .1 * move * last[j];
        variance[j] = .9 * variance[j] + .1 * move ** 2;
        scale[j] = .94 * scale[j] + .06 * move ** 2;
        fast[j] = .55 * fast[j] + .45 * move;
        slow[j] = .9 * slow[j] + .1 * move;
        last[j] = move;
      });
    }
    // Warm-up quotes end immediately before 'first'. No account trades in that period.
    warmup.forEach((p, i) => observe(p, warmup[i+1] || first));
    const history = [{t:0, prices:first, accounts:times(count, empty), beliefs}];
    let pending = {actions:times(count, zeros), forecast:zeros(), prior:zeros(), filtered:zeros(), t:-1};

    function decide(t, before, p, capacity, user) {
      const beta = clip(sum(cov) / (sum(lag) + .1 * n));
      const forecast = last.map(x => f32(x * beta));
      const obs = a => p.map((price, j) => [
        a.units[j] * price / a.nav, a.cash / a.nav, last[j], fast[j], slow[j],
        Math.sqrt(variance[j]), cov[j] / (variance[j] + .2), capacity[j] / start,
        a.buyUsage[j], a.sellUsage[j], a.lastFill[j], fixed / 10, cfg.impact_bps / 20,
        1 - t / steps, forecast[j],
      ].map(f32));
      const actions = models.map((model, i) => act(model, obs(before[i])));
      const signal = fast.map(x => f32(Math.tanh(f32(x))));
      actions.push(signal, signal.map(x => -x), forecast.map(x => f32(Math.tanh(2 * x))), zeros());
      const coefficient = horizon ? horizonForecast(beliefs, delay, steps-t)
        : expected(beliefs, delay ? delayedPhi : phi);
      const filtered = last.map(x => f32(x * coefficient));
      const band = Math.min(.80, .10 + .40 * beliefs[1] + .015 * fixed);
      const prior = challenger ? filtered.map(x => gate(Math.tanh(x * challenger.prior), band)) : zeros();
      let mixture;
      if (challenger) {
        const local = obs(before[6]).map((row, j) =>
          row.concat([...beliefs, delay, pending.actions[6][j], filtered[j]].map(f32)));
        if (mix === "none") {
          actions.push(rule ? prior : act(challenger, local).map(x => gate(x, band)));
        } else {
          const future = horizonForecast(beliefs, delay, steps-t);
          const longer = local.map((row,j) => row.slice(0,-1).concat(f32(future * last[j])));
          const weight = mix === "equal" ? .5 : beliefs[2] / (beliefs[0] + beliefs[2]);
          const short = act(challenger,local), long = act(partner,longer);
          mixture = {weight, short, long};
          // Combine bounded commands first, then apply the shared threshold once.
          actions.push(short.map((x,j) => {
            const command = (1-weight)*x + weight*long[j];
            return gate(mix === "equal" ? f32(command) : command,band);
          }));
        }
      }
      if (guest) {
        if (!user || user.length !== n || !user.every(x => Number.isFinite(x) && Math.abs(x) <= 1)) {
          throw new Error("An order in [-1, 1] is required for every asset");
        }
        actions.push(user.slice());
      }
      return {actions, forecast, filtered, prior, t, beliefs, band, mixture};
    }

    function advance(depth, reveal, user) {
      const {t, prices:p, accounts:before} = history.at(-1);
      if (t >= steps) throw new Error("Session ended");
      const capacity = depth.map((x,j) => x * start * cfg.depth * available[j]);
      const submitted = decide(t, before, p, capacity, user);
      const executed = delay ? pending : submitted;
      const {actions, forecast, filtered, prior} = executed;
      const {sold, bought, budget} = auction(before, p, capacity, actions, cfg, crossing);
      // In the interactive market the quote is drawn only after the auction.
      const next = reveal();
      const accounts = before.map((a, i) => {
        const trades = p.map((price, j) => {
          const buy = bought[i][j], sell = sold[i][j];
          const amount = buy.amount - sell.amount, cost = buy.cost + sell.cost;
          const crossed = buy.crossed - sell.crossed;
          const requested = buy.request - sell.request;
          return {j, price, amount, cost, crossed, requested, action:actions[i][j],
            forecast:i === 6 && challenger ? filtered[j] : forecast[j],
            prior:prior[j], decided:executed.t, submitted:submitted.actions[i][j]};
        });
        const balance = a.cash - sum(trades.map(f => f.amount + f.cost));
        if (balance < -1e-7) throw new Error("Insufficient settlement cash");
        const cash = Math.max(0, balance);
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
          crossed: a.crossed + sum(trades.map(f => Math.abs(f.crossed))),
          lastFill: trades.map(f => f.amount / budget[i]),
          buyUsage: bought[i].map(f => f.usage), sellUsage: sold[i].map(f => f.usage),
        };
      });
      if (delay) pending = submitted;
      observe(p, next);
      const frame = {t:t + 1, prices:next, accounts, capacity, available, beliefs, band:executed.band};
      if (executed.mixture) frame.mixture = executed.mixture;
      if (refill < 1) {
        // On the shared book, every account observes the same external usage.
        available = available.map((a,j) => {
          const used = Math.max(accounts[0].buyUsage[j],accounts[0].sellUsage[j]);
          return refill + (1-refill)*a*(1-used);
        });
      }
      history.push(frame);
      return frame;
    }
    return {history, advance};
  }

  function simulate(tape, models, cfg, options = {}) {
    const {prices, depth} = tape;
    const market = session(prices[0], depth.length, models, cfg, options);
    depth.forEach((d, t) => market.advance(d, () => prices[t + 1], options.orders?.[t]));
    return market.history;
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
  return {session, simulate, stress};
})();
if (typeof module !== "undefined") module.exports = Engine;
