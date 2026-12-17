// A short seeded market for play. The Python study uses separate, disjoint streams.
const GameMarket = (() => {
  "use strict";
  const engine = typeof module === "undefined" ? Engine : require("./engine.js");
  const turns = 24, lookback = 32, guest = 7;
  const sum = xs => xs.reduce((a,b) => a + b, 0);

  // Mulberry32 and a Box-Muller normal. A code fixes prices, never the agents' fills.
  function marketStream(code) {
    if (!/^[0-9a-f]{8}$/i.test(code)) throw new Error("Expected an eight-digit hex market code");
    let state = parseInt(code, 16);
    const random = () => {
      state = (state + 0x6D2B79F5) | 0;
      let z = Math.imul(state ^ (state >>> 15), 1 | state);
      z ^= z + Math.imul(z ^ (z >>> 7), 61 | z);
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    const mode = ["Switching", "Trending", "Reversals", "Surprise", "Noise"][Math.floor(random() * 5)];
    const up = .32 + .26 * random(), down = -.32 - .26 * random();
    let direction = random() < .5;
    const jumpAt = mode === "Surprise" ? 5 + Math.floor(14 * random()) : -100;
    const jump = (random() < .5 ? -1 : 1) * (.055 + .05 * random());
    const last = [0,0,0], variance = last.map(() => 1e-4);
    let t = -lookback, prices = [100,100,100];

    function next() {
      if (random() < .045) direction = !direction;
      const phi = {Trending:up, Reversals:down, Switching:direction ? up : down, Noise:0, Surprise:up * .6}[mode];
      const common = normal();
      prices = prices.map((price,j) => {
        const shock = Math.sqrt(variance[j]) * (.5 * common + Math.sqrt(.75) * normal())
          * (t > jumpAt && t <= jumpAt + 12 ? 1.8 : 1);
        const r = phi * last[j] + shock + (t === jumpAt ? jump : 0) - .5 * variance[j];
        last[j] = r;
        if (mode !== "Noise") variance[j] = Math.max(.000025, Math.min(.0009,
          .000008 + .82 * variance[j] + .1 * shock ** 2));
        return price * Math.exp(r);
      });
      t++;
      return prices;
    }
    const warmup = [];
    while (t < 0) { warmup.push(prices); next(); }
    return {
      first:prices, warmup, next,
      quote:() => prices.map(() => (.65 + .7 * random()) * (t > jumpAt && t <= jumpAt + 12 ? .22 : 1)),
      result:() => t === turns ? mode : null,
    };
  }

  function start(code, models, cfg, challenger, delay = 0) {
    const stream = marketStream(code);
    const book = engine.session(stream.first, turns, models, cfg, {challenger, guest:true, warmup:stream.warmup, delay});
    const orders = [];
    let depth = stream.quote();
    function advance(order) {
      const frame = book.advance(depth, stream.next, order);
      orders.push(order.slice());
      if (orders.length < turns) depth = stream.quote();
      return frame;
    }
    // Rerun the whole market. Keep decisions in shares of wealth, since account
    // values and available inventory may diverge as soon as an order changes.
    function replay(lag, transform) {
      if (!stream.result()) throw new Error("Review decisions after the market closes");
      const alt = start(code, models, cfg, challenger, lag);
      orders.forEach((order,i) => alt.advance(transform(order, i + 1)));
      return alt.frames;
    }
    return {
      code, warmup:stream.warmup, frames:book.history, orders, advance,
      get depth() { return orders.length === turns ? null : depth; },
      get mode() { return stream.result(); },
      delayed() { return replay(1, order => order); },
      hold() { return replay(delay, () => [0,0,0]); },
      skip(turn) {
        if (!stream.result() || !Number.isInteger(turn) || turn < 1 || turn > turns) {
          throw new Error("Review a completed turn after the market closes");
        }
        return replay(delay, (order,t) => t === turn ? [0,0,0] : order);
      },
    };
  }

  // Three assets with seven possible orders each fit in two base-36 digits.
  // The receiver replays the orders, so a link never supplies a trusted score.
  function encodeRun(orders) {
    if (orders.length !== turns) throw new Error("Finish the challenge before sharing a run");
    return orders.map(order => {
      if (order.length !== 3 || !order.every(x => Number.isInteger(x*3) && Math.abs(x) <= 1)) {
        throw new Error("Unknown challenge order");
      }
      const n = order.reduce((acc,x) => acc*7 + (3+x*3), 0);
      return n.toString(36).padStart(2,"0");
    }).join("");
  }

  function decodeRun(code) {
    if (typeof code !== "string" || code.length !== 2*turns || !/^[0-9a-z]+$/.test(code)) return null;
    const orders = [];
    for (let t = 0; t < code.length; t += 2) {
      const n = parseInt(code.slice(t,t+2), 36);
      if (n >= 343) return null;
      orders.push([49,7,1].map(k => (Math.floor(n/k)%7 - 3) / 3));
    }
    return orders;
  }

  function instantEffect(frame, seat = guest) {
    const trades = frame.accounts[seat].trades;
    return sum(trades.map(f => f.amount * (frame.prices[f.j] / f.price - 1) - f.cost));
  }

  return {start, turns, guest, instantEffect, encodeRun, decodeRun};
})();
if (typeof module !== "undefined") module.exports = GameMarket;
