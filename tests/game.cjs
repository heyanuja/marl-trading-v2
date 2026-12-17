// A dependency-free end-to-end check of the actual exported browser policies.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const game = require("../src/visualization/match.js");
const auction = require("../src/visualization/auction.js");
const engine = require("../src/visualization/engine.js");
const html = fs.readFileSync(process.argv[2] || "demo.html", "utf-8");
const data = JSON.parse(html.split('id="bundle">')[1].split("</script>")[0]);
const cfg = data.report.config.market;
const start = code => game.start(code, data.models[0], cfg, data.league.actors[0]);
const close = (x,y,epsilon=1e-7) => assert.ok(Math.abs(x-y)<epsilon, `${x} != ${y}`);
const scenarioSet = new Set();
let fills = 0, partial = 0, noFill = 0;

function validate(frame) {
  for (let asset=0; asset<3; asset++) {
    const f = auction.flows(frame, asset);
    for (const side of [f.sellers,f.buyers]) {
      const sum = fn => side.reduce((a,x)=>a+fn(x),0);
      close(sum(x=>x.value), f.total);
      close(sum(x=>x.split[0]), f.matched);
      close(sum(x=>x.split[1]), f.outside);
    }
    if (f.total === 0) noFill++;
    if (f.unfilled > 1) partial++;
  }
  for (const a of frame.accounts) {
    assert.ok(a.cash >= 0 && a.units.every(v=>v>=0));
    close(a.cash+a.units.reduce((s,u,j)=>s+u*frame.prices[j],0),a.nav);
    for (const tr of a.trades) {
      assert.ok(Math.abs(tr.crossed) <= Math.abs(tr.amount)+1e-8);
      if (Math.abs(tr.amount)>.005) fills++;
    }
  }
}

for (let j=0; j<48; j++) {
  const code = j.toString(16).padStart(8,"0");
  const g = start(code), passive = start(code);
  assert.equal(g.frames.length,1);
  assert.deepEqual(g.frames,passive.frames);
  assert.equal(g.warmup.length,32);
  assert.throws(()=>g.skip(1), /after/);
  assert.throws(()=>g.hold(), /after/);
  assert.throws(()=>g.delayed(), /after/);
  assert.throws(()=>g.advance([2,0,0]), /order/);
  assert.equal(g.frames.length,1);
  validate(g.frames[0]);
  for (let t=0;t<game.turns;t++) {
    assert.equal(g.mode,null);
    const order = [0,1,2].map(k => (((t+j+k*4)%7)-3)/3);
    const prior = g.frames.at(-1).accounts[game.guest];
    const f = g.advance(order), base = passive.advance([0,0,0]);
    const after = f.accounts[game.guest];
    assert.equal(g.frames.length,t+2);
    assert.deepEqual(f.prices,base.prices);
    assert.deepEqual(f.capacity,base.capacity);
    close(base.accounts[5].nav,base.accounts[game.guest].nav);
    close(game.instantEffect(f), after.nav - prior.cash - prior.units.reduce((s,u,k)=>s+u*f.prices[k],0));
    validate(f);
  }
  const encoded = game.encodeRun(g.orders);
  assert.equal(encoded.length,48);
  assert.deepEqual(game.decodeRun(encoded),g.orders);
  const rival = start(code);
  game.decodeRun(encoded).forEach(order => rival.advance(order));
  assert.deepEqual(rival.frames, g.frames);
  scenarioSet.add(g.mode);
  assert.equal(g.depth,null);
  assert.throws(()=>g.advance([0,0,0]), /ended/);
  assert.deepEqual(g.hold(),passive.frames);
  const delayed = g.delayed();
  assert.deepEqual(delayed.map(f=>f.prices),g.frames.map(f=>f.prices));
  assert.deepEqual(delayed.map(f=>f.capacity),g.frames.map(f=>f.capacity));
  for (const f of delayed.slice(1)) {
    const actions = f.accounts[game.guest].trades.map(t=>t.action);
    assert.deepEqual(actions, f.t === 1 ? [0,0,0] : g.orders[f.t - 2]);
    if (f.t === 1) assert.ok(f.accounts.every(a=>a.filled === 0));
    validate(f);
  }
  const alternative = g.skip(15), manual = start(code);
  g.orders.forEach((order,i) => manual.advance(i===14 ? [0,0,0] : order));
  assert.deepEqual(alternative, manual.frames);
  assert.deepEqual(g.frames.slice(0,15), alternative.slice(0,15));
  assert.deepEqual(g.frames.map(f=>f.prices), alternative.map(f=>f.prices));
}

for (const crossing of [false,true]) {
  for (const delay of [0,1]) {
    const tape = data.league.tapes.shock[0];
    const frames = engine.simulate(tape,data.models[0],{...cfg,depth:.015},
      {challenger:data.league.actors[0],crossing,delay});
    frames.forEach(validate);
    if (delay) assert.equal(auction.flows(frames[1],0).total,0);
    if (!crossing) assert.ok(frames.every(f=>auction.flows(f,0).matched===0));
  }
}
for (const code of ["",undefined, "00".repeat(23), "zz".repeat(24), "0".repeat(48)+"x", "<>".repeat(24)]) {
  assert.equal(game.decodeRun(code),null);
}
assert.throws(()=>game.encodeRun([]),/Finish/);
assert.throws(()=>game.encodeRun(Array(24).fill([.5,0,-1])),/order/);
assert.equal(scenarioSet.size,5);
assert.ok(fills > 1000 && partial > 0 && noFill > 0);
console.log(`Validated ${fills} fills, ${partial} oversubscribed asset auctions and ${noFill} empty asset auctions across five market types.`);
