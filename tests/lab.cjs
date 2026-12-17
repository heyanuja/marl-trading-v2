// No browser or network needed. Independently recompute the selected cells by
// replaying the raw tapes and inspect all the paired rows written to CSV.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const engine = require("../src/visualization/engine.js");
const exp = require("../src/visualization/experiment.js");
const links = require("../src/visualization/links.js");
const html = fs.readFileSync(process.argv[2] || "demo.html", "utf-8");
const {models,report,league} = JSON.parse(html.split('id="bundle">')[1].split("</script>")[0]);
const {seeds,config:{market:base}} = report;
const {actors,horizons,tapes,report:{seats}} = league;
const input = {models,actors,horizons,tapes,base};
const paths = Object.keys(tapes).map((market,i) => ({market,index:i+1}));
const baseline = exp.standard(base);
const settings = {...baseline,fee:9,delay:1,depth:25,rule:true,crossing:false,refill:25};
const finish = generator => {
  let next;
  do { next = generator.next(); } while (!next.done);
  return next.value;
};
const results = paths.map(path => finish(exp.pairs(input,path,settings)));
for (const [i,path] of paths.entries()) {
  const trials = results[i];
  const cached = trials.map(x => x.before);
  assert.deepEqual(finish(exp.pairs(input,path,settings,cached)),trials);
  assert.ok(finish(exp.pairs(input,path,baseline)).every(({before,after}) => before === after));
  for (const [j,trial] of trials.entries()) {
    const {before,after} = trial;
    assert.deepEqual(before[5],after[5]);
    assert.equal(after[5].cost,0);
    assert.equal(before.length,7);
    assert.ok(after.every(a => a.cost >= 0 && a.drawdown >= 0 && a.net > -1));
    for (const changed of [false,true]) {
      const outcomes = changed ? after : before;
      const frames = engine.simulate(tapes[path.market][path.index], models[j],
        {...base,depth:.075,fee_bps:9},
        {challenger:actors[j],delay:1,crossing:false,rule:changed,refill:.25});
      outcomes.forEach((outcome,k) => {
        const a = frames.at(-1).accounts[k];
        assert.equal(outcome.net,a.nav/base.initial_wealth-1);
        assert.equal(outcome.drawdown,Math.max(...frames.map(f=>f.accounts[k].dd)));
        assert.equal(outcome.cost,a.cost);
      });
    }
  }
  assert.equal(exp.difference(trials,5,"net").delta,0);
}
const csv = exp.csv(paths,results,settings,seeds,seats,base);
assert.equal(csv.length,1+paths.length*seeds.length*seats.length);
for (const row of csv.slice(1)) {
  assert.equal(row.length,csv[0].length);
  const record = Object.fromEntries(row.map((v,i) => [csv[0][i],v]));
  const cell = results[paths.findIndex(p=>p.market===record.market)][seeds.indexOf(record.seed)];
  assert.equal(record.test_net,cell.after[record.seat-1].net);
  assert.equal(record.net_change_pp,100*(record.test_net-record.control_net));
  if (record.seat === 7) assert.equal(record.test_trader,"Filtered rule");
}
const slow = {...baseline,refill:25,delay:1};
const horizon = {...slow,horizon:true};
assert.deepEqual(exp.reference(base,horizon),slow);
assert.deepEqual(exp.reference(base,slow),baseline);
const testControl = finish(exp.pairs(input,paths[0],slow));
const testHorizon = finish(exp.pairs(input,paths[0],horizon));
testHorizon.forEach((pair,i) => {
  assert.deepEqual(pair.before,testControl[i].after);
  assert.notEqual(pair.after[6].net,pair.before[6].net);
  assert.equal(pair.after[5].net,pair.before[5].net);
});
const hash = links.make("lab",{...settings,seed:101},baseline);
const {params} = links.read(hash);
assert.deepEqual(links.execution(params,base),settings);
assert.equal(links.model(params,seeds),4);
const bad = links.read("#lab?market=__proto__&fee=2.7&depth=12&delay=2&rule=false&crossing=3&seed=0x13").params;
assert.deepEqual(links.execution(bad,base),baseline);
assert.equal(links.pick(bad,"market",Object.keys(tapes),"rotation"),"rotation");
assert.equal(links.model(bad,seeds),0);
assert.equal(links.read("#lab?"+"x".repeat(1025)).params,null);
console.log(`Validated ${csv.length-1} paired outcomes and shared experiment settings.`);
