// A pair is the same tape and trained population under two execution rules.
// Keep one result per fit so the CSV, drill-down and heatmap use the same data.
const Experiment = (() => {
  "use strict";
  const engine = typeof module === "undefined" ? Engine : require("./engine.js");
  const standard = base => ({delay:0, depth:100, fee:base.fee_bps, crossing:true, rule:false, refill:100, horizon:false, mix:"none"});
  // To compare two policies, isolate the seat change by matching the book.
  const replacement = s => s.horizon || s.rule || s.mix !== "none";
  const reference = (base, s) => replacement(s) ?
    {...s,horizon:false,rule:false,mix:s.mix === "adaptive" ? "equal" : "none"} : standard(base);
  function trader(s) {
    if (s.mix === "adaptive") return "Adaptive blend";
    if (s.mix === "equal") return "50/50 blend";
    return s.horizon ? (s.rule ? "4-move rule" : "Horizon PPO") : (s.rule ? "Filtered rule" : "Regime PPO");
  }
  function policy(id) {
    return {horizon:id === "horizon", mix:["adaptive","equal"].includes(id) ? id : "none"};
  }
  const mean = xs => xs.reduce((sum,x) => sum + x, 0) / xs.length;

  function replay(data, path, fit, settings) {
    const {base, models, actors, horizons, tapes} = data;
    const {market, index} = path;
    const {delay, depth, fee, crossing, rule, refill, horizon, mix} = settings;
    const cfg = {...base, depth:base.depth * depth / 100, fee_bps:fee};
    return engine.simulate(tapes[market][index], models[fit], cfg,
      {challenger:(horizon ? horizons : actors)[fit], partner:horizons?.[fit], mix,
        delay, crossing, rule, horizon, refill:refill/100});
  }

  function summarize(frames) {
    const start = frames[0].accounts[0].nav;
    return frames.at(-1).accounts.map(a => ({
      net:a.nav / start - 1, drawdown:a.maxDD, cost:a.cost, turnover:a.turnover,
    }));
  }

  // Yield between fits so a single-threaded browser can still process input.
  function* pairs(data, path, settings, control) {
    const rows = [];
    const baseline = reference(data.base,settings);
    const identical = Object.keys(baseline).every(k => settings[k] === baseline[k]);
    for (let fit = 0; fit < data.models.length; ++fit) {
      const before = control?.[fit] || summarize(replay(data, path, fit, baseline));
      const after = identical ? before : summarize(replay(data, path, fit, settings));
      rows.push({before, after});
      yield;
    }
    return rows;
  }

  function difference(rows, seat, metric) {
    const before = mean(rows.map(row => row.before[seat][metric]));
    const after = mean(rows.map(row => row.after[seat][metric]));
    return {before, after, delta:after - before};
  }

  function csv(paths, results, settings, seeds, names, base) {
    const c = reference(base,settings);
    const rows = [["market","path","seed","seat","control_trader","test_trader",
      "control_fee_bp","test_fee_bp","control_depth_pct","test_depth_pct","control_delay_steps","test_delay_steps",
      "control_matching","test_matching","control_refill_pct","test_refill_pct","test_fixed_rule","test_horizon",
      "control_net","test_net","net_change_pp","control_drawdown","test_drawdown","control_cost_usd",
      "test_cost_usd","control_turnover","test_turnover"]];
    paths.forEach(({market,index},i) => results[i].forEach(({before,after},fit) => {
      names.forEach((name,seat) => {
        const a = before[seat], b = after[seat];
        rows.push([market,index+1,seeds[fit],seat+1,seat === 6 ? trader(c) : name,seat === 6 ? trader(settings) : name,
          c.fee,settings.fee,c.depth,settings.depth,c.delay,settings.delay,c.crossing,settings.crossing,
          c.refill,settings.refill,settings.rule,settings.mix === "none" ? (settings.horizon ? 4 : 1) : "1 and 4",
          a.net,b.net,100*(b.net-a.net),a.drawdown,b.drawdown,a.cost,b.cost,a.turnover,b.turnover]);
      });
    }));
    return rows;
  }
  return {standard, replacement, reference, trader, policy, replay, summarize, pairs, difference, mean, csv};
})();
if (typeof module !== "undefined") module.exports = Experiment;

// Each worker receives a disjoint slice of the path list. The host recombines
// by id, never by completion time.
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = ({data:{input, settings, jobs}}) => {
    for (const {id, path, control} of jobs) {
      const task = Experiment.pairs(input, path, settings, control);
      let result;
      do { result = task.next(); } while (!result.done);
      self.postMessage({id, rows:result.value});
    }
  };
}
