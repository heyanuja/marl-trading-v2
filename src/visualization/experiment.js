// A pair is the same tape and trained population under two execution rules.
// Keep one result per fit so the CSV, drill-down and heatmap use the same data.
const Experiment = (() => {
  "use strict";
  const engine = typeof module === "undefined" ? Engine : require("./engine.js");
  const standard = base => ({delay:0, depth:100, fee:base.fee_bps, crossing:true, rule:false});
  const mean = xs => xs.reduce((sum,x) => sum + x, 0) / xs.length;

  function replay(data, path, fit, settings) {
    const {base, models, actors, tapes} = data;
    const {market, index} = path;
    const {delay, depth, fee, crossing, rule} = settings;
    const cfg = {...base, depth:base.depth * depth / 100, fee_bps:fee};
    return engine.simulate(tapes[market][index], models[fit], cfg,
      {challenger:actors[fit], delay, crossing, rule});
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
    const baseline = standard(data.base);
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
    const rows = [["market","path","seed","seat","control_trader","test_trader",
      "control_fee_bp","test_fee_bp","test_depth_pct","test_delay_steps","test_matching","test_fixed_rule",
      "control_net","test_net","net_change_pp","control_drawdown","test_drawdown","control_cost_usd",
      "test_cost_usd","control_turnover","test_turnover"]];
    paths.forEach(({market,index},i) => results[i].forEach(({before,after},fit) => {
      names.forEach((name,seat) => {
        const a = before[seat], b = after[seat];
        rows.push([market,index+1,seeds[fit],seat+1,name,seat === 6 && settings.rule ? "Filtered rule" : name,
          base.fee_bps,settings.fee,settings.depth,settings.delay,settings.crossing,settings.rule,
          a.net,b.net,100*(b.net-a.net),a.drawdown,b.drawdown,a.cost,b.cost,a.turnover,b.turnover]);
      });
    }));
    return rows;
  }
  return {standard, replay, summarize, pairs, difference, mean, csv};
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
