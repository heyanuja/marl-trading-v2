// The study viewer works only from aggregate statistics. It never receives historical returns.
function createResearch(ui, league, openPath) {
  "use strict";
  const {$, fmt, signed, pct, tone, dot, colors, names, scenarios} = ui;
  const study = league.report;
  const pp = x => Math.abs(x) < .00005 && x !== 0 ? (x < 0 ? "−" : "+") + fmt(Math.abs(x)*100,3) + " pp" : signed(x, " pp");
  const bounds = (ci, suffix = "%") => signed(ci[0], "") + " to " + signed(ci[1], suffix);
  const label = {synthetic:"Synthetic mix", historical:"Historical returns",
    ...Object.fromEntries(Object.entries(scenarios).map(([k,v]) => [k,v[0]]))};
  const references = {hold:"Buy & hold", growth:"Growth PPO", fixed:"Filtered rule"};
  const parts = ["Average exposure","Exposure timing","Asset selection","Trading costs","Total gap"];
  const explain = [
    "The average difference in dollars invested, multiplied by the cumulative equal-weight market move. Less exposure helps when the market falls.",
    "When the difference in dollars invested was above or below its average. This also includes price-driven changes in holdings and differences across episodes.",
    "How the extra or missing holdings in each asset performed relative to the average asset at that step.",
    "Costs paid by the comparison account minus those paid by Regime PPO. Positive values mean the challenger spent less on trading.",
    "The sum of all four components equals the difference between the two net episode returns. Figures are computed before rounding.",
  ];
  const group = (source, key) => source[key] || source.scenarios[key];
  let sample = "synthetic", timing = "delayed", detail = 0;
  const historical = () => sample === "historical";
  const results = () => group(study, sample)[timing];
  const paired = () => group(study.attribution, sample)[timing][$("opponent").value];
  const sampleCount = key => key === "historical" ? study.provenance.blocks :
    study.paths * (key === "synthetic" ? Object.keys(scenarios).length : 1);
  $("sample").innerHTML = Object.entries(label).map(([k,v]) => `<option value="${k}">${v}</option>`).join("");

  function forest(row) {
    const means = row.return, limits = row.return_ci;
    const values = limits.flat(), min = Math.min(0,...values), max = Math.max(0,...values);
    const pad = (max - min)*.045;
    const at = v => 100 * (v-min+pad)/(max-min+2*pad);
    const order = names.map((_,i) => i).sort((a,b) => means[b] - means[a]);
    $("forest").innerHTML = order.map(i => {
      const value = means[i], [lo,hi] = limits[i];
      return `<div class="estimate" style="--color:${colors[i]}">
        <span class="inline">${dot(colors[i])}${names[i]}</span>
        <div class="track">
          <span class="zero" style="left:${at(0)}%"></span>
          <span class="bar" style="left:${Math.min(at(0),at(value))}%;width:${Math.abs(at(value)-at(0))}%"></span>
          <span class="whisker" style="left:${at(lo)}%;width:${at(hi)-at(lo)}%"></span>
          <span class="pin" style="left:${at(value)}%"></span>
        </div>
        <span class="point ${tone(value)}">${signed(value)}<small>${bounds([lo,hi])}</small></span>
      </div>`;
    }).join("");
    $("sample-note").textContent = (historical()
      ? "173 disjoint windows of 96 daily returns from five U.S. industry portfolios. Fills and liquidity are simulated."
      : fmt(sampleCount(sample),0) + " held-out paths" + (sample === "synthetic" ? " across five equally weighted scenarios" : "") +
        " with three synthetic assets.") + " Results average all five training seeds.";
  }

  function takeaway(row) {
    const control = historical() ? 5 : 0, effect = row.vs_seat[control], ci = row.vs_seat_ci[control];
    const verb = effect < 0 ? "trails" : "leads";
    $("research-question").textContent = historical() ? "Transfer test · 1960–2025" : "Matched paths · " + label[sample];
    $("finding").textContent = "Regime PPO " + verb + " " + names[control] + " by " + fmt(100*Math.abs(effect)) + " points";
    const suffix = ci[0] <= 0 && ci[1] >= 0 ? " This interval includes zero." : "";
    $("finding-copy").textContent = "The paired 95% interval runs from " + bounds(ci," percentage points") + "." + suffix;
    const fact = (name, value, className = "") => `<div><dt>${name}</dt><dd class="${className}">${value}</dd></div>`;
    $("evidence-pairs").innerHTML = `<dl>
      ${fact("Net return",signed(row.return[6]),tone(row.return[6]))}
      ${fact("Mean max drawdown",pct(-row.drawdown[6]))}
      ${fact("Average cash",pct(row.cash[6],1))}
      ${fact("Beat " + names[control],pct(row.beat_seat[control],1))}</dl>`;
    $("try-transfer").textContent = historical() ? "Compare the synthetic mix →" : "Test on historical returns →";
  }

  function bridge() {
    const comparison = paired(), values = comparison.mean;
    const points = values.slice(0,4).reduce((a,v) => a.concat(a.at(-1)+v), [0]);
    const min = Math.min(...points), max = Math.max(...points);
    const pos = x => 3 + 94*(x-min)/Math.max(.00001,max-min);
    $("bridge-caption").textContent = "Regime PPO minus " + references[$("opponent").value] +
      ", in percentage points. Select a component for its definition.";
    $("bridge").innerHTML = parts.map((label,j) => {
      const a = pos(j === 4 ? 0 : points[j]), b = pos(points[Math.min(4,j+1)]);
      const color = values[j] < 0 ? "#ff9287" : "#80e6aa";
      return `<button data-part="${j}" aria-pressed="${j === detail}" style="--color:${color}">
        <span>${label}</span><span class="bridge-track">
          <i class="origin" style="left:${pos(0)}%"></i>
          <i class="block" style="left:${Math.min(a,b)}%;width:${Math.abs(b-a)}%"></i>
          ${j < 3 ? `<i class="connector" style="left:${b}%"></i>` : ""}</span>
        <b>${pp(values[j])}</b></button>`;
    }).join("");
    $("bridge-detail").innerHTML = `<strong>${parts[detail]} · ${bounds(comparison.ci[detail], " pp")} at 95%</strong>${explain[detail]}`;
  }

  function controls(row) {
    const delayed = group(study,sample).delayed;
    const effect = (title, value, ci, note) => `<div class="test-effect">
      <div><b>${title}</b><span class="${tone(value)}">${pp(value)}</span></div>
      <p>${note}</p><small>95% interval · ${bounds(ci," pp")}</small></div>`;
    $("treatment-effects").innerHTML =
      effect("Learned adjustment", row.learned_effect[0], row.learned_effect_ci[0], "Regime PPO minus its filtered rule alone.") +
      effect("Matching orders", row.auction_effect[6], row.auction_effect_ci[6], "Direct matching minus external fills only.") +
      effect("Waiting one step", delayed.delay_effect[6], delayed.delay_effect_ci[6], "Delayed minus immediate execution.");
    $("study-replay").hidden = historical();
    $("history-source").hidden = !historical();
    $("study-replay").textContent = sample === "synthetic" ? "Replay a regime shift →" : "Replay this market →";
  }

  const arms = {regime:"Regime PPO", fixed:"Filtered rule", adaptive_horizon:"Horizon rule", blind:"Timing hidden", growth:"Growth PPO"};
  function stressTest() {
    const studyArm = study.sensitivity[timing], mix = sample === "synthetic";
    const variant = $("jump-variant").value;
    const row = mix ? studyArm.mix[variant] : historical() ? studyArm.historical :
      studyArm.individual[sample === "shock" ? "crash" : sample];
    $("stress-study").hidden = !row;
    if (!row) return;
    $("mix-variant").hidden = !mix;
    $("stress-heading").textContent = mix ? "What if shocks went both ways?" : "Does the forecast need a neural network?";
    $("stress-explain").textContent = mix ?
      "One fifth of the standard mix has a sudden crash. Change only the jump or remove those paths. This experiment leaves the main results above unchanged." :
      "Rerun the same market with a different seventh trader. The fixed rule keeps the filter but removes the learned correction. The horizon rule only adjusts a rolling forecast for the wait.";
    const gap = row.vs_fixed.mean, effect = gap < 0 ? "cost" : "added";
    $("stress-summary").innerHTML = `The learned correction ${effect} <b class="${tone(gap)}">${fmt(Math.abs(gap)*100)} points</b> vs. the filtered rule.`;
    $("stress-table").innerHTML = `<table><thead><tr><th>Strategy</th><th>Return</th><th>Regime PPO edge</th></tr></thead><tbody>` +
      Object.entries(arms).filter(([k]) => row[k]).map(([k,name]) => {
        const diff = row["vs_" + k];
        return `<tr><td>${name}</td><td>${signed(row[k].mean)}</td>
          <td class="${diff ? tone(diff.mean) : ""}">${diff ? pp(diff.mean) : "—"}</td></tr>`;
      }).join("") + "</tbody></table>";
    $("stress-note").textContent = "The filtered rule uses the same signal without learning. The horizon rule adjusts the original adaptive rule for order timing." +
      (row.blind ? " Timing hidden gives the trained policy immediate-fill inputs while its orders still wait." : "");
  }
  $("jump-variant").onchange = stressTest;

  const retrained = {
    ...arms, blind:"Timing hidden", rolling:"Rolling forecast", no_baseline:"No inventory baseline",
  };
  function refit() {
    $("refit-study").hidden = sample !== "synthetic";
    if (sample !== "synthetic") return;
    const key = $("refit-model").value, report = study.retraining;
    const group = report[timing][$("refit-mix").value], row = group[key];
    const gaps = row.seed_gaps, extent = Math.max(...gaps.map(Math.abs), .0001);
    const wins = gaps.filter(x => x > 0).length;
    $("refit-description").textContent = {
      blind:"This policy never receives the delay or pending order. It always forecasts one step ahead, even during training.",
      rolling:"A rolling estimate replaces the regime model. It still accounts for delay. The order threshold uses a constant uncertainty level.",
      no_baseline:"The policy trains without adjusting the learning signal for price moves on inventory it already held.",
    }[key];
    $("refit-difference").innerHTML = `Regime PPO minus ${retrained[key]} <strong class="${tone(row.gap)}">${pp(row.gap)}</strong>
      <small>${signed(group.regime.return)} vs. ${signed(row.return)} net return · 95% interval for the gap ${bounds(row.gap_ci, " pp")}</small>`;
    $("refit-dots").innerHTML = gaps.map((value,i) => {
      const x = 50 + 47 * value / extent;
      return `<div class="seed-row"><span>Seed ${report.seeds[i]}</span>
        <span class="seed-track"><i style="left:${Math.min(x,50)}%;width:${Math.abs(50-x)}%" class="${tone(value)}"></i></span>
        <span class="${tone(value)}">${pp(value)}</span></div>`;
    }).join("");
    $("refit-detail").textContent = `Regime PPO led on ${wins} of ${gaps.length} training seeds. Each row averages ${fmt(report.paths*5,0)} new paths with ${timing === "immediate" ? "immediate" : "delayed"} execution. The interval resamples paths within scenarios.`;
  }
  $("refit-model").onchange = $("refit-mix").onchange = refit;

  function risk(row) {
    $("risk-table").innerHTML = `<table><thead><tr><th>Strategy</th><th>Net return</th><th>10th percentile</th>
      <th>Drawdown</th><th>Average cash</th><th>Turnover</th><th>Cost</th><th>Matched</th></tr></thead><tbody>` +
      [6,0,1,2,3,4,5].map(i => `<tr><td><span class="asset">${dot(colors[i])}${names[i]}</span></td>
        <td class="${tone(row.return[i])}">${signed(row.return[i])}</td><td>${signed(row.p10[i])}</td>
        <td>${pct(-row.drawdown[i])}</td><td>${pct(row.cash[i],1)}</td><td>${fmt(row.turnover[i],2)}×</td>
        <td>${pct(row.cost[i])}</td><td>${i === 5 ? "—" : pct(row.cross_share[i],1)}</td></tr>`).join("") + "</tbody></table>";
    $("trading-note").textContent = pct(row.market_cross_share,1) +
      " of traded notional matched directly between traders. Drawdown is the mean peak-to-trough loss. Costs are relative to starting wealth.";
    $("design-copy").textContent = historical() ?
      "Each window starts with equal allocations to cash and five value-weighted portfolios from the Kenneth R. French Data Library. The policies trained only on synthetic returns. A circular bootstrap resamples four adjacent windows at a time. The primary transfer test uses delayed execution." :
      "Each account starts with $10,000 split equally between cash and three assets. We average the five trained populations per path before resampling paths within each scenario. These markets deliberately include predictable patterns.";
  }

  function show(params) {
    if (params) {
      sample = DemoLinks.pick(params,"sample",Object.keys(label),"synthetic");
      timing = DemoLinks.pick(params,"timing",["immediate","delayed"],"delayed");
      detail = DemoLinks.number(params,"part",0,parts.length-1,0);
      for (const id of ["opponent","jump-variant","refit-model","refit-mix"]) {
        const values = Array.from($(id).options, opt => opt.value);
        $(id).value = DemoLinks.pick(params,id,values,id === "opponent" && historical() ? "hold" : values[0]);
      }
    }
    $("sample").value = sample;
    for (const node of $("test-timing").children) node.setAttribute("aria-pressed", (node.dataset.lag === "1") === (timing === "delayed"));
    const row = results();
    forest(row); takeaway(row); bridge(); controls(row); stressTest(); refit(); risk(row);
  }
  function change(key) {
    sample = key;
    $("opponent").value = historical() ? "hold" : "growth";
    detail = 0;
    show();
  }
  $("test-timing").onclick = e => {
    if (e.target.dataset.lag !== undefined) { timing = Number(e.target.dataset.lag) ? "delayed" : "immediate"; show(); }
  };
  $("sample").onchange = e => change(e.target.value);
  $("try-transfer").onclick = () => change(historical() ? "synthetic" : "historical");
  $("opponent").onchange = bridge;
  $("bridge").onclick = e => {
    const b = e.target.closest("[data-part]");
    if (!b) return;
    detail = Number(b.dataset.part);
    bridge();
    $("bridge").children[detail].focus({preventScroll:true});
  };
  $("study-replay").onclick = () => openPath(sample === "synthetic" ? "rotation" : sample, timing);

  function exportRows() {
    const rows = [["sample","timing","strategy","metric","mean","ci_low","ci_high","paths","training_seeds"]];
    for (const key of Object.keys(label)) for (const [lag,row] of Object.entries(group(study,key))) {
      const add = (strategy, metric, mean, ci) => rows.push([key,lag,strategy,metric,mean,...(ci || ["",""]),sampleCount(key),study.seeds.join(" ")]);
      for (const metric of ["return","drawdown","cash","turnover","cost","p10","cross_share","idle","auction_effect","delay_effect","cost_saving"]) {
        if (row[metric]) names.forEach((s,i) => add(s,metric,row[metric][i],row[metric+"_ci"]?.[i]));
      }
      names.forEach((s,i) => add(s,"regime_minus_seat",row.vs_seat[i],row.vs_seat_ci[i]));
      for (const [reference,values] of Object.entries(group(study.attribution,key)[lag])) {
        study.attribution.parts.forEach((part,i) => add(references[reference],"attribution_"+part,values.mean[i],values.ci[i]));
      }
    }
    for (const [lag,table] of Object.entries(study.sensitivity)) {
      const variants = Object.entries(table.mix).map(([k,v]) => ["mix_" + k,v,k === "no_event_paths" ? study.paths * 4 : study.paths * 5]);
      for (const [k,v] of Object.entries(table.individual)) variants.push(["arm_" + k,v,study.paths]);
      if (table.historical) variants.push(["historical_controls",table.historical,study.provenance.blocks]);
      for (const [k,arm,n] of variants) for (const [field,outcome] of Object.entries(arm)) {
        rows.push([k,lag,arms[field.replace("vs_", "")],field.startsWith("vs_") ? "regime_minus_control" : "return",
          outcome.mean,...outcome.ci,n,study.seeds.join(" ")]);
      }
    }
    const ref = study.retraining;
    for (const lag of ["immediate","delayed"]) {
      const data = ref[lag];
      for (const [mix,table] of Object.entries({balanced:data.balanced,crash_mix:data.crash,...data.scenarios})) {
        const n = ref.paths * (mix === "balanced" || mix === "crash_mix" ? 5 : 1);
        for (const [arm,record] of Object.entries(table)) {
          const add = (metric,mean,ci,seed) => rows.push(["refit_" + mix,lag,retrained[arm],metric,mean,...(ci || ["",""]),n,seed || ref.seeds.join(" ")]);
          for (const metric of ["return","drawdown","cost"]) add(metric,record[metric]);
          if (record.gap_ci) add("regime_minus_control",record.gap,record.gap_ci);
          record.seed_returns.forEach((value,i) => add("seed_return",value,null,ref.seeds[i]));
        }
      }
    }
    return rows;
  }
  function hash() {
    return DemoLinks.make("research",{sample, timing, part:detail, opponent:$("opponent").value,
      "jump-variant":$("jump-variant").value, "refit-model":$("refit-model").value, "refit-mix":$("refit-mix").value},
      {timing:"delayed",part:0,opponent:historical() ? "hold" : "growth",
        "jump-variant":"crash","refit-model":"blind","refit-mix":"balanced"});
  }
  return {show, hash, exportRows};
}
