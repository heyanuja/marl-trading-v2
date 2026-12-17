// Two experiments with disjoint test streams. Intervals and training-seed
// points come from the frozen study files. No estimates use the 60 Lab paths.
function createLiquidity(ui, league) {
  "use strict";
  const {$, fmt, pct, tone, scenarios} = ui;
  const labels = {
    horizon:"Horizon PPO", regime:"Regime PPO", forecast_only:"Four moves only", refill_only:"Refill training only",
    fixed:"One-move rule", long_fixed:"Four-move rule", hold:"Buy & hold", adaptive:"Adaptive blend", constant:"50/50 blend",
  };
  const details = {
    horizon:"A four-move forecast, trained with a mix of full and slow refills.",
    regime:"The original PPO model forecasts one move after execution and trains with full refills.",
    forecast_only:"A four-move forecast with the original training market.",
    refill_only:"One forecast move, trained with a mix of full and slow refills.",
    fixed:"Uses Regime PPO’s filtered forecast and threshold without the neural correction.",
    long_fixed:"Uses Horizon PPO’s four-move forecast and threshold without the neural correction.",
    hold:"Keeps the initial portfolio of three assets and cash, with no trading costs.",
    constant:"The same two policies as the adaptive blend. Each contributes half of every command.",
  };
  const scenariosForStudy = {...scenarios, shock:["Paired jumps"]};
  const pp = n => (n < -5e-6 ? "−" : n > 5e-6 ? "+" : "") + fmt(Math.abs(n)*100,3) + " pp";
  const value = x => (x < -5e-6 ? "−" : "") + pct(Math.abs(x),3);
  let blend = false, timing = "delayed", speed = "slow", metric = "return", rival = "regime";
  const study = () => blend ? league.blend : league.refill;
  const leader = () => blend ? "adaptive" : "horizon";
  const control = () => blend ? "constant" : "regime";
  const key = () => metric === "score" ? "score_gap" : "gap";
  const title = () => metric === "score" ? "score" : "net return";
  const group = () => study().timing[timing][speed];
  const options = () => Object.keys(group().overall).filter(k => k !== leader());
  const book = (t,s) => (t === "delayed" ? "1-step delay" : "Immediate") + " · " + (s === "slow" ? "25%" : "Full") + " refill";

  function matrix() {
    const comparison = labels[leader()] + " minus " + labels[rival];
    $("liquidity-comparison").textContent = comparison;
    $("liquidity-scale").textContent = (metric === "score" ? "Score = net return − 0.2 × max drawdown. " : "") +
      "Differences are in percentage points (pp) with paired 95% intervals. Select a cell to explore.";
    for (const b of $("liquidity-metric").children) b.setAttribute("aria-pressed",b.dataset.measure === metric);
    const f = key();
    for (const b of $("liquidity-matrix").querySelectorAll("button")) {
      const {timing:t,speed:s} = b.dataset;
      const row = study().timing[t][s].overall[rival], gap = row[f], ci = row[f+"_ci"];
      b.setAttribute("aria-pressed", t === timing && s === speed);
      b.setAttribute("aria-label", `${book(t,s)}, ${comparison} on ${title()}, ${pp(gap)}, 95% interval ${pp(ci[0])} to ${pp(ci[1])}`);
      b.innerHTML = `<strong class="${tone(gap)}">${pp(gap)}</strong><small>[${fmt(100*ci[0],3)}, ${fmt(100*ci[1],3)}]</small>`;
    }
    const outcomes = group().overall;
    const row = outcomes[rival], gap = row[f], ci = row[f+"_ci"];
    const context = book(timing,speed);
    const primary = timing === "delayed" && speed === "slow" && rival === control() && metric === (blend ? "score" : "return");
    $("liquidity-condition").textContent = (primary ? "Primary test · " : "") + context;
    $("liquidity-book").textContent = context;
    const verdict = ci[0] <= 0 && ci[1] >= 0 ? "No clear lead" : labels[gap > 0 ? leader() : rival] + " leads";
    const measure = metric === "score" ? "The score" : "Net return";
    $("liquidity-result").innerHTML = `<h2>${verdict}</h2><p>${measure} was ${value(outcomes[leader()][metric])} for ${labels[leader()]} and ${value(row[metric])} for ${labels[rival]}.</p>`;
    $("liquidity-interval").textContent = "The gap was " + pp(gap) + ". The 95% interval runs from " + pp(ci[0]) + " to " + pp(ci[1]) + ".";
    $("liquidity-opponent-note").textContent = details[rival];
    $("liquidity-lab").href = DemoLinks.make("lab", {delay:Number(timing==="delayed"),refill:speed==="slow" ? 25 : 100,
      horizon:blend ? null : true, mix:blend ? "adaptive" : null,market:"trend",path:3});
    $("liquidity-lab").title = `Open the primary pair ${labels[leader()]} and ${labels[control()]} on the 60 Lab paths`;
  }

  function breakdown() {
    const source = group();
    const series = Object.entries(source.scenarios).map(([name,data]) => [scenariosForStudy[name][0],data[rival][key()]]);
    const field = metric === "score" ? "seed_scores" : "seed_returns";
    const pairs = study().seeds.map((s,i) => ["Seed "+s, source.overall[leader()][field][i]-source.overall[rival][field][i]]);
    const peak = Math.max(.00001,...series.concat(pairs).map(p=>Math.abs(p[1])));
    const bars = data => data.map(([name,change]) => {
      const dx = 48*change/peak;
      return `<div><span>${name}</span><span class="seed-track"><i class="${tone(change)}" style="left:${Math.min(50,50+dx)}%;width:${Math.abs(dx)}%"></i></span>
        <span class="${tone(change)}">${pp(change)}</span></div>`;
    }).join("");
    $("liquidity-scenes").innerHTML = bars(series);
    $("liquidity-seeds").innerHTML = bars(pairs);
    $("liquidity-wins").textContent = labels[leader()]+" ahead on "+pairs.filter(p=>p[1]>0).length+" of "+pairs.length;
  }

  function table() {
    $("liquidity-table").innerHTML = `<table><thead><tr><th>Policy</th><th>Net return</th><th>Drawdown</th>
      <th>Costs</th><th>Cash</th><th>Turnover</th><th>Score</th></tr></thead><tbody>` +
      Object.entries(group().overall).map(([name,row]) => `<tr class="${name === leader() ? "study-primary" : name === rival ? "study-rival" : ""}">
        <td>${labels[name]}</td><td>${value(row.return)}</td><td>${pct(row.drawdown)}</td><td>${pct(row.cost)}</td>
        <td>${pct(row.cash,1)}</td><td>${fmt(row.turnover)}×</td><td>${value(row.score)}</td></tr>`).join("") + "</tbody></table>";
  }
  function refresh() {
    matrix(); breakdown(); table();
    if (!$("liquidity").hidden) DemoLinks.replace(hash());
  }
  function hash() {
    return DemoLinks.make("liquidity",{test:blend ? "blend" : "horizon",timing,refill:speed,metric,rival});
  }
  function show(params) {
    blend = params?.get("test") === "blend";
    params ||= new URLSearchParams();
    timing = DemoLinks.pick(params,"timing",["delayed","immediate"],"delayed");
    speed = DemoLinks.pick(params,"refill",["full","slow"],"slow");
    metric = DemoLinks.pick(params,"metric",["score","return"],blend ? "score" : "return");
    rival = DemoLinks.pick(params,"rival",options(),control());
    $("liquidity-title").textContent = blend ? "Choosing a forecast" : "When liquidity runs low";
    $("liquidity-idea").textContent = blend ?
      "Can the price history tell a trader when to favor a longer forecast?" :
      "Does looking four moves ahead help when trading drains the book?";
    $("liquidity-protocol").textContent = blend ?
      "Two trained policies see the same account. The adaptive blend weights Horizon PPO by the estimated chance of a trend relative to a reversal. The 50/50 blend gives both policies equal weight. The two combinations were chosen on separate development paths. The primary outcome was their score difference with delayed fills and 25% refill." :
      "Horizon PPO forecasts up to four moves after a fill and trains with mixed refill rates. Regime PPO forecasts one and trains with full refill. The primary outcome was their net return difference with delayed fills and 25% refill. Two other fits isolate each change.";
    $("liquidity-read").href = "https://github.com/heyanuja/marl-trading-v2/blob/main/docs/" + (blend ? "blend" : "refill") + "-protocol.md";
    $("liquidity-other").href = blend ? "#liquidity" : "#liquidity?test=blend";
    $("liquidity-other").textContent = blend ? "Compare forecast horizons →" : "Test the adaptive blend →";
    $("liquidity-opponent").innerHTML = options().map(k=>`<option value="${k}">${labels[k]}</option>`).join("");
    $("liquidity-opponent").value = rival;
    refresh();
    return blend ? "blend" : "horizon";
  }
  $("liquidity-matrix").innerHTML = '<span></span><span>Full refill</span><span>25% refill</span>' +
    ["immediate","delayed"].map(t=>`<span>${t === "delayed" ? "1-step delay" : "Immediate"}</span>` +
      ["full","slow"].map(s=>`<button data-timing="${t}" data-speed="${s}"></button>`).join("")).join("");
  $("liquidity-matrix").onclick = e => {
    const cell = e.target.closest("[data-timing]");
    if (!cell) return;
    ({timing,speed} = cell.dataset);
    refresh();
  };
  $("liquidity-metric").onclick = e => {
    if (e.target.dataset.measure) { metric = e.target.dataset.measure; refresh(); }
  };
  $("liquidity-opponent").onchange = e => { rival = e.target.value; refresh(); };
  function exportRows() {
    const out = [["test","timing","refill_pct","sample","policy","return","drawdown","cost","cash","turnover","score",
      "target_minus_policy_return","return_ci_low","return_ci_high","score_gap","score_ci_low","score_ci_high","paths",
      ...study().seeds.map(n=>"return_seed_"+n),...study().seeds.map(n=>"score_seed_"+n)]];
    for (const [lag,book] of Object.entries(study().timing)) {
      for (const [speed,b] of Object.entries(book)) {
        for (const [sample,policies] of Object.entries({overall:b.overall,...b.scenarios})) {
          for (const [k,x] of Object.entries(policies)) {
            out.push([leader(),lag,100*study().refill[speed],sample,labels[k],x.return,x.drawdown,x.cost,x.cash,x.turnover,x.score,
              x.gap ?? "",...(x.gap_ci || ["",""]),x.score_gap ?? "",...(x.score_gap_ci || ["",""]),
              study().paths*(sample === "overall" ? 5 : 1),...x.seed_returns,...x.seed_scores]);
          }
        }
      }
    }
    return out;
  }
  return {show,exportRows,hash};
}
