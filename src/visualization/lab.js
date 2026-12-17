// All code and frozen inputs travel with the HTML, including when opened via file://.
function runExperiment(input, paths, settings, controls, complete, fail) {
  "use strict";
  const jobs = paths.map((path,id) => ({id, path, control:controls[id]}));
  const workers = [], finished = new Set();
  let timer, fallback = false, stopped = false;
  const terminate = () => workers.splice(0).forEach(worker => worker.terminate());
  function stop() {
    stopped = true;
    clearTimeout(timer);
    terminate();
  }
  function record({id, rows}) {
    if (stopped || finished.has(id)) return;
    finished.add(id);
    if (finished.size === jobs.length) stop();
    complete(id, rows, finished.size);
  }

  function onMainThread() {
    if (fallback || stopped) return;
    fallback = true;
    terminate();
    const pending = jobs.filter(job => !finished.has(job.id));
    let task;
    function tick() {
      if (stopped) return;
      const job = pending[0];
      try {
        task ||= Experiment.pairs(input, job.path, settings, job.control);
        const result = task.next();
        if (result.done) {
          record({id:job.id, rows:result.value});
          pending.shift();
          task = null;
        }
        if (pending.length) timer = setTimeout(tick, 0);
      } catch (err) { stop(); fail(err); }
    }
    timer = setTimeout(tick, 0);
  }

  let url;
  try {
    const scripts = ["policy-engine", "experiment-engine"].map(id => document.getElementById(id).textContent);
    url = URL.createObjectURL(new Blob([scripts.join("\n")], {type:"text/javascript"}));
    const count = Math.min(3, Math.max(1, (navigator.hardwareConcurrency || 2) - 1), jobs.length);
    for (let i = 0; i < count; ++i) {
      const worker = new Worker(url);
      workers.push(worker);
      worker.onmessage = event => { if (!fallback) record(event.data); };
      worker.onerror = event => { event.preventDefault(); onMainThread(); };
      worker.postMessage({input, settings, jobs:jobs.filter(job => job.id % count === i)});
    }
  } catch { onMainThread(); }
  finally { if (url) URL.revokeObjectURL(url); }
  return stop;
}

function createLab(ui, bundle) {
  "use strict";
  const {$, icon, fmt, dollars, signed, pct, dot, colors, names, scenarios, pad, line} = ui;
  const {models, report, league:{actors, tapes, horizons}} = bundle;
  const {config:{market:base, steps}, seeds} = report;
  const input = {models, actors, tapes, base, horizons};
  const markets = Object.keys(tapes);
  const paths = markets.flatMap(market => tapes[market].map((_,index) => ({market,index})));
  const control = Experiment.standard(base);
  const presets = {delay:{delay:1}, refill:{refill:25}, crossing:{crossing:false}, rule:{rule:true},
    horizon:{delay:1,refill:25,horizon:true}, blend:{delay:1,refill:25,mix:"adaptive"}};
  const metrics = {net:"Net return", drawdown:"Max drawdown", cost:"Trading costs"};
  const baselines = new Map(), cache = new Map();
  const keyFor = s => Object.keys(control).map(key => s[key]).join("/");
  const indexFor = (market, i) => paths.findIndex(p => p.market === market && p.index === i);
  let active, baseline, stop, results, completed = 0, selected = 0, seat = 6, fit = 0, metric = "net";
  let rows, usable = false;
  const benefit = d => metric === "net" ? d : -d;
  const units = d => metric === "cost" ? dollars(d) : metric === "net" ? signed(d) : pct(d);
  const tone = d => Math.abs(d) < 1e-10 ? "" : benefit(d) > 0 ? "up" : "down";
  const nameFor = i => i === 6 ? Experiment.trader(active) : names[i];
  const pathLabel = i => scenarios[paths[i].market][0] + " · Path " + pad(paths[i].index+1);
  const change = value => {
    const v = Math.abs(value) < 1e-10 ? 0 : value;
    const suffix = metric === "cost" ? "" : " pp";
    const n = Math.abs(v) * (metric === "cost" ? 1 : 100);
    const abs = metric === "cost" ? "$" : "";
    const sign = v < 0 ? "−" : v > 0 ? "+" : "";
    if (n > 0 && n < .005) return n < .0005 ? "≈" + abs + "0.00" + suffix : sign + abs + fmt(n,3) + suffix;
    return sign + abs + fmt(n) + suffix;
  };
  const mean = (items, key) => Experiment.mean(items.map(row => row[key]));
  const describe = settings => [
    settings.delay && "Orders fill one step later",
    settings.depth !== 100 && settings.depth + "% of original depth",
    settings.fee !== control.fee && settings.fee + " bp fee",
    !settings.crossing && "No internal matching",
    settings.refill < 100 && "25% refill",
  ].filter(Boolean).join(" · ") || "Same as control";

  function initializeMap() {
    $("lab-map").innerHTML = markets.map(market => {
      const cells = tapes[market].map((_,i) => {
        const id = indexFor(market,i);
        return `<button class="lab-cell" data-cell="${id}" aria-label="${pathLabel(id)}" disabled>${pad(i+1)}</button>`;
      }).join("");
      return `<div class="lab-row">
        <span>${scenarios[market][0]}</span>
        <div class="lab-tiles">${cells}</div>
        <span class="lab-average" id="lab-avg-${market}">—</span>
      </div>`;
    }).join("");
  }
  initializeMap();
  const cells = Array.from($("lab-map").querySelectorAll("button"));

  // A tile always represents a path, after averaging its paired training fits.
  // A fixed scale while streaming avoids implying early results are final.
  function paint(i, d, scale) {
    const cell = cells[i];
    const ratio = Math.min(1, Math.sqrt(Math.abs(d.delta) / scale));
    const color = tone(d.delta);
    cell.style.setProperty("--level", Math.round(16+81*ratio) + "%");
    cell.className = "lab-cell " + (color || "flat");
    cell.classList.toggle("bright", !!color && ratio > (color === "up" ? .47 : .66));
    const label = `${pathLabel(i)}, ${metrics[metric]}. Control ${units(d.before)}, test ${units(d.after)}, change ${change(d.delta)}`;
    cell.setAttribute("aria-label", label);
    cell.title = label;
    cell.disabled = !usable;
    cell.setAttribute("aria-pressed", i === selected && usable);
    cell.tabIndex = i === selected ? 0 : -1;
  }

  function summarize() {
    $("lab-seat").value = seat;
    $("lab-dot").innerHTML = dot(colors[seat]);
    for (const b of $("lab-metric").children) b.setAttribute("aria-pressed", b.dataset.stat === metric);
    $("lab-measure").textContent = metrics[metric];
    const compare = $("lab-compare");
    compare.href = active.mix === "adaptive" ? "#liquidity?test=blend" : active.horizon ? "#liquidity" : "#research";
    $("lab-stat").textContent = "Mean change in " + metrics[metric].toLowerCase();
    $("lab-path-stat").textContent = metrics[metric];
    const table = names.map((_,i) => results.map(group => Experiment.difference(group,i,metric)));
    rows = table[seat];
    const avg = mean(rows,"delta");
    const scale = Math.max(1e-10,...rows.map(r => Math.abs(r.delta)));
    $("lab-mean").textContent = change(avg);
    $("lab-mean").className = tone(avg);
    const count = t => rows.filter(row => tone(row.delta) === t).length;
    const better = count("up"), worse = count("down"), same = rows.length - better - worse;
    $("lab-tally").innerHTML = `<span><b class="up">${better}</b> better</span>
      ${same ? `<span>${same} tied</span>` : ""}<span><b class="down">${worse}</b> worse</span>`;
    for (const market of markets) {
      const block = rows.filter((_,i) => paths[i].market === market);
      const delta = mean(block, "delta");
      const label = $("lab-avg-" + market);
      label.textContent = change(delta);
      label.className = "lab-average " + tone(delta);
      label.title = "Mean change across " + block.length + " paths";
    }
    rows.forEach((row,i) => paint(i,row,scale));
    $("lab-board").innerHTML = [6,0,1,2,3,4,5].map(i => {
      const values = table[i], delta = mean(values, "delta");
      return `<button class="lab-data" data-trader="${i}" aria-pressed="${seat === i}">
        <span>${dot(colors[i])}${nameFor(i)}</span><span>${units(mean(values, "before"))}</span>
        <span>${units(mean(values,"after"))}</span><span class="${tone(delta)}">${change(delta)}</span></button>`;
    }).join("");
    $("lab-interpret").textContent = (metric === "net"
      ? "Higher returns are better. "
      : metric === "drawdown" ? "Smaller peak-to-trough losses are better. " : "Lower costs are better. ") +
      (metric === "cost" ? "Costs include all fees, spread and impact." : "Changes are in percentage points (pp).") +
      (Experiment.replacement(active) ? " Only the seventh policy changes. All traders can respond." : "");
    $("lab-inspect").hidden = false;
    inspect();
  }

  function readout(i) {
    if (!usable) return;
    $("lab-readout").innerHTML = `${pathLabel(i)} <b class="${tone(rows[i].delta)}">${change(rows[i].delta)}</b>`;
  }
  function inspect() {
    cells.forEach((b,i) => {
      b.setAttribute("aria-pressed", i === selected);
      b.tabIndex = i === selected ? 0 : -1;
    });
    readout(selected);
    $("lab-path").textContent = pathLabel(selected);
    $("lab-fits").innerHTML = results[selected].map((pair,i) => {
      const d = Experiment.difference([pair], seat, metric);
      return `<button class="lab-data" data-fit="${i}" aria-pressed="${i===fit}">
        <span>${seeds[i]}</span><span>${units(d.before)}</span><span>${units(d.after)}</span>
        <span class="${tone(d.delta)}">${change(d.delta)}</span></button>`;
    }).join("");
    const {market,index} = paths[selected];
    $("lab-replay").href = DemoLinks.make("replay", {market, path:index+1, seed:seeds[fit],
      seat:seat+1, solo:true, view:metric === "drawdown" ? "drawdown" : "equity", ...active}, control);
    $("lab-replay").innerHTML = "Replay seed " + seeds[fit] + icon("arrow");
    if (!$("lab").hidden) DemoLinks.replace(hash());
    chart();
  }

  function chart() {
    if (!usable || $("lab").hidden) return;
    const width = $("lab-lines").clientWidth;
    if (!width) return;
    const data = [baseline, active].map(s =>
      Experiment.replay(input, paths[selected], fit, s).map(f => f.accounts[seat].nav));
    const lo = Math.min(...data.flat()), hi = Math.max(...data.flat());
    const x = t => 70 + t / steps * (width-92);
    const y = v => 12 + 157*(hi-v) / Math.max(1e-8,hi-lo);
    const color = colors[seat];
    const title = `${nameFor(seat)} · Seed ${seeds[fit]}`;
    $("lab-legend").innerHTML = `<span>${title} · Equity</span><span>Control ${dollars(data[0].at(-1),0)}</span>
      <span style="--trader:${color}">Test ${dollars(data[1].at(-1),0)}</span>`;
    const svg = $("lab-lines");
    svg.setAttribute("aria-label", `${title}. Final equity in control ${dollars(data[0].at(-1))} and test ${dollars(data[1].at(-1))}`);
    let content = "";
    for (let i=0; i<=4; i++) {
      const v = lo + i * (hi-lo)/4;
      const t = Math.round(steps * i / 4);
      content += `<path d="M70 ${y(v)}H${width-22}" stroke="#30343b" stroke-dasharray="3 4"/>
        <text x="58" y="${y(v)+4}" text-anchor="end">${dollars(v,0)}</text>
        <text x="${x(t)}" y="193" text-anchor="middle">${t}</text>`;
    }
    svg.innerHTML = content + `<path fill="none" stroke="${color}" stroke-width="2.3" d="${line(data[1],x,y)}"/>
      <path fill="none" stroke="#e1e6ee" stroke-width="1.5" stroke-dasharray="4 4" d="${line(data[0],x,y)}"/>
      <circle cx="${x(steps)}" cy="${y(data[1].at(-1))}" r="3.5" fill="${color}"/>`;
  }

  function updateExport() {
    if (!$("lab").hidden) $("export").disabled = !usable;
  }
  function done() {
    usable = true;
    stop = null;
    $("lab-progress").hidden = true;
    $("lab-message").textContent = `Finished ${paths.length} paths across ${seeds.length} training seeds.`;
    $("lab-content").setAttribute("aria-busy","false");
    $("lab-seat").disabled = false;
    for (const b of $("lab-metric").children) b.disabled = false;
    updateExport();
    summarize();
  }
  function interrupt(err) {
    stop?.();
    stop = null;
    if (err) console.error(err);
    $("lab-count").textContent = err ? "Unable to finish" : `Stopped at ${completed} of ${paths.length} paths`;
    $("lab-message").textContent = $("lab-count").textContent;
    $("lab-stop").textContent = "Run again";
    $("lab-content").setAttribute("aria-busy","false");
  }

  function run(s) {
    stop?.();
    if (!horizons) { s.horizon = false; s.mix = "none"; }
    active = s;
    baseline = Experiment.reference(base, s);
    const key = keyFor(s), baselineKey = keyFor(baseline);
    if (!baselines.has(baselineKey)) {
      if (baselines.size >= 5) baselines.delete(baselines.keys().next().value);
      baselines.set(baselineKey, cache.get(baselineKey)?.map(pairs => pairs.map(p => p.after)) || []);
    }
    const controls = baselines.get(baselineKey);
    for (const b of $("lab-presets").children) {
      b.setAttribute("aria-pressed", keyFor({...control,...presets[b.dataset.test]}) === key);
    }
    $("lab-seat").innerHTML = [6,0,1,2,3,4,5].map(i => `<option value="${i}">${nameFor(i)}</option>`).join("");
    $("lab-seat").value = seat;
    $("lab-dot").innerHTML = dot(colors[seat]);
    const policy = Experiment.replacement(active);
    $("lab-control").textContent = policy
      ? Experiment.trader(baseline) + " · " + (describe(baseline) === "Same as control" ? "Original market" : describe(baseline))
      : "Immediate fills · 100% depth · 2 bp fee · Full refill · Matching on";
    $("lab-change").textContent = policy ? nameFor(6) + " · Same market rules" : describe(active);
    if (cache.has(key)) {
      results = cache.get(key);
      return done();
    }
    usable = false;
    completed = 0;
    results = [];
    updateExport();
    $("lab-seat").disabled = true;
    for (const b of $("lab-metric").children) {
      b.disabled = true;
      b.setAttribute("aria-pressed", b.dataset.stat === metric);
    }
    $("lab-progress").hidden = false;
    $("lab-inspect").hidden = true;
    $("lab-content").setAttribute("aria-busy","true");
    $("lab-message").textContent = "Running paired experiments";
    $("lab-stop").textContent = "Stop";
    $("lab-meter").max = paths.length;
    $("lab-meter").value = 0;
    $("lab-count").textContent = `0 of ${paths.length} paths`;
    $("lab-stat").textContent = "Comparing " + seeds.length + " training seeds";
    $("lab-mean").textContent = "—";
    $("lab-mean").className = "";
    $("lab-tally").textContent = "";
    $("lab-measure").textContent = metrics[metric];
    $("lab-readout").textContent = "Comparing paired outcomes";
    $("lab-interpret").textContent = "Full results appear after all paths finish.";
    $("lab-board").innerHTML = [6,0,1,2,3,4,5].map(i => `<div class="lab-data"><span>${dot(colors[i])}${nameFor(i)}</span>
      <span>—</span><span>—</span><span>—</span></div>`).join("");
    for (const market of markets) {
      const el = $("lab-avg-" + market);
      el.textContent = "—";
      el.className = "lab-average";
    }
    cells.forEach((b,i) => {
      b.disabled = true;
      b.className = "lab-cell";
      b.title = "";
      b.setAttribute("aria-label",pathLabel(i));
      b.removeAttribute("aria-pressed");
    });
    stop = runExperiment(input, paths, active, controls, (id, pairs, count) => {
      completed = count;
      results[id] = pairs;
      controls[id] ||= pairs.map(p => p.before);
      $("lab-meter").value = completed;
      $("lab-count").textContent = `${completed} of ${paths.length} paths`;
      paint(id, Experiment.difference(pairs,seat,metric), metric === "cost" ? 30 : .06);
      if (completed === paths.length) {
        if (cache.size >= 8) cache.delete(cache.keys().next().value);
        cache.set(key, results);
        done();
      }
    }, interrupt);
  }
  $("lab-stop").onclick = () => stop ? interrupt() : run(active);
  $("lab-presets").onclick = e => {
    const b = e.target.closest("[data-test]");
    if (b) run({...control,...presets[b.dataset.test]});
  };
  $("lab-metric").onclick = e => {
    if (e.target.dataset.stat && usable) { metric = e.target.dataset.stat; summarize(); }
  };
  $("lab-seat").onchange = e => { seat = Number(e.target.value); summarize(); };
  $("lab-board").onclick = e => {
    const b = e.target.closest("[data-trader]");
    if (!b) return;
    seat = Number(b.dataset.trader);
    summarize();
    $("lab-board").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
  $("lab-fits").onclick = e => {
    const b = e.target.closest("[data-fit]");
    if (!b) return;
    fit = Number(b.dataset.fit);
    inspect();
    $("lab-fits").children[fit].focus({preventScroll:true});
  };
  $("lab-map").onmouseover = e => { if (e.target.dataset.cell) readout(Number(e.target.dataset.cell)); };
  $("lab-map").onmouseleave = () => readout(selected);
  $("lab-map").onclick = e => {
    if (e.target.dataset.cell && usable) { selected = Number(e.target.dataset.cell); inspect(); }
  };
  $("lab-map").onkeydown = e => {
    if (!e.target.dataset.cell || !usable) return;
    const columns = matchMedia("(max-width: 590px)").matches ? 6 : tapes[markets[0]].length;
    const shift = {ArrowUp:-columns, ArrowDown:columns, ArrowLeft:-1, ArrowRight:1}[e.key];
    if (!shift) return;
    e.preventDefault();
    if (cells[selected+shift]) {
      selected += shift;
      inspect();
      cells[selected].focus();
    }
  };
  function extreme(sign) {
    const changes = rows.map(r => sign*benefit(r.delta));
    selected = changes.indexOf(Math.max(...changes));
    inspect();
  }
  $("lab-best").onclick = () => extreme(1);
  $("lab-worst").onclick = () => extreme(-1);

  function sliders() {
    for (const name of ["fee","depth"]) {
      const el = $("lab-"+name);
      el.style.setProperty("--progress",pct((el.value-el.min)/(el.max-el.min)));
      $("lab-"+name+"-output").textContent = el.value + (name === "depth" ? "%" : " bp");
    }
  }
  function fill(s) {
    $("lab-fee").value = s.fee;
    $("lab-depth").value = s.depth;
    $("lab-slow").checked = s.refill === 25;
    for (const name of ["delay","crossing","rule"]) $("lab-"+name).checked = !!s[name];
    $("lab-policy").value = s.horizon ? "horizon" : s.mix === "none" ? "regime" : s.mix;
    policyOptions();
    sliders();
  }
  function policyOptions() {
    const blended = Experiment.policy($("lab-policy").value).mix !== "none";
    $("lab-rule").disabled = blended;
    if (blended) $("lab-rule").checked = false;
  }
  $("lab-policy").onchange = policyOptions;
  $("lab-fee").oninput = $("lab-depth").oninput = sliders;
  $("lab-custom").onclick = () => { fill(active); $("lab-dialog").showModal(); };
  $("lab-close").onclick = () => $("lab-dialog").close();
  $("lab-reset").onclick = () => fill(control);
  $("lab-form").onsubmit = e => {
    e.preventDefault();
    $("lab-dialog").close();
    run({delay:Number($("lab-delay").checked), fee:Number($("lab-fee").value), depth:Number($("lab-depth").value),
      crossing:$("lab-crossing").checked, rule:$("lab-rule").checked, ...Experiment.policy($("lab-policy").value),
      refill:$("lab-slow").checked ? 25 : 100});
  };

  function show(params) {
    if (params) {
      const market = DemoLinks.pick(params,"market",markets,markets[0]);
      selected = indexFor(market, DemoLinks.number(params,"path",1,tapes[market].length,1) - 1);
      metric = DemoLinks.pick(params,"metric",Object.keys(metrics),"net");
      seat = DemoLinks.number(params,"seat",1,names.length,7)-1;
      fit = DemoLinks.model(params,seeds);
      return run(DemoLinks.execution(params,base));
    }
    if (!active) return run({...control,...presets.delay});
    updateExport();
    chart();
  }
  function hash() {
    const {market,index} = paths[selected];
    return DemoLinks.make("lab",{market, path:index+1, seed:seeds[fit], seat:seat+1, metric, ...active},control);
  }
  return {show, hash, resize:chart, exportRows:() => Experiment.csv(paths,results,active,seeds,names,base)};
}
