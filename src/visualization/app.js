(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const bundle = JSON.parse($("bundle").textContent);
  const {models, report, training, league} = bundle;
  const {config, seats:originalSeats, seeds} = report;
  let {tapes, events} = bundle, seats = originalSeats;
  document.body.classList.toggle("expanded", !!league);
  document.body.classList.toggle("has-horizon", !!league?.horizons);
  const {steps, assets} = config;
  const base = config.market;
  const start = base.initial_wealth;
  const colors = [league ? "#56d6cc" : "#c0f76b", "#b49aff", "#67baff", "#ff9386", "#ffbf69", "#a0acba", "#c0f76b"];
  const assetColors = ["#68bbff", "#b397ff", "#ffa97d", "#8adec4", "#dd8ede"];
  const assetNames = Array.from({length: assets}, (_, j) => "Asset " + String.fromCharCode(65 + j));
  const symbols = ["growth", "shield", "momentum", "reverse", "adaptive", "hold", "regime"];
  const descriptions = [
    "Learns to maximize the compound growth of the portfolio.",
    "Learns to grow the account while penalizing large negative steps.",
    "Buys after recent gains and sells after losses using a fast moving average.",
    "Trades against the same recent moves used by Momentum.",
    "Uses a rolling estimate of whether recent moves will persist or reverse.",
    "Keeps the original allocation untouched, including its cash balance.",
    "Estimates when price moves will persist or reverse. It accounts for execution delay and filters out weak orders.",
  ];
  const scenarios = {
    rotation: ["Regime shifts", "Prices alternate between trends and reversals."],
    trend: ["Trending", "Recent price changes tend to persist."],
    reversal: ["Mean reversion", "Recent price changes tend to reverse."],
    shock: ["Flash crash", "A sudden sell-off drains liquidity and raises volatility."],
    noise: ["Pure noise", "Prices have no predictable drift. Trading still costs money."],
  };
  const icons = {
    lab: "M9 3h6m-5 0v6l-7 10q-1 2 2 2h14q3 0 2-2L14 9V3M7 14h10",
    clock: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2",
    depth: "M3 6l9-4 9 4-9 4-9-4zM3 12l9 4 9-4M3 18l9 4 9-4",
    fee: "M4 20L20 4M9 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0M21 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    link: "M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-2 2m3 6a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l2-2",
    game: "M8 7h8q4 0 5 6l1 5q-1 4-5 0l-2-2H9l-2 2q-4 4-5 0l1-5q1-6 5-6z M6 12h4M8 10v4m7-2h.1m2-2h.1",
    help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9q0-3 3-3t3 3q0 2-2 3t-1 2m0 3h.1",
    regime: "M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M12 3v4m0 10v4M3 12h4m10 0h4m-12 2 2-4 4-2-2 4z",
    arrow: "M4 12h16m-6-6 6 6-6 6",
    shuffle: "M3 6h2c7 0 7 12 14 12h2m-3-3 3 3-3 3M3 18h2q3 0 5-4m4-5q2-3 5-3h2m-3-3 3 3-3 3",
    code: "M9 3 6 21M18 3l-3 18M3 9h18M2 15h18",
    repeat: "M4 12a8 8 0 1 1 2 6M4 5v7h7",
    check: "m4 13 5 5L20 6",
    eye: "M2 12q10-16 20 0-10 16-20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    chart: "M3 3v18h18 M6 15l4-5 4 3 6-8",
    bars: "M4 20v-8h3v8z M11 20V4h3v16z M18 20V8h3v12z",
    book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    wave: "M2 12h4l3-8 5 16 3-8h5",
    left: "m15 6-6 6 6 6", right: "m9 6 6 6-6 6",
    rewind: "M5 5v14m14 0L9 12l10-7z",
    play: "m6 4 13 8-13 8z", pause: "M6 4h4v16H6zM14 4h4v16h-4z",
    focus: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4M8 12h8m-4-4v8",
    sliders: "M3 7h3m4 0h11M3 17h11m4 0h3M6 7a2 2 0 1 0 4 0 2 2 0 0 0-4 0m8 10a2 2 0 1 0 4 0 2 2 0 0 0-4 0",
    bolt: "M13 2 4 14h7l-1 8 10-13h-8z", close: "M6 6l12 12M6 18 18 6",
    growth: "m3 17 6-7 4 4 8-9m-7 0h7v7",
    shield: "M12 2q5 4 9 4 0 12-9 16Q3 18 3 6q4 0 9-4Z M8 12l3 3 5-6",
    momentum: "m4 18 6-6-6-6m9 12 6-6-6-6",
    reverse: "M4 9q5-9 14-3l2 3m-5 0h5V4M20 15q-5 9-14 3l-2-3m5 0H4v5",
    adaptive: "M2 15h3l4-9 6 12 4-9h3", hold: "M3 8h18v12H3zM8 8V5h8v3M3 13h18m-9-1v3",
  };
  const icon = name => `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[name]}"/></svg>`;
  const dot = color => `<i class="dot" style="--color:${color}"></i>`;
  const emblem = i => `<span class="emblem" style="--color:${colors[i]}">${icon(symbols[i])}</span>`;
  const fmt = (x, digits = 2) => x.toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits});
  const dollars = (x, digits = 2) => "$" + fmt(x, digits);
  const pct = (x, digits = 2) => fmt(100 * x, digits) + "%";
  const signed = (x, suffix = "%") => (x >= 0.00005 ? "+" : "") + fmt(Math.abs(x) < .00005 ? 0 : 100 * x) + suffix;
  const tone = value => value < -0.00005 ? "down" : value > 0.00005 ? "up" : "";
  const pad = n => String(n).padStart(2, "0");
  const options = Object.entries(scenarios).map(([key, pair]) => `<option value="${key}">${pair[0]}</option>`).join("");
  document.querySelectorAll("[data-icon]").forEach(el => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
  $("scenario").innerHTML = $("test-scenario").innerHTML = options;
  $("model").innerHTML = seeds.map((n, i) => `<option value="${i}">Seed ${n}</option>`).join("");
  $("scrub").max = steps;
  const defaults = () => ({model:0, fee:base.fee_bps, depth:100, shared:true, shock:false,
    expanded:!!league, delay:0, crossing:true, rule:false, refill:100, horizon:false, mix:"none"});
  const shockStep = Math.max(1, Math.round(steps * 0.6));
  let settings = defaults();
  let market = "rotation", path = 0, seat = league ? 6 : 0, step = steps, view = "equity", outcome = "crash";
  let frames, reference, timer, page = "replay", solo = false, layout;
  const last = () => frames[step];
  const account = () => last().accounts[seat];
  const marketName = () => scenarios[market][0];

  const comparePolicy = () => settings.expanded && Experiment.replacement(settings);
  const referenceName = () => comparePolicy() ? Experiment.trader(Experiment.reference(base,settings)) + " in seat 7" : "Default settings";
  function descriptionFor(i) {
    if (i !== 6) return descriptions[i];
    if (settings.mix === "adaptive") return "Gives more weight to Horizon PPO as trends become more likely relative to reversals.";
    if (settings.mix === "equal") return "Averages Regime PPO and Horizon PPO before applying the order threshold.";
    if (settings.rule) return settings.horizon ? "Trades the four-move forecast without a learned correction." :
      "Acts on the filtered forecast alone. The learned correction is off.";
    if (settings.horizon) return "Forecasts up to four moves after execution. Trained with both slow and full liquidity refill.";
    return descriptions[i];
  }

  function recalculate() {
    pause();
    const {fee, depth, shared, model, shock, expanded, delay, crossing, rule, horizon, refill} = settings;
    ({tapes, events} = expanded ? league : bundle);
    seats = expanded ? league.report.seats.slice() : originalSeats;
    if (expanded) seats[6] = Experiment.trader(settings);
    if (seat >= seats.length) seat = 0;
    path %= tapes[market].length;
    $("timing").hidden = !expanded;
    $("regime").hidden = !expanded;
    $("ranks").classList.toggle("seven", expanded);
    for (const button of $("timing").children) button.setAttribute("aria-pressed", Number(button.dataset.delay) === delay);
    const cfg = {...base, fee_bps: fee, depth: base.depth * depth / 100, shared};
    const source = tapes[market][path];
    const alternative = market === "shock" && outcome !== "crash";
    const prices = alternative ? events[outcome][path] : source.prices;
    const tape = Engine.stress({prices, depth:source.depth}, shockStep, shock ? 0.08 : 0);
    const challenger = expanded ? (horizon ? league.horizons : league.actors)[model] : null;
    const options = {challenger, delay, crossing:expanded && crossing, rule, horizon, refill:refill/100,
      mix:settings.mix, partner:league?.horizons?.[model]};
    frames = Engine.simulate(tape, models[model], cfg, options);
    if (comparePolicy()) {
      reference = Engine.simulate(tape, models[model], cfg,
        {...options, challenger:league.actors[model], rule:false, horizon:false, mix:Experiment.reference(base,settings).mix});
    } else {
      reference = alternative || shock || depth !== 100 || !shared || fee !== base.fee_bps || delay || refill < 100 || (expanded && !crossing)
        ? Engine.simulate(tapes[market][path], models[model], base, {challenger}) : null;
    }
    $("path-label").textContent = "Path " + pad(path + 1);
    $("scenario-caption").textContent = market === "shock"
      ? "Change the price jump while holding the other market shocks fixed." : scenarios[market][1];
    $("event-settings").hidden = market !== "shock";
    $("event-label").textContent = "Jump at step " + events.steps[path];
    document.querySelectorAll("[data-outcome]").forEach(b => b.setAttribute("aria-pressed", b.dataset.outcome === outcome));
    const changes = [
      league && !expanded && "Original six traders",
      model > 0 && "Seed " + seeds[model],
      delay && "Orders fill one step later",
      expanded && !crossing && shared && "No internal matching",
      expanded && refill < 100 && "25% refill",
      comparePolicy() && seats[6] + " in seat 7",
      fee !== base.fee_bps && fee + " bp fee",
      depth !== 100 && depth + "% depth",
      !shared && "Separate books",
      shock && "−8% shock at step " + shockStep,
    ].filter(Boolean);
    $("changes").hidden = !changes.length;
    $("changes").innerHTML = changes.map(x => `<span>${x}</span>`).join("") + '<button>Reset changes</button>';
    $("shock").setAttribute("aria-pressed", shock);
    $("shock").innerHTML = icon("bolt") + (shock ? "Undo shock" : "Inject shock");
    $("shock").title = "Apply an 8% drop across all assets at step " + shockStep + ", then reduce depth for eight steps";
    $("live").textContent = marketName() + ", path " + (path + 1) + ". " + changes.join(", ");
    render();
  }

  function series() {
    if (view === "prices") return assetNames.map((name, j) => ({
      name, color: assetColors[j], data: frames.map(f => f.prices[j]),
    }));
    const rows = seats.map((name, i) => ({
      name, color: colors[i], data: frames.map(f => view === "equity" ? f.accounts[i].nav : -f.accounts[i].dd),
    })).filter((_, i) => !solo || i === seat);
    if (reference) rows.push({
      name: referenceName(), color: "#eff3fa", compare: true,
      data: reference.map(f => view === "equity" ? f.accounts[seat].nav : -f.accounts[seat].dd),
    });
    return rows;
  }

  function line(points, x, y) {
    return points.map((value, t) => (t ? "L" : "M") + x(t).toFixed(2) + "," + y(value).toFixed(2)).join("");
  }

  let flowAsset = 0;
  function drawChart() {
    const flow = view === "flow";
    $("flow").toggleAttribute("hidden", !flow);
    $("chart").toggleAttribute("hidden", flow);
    $("flow-tools").hidden = !flow;
    $("regime").hidden = flow || !settings.expanded;
    $("plot").classList.toggle("auction", flow);
    if (flow) {
      layout = null;
      $("tooltip").hidden = true;
      const data = AuctionView.flows(last(), flowAsset);
      $("focus-label").innerHTML = dot(assetColors[flowAsset]) + assetNames[flowAsset] + ' <span class="dim">/</span> Traded volume';
      $("main-value").textContent = dollars(data.total);
      $("main-change").hidden = false;
      $("main-change").className = "cross-share";
      $("main-change").textContent = data.total > .005 ? pct(data.matched/data.total,1) + " matched" : "No fills";
      $("comparison-label").hidden = true;
      $("flow-capacity").textContent = step ? "Depth " + dollars(last().capacity[flowAsset],0) +
        (settings.shared ? " per side" : " per trader per side") + " · " + dollars(data.unfilled) + " unfilled" : "Advance the market to inspect fills";
      for (const button of $("flow-asset").children) button.setAttribute("aria-pressed", Number(button.dataset.flow) === flowAsset);
      AuctionView.paint($("flow"), data, seat, seats, colors, dollars);
      return;
    }
    const svg = $("chart");
    const w = svg.clientWidth, h = svg.clientHeight;
    if (w < 140 || h < 100) return;
    const rows = series();
    const selected = view === "prices" ? -1 : solo ? 0 : seat;
    const small = w < 470;
    const left = view === "equity" ? (small ? 51 : 60) : 43;
    const right = w - (small ? 10 : 18);
    const top = 17, bottom = h - 29;
    const values = rows.flatMap(r => r.data);
    const low = Math.min(...values), high = Math.max(...values);
    const span = Math.max(high - low, 0.0001);
    const raw = span / 5, power = 10 ** Math.floor(Math.log10(raw));
    const grid = power * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v >= raw / power);
    const min = Math.floor(low / grid) * grid;
    const max = Math.max(min + grid, Math.ceil(high / grid) * grid);
    const x = t => left + (right - left) * t / steps;
    const y = value => top + (max - value) / (max - min) * (bottom - top);
    const tick = v => view === "drawdown" ? pct(v, grid < .01 ? 1 : 0) : dollars(v, grid < 1 ? 1 : 0);
    const baseValue = view === "equity" ? start : view === "prices" ? 100 : 0;
    const highlight = rows[selected]?.color;
    let content = `<defs><linearGradient id="shade" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${highlight || "#fff"}" stop-opacity=".12"/>
      <stop offset="100%" stop-color="${highlight || "#fff"}" stop-opacity="0"/>
      </linearGradient></defs>`;
    for (let k = 0; k <= Math.round((max - min) / grid); k++) {
      const value = min + k * grid;
      content += `<path d="M${left} ${y(value)}H${right}" stroke="#2a2f35" stroke-dasharray="3 4"/>
        <text x="${left - 10}" y="${y(value) + 4}" text-anchor="end">${tick(Math.abs(value) < 1e-7 ? 0 : value)}</text>`;
    }
    const divisions = Math.min(steps, small ? 4 : 6);
    for (let k = 0; k <= divisions; k++) {
      const t = Math.round(k * steps / divisions);
      content += `<text x="${x(t)}" y="${h - 5}" text-anchor="middle">${t}</text>`;
    }
    content += `<path d="M${left} ${y(baseValue)}H${right}" stroke="#858f9b" stroke-opacity=".5" stroke-dasharray="5 4"/>`;
    if (market === "shock") {
      const ex = x(events.steps[path]);
      content += `<path d="M${ex} ${top}V${bottom}" stroke="#e2e9f4" stroke-opacity=".55" stroke-dasharray="4 4"/>
        <text x="${ex-5}" y="${top+4}" text-anchor="end">Event</text>`;
    }
    if (settings.shock) {
      const sx = x(shockStep);
      content += `<path d="M${sx} ${top}V${bottom}" stroke="#ffb578" stroke-opacity=".7" stroke-dasharray="2 3"/>
        <text x="${sx + 5}" y="${top + 3}" style="fill:#ffb578">−8%</text>`;
    }
    const plots = rows.map((r, i) => {
      const active = i === selected, stroke = active ? 2.5 : view === "prices" ? 2 : 1.5;
      const path = line(r.data.slice(0, step + 1), x, y);
      const end = y(r.data[step]);
      const opacity = active || view === "prices" ? 1 : .77;
      const dashed = r.compare ? 'stroke-dasharray="2 4"' : r.name === seats[5] && !active ? 'stroke-dasharray="5 4"' : "";
      return `<g opacity="${opacity}">
        ${active ? `<path fill="url(#shade)" d="${path}L${x(step)} ${bottom}H${left}Z"/>` : ""}
        <path d="${path}" stroke="${r.color}" fill="none" stroke-width="${stroke}" stroke-linejoin="round" stroke-linecap="round" ${dashed}/>
        ${active ? `<circle cx="${x(step)}" cy="${end}" r="8" fill="${r.color}" opacity=".19"/>` : ""}
        <circle cx="${x(step)}" cy="${end}" r="${active ? 4.5 : 2.5}" fill="${r.color}" stroke="#13161a" stroke-width="1.3"/></g>`;
    });
    if (selected >= 0) plots.push(plots.splice(selected, 1)[0]);
    if (step < steps) content += `<path d="M${x(step)} ${top}V${bottom}" stroke="#7e8791" stroke-dasharray="3 3"/>`;
    svg.innerHTML = content + plots.join("") + '<g id="crosshair"></g>';
    svg.setAttribute("aria-label", (view === "prices" ? "Asset prices" : "Portfolio " + view) + " through step " + step);
    layout = {rows, left, right, x, y, w, h, top, bottom};
    $("tooltip").hidden = true;
  }

  $("flow-asset").onclick = e => {
    if (e.target.dataset.flow !== undefined) { flowAsset = Number(e.target.dataset.flow); drawChart(); }
  };
  const inspectParty = e => {
    const node = e.target.closest("[data-party]");
    if (node) { seat = Number(node.dataset.party); inspectTrade(step, flowAsset); }
  };
  $("flow").onclick = inspectParty;
  $("flow").onkeydown = e => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inspectParty(e); }
  };

  function pointAt(event) {
    const local = event.clientX - $("chart").getBoundingClientRect().left;
    const {left, right} = layout;
    return Math.min(steps, Math.max(0, Math.round((local - left) * steps / (right - left))));
  }

  $("chart").onpointermove = event => {
    if (!layout || timer) return;
    const {rows, x, y, top, bottom, w} = layout;
    const t = Math.min(step, pointAt(event));
    const tip = $("tooltip");
    $("crosshair").innerHTML = `<path d="M${x(t)} ${top}V${bottom}" stroke="#8a939d" stroke-dasharray="4 4"/>` +
      rows.map(r => `<circle cx="${x(t)}" cy="${y(r.data[t])}" r="3.5" fill="${r.color}" stroke="#14171c"/>`).join("");
    tip.innerHTML = `<span class="dim">Step ${t}</span>` + rows.map(r =>
      `<div>${dot(r.color)}${r.name}<strong>${view === "drawdown" ? pct(r.data[t]) : dollars(r.data[t])}</strong></div>`
    ).join("");
    tip.hidden = false;
    tip.style.top = "10px";
    tip.style.left = Math.max(0, x(t) + 208 > w ? x(t) - 204 : x(t) + 12) + "px";
  };
  $("chart").onpointerleave = () => {
    $("tooltip").hidden = true;
    if ($("crosshair")) $("crosshair").innerHTML = "";
  };
  $("chart").onclick = e => { if (layout) setStep(pointAt(e)); };

  function showValue() {
    const a = account();
    const change = a.nav / start - 1;
    const priceView = view === "prices";
    $("focus-label").innerHTML = priceView ? "Asset prices" : dot(colors[seat]) + seats[seat] +
      '<span class="dim">/</span><span class="sub">' + (view === "equity" ? "Equity" : "Drawdown") + "</span>";
    $("main-change").hidden = priceView;
    $("comparison-label").hidden = !reference || priceView;
    if (reference && !priceView) {
      const baseline = reference[step].accounts[seat];
      const difference = view === "equity" ? (a.nav - baseline.nav) / start : baseline.dd - a.dd;
      $("comparison-label").innerHTML = `<i></i>${referenceName()} <span class="${tone(difference)}">${signed(difference," pp")} vs. ${comparePolicy() ? "control" : "default"}</span>`;
    }
    $("main-value").classList.toggle("price-labels", priceView);
    if (priceView) {
      $("main-value").innerHTML = assetNames.map((name, j) =>
        `<span>${dot(assetColors[j])}${name} ${dollars(last().prices[j])}</span>`).join("");
    } else {
      $("main-value").textContent = view === "equity" ? dollars(a.nav) : pct(-a.dd);
      $("main-change").className = view === "equity" ? tone(change) : "down";
      $("main-change").textContent = view === "equity" ? signed(change) : "Max " + pct(-a.maxDD);
    }
    document.querySelectorAll("#views button").forEach(button =>
      button.setAttribute("aria-pressed", view === button.dataset.view));
  }

  function spark(i) {
    const amounts = frames.slice(0, step + 1).map(f => f.accounts[i].nav);
    const low = Math.min(...amounts), span = Math.max(1, Math.max(...amounts) - low);
    const path = line(amounts, t => 64 * t / Math.max(1, step), v => 24 - 21 * (v - low) / span);
    return `<svg class="spark" viewBox="0 0 64 27" preserveAspectRatio="none" aria-hidden="true">
      <path d="${path}" fill="none" stroke="${colors[i]}" stroke-width="1.35" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
  }

  function rankSeats() {
    const field = $("rank").value;
    const order = last().accounts.map((a, i) => ({i, v: a[field]}))
      .sort((a, b) => field === "nav" ? b.v - a.v : a.v - b.v);
    const active = document.activeElement?.dataset.seat;
    $("ranks").innerHTML = order.map(({i, v}, idx) => {
      const value = field === "nav" ? v / start - 1 : -v;
      const label = field === "nav" ? signed(value) : field === "cost" ? dollars(v) : pct(value);
      return `<button class="rank" data-seat="${i}" style="--color:${colors[i]}" aria-pressed="${seat === i}" title="${descriptionFor(i)}">
        <span class="rank-num">${idx + 1}</span>${emblem(i)}<span class="trader-name">${seats[i]}</span>
        ${spark(i)}<span class="rank-return ${field === "nav" ? tone(value) : ""}">${label}</span></button>`;
    }).join("");
    if (active !== undefined) document.querySelector(`[data-seat="${active}"]`).focus({preventScroll:true});
    $("solo").setAttribute("aria-pressed", solo);
    $("solo").innerHTML = icon("focus") + (solo ? "Show all" : "Isolate selected");
    $("solo").disabled = view === "prices" || view === "flow";
  }

  function showAccount() {
    const a = account();
    const weights = a.units.map((u, j) => u * last().prices[j] / a.nav).concat(a.cash / a.nav);
    const names = assetNames.concat("Cash");
    const fills = assetColors.slice(0, assets).concat("#828a95");
    const mix = weights.map((w, j) => w > .0001 ?
      `<span style="--color:${fills[j]}; flex:${w}" title="${names[j]} · ${pct(w,1)}"></span>` : "").join("");
    const holdings = weights.map((w, j) =>
      `<div>${dot(fills[j])}${names[j]} <b>${pct(w, 1)}</b></div>`).join("");
    $("account").innerHTML = `<div class="panel-head"><h2>Allocation</h2><span class="inline sub">${dot(colors[seat])}${seats[seat]}</span></div>
      <div class="allocation">${mix}</div><div class="holdings">${holdings}</div>
      <div class="stats"><div>Max drawdown<b>${pct(-a.maxDD)}</b></div><div>Costs<b>${dollars(a.cost)}</b></div>
      <div>Fill rate<b>${a.wanted ? pct(a.filled / a.wanted,1) : "—"}</b></div></div>
      <p class="description">${descriptionFor(seat)}</p>`;
  }

  function tradeRows(limit) {
    const rows = [];
    for (let t = limit; t > 0; t--) {
      for (const trade of frames[t].accounts[seat].trades) {
        if (Math.abs(trade.amount) >= .005) rows.push({t, ...trade});
      }
    }
    return rows;
  }

  function showLedger() {
    $("trader-label").innerHTML = dot(colors[seat]) + seats[seat];
    const mode = $("filter").value;
    const rows = tradeRows(step).filter(x => mode === "all" || (x.amount > 0 ? "buy" : "sell") === mode);
    const html = rows.map(r => `<tr data-step="${r.t}" data-asset="${r.j}">
      <td><button class="trade-link" title="Inspect fill" aria-label="Inspect ${assetNames[r.j]} fill at step ${r.t}">${pad(r.t)}${icon("right")}</button></td><td><span class="asset">${dot(assetColors[r.j])}${assetNames[r.j]}</span></td>
      <td><span class="side ${tone(r.amount)}">${r.amount > 0 ? "Buy" : "Sell"}</span></td>
      <td class="mid-price">${dollars(r.price)}</td><td>${dollars(Math.abs(r.amount))}</td><td>${dollars(r.cost)}</td>
      <td>${pct(r.amount / r.requested, 0)}</td></tr>`).join("");
    $("ledger").innerHTML = rows.length ? `<table><thead><tr><th>Step</th><th>Asset</th><th>Side</th>
      <th class="mid-price">Mid-price</th><th>Filled</th><th>Cost</th><th>Fill rate</th></tr></thead><tbody>${html}</tbody></table>` :
      `<p class="empty">${seat === 5 ? "Buy & hold keeps its starting portfolio throughout the episode." : step === 0 ? "Play the market to see trades." : "No matching fills through this step."}</p>`;
    $("ledger").scrollTop = 0;
  }

  function inspectTrade(t, j) {
    pause();
    render();
    const frame = frames[t], a = frame.accounts[seat], prev = frames[t - 1].accounts[seat];
    const trade = a.trades[j];
    const size = Math.abs(trade.amount), requested = Math.abs(trade.requested);
    const raw = trade.action * prev.nav * base.max_order;
    const fee = size * settings.fee / 10000;
    const spread = (size - Math.abs(trade.crossed)) * base.half_spread_bps / 10000;
    const impact = Math.max(0, trade.cost - fee - spread);
    const pnl = (frame.prices[j] - trade.price) * a.units[j] - trade.cost;
    const direction = amount => amount > 0 ? "Buy" : amount < 0 ? "Sell" : "Hold";
    const sizeLabel = amount => direction(amount) + " " + dollars(Math.abs(amount));
    const row = (label, value) => `<div><dt>${label}</dt><dd>${value}</dd></div>`;
    const prior = Math.tanh(config.ppo.prior_scale * trade.forecast) * prev.nav * base.max_order;
    const referenceOrder = seat < 2 ? row("Rule alone, same balance", sizeLabel(prior)) :
      seat === 6 && frame.mixture ? row("Weight on Horizon PPO",pct(frame.mixture.weight,1)) :
      seat === 6 ? row("Filtered rule alone", sizeLabel(trade.prior * prev.nav * base.max_order)) : "";
    const title = direction(trade.amount) + " " + assetNames[j];
    $("trade-title").textContent = title;
    $("trade-body").innerHTML = `<div class="inline sub">${dot(colors[seat])}${seats[seat]} · Step ${t} · ${marketName()}</div>
      <h3>Order decision</h3><dl>${row("Decision → execution", "Step " + (trade.decided+1) + " → " + t)}${referenceOrder}
      ${row("Strategy order",sizeLabel(raw))}${row("After cash and inventory limits",dollars(requested))}
      ${row("Filled notional at mid",dollars(size) + " · " + pct(size / requested,1))}
      ${settings.expanded && settings.shared && settings.crossing ? row("Of which matched directly", dollars(Math.abs(trade.crossed))) : ""}</dl>
      <h3>Execution</h3><dl>
      ${row("Units at " + dollars(trade.price),fmt(size / trade.price,4))}
      ${row("Trading fee",dollars(fee,3))}${row("Half-spread",dollars(spread,3))}
      ${row("Market impact",dollars(impact,3))}${row("Total costs",dollars(trade.cost,3))}</dl>
      <p class="note">${assetNames[j]} closed at ${dollars(frame.prices[j])}. Including existing holdings and this fill’s costs, it contributed <b class="${tone(pnl)}">${pnl < 0 ? "−" : "+"}${dollars(Math.abs(pnl))}</b> to this step’s change in equity.</p>`;
    $("jump").onclick = () => {
      $("trade-details").close();
      setStep(t);
      $("replay-title").scrollIntoView({block:"start"});
    };
    $("trade-details").showModal();
  }
  $("ledger").onclick = e => {
    const row = e.target.closest("[data-step]");
    if (row) inspectTrade(Number(row.dataset.step), Number(row.dataset.asset));
  };
  $("close-trade").onclick = () => $("trade-details").close();
  $("trade-details").onclick = e => { if (e.target === $("trade-details")) $("trade-details").close(); };

  const regimeLabels = ["Reversal", "Weak signal", "Trend"];
  const stateColors = ["#b49aff", "#a3adbd", "#55d5c2"];
  const decisionStep = () => Math.max(0, step - 1 - settings.delay);
  function showBeliefs() {
    if (!settings.expanded) return;
    const probs = frames[decisionStep()].beliefs;
    const prominent = Math.max(...probs);
    $("beliefs").innerHTML = probs.map((p, j) =>
      `<span class="belief${p === prominent ? " leading" : ""}" style="--color:${stateColors[j]}">
        ${regimeLabels[j]} <strong>${pct(p,0)}</strong>
        <i><b style="width:${pct(p)}"></b></i></span>`).join("");
    $("focus-regime").innerHTML = icon("regime") + seats[6];
  }
  $("focus-regime").onclick = () => { seat = 6; view = "equity"; render(); };
  $("info-close").onclick = () => $("model-info").close();
  $("model-info").onclick = e => { if (e.target === $("model-info")) $("model-info").close(); };
  $("regime").onclick = e => {
    if (e.target.closest("#focus-regime")) return;
    pause(); render();
    $("info-title").textContent = "Reading the market";
    const t = decisionStep(), probs = frames[t].beliefs;
    const label = regimeLabels[probs.indexOf(Math.max(...probs))].toLowerCase();
    const trades = last().accounts[6].trades;
    const command = v => Math.abs(v) < 1e-6 ? "Hold" : (v > 0 ? "Buy " : "Sell ") + pct(Math.abs(v)*base.max_order,1);
    const mix = last().mixture;
    const summary = step <= settings.delay ? '<p>No decision has settled yet. Advance the replay to inspect the orders.</p>' :
      mix ? `<p>For the fills in step ${step}, the trader gave <b>${pct(mix.weight,1)}</b> weight to Horizon PPO.
      ${settings.mix === "adaptive" ? "That is the probability of a trend divided by the combined probabilities of trend and reversal." : "The blend weights both commands equally."}</p>
      <div class="table-scroll"><table><thead><tr><th>Asset</th><th>Regime PPO</th><th>Horizon PPO</th><th>Order</th></tr></thead>
      <tbody>${trades.map((f,j) => `<tr><td>${assetNames[j]}</td><td>${command(mix.short[j])}</td><td>${command(mix.long[j])}</td><td>${command(f.action)}</td></tr>`).join("")}</tbody></table></div>
      <p>The two policies see the same account through step ${t}. Their commands are combined before applying a ${pct(last().band,1)} threshold and rescaling the remainder. These orders precede the cash and inventory checks.</p>` :
      `<p>For the fills in step ${step}, the order was chosen before step ${t+1}. The filter gave the highest weight to <b>${label}</b>. The actor only saw prices through step ${t}.</p>
       <div class="table-scroll"><table><thead><tr><th>Asset</th><th>Forecast</th><th>Rule alone</th><th>Order</th></tr></thead>
       <tbody>${trades.map(f => `<tr><td>${assetNames[f.j]}</td><td>${signed(f.forecast/100)}</td><td>${command(f.prior)}</td>
         <td class="${tone(f.action)}">${command(f.action)}</td></tr>`).join("")}</tbody></table></div>
       <p>The forecast is the estimated log return ${settings.horizon ? "over up to four moves after the fill, ending at the last mark" : settings.delay ? "two steps ahead, after one step of waiting" : "on the next move"}.
       The rule and the policy both skip commands below ${pct(last().band,1)} of full strength, then rescale the rest. Orders are shown as a share of account value before cash and inventory checks.</p>`;
    $("explanation").innerHTML = `<div class="posterior">${probs.map((p,j) =>
      `<span>${dot(stateColors[j])}${regimeLabels[j]} <b>${pct(p,1)}</b></span>`).join("")}</div>
      ${summary}
      <h3>What the filter sees</h3><p>A sequence of moves in the same direction supports a trend. Alternating moves support a reversal. Weak evidence makes small orders harder to justify. These weights are estimates from past prices. The agent never receives the simulator’s regime label.</p>`;
    $("model-info").showModal();
  };

  $("blend-readout").onclick = () => $("regime").click();
  function blendStrip() {
    const mix = last().mixture;
    const el = $("blend-readout");
    el.hidden = !mix;
    if (!mix) return;
    const right = Math.round(100 * mix.weight);
    el.style.setProperty("--short",(100-right)+"%");
    el.innerHTML = `<span>Regime ${100-right}%</span><i></i><span>Horizon ${right}%</span>${icon("help")}`;
    el.setAttribute("aria-label",`Inspect commands, Regime ${100-right}%, Horizon ${right}%`);
  }

  function depthStrip() {
    $("refill-strip").hidden = settings.refill === 100;
    if (settings.refill === 100) return;
    $("refill-assets").innerHTML = assetNames.map((name,j) => {
      const a = last().available?.[j] ?? 1;
      return `<button data-depth="${j}" style="--asset:${assetColors[j]};--depth:${pct(a)}"
        aria-label="Open order flow for ${name}, ${pct(a,1)} of normal depth" title="Open ${name} order flow">
        ${name.slice(-1)} <i></i> ${pct(a,0)}</button>`;
    }).join("");
  }
  $("refill-assets").onclick = e => {
    const button = e.target.closest("[data-depth]");
    if (!button) return;
    flowAsset = Number(button.dataset.depth);
    view = "flow";
    render();
  };
  $("refill-info").onclick = () => {
    pause(); render();
    $("info-title").textContent = "How liquidity recovers";
    $("explanation").innerHTML = `<p>Each bar shows how much of the normal quote was available just before this step’s trades. Select an asset to inspect its fills.</p>
      <p>When orders use up the outside market, the next quote starts at 25% of normal depth. If the market stays quiet, the quote recovers to 44%, then 58%. Each step restores a quarter of what’s missing.</p>
      <p>Matching two traders inside the auction leaves outside depth untouched. The mid-price path stays fixed.</p>`;
    $("model-info").showModal();
  };

  function render() {
    blendStrip();
    depthStrip();
    $("scrub").value = step;
    $("scrub").style.setProperty("--progress", pct(step / steps));
    $("counter").innerHTML = `<b>${pad(step)}</b> / ${steps}`;
    $("play").innerHTML = timer ? icon("pause") + "Pause" : icon("play") + (step === steps ? "Replay" : "Play");
    showValue();
    drawChart();
    rankSeats();
    showBeliefs();
    showAccount();
    showLedger();
  }

  function setStep(t) {
    pause();
    step = Math.min(steps, Math.max(0, t));
    render();
  }
  function pause() {
    clearInterval(timer);
    timer = null;
  }
  function play() {
    if (timer) { pause(); render(); return; }
    if (step >= steps) step = 0;
    timer = setInterval(() => {
      step++;
      if (step >= steps) pause();
      render();
    }, 160 / Number($("speed").value));
    render();
  }
  $("play").onclick = play;
  $("rewind").onclick = () => setStep(0);
  $("speed").onchange = () => { if (timer) { pause(); play(); } };
  $("scrub").oninput = e => setStep(Number(e.target.value));
  $("ranks").onclick = e => {
    const match = e.target.closest("[data-seat]");
    if (match) { seat = Number(match.dataset.seat); if (view === "prices") view = "equity"; render(); }
  };
  $("rank").onchange = rankSeats;
  $("filter").onchange = showLedger;
  $("views").onclick = e => { if (e.target.dataset.view) { view = e.target.dataset.view; render(); } };
  $("solo").onclick = () => { solo = !solo; render(); };
  $("shock").onclick = () => { settings.shock = !settings.shock; recalculate(); };
  $("scenario").onchange = e => { market = e.target.value; outcome = "crash"; recalculate(); };
  $("outcomes").onclick = e => {
    if (e.target.dataset.outcome) { outcome = e.target.dataset.outcome; recalculate(); }
  };
  function changePath(delta) {
    const count = tapes[market].length;
    path = (path + delta + count) % count;
    recalculate();
  }
  $("prev-path").onclick = () => changePath(-1);
  $("next-path").onclick = () => changePath(1);
  $("prev-path").disabled = $("next-path").disabled = tapes[market].length <= 1;
  $("changes").onclick = e => { if (e.target.matches("button")) {
    if (league && !settings.expanded) seat = 6;
    settings = defaults(); recalculate();
  } };
  document.addEventListener("keydown", e => {
    if (page !== "replay" || $("trade-details").open || $("model-info").open || $("drawer").open || e.target !== document.body || e.metaKey || e.altKey || e.ctrlKey) return;
    if (["Space", "ArrowLeft", "ArrowRight"].includes(e.code)) {
      e.preventDefault();
      if (e.code === "Space") play();
      else setStep(step + (e.code === "ArrowLeft" ? -1 : 1));
    }
  });

  function sliders() {
    for (const name of ["fee", "depth"]) {
      const el = $(name);
      el.style.setProperty("--progress", pct((el.value - el.min) / (el.max - el.min)));
      $(name + "-output").textContent = el.value + (name === "depth" ? "%" : " bp");
    }
  }
  function fillForm(s) {
    for (const key of ["model", "fee", "depth"]) $(key).value = s[key];
    $("shared").checked = s.shared;
    $("population").value = s.expanded ? "league" : "original";
    $("crossing").checked = s.crossing;
    $("rule").checked = s.rule;
    $("slow").checked = s.refill < 100;
    $("replay-policy").value = s.horizon ? "horizon" : s.mix === "none" ? "regime" : s.mix;
    optionsVisibility();
    sliders();
  }
  function optionsVisibility() {
    $("league-options").hidden = $("population").value !== "league";
    $("crossing").disabled = $("slow").disabled = !$("shared").checked;
    const kind = $("replay-policy").value;
    $("policy-note").textContent = {
      regime:"Forecast the first move after the fill.",
      horizon:"Forecast up to four moves. Compare with Regime PPO on the same book.",
      adaptive:"Let the filter weight the two forecasts. The dashed line uses an equal blend.",
      equal:"Give each trader half the weight. The dashed line uses Regime PPO.",
    }[kind];
    $("rule").disabled = ["adaptive","equal"].includes(kind);
    if ($("rule").disabled) $("rule").checked = false;
  }
  $("replay-policy").onchange = $("population").onchange = $("shared").onchange = optionsVisibility;
  $("timing").onclick = e => {
    if (e.target.dataset.delay !== undefined) { settings.delay = Number(e.target.dataset.delay); recalculate(); }
  };
  $("settings").onclick = () => { pause(); render(); fillForm(settings); $("drawer").showModal(); };
  $("close").onclick = () => $("drawer").close();
  $("drawer").onclick = e => { if (e.target === $("drawer")) $("drawer").close(); };
  $("reset-settings").onclick = () => fillForm(defaults());
  $("fee").oninput = $("depth").oninput = sliders;
  $("settings-form").onsubmit = e => {
    e.preventDefault();
    const expanded = !!league && $("population").value === "league";
    if (expanded !== settings.expanded) { seat = expanded ? 6 : 0; path = 0; }
    settings = {expanded, delay:expanded ? settings.delay : 0, crossing:$("crossing").checked, rule:expanded && $("rule").checked,
      model: Number($("model").value), fee: Number($("fee").value), depth: Number($("depth").value),
      ...(expanded && league.horizons ? Experiment.policy($("replay-policy").value) : {horizon:false,mix:"none"}),
      refill:expanded && $("shared").checked && $("slow").checked ? 25 : 100,
      shared: $("shared").checked, shock: settings.shock};
    $("drawer").close();
    recalculate();
  };

  function showMix() {
    const weight = Number($("mix").value), share = weight / 100;
    const rest = Object.entries(report.scenarios).filter(([name]) => name !== "shock");
    const average = i => rest.reduce((s, [, group]) => s + group.return[i], 0) / rest.length;
    const result = i => share * report.scenarios.shock.return[i] + (1 - share) * average(i);
    const gap = result(0) - result(4);
    const ci = report.crash_mix_ci?.[weight];
    $("mix-label").textContent = weight + "%";
    $("mix").style.setProperty("--progress", weight + "%");
    $("mix-summary").innerHTML = [0,4].map(i => `<span>${dot(colors[i])}${seats[i]}<b>${signed(result(i))}</b></span>`).join("");
    $("mix-effect").innerHTML = `<span class="sub">Growth minus adaptive</span>
      <strong class="${tone(gap)}">${signed(gap," pp")}</strong>
      <small>${ci ? `95% interval [${fmt(ci[0]*100)}, ${fmt(ci[1]*100)}] pp` : "Single path per scenario"}</small>`;
  }
  $("mix").oninput = showMix;
  $("equal-weight").onclick = () => { $("mix").value = 20; showMix(); };

  function openPath(name) {
    market = name; outcome = "crash"; path = 0; step = steps; seat = 0; view = "equity";
    solo = false; settings = {...defaults(), expanded:false}; $("scenario").value = market;
    recalculate(); location.hash = "replay";
  }
  $("compare-event").onclick = () => openPath("shock");
  $("event-note").textContent = `The event time, background moves and liquidity squeeze are identical across arms. Before the event, Growth PPO held ${pct(report.pre_event_cash[0],1)} cash on average and the adaptive rule held ${pct(report.pre_event_cash[4],1)}. Each row shows mean full-episode returns.`;
  const eventLabels = {crash:"Crash", neutral:"No jump", rally:"Rally"};
  $("events").innerHTML = `<table><thead><tr><th>Price jump</th><th>Growth PPO</th><th>Defensive PPO</th>
      <th>Adaptive rule</th><th>Growth minus adaptive</th><th>95% interval</th></tr></thead><tbody>` +
    Object.entries(report.events).map(([key,r]) => {
      const gap = r.vs_rule[0], ci = r.vs_rule_ci?.[0];
      return `<tr><td>${eventLabels[key]}</td>${[0,1,4].map(i => `<td>${signed(r.return[i])}</td>`).join("")}
        <td class="${tone(gap)}">${signed(gap," pp")}</td>
        <td>${ci ? `[${fmt(ci[0]*100)}, ${fmt(ci[1]*100)}] pp` : "—"}</td></tr>`;
    }).join("") + "</tbody></table>";

  const metricText = {
    return: ["Mean net return", "Change in portfolio value after all costs over a full episode."],
    vs_hold: ["Against buy & hold", "Net return minus the passive account on the same path, in percentage points."],
    vs_rule: ["Against the adaptive rule", "Net return minus the fixed rule that trades the same lagged signal as the learned traders."],
    shared_effect: ["The price of competition", "Shared book minus separate books, with the same prices and policies. Negative values indicate a cost to sharing liquidity."],
    prior_effect: ["Does the rule help?", "Guided PPO minus retrained PPO without the rule starting point. The control still observes the same features. Both trained seats change together."],
  };
  if (!report.scenarios.rotation.prior_effect) $("metric").querySelector('[value="prior_effect"]').remove();

  function renderBenchmark() {
    const seats = originalSeats;
    const name = $("test-scenario").value, metric = $("metric").value;
    const data = report.scenarios[name], means = data[metric], ci = data[metric + "_ci"];
    const suffix = metric === "return" ? "%" : " pp";
    const indices = (metric === "prior_effect" ? [0, 1] : seats.map((_, i) => i)).sort((a,b) => means[b] - means[a]);
    const bounds = indices.flatMap(i => ci ? ci[i] : [means[i]]);
    const min = Math.min(0, ...bounds), range = Math.max(.00001, Math.max(0, ...bounds) - min);
    const offset = value => 100 * (value - min) / range;
    const zero = offset(0);
    const caption = `${report.paths.toLocaleString("en-US")} paths per scenario · ${seeds.length} training seed${seeds.length === 1 ? "" : "s"} · ${steps} steps per path`;
    $("test-caption").textContent = caption;
    $("comparison").innerHTML = indices.map(i => {
      const end = offset(means[i]), bar = Math.abs(end - zero);
      const whisker = ci ? `<span class="whisker" style="left:${offset(ci[i][0])}%;width:${offset(ci[i][1]) - offset(ci[i][0])}%"></span>` : "";
      return `<div class="estimate" style="--color:${colors[i]}">
        <div class="inline">${dot(colors[i])}${seats[i]}</div>
        <div class="track"><span class="zero" style="left:${zero}%"></span>
          <span class="bar" style="left:${Math.min(end, zero)}%;width:${bar}%"></span>${whisker}
          <span class="pin" style="left:${end}%"></span></div>
        <div class="point">${signed(means[i], suffix)}${ci ? `<small>[${fmt(ci[i][0] * 100)}, ${fmt(ci[i][1] * 100)}]</small>` : ""}</div>
      </div>`;
    }).join("");
    $("comparison-note").textContent = ci ? "Whiskers and brackets show 95% bootstrap intervals across price paths. Each path is averaged over training seeds first." : "One path only. More paths are needed for uncertainty intervals.";
    const [title, detail] = metricText[metric];
    $("interpretation").innerHTML = `<div class="eyebrow">${scenarios[name][0]}</div><h2>${title}</h2><p>${detail}</p>` +
      [0,1].map(i => {
        const evidence = ci && ci[i][0] <= 0 && ci[i][1] >= 0 ? "Interval includes zero" :
          ci ? "Interval excludes zero" : "Single test path";
        return `<div class="readout">${emblem(i)}<div><b>${seats[i]}</b><small>${evidence}</small></div>
          <span class="${tone(means[i])}">${signed(means[i], suffix)}</span></div>`;
      }).join("") + '<button id="open-path" class="text-link">Replay the first path →</button>';
    $("open-path").onclick = () => openPath(name);
    $("results-table").innerHTML = `<table><thead><tr><th>Strategy</th><th>Mean return</th><th>10th percentile</th>
      <th>Avg. max drawdown</th><th>Turnover</th><th>Costs</th><th>Avg. cash</th><th>Unfilled</th></tr></thead><tbody>` +
      seats.map((s, i) => `<tr><td><span class="asset">${dot(colors[i])}${s}</span></td>
        <td class="${tone(data.return[i])}">${signed(data.return[i])}</td><td>${signed(data.p10[i])}</td><td>${pct(-data.drawdown[i])}</td>
        <td>${fmt(data.turnover[i],1)}×</td><td>${pct(data.cost[i])}</td><td>${pct(data.cash[i],1)}</td><td>${i === 5 ? "—" : pct(data.unfilled[i],1)}</td></tr>`).join("") +
      "</tbody></table>";
    renderTraining();
    showMix();
  }
  $("test-scenario").onchange = $("metric").onchange = renderBenchmark;

  function renderTraining() {
    if (!report.updates) { $("training").hidden = true; return; }
    const window = Math.min(20, report.updates);
    const lines = [0,1].map(i => Array.from({length: report.updates}, (_, t) => {
      const first = Math.max(0, t + 1 - window);
      return training.reduce((s, run) => s + run.slice(first, t + 1).reduce((a,b) => a + b[i], 0), 0) / (training.length * (t + 1 - first));
    }));
    const low = Math.min(0, ...lines.flat()), high = Math.max(.0001, ...lines.flat());
    const width = Math.max(280, $("training").clientWidth - 48);
    const x = t => 58 + (width - 80) * t / Math.max(1, report.updates - 1);
    const y = v => 12 + 140 * (high - v) / (high - low);
    let contents = "";
    for (let j = 0; j < 5; j++) {
      const v = low + (high - low) * j / 4;
      contents += `<text x="47" y="${y(v)+4}" text-anchor="end">${pct(v,1)}</text>
        <path d="M58 ${y(v)}H${width-22}" stroke="#30343b" stroke-dasharray="3 4"/>`;
    }
    const count = Math.min(report.updates - 1, width > 500 ? 8 : 4);
    for (let j = 0; j <= count; j++) {
      const t = Math.round((report.updates - 1) * j / Math.max(1, count));
      contents += `<text x="${x(t)}" y="175" text-anchor="middle">${t+1}</text>`;
    }
    $("training").innerHTML = `<div class="panel-head"><h2>Training returns</h2><div class="inline sub">${dot(colors[0])}Growth ${dot(colors[1])}Defensive</div></div>
      <svg role="img" aria-label="Mean training return by PPO update" class="mini" width="${width}" height="186">${contents}` +
      lines.map((l,i) => `<path d="${line(l,x,y)}" fill="none" stroke="${colors[i]}" stroke-width="2" stroke-linejoin="round"/>`).join("") +
      `</svg><p class="note">Trailing ${window}-update average across training markets and seeds. The agents explore during training. These returns are separate from the held-out comparisons above.</p>`;
  }

  $("strategy-list").innerHTML = (league?.report.seats || originalSeats).map((name,i) =>
    `<div class="strategy">${emblem(i)}<div><h3>${name}</h3><p>${descriptions[i]}</p></div></div>`).join("");
  $("protocol").textContent = `We train ${seeds.length} model pair${seeds.length === 1 ? "" : "s"}. Each pair receives ${report.updates} PPO updates with ${config.markets} simultaneous markets of ${steps} steps each. The two PPO traders learn together. Evaluation uses fresh paths and no parameter updates.`;
  $("control-note").textContent = `The fixed market has a ${base.fee_bps} bp fee, a ${base.half_spread_bps} bp half-spread and up to ${base.impact_bps} bp of impact per side. All accounts start at ${dollars(start,0)}. No real money or market feed is used.`;

  const ui = { $, fmt, dollars, signed, pct, tone, icon, dot, pad, line, colors, assetColors, assetNames,
    scenarios, names:league?.report.seats || originalSeats };
  const lab = league && createLab(ui, bundle);
  const liquidity = league?.blend && createLiquidity(ui, league);
  const challenge = league && createChallenge(ui, models[0], league.actors[0], base);
  const research = league && createResearch(ui, league, (scenario, timing) => {
    market = scenario;
    outcome = "crash"; path = 0; step = steps; seat = 6; view = "equity"; solo = false;
    settings = {...defaults(), delay:timing === "delayed" ? 1 : 0};
    $("scenario").value = market;
    recalculate(); location.hash = "replay";
  });
  if (league) {
    document.querySelector(".version").textContent = $("build").textContent = "v2.2";
    $("benchmark-title").textContent = "Original six-trader study";
    $("method-sub").textContent = "Three trained policies and four rules compete for the same liquidity.";
    $("market-method").textContent = "In the seven-trader market, opposing orders match at mid-price and pay a fee. Unmatched demand shares external depth and pays additional spread and impact costs. The original six-trader book routes all orders externally.";
  }

  function download() {
    let rows;
    if (page === "replay") {
      rows = [["scenario","event","path","seed","fee_bp","depth_pct","shared","shock","step","agent","nav","cash","asset","mid","close","action","requested","filled","cost","closing_units","crossed","delay","decision_step","matched_book","fixed_seventh","population","refill_pct","quote_available_pct","outside_depth","forecast_horizon","horizon_weight","regime_command","horizon_command"]];
      for (const frame of frames.slice(1)) frame.accounts.forEach((a, i) => {
        for (const trade of a.trades) rows.push([market, market === "shock" ? outcome : "", path + 1, seeds[settings.model], settings.fee, settings.depth, settings.shared,
          settings.shock, frame.t, seats[i], a.nav, a.cash, assetNames[trade.j], trade.price, frame.prices[trade.j], trade.action,
          trade.requested, trade.amount, trade.cost, a.units[trade.j],trade.crossed,settings.delay,
          trade.decided < 0 ? "" : trade.decided + 1,settings.expanded && settings.crossing && settings.shared,
          settings.expanded && settings.rule,seats.length,settings.refill,frame.available[trade.j]*100,
          frame.capacity[trade.j],settings.expanded && i===6 ? (frame.mixture ? "1 and 4" : settings.horizon ? 4 : 1) : "",
          i===6 ? frame.mixture?.weight : "",i===6 ? frame.mixture?.short[trade.j] : "",i===6 ? frame.mixture?.long[trade.j] : ""]);
      });
    } else if (page === "lab") {
      rows = lab.exportRows();
    } else if (page === "challenge") {
      rows = challenge.exportRows();
    } else if (page === "research") {
      rows = research.exportRows();
    } else if (page === "liquidity") {
      rows = liquidity.exportRows();
    } else {
      rows = [["scenario","agent","metric","mean","ci_low","ci_high","paths","training_seeds"]];
      const events = Object.entries(report.events).map(([k,v]) => ["event_" + k,v]);
      const groups = Object.entries(report.scenarios).concat(events);
      for (const [name, data] of groups) originalSeats.forEach((s,i) => {
        for (const key of Object.keys(data).filter(k => !k.endsWith("_ci") && k !== "seed_returns")) {
          const bounds = data[key + "_ci"]?.[i] || ["",""];
          rows.push([name, s, key, data[key][i], ...bounds, report.paths, seeds.join(" ")]);
        }
      });
    }
    const blob = new Blob([rows.map(row => row.join(",")).join("\r\n")], {type:"text/csv;charset=utf-8"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = page === "replay" ? `marl-${market}-${pad(path+1)}.csv` : `marl-${page}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  $("export").onclick = download;

  function readReplay(params) {
    const {pick, flag, number, model, execution} = DemoLinks;
    market = pick(params,"market",Object.keys(scenarios),"rotation");
    const expanded = flag(params,"expanded",true);
    settings = {...defaults(), ...execution(params,base), expanded, model:model(params,seeds),
      shared:flag(params,"shared",true), shock:flag(params,"shock",false)};
    if (!expanded) Object.assign(settings, {delay:0,rule:false,crossing:false});
    if (!expanded || !settings.shared) settings.refill = 100;
    if (!expanded || !league.horizons) { settings.horizon = false; settings.mix = "none"; }
    const source = expanded ? league : bundle;
    path = number(params,"path",1,source.tapes[market].length,1)-1;
    seat = number(params,"seat",1,expanded ? 7 : 6,expanded ? 7 : 1)-1;
    step = number(params,"step",0,steps,steps);
    outcome = market === "shock" ? pick(params,"event",["crash","rally","neutral"],"crash") : "crash";
    view = pick(params,"view",["equity","drawdown","prices","flow"],"equity");
    flowAsset = number(params,"asset",1,assets,1)-1;
    solo = flag(params,"solo",false);
    $("scenario").value = market;
    recalculate();
  }

  function replayHash() {
    const {model, ...rest} = settings;
    return DemoLinks.make("replay",{market, path:path+1, seat:seat+1, seed:seeds[model], step, view,
      asset:view === "flow" ? flowAsset+1 : null, event:market === "shock" ? outcome : null, solo, ...rest},
      {...defaults(), step:steps, view:"equity", solo:false, event:"crash"});
  }

  function sharePage() {
    if (page === "replay") { pause(); render(); }
    const link = $("share-url");
    let title, description, hash;
    if (page === "lab") {
      title = "Share this experiment";
      description = "Open the same test, price path, trader and training seed. The experiment reruns in the browser.";
      hash = lab.hash();
    } else if (page === "challenge") {
      title = challenge.closed() ? "Challenge a friend" : "Share this market";
      description = challenge.closed()
        ? "The link includes your 24 rounds of orders. Your friend plays the same market, then sees how both runs finished."
        : "Your friend starts from round one with the same prices and liquidity. The link includes only the market code.";
      hash = challenge.hash();
    } else if (page === "research") {
      title = "Share this comparison";
      description = "Open the same research sample, execution timing and comparison settings.";
      hash = research.hash();
    } else if (page === "liquidity") {
      title = "Share this experiment";
      description = "Open the same policy comparison, metric and execution conditions.";
      hash = liquidity.hash();
    } else {
      title = "Share this replay";
      description = "Open this exact step with your selected trader, chart and market settings.";
      hash = replayHash();
    }
    $("share-title").textContent = title;
    $("share-detail").textContent = description;
    $("share-status").textContent = "";
    link.value = "https://heyanuja.github.io/marl-trading-v2/" + hash;
    $("share-dialog").showModal();
    $("share-copy").focus();
  }
  $("share").onclick = sharePage;
  $("share-close").onclick = () => $("share-dialog").close();
  $("share-url").onclick = e => e.target.select();
  $("share-copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText($("share-url").value);
      $("share-status").textContent = "Link copied";
    } catch {
      $("share-url").select();
      $("share-status").textContent = "Link selected. Use your device’s Copy command.";
    }
  };

  function route() {
    pause();
    const pages = ["replay", "benchmarks", "method"];
    if (league) pages.push("challenge", "lab", "research");
    if (liquidity) pages.push("liquidity");
    const {name,params} = league ? DemoLinks.read(location.hash) : {name:location.hash.slice(1)};
    page = pages.includes(name) ? name : "replay";
    for (const p of pages) $(p).hidden = p !== page;
    document.querySelectorAll("nav a").forEach(el => {
      if (el.hash === "#" + (league && ["benchmarks","liquidity"].includes(page) ? "research" : page)) el.setAttribute("aria-current", "page");
      else el.removeAttribute("aria-current");
    });
    $("share").hidden = !league || page === "method" || page === "benchmarks";
    $("export").hidden = page === "method";
    $("export").disabled = false;
    $("export").title = page === "replay" ? "Export every step, trader and asset for this path" :
      page === "lab" ? "Export both outcomes for every path, seed and trader" :
      page === "challenge" ? "Export completed rounds" : "Export benchmark summaries";
    $("context").textContent = page === "research" || page === "method" ? "Runs locally" : "Synthetic market";
    if (page === "lab") lab.show(params);
    if (page === "challenge") challenge.show(params);
    if (page === "research") research.show(params);
    $("study-tabs").hidden = !liquidity || !["research","liquidity"].includes(page);
    if (!$("study-tabs").hidden) {
      const active = page === "liquidity" ? liquidity.show(params) : "base";
      for (const item of $("study-tabs").children) {
        if (item.dataset.study === active) item.setAttribute("aria-current","page");
        else item.removeAttribute("aria-current");
      }
    }
    document.title = "MARL Trading · " + $(page).querySelector("h1").textContent;
    if (page === "benchmarks") renderBenchmark();
    if (page === "replay") {
      if (name === "replay" && params) readReplay(params);
      else render();
    }
    window.scrollTo(0,0);
  }
  // Keep Back useful after exploring a shared experiment and opening a path.
  document.addEventListener("click", e => {
    const anchor = e.target.closest("a[href^='#']");
    if (!league || !anchor || e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const hash = page === "research" ? research.hash() :
      page === "replay" ? replayHash() : null;
    if (hash && anchor.hash.split("?")[0] !== "#" + page) DemoLinks.replace(hash);
  });
  window.addEventListener("hashchange", route);
  window.addEventListener("resize", () => {
    if (page === "replay") drawChart();
    if (page === "challenge") challenge.resize();
    if (page === "lab") lab.resize();
    if (page === "benchmarks") renderTraining();
  });
  recalculate();
  route();
})();
