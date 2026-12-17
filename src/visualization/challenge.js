// The only state shared with replay is a set of frozen, exported policy weights.
function createChallenge(ui, models, challenger, config) {
  "use strict";
  const {$, fmt, dollars, signed, pct, tone, icon, dot, pad, line, colors, assetColors, assetNames, names} = ui;
  const {guest, turns, instantEffect} = GameMarket;
  const seatNames = names.concat("You");
  const seatColors = colors.slice(0, guest).concat("#c0f76b");
  seatColors[6] = "#f79ace";
  const sum = values => values.reduce((x,y) => x + y, 0);
  const start = config.initial_wealth;
  const signedCash = x => (x < -.005 ? "−" : x >= .005 ? "+" : "") + dollars(Math.abs(x));
  const randomCode = () => crypto.getRandomValues(new Uint32Array(1))[0].toString(16).padStart(8,"0").toUpperCase();
  let rival, rivalRun;
  let game, draft, view = "prices", alt, layout, focused = -1;
  const last = () => game.frames.at(-1);
  const current = () => last().accounts[guest];
  const closed = () => last().t === turns;
  const rankOf = i => 1 + last().accounts.filter(a => a.nav > last().accounts[i].nav + .005).length;
  const byValue = () => seatNames.map((_, i) => i)
    .sort((a,b) => last().accounts[b].nav - last().accounts[a].nav || (b === guest) - (a === guest));

  // Keep the current market and incoming invitation in the address bar.
  // A player's finished orders only go into the explicit share link.
  function syncMarket() {
    DemoLinks.replace(DemoLinks.make("challenge", {
      market:game.code, run:rival ? GameMarket.encodeRun(rival) : null
    }));
  }

  function newGame(code = randomCode(), run = null) {
    rival = run;
    rivalRun = null;
    $("match-invite").hidden = !rival;
    $("match-invite").textContent = rival
      ? "A friend challenged you. You’ll both face the same prices and liquidity. Compare scores after round 24." : "";
    game = GameMarket.start(code, models, config, challenger);
    syncMarket();
    draft = [0,0,0];
    alt = null;
    focused = -1;
    view = "prices";
    render();
  }

  function modal(title, html, label, accept) {
    const dialog = $("game-dialog");
    $("game-dialog-title").textContent = title;
    $("game-instructions").innerHTML = html;
    $("game-accept").textContent = label;
    $("game-cancel").hidden = !accept;
    $("game-form").onsubmit = e => {
      e.preventDefault();
      dialog.close();
      if (accept) accept();
    };
    dialog.showModal();
  }
  $("game-close").onclick = $("game-cancel").onclick = () => $("game-dialog").close();
  $("game-dialog").onclick = e => { if (e.target === $("game-dialog")) e.target.close(); };
  $("game-help").onclick = () => modal("How to play", `
    <p><b>Finish with the most equity.</b> You start with $2,500 in each asset and $2,500 in cash. The chart opens with 32 price moves that everyone has seen. The next move is hidden.</p>
    <p><b>Pick your orders.</b> A +5% buy asks for 5% of your total account value. A negative amount sells. Keep 0 to hold. The next round starts with all orders reset.</p>
    <p><b>All eight traders act together.</b> Matching buys and sells trade at the current price plus a 2 bp fee. Remaining demand competes for limited depth, with an extra spread and impact cost. Cash and holdings can limit your fills.</p>
    <p><b>Compare results.</b> After 24 rounds, see how a one-round delay would have changed your result. You can also skip an order or compare against holding. A market code reproduces the same path for another attempt. No real assets or money are involved.</p>`, "Got it");
  $("market-code").onclick = () => {
    modal("Play a market by code", `
      <p>Use this code to replay the exact same prices. Enter another eight-digit code to switch markets and restart the challenge.</p>
      <label class="code-field">Market code<input autocomplete="off" id="enter-code" value="${game.code}"
        minlength="8" maxlength="8" pattern="[0-9A-Fa-f]{8}" required spellcheck="false" aria-describedby="code-help"></label>
      <p id="code-help">Use the numbers 0–9 and letters A–F. Keep the default code to restart this market.</p>`,
      "Start from round 1", () => newGame($("enter-code").value.toUpperCase()));
    $("enter-code").select();
  };
  $("new-game").onclick = () => {
    if (!last().t || closed()) return newGame();
    modal("Start a new market?", "<p>This will end the current challenge and reset all eight accounts.</p>", "New market", () => newGame());
  };
  $("fresh").onclick = () => newGame();
  $("rematch").onclick = () => newGame(game.code, rival);
  $("invite").onclick = () => $("share").click();
  $("to-review").onclick = () => $("review").scrollIntoView({block:"center"});
  $("finish").onclick = () => modal("Hold to the end?", `
    <p>Your current holdings will stay in place for the remaining ${turns - last().t} round${last().t === turns-1 ? "" : "s"}. Unsubmitted orders will be cleared. Other agents will continue trading.</p>`,
    "Finish challenge", () => {
      while (!closed()) game.advance([0,0,0]);
      render();
    });

  function ticket() {
    const a = current(), p = last().prices, before = game.frames.at(-2)?.prices || game.warmup.at(-1);
    $("my-cash").textContent = dollars(a.cash) + " cash";
    $("order-rows").innerHTML = p.map((price, j) => {
      const change = price / before[j] - 1;
      const available = a.units[j] * price;
      return `<div class="asset-order">
        <div class="asset-line" title="External depth ${dollars(game.depth[j] * start * config.depth,0)} per side"><b>${dot(assetColors[j])}${assetNames[j]}</b>
        <span>${dollars(price)} <span class="${tone(change)}">${signed(change)}</span></span>
        <span class="owned">${dollars(available, 0)} held</span></div>
        <div class="order-buttons" role="group" aria-label="${assetNames[j]} order as percent of equity">
          ${[-15,-10,-5,0,5,10,15].map(x =>
            `<button data-order="${x}" data-asset="${j}" class="${x < 0 ? "sell" : x > 0 ? "buy" : "hold"}"
              aria-label="${x === 0 ? "Hold" : (x > 0 ? "Buy " : "Sell ") + Math.abs(x) + "% of equity in"} ${assetNames[j]}"
              ${x < 0 && available < .005 ? "disabled" : ""}>${x ? (x < 0 ? "−" : "+") + Math.abs(x) + "%" : "Hold"}</button>`
          ).join("")}
        </div></div>`;
    }).join("");
    preview();
  }

  function preview() {
    const nav = current().nav;
    document.querySelectorAll("[data-order]").forEach(b => b.setAttribute("aria-pressed",
      draft[Number(b.dataset.asset)] === Number(b.dataset.order)));
    const sell = sum(draft.map((v,j) => Math.min(Math.max(0,-v / 100 * nav), current().units[j] * last().prices[j])));
    const buy = sum(draft.map(v => Math.max(0, v / 100 * nav)));
    const gross = buy + sell;
    $("ticket-total").innerHTML = gross === 0 ? "<span>Sell −</span><b>Hold all assets</b><span>Buy +</span>" :
      `<span>Sell <b>${dollars(sell)}</b></span><span>Buy <b>${dollars(buy)}</b></span>`;
    if (buy * 1.0016 > current().cash + sell) $("ticket-total").innerHTML += '<span class="cap">Cash limit</span>';
    $("advance").innerHTML = (gross ? "Place orders" : "Hold") + (last().t === turns - 1 ? " & finish" : " & advance") + icon("arrow");
    $("clear-orders").disabled = gross === 0;
  }
  $("order-rows").onclick = e => {
    const b = e.target.closest("[data-order]");
    if (!b) return;
    draft[Number(b.dataset.asset)] = Number(b.dataset.order);
    preview();
  };
  $("clear-orders").onclick = () => { draft.fill(0); preview(); };
  $("advance").onclick = () => {
    if (closed()) return;
    game.advance(draft.map(v => v / (100 * config.max_order)));
    draft.fill(0);
    render();
    if (closed()) $("rematch").focus({preventScroll:true});
  };
  $("game-view").onclick = e => {
    if (e.target.dataset.plot) { view = e.target.dataset.plot; focused = -1; chart(); }
  };
  $("game-legend").onclick = e => {
    const b = e.target.closest("[data-line]");
    if (!b) return;
    focused = focused === Number(b.dataset.line) ? -1 : Number(b.dataset.line);
    chart();
    document.querySelector(`[data-line="${b.dataset.line}"]`)?.focus({preventScroll:true});
  };

  function chart() {
    const svg = $("game-chart"), width = svg.clientWidth, height = svg.clientHeight;
    if (width < 160) return;
    const prices = view === "prices";
    const first = prices ? game.warmup.length : 0;
    const quotes = prices ? game.warmup.concat(game.frames.map(f => f.prices)) : [];
    const series = prices
      ? assetNames.map((name,j) => ({name, color:assetColors[j], values:quotes.map(row => row[j])}))
      : [guest, 6, 5].map(i => ({name:seatNames[i], color:seatColors[i], values:game.frames.map(f => f.accounts[i].nav)}));
    $("game-legend").innerHTML = series.map((s,i) => `<button data-line="${i}" aria-pressed="${focused === i}">
      ${dot(s.color)}${s.name} <strong>${dollars(s.values.at(-1),prices ? 2 : 0)}</strong></button>`).join("");
    document.querySelectorAll("[data-plot]").forEach(b => b.setAttribute("aria-pressed", b.dataset.plot === view));
    const values = series.flatMap(s => s.values), low = Math.min(...values), high = Math.max(...values);
    const span = Math.max(prices ? 1 : 20, high - low);
    const raw = span / 4, power = Math.pow(10, Math.floor(Math.log10(raw)));
    const grid = power * [1,1.5,2,2.5,3,4,5,6,8,10].find(x => x >= raw/power);
    const digits = grid % 1 === 0 ? 0 : Number.isInteger(grid * 10) ? 1 : 2;
    const top = 15, bottom = height - 26, left = prices ? 54 : 63, right = width - 14;
    const min = low === high ? low - 2 * grid : Math.floor((low - .04*span)/grid) * grid;
    const max = low === high ? high + 2 * grid : Math.ceil((high + .04*span)/grid) * grid;
    const count = first + last().t;
    const x = t => left + (right-left) * t / Math.max(1,count);
    const y = v => top + (max-v)/(max-min) * (bottom-top);
    const small = width < 460;
    let html = "";
    for (let i = 0; i <= Math.round((max-min)/grid); i++) {
      const v = min + grid * i;
      html += `<path d="M${left} ${y(v)}H${right}" stroke="#30373c" stroke-dasharray="3 5"/>
        <text x="${left-8}" y="${y(v)+4}" text-anchor="end">${dollars(v,digits)}</text>`;
    }
    if (prices) {
      html += `<rect x="${x(first)}" y="${top}" width="${right-x(first)}" height="${bottom-top}" fill="#c0f76b" opacity=".025"/>
        <path d="M${x(first)} ${top}V${bottom}" stroke="#73808e" stroke-dasharray="4 4"/>
        <text x="${left}" y="${height-4}">${small ? "Before" : "32 steps before play"}</text>
        <text x="${x(first)-4}" y="${height-4}" text-anchor="end">${last().t ? "Start" : "Now"}</text>`;
    } else {
      html += `<path d="M${left} ${y(start)}H${right}" stroke="#7c8796" stroke-dasharray="4 4"/>
        <text x="${left}" y="${height-4}">Start</text>`;
    }
    if (last().t && (right - x(first)) > 55) html += `<text x="${right}" y="${height-4}" text-anchor="end">${closed() ? "Close" : "Now"}</text>`;
    const order = [2,1,0].sort((a,b) => (a === focused) - (b === focused));
    for (const i of order) {
      const s = series[i], active = focused < 0 || focused === i;
      const main = focused === i || (!prices && focused === -1 && !i);
      const end = y(s.values.at(-1)), path = line(s.values,x,y);
      html += `<g opacity="${active ? 1 : .18}">
        ${main ? `<path d="${path}V${bottom}H${left}Z" fill="${s.color}" opacity=".052"/>` : ""}
        <path d="${path}" fill="none" stroke="${s.color}" stroke-width="${main ? 2.8 : 2}"
          stroke-linejoin="round" stroke-linecap="round"/>
        <circle cx="${x(count)}" cy="${end}" r="7" fill="${s.color}" opacity=".16"/>
        <circle cx="${x(count)}" cy="${end}" r="4" fill="${s.color}" stroke="#101519" stroke-width="1.4"/></g>`;
    }
    svg.innerHTML = html + '<g id="game-crosshair"></g>';
    svg.setAttribute("aria-label", (prices ? "Asset prices" : "Portfolio values") + " through round " + last().t);
    $("game-tip").hidden = true;
    layout = {width, series, first, count, left, right, top, bottom, x, y};
  }
  $("game-chart").onpointermove = event => {
    if (!layout) return;
    const {series, first, count, left, right, top, bottom, x, y} = layout;
    const local = event.clientX - $("game-chart").getBoundingClientRect().left;
    const index = Math.max(0,Math.min(count,Math.round((local-left) / (right-left) * count)));
    $("game-crosshair").innerHTML = `<path d="M${x(index)} ${top}V${bottom}" stroke="#878f99" stroke-dasharray="3 3"/>` +
      series.map(s => `<circle cx="${x(index)}" cy="${y(s.values[index])}" r="3" fill="${s.color}"/>`).join("");
    const tip = $("game-tip");
    const label = index === first ? "Start" : index < first ? (first-index) + " steps before play" : "Round " + (index-first);
    tip.innerHTML = `<span class="dim">${label}</span>` + series.map(s =>
      `<div>${dot(s.color)}${s.name}<strong>${dollars(s.values[index])}</strong></div>`).join("");
    tip.style.left = Math.max(0, x(index) + 202 > right ? x(index) - 200 : x(index) + 8) + "px";
    tip.style.top = "6px";
    tip.hidden = false;
  };
  $("game-chart").onpointerleave = () => {
    $("game-tip").hidden = true;
    if ($("game-crosshair")) $("game-crosshair").innerHTML = "";
  };

  function standings() {
    const sorted = byValue();
    $("game-lead").textContent = !last().t ? "All accounts start equal" :
      (rankOf(guest) === 1 ? "You’re in first place" : dollars(last().accounts[sorted[0]].nav-current().nav) + " behind first");
    $("game-ranks").innerHTML = sorted.map(i => {
      const navs = game.frames.map(f => f.accounts[i].nav);
      const gain = navs.at(-1)/start - 1;
      const low = Math.min(...navs), span = Math.max(1,Math.max(...navs)-low);
      const path = line(navs, t => 54*t/Math.max(1,last().t), v => 22-19*(v-low)/span);
      return `<div class="standing${i === guest ? " yours" : ""}" style="--color:${seatColors[i]}">
        <span class="rank-num">${last().t ? rankOf(i) : "–"}</span>${dot(seatColors[i])}<b>${seatNames[i]}</b>
        <svg viewBox="0 0 54 25" aria-hidden="true"><path d="${path}" fill="none" stroke="${seatColors[i]}" stroke-width="1.5"/></svg>
        <span class="${tone(gain)}">${signed(gain)}</span></div>`;
    }).join("");
  }

  function log() {
    $("game-log").hidden = !last().t;
    if (!last().t) {
      $("receipt").innerHTML = icon("eye") + "<span>You see the same past prices as the agents. The next price is drawn after all eight orders clear.</span>";
      return;
    }
    const details = game.frames.slice(1).reverse().map(f => {
      const trades = f.accounts[guest].trades, effect = instantEffect(f);
      const total = sum(trades.map(x => Math.abs(x.amount)));
      const crossed = sum(trades.map(x => Math.abs(x.crossed)));
      const cost = sum(trades.map(x => x.cost));
      if (f.t === last().t) {
        $("receipt").innerHTML = icon("check") + `<span>Round ${f.t} · ${total > .005 ?
          dollars(total) + " filled · " + dollars(crossed) + " matched · " + dollars(cost) + " costs" : "Held all assets"}</span>
          <span>Immediate effect <strong class="${tone(effect)}">${signedCash(effect)}</strong></span>`;
      }
      return `<tr><td>${pad(f.t)}</td>${trades.map(trade => `<td class="${tone(trade.amount)}">${Math.abs(trade.amount) < .005 ?
        "—" : signedCash(trade.amount)}</td>`).join("")}
        <td>${dollars(crossed)}</td><td>${dollars(cost)}</td><td class="${tone(effect)}">${signedCash(effect)}</td>
        <td>${dollars(f.accounts[guest].nav)}</td></tr>`;
    }).join("");
    $("decision-log").innerHTML = `<table><thead><tr><th>Round</th><th>Asset A</th><th>Asset B</th><th>Asset C</th>
      <th>Matched</th><th>Cost</th><th>Immediate effect</th><th>Equity</th></tr></thead><tbody>${details}</tbody></table>`;
  }

  function result() {
    const a = current(), rank = rankOf(guest);
    const tied = last().accounts.filter(p => Math.abs(p.nav - a.nav) <= .005).length > 1;
    const versus = i => a.nav - last().accounts[i].nav;
    $("market-reveal").textContent = ({Reversals:"Mean reversion", Noise:"Pure noise", Trending:"Trending market", Switching:"Regime shifts", Surprise:"Market shock"})[game.mode] + " · " + game.code;
    $("result-title").textContent = tied ? "Tied for #" + rank : rank === 1 ? "You finished first" : "You finished #" + rank + " of 8";
    const won = last().accounts.filter(p => a.nav > p.nav + .005).length;
    $("result-copy").textContent = (a.filled < .005 ? "Your account tracked Buy & hold. " :
      "You finished ahead of " + won + (won === 1 ? " agent. " : " agents. ")) +
      "Your " + (a.nav >= start ? "gain was " : "loss was ") + dollars(Math.abs(a.nav-start)) + " after costs.";
    const metric = (label, value, gain = 0) => `<div><dt>${label}</dt><dd class="${tone(gain)}">${value}</dd></div>`;
    $("result-metrics").innerHTML = metric("vs. Regime PPO", signedCash(versus(6)), versus(6)) +
      metric("vs. Buy & hold", signedCash(versus(5)), versus(5)) + metric("Max drawdown", pct(-a.maxDD)) +
      metric("Trading costs", dollars(a.cost)) +
      metric("Matched with agents", a.filled > .005 ? pct(a.crossed/a.filled,1) : "—");
    const turnsWithTrades = game.frames.filter(f => f.accounts[guest].trades.some(t => Math.abs(t.amount) > .005));
    if (rival) {
      const match = GameMarket.start(game.code, models, config, challenger);
      rival.forEach(order => match.advance(order));
      rivalRun = match.frames;
      const other = rivalRun.at(-1).accounts[guest].nav;
      const margin = a.nav - other;
      const verdict = Math.abs(margin) < .005 ? "You tied." :
        `You finished ${dollars(Math.abs(margin))} ${margin > 0 ? "ahead" : "behind"}.`;
      $("match-invite").textContent = `${verdict} Your score ${dollars(a.nav)} · Friend’s score ${dollars(other)}`;
    }
    $("review").hidden = $("to-review").hidden = !turnsWithTrades.length && !rival;
    if ($("review").hidden) return;
    $("skip-turn").innerHTML = (rival ? '<option value="friend">Friend’s run</option>' : "") +
      '<option value="delay">1-step delay</option><option value="hold">Hold all rounds</option>' +
      turnsWithTrades.map(f => `<option value="${f.t}">Skip round ${pad(f.t)}</option>`).join("");
    review();
  }

  function review() {
    const choice = $("skip-turn").value;
    const wait = choice === "delay", hold = choice === "hold";
    const friend = choice === "friend";
    alt = friend ? rivalRun : wait ? game.delayed() : hold ? game.hold() : game.skip(Number(choice));
    const accounts = alt.at(-1).accounts;
    const value = accounts[guest].nav, change = value - current().nav;
    const rank = 1 + accounts.filter(a => a.nav > value + .005).length;
    const outcome = Math.abs(change) < .005 ? "Unchanged equity" :
      dollars(Math.abs(change)) + (change > 0 ? " more" : " less") + " than your actual result";
    $("review-result").innerHTML = `${friend ? "Friend’s rank" : "Replay rank"} ${rank} of 8
      <strong class="${tone(change)}">${dollars(value)}</strong>${outcome}`;
    $("review-key").innerHTML = "<i></i>" + (friend ? "Friend" : wait ? "Delayed" : hold ? "Held" : "Skipped round " + choice);
    $("review-explain").textContent = friend ?
      "Your friend’s orders ran in a separate auction with the same market code and the same seven policies. Each run has its own fills and costs." : wait ?
      "Everyone’s orders wait one round. Prices and your requested percentages stay fixed. The agents decide again, and orders from round 24 expire." :
      hold ? "Keep your starting assets and cash throughout the same market. The seven agents respond to the change in order flow." :
      "Skip all orders in round " + choice + ". Keep your later order percentages and the prices fixed. All agents respond to the new fills.";
    $("review-chart").setAttribute("aria-label", "Your equity ended at " + dollars(current().nav) +
      ". With " + $("skip-turn").selectedOptions[0].textContent.toLowerCase() + ", it would have ended at " + dollars(value) + ".");
    reviewChart();
  }

  function reviewChart() {
    if (!alt) return;
    const svg = $("review-chart"), w = svg.clientWidth, h = svg.clientHeight;
    const curves = [game.frames, alt].map(frames => frames.map(f => f.accounts[guest].nav));
    const low = Math.min(...curves.flat()), high = Math.max(...curves.flat());
    const x = t => 7 + (w-14)*t/turns, y = v => h - 17 - (v-low)/Math.max(.1,high-low)*(h-31);
    const t = Number($("skip-turn").value);
    svg.innerHTML = (t ? `<path d="M${x(t)} 5V${h-6}" stroke="#788294" stroke-dasharray="3 4"/>` : "") +
      curves.map((curve,i) => {
        const color = i ? "#b49aff" : "#c0f76b";
        return `<path d="${line(curve,x,y)}" stroke="${color}" ${i ? 'stroke-dasharray="5 4"' : ''}
          stroke-width="2" stroke-linejoin="round" fill="none"/>
          <circle cx="${x(turns)}" cy="${y(curve.at(-1))}" r="3" fill="${color}"/>`;
      }).join("");
  }
  $("skip-turn").onchange = review;

  function render() {
    const a = current(), change = a.nav/start - 1, t = last().t;
    $("my-nav").textContent = dollars(a.nav);
    $("my-gain").textContent = signed(change);
    $("my-gain").className = tone(change);
    $("my-rank").textContent = t ? "Rank " + rankOf(guest) + " / 8" : "8 traders";
    $("round-label").textContent = closed() ? "Market closed" : "Round";
    $("round-count").textContent = pad(Math.min(t+1,turns)) + " / " + turns;
    $("round-bar").innerHTML = Array.from({length:turns},(_,i) =>
      `<i class="${i < t ? "done" : i === t ? "next" : ""}"></i>`).join("");
    $("ticket").hidden = closed();
    $("final-score").hidden = !closed();
    $("review").hidden = true;
    if (closed()) { view = "portfolios"; focused = -1; result(); }
    else ticket();
    chart();
    standings();
    log();
  }

  function exportRows() {
    const rows = [["market","round","agent","asset","mid","close","order_pct","eligible","filled","crossed","cost","nav","cash"]];
    for (const f of game.frames.slice(1)) f.accounts.forEach((a,i) => {
      for (const t of a.trades) rows.push([game.code,f.t,seatNames[i],assetNames[t.j],t.price,f.prices[t.j],
        t.action * config.max_order * 100,t.requested,t.amount,t.crossed,t.cost,a.nav,a.cash]);
    });
    return rows;
  }
  return {
    show(params) {
      const code = params?.get("market")?.toUpperCase();
      const run = params?.get("run");
      const orders = GameMarket.decodeRun(run);
      if (/^[0-9A-F]{8}$/.test(code) && (game?.code !== code || (orders ? run : null) !== (rival && GameMarket.encodeRun(rival)))) {
        newGame(code,orders);
      } else if (!game) newGame();
      else { syncMarket(); chart(); reviewChart(); }
    },
    closed,
    hash() {
      return DemoLinks.make("challenge",{market:game.code, run:closed() ? GameMarket.encodeRun(game.orders) : null});
    },
    resize() { if (game) { chart(); reviewChart(); } },
    exportRows,
  };
}
