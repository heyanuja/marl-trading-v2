// Aggregate only actual auction fills. The market never assigns bilateral counterparties.
const AuctionView = (() => {
  "use strict";
  const sum = xs => xs.reduce((a,b) => a + b, 0);

  function flows(frame, asset) {
    const buyers = [], sellers = [];
    let unfilled = 0;
    for (const [seat, account] of frame.accounts.entries()) {
      const trade = account.trades[asset];
      if (!trade) continue;
      const value = Math.abs(trade.amount), matched = Math.abs(trade.crossed);
      unfilled += Math.max(0, Math.abs(trade.requested) - value);
      if (value > 1e-8) (trade.amount > 0 ? buyers : sellers).push({
        seat, value, split:[matched, Math.max(0,value-matched)],
      });
    }
    const sold = sum(sellers.map(x => x.split[1]));
    const bought = sum(buyers.map(x => x.split[1]));
    const matched = sum(buyers.map(x => x.split[0]));
    const outside = v => ({seat:-1, value:v, split:[0,v]});
    if (bought > 1e-8) sellers.push(outside(bought));
    if (sold > 1e-8) buyers.push(outside(sold));
    return {sellers, buyers, matched, outside:sold+bought, total:matched+sold+bought, unfilled};
  }

  function paint(svg, data, seat, names, colors, dollars) {
    const w = svg.clientWidth, h = svg.clientHeight;
    if (!w || !h) return;
    const small = w < 510, tiny = w < 335;
    const top = 27, usable = h - top - 10;
    const left = tiny ? 70 : small ? 85 : 119;
    const right = w-left, center = w/2, box = tiny ? 65 : small ? 78 : 114;
    const label = (x,y,text,anchor="middle",css="") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${css}">${text}</text>`;
    let html = label(5,14,"SELLERS","start","side-name") + label(w-5,14,"BUYERS","end","side-name");
    if (data.total < 1e-6) {
      svg.innerHTML = html + label(center,h/2,"No fills at this step") + label(center,h/2+22,"Choose another asset or step","middle","amount");
      return;
    }
    const n = Math.max(data.buyers.length, data.sellers.length);
    const scale = Math.max(usable*.16, Math.min(usable*.49, usable - n*(small ? 32 : 37))) / data.total;
    const heights = [data.matched*scale, data.outside*scale];
    const gap = (usable - sum(heights))/4;
    const midpoints = [top + gap + heights[0]/2, top + usable - gap - heights[1]/2];
    const hubColors = ["#8ae7c5","#9da5da"];
    const gradients = [], bands = [], markers = [];

    function ribbon(x0,x1,a,b,width,seat,index,side,color,selected) {
      const u = x0 + (x1-x0)*.48, v = x0 + (x1-x0)*.52;
      const id = "route-" + side + "-" + (seat + 1) + "-" + index;
      const d = `M${x0} ${a}C${u} ${a} ${v} ${b} ${x1} ${b}v${width}C${v} ${b+width} ${u} ${a+width} ${x0} ${a+width}Z`;
      gradients.push(`<linearGradient id="${id}" x1="${side ? 1 : 0}" x2="${side ? 0 : 1}" y1="0" y2="0">
        <stop stop-color="${color}" offset="0%"/><stop stop-color="${hubColors[index]}" offset="100%"/></linearGradient>`);
      bands.push(`<path d="${d}" fill="url(#${id})" opacity="${selected ? .8 : .38}"
         stroke="url(#${id})" stroke-width="${width < 1 ? 1 : .3}"/>`);
    }

    [data.sellers, data.buyers].forEach((rows,side) => {
      const anchor = side ? "end" : "start", x = side ? w-5 : 5;
      const edge = side ? right : left;
      const target = center + (side ? box/2 : -box/2);
      const cursors = heights.map((height,i) => midpoints[i] - height/2);
      const spacing = (usable - sum(heights))/rows.length;
      let y = top;
      for (const row of rows) {
        const value = row.value, height = value * scale;
        const cy = y + (spacing + height)/2;
        const title = row.seat === -1 ? "Outside" : names[row.seat];
        const name = small ? title.replace(" PPO","").replace(" rule","") : title;
        const color = colors[row.seat] || "#a1aac1";
        let cursor = cy - height/2;
        for (const [i,amount] of row.split.entries()) {
          const size = amount * scale;
          if (amount > 1e-8) ribbon(edge,target,cursor,cursors[i],size,row.seat,i,side,color,seat === row.seat);
          cursors[i] += size;
          cursor += size;
        }
        const desc = title + " · " + dollars(value) + " filled · " + dollars(row.split[0]) + " matched";
        markers.push(`<g ${row.seat < 0 ? "" : `role="button" tabindex="0" data-party="${row.seat}" aria-label="Inspect ${desc}"`} style="--color:${color}">
          <title>${desc}</title>
          <rect class="flow-target" x="${side ? right : 1}" y="${cy-17}" width="${left-1}" height="34" rx="5"/>
          <rect x="${edge-2.5}" y="${cy-Math.max(height,4)/2}" width="5" height="${Math.max(height,4)}" rx="2" fill="${color}"/>
          ${label(x,cy-2,name,anchor,"party")}${label(x,cy+12,dollars(value,small ? 0 : 2),anchor,"amount")}</g>`);
        y += spacing + height;
      }
    });

    const hubs = heights.map((size,i) => {
      const cy = midpoints[i], height = Math.max(52,size+4), color = hubColors[i];
      return `<g style="--color:${color}"><rect x="${center-box/2}" y="${cy-height/2}" width="${box}" height="${height}" rx="8"
        fill="${color}" fill-opacity=".09" stroke="${color}" stroke-opacity=".45"/>
        ${label(center,cy-3,i ? "External" : "Matched","middle","party")}
        ${label(center,cy+13,dollars(i ? data.outside : data.matched,small ? 0 : 2),"middle","amount")}</g>`;
    });
    svg.innerHTML = html + "<defs>" + gradients.join("") + "</defs>" + bands.join("") + hubs.join("") + markers.join("");
  }

  return {flows,paint};
})();
if (typeof module !== "undefined") module.exports = AuctionView;
