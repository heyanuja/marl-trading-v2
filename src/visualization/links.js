// Only accept settings the UI can actually produce. Model indices stay local,
// while shared URLs use the seed numbers and 1-based paths shown on screen.
const DemoLinks = (() => {
  "use strict";
  function read(hash) {
    const [name, query] = hash.slice(1).split("?", 2);
    return {name, params:query && query.length <= 1024 ? new URLSearchParams(query) : null};
  }
  function make(page, state, defaults = {}) {
    const query = new URLSearchParams();
    for (const [key,value] of Object.entries(state)) {
      if (value == null || value === defaults[key]) continue;
      query.set(key, typeof value === "boolean" ? Number(value) : value);
    }
    return "#" + page + (query.size ? "?" + query : "");
  }
  function pick(params, key, choices, fallback) {
    const value = params.get(key);
    return choices.includes(value) ? value : fallback;
  }
  function number(params, key, lo, hi, fallback, step = 1) {
    const raw = params.get(key);
    if (raw === null || !/^\d{1,8}$/.test(raw)) return fallback;
    const n = Number(raw);
    return n >= lo && n <= hi && (n - lo) % step === 0 ? n : fallback;
  }
  const flag = (params,key,value) => !!number(params,key,0,1,Number(value));
  const model = (params,seeds) => Math.max(0,seeds.indexOf(number(params,"seed",0,99999999,seeds[0])));
  function execution(params,base) {
    const mix = pick(params,"mix",["adaptive","equal"],"none");
    return {
      mix,
      delay:number(params,"delay",0,1,0),
      depth:number(params,"depth",10,300,100,5),
      fee:number(params,"fee",0,30,base.fee_bps),
      crossing:flag(params,"crossing",true),
      rule:mix === "none" && flag(params,"rule",false),
      refill:params.get("refill") === "25" ? 25 : 100,
      horizon:mix === "none" && flag(params,"horizon",false),
    };
  }
  function replace(hash) {
    if (location.hash === hash) return;
    try { history.replaceState(null,"",hash); } catch { /* File origins may restrict history. */ }
  }
  return {read, make, pick, number, flag, model, execution, replace};
})();
if (typeof module !== "undefined") module.exports = DemoLinks;
