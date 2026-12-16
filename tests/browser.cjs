// Optional offline acceptance test. Run with Node, Playwright and Chrome available.
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function checkDemo(page, file = "demo.html", capture = async () => {}) {
  page.setDefaultTimeout(8500);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", req => { if (/^https?:/.test(req.url())) errors.push(req.url()); });
  await page.goto(pathToFileURL(file).href);
  const text = selector => page.locator(selector).innerText();
  const press = selector => page.locator(selector).first().click();
  const select = (selector, value) => page.locator(selector).selectOption(value);
  const slide = (selector, value) => page.locator(selector).evaluate((el, n) => {
    el.value = n;
    el.dispatchEvent(new Event("input", {bubbles:true}));
  }, value);
  const exportCSV = async () => {
    const [result] = await Promise.all([page.waitForEvent("download"), press("#export")]);
    const chunks = [];
    for await (const part of await result.createReadStream()) chunks.push(part);
    return Buffer.concat(chunks).toString().split("\r\n");
  };

  for (const width of [320, 390, 768, 910, 1024, 1280, 1440]) {
    await page.setViewportSize({width, height:900});
    const overflow = await page.evaluate(() => {
      const els = [document.body, ...document.querySelectorAll(".rank, #ledger, .transport, .chart-head")];
      return els.filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.id || el.className);
    });
    assert.deepEqual(overflow, [], "Layout overflow at " + width);
    assert.ok(await page.locator("#ledger").evaluate(el => el.clientHeight < 300));
  }
  const expanded = await page.locator("body.expanded").count();
  const count = expanded ? 7 : 6;
  assert.equal(await page.locator(".rank").count(), count);
  const equity = await text("#main-value");
  const steps = Number(await page.getAttribute("#scrub","max"));
  await press("#next-path");
  assert.notEqual(await text("#main-value"), equity);
  await press("#prev-path");
  assert.equal(await text("#main-value"), equity);
  await select("#speed","4");
  await press("#play");
  await page.waitForFunction(() => Number(document.querySelector("#scrub").value) >= 2);
  await press("#play");
  await press("#rewind");
  assert.equal(await text("#main-value"), "$10,000.00");
  await slide("#scrub", steps);
  assert.equal(await text("#main-value"), equity);
  await press(".trade-link");
  assert.match(await text("#trade-body"), /Market impact/);
  await capture("fill");
  await press("#jump");
  await press('[data-seat="5"]');
  assert.match(await text("#ledger"), /keeps its starting portfolio/);
  await press('[data-seat="1"]');
  await press("#solo");
  await press('[data-view="drawdown"]');
  assert.match(await text("#main-value"), /%/);
  await press('[data-view="prices"]');
  assert.match(await text("#main-value"), /Asset A/);
  await press('[data-view="equity"]');
  await press("#solo");
  await select("#rank","maxDD");
  await select("#filter","buy");
  assert.equal(await page.locator("#ledger .side.down").count(), 0);
  await select("#filter","all");
  await select("#rank","nav");
  for (const mode of ["noise","reversal","trend","shock","rotation"]) {
    await select("#scenario",mode);
    assert.doesNotMatch(await text("#main-value"), /NaN|Infinity/);
  }
  await press(expanded ? '[data-seat="6"]' : '[data-seat="0"]');
  await press("#shock");
  assert.notEqual(await text("#main-value"), equity);
  await capture("shock");
  await press("#shock");
  assert.equal(await text("#main-value"), equity);
  await press("#settings");
  await slide("#depth",35);
  await slide("#fee",18);
  await press("#shared");
  if (await page.locator("#model option").count() > 1) await select("#model","1");
  await press('#settings-form button[type="submit"]');
  assert.match(await text("#changes"), /Separate books/);
  assert.notEqual(await text("#main-value"), equity);
  await press("#changes button");
  assert.equal(await text("#main-value"), equity);
  const orders = await exportCSV();
  assert.equal(orders.length, 1 + steps * count * 3);
  assert.ok(orders[0].includes("closing_units"));
  if (expanded) {
    await press('#belief-info');
    assert.match(await text("#explanation"), /The forecast/);
    await press('#info-close');
    await press('[data-view="flow"]');
    assert.match(await page.locator("#flow").textContent(), /External/);
    await press('[data-party="6"]');
    assert.match(await text("#trade-body"), /matched directly/);
    await press('#close-trade');
    await press('[data-flow="2"]');
    assert.match(await text("#focus-label"), /Asset C/);
    await press('[data-delay="1"]');
    await slide("#scrub",1);
    assert.match(await page.locator("#flow").textContent(), /No fills/);
    await slide("#scrub",steps);
    await press('[data-view="equity"]');
    const delayed = await text("#main-value");
    assert.notEqual(delayed, equity);
    await press('#settings');
    await press('#crossing');
    await press('#rule');
    await press('#settings-form button[type="submit"]');
    assert.match(await text("#focus-label"),/Filtered rule/);
    assert.match(await text("#changes"),/No internal matching/);
    await press('#changes button');
    assert.equal(await text("#main-value"),equity);
    await press('nav a[href="#challenge"]');
    await page.locator("#ticket").waitFor();
    await press('#game-help');
    await press('#game-accept');
    await press('#market-code');
    await page.fill('#enter-code','0123abcd');
    await press('#game-accept');
    assert.equal(await text('#my-nav'),'$10,000.00');
    assert.equal(await page.locator('.standing').count(),8);
    for (const width of [320,390,768,1024,1440]) {
      await page.setViewportSize({width,height:900});
      await page.waitForFunction(() => {
        const chart = document.querySelector('#game-chart');
        const labels = [...chart.querySelectorAll('text')];
        return labels.length && labels.every(label => {
          const box = label.getBBox();
          return box.x >= 0 && box.x + box.width <= chart.clientWidth + 1;
        });
      });
      assert.ok(await page.evaluate(()=>document.body.scrollWidth <= innerWidth + 1));
    }
    const history = await text('#game-legend');
    assert.equal((await exportCSV()).length,1);
    await press('[data-order="15"][data-asset="1"]');
    await press('[data-order="-10"][data-asset="0"]');
    await press('#advance');
    assert.equal(await text('#round-count'),'02 / 24');
    assert.equal((await exportCSV()).length,1+8*3);
    assert.equal(await page.locator('[data-order="0"][aria-pressed="true"]').count(),3);
    const newNav = await text('#my-nav');
    await press('#new-game');
    await press('#game-cancel');
    assert.equal(await text('#my-nav'),newNav);
    await press('[data-order="5"][data-asset="2"]');
    await press('#advance');
    await press('#finish');
    await press('#game-accept');
    await page.locator('#review').waitFor();
    assert.match(await text('#market-reveal'),/0123ABCD/);
    assert.equal((await exportCSV()).length,1+24*8*3);
    assert.equal(await page.inputValue('#skip-turn'),'delay');
    assert.match(await text('#review-explain'),/expire/);
    const delayedResult = await text('#review-result');
    await select('#skip-turn','hold');
    assert.match(await text('#review-explain'),/starting assets/);
    assert.notEqual(await text('#review-result'),delayedResult);
    await select('#skip-turn',"1");
    const alt1 = await text('#review-result');
    await select('#skip-turn',"2");
    assert.notEqual(await text('#review-result'),alt1);
    await press('#rematch');
    assert.equal(await text('#game-legend'),history);
    await press('#finish');
    await press('#game-accept');
    assert.match(await text('#result-copy'),/tracked Buy & hold/);
    assert.equal(await page.locator('#review').isVisible(), false);
    await press('nav a[href="#research"]');
    await page.locator('#forest').waitFor();
    const [brief] = await Promise.all([page.waitForEvent("download"), press("#paper-download")]);
    assert.equal(brief.suggestedFilename(),"when-orders-wait.pdf");
    const pdf = [];
    for await (const part of await brief.createReadStream()) pdf.push(part);
    assert.equal(Buffer.concat(pdf).subarray(0,5).toString(),"%PDF-");
    const base = await text('#finding');
    assert.match(await text('#stress-summary'),/added/);
    await select('#jump-variant','symmetric');
    assert.match(await text('#stress-summary'),/cost/);
    assert.equal(await text('#finding'),base);
    assert.equal(await page.locator('.seed-row').count(),5);
    const masked = await text('#refit-difference');
    await select('#refit-model','rolling');
    assert.notEqual(await text('#refit-difference'),masked);
    const rolling = await text('#refit-difference');
    await select('#refit-mix','crash');
    assert.notEqual(await text('#refit-difference'),rolling);
    await select('#refit-model','no_baseline');
    assert.match(await text('#refit-description'),/inventory/);
    await press('#try-transfer');
    assert.equal(await page.locator('#refit-study').isVisible(),false);
    assert.match(await text('#finding'),/trails Buy & hold/);
    await press('[data-lag="0"]');
    await select('#opponent','fixed');
    await press('[data-part="1"]');
    assert.match(await text('#bridge-detail'),/Exposure timing/);
    for (const mode of ["trend","reversal","shock","noise","rotation","synthetic"]) {
      await select('#sample',mode);
      assert.doesNotMatch(await text('#research'),/NaN|undefined|Infinity/);
    }
    await press('[data-lag="1"]');
    assert.equal(await text('#finding'),base);
    const full = await exportCSV();
    assert.ok(full.length>1000 && full.some(line=>line.includes("historical,delayed")));
    assert.ok(full.some(line=>line.includes("refit_balanced,delayed,Rolling forecast,regime_minus_control")));
    await press('#study-replay');
    await page.locator('#replay').waitFor();
    assert.equal(await text('#main-value'),delayed);
    await press('nav a[href="#research"]');
    await press('#research a[href="#benchmarks"]');
  } else {
    await press('nav a[href="#benchmarks"]');
  }

  await page.locator("#benchmarks").waitFor();
  const equal = await text("#mix-effect");
  await slide("#mix",0);
  assert.notEqual(await text("#mix-effect"), equal);
  await press("#equal-weight");
  assert.equal(await text("#mix-effect"), equal);
  for (const value of await page.locator("#metric option").evaluateAll(nodes => nodes.map(n => n.value))) {
    await select("#metric", value);
    assert.doesNotMatch(await text("#comparison"), /NaN|Infinity|undefined/);
  }
  const summary = await exportCSV();
  assert.ok(summary.length > 100 && summary[0].includes("ci_high"));
  await select("#test-scenario","shock");
  await press("#open-path");
  await page.locator("#replay").waitFor();
  assert.equal(await page.inputValue("#scenario"), "shock");
  const crash = await text("#main-value");
  await press('[data-outcome="neutral"]');
  const neutral = await text("#main-value");
  await press('[data-outcome="rally"]');
  assert.notEqual(await text("#main-value"), neutral);
  assert.notEqual(await text("#main-value"), crash);
  await capture("rally");
  await press('[data-outcome="crash"]');
  assert.equal(await text("#main-value"), crash);
  await press('nav a[href="#method"]');
  await page.locator("#method").waitFor();
  assert.deepEqual(errors, []);
  console.log("Offline replay, challenge when present, research, order inspection and CSV checks passed.");
}

module.exports = checkDemo;
if (require.main === module) {
  (async () => {
    const browser = await chromium.launch({channel: "chrome"});
    try { await checkDemo(await browser.newPage(), process.argv[2]); }
    finally { await browser.close(); }
  })().catch(e => { console.error(e); process.exitCode = 1; });
}
