// Optional offline acceptance test. Run with Node, Playwright and Chrome available.
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function checkDemo(page, file = "demo.html", capture = async () => {}) {
  page.setDefaultTimeout(5000);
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
  assert.equal(await page.locator(".rank").count(), 6);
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
  await press('[data-seat="0"]');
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
  assert.equal(orders.length, 1 + steps * 6 * 3);
  assert.ok(orders[0].includes("closing_units"));
  await press('nav a[href="#benchmarks"]');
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
  console.log("Offline replay, controls, charts, order inspection and both CSV exports passed.");
}

module.exports = checkDemo;
if (require.main === module) {
  (async () => {
    const browser = await chromium.launch({channel: "chrome"});
    try { await checkDemo(await browser.newPage(), process.argv[2]); }
    finally { await browser.close(); }
  })().catch(e => { console.error(e); process.exitCode = 1; });
}
