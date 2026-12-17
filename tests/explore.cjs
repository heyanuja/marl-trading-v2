// Lab, challenge links and history navigation on the self-contained release.
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function explore(browser, url) {
  const page = await browser.newPage({viewport:{width:1440,height:950}});
  const issues = [];
  page.on("pageerror", error => issues.push(error.message));
  page.on("request", request => {
    if (request.url().startsWith("http") && new URL(request.url()).origin !== new URL(url).origin) {
      issues.push(request.url());
    }
  });
  page.setDefaultTimeout(20000);
  const press = sel => page.locator(sel).click();
  const text = sel => page.innerText(sel);
  const open = hash => page.goto(url + hash);
  const shown = sel => page.waitForSelector(sel,{state:"visible"});
  const share = async (button = "#share") => {
    await press(button);
    const link = new URL(await page.inputValue("#share-url"));
    assert.equal(link.origin+link.pathname,"https://heyanuja.github.io/marl-trading-v2/");
    await press("#share-close");
    return link.hash;
  };
  const csvRows = async () => {
    const [csv] = await Promise.all([page.waitForEvent("download"),press("#export")]);
    const bytes = [];
    for await (const part of await csv.createReadStream()) bytes.push(part);
    return Buffer.concat(bytes).toString().split("\r\n");
  };
  const fit = async widths => {
    for (const width of widths) {
      await page.setViewportSize({width,height:860});
      const overflow = await page.evaluate(() => {
        const elems = [document.body,...document.querySelectorAll(".mast-inner, nav,.lab-grid,.lab-head,.lab-row,.lab-data")];
        return elems.filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.className || el.nodeName);
      });
      assert.deepEqual(overflow,[],"Overflow at " + width);
    }
  };
  const done = () => shown("#lab-inspect");
  await open("#lab");
  await done();
  assert.equal(await page.locator(".lab-cell").count(),60);
  assert.equal(await page.locator("#lab-fits button").count(),5);
  await page.emulateMedia({forcedColors:"active"});
  for (const [tone,mark] of [["up","✓"],["down","×"]]) {
    const marker = await page.locator(".lab-cell."+tone).first().evaluate(el=>getComputedStyle(el,"::before").content);
    assert.ok(marker.includes(mark));
  }
  await page.emulateMedia({forcedColors:"none"});
  assert.equal(await page.locator("#lab-board button").count(),7);
  await fit([320,375,390,411,520,591,691,769,841,966,981,1091,1150,1280,1311,1440]);
  await press('[data-trader="5"]');
  assert.equal(await text("#lab-mean"),"0.00 pp");
  assert.equal(await page.locator(".lab-cell.flat").count(),60);
  await press('[data-stat="cost"]');
  assert.equal(await text("#lab-mean"),"$0.00");
  await page.selectOption("#lab-seat","6");
  await press('[data-test="refill"]');
  await press("#lab-stop");
  assert.ok(await page.isDisabled("#export"));
  await press('[data-test="rule"]');
  await done();
  assert.match(await text("#lab-board"),/Filtered rule/);
  await press("#lab-custom");
  await press("#lab-reset");
  await press('#lab-form [type="submit"]');
  await done();
  assert.equal(await page.locator(".lab-cell.flat").count(),60);
  await press("#lab-custom");
  await press("#lab-reset");
  await page.locator("#lab-depth").evaluate(el=>{el.value=25;el.dispatchEvent(new Event("input"));});
  await press('#lab-form [type="submit"]');
  await done();
  await press('[data-stat="net"]');
  await press('[data-cell="26"]');
  await page.keyboard.press("ArrowRight");
  await press('[data-fit="3"]');
  assert.match(await text("#lab-path"),/Mean reversion · Path 04/);
  const records = await csvRows();
  assert.equal(records.length,1+60*5*7);
  const keys = records[0].split(",");
  const value = Number(records.find(s=>s.startsWith("reversal,4,71,7,")).split(",")[keys.indexOf("test_net")]);
  const cell = await text("#lab-readout"), link = await share();
  await press("#lab-replay");
  await shown("#replay");
  assert.match(await text("#changes"),/25% depth/);
  assert.match(await text("#changes"),/Seed 71/);
  assert.equal(await text("#main-value"),(10000*(1+value)).toLocaleString("en-US",{style:"currency",currency:"USD"}));
  await page.goBack();
  await done();
  assert.equal(await text("#lab-readout"),cell);
  await press("#lab-best");
  await open(link);
  await done();
  assert.equal(await text("#lab-readout"),cell);
  assert.match(await text("#lab-replay"),/71/);

  await open("#replay?market=shock&seed=43&path=7&step=32&seat=3&delay=1&event=rally&view=flow&asset=2&fee=10&depth=55&rule=1");
  await shown("#flow");
  const trades = await text("#main-value");
  assert.match(await text("#focus-label"),/Asset B/);
  const replay = await share();
  await open("#replay?market=__proto__&seed=x&view=bad&seat=0&step=-5&fee=99");
  await shown("#chart");
  assert.equal(await page.inputValue("#scenario"),"rotation");
  assert.equal(await page.inputValue("#scrub"),"96");
  await open(replay);
  await shown("#flow");
  assert.equal(await text("#main-value"),trades);
  assert.equal(await page.inputValue("#scrub"),"32");

  await open("#lab?market=trend&path=3&delay=1&horizon=1&refill=25");
  await done();
  await page.waitForFunction(()=>document.querySelector("#lab-change").innerText.includes("Horizon PPO"));
  assert.match(await text("#lab-control"),/25% refill/);
  await press("#lab-replay");
  await shown("#refill-strip");
  assert.match(await text("#focus-label"),/Horizon PPO/);
  assert.match(await text("#comparison-label"),/Regime PPO in seat 7/);
  await press("#refill-info");
  assert.match(await text("#explanation"),/outside depth/);
  await press("#info-close");
  await press('[data-depth="2"]');
  await shown("#flow");
  assert.match(await text("#focus-label"),/Asset C/);
  await open("#liquidity");
  await shown("#liquidity-matrix");
  assert.match(await text("#liquidity-result"),/No clear lead/);
  assert.equal(await page.locator("#liquidity-scenes > div").count(),5);
  await fit([320,375,390,590,691,876,1024,1311,1440]);
  await press('[data-study="blend"]');
  await page.waitForFunction(()=>document.querySelector("#liquidity-title").textContent.includes("Choosing"));
  assert.match(await text("#liquidity-condition"),/PRIMARY TEST/i);
  assert.match(await text("#liquidity-interval"),/0.062 pp/);
  const results = await csvRows();
  assert.equal(results.length,1+4*6*6);
  const heading = results[0].split(",");
  const pair = results.find(r => r.startsWith("adaptive,delayed,25,overall,50/50 blend,")).split(",");
  assert.equal(pair.length,heading.length);
  assert.equal(pair[heading.indexOf("paths")],"5120");
  assert.equal((100*Number(pair[heading.indexOf("score_gap")])).toFixed(3),"0.062");
  assert.equal((100*Number(pair[heading.indexOf("target_minus_policy_return")])).toFixed(3),"0.107");
  await press('[data-measure="return"]');
  assert.match(await text("#liquidity-wins"),/5 of 5/);
  await press('[data-timing="immediate"][data-speed="full"]');
  assert.match(await text("#liquidity-interval"),/0.241 pp/);
  await page.selectOption("#liquidity-opponent","fixed");
  const studyHash = await share();
  assert.match(studyHash,/rival=fixed/);
  await press('[data-study="horizon"]');
  await page.waitForFunction(()=>document.querySelector("#liquidity-opponent").value === "regime");
  await open(studyHash);
  await page.waitForFunction(()=>document.querySelector("#liquidity-opponent").value === "fixed");
  await press('[data-timing="delayed"][data-speed="slow"]');
  await press("#liquidity-lab");
  await done();
  assert.match(await text("#lab-control"),/50\/50 blend/);
  assert.match(await text("#lab-change"),/Adaptive blend/);
  await press("#lab-replay");
  await shown("#blend-readout");
  assert.match(await text("#comparison-label"),/50\/50 blend/);
  await press("#blend-readout");
  assert.match(await text("#explanation"),/weight to Horizon PPO/);
  await press("#info-close");
  await press("#settings");
  assert.equal(await page.inputValue("#replay-policy"),"adaptive");
  assert.ok(await page.isDisabled("#rule"));
  await press("#close");
  await open("#challenge?market=acdc1000");
  await shown("#ticket");
  const history = await text("#game-legend");
  await press('[data-order="15"][data-asset="1"]');
  await press("#advance");
  assert.equal(await share(),"#challenge?market=ACDC1000");
  await press("#finish");
  await press("#game-accept");
  const score = await text("#my-nav");
  const challenge = await share("#invite");
  assert.match(challenge,/^#challenge\?market=ACDC1000&run=[a-z0-9]{48}$/);
  await open(challenge);
  await shown("#match-invite");
  assert.equal(await text("#game-legend"),history);
  assert.ok(!(await text("#match-invite")).includes(score));
  await press("#finish");
  await press("#game-accept");
  assert.ok((await text("#match-invite")).includes(score));
  assert.equal(await page.inputValue("#skip-turn"),"friend");
  assert.match(await text("#review-explain"),/separate auction/);
  await press("#rematch");
  await press('[data-order="15"][data-asset="1"]');
  await press("#advance");
  await press("#finish");
  await press("#game-accept");
  assert.match(await text("#match-invite"),/tied/);
  assert.equal(new URL(page.url()).hash,challenge);
  await press("#market-code");
  await page.fill("#enter-code","deadbeef");
  await press("#game-accept");
  await shown("#ticket");
  assert.equal(new URL(page.url()).hash,"#challenge?market=DEADBEEF");
  assert.ok(await page.isHidden("#match-invite"));
  await open("#challenge?market=0123ABCD&run="+"zz".repeat(24));
  await shown("#ticket");
  assert.ok(await page.isHidden("#match-invite"));
  assert.equal(new URL(page.url()).hash,"#challenge?market=0123ABCD");
  await open("#research?sample=historical&timing=immediate&opponent=fixed&part=1");
  await shown("#forest");
  assert.equal(await page.inputValue("#sample"),"historical");
  assert.equal(await page.inputValue("#opponent"),"fixed");
  const study = await share();
  await open("#research?sample=toString&opponent=__proto__");
  await page.waitForFunction(() => document.querySelector("#sample").value === "synthetic");
  await open(study);
  await page.waitForFunction(() => document.querySelector("#sample").value === "historical");
  assert.match(await text("#bridge-detail"),/Exposure timing/);
  await page.close();
  assert.deepEqual(issues,[]);
}

async function fallback(browser,url) {
  const p = await browser.newPage({viewport:{width:375,height:840}});
  await p.addInitScript(()=>{ window.Worker = undefined; });
  await p.goto(url+"#lab?market=trend&path=2");
  await p.waitForSelector("#lab-inspect",{state:"visible",timeout:50000});
  assert.equal(await p.locator(".lab-cell.flat").count(),60);
  assert.match(await p.innerText("#lab-path"),/Trending · Path 02/);
  await p.close();
}

(async () => {
  const arg = process.argv[2] || "demo.html";
  const url = arg.startsWith("https://") ? arg : pathToFileURL(arg).href;
  const browser = await chromium.launch({channel:"chrome",headless:true});
  try {
    await explore(browser,url);
    await fallback(browser,url);
    console.log("Paired simulations, worker fallback, CSV, deep links and shared challenges passed.");
  } finally { await browser.close(); }
})().catch(err=>{ console.error(err); process.exitCode=1; });
