#!/usr/bin/env node
// Offline integration check. Use a temporary browser profile and no network.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");

const root = path.resolve(__dirname, "../results");
const file = pathToFileURL(path.join(root, "SMFVI_GF_Explorer.html")).href;
const pictures = process.env.M5B_SCREENSHOTS;

async function check(browser, width, height) {
  const mobile = width < 600;
  const context = await browser.newContext({viewport: {width, height}, offline: true,
    isMobile: mobile, hasTouch: mobile, acceptDownloads: true});
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", msg => {if (msg.type() === "error") errors.push(msg.text());});
  page.on("request", r => {if (/^https?:/.test(r.url())) errors.push(r.url());});
  const el = id => page.locator("#m5b-" + id);
  const show = async name => {
    await page.locator('[aria-controls="m5b-' + name + '"]').click();
    assert(await el(name).isVisible(), name);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert(overflow <= 0, "Page wider than viewport");
    const tablesFit = await page.locator("#m5b .rb-scroll:visible").evaluateAll(
      zones => zones.every(zone => zone.scrollWidth <= zone.clientWidth));
    assert(tablesFit, "A measurement table clips or needs horizontal scrolling");
    if (pictures) {
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({path:path.join(pictures, name+"-"+width+".png"),fullPage:true});
    }
  };
  const getDownload = async selector => {
    const pending = page.waitForEvent("download");
    await page.locator(selector).first().click();
    const f = await pending;
    return [f.suggestedFilename(), fs.readFileSync(await f.path())];
  };
  try {
    await page.goto(file + "#tabM5b");
    assert.deepEqual(errors, []);
    assert(await page.locator("#tabM5b").isVisible());
    await show("maps");
    assert.equal(await el("gene").inputValue(), "IGKC");
    const maps = page.locator("#m5b-fields canvas");
    assert.equal(await maps.count(),5);
    assert.match(await page.locator("#m5b-fields figure:last-child small").innerText(),/0\.924/);
    const method = page.locator("#m5b .rb-method summary");
    await method.click();
    assert(await page.locator("#m5b .rb-method p").first().isVisible());
    await method.click();
    const old = await el("coordinate").innerText();
    // Target grid cells, not fixed CSS pixels. (3, 10) is empty in tonsil.
    const mapBox = await maps.first().boundingBox();
    const choose = (i, j) => maps.first().click({position:{
      x: (i+.5)*mapBox.width/50, y: (j+.5)*mapBox.height/50}});
    await choose(3,10);
    assert.equal(await el("coordinate").innerText(),old);
    await choose(25,25);
    assert.match(await el("coordinate").innerText(),/637\.5, 637\.5/);
    await el("position").press("ArrowRight");
    const [mapName, raw] = await getDownload("#m5b-map-csv");
    assert.equal(mapName,"humantonsil_IGKC_q2_m80_s101.csv");
    assert.equal(raw.toString().trim().split("\n").length, 2493);
    for (const [tissue, markers] of [["GSE263333_E13",5],["humantonsil",3],["humanspleen",4]]) {
      await el("tissue").selectOption(tissue);
      assert.equal(await el("gene").locator("option").count(),markers);
      for (const q of ["2","3"]) for (const w of ["40","80"]) {
        await el("factor").selectOption(q);
        await el("width").selectOption(w);
        await el("gene").selectOption({index:markers-1});
        assert.equal(await maps.count(),5);
        const pixels = await maps.evaluateAll(cs => cs.map(c =>
          new Set(new Uint32Array(c.getContext("2d").getImageData(0,0,500,500).data.buffer)).size));
        assert(pixels.every(n => n > 4));
        assert(!/NaN|undefined/.test(await el("fields").innerText()));
      }
    }
    await show("results");
    assert.equal(await el("scores").locator("tbody tr").count(),4);
    assert.equal(await el("pairs").locator("tbody tr").count(),3);
    for (const metric of ["common_r","within_r","energy_error","marker_CD74"]) {
      await el("endpoint").selectOption(metric);
      assert.equal(await el("scores").locator("thead th").count(),9);
      assert(!/NaN|undefined/.test(await el("scores").innerText()));
      assert(await el("scores").evaluate(t => t.scrollWidth <= t.clientWidth));
    }
    assert.match(await el("scores").locator("thead th").last().innerText(), /CD74 r/);
    assert.match(await el("pair-note").innerText(),/marker r/);
    await el("pool").check();
    assert(await el("width").isDisabled());
    await el("tissue").selectOption("GSE263333_E13");
    assert.match(await el("scores").innerText(), /0\.713/);
    await el("endpoint").selectOption("h1_w1");
    assert.match(await el("pair-note").innerText(),/Negative/);
    await show("check");
    assert.match(await el("contrast").innerText(),/18,000/);
    assert.match(await el("contrast").innerText(),/12,600/);
    await el("historical").click();
    assert(await page.locator("#tabM5").isVisible());
    await page.locator('[aria-controls="m5-certificate"]').click();
    assert(await page.locator("#m5-certificate").isVisible());
    await page.locator("#navM5b").click();
    await show("downloads");
    await el("figure").evaluate(img => img.decode());
    assert.equal(await el("figure").evaluate(img => img.naturalWidth),2400);
    for (const key of ["pdf","png","m5b_registered_superres_runs.csv","m5b_registered_superres_stats.json",
                      "m5b_registered_vs_unregistered_certificate.csv"]) {
      const [name, bytes] = await getDownload('#m5b-downloads [data-rb-file="'+key+'"]');
      const expected = fs.readFileSync(path.join(root,key.length === 3 ? "figures" : "",name));
      assert(bytes.equals(expected),name);
    }
    await page.locator("body > nav > button").first().click();
    assert(await page.locator("#tabM4a").isVisible());
    await page.goto(file+"#tabM5");
    await page.locator("#tabM5").waitFor({state:"visible"});
    await page.locator('[aria-controls="m5-maps"]').click();
    assert(await page.locator("#m5-maps").isVisible());
    assert.deepEqual(errors, []);
    console.log(width+"×"+height+" offline checks passed");
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({headless:true, executablePath: process.env.CHROME || undefined});
  try {
    await check(browser,1440,970);
    await check(browser,768,1024);
    await check(browser,390,844);
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exitCode=1;});
