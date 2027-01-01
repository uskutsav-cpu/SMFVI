#!/usr/bin/env node
// Use a local Playwright installation and CHROME=/path/to/chrome as needed.
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname, "../results");
const url = pathToFileURL(path.join(root, "SMFVI_GF_Explorer.html")).href;

async function verify(browser, width) {
  const context = await browser.newContext({
    offline: true, viewport: {width, height: 930}, acceptDownloads: true,
    isMobile: width < 600, hasTouch: width < 600
  });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => {if (/^https?:/.test(r.url())) errors.push(r.url());});
    page.setDefaultTimeout(12000);
    await page.goto(url+"#tabM4b");
    const checkWidth = async () => {
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert(overflow <= 0, "Overflow: "+overflow);
    };
    const download = async (sel, original) => {
      const event = page.waitForEvent("download");
      await page.locator(sel).click();
      const file = await event;
      assert(fs.readFileSync(await file.path()).equals(fs.readFileSync(path.join(root, original))));
    };
    await page.locator("#atlas-series").waitFor({state:"visible"});
    for (const series of ["0", "1"]) {
      await page.locator("#atlas-series").selectOption(series);
      const cells = page.locator("#m4b [data-trial]");
      assert.equal(await cells.count(),24);
      for (let i=0;i<24;i++) {
        const cell = cells.nth(i);
        await cell.click();
        assert.equal(await cell.getAttribute("aria-pressed"),"true");
      }
      await checkWidth();
    }
    await page.locator("[data-atlas=real]").click();
    assert.match(await page.locator("#atlas-body").innerText(), /Unstable training/);
    await checkWidth();
    await page.locator("#atlas-source").selectOption("real_gate/xenium.json");
    await download("#atlas-download","real_gate/xenium.json");
    await page.locator("[data-atlas=figure]").click();
    await checkWidth();
    assert(await page.locator("#atlas-body img").evaluate(async img=>{await img.decode();return img.naturalWidth>0;}));
    for (const ext of ["svg","pdf"]) {
      await download('#m4b [data-export="'+ext+'"]',"figures/fig11_m4b_atlas_scaling."+ext);
    }
    for (const name of ["tabM4a","tabM5","tabM5b","tabM6","tab9","tab7","tab8","tabM4b"]) {
      await page.locator('body > nav [aria-controls="'+name+'"]').click();
      assert.equal(new URL(page.url()).hash,"#"+name);
      assert(await page.locator("#"+name).isVisible());
    }
    await page.goto(url+"#m6");
    await page.locator("#tabM6").waitFor({state:"visible"});
    assert.deepEqual(errors,[]);
    console.log("Passed offline, "+width+" px, 48 cells, 3 downloads and routed tabs");
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME || undefined});
  try {
    for (const width of [1440,768,390]) await verify(browser,width);
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exitCode=1;});
