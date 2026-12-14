// Live regression: upload the actual sample into an empty workspace, then show
// all levels, ground only, and upper only. No mocked inference or traced rooms.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  const output = path.resolve(__dirname, '../outputs/uploaded-levels');
  fs.mkdirSync(output, { recursive: true });
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    headless: true,
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=d3d11', '--enable-webgl'],
  });
  const errors = [];
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1600, height: 1000 });
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:3000/#studio', { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid=floorplan-empty]');
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/predict/floorplan')
      && response.request().method() === 'POST', { timeout: 120000 });
    const input = await page.$('input[aria-label="Upload floorplan"]');
    await input.uploadFile(path.resolve(__dirname, '../frontend/public/sample_floorplan.png'));
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    const detection = await response.json();
    await page.waitForSelector('select[aria-label="Visible building levels"]', { timeout: 30000 });
    await page.click('[data-testid=view-3d]');
    const select = 'select[aria-label="Visible building levels"]';
    const options = await page.$$eval(select + ' option', nodes => nodes.map(option => ({ value: option.value, label: option.textContent })));
    assert.deepEqual(options, [
      { value: 'all', label: 'All levels' }, { value: 'ground', label: 'Ground floor' }, { value: 'upper', label: 'Upper floor' },
    ]);
    for (const level of ['ground', 'upper', 'all']) {
      await page.select(select, level);
      await page.waitForFunction(value => document.querySelector('select[aria-label="Visible building levels"]')?.value === value, {}, level);
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      await page.screenshot({ path: path.join(output, level + '.png'), fullPage: true });
    }
    await page.click('[data-testid=arrange-floors]');
    await page.waitForSelector('[role=dialog]');
    assert.ok(await page.$eval('.registration-footer .primary-action', button => !button.disabled), 'live detected geometry can be registered in the general editor');
    await page.screenshot({ path: path.join(output, 'live-arrangement.png'), fullPage: true });
    await page.click('.registration-footer .primary-action');
    const generalOptions = await page.$$eval(select + ' option', nodes => nodes.map(option => option.value));
    assert.deepEqual(generalOptions, ['all', 'floor_0', 'floor_1']);
    await page.click('.analyze-action');
    await page.waitForFunction(() => !document.querySelector('.analyze-action').disabled);
    assert.deepEqual(await page.$$eval(select + ' option', nodes => nodes.map(option => option.value)), generalOptions);
    assert.deepEqual(errors, []);
    const report = { startup: 'empty', source: 'Live neural API upload; known floor registration, no replacement of model rooms.',
      detectedRooms: detection.rooms.length, options, generalEditor: 'applied and preserved through live API re-analysis', errors };
    fs.writeFileSync(path.join(output, 'verification.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
