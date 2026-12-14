// UI regression: empty startup, shared navigation font, and furniture persistence.
// Uses a bundled GLB as the generation response; does not run a neural model or
// write anything to the user's furniture library. Requires Vite on port 3000.
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  const output = path.resolve(__dirname, '../outputs/workspace-session');
  fs.mkdirSync(output, { recursive: true });
  const glb = fs.readFileSync(path.resolve(__dirname, '../frontend/public/models/furniture/dining_chair.glb'));
  const modelUrl = 'data:model/gltf-binary;base64,' + glb.toString('base64');
  const hash = value => crypto.createHash('sha256').update(value).digest('hex');
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    headless: true,
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=d3d11', '--enable-webgl'],
  });
  let generationRequests = 0, floorplanRequests = 0, finishGeneration;
  const errors = [], checks = [];
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1600, height: 1000 });
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (message.type() === 'error' && message.text().includes('GLB preview load error')) errors.push(message.text());
    });
    await page.setRequestInterception(true);
    page.on('request', request => {
      if (request.url().includes('/predict/floorplan')) floorplanRequests++;
      if (request.url().includes('/furniture/generate-3d')) {
        generationRequests++;
        const payload = JSON.parse(request.postData());
        finishGeneration = () => request.respond({ status: 200, contentType: 'application/json', body: JSON.stringify({
          status: 'success', id: 'ui_session_chair', name: payload.name, category: 'chair',
          model_glb_base64: modelUrl, dimensions_m: [.5, .5, .85],
          num_vertices: 100, num_faces: 100, engine: 'UI regression fixture',
        }) });
        return;
      }
      request.continue();
    });
    await page.goto('http://127.0.0.1:3000/#studio', { waitUntil: 'networkidle0' });
    await page.waitForSelector('[data-testid=floorplan-empty]');
    assert.equal(floorplanRequests, 0);
    assert.equal(await page.$('.room-polygon'), null);
    assert.equal(await page.$('.viewer-panel canvas'), null);
    assert.ok(await page.$eval('.analyze-action', button => button.disabled));
    const fonts = await page.evaluate(() => ({
      brand: getComputedStyle(document.querySelector('.studio-brand')).fontFamily,
      navigation: [...document.querySelectorAll('.workspace-navigation button')].map(button => getComputedStyle(button).fontFamily),
    }));
    assert.ok(fonts.navigation.every(font => font === fonts.brand));
    checks.push('Empty startup makes no floorplan inference request; navigation uses the brand font.');
    await page.screenshot({ path: path.join(output, 'empty-desktop.png'), fullPage: true });
    await page.setViewport({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.screenshot({ path: path.join(output, 'empty-mobile.png'), fullPage: true });
    await page.setViewport({ width: 1600, height: 1000 });

    await page.click('[data-testid=nav-generative]');
    await page.waitForSelector('#furniture-name');
    await page.$eval('#furniture-name', input => input.select());
    await page.type('#furniture-name', 'Session test chair');
    await page.click('[data-testid=generate-furniture]');
    await page.waitForFunction(() => document.querySelector('[data-testid=generate-furniture]')?.disabled);
    await page.click('[data-testid=nav-floorplan]');
    await page.click('[data-testid=nav-generative]');
    assert.ok(await page.$eval('[data-testid=generate-furniture]', button => button.disabled));
    assert.equal(await page.$eval('#furniture-name', input => input.value), 'Session test chair');
    await page.click('[data-testid=nav-floorplan]');
    assert.ok(finishGeneration, 'Generation request was received');
    await finishGeneration();
    await page.click('[data-testid=nav-generative]');
    await page.waitForSelector('.model-result-bar');
    checks.push('Pending generation survives navigation and completes while its page is unmounted.');

    const verifyModel = async label => {
      await page.waitForSelector('.model-result-bar');
      await page.waitForSelector('.furniture-stage canvas');
      await page.evaluate(() => {
        window.__downloadHref = null;
        const captureDownload = event => {
          const anchor = event.target.closest('a[download]');
          if (anchor) {
            event.preventDefault();
            window.__downloadHref = anchor.href;
            document.removeEventListener('click', captureDownload, true);
          }
        };
        document.addEventListener('click', captureDownload, true);
        [...document.querySelectorAll('.model-result-bar button')].find(button => button.textContent.includes('Download GLB')).click();
      });
      const downloaded = await page.evaluate(() => window.__downloadHref);
      assert.equal(hash(downloaded), hash(modelUrl));
      assert.equal(await page.$eval('#furniture-name', input => input.value), 'Session test chair');
      assert.equal(generationRequests, 1);
      checks.push(label);
    };
    await verifyModel('Completed model can still be downloaded without a second generation request.');
    await page.select('.model-result-bar select', 'armchair');
    await page.click('[data-testid=studio-facade]');
    await page.click('[data-testid=studio-furniture]');
    await verifyModel('Furniture → Facades → Furniture preserves the result.');
    assert.equal(await page.$eval('.model-result-bar select', select => select.value), 'armchair');
    await page.click('[data-testid=nav-floorplan]');
    await page.click('[data-testid=nav-generative]');
    await verifyModel('Generative Studio → Floorplan → Generative Studio preserves the result.');
    assert.equal(await page.$eval('.model-result-bar select', select => select.value), 'armchair');
    await page.click('.showcase-link');
    await page.waitForSelector('iframe[title="ArchiGen 3D Showcase Tour"]');
    await page.waitForFunction(() => !document.querySelector('.architectural-unroll-overlay'));
    await page.evaluate(() => { location.hash = '#studio'; });
    await page.waitForSelector('[data-testid=nav-generative]');
    await page.waitForFunction(() => !document.querySelector('.architectural-unroll-overlay'));
    await verifyModel('Showcase → Studio preserves the result.');
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await page.screenshot({ path: path.join(output, 'furniture-restored.png'), fullPage: true });
    assert.equal(floorplanRequests, 0);
    assert.deepEqual(errors, []);
    const report = { checks, fonts, generationRequests, floorplanRequests, errors,
      generation: 'UI fixture from the bundled furniture catalog; no neural generation or library write.' };
    fs.writeFileSync(path.join(output, 'verification.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
