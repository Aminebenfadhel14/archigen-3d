// Verify an actual user upload through Vite and the running FastAPI service.
// Usage: node scripts/verify_room_classification.cjs PATH_TO_PLAN
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  assert.ok(process.argv[2], 'Pass the floorplan path');
  const output = path.resolve(__dirname, '../outputs/room-classification-audit');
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
    await page.click('[data-testid=view-2d]');
    console.log('Workspace starts empty; uploading the supplied plan.');
    const responsePromise = page.waitForResponse(response =>
      response.url().endsWith('/predict/floorplan') && response.request().method() === 'POST',
      { timeout: 120000 });
    const input = await page.$('input[type=file]');
    await input.uploadFile(path.resolve(process.argv[2]));
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    const result = await response.json();
    console.log(`Upload returned ${result.rooms.length} rooms.`);
    await page.waitForSelector('.analyze-action:not(:disabled)', { timeout: 30000 });
    await page.waitForFunction(count => document.querySelectorAll('.room-polygon').length === count,
      { timeout: 30000 }, result.rooms.length);
    const badges = await page.$$eval('.room-centroid-badge', nodes => nodes.map(node => ({
      id: node.dataset.roomId,
      text: [...node.querySelectorAll('tspan')].map(span => span.textContent),
    })));
    let textBadges = 0;
    for (const badge of badges) {
      const index = Number(badge.id.replace('room_', ''));
      const room = result.rooms[index];
      assert.equal(badge.text[0], room.room_type);
      if (room.classification_source === 'plan_text') {
        assert.equal(badge.text[2], `Plan text ${Math.round(room.text_confidence * 100)}%`);
        textBadges++;
      }
    }
    if (result.rooms.some(room => room.classification_source === 'plan_text')) assert.ok(textBadges > 0);
    await page.screenshot({ path: path.join(output, 'studio-classification.png'), fullPage: true });
    assert.deepEqual(errors, []);
    const report = { file: process.argv[2], rooms: result.rooms.length,
      unclassified: result.rooms.filter(room => room.room_type === 'Unclassified Room').length,
      textBadges, badges, errors };
    fs.writeFileSync(path.join(output, 'ui-verification.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
