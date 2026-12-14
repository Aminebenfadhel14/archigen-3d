// Three-floor UI regression with a separate fourth building. Synthetic inference
// fixture tests registration, not neural accuracy. No model generation or saves.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  const { wallStrip } = await import('../frontend/src/geometry/houseGeometry.js');
  const out = path.resolve(__dirname, '../outputs/general-floors');
  fs.mkdirSync(out, { recursive: true });
  const rect = (x, z, w, d) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
  const fixture = { total_area_m2: 30.8, num_rooms: 4, rooms: [], walls: [], doors: [], windows: [], envelope: [] };
  for (let i = 0; i < 4; i++) {
    const x = .5 + i * 3.8, z = .5, corners = rect(x, z, 3, 3);
    fixture.envelope.push(rect(x - .1, z - .1, 3.2, 3.2));
    fixture.rooms.push({ id: `r${i}`, room_type: 'Bedroom', confidence: .88, classification_source: 'model',
      surface_m2: 7.7, polygon_points: rect(x + .11, z + .11, 2.78, 2.78) });
    const door = { id: `d${i}`, type: 'door', associated_wall: `w${i}_0`, position_meters: [x + 1.5, z], width_m: .9, height_m: 1.9, sill_m: 0 };
    fixture.doors.push(door);
    corners.forEach((a, j) => fixture.walls.push({ id: `w${i}_${j}`, axis_meters: [a, corners[(j + 1) % 4]],
      polygon_meters: wallStrip(a, corners[(j + 1) % 4], .2), thickness_m: .2, height_m: 2.5,
      is_exterior: true, is_front: i === 0 && j === 0, openings: j === 0 ? [door] : [] }));
  }
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    headless: true,
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=d3d11', '--enable-webgl'],
  });
  const errors = [], checks = [];
  let requests = 0;
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1600, height: 1000 });
    page.on('pageerror', error => errors.push(error.message));
    await page.setRequestInterception(true);
    page.on('request', request => {
      if (request.url().endsWith('/predict/floorplan')) {
        requests++;
        return request.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(fixture) });
      }
      request.continue();
    });
    const clickText = (selector, text) => page.evaluate((selector, text) => {
      const element = [...document.querySelectorAll(selector)].find(node => node.textContent.trim() === text);
      if (!element) throw new Error(`Missing control: ${text}`);
      element.click();
    }, selector, text);
    const paint = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const setInput = async (selector, value) => {
      await page.$eval(selector, input => input.select());
      await page.type(selector, String(value));
    };
    const mapClick = async (x, z) => {
      const point = await page.$eval('.registration-source-map', (svg, p) => {
        const point = new DOMPoint(...p).matrixTransform(svg.getScreenCTM()); return [point.x, point.y];
      }, [x, z]);
      await page.mouse.click(...point);
    };
    await page.goto('http://127.0.0.1:3000/#studio', { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid=floorplan-empty]');
    const png = await page.evaluate(() => {
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 512;
      const ctx = canvas.getContext('2d'); ctx.fillStyle = 'white'; ctx.fillRect(0, 0, 512, 512);
      ctx.strokeStyle = '#222'; ctx.lineWidth = 6; ctx.font = '12px sans-serif'; ctx.fillStyle = '#222';
      for (let i = 0; i < 4; i++) {
        const x = (.5 + i * 3.8) / .03;
        ctx.strokeRect(x, .5 / .03, 3 / .03, 3 / .03); ctx.fillText(`Drawing ${i + 1}`, x + 12, 70);
      }
      return canvas.toDataURL('image/png').split(',')[1];
    });
    const filename = path.join(out, 'four-drawings.png'); fs.writeFileSync(filename, Buffer.from(png, 'base64'));
    await (await page.$('input[aria-label="Upload floorplan"]')).uploadFile(filename);
    await page.waitForSelector('.room-polygon');
    assert.equal(await page.$('select[aria-label="Visible building levels"]'), null);
    await page.click('[data-testid=arrange-floors]');
    await page.waitForSelector('[role=dialog]');
    assert.equal((await page.$$('.registration-panel')).length, 4);
    assert.ok(await page.$eval('.registration-footer .primary-action', button => button.disabled));
    await clickText('.registration-actions button', 'Use all drawings as floors');
    assert.equal(await page.$('.viewer-panel select[aria-label="Visible building levels"]'), null, 'draft does not leak into main viewer');
    await clickText('.registration-footer button', 'Cancel');
    assert.equal(await page.$('select[aria-label="Visible building levels"]'), null);
    checks.push('Detected regions remain separate until confirmation; cancel discards the draft.');

    await page.click('[data-testid=arrange-floors]');
    await clickText('.registration-actions button', 'Use all drawings as floors');
    await page.select('[aria-label="Floor for Drawing 4"]', 'separate');
    await setInput('[aria-label="Name for Drawing 3"]', 'Second floor');
    await setInput('[aria-label="Height for Drawing 1"]', '3');
    await page.click('[aria-label="Remove Drawing 4"]');
    await clickText('.registration-actions button', 'Draw a region');
    await mapClick(11.7, .3); await mapClick(15.1, 3.7);
    await page.waitForSelector('[aria-label="Floor for Custom drawing 0"]');
    assert.equal(await page.$eval('[aria-label="Floor for Custom drawing 0"]', select => select.value), 'separate');
    await page.click('.registration-panel[data-panel-id="panel_1"] .registration-panel-title button');
    await setInput('[aria-label="Corner X for Drawing 2"]', '4.3');
    await setInput('[aria-label="Corner X for Drawing 2"]', '4.2');
    await paint();
    assert.ok(await page.$eval('.registration-footer .primary-action', button => !button.disabled));
    await page.screenshot({ path: path.join(out, 'arrangement-editor.png'), fullPage: true });
    await clickText('.registration-preview-heading button', '3D preview');
    await page.waitForSelector('.registration-preview canvas'); await paint();
    await page.screenshot({ path: path.join(out, 'arrangement-preview.png'), fullPage: true });
    await clickText('.registration-footer button', 'Apply floor arrangement');
    await page.waitForSelector('.viewer-panel select[aria-label="Visible building levels"]');
    const levelSelect = '.viewer-panel select[aria-label="Visible building levels"]';
    const labels = await page.$$eval(levelSelect + ' option', options => options.map(option => option.textContent));
    assert.ok(labels.includes('Ground floor') && labels.includes('Upper floor') && labels.includes('Second floor'));
    assert.ok(labels.some(label => label.includes('separate')));
    assert.equal(labels.length, 5);
    await page.select(levelSelect, 'floor_2'); await paint();
    await page.screenshot({ path: path.join(out, 'second-floor.png'), fullPage: true });
    await page.select(levelSelect, 'all');
    checks.push('Three floors and a manually redrawn separate building apply correctly; each floor is selectable.');

    await page.click('.analyze-action');
    await page.waitForFunction(() => !document.querySelector('.analyze-action').disabled);
    assert.equal((await page.$$(levelSelect + ' option')).length, 5);
    await page.click('[data-testid=arrange-floors]');
    assert.equal(await page.$eval('[aria-label="Height for Drawing 1"]', input => input.value), '3');
    assert.equal(await page.$eval('[aria-label="Name for Drawing 3"]', input => input.value), 'Second floor');
    checks.push('Re-analysis and reopening preserve floor names, heights, panel regions and assignments.');
    await page.setViewport({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.screenshot({ path: path.join(out, 'arrangement-mobile.png'), fullPage: true });
    await clickText('.registration-footer button', 'Keep all drawings separate');
    assert.equal(await page.$('select[aria-label="Visible building levels"]'), null);
    checks.push('The editor fits mobile, and clearing registration restores separate drawings.');
    assert.equal(requests, 2); assert.deepEqual(errors, []);
    const report = { checks, requests, errors, source: 'Synthetic 3-floor + detached-building UI fixture, not a model benchmark.' };
    fs.writeFileSync(path.join(out, 'verification.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
