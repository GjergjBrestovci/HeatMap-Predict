/* A smoke test of "draw your own" in a real browser (headless Chromium through playwright-core). Not part of
   the test suite: it needs playwright-core, a Chromium and the site served over HTTP.

   python3 -m http.server 8765 --bind 127.0.0.1 --directory site
   PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core CHROME=/path/to/chrome node tests/draw_smoke.js [screenshots/]

   Map tiles and the address search are answered with a blank image: nothing goes out. It checks
   - a shape drawn with the mouse, and one with the keyboard only, give cells on the map and the note;
   - too few corners, a crossing, a shape outside the city and one too small give their message;
   - the worker, given the exact outlines of prepared sites as corners, gives the committed numbers;
   - no errors on the page. With a folder it also takes screenshots on a desktop and on a phone.
   Prints one JSON object and ends with code 1 if a check failed. */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const S = require('../site/scenario.js');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.SITE_URL || 'http://127.0.0.1:8765/';
const SHOTS = process.argv[2] || null;
const BLANK = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=', 'base64');
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });

function csv(file) {
  const [head, ...rows] = fs.readFileSync(file, 'utf8').trim().split('\n').map(l => l.split(','));
  return rows.map(r => Object.fromEntries(r.map((v, i) => [head[i], v])));
}

// Prepared sites with one ring and no hole: a reader could draw them corner for corner.
const exact = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(ROOT, 'tests', 'data', 'what_if_outlines_utm33.geojson.gz'))));
const SITES = ['car_park-18058', 'car_park-5950', 'park-75'];
const corners = Object.fromEntries(exact.features.filter(f => SITES.includes(f.properties.site)).map(f => {
  const ring = f.geometry.coordinates[0];
  return [f.properties.site, ring.slice(0, -1).map(p => S.lonlat33(p[0], p[1]))];
}));
const summary = csv(path.join(ROOT, 'results', 'what_if', 'summary.csv'));

async function page(browser, viewport, hash) {
  const p = await browser.newPage({ viewport, deviceScaleFactor: 1, hasTouch: viewport.width < 700, isMobile: viewport.width < 700 });
  p.errors = [];
  p.on('pageerror', e => p.errors.push(String(e)));
  p.on('console', m => { if (m.type() === 'error') p.errors.push(m.text()); });
  await p.route(/tile\.openstreetmap\.org|nominatim\.openstreetmap\.org/, r => r.fulfill({ status: 200, contentType: 'image/png', body: BLANK }));
  await p.goto(BASE + hash);
  await p.waitForFunction(() => document.getElementById('load-error').hidden);
  return p;
}

async function mapBox(p) { return p.locator('#map').boundingBox(); }
const note = p => p.locator('#scenario-note').innerText();
const hint = p => p.locator('#draw-hint').innerText();

async function waitResult(p) {
  await p.waitForFunction(() => /°C/.test(document.getElementById('scenario-note').textContent) &&
    !document.getElementById('scenario-legend').hidden, null, { timeout: 60000 });
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  // ---------------------------------------------------------------- desktop, the mouse
  const d = await page(browser, { width: 1280, height: 800 }, '#at=16/48.2691/16.4198');
  await d.click('#draw-start');
  check('the bar is shown', await d.locator('#draw-bar').isVisible());
  let b = await mapBox(d);
  const cx = b.x + b.width / 2, cy = b.y + b.height / 2;
  for (const [dx, dy] of [[-90, -70], [90, -70]]) await d.mouse.click(cx + dx, cy + dy);
  await d.click('#draw-done');
  check('two corners: a message', /three/.test(await hint(d)), await hint(d));
  await d.mouse.click(cx + 90, cy + 70);
  await d.mouse.click(cx - 90, cy + 70);
  if (SHOTS) await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-corners.png') });
  await d.locator('input[value="trees"]').check({ force: true }).catch(() => {});
  await d.click('#draw-done');
  const busy = await d.locator('#draw-bar.busy').count();
  await waitResult(d);
  const text = await note(d);
  check('mouse: a result', /Drawn shape as a park with trees/.test(text) && /Inside: −/.test(text), text);
  check('mouse: progress was shown', busy === 1);
  check('mouse: the address does not name the shape', !/scenario=/.test(await d.evaluate(() => location.hash)));
  check('mouse: the status line', /done in/.test(await d.locator('#draw-status').innerText()), await d.locator('#draw-status').innerText());
  if (SHOTS) await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-result.png') });

  // ---------------------------------------------------------------- the link to the shape
  const hash = await d.evaluate(() => location.hash);
  check('link: the address holds cover and corners', /&draw=trees&corners=(-?[\d.]+,-?[\d.]+;){3}-?[\d.]+,-?[\d.]+(&|$)/.test(hash), hash);
  await d.context().grantPermissions(['clipboard-read', 'clipboard-write']);
  await d.focus('#draw-share');
  await d.keyboard.press('Enter');
  await d.waitForFunction(() => document.getElementById('draw-link-status').textContent !== '');
  const link = await d.locator('#draw-link').inputValue();
  const copied = await d.evaluate(() => navigator.clipboard.readText().catch(() => null));
  check('link: copied, and shown in the field', link === await d.evaluate(() => location.href) && (copied === null || copied === link),
        { link, copied, status: await d.locator('#draw-link-status').innerText() });
  if (SHOTS) await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-link.png') });
  const opened = await page(browser, { width: 1280, height: 800 }, link.slice(link.indexOf('#')));
  await waitResult(opened);
  check('link: the same numbers again', await note(opened) === text, { first: text, again: await note(opened) });
  check('link: the same address', await opened.evaluate(() => location.hash).then(h => h.split('&at=')[0]) === hash.split('&at=')[0]);
  const german = await page(browser, { width: 1280, height: 800 }, '#lang=de' + hash.slice(hash.indexOf('&draw=')));
  await waitResult(german);
  check('link: in German', /Gezeichnete Fläche als Park mit Bäumen/.test(await note(german)) && (await note(german)).includes(text.match(/Inside: (\S+)/)[1].replace('.', ',')),
        await note(german));
  const broken = await page(browser, { width: 1280, height: 800 }, '#draw=trees&corners=16.4,48.2;16.5');
  check('link: a damaged one says so', /incomplete or damaged/.test(await broken.locator('#draw-status').innerText()));
  const outside = await page(browser, { width: 1280, height: 800 }, '#draw=lawn&corners=16.320,48.300;16.330,48.300;16.330,48.310');
  check('link: one outside the city says why', /cannot be computed. A corner lies outside Vienna/.test(await outside.locator('#draw-status').innerText()),
        await outside.locator('#draw-status').innerText());
  check('link pages: no errors', [opened, german, broken, outside].every(p => p.errors.length === 0),
        [opened, german, broken, outside].map(p => p.errors));
  for (const p of [opened, german, broken, outside]) await p.close();

  // ---------------------------------------------------------------- today and after, the table, the cell at the cross, another cover
  check('note: today and after', /Today the cells inside stand at [−+]?[\d.]+ °C against the city average, after the change at [−+]?[\d.]+ °C\./.test(text), text);
  await d.click('#sum-drawn'); // the tables are folded, as the others are
  check('table: the drawn shape is listed', await d.locator('#details-drawn').isVisible() &&
        /Shape 1, as a park with trees/.test(await d.locator('#table-drawn').innerText()), await d.locator('#table-drawn').innerText());
  await d.focus('#map');
  await d.keyboard.press('Enter');
  const said = () => d.locator('#announce').textContent();
  check('Enter at the cross reads the cell', /^Cell at the middle of the map: before [−+]?[\d.]+ °C, after [−+]?[\d.]+ °C, change [−+]?[\d.]+ °C \(band/.test(await said()), await said());
  check('the cell has its popup', /Before .* °C, after/.test(await d.locator('.leaflet-popup-content').innerText()));
  if (SHOTS) { await d.waitForTimeout(400); await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-cell.png') }); } // after the popup's fade
  await d.evaluate(() => { document.getElementById('announce').textContent = ''; });
  await d.click('#cell-read');
  check('the button reads the cell too', /^Cell at the middle of the map/.test(await said()), await said());
  const cornersOf = h => h.split('&corners=')[1].split('&')[0];
  const before = cornersOf(await d.evaluate(() => location.hash));
  await d.locator('label:has(input[value="lawn"])').click();
  await d.waitForFunction(() => /Drawn shape as a lawn/.test(document.getElementById('scenario-note').textContent), null, { timeout: 60000 });
  const lawnHash = await d.evaluate(() => location.hash);
  check('another cover: the same corners again', /&draw=lawn&/.test(lawnHash) && cornersOf(lawnHash) === before, lawnHash);
  const rows = await d.locator('#table-drawn tbody tr').allInnerTexts();
  if (SHOTS) {
    await d.locator('#details-drawn').scrollIntoViewIfNeeded();
    await d.waitForTimeout(400);
    await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-table.png') });
  }
  check('table: both, the latest first', rows.length === 2 && /^Shape 2, as a lawn/.test(rows[0]) && /^Shape 1, as a park with trees/.test(rows[1]), rows);
  await d.locator('#table-drawn button[data-row="1"]').click();
  await d.waitForFunction(() => /Drawn shape as a park with trees/.test(document.getElementById('scenario-note').textContent));
  check('table: a row shows its shape again', await note(d) === text, await note(d));
  await d.locator('input[value="trees"]').check({ force: true }).catch(() => {}); // the radio follows nothing by itself: set it back

  // a prepared what-if, read without a pointer
  const pid = await d.evaluate(() => fetch('data/what_if.geojson').then(r => r.json()).then(g => g.features[0].properties.changes[0].id));
  const pr = await page(browser, { width: 1280, height: 800 }, '#scenario=' + pid);
  await pr.waitForFunction(() => /°C/.test(document.getElementById('scenario-note').textContent));
  await pr.waitForTimeout(1500); // the map flies to the cells
  await pr.focus('#map');
  await pr.keyboard.press('Enter');
  check('prepared what-if: Enter reads the cell', /^Cell at the middle of the map/.test(await pr.locator('#announce').textContent()), await pr.locator('#announce').textContent());
  await pr.click('#lang button[data-lang="de"]');
  await pr.focus('#map');
  await pr.keyboard.press('Enter');
  check('prepared what-if: in German', /^Zelle in der Mitte der Karte: vorher/.test(await pr.locator('#announce').textContent()), await pr.locator('#announce').textContent());
  check('prepared page: no errors', pr.errors.length === 0, pr.errors);
  await pr.close();

  // German, the same result
  await d.click('#lang button[data-lang="de"]');
  check('German note', /Gezeichnete Fläche als Park mit Bäumen/.test(await note(d)), await note(d));
  if (SHOTS) {
    await d.locator('#scenario-note').scrollIntoViewIfNeeded();
    await d.screenshot({ path: path.join(SHOTS, 'draw-desktop-german.png') });
  }
  await d.click('#lang button[data-lang="en"]');

  // a crossing, and Escape
  await d.click('#draw-start');
  b = await mapBox(d);
  for (const [dx, dy] of [[-80, -60], [80, 60], [80, -60], [-80, 60]]) await d.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await d.click('#draw-done');
  check('crossing: a message', /cross/.test(await hint(d)), await hint(d));
  await d.keyboard.press('Escape');
  check('Escape cancels', !(await d.locator('#draw-bar').isVisible()) && /cancelled/.test(await d.locator('#draw-status').innerText()));

  // too small: a few metres at zoom 18
  await d.evaluate(() => { location.hash = '#at=18/48.2691/16.4198'; });
  await d.reload(); await d.waitForFunction(() => document.getElementById('load-error').hidden);
  await d.click('#draw-start');
  b = await mapBox(d);
  for (const [dx, dy] of [[-5, -5], [5, -5], [5, 5], [-5, 5]]) await d.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await d.click('#draw-done');
  check('too small: a message', /less than 0.1 ha/.test(await hint(d)), await hint(d));
  await d.click('#draw-cancel');

  // outside the city: Klosterneuburg, north-west of Vienna
  await d.evaluate(() => { location.hash = '#at=15/48.3050/16.3250'; });
  await d.reload(); await d.waitForFunction(() => document.getElementById('load-error').hidden);
  await d.click('#draw-start');
  b = await mapBox(d);
  for (const [dx, dy] of [[-60, -60], [60, -60], [60, 60]]) await d.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await d.click('#draw-done');
  check('outside: a message', /outside Vienna/.test(await hint(d)), await hint(d));
  await d.click('#draw-cancel');

  // too big: most of a district at zoom 12
  await d.evaluate(() => { location.hash = '#at=12.5/48.2000/16.3700'; });
  await d.reload(); await d.waitForFunction(() => document.getElementById('load-error').hidden);
  await d.click('#draw-start');
  b = await mapBox(d);
  for (const [dx, dy] of [[-150, -150], [150, -150], [150, 150], [-150, 150]]) await d.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await d.click('#draw-done');
  check('too big: a message', /more than 400 ha/.test(await hint(d)), await hint(d));
  await d.click('#draw-cancel');
  check('desktop: no errors', d.errors.length === 0, d.errors);

  // ---------------------------------------------------------------- the keyboard only
  const k = await page(browser, { width: 1280, height: 800 }, '#at=16/48.2160/16.3930');
  await k.focus('#draw-start');
  await k.keyboard.press('Enter');
  check('keyboard: the map has the focus', await k.evaluate(() => document.activeElement === document.getElementById('map')));
  const moves = [[], ['ArrowRight', 'ArrowRight', 'ArrowRight'], ['ArrowDown', 'ArrowDown', 'ArrowDown'], ['ArrowLeft', 'ArrowLeft', 'ArrowLeft']];
  for (const keys of moves) {
    for (const key of keys) { await k.keyboard.press(key); await k.waitForTimeout(150); }
    await k.keyboard.press('Enter');
  }
  check('keyboard: four corners', /Corners: 4/.test(await hint(k)), await hint(k));
  await k.locator('input[value="lawn"]').check({ force: true });
  await k.focus('#draw-done');
  await k.keyboard.press('Enter');
  await waitResult(k);
  check('keyboard: a result', /Drawn shape as a lawn/.test(await note(k)), await note(k));
  check('keyboard: no errors', k.errors.length === 0, k.errors);

  // ---------------------------------------------------------------- the worker on exact outlines
  const results = await k.evaluate(async jobs => {
    const worker = new Worker('scenario-worker.js');
    const out = [];
    for (const job of jobs) {
      out.push(await new Promise(resolve => {
        worker.onmessage = e => { if (e.data.result || e.data.error) resolve({ site: job.site, cover: job.cover, ...e.data }); };
        worker.postMessage({ id: job.site + job.cover, corners: job.corners, cover: job.cover });
      }));
    }
    worker.terminate();
    return out;
  }, SITES.flatMap(site => (site.startsWith('park') ? ['housing', 'car_park'] : ['trees', 'lawn']).map(cover => ({ site, cover, corners: corners[site] }))));
  for (const r of results) {
    const want = summary.find(s => s.site === r.site && s.cover === r.cover);
    const got = r.result && r.result.summary;
    const gap = got && Math.max(Math.abs(got.inside.mean_change_c - want.change_c), Math.abs(got.inside.mean_low_c - want.low_c),
                                Math.abs(got.inside.mean_high_c - want.high_c), Math.abs(got.inside.before_c - want.before_c));
    check(`exact outline ${r.site} ${r.cover}`, got && got.cells_changed === +want.cells_changed && gap <= 1e-4,
          { gap, cells: got && got.cells_changed, want: +want.cells_changed, error: r.error });
  }

  // ---------------------------------------------------------------- a phone
  if (SHOTS) {
    const ph = await page(browser, { width: 390, height: 844 }, '#at=16/48.2691/16.4198');
    await ph.click('#sheet-toggle').catch(() => {});
    await ph.locator('#draw-start').scrollIntoViewIfNeeded();
    await ph.screenshot({ path: path.join(SHOTS, 'draw-phone-panel.png') });
    await ph.click('#draw-start');
    b = await mapBox(ph);
    for (const [dx, dy] of [[-70, -60], [70, -60], [70, 50], [-70, 50]]) await ph.tap('#map', { position: { x: b.width / 2 + dx, y: b.height / 2 + dy } });
    await ph.screenshot({ path: path.join(SHOTS, 'draw-phone-corners.png') });
    await ph.click('#draw-done');
    await waitResult(ph);
    await ph.waitForTimeout(400);
    await ph.screenshot({ path: path.join(SHOTS, 'draw-phone-result.png') });
    await ph.click('#sheet-toggle');
    await ph.locator('#scenario-note').scrollIntoViewIfNeeded();
    await ph.waitForTimeout(300);
    await ph.screenshot({ path: path.join(SHOTS, 'draw-phone-note.png') });
    check('phone: a result', /Inside/.test(await note(ph)), await note(ph));
    await ph.locator('#draw-share').scrollIntoViewIfNeeded();
    await ph.tap('#draw-share');
    await ph.waitForFunction(() => document.getElementById('draw-link-status').textContent !== '');
    await ph.locator('#draw-link-status').scrollIntoViewIfNeeded();
    await ph.screenshot({ path: path.join(SHOTS, 'draw-phone-link.png') });
    check('phone: the link field', (await ph.locator('#draw-link').inputValue()).includes('&draw=trees&corners='));
    const box = await ph.locator('#draw-share').boundingBox();
    check('phone: the share button is 44 px high', box.height >= 44, box);
    const fromLink = await page(browser, { width: 390, height: 844 }, await ph.evaluate(() => location.hash));
    await waitResult(fromLink);
    check('phone: a link gives the same note', await note(fromLink) === await note(ph));
    check('phone: no errors', ph.errors.length === 0, ph.errors);
  }
  await browser.close();
  const failed = checks.filter(c => !c.ok);
  console.log(JSON.stringify({ passed: checks.length - failed.length, failed: failed.length, checks }, null, 1));
  process.exit(failed.length ? 1 : 0);
})().catch(e => { console.error(e.stack || e); process.exit(1); });
