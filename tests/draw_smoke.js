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
  p.model = []; // the files of site/data/model the page and its worker asked for
  p.on('request', r => { if (/\/data\/model\//.test(r.url())) p.model.push(r.url().split('/data/model/')[1]); });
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
  await d.waitForTimeout(1500); // the corners are set: half a second later the worker fetches ahead
  const ahead = d.model.slice();
  check('ahead: model and tiles are loading before "Done"', ahead.includes('model.json') && ahead.includes('trees.bin.gz') &&
        ahead.some(f => f.startsWith('tiles/')), ahead);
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
  // about 20 m by 20 m at zoom 18; the corners lie 50 px apart, so that a click does not land on the last corner
  for (const [dx, dy] of [[-25, -25], [25, -25], [25, 25], [-25, 25]]) await d.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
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

  // ---------------------------------------------------------------- editing the corners of a drawn shape
  const cornersIn = async p => (await p.evaluate(() => location.hash)).split('&corners=')[1].split('&')[0];
  const cornerCount = async p => Number((await hint(p)).match(/(?:Corners|Ecken): (\d+)/)[1]);
  // the mouse: drag a corner, add one on an edge, delete one, undo, and Cancel brings the old result back
  const e = await page(browser, { width: 1280, height: 800 }, '#at=16/48.2160/16.3930');
  await e.click('#draw-start');
  b = await mapBox(e);
  for (const [dx, dy] of [[-90, -70], [90, -70], [90, 70], [-90, 70]]) await e.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await e.click('#draw-done');
  await waitResult(e);
  const firstCorners = await cornersIn(e), firstNote = await note(e);
  await e.click('#draw-edit');
  check('edit: the corners are back on the map', await e.locator('.corner').count() === 4 && await cornerCount(e) === 4);
  const c2 = await e.locator('.corner').nth(1).boundingBox();
  await e.mouse.move(c2.x + c2.width / 2, c2.y + c2.height / 2);
  await e.mouse.down();
  for (let s = 1; s <= 8; s++) await e.mouse.move(c2.x + c2.width / 2 + 5 * s, c2.y + c2.height / 2 + 4 * s);
  await e.mouse.up();
  const mid = await e.locator('.corner-mid').first().boundingBox();
  await e.mouse.click(mid.x + mid.width / 2, mid.y + mid.height / 2);
  check('edit: a circle on an edge adds a corner', await cornerCount(e) === 5 && await e.locator('.corner').count() === 5, await hint(e));
  await e.locator('.corner').nth(4).click();
  await e.click('#draw-delete');
  check('edit: Delete corner removes the selected one', await cornerCount(e) === 4);
  await e.click('#draw-undo');
  check('edit: Undo brings it back', await cornerCount(e) === 5);
  await e.click('#draw-done');
  await waitResult(e);
  const edited = await cornersIn(e);
  check('edit (mouse): the address and the result follow', edited.split(';').length === 5 && edited !== firstCorners && await note(e) !== firstNote,
        { firstCorners, edited });
  await e.click('#draw-edit');
  const c1 = await e.locator('.corner').first().boundingBox();
  await e.mouse.move(c1.x + 22, c1.y + 22); await e.mouse.down(); await e.mouse.move(c1.x + 70, c1.y + 60, { steps: 6 }); await e.mouse.up();
  await e.click('#draw-cancel');
  check('edit: Cancel brings the shape back as it was', await cornersIn(e) === edited && /Drawn shape/.test(await note(e)));
  if (SHOTS) {
    await e.click('#draw-edit');
    await e.locator('.corner').nth(2).click();
    await e.screenshot({ path: path.join(SHOTS, 'draw-desktop-edit.png') });
    await e.click('#draw-cancel');
  }
  check('edit page: no errors', e.errors.length === 0, e.errors);
  await e.close();

  // the keyboard, in German: Tab to a corner, the arrow keys, + and Delete
  const g = await page(browser, { width: 1280, height: 800 }, '#lang=de&at=16/48.2160/16.3930');
  await g.focus('#draw-start'); await g.keyboard.press('Enter');
  for (const keys of moves) { for (const key of keys) { await g.keyboard.press(key); await g.waitForTimeout(150); } await g.keyboard.press('Enter'); }
  await g.focus('#draw-done'); await g.keyboard.press('Enter');
  await waitResult(g);
  const gBefore = await cornersIn(g);
  await g.focus('#draw-edit'); await g.keyboard.press('Enter');
  await g.keyboard.press('Tab');
  const focused = () => g.evaluate(() => [document.activeElement.className, document.activeElement.getAttribute('aria-label')].join('|'));
  check('keyboard: Tab reaches the first corner', /corner/.test(await focused()) && /Ecke 1 von 4/.test(await focused()), await focused());
  check('keyboard: the corner is announced in German', /^Ecke 1 von 4 ausgewählt/.test(await g.locator('#announce').textContent()),
        await g.locator('#announce').textContent());
  for (let s = 0; s < 4; s++) await g.keyboard.press('ArrowRight');
  await g.keyboard.press('+');
  check('keyboard: + adds a corner and takes the focus to it', /Ecke 2 von 5/.test(await focused()) && await cornerCount(g) === 5, await focused());
  await g.keyboard.press('Delete');
  check('keyboard: Delete removes it', await cornerCount(g) === 4);
  await g.focus('#draw-done'); await g.keyboard.press('Enter');
  await waitResult(g);
  const gAfter = await cornersIn(g), lon = s => Number(s.split(';')[0].split(',')[0]);
  check('edit (keyboard): the first corner moved east, the others stayed', lon(gAfter) > lon(gBefore) &&
        gAfter.split(';').slice(1).join(';') === gBefore.split(';').slice(1).join(';'), { gBefore, gAfter });
  check('edit (keyboard): a German note', /Gezeichnete Fläche/.test(await note(g)));
  check('keyboard edit page: no errors', g.errors.length === 0, g.errors);
  await g.close();

  // ---------------------------------------------------------------- cut-out areas and further parts
  const ringsOf = h => h.split('&corners=')[1].split('&')[0].split('~');
  const hp = await page(browser, { width: 1280, height: 800 }, '#at=15.5/48.2160/16.3930');
  await hp.click('#draw-start');
  b = await mapBox(hp);
  const at = (dx, dy) => hp.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  for (const [dx, dy] of [[-120, -100], [120, -100], [120, 100], [-120, 100]]) await at(dx, dy);
  await hp.click('#draw-hole');
  check('cut-out: the bar says what is drawn now', /Now: cut-out 1\. Corners: 0\./.test(await hint(hp)), await hint(hp));
  for (const [dx, dy] of [[-40, -30], [40, -30], [40, 30], [-40, 30]]) await at(dx, dy);
  await hp.click('#draw-done');
  await waitResult(hp);
  const holeHash = await hp.evaluate(() => location.hash), holeNote = await note(hp);
  const holeHa = Number(holeNote.match(/, ([\d.]+) ha\./)[1]);
  check('cut-out (mouse): computed, and the link carries it', ringsOf(holeHash).length === 2 && ringsOf(holeHash)[1].startsWith('h:'), holeHash);
  // the same outline without the cut-out is larger by the cut-out's area
  await hp.click('#draw-start');
  b = await mapBox(hp);
  for (const [dx, dy] of [[-120, -100], [120, -100], [120, 100], [-120, 100]]) await at(dx, dy);
  await hp.click('#draw-part');
  check('part: the bar says what is drawn now', /Now: part 2\./.test(await hint(hp)), await hint(hp));
  for (const [dx, dy] of [[160, -60], [260, -60], [260, 60], [160, 60]]) await at(dx, dy);
  await hp.click('#draw-done');
  await waitResult(hp);
  const partHash = await hp.evaluate(() => location.hash), partHa = Number((await note(hp)).match(/, ([\d.]+) ha\./)[1]);
  check('part (mouse): computed, the link carries it, and it adds area', ringsOf(partHash).length === 2 && ringsOf(partHash)[1].startsWith('p:') &&
        partHa > holeHa, { partHash, holeHa, partHa });
  // a cut-out outside the shape is refused, with its reason
  await hp.click('#draw-start');
  b = await mapBox(hp);
  for (const [dx, dy] of [[-120, -100], [0, -100], [0, 0], [-120, 0]]) await at(dx, dy);
  await hp.click('#draw-hole');
  for (const [dx, dy] of [[60, 40], [120, 40], [120, 90]]) await at(dx, dy);
  await hp.click('#draw-done');
  check('cut-out outside the shape: refused, with its reason', /A cut-out area must lie inside a part/.test(await hint(hp)), await hint(hp));
  await hp.click('#draw-cancel');
  check('rings page: no errors', hp.errors.length === 0, hp.errors);
  await hp.close();
  // the link of the shape with a cut-out gives the same note
  const hl = await page(browser, { width: 1280, height: 800 }, holeHash);
  await waitResult(hl);
  check('cut-out: the link gives the same note', await note(hl) === holeNote, { first: holeNote, again: await note(hl) });
  await hl.close();
  // the keyboard, in German: an outline with the arrow keys, then a cut-out inside it
  const gk = await page(browser, { width: 1280, height: 800 }, '#lang=de&at=16/48.2160/16.3930');
  await gk.focus('#draw-start'); await gk.keyboard.press('Enter');
  // each press waits for the map's pan to end (a quarter second), so that every step is a whole one
  for (const keys of moves) { for (const key of keys) { await gk.keyboard.press(key); await gk.waitForTimeout(400); } await gk.keyboard.press('Enter'); }
  await gk.focus('#draw-hole'); await gk.keyboard.press('Enter');
  check('keyboard: after "cut out", the map has the focus', await gk.evaluate(() => document.activeElement === document.getElementById('map')));
  for (const keys of [['ArrowUp', 'ArrowRight'], ['ArrowRight'], ['ArrowUp']]) {
    for (const key of keys) { await gk.keyboard.press(key); await gk.waitForTimeout(400); }
    await gk.keyboard.press('Enter');
  }
  check('keyboard (German): the bar names the cut-out', /Jetzt: Aussparung 1\. Ecken: 3\./.test(await hint(gk)), await hint(gk));
  await gk.focus('#draw-done'); await gk.keyboard.press('Enter');
  await waitResult(gk);
  check('cut-out (keyboard, German): computed', /Gezeichnete Fläche/.test(await note(gk)) &&
        ringsOf(await gk.evaluate(() => location.hash))[1].startsWith('h:'), await note(gk));
  check('keyboard rings page: no errors', gk.errors.length === 0, gk.errors);
  await gk.close();

  // ---------------------------------------------------------------- a browser that cannot unpack the files
  for (const lang of ['en', 'de']) {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    await ctx.route(/tile\.openstreetmap\.org|nominatim\.openstreetmap\.org/, r => r.fulfill({ status: 200, contentType: 'image/png', body: BLANK }));
    await ctx.route(/scenario-worker\.js$/, r => r.fulfill({ status: 200, contentType: 'text/javascript',
      body: 'self.DecompressionStream = undefined;\n' + fs.readFileSync(path.join(ROOT, 'site', 'scenario-worker.js'), 'utf8') }));
    const n = await ctx.newPage();
    const nerrors = [];
    n.on('pageerror', e => nerrors.push(String(e)));
    await n.goto(BASE + '#lang=' + lang + '&draw=trees&corners=16.420732,48.268747;16.4232,48.2688;16.4232,48.2700;16.4207,48.2700');
    await n.waitForFunction(() => /(browser|Browser) (cannot|kann)/.test(document.getElementById('draw-status').textContent), null, { timeout: 30000 });
    check(`no DecompressionStream (${lang}): said, and the draw button is off`, await n.locator('#draw-start').isDisabled() && nerrors.length === 0,
          { status: await n.locator('#draw-status').innerText(), nerrors });
    await ctx.close();
  }

  // ---------------------------------------------------------------- Zurich: the night air
  const zu = await page(browser, { width: 1280, height: 800 }, '#at=17/47.3990/8.4807');
  await zu.click('#draw-start');
  check('Zurich: the bar names the city and its model', /^Zurich: the air at night\./.test(await hint(zu)), await hint(zu));
  b = await mapBox(zu);
  for (const [dx, dy] of [[-80, -60], [80, -60], [80, 60], [-80, 60]]) await zu.mouse.click(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy);
  await zu.locator('label:has(input[value="trees"])').click();
  await zu.click('#draw-done');
  await waitResult(zu);
  const zNote = await note(zu);
  check('Zurich: a night-air result', /Drawn shape as a park with trees/.test(zNote) && /Zurich/.test(zNote) && /cells of 30 m/.test(zNote) &&
        /Air at night, transferred from other cities\./.test(zNote) && /against the mean of Zurich's sensor network/.test(zNote) &&
        /from a model trained on Zurich's street sensors/.test(zNote), zNote);
  check('Zurich: the night-air layer is on', await zu.locator('input[name="raster"][value="air_night"]').isChecked());
  await zu.click('#sum-drawn');
  check('Zurich: the table says Zurich at night', /Shape 1, as a park with trees, Zurich at night/.test(await zu.locator('#table-drawn').innerText()));
  const zHash = await zu.evaluate(() => location.hash);
  if (SHOTS) { await zu.locator('#scenario-note').scrollIntoViewIfNeeded(); await zu.waitForTimeout(400); await zu.screenshot({ path: path.join(SHOTS, 'draw-zurich-result.png') }); }
  check('Zurich page: no errors', zu.errors.length === 0, zu.errors);
  await zu.close();
  const zde = await page(browser, { width: 1280, height: 800 }, '#lang=de' + zHash.slice(zHash.indexOf('&draw=')));
  await waitResult(zde);
  check('Zurich: the link in German', /Luft in der Nacht, aus anderen Städten übertragen\./.test(await note(zde)) &&
        (await note(zde)).includes(zNote.match(/Inside: (\S+)/)[1].replace('.', ',')), await note(zde));
  check('Zurich link page: no errors', zde.errors.length === 0, zde.errors);
  // the committed example through the real worker: its numbers again, to the example's three decimals
  const example = JSON.parse(fs.readFileSync(path.join(ROOT, 'results', 'air_model', 'scenarios', 'examples.geojson'), 'utf8')).features[0];
  const exampleSummary = JSON.parse(fs.readFileSync(path.join(ROOT, 'results', 'air_model', 'scenarios', example.properties.name + '_zurich_night.json'), 'utf8'));
  const zr = await zde.evaluate(async job => new Promise(resolve => {
    const w = new Worker('scenario-worker.js');
    w.onmessage = e => { if (e.data.result || e.data.error) { w.terminate(); resolve(e.data); } };
    w.postMessage(job);
  }), { id: 'zurich-example', corners: example.geometry.coordinates[0].slice(0, -1), cover: example.properties.cover, city: 'zurich' });
  const zi = zr.result && zr.result.summary.inside;
  check('Zurich: the committed example through the worker', zi && zr.result.summary.cells_changed === exampleSummary.cells_changed &&
        Math.abs(zi.mean_change_c - exampleSummary.inside.mean_change_c) < 1e-3 && Math.abs(zi.mean_high_c - exampleSummary.inside.mean_high_c) < 1e-3,
        { got: zi, want: exampleSummary.inside, error: zr.error });
  await zde.close();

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
    // a finger: drag a corner and tap a circle on an edge
    await fromLink.locator('#draw-edit').scrollIntoViewIfNeeded();
    const before = await cornersIn(fromLink); // while editing, the address holds no shape
    await fromLink.tap('#draw-edit');
    const cdp = await fromLink.context().newCDPSession(fromLink);
    const k = await fromLink.locator('.corner').nth(2).boundingBox(), x0 = k.x + k.width / 2, y0 = k.y + k.height / 2;
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: x0, y: y0 }] });
    for (let s = 1; s <= 8; s++) await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: x0 + 4 * s, y: y0 + 3 * s }] });
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    const m = await fromLink.locator('.corner-mid').first().boundingBox();
    await fromLink.tap('#map', { position: { x: m.x + m.width / 2 - (await mapBox(fromLink)).x, y: m.y + m.height / 2 - (await mapBox(fromLink)).y } });
    check('phone: a circle on an edge adds a corner', await cornerCount(fromLink) === 5, await hint(fromLink));
    await fromLink.screenshot({ path: path.join(SHOTS, 'draw-phone-edit.png') });
    await fromLink.tap('#draw-done');
    await waitResult(fromLink);
    const after = await cornersIn(fromLink);
    const third = s => s.split(';')[2];
    check('edit (touch): the dragged corner moved, and the address follows', after.split(';').length === 5 && !after.split(';').includes(third(before)),
          { before, after });
    check('phone edit: no errors', fromLink.errors.length === 0, fromLink.errors);
    // a finger: a further part
    await fromLink.locator('#sheet-toggle').tap().catch(() => {});
    await fromLink.locator('#draw-start').scrollIntoViewIfNeeded();
    await fromLink.tap('#draw-start');
    b = await mapBox(fromLink);
    for (const [dx, dy] of [[-120, -150], [-20, -150], [-20, -50], [-120, -50]]) await fromLink.tap('#map', { position: { x: b.width / 2 + dx, y: b.height / 2 + dy } });
    await fromLink.tap('#draw-part');
    for (const [dx, dy] of [[30, -150], [130, -150], [130, -50]]) await fromLink.tap('#map', { position: { x: b.width / 2 + dx, y: b.height / 2 + dy } });
    await fromLink.screenshot({ path: path.join(SHOTS, 'draw-phone-part.png') });
    await fromLink.tap('#draw-done');
    await waitResult(fromLink);
    check('part (touch): computed, and the link carries it', ringsOf(await fromLink.evaluate(() => location.hash))[1].startsWith('p:'));
    check('phone rings: no errors', fromLink.errors.length === 0, fromLink.errors);
    check('phone: no errors', ph.errors.length === 0, ph.errors);
  }
  await browser.close();
  const failed = checks.filter(c => !c.ok);
  console.log(JSON.stringify({ passed: checks.length - failed.length, failed: failed.length, checks }, null, 1));
  process.exit(failed.length ? 1 : 0);
})().catch(e => { console.error(e.stack || e); process.exit(1); });
