/* A smoke test of the page "Then and now" (then-and-now.html) in a real browser (headless Chromium through
   playwright-core). Not part of the test suite: it needs playwright-core, a Chromium, and the site served over HTTP
   with site/data/backtest.json (python -m uhi.site_export --only backtest).

   python3 -m http.server 8765 --bind 127.0.0.1 --directory site
   PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core CHROME=/path/to/chrome node tests/backtest_smoke.js [screenshots/]

   The city's aerial photos are answered with a blank image, so nothing goes out; REAL_PHOTOS=1 lets them through
   (for screenshots). It checks
   - the answer, the scatter, the score table and the site table against data/backtest.json;
   - a site picked with the keyboard and one picked in the scatter: its two photos, its numbers, the focus, the address;
   - the sites the photo check flags: hollow in the scatter, marked in the table and the site, counted among the limits;
   - German, by its button and by a link that names a site; the way back to the map keeps the language;
   - a phone: no sideways scrolling, 44 px targets; a missing data file says so; no errors on the page.
   With a folder it also takes screenshots on a desktop and a phone, light and dark.
   Prints one JSON object and ends with code 1 if a check failed. */
'use strict';
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const B = require('../site/backtest.js');

const SITE = process.env.SITE_URL || 'http://127.0.0.1:8765/';
const BASE = SITE + 'then-and-now.html';
const SHOTS = process.argv[2] || null;
const REAL = process.env.REAL_PHOTOS === '1';
const BLANK = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=', 'base64');
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });

let data, m, largest; // the page's own data file, as the server gives it
const signed = (v, d, lang) => { // as core.js writes it
  const text = Math.abs(v).toFixed(d);
  const out = parseFloat(text) === 0 ? text : (v < 0 ? '−' : '+') + text;
  return lang === 'de' ? out.replace('.', ',') : out;
};

async function open(browser, viewport, hash, options = {}) {
  const mobile = viewport.width < 700;
  const p = await browser.newPage({ viewport, deviceScaleFactor: 1, hasTouch: mobile, isMobile: mobile, colorScheme: options.scheme || 'light' });
  p.errors = [];
  p.photos = { lb2014: 0, lb: 0 };
  p.on('pageerror', e => p.errors.push(String(e)));
  p.on('console', msg => { if (msg.type() === 'error') p.errors.push(msg.text()); });
  await p.route(/maps\.wien\.gv\.at\/wmts\/(lb2014|lb)\//, route => {
    p.photos[route.request().url().match(/wmts\/(lb2014|lb)\//)[1]] += 1;
    return REAL ? route.continue() : route.fulfill({ status: 200, contentType: 'image/png', body: BLANK });
  });
  if (options.missing) await p.route(/data\/backtest\.json/, route => route.fulfill({ status: 404, body: 'not here' }));
  await p.goto(BASE + hash);
  if (!options.missing) await p.waitForFunction(() => document.getElementById('bt-status').hidden, null, { timeout: 15000 });
  return p;
}

const text = (p, id) => p.locator('#' + id).innerText();

async function desktop(browser) {
  const p = await open(browser, { width: 1280, height: 900 }, '');
  const headline = await text(p, 'bt-headline'), persite = await text(p, 'bt-persite');
  const verdict = B.onAverage(data.sites, data.noise_z).verdict;
  check('the answer: the average', headline.startsWith(verdict === 'right' ? 'On average the model is right.' : 'On average the model is off.') &&
        headline.includes(signed(m.observed_mean_c, 2, 'en') + ' °C') && headline.includes(signed(m.predicted_mean_c, 2, 'en') + ' °C'), headline);
  check('the answer: per site', persite.startsWith('Per site the noise is as big as the signal.') && persite.includes(m.mae_c.toFixed(2)), persite);
  const counts = await p.evaluate(() => ({
    dots: document.querySelectorAll('#bt-scatter .bt-dot').length, bars: document.querySelectorAll('#bt-scatter .bt-noise').length,
    scores: document.querySelectorAll('.bt-scores tbody tr').length, main: document.querySelector('.bt-main-row td:nth-child(3)').textContent,
    rows: document.querySelectorAll('.bt-sites tbody tr').length, shown: document.querySelectorAll('.bt-sites tbody tr:not([hidden])').length,
    first: document.querySelector('.bt-sites tbody button').textContent }));
  check('scatter: a dot and a noise bar per site', counts.dots === data.sites.length && counts.bars === data.sites.length, counts);
  const flagged = data.sites.filter(s => s.photo_seen === 'built' || s.photo_seen === 'building site');
  const marks = await p.evaluate(() => ({ hollow: document.querySelectorAll('.bt-dot.bt-flagged').length,
    lag: document.getElementById('bt-lag').hidden ? null : document.getElementById('bt-lag').textContent,
    fields: document.getElementById('bt-fields').textContent }));
  check('photo check: the flagged sites hollow, counted among the limits', marks.hollow === flagged.length && flagged.length > 0 &&
        marks.lag && marks.lag.startsWith('The land-use map can lag behind the ground.') && marks.lag.includes(`${flagged.length} of the ${data.sites.length}`) &&
        marks.fields.startsWith('Fields that stayed fields changed too.'), marks);
  check('score table: the observation, five readings, two guesses', counts.scores === 8 && counts.main === m.mae_c.toFixed(2) + ' °C', counts);
  check('site table: the ten largest first', counts.rows === data.sites.length && counts.shown === Math.min(10, data.sites.length) &&
        counts.first.includes(largest[0].ha.toFixed(1)), counts);
  await p.click('#bt-more');
  const all = await p.evaluate(() => ({ shown: document.querySelectorAll('.bt-sites tbody tr:not([hidden])').length,
    expanded: document.getElementById('bt-more').getAttribute('aria-expanded'), focus: document.activeElement.id }));
  check('site table: all on asking, the button keeps the focus', all.shown === data.sites.length && all.expanded === 'true' && all.focus === 'bt-more', all);

  // a site with the keyboard only
  await p.focus('.bt-sites tbody button');
  await p.keyboard.press('Enter');
  await p.waitForFunction(() => !document.getElementById('bt-detail').hidden);
  await p.waitForTimeout(500);
  const picked = await p.evaluate(() => ({ focus: document.activeElement.id, hash: location.hash, title: document.getElementById('bt-detail-title').textContent,
    numbers: document.querySelectorAll('#bt-numbers dt').length, verdict: document.getElementById('bt-verdict').textContent,
    label: document.getElementById('bt-map-then').getAttribute('aria-label'), top: document.getElementById('bt-detail').getBoundingClientRect().top,
    credit: document.querySelector('#bt-map-now .leaflet-control-attribution').textContent }));
  check('keyboard: the site opens and takes the focus', picked.focus === 'bt-detail-title' && picked.hash === '#site=' + largest[0].site &&
        picked.numbers === 8 && /^Within the noise|^Outside the noise/.test(picked.verdict) && picked.top >= 0 && picked.top < 16, picked);
  check('photos: 2014 and now, live from the city, credited', p.photos.lb2014 > 0 && p.photos.lb > 0 &&
        picked.credit.includes('Datenquelle: Stadt Wien – data.wien.gv.at') && /Aerial photo 2014/.test(picked.label), { photos: p.photos, credit: picked.credit });

  // a site in the scatter (dots can lie on each other, so the click goes to the dot itself): one the photo check flags
  const other = flagged.find(s => s.site !== largest[0].site);
  await p.dispatchEvent(`#bt-scatter circle[data-site="${other.site}"]`, 'click');
  await p.waitForTimeout(300);
  const dot = await p.evaluate(() => ({ hash: location.hash, picked: document.querySelectorAll('#bt-scatter .bt-picked').length,
    pressed: document.querySelector('.bt-sites button[aria-pressed="true"]').getAttribute('data-site'),
    flag: document.getElementById('bt-detail-flag').hidden ? null : document.getElementById('bt-detail-flag').textContent,
    row: document.querySelector('.bt-sites button[aria-pressed="true"]').closest('th').querySelector('.bt-flag').textContent }));
  check('scatter: a dot picks its site', dot.hash === '#site=' + other.site && dot.picked === 1 && dot.pressed === other.site, dot);
  check('photo check: the flagged site says so, in its detail and its row', dot.flag && dot.flag.startsWith(`In the city's aerial photo of ${other.photo_year}`) &&
        dot.row.includes(String(other.photo_year)), dot);

  // German, and the way back
  await p.click('#lang button[data-lang="de"]');
  const german = await p.evaluate(() => ({ h1: document.querySelector('h1').textContent, lang: document.documentElement.lang, hash: location.hash,
    headline: document.getElementById('bt-headline').textContent, back: document.getElementById('bt-back').getAttribute('href'),
    head: document.querySelector('.bt-scores thead th').textContent, verdict: document.getElementById('bt-verdict').textContent }));
  check('German by its button', german.h1.startsWith('Damals und heute') && german.lang === 'de' && german.hash === `#lang=de&site=${other.site}` &&
        german.headline.startsWith('Im Mittel') && german.headline.includes(signed(m.observed_mean_c, 2, 'de')) && german.back === './#lang=de' &&
        german.head === 'Lesart' && /^(Innerhalb|Außerhalb) des Rauschens/.test(german.verdict), german);
  if (SHOTS) {
    await p.click('#lang button[data-lang="en"]');
    await p.evaluate(() => window.scrollTo(0, 0));
    await p.waitForTimeout(REAL ? 2500 : 300);
    await p.screenshot({ path: path.join(SHOTS, 'then-and-now-desktop.png'), fullPage: true });
  }
  check('desktop: no errors', p.errors.length === 0, p.errors);
  await p.close();
}

async function link(browser) {
  const site = largest[Math.min(12, largest.length - 1)]; // one the short table does not show
  const p = await open(browser, { width: 1280, height: 900 }, `#lang=de&site=${site.site}`, { scheme: 'dark' });
  await p.waitForTimeout(REAL ? 2500 : 500);
  const state = await p.evaluate(() => ({ lang: document.documentElement.lang, title: document.getElementById('bt-detail-title').textContent,
    top: document.getElementById('bt-detail').getBoundingClientRect().top,
    row: !document.querySelector('.bt-sites button[aria-pressed="true"]').closest('tr').hidden }));
  check('a link to a site in German opens at it', state.lang === 'de' && state.title.includes(site.ha.toFixed(1).replace('.', ',')) &&
        state.top >= 0 && state.top < 16 && state.row, state);
  if (SHOTS) await p.screenshot({ path: path.join(SHOTS, 'then-and-now-desktop-de-dark.png'), fullPage: false });
  check('link: no errors', p.errors.length === 0, p.errors);
  await p.close();
}

async function phone(browser) {
  const p = await open(browser, { width: 390, height: 844 }, '');
  const layout = await p.evaluate(() => {
    const small = [...document.querySelectorAll('.bt-sites tbody tr:not([hidden]) button, #bt-more, #lang button, #bt-back')]
      .filter(el => el.getBoundingClientRect().height < 44).map(el => el.textContent.slice(0, 30));
    const svg = document.querySelector('#bt-scatter svg').getBoundingClientRect();
    return { wide: document.documentElement.scrollWidth, width: innerWidth, small, svg: svg.width,
      box: document.getElementById('bt-scatter').getBoundingClientRect().width, lede: getComputedStyle(document.querySelector('.lede')).display };
  });
  check('phone: no sideways scrolling, the scatter fits, the intro shows', layout.wide <= layout.width && layout.svg <= layout.box + 0.5 &&
        layout.lede !== 'none', layout);
  check('phone: every target at least 44 px high', layout.small.length === 0, layout.small);
  await p.tap('.bt-sites tbody button');
  await p.waitForFunction(() => !document.getElementById('bt-detail').hidden);
  await p.waitForTimeout(REAL ? 2500 : 500);
  const detail = await p.evaluate(() => ({ wide: document.documentElement.scrollWidth, width: innerWidth,
    photos: [...document.querySelectorAll('.bt-photo')].map(el => Math.round(el.getBoundingClientRect().width)) }));
  check('phone: a site, its photos one above the other', detail.wide <= detail.width && detail.photos.every(w => w > 300), detail);
  if (SHOTS) await p.screenshot({ path: path.join(SHOTS, 'then-and-now-phone.png'), fullPage: true });
  check('phone: no errors', p.errors.length === 0, p.errors);
  await p.close();
}

async function missing(browser) {
  const p = await open(browser, { width: 1280, height: 900 }, '', { missing: true });
  await p.waitForFunction(() => /could not be loaded/.test(document.getElementById('bt-status').textContent), null, { timeout: 10000 });
  check('a missing data file says so', !(await p.locator('#bt-status').isHidden()), await text(p, 'bt-status'));
  await p.close();
}

(async () => {
  data = await (await fetch(SITE + 'data/backtest.json')).json();
  m = data.summary.all.model_out_of_fold;
  largest = data.sites.slice().sort((a, b) => b.ha - a.ha);
  const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined });
  try {
    if (SHOTS) fs.mkdirSync(SHOTS, { recursive: true });
    await desktop(browser);
    await link(browser);
    await phone(browser);
    await missing(browser);
  } catch (error) {
    check('ran to the end', false, String(error && error.stack || error));
  } finally {
    await browser.close();
  }
  const failed = checks.filter(c => !c.ok);
  console.log(JSON.stringify({ passed: checks.length - failed.length, failed: failed.length, checks }, null, 1));
  process.exit(failed.length ? 1 : 0);
})();
