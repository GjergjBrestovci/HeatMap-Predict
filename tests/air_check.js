/* The browser's night-air scenario tool (airEngine in site/scenario.js) against the committed Zurich what-if
   results, which uhi.air_scenario wrote on Actions (python -m uhi.air_what_if): every site and cover of
   results/air_what_if/summary.csv, from the outlines as that run used them (outlines_utm32.geojson.gz) and the
   files in site/data/air.

   node tests/air_check.js [--sites a,b,...] [--tolerance 0.05] [--dir results/air_what_if]
   prints one JSON object like tests/scenario_check.js: per scenario the worst difference of every column, the
   cells only one side has, and whether it matches within the tolerance; and a summary over all. */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const S = require('../site/scenario.js');

const ROOT = path.resolve(__dirname, '..');
const AIR = path.join(ROOT, 'site', 'data', 'air');
const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : fallback; };
const DIR = path.resolve(ROOT, option('--dir', path.join('results', 'air_what_if')));
const tolerance = parseFloat(option('--tolerance', '0.05'));
const only = option('--sites', null);

function csv(file) {
  const lines = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/); // CRLF when git checks out on Windows
  const split = line => {
    const out = []; let cur = '', quoted = false;
    for (const ch of line) {
      if (ch === '"') quoted = !quoted;
      else if (ch === ',' && !quoted) { out.push(cur); cur = ''; } else cur += ch;
    }
    out.push(cur);
    return out;
  };
  const head = split(lines[0]);
  return lines.slice(1).map(line => Object.fromEntries(split(line).map((v, i) => [head[i], v])));
}
const num = v => (v === '' || v === undefined ? NaN : parseFloat(v));
const gap = (a, b) => (isNaN(a) && isNaN(b) ? 0 : Math.abs(a - b));

const meta = JSON.parse(fs.readFileSync(path.join(AIR, 'model.json'), 'utf8'));
const tileFile = (r, c) => path.join(AIR, meta.layers.folder, `r${String(r).padStart(2, '0')}c${String(c).padStart(2, '0')}.bin.gz`);
const engine = S.airEngine(meta, (r, c) => new Uint8Array(zlib.gunzipSync(fs.readFileSync(tileFile(r, c)))));
const outlines = Object.fromEntries(JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(DIR, 'outlines_utm32.geojson.gz'))))
  .features.map(f => [f.properties.site, [].concat(...(f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates))]));
let summary = csv(path.join(DIR, 'summary.csv'));
if (only) { const wanted = new Set(only.split(',')); summary = summary.filter(r => wanted.has(r.site)); }
const wantedSites = new Set(summary.map(r => r.site));
const cellsBy = {};
for (const row of csv(path.join(DIR, 'cells.csv'))) {
  if (!wantedSites.has(row.site)) continue;
  const key = row.site + '|' + row.cover;
  (cellsBy[key] = cellsBy[key] || new Map()).set(row.row + '/' + row.col, row);
}

const CELL = ['before_c', 'change_c', 'low_c', 'high_c'];
const SUMMARY = { change_c: ['inside', 'mean_change_c'], low_c: ['inside', 'mean_low_c'], high_c: ['inside', 'mean_high_c'],
                  before_c: ['inside', 'before_c'], around_change_c: ['around', 'mean_change_c'],
                  around_low_c: ['around', 'mean_low_c'], around_high_c: ['around', 'mean_high_c'] };

(async () => {
  const started = Date.now(), results = [];
  for (const want of summary) {
    const got = await engine.run(outlines[want.site], want.cover);
    const theirs = cellsBy[want.site + '|' + want.cover] || new Map();
    const mine = new Map(got.cells.map(c => [c.row + '/' + c.col, c]));
    let worstCell = 0, insideDiffers = 0, outsideDiffers = 0;
    for (const [key, c] of mine) {
      const t = theirs.get(key);
      if (!t) continue;
      for (const k of CELL) worstCell = Math.max(worstCell, gap(c[k], num(t[k])));
      if (c.inside !== (t.inside === 'True')) insideDiffers++;
      if (c.features_outside_training !== parseInt(t.features_outside_training, 10)) outsideDiffers++;
    }
    const onlyMine = [...mine.keys()].filter(k => !theirs.has(k)).length, onlyTheirs = [...theirs.keys()].filter(k => !mine.has(k)).length;
    const s = got.summary, sums = {};
    for (const [col, [part, key]] of Object.entries(SUMMARY)) sums[col] = gap(s[part] ? s[part][key] : NaN, num(want[col]));
    const counts = { cells_changed: [s.cells_changed, parseInt(want.cells_changed, 10)], inside_cells: [s.inside ? s.inside.cells : 0, parseInt(want.inside_cells, 10)],
                     cells_outside_training_range: [s.cells_outside_training_range, parseInt(want.cells_outside_training_range, 10)] };
    const worstSummary = Math.max(...Object.values(sums));
    const ok = !onlyMine && !onlyTheirs && worstCell <= tolerance && worstSummary <= tolerance && !insideDiffers && !outsideDiffers &&
      Object.values(counts).every(([a, b]) => a === b);
    results.push({ site: want.site, name: want.name, cover: want.cover, ok, worst_cell_c: worstCell, worst_summary_c: worstSummary,
                   only_mine: onlyMine, only_theirs: onlyTheirs, inside_differs: insideDiffers, outside_training_differs: outsideDiffers,
                   counts, area_gap_ha: gap(s.area_ha, num(want.area_ha)) });
  }
  console.log(JSON.stringify({
    tolerance_c: tolerance, scenarios: results.length, within: results.filter(r => r.ok).length,
    same_cells: results.filter(r => !r.only_mine && !r.only_theirs).length,
    worst_cell_c: Math.max(0, ...results.map(r => r.worst_cell_c)), worst_summary_c: Math.max(0, ...results.map(r => r.worst_summary_c)),
    seconds: (Date.now() - started) / 1000, results
  }));
})().catch(e => { console.error(e.stack || e); process.exit(1); });
