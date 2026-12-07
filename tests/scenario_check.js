/* The browser's scenario tool (site/scenario.js) against the committed what-if results, which the
   fitted model wrote through uhi/scenario.py: every site and cover of results/what_if/summary.csv,
   run from the outlines in results/what_if/sites.geojson and the files in site/data/model.

   node tests/scenario_check.js [--sites a,b,...] [--tolerance 0.05] [--rounded] [--drawn] [--sizes] [--no-water]
   prints one JSON object: per scenario the worst difference of every column, the cells that one side
   has and the other has not, and whether it matches within the tolerance; and a summary over all.
   tests/test_scenario_js.py runs it on a few sites; on all 304 it takes a few minutes. */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const S = require('../site/scenario.js');

const ROOT = path.resolve(__dirname, '..');
const MODEL = path.join(ROOT, 'site', 'data', 'model');
const WHAT_IF = path.join(ROOT, 'results', 'what_if');
const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : fallback; };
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

const meta = JSON.parse(fs.readFileSync(path.join(MODEL, 'model.json'), 'utf8'));
const trees = zlib.gunzipSync(fs.readFileSync(path.join(MODEL, meta.trees.file)));
const tileFile = (r, c) => path.join(MODEL, meta.layers.folder, `r${String(r).padStart(2, '0')}c${String(c).padStart(2, '0')}.bin.gz`);
// With --sizes, every scenario gets an engine of its own, as a reader's first shape does, and the bytes it
// fetches are counted: model.json, the trees, the tiles and, when a shape changes water, water.bin.gz.
const sizes = args.includes('--sizes');
// With --no-water the engine goes without water.bin.gz, as before it existed: the tiles within 2 km of removed water.
const useWater = !args.includes('--no-water') && meta.water;
const fixedBytes = fs.statSync(path.join(MODEL, 'model.json')).size + fs.statSync(path.join(MODEL, meta.trees.file)).size;
let fetched = 0;
const fresh = () => S.engine(meta, new Uint8Array(trees), (r, c) => {
  const packed = fs.readFileSync(tileFile(r, c));
  fetched += packed.length;
  return new Uint8Array(zlib.gunzipSync(packed));
}, useWater ? () => {
  const packed = fs.readFileSync(path.join(MODEL, meta.water.file));
  fetched += packed.length;
  return new Uint8Array(zlib.gunzipSync(packed));
} : null);
const shared = fresh();

// The outlines as uhi.what_if ran them: in UTM 33N at full precision (tests/data). With --rounded, those of
// results/what_if/sites.geojson instead, in longitude and latitude to 1e-6 degrees as a page has them: a few
// pixels at the edges then fall the other way, and "built over" draws every cover after such a pixel anew.
const rounded = args.includes('--rounded');
const exact = path.join(ROOT, 'tests', 'data', 'what_if_outlines_utm33.geojson.gz');
const rings = geometry => {
  const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
  return [].concat(...polygons);
};
const outlines = Object.fromEntries(rounded
  ? JSON.parse(fs.readFileSync(path.join(WHAT_IF, 'sites.geojson'), 'utf8')).features.map(f => [f.properties.site, S.ringsOf(f.geometry)])
  : JSON.parse(zlib.gunzipSync(fs.readFileSync(exact))).features.map(f => [f.properties.site, rings(f.geometry)]));
// With --drawn, the way of a shape a reader draws on the page: every site as rings (its outline, further parts and
// cut-out areas), the corners as longitude and latitude, through the checks of `drawnShape` (inside Vienna, size,
// no crossing, cut-outs inside a part) and back.
const drawn = args.includes('--drawn'), refused = {};
if (drawn) {
  const city = JSON.parse(fs.readFileSync(path.join(ROOT, 'site', 'data', 'boundary.geojson'), 'utf8'))
    .features.find(f => f.properties.name === 'Vienna').geometry.coordinates[0];
  for (const f of JSON.parse(zlib.gunzipSync(fs.readFileSync(exact))).features) {
    const site = f.properties.site;
    delete outlines[site];
    // as a reader would draw it: the first part's outline, further parts, and their holes as cut-out areas
    const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
    const rings = [];
    polygons.forEach((polygon, k) => polygon.forEach((ring, j) => rings.push({
      kind: j ? 'hole' : k ? 'part' : 'outer', corners: ring.slice(0, -1).map(p => S.lonlat33(p[0], p[1]))
    })));
    const shape = S.drawnShape(rings, city);
    if (shape.ok) outlines[site] = shape.rings; else refused[site] = shape.reason;
  }
}
let summary = csv(path.join(WHAT_IF, 'summary.csv')).filter(r => outlines[r.site]);
if (only) { const wanted = new Set(only.split(',')); summary = summary.filter(r => wanted.has(r.site)); }
const cellsBy = {};
for (const row of csv(path.join(WHAT_IF, 'cells.csv'))) {
  const key = row.site + '|' + row.cover;
  if (only && !summary.some(s => s.site === row.site)) continue;
  (cellsBy[key] = cellsBy[key] || new Map()).set(row.row + '/' + row.col, row);
}

const CELL = ['before_c', 'change_c', 'low_c', 'high_c'];
const SUMMARY = { change_c: ['inside', 'mean_change_c'], low_c: ['inside', 'mean_low_c'], high_c: ['inside', 'mean_high_c'],
                  before_c: ['inside', 'before_c'], around_change_c: ['around', 'mean_change_c'],
                  around_low_c: ['around', 'mean_low_c'], around_high_c: ['around', 'mean_high_c'] };
const gap = (a, b) => (isNaN(a) && isNaN(b) ? 0 : Math.abs(a - b));

(async () => {
  const started = Date.now(), results = [];
  for (const want of summary) {
    const t0 = Date.now();
    fetched = 0;
    const got = await (sizes ? fresh() : shared).run(outlines[want.site], want.cover);
    const download = sizes ? fixedBytes + fetched : undefined;
    const theirs = cellsBy[want.site + '|' + want.cover] || new Map();
    const mine = new Map(got.cells.map(c => [c.row + '/' + c.col, c]));
    let tableGap = 0; // the page's cell table: its centres in longitude and latitude, back in UTM, against the cells
    if (drawn) S.cellTable(got.cells, 90).cells.forEach((row, i) => {
      const back = S.utm33(row[0], row[1]);
      tableGap = Math.max(tableGap, Math.abs(back[0] - got.cells[i].x), Math.abs(back[1] - got.cells[i].y));
    });
    const worst = Object.fromEntries(CELL.map(k => [k, { gap: 0, cell: null }]));
    let insideDiffers = 0, outsideDiffers = 0;
    for (const [key, c] of mine) {
      const t = theirs.get(key);
      if (!t) continue;
      for (const k of CELL) {
        const g = gap(c[k], num(t[k]));
        if (g > worst[k].gap) worst[k] = { gap: g, cell: key };
      }
      if (c.inside !== (t.inside === 'True')) insideDiffers++;
      if (c.features_outside_training !== parseInt(t.features_outside_training, 10)) outsideDiffers++;
    }
    const onlyMine = [...mine.keys()].filter(k => !theirs.has(k));
    const onlyTheirs = [...theirs.keys()].filter(k => !mine.has(k));
    const s = got.summary, sums = {};
    for (const [col, [part, key]] of Object.entries(SUMMARY)) sums[col] = gap(s[part] ? s[part][key] : NaN, num(want[col]));
    const counts = { cells_changed: [s.cells_changed, parseInt(want.cells_changed, 10)],
                     inside_cells: [s.inside ? s.inside.cells : 0, parseInt(want.inside_cells, 10)],
                     cells_outside_training_range: [s.cells_outside_training_range, parseInt(want.cells_outside_training_range, 10)] };
    const worstCell = Math.max(...CELL.map(k => worst[k].gap));
    const worstSummary = Math.max(...Object.values(sums));
    const ok = !onlyMine.length && !onlyTheirs.length && worstCell <= tolerance && worstSummary <= tolerance;
    results.push({ site: want.site, name: want.name, cover: want.cover, area_ha: num(want.area_ha), ok,
                   worst_cell_c: worstCell, worst: worst, worst_summary_c: worstSummary, summary: sums, counts,
                   area_gap_ha: gap(s.area_ha, num(want.area_ha)), only_mine: onlyMine, only_theirs: onlyTheirs,
                   inside_differs: insideDiffers, table_gap_m: tableGap, download_bytes: download, outside_training_differs: outsideDiffers, seconds: (Date.now() - t0) / 1000 });
  }
  const ordered = results.slice().sort((a, b) => Math.max(b.worst_cell_c, b.worst_summary_c) - Math.max(a.worst_cell_c, a.worst_summary_c));
  console.log(JSON.stringify({
    outlines: (rounded ? 'rounded (sites.geojson)' : 'exact (tests/data)') + (drawn ? ', drawn' : ''),
    refused: drawn ? refused : undefined, tolerance_c: tolerance, scenarios: results.length, within: results.filter(r => r.ok).length,
    same_cells: results.filter(r => !r.only_mine.length && !r.only_theirs.length).length,
    worst_cell_c: Math.max(0, ...results.map(r => r.worst_cell_c)),
    worst_summary_c: Math.max(0, ...results.map(r => r.worst_summary_c)),
    download: sizes ? (() => {
      const b = results.map(r => r.download_bytes).sort((x, y) => x - y);
      const top = results.slice().sort((x, y) => y.download_bytes - x.download_bytes)[0];
      return { median_bytes: b[b.length >> 1], worst_bytes: b[b.length - 1], worst: top.site + ' ' + top.cover,
               over_1_25_mb: b.filter(x => x > 1.25e6).length };
    })() : undefined,
    seconds: (Date.now() - started) / 1000, worst_cases: ordered.slice(0, 8), results
  }));
})().catch(e => { console.error(e.stack || e); process.exit(1); });
