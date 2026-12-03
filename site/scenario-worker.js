/* The scenario tool's worker: it runs site/scenario.js away from the page, so the map keeps moving while a
   shape is computed. It fetches model.json and the trees once, and a tile only when a shape needs it.

   In:  { warm: [[lon, lat], ...] }                  while corners are set: fetch the model, and the tiles the
                                                    shape will need first, so that less is left to load at "Done"
        { id, corners: [[lon, lat], ...], cover }   a shape to compute (checked by the page)
   Out: { id, progress: { stage: 'model' | 'tiles' | 'cells', done, total } }   for tiles: bytes still on their
                                                    way when the shape was asked for, and those it asked for since
        { id, result: { summary, table } }          table: the cells as the page draws them
        { id, error: 'nogzip' | 'load' | 'shape' | 'run' }
*/
/* global importScripts, HeatScenario, DecompressionStream */
'use strict';
importScripts('scenario.js');

var BASE = 'data/model/';
var MOST_WARM_TILES = 64; // corners spread wider than this are not fetched ahead: the shape would be refused anyway
var engine = null, ready = null, current = null, sizes = {};
var bytes = { asked: 0, arrived: 0 }, job = { asked: 0, arrived: 0, waiting: 0 };

function bytesOf(response) {
  if (!response.ok) throw new Error('load');
  return response.arrayBuffer().then(function (buffer) {
    var raw = new Uint8Array(buffer);
    if (raw[0] !== 0x1f || raw[1] !== 0x8b) return raw; // a server that unpacked it already
    if (typeof DecompressionStream === 'undefined') throw new Error('nogzip');
    var stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer().then(function (b) { return new Uint8Array(b); });
  });
}

function say(progress) { if (current !== null) postMessage({ id: current, progress: progress }); }

// Tiles in bytes: what was still on its way when the shape was asked for, and what it asked for since.
function sayTiles() {
  say({ stage: 'tiles', done: bytes.arrived - job.arrived, total: job.waiting + bytes.asked - job.asked });
}

function getTile(r, c) {
  var name = 'r' + (r < 10 ? '0' : '') + r + 'c' + (c < 10 ? '0' : '') + c + '.bin.gz', size = sizes[name] || 0;
  bytes.asked += size;
  sayTiles();
  return fetch(BASE + 'tiles/' + name).then(bytesOf).then(function (b) {
    bytes.arrived += size;
    sayTiles();
    return b;
  }, function (error) {
    bytes.arrived += size; // given up: it is no longer on its way
    throw error;
  });
}

function load() {
  if (!ready) {
    ready = fetch(BASE + 'model.json').then(function (r) { if (!r.ok) throw new Error('load'); return r.json(); }).then(function (meta) {
      meta.layers.tiles.forEach(function (rc, i) {
        sizes['r' + (rc[0] < 10 ? '0' : '') + rc[0] + 'c' + (rc[1] < 10 ? '0' : '') + rc[1] + '.bin.gz'] = meta.layers.sizes ? meta.layers.sizes[i] : 0;
      });
      return fetch(BASE + meta.trees.file).then(bytesOf).then(function (trees) {
        engine = HeatScenario.engine(meta, trees, getTile);
        engine.meta = meta;
        return engine;
      });
    });
    ready.catch(function () { ready = null; }); // a failed load is tried again with the next shape
  }
  return ready;
}

onmessage = function (event) {
  var m = event.data;
  if (m.warm) { // nothing is said about it: a failure here shows, if at all, with the shape itself
    load().then(function (e) { return e.warm(m.warm, MOST_WARM_TILES); }).catch(function () {});
    return;
  }
  current = m.id;
  job = { asked: bytes.asked, arrived: bytes.arrived, waiting: bytes.asked - bytes.arrived };
  say({ stage: 'model', done: 0, total: 1 });
  load().then(function (e) {
    var shape = HeatScenario.drawnShape(m.corners, null);
    if (!shape.ok) throw new Error('shape');
    if (bytes.asked > bytes.arrived) sayTiles(); // tiles fetched ahead are still on their way
    return e.run(shape.rings, m.cover).then(function (result) {
      say({ stage: 'cells', done: result.cells.length, total: result.cells.length });
      postMessage({ id: m.id, result: { summary: result.summary, table: HeatScenario.cellTable(result.cells, e.meta.grid30.transform[0] * 3) } });
    });
  }).catch(function (error) {
    var code = ['nogzip', 'load', 'shape'].indexOf(error && error.message) >= 0 ? error.message : (error instanceof TypeError ? 'load' : 'run');
    postMessage({ id: m.id, error: code });
  });
};
