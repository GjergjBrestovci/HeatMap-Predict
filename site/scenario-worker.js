/* The scenario tool's worker: it runs site/scenario.js away from the page, so the map keeps moving while a
   shape is computed. It fetches model.json and the trees once, and a tile only when a shape needs it.

   In:  { id, corners: [[lon, lat], ...], cover }   corners as the reader set them (checked by the page)
   Out: { id, progress: { stage: 'model' | 'tiles' | 'cells', done, total } }
        { id, result: { summary, table } }          table: the cells as the page draws them
        { id, error: 'nogzip' | 'load' | 'shape' | 'run' }
*/
/* global importScripts, HeatScenario, DecompressionStream */
'use strict';
importScripts('scenario.js');

var BASE = 'data/model/';
var engine = null, ready = null, current = null;

function bytesOf(response) {
  if (!response.ok) throw new Error('load');
  return response.arrayBuffer().then(function (buffer) {
    var bytes = new Uint8Array(buffer);
    if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes; // a server that unpacked it already
    if (typeof DecompressionStream === 'undefined') throw new Error('nogzip');
    var stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer().then(function (b) { return new Uint8Array(b); });
  });
}

function say(progress) { if (current !== null) postMessage({ id: current, progress: progress }); }

var tiles = { asked: 0, done: 0 };
function getTile(r, c) {
  var name = 'r' + (r < 10 ? '0' : '') + r + 'c' + (c < 10 ? '0' : '') + c + '.bin.gz';
  tiles.asked++;
  say({ stage: 'tiles', done: tiles.done, total: tiles.asked });
  return fetch(BASE + 'tiles/' + name).then(bytesOf).then(function (bytes) {
    tiles.done++;
    say({ stage: 'tiles', done: tiles.done, total: tiles.asked });
    return bytes;
  });
}

function load() {
  if (!ready) {
    ready = fetch(BASE + 'model.json').then(function (r) { if (!r.ok) throw new Error('load'); return r.json(); }).then(function (meta) {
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
  var job = event.data;
  current = job.id;
  tiles.asked = 0; tiles.done = 0;
  say({ stage: 'model', done: 0, total: 1 });
  load().then(function (e) {
    var shape = HeatScenario.drawnShape(job.corners, null);
    if (!shape.ok) throw new Error('shape');
    return e.run(shape.rings, job.cover).then(function (result) {
      say({ stage: 'cells', done: result.cells.length, total: result.cells.length });
      postMessage({ id: job.id, result: { summary: result.summary, table: HeatScenario.cellTable(result.cells, e.meta.grid30.transform[0] * 3) } });
    });
  }).catch(function (error) {
    var code = ['nogzip', 'load', 'shape'].indexOf(error && error.message) >= 0 ? error.message : (error instanceof TypeError ? 'load' : 'run');
    postMessage({ id: job.id, error: code });
  });
};
