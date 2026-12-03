/* The scenario tool's worker: it runs site/scenario.js away from the page, so the map keeps moving while a
   shape is computed. Per city it fetches the model once and a tile only when a shape needs it: Vienna's surface
   model from data/model (engine), Zurich's night-air model from data/air (airEngine).

   In:  { warm: [[lon, lat], ...], city }           while corners are set: fetch the model, and the tiles the
                                                    shape will need first, so that less is left to load at "Done"
        { id, shape: [{ kind, corners }, ...], cover, city }   a shape to compute (checked by the page): its outline,
                                                    cut-outs ("hole") and further parts ("part")
   Out: { id, progress: { stage: 'model' | 'tiles' | 'cells', done, total } }   for tiles: bytes still on their
                                                    way when the shape was asked for, and those it asked for since
        { id, result: { summary, table } }          table: the cells as the page draws them
        { id, error: 'nogzip' | 'load' | 'shape' | 'run' }
   `city` is "vienna" (also when it is missing) or "zurich".
*/
/* global importScripts, HeatScenario, DecompressionStream */
'use strict';
importScripts('scenario.js');

var MOST_WARM_TILES = 64; // corners spread wider than this are not fetched ahead: the shape would be refused anyway
var CITIES = {
  vienna: { base: 'data/model/', cellM: 90 },
  zurich: { base: 'data/air/', cellM: 30 }
};
var current = null, bytes = { asked: 0, arrived: 0 }, job = { asked: 0, arrived: 0, waiting: 0 };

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

function tileName(r, c) { return 'r' + (r < 10 ? '0' : '') + r + 'c' + (c < 10 ? '0' : '') + c + '.bin.gz'; }

function getter(city) {
  return function (r, c) {
    var name = tileName(r, c), size = city.sizes[name] || 0;
    bytes.asked += size;
    sayTiles();
    return fetch(city.base + 'tiles/' + name).then(bytesOf).then(function (b) {
      bytes.arrived += size;
      sayTiles();
      return b;
    }, function (error) {
      bytes.arrived += size; // given up: it is no longer on its way
      throw error;
    });
  };
}

function load(name) {
  var city = CITIES[name] || CITIES.vienna;
  if (!city.ready) {
    city.ready = fetch(city.base + 'model.json').then(function (r) { if (!r.ok) throw new Error('load'); return r.json(); }).then(function (meta) {
      city.sizes = {};
      meta.layers.tiles.forEach(function (rc, i) { city.sizes[tileName(rc[0], rc[1])] = meta.layers.sizes ? meta.layers.sizes[i] : 0; });
      if (city === CITIES.zurich) return { engine: HeatScenario.airEngine(meta, getter(city)), meta: meta, zone: meta.utm_zone, cellM: city.cellM };
      // the water of the whole grid, fetched only for a shape that adds or takes away water; counted as tiles are
      var getWater = meta.water ? function () {
        var size = meta.water.compressed_bytes || 0;
        bytes.asked += size;
        sayTiles();
        return fetch(city.base + meta.water.file).then(bytesOf).then(function (b) {
          bytes.arrived += size;
          sayTiles();
          return b;
        }, function (error) { bytes.arrived += size; throw error; });
      } : null;
      return fetch(city.base + meta.trees.file).then(bytesOf).then(function (trees) {
        return { engine: HeatScenario.engine(meta, trees, getter(city), getWater), meta: meta, zone: 33, cellM: city.cellM };
      });
    });
    city.ready.catch(function () { city.ready = null; }); // a failed load is tried again with the next shape
  }
  return city.ready;
}

onmessage = function (event) {
  var m = event.data;
  if (m.warm) { // nothing is said about it: a failure here shows, if at all, with the shape itself
    load(m.city).then(function (c) { return c.engine.warm ? c.engine.warm(m.warm, MOST_WARM_TILES) : 0; }).catch(function () {});
    return;
  }
  current = m.id;
  job = { asked: bytes.asked, arrived: bytes.arrived, waiting: bytes.asked - bytes.arrived };
  say({ stage: 'model', done: 0, total: 1 });
  load(m.city).then(function (c) {
    var shape = HeatScenario.drawnShape(m.shape || m.corners, null, null, c.zone); // rings {kind, corners}, or one ring
    if (!shape.ok) throw new Error('shape');
    if (bytes.asked > bytes.arrived) sayTiles(); // tiles fetched ahead are still on their way
    return c.engine.run(shape.rings, m.cover).then(function (result) {
      say({ stage: 'cells', done: result.cells.length, total: result.cells.length });
      postMessage({ id: m.id, result: { summary: result.summary, table: HeatScenario.cellTable(result.cells, c.cellM, c.zone) } });
    });
  }).catch(function (error) {
    var code = ['nogzip', 'load', 'shape'].indexOf(error && error.message) >= 0 ? error.message : (error instanceof TypeError ? 'load' : 'run');
    postMessage({ id: m.id, error: code });
  });
};
