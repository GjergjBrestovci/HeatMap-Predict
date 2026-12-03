/* Results map of HeatMap-Predict. Plain Leaflet, no build step.
   Everything it shows comes from data/, written by `python -m uhi.site_export`. */
(function () {
  'use strict';

  var C = window.HeatCore;      // core.js: numbers, texts and name matching, without a page
  var S = window.HeatScenario;  // scenario.js: the surface model's scenario tool, for a shape the reader draws
  var TEXTS = window.HEAT_TEXTS; // texts.js
  var DATA = 'data/';
  var MINUS = C.MINUS;
  // The address search. It is the public Nominatim server of the OpenStreetMap Foundation, used under its policy
  // (https://operations.osmfoundation.org/policies/nominatim/): a search only when the reader starts one, never
  // while typing; one call at a time and at most one a second; the same question is not sent twice; its credit is
  // shown with the answers. To move to another server change `url`; `null` here turns the address search off and
  // leaves the search of the page's own places.
  var GEOCODER = { url: 'https://nominatim.openstreetmap.org/search', gap: 1100, patience: 8000 };
  var INK = '#0b0b0b';   // the map is light in both colour schemes: what is drawn on it does not follow the CSS variables
  var PAPER = '#fcfcfb';
  var SCENARIO = '#6250d6';
  var CRISP_FROM_ZOOM = 13; // from here on the overlay is enlarged: show its cells as squares
  var NAMES_FROM_ZOOM = 11; // below it the station labels would collide: show the value only

  // The three map layers of the panel. `files` are keys of meta.rasters; `kind` is what the colours stand for.
  // Their names and the titles of their scales are in texts.js ("raster.…", "scale.…").
  var RASTERS = {
    surface_observed: { files: ['surface_observed'], kind: 'surface', window: 'day' },
    surface_model: { files: ['surface_model'], kind: 'surface', window: 'day' },
    air_night: { files: ['air_night_vienna', 'air_night_zurich'], kind: 'air', window: 'night', perCity: true }
  };
  var LANGUAGES = ['en', 'de'];

  var meta, map;
  var state = {
    raster: 'surface_observed', window: 'day', scenario: null, mode: 'after', band: null, city: 'vienna', lang: 'en'
  };
  var overlays = [];      // the image overlays of the active map layer
  var samplers = {};      // raster key -> canvas context for reading values
  var lookup = {};        // colour as one number -> palette index of the diverging ramp
  var bandImages = {};    // raster key and range -> that layer with only the range in colour
  var layers = {};        // sites, stations, outlines, cells
  var stationMarkers = [];
  var cellCache = {};
  var cities = {};        // name -> the bounds of its limits
  var scaleKey = '';      // the scale the legend was last drawn for
  var started = false;    // the address is written once the page stands
  var english = { page: {}, attributes: [], numbers: [], description: '' }; // index.html as it came: the English of the page
  var failure = null;     // why the map could not be loaded, if it could not
  var tables = {};        // id of a table -> its rows, each with the place it shows
  var siteRows = [], stationRows = [], sensorRows = [], carParkRows = [], parkRows = [];
  // What if: the prepared sites (car parks, and the parks of the study), each with its changes as scenarios
  var whatIf = { sites: [], scenarios: [], ofPark: {}, outlines: {}, hidden: null };
  // Draw your own: the corners being set, the worker that computes a shape, and what the status line says
  // `place` is the city whose model the shape goes to; `rings` are the cities' lines (longitude, latitude).
  var draw = { on: false, corners: [], layer: null, handles: null, markers: [], selected: -1, history: [], editing: null,
               worker: null, job: 0, count: 0, place: 'vienna', rings: [{ kind: 'outer', corners: [] }], active: 0, cityRings: {},
               status: null, retry: null, results: [] };
  // Where a shape can be drawn, and with which model: Vienna's surface by day (UTM 33), Zurich's night air (UTM 32).
  var DRAW_CITIES = { vienna: { zone: 33 }, zurich: { zone: 32 } };
  var waiting = [];       // what waits for the map layer to be readable
  var credit = '';        // the line of sources in the corner of the map, as it was last written
  var search = { index: [], items: [], active: -1, typed: '', addresses: null, asked: 0, cache: {}, marker: null, place: null };

  // ------------------------------------------------------------------ small helpers

  function $(id) { return document.getElementById(id); }

  function esc(text) {
    return String(text).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function each(selector, fn, within) { Array.prototype.forEach.call((within || document).querySelectorAll(selector), fn); }

  var missing = C.missing;

  // A text of the script in the language of the page; `values` fill its {gaps}.
  function t(key, values) { return C.text(TEXTS, state.lang, key, values); }

  // "+2.7", "−0.3", "0.0": a difference, with a real minus sign; German has a decimal comma.
  function signed(v, digits) {
    var text = C.signed(v, digits, state.lang);
    return text === null ? t('noValue') : text;
  }

  function plain(v, digits) {
    var text = C.plain(v, digits, state.lang);
    return text === null ? t('noValue') : text;
  }

  function percent(share) { return missing(share) ? t('noValue') : Math.round(share * 100) + ' %'; }

  // Names that come with the data in English: the two cities, the sealed sites, the scenarios.
  function named(group, key, fallback) {
    var names = TEXTS[state.lang].names;
    return names && names[group] && names[group][key] || fallback || key;
  }

  function placeName(name) { return named('places', name); }
  function siteName(p) { return p.kind === 'sealed' ? named('sites', p.name) : p.name; }
  function scenarioTitle(s) {
    if (s.whatIf) return t('whatif.title', { site: siteLabel(s.whatIf), change: t('whatif.to.' + s.cover) });
    if (s.drawn) return t('draw.name', { change: t('whatif.to.' + s.cover) });
    return named('scenarios', s.id, s.title);
  }

  // A what-if site by name. The land-use map has no names for car parks: they go by district and rank by size.
  function siteLabel(site) {
    var p = site.p;
    return p.kind === 'car_park' ? t('whatif.carpark', { district: p.district_name, n: p.number }) : p.name;
  }

  function allScenarios() { return meta.scenarios.concat(whatIf.scenarios); }
  function sensorName(p) { return t('sensor.name', { city: placeName(p.city), name: p.name }); }

  function getJSON(file) {
    return fetch(DATA + file).then(function (r) {
      if (!r.ok) throw new Error(file + ': ' + r.status);
      return r.json();
    });
  }

  // Colour of value `v` on a ramp whose first colour stands for domain[0] and last for domain[1].
  function colour(ramp, domain, v) {
    var colours = meta.ramps[ramp];
    var t = (v - domain[0]) / (domain[1] - domain[0]);
    t = Math.max(0, Math.min(1, t));
    return colours[Math.round(t * (colours.length - 1))];
  }

  // A legend bar from `low` on the left to `high` on the right, with `count` ticks.
  function drawLegend(canvasId, ticksId, ramp, domain, low, high, count, formatter) {
    var canvas = $(canvasId);
    var ctx = canvas.getContext('2d');
    for (var i = 0; i < canvas.width; i++) {
      ctx.fillStyle = colour(ramp, domain, low + (high - low) * i / (canvas.width - 1));
      ctx.fillRect(i, 0, 1, 1);
    }
    var html = '';
    for (var k = 0; k < count; k++) html += '<span>' + formatter(low + (high - low) * k / (count - 1)) + '</span>';
    $(ticksId).innerHTML = html;
  }

  // A dimmed blue behind the number of each element: the largest amount among them gets the most of it,
  // the others their share (style.css mixes the colour from --t). The number stays what is read.
  function tint(selector, amountOf) {
    var found = [], most = 0;
    Array.prototype.forEach.call(document.querySelectorAll(selector), function (el) {
      var v = C.shownNumber((el.querySelector('.card-value') || el).textContent);
      if (isNaN(v)) return;
      var amount = Math.max(0, amountOf(v));
      most = Math.max(most, amount);
      found.push([el, amount]);
    });
    found.forEach(function (f) {
      f[0].style.setProperty('--t', (most ? f[1] / most : 0).toFixed(2));
      f[0].classList.add('tint');
    });
  }

  // Degrees below the reference. Blue stands for cooler all over this page, so warmer counts as none.
  function cooling(v) { return -v; }

  function pressOnly(container, attribute, value) {
    Array.prototype.forEach.call(container.querySelectorAll('button[' + attribute + ']'), function (b) {
      b.setAttribute('aria-pressed', String(b.getAttribute(attribute) === value));
    });
  }

  function calmMotion() {
    return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function goTo(bounds, options) {
    options = options || {};
    if (calmMotion()) map.fitBounds(bounds, options);
    else map.flyToBounds(bounds, Object.assign({ duration: 1.1 }, options));
  }

  // How far down the colour scale reaches over the top of the map.
  function legendBottom() { var card = $('map-legend'); return card.hidden ? 0 : card.offsetTop + card.offsetHeight; }

  // Popups open below the card and above the credits, not under them. The card grows when its line of text
  // needs two: whatever writes that line and then opens a popup calls this in between.
  function keepClear() {
    L.Popup.mergeOptions({ autoPanPaddingTopLeft: [10, legendBottom() + 12], autoPanPaddingBottomRight: [10, 44] });
  }

  // Room for the colour scale, which lies over the top of the map, and for the credits at its bottom.
  function underLegend() { return { paddingTopLeft: [0, legendBottom() + 10], paddingBottomRight: [0, 30] }; }

  // ------------------------------------------------------------------ the colour scale

  // What blue to red stands for right now. The map carries one such scale at a time:
  // whatever would need another one is drawn without colour, or not at all.
  function scale() {
    var s = state.scenario, config = RASTERS[state.raster];
    if (s && state.mode === 'change') {
      return { kind: 'change', title: t('scale.change'), domain: meta.change_domain[s.model] };
    }
    if (config) {
      return {
        kind: config.kind, domain: meta.rasters[config.files[0]].domain,
        title: t('scale.' + state.raster + (config.perCity ? '.' + state.city : '')) // against stations in Vienna, sensors in Zurich
      };
    }
    if ($('show-stations').checked) {
      return { kind: 'air', title: t('scale.stations'), domain: meta.stations.domain };
    }
    return null;
  }

  // The scale is cut into ranges that can be picked: whole degrees each, or halves on the narrowest scale.
  function bandCount(domain) { return (domain[1] * 2) % 2 ? 10 : 8; }

  function bandOf(value, domain) {
    var n = bandCount(domain), t = (value - domain[0]) / (domain[1] - domain[0]);
    return Math.max(0, Math.min(n - 1, Math.floor(t * n)));
  }

  function bandText(domain, band) {
    var n = bandCount(domain), step = (domain[1] - domain[0]) / n, low = domain[0] + band * step;
    var digits = step % 1 ? 1 : 0;
    if (band === 0) return t('band.below', { v: signed(low + step, digits) }); // the ends also hold what lies beyond them
    if (band === n - 1) return t('band.above', { v: signed(low, digits) });
    return t('band.between', { a: signed(low, digits), b: signed(low + step, digits) });
  }

  // What the card says while no value is being read: what is picked, or what can be done.
  function idleText() {
    var sc = scale();
    if (sc && state.band !== null) return t('band.only', { range: bandText(sc.domain, state.band) });
    return t('idle');
  }

  // For screen readers: said once, when something was done. What the pointer passes over is not read out.
  function announce(text) { $('announce').textContent = text; }

  // The mark on the scale for the value under the pointer or the finger.
  function setMarker(value) {
    var sc = scale(), marker = $('legend-marker');
    marker.hidden = !sc || missing(value);
    if (marker.hidden) return;
    marker.style.left = Math.max(0, Math.min(1, (value - sc.domain[0]) / (sc.domain[1] - sc.domain[0]))) * 100 + '%';
  }

  function showBand() {
    var bands = $('legend-bands');
    Array.prototype.forEach.call(bands.children, function (button, i) {
      button.setAttribute('aria-pressed', String(i === state.band));
    });
    bands.classList.toggle('picked', state.band !== null);
    $('legend-all').hidden = state.band === null;
    $('readout').textContent = idleText();
  }

  // `again`: the scale is the same, but its words have to be written anew (another language).
  function renderLegend(again) {
    var sc = scale();
    $('map-legend').hidden = !sc;
    if (!sc) { state.band = null; scaleKey = ''; return; }
    $('legend-title').textContent = sc.title;
    keepClear();
    var key = sc.kind + sc.domain.join();
    if (key === scaleKey && !again) return;
    if (key !== scaleKey) state.band = null; // on another scale the picked range would mean something else
    scaleKey = key;
    var max = sc.domain[1];
    drawLegend('legend-ramp', 'legend-ticks', 'diverging', sc.domain, sc.domain[0], max, 3,
      function (v) { return signed(v, max % 1 ? 1 : 0); });
    // the two ends and zero under their places on the bar, and the two words between them:
    // which end is the cool one must not hang on telling blue from red
    var ticks = $('legend-ticks'), last = ticks.children.length - 1;
    Array.prototype.forEach.call(ticks.children, function (tick, k) { tick.style.left = k / last * 100 + '%'; });
    ticks.insertAdjacentHTML('beforeend', '<span class="ml-word" style="left:' + 50 / last + '%">' + esc(t('cooler')) + '</span>' +
      '<span class="ml-word" style="left:' + (100 - 50 / last) + '%">' + esc(t('warmer')) + '</span>');
    var html = '';
    for (var i = 0; i < bandCount(sc.domain); i++) {
      var text = bandText(sc.domain, i);
      html += '<button type="button" data-band="' + i + '" aria-pressed="false" title="' + esc(text) +
        '" aria-label="' + esc(t('band.label', { range: text })) + '"></button>';
    }
    $('legend-bands').innerHTML = html;
    showBand();
  }

  function pickBand(band) {
    state.band = state.band === band ? null : band;
    showBand();
    paintRaster();
    styleCells();
    setWindow(state.window);
    announce(state.band === null ? t('band.all') : idleText());
  }

  // ------------------------------------------------------------------ reading a map layer

  function mercatorY(lat) { return Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360)); }

  function loadSampler(key) {
    if (samplers[key]) return;
    samplers[key] = { ready: false };
    var image = new Image();
    image.onload = function () {
      var canvas = document.createElement('canvas');
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      var ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(image, 0, 0);
      samplers[key] = { ready: true, ctx: ctx, width: canvas.width, height: canvas.height };
      if (state.band !== null) paintRaster(); // a range was picked before the layer could be read
      whenReadable();
    };
    image.onerror = function () { samplers[key].failed = true; whenReadable(); };
    image.src = DATA + meta.rasters[key].file;
  }

  // Runs `fn` once the layer in view can be read (at once if it can, or if there is none); without `fn`,
  // looks whether what waits can run now.
  function whenReadable(fn) {
    if (fn) waiting.push(fn);
    var config = RASTERS[state.raster];
    var pending = config && config.files.some(function (key) {
      return !samplers[key] || !(samplers[key].ready || samplers[key].failed);
    });
    if (pending) return;
    var run = waiting;
    waiting = [];
    run.forEach(function (f) { f(); });
  }

  function rgbKey(r, g, b) { return (r << 16) | (g << 8) | b; }

  function paletteIndex(r, g, b) {
    var key = rgbKey(r, g, b), hit = lookup[key];
    if (hit !== undefined) return hit;
    var colours = meta.ramps.diverging, best = 0, bestDistance = Infinity; // a browser that altered the colour slightly
    for (var i = 0; i < colours.length; i++) {
      var c = colours[i];
      var d = Math.abs(parseInt(c.substr(1, 2), 16) - r) + Math.abs(parseInt(c.substr(3, 2), 16) - g) +
        Math.abs(parseInt(c.substr(5, 2), 16) - b);
      if (d < bestDistance) { bestDistance = d; best = i; }
    }
    lookup[key] = best;
    return best;
  }

  // The value of the active map layer at a point: null outside it, {value: null} where it is blank.
  function sample(latlng) {
    var config = RASTERS[state.raster];
    if (!config || scale().kind === 'change') return null; // the layer is hidden while the cells show a change
    for (var f = 0; f < config.files.length; f++) {
      var key = config.files[f], r = meta.rasters[key], s = samplers[key], b = r.bounds;
      if (!s || !s.ready) continue;
      if (latlng.lat < b[0][0] || latlng.lat > b[1][0] || latlng.lng < b[0][1] || latlng.lng > b[1][1]) continue;
      var x = Math.floor((latlng.lng - b[0][1]) / (b[1][1] - b[0][1]) * s.width);
      var north = mercatorY(b[1][0]), south = mercatorY(b[0][0]);
      var y = Math.floor((north - mercatorY(latlng.lat)) / (north - south) * s.height);
      var px = s.ctx.getImageData(Math.min(x, s.width - 1), Math.min(y, s.height - 1), 1, 1).data;
      if (px[3] < 128) return { key: key, value: null };
      var index = paletteIndex(px[0], px[1], px[2]);
      var levels = meta.ramps.diverging.length;
      return {
        key: key, value: r.domain[0] + index / (levels - 1) * (r.domain[1] - r.domain[0]),
        atLimit: index === 0 || index === levels - 1 // the ends of the scale also hold what lies beyond them
      };
    }
    return null;
  }

  function readoutText(hit) {
    if (!hit) return '';
    if (hit.value === null) return t('none.' + hit.key);
    var size = plain(Math.abs(hit.value)) + ' °C', ref = t('ref.' + hit.key);
    if (C.shownNumber(size) === 0) return t('read.same', { ref: ref });
    var text = t(hit.value < 0 ? 'read.cooler' : 'read.warmer', { size: size, ref: ref });
    return hit.atLimit ? t('read.atLeast', { text: text }) : text;
  }

  // Reads the layer at a point as a click does: into the card, onto the scale, into a popup, and aloud.
  // False where the layer has nothing to say.
  function readAt(latlng, say) {
    var hit = sample(latlng), text = readoutText(hit);
    if (!text) return false;
    $('readout').textContent = text;
    announce(say ? t(say, { text: text }) : text);
    setMarker(hit.value);
    keepClear();
    L.popup({ maxWidth: 260 }).setLatLng(latlng).setContent('<p>' + esc(text) + '</p>').openOn(map);
    return true;
  }

  // ------------------------------------------------------------------ the map layer (image overlays)

  // A layer with only the picked range in colour. The rest of it turns pale, and a dark line runs around
  // the range: the pale colours near zero look like the pale rest, and so does red to some readers.
  function bandImage(key) {
    var s = samplers[key], n = bandCount(meta.rasters[key].domain), id = key + ':' + state.band;
    if (!s || !s.ready) return DATA + meta.rasters[key].file; // loadSampler paints again once it can be read
    if (bandImages[id]) return bandImages[id];
    var w = s.width, h = s.height, image = s.ctx.getImageData(0, 0, w, h), px = image.data;
    var levels = meta.ramps.diverging.length, picked = new Uint8Array(w * h), i, p;
    for (p = 0, i = 0; p < picked.length; p++, i += 4) {
      if (px[i + 3] < 128) continue;
      var t = paletteIndex(px[i], px[i + 1], px[i + 2]) / (levels - 1);
      if (Math.min(n - 1, Math.floor(t * n)) === state.band) picked[p] = 1;
      else { px[i] = px[i + 1] = px[i + 2] = 232; px[i + 3] = 150; }
    }
    for (p = 0, i = 0; p < picked.length; p++, i += 4) {
      var x = p % w;
      // the edge lies on the cells next to the range, so that even a single cell keeps its colour
      if (!picked[p] && ((x > 0 && picked[p - 1]) || (x < w - 1 && picked[p + 1]) || picked[p - w] || picked[p + w])) {
        px[i] = 13; px[i + 1] = 54; px[i + 2] = 107; px[i + 3] = 255; // the navy of every picked thing
      }
    }
    var canvas = document.createElement('canvas');
    canvas.width = s.width;
    canvas.height = s.height;
    canvas.getContext('2d').putImageData(image, 0, 0);
    bandImages[id] = canvas.toDataURL();
    return bandImages[id];
  }

  // The layer as it should look now: all of it, the picked range only, or nothing while the cells show a change.
  function paintRaster() {
    var config = RASTERS[state.raster];
    if (!config) return;
    var hidden = scale().kind === 'change';
    overlays.forEach(function (overlay, i) {
      var key = config.files[i];
      var url = state.band === null || hidden ? DATA + meta.rasters[key].file : bandImage(key);
      if (overlay.shown !== url) { overlay.shown = url; overlay.setUrl(url); }
      overlay.setOpacity(hidden ? 0 : $('opacity').value / 100);
    });
  }

  function setRaster(key) {
    state.raster = key;
    overlays.forEach(function (o) { map.removeLayer(o); });
    overlays = [];
    var config = RASTERS[key];
    var radio = document.querySelector('input[name="raster"][value="' + key + '"]');
    if (radio) radio.checked = true;
    Array.prototype.forEach.call(document.querySelectorAll('.about'), function (el) {
      el.hidden = el.getAttribute('data-for') !== key;
    });
    $('opacity').disabled = !config;
    if (config) {
      config.files.forEach(function (file) {
        var r = meta.rasters[file];
        var overlay = L.imageOverlay(DATA + r.file, r.bounds, { pane: 'raster', alt: t('raster.' + key) }).addTo(map);
        overlay.shown = DATA + r.file;
        overlays.push(overlay);
        loadSampler(file);
      });
      state.window = config.window;
    }
    refresh();
    updateCrisp();
  }

  // A layer picked by hand. Cells of a scenario that would be read off another scale leave the map.
  function chooseRaster(key) {
    var s = state.scenario, config = RASTERS[key];
    if (s && !(config && config.kind === s.model)) selectScenario(null);
    setRaster(key);
  }

  function updateCrisp() {
    var crisp = map.getZoom() >= CRISP_FROM_ZOOM;
    overlays.forEach(function (o) { if (o.getElement()) o.getElement().classList.toggle('crisp', crisp); });
  }

  // After anything that changes what the colours stand for.
  function refresh() {
    renderLegend();
    setMarker(null);
    setWindow(state.window);
    paintRaster();
    styleCells();
    rereadFound();
    writeAddress();
  }

  // ------------------------------------------------------------------ city limits

  // Only the cities were evaluated. The land around them is paled, so that it reads as not part of this.
  function addLimits(collection) {
    var holes = [];
    collection.features.forEach(function (f) {
      var polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
      polygons.forEach(function (rings) {
        holes.push(rings[0].map(function (c) { return [c[1], c[0]]; }));
      });
      cities[f.properties.name.toLowerCase()] = L.geoJSON(f).getBounds();
    });
    L.polygon([[[-85, -180], [-85, 180], [85, 180], [85, -180]]].concat(holes), {
      pane: 'mask', stroke: false, fillColor: PAPER, fillOpacity: 0.62, interactive: false
    }).addTo(map);
    L.geoJSON(collection, { pane: 'sites', interactive: false, style: { color: INK, weight: 1.4, opacity: 0.6, fill: false } })
      .addTo(map);
  }

  function markCity() {
    var centre = map.getCenter(), nearest = null, best = Infinity;
    Object.keys(cities).forEach(function (name) {
      var d = centre.distanceTo(cities[name].getCenter());
      if (d < best) { best = d; nearest = name; }
    });
    pressOnly($('cities'), 'data-view', nearest);
    if (nearest === state.city) return;
    state.city = nearest;
    labelMap();
    renderLegend(); // the air layer is measured against stations in Vienna and against sensors in Zurich
  }

  function labelMap() { $('map').setAttribute('aria-label', t('map.label', { city: t('city.' + state.city) })); }

  // A city picked by its button, by a link in a text or in the search.
  function showCity(view) {
    if (view === 'zurich') chooseRaster('air_night'); // Zurich has the night air layer only
    goTo(cities[view], underLegend());
  }

  // ------------------------------------------------------------------ the values as tables

  // A table whose first column is a button that shows the row's place on the map. It takes its name from the
  // line that opens it; a head such as "ha" is read out in full.
  function fillTable(id, title, heads, rows) {
    tables[id] = rows;
    $(id).innerHTML = '<table aria-labelledby="' + title + '"><thead><tr>' +
      heads.map(function (h) {
        var long = t('th.' + h + '.long');
        return '<th scope="col"' + (long === 'th.' + h + '.long' ? '' : ' aria-label="' + esc(long) + '"') + '>' + esc(t('th.' + h)) + '</th>';
      }).join('') + '</tr></thead><tbody>' +
      rows.map(function (row, i) {
        var cells = row.cells();
        return '<tr><th scope="row"><button class="link" type="button" data-row="' + i + '">' + esc(cells[0]) +
          '</button></th>' + cells.slice(1).map(function (c) { return '<td>' + esc(c) + '</td>'; }).join('') + '</tr>';
      }).join('') + '</tbody></table>';
  }

  // The three tables, in the language of the page.
  function renderTables() {
    fillTable('table-sites', 'sum-sites', ['place', 'kind', 'ha', 'c'], siteRows);
    fillTable('table-stations', 'sum-stations', ['station', 'night', 'evening', 'day'], stationRows);
    fillTable('table-sensors', 'sum-sensors', ['sensor', 'measured', 'model'], sensorRows);
    tint('#table-sites td:nth-child(3)', Math.log); // 1 to 370 ha: in equal steps all but three parks would look alike
    tint('#table-sites td:nth-child(4)', cooling);
    tint('#table-stations td', cooling);
    tint('#table-sensors td', cooling);
    fillTable('table-carparks', 'sum-carparks', ['carpark', 'ha', 'trees', 'lawn'], carParkRows);
    fillTable('table-parks', 'sum-parks', ['park', 'ha', 'housing', 'ascarpark'], parkRows);
    tint('#table-carparks td:nth-child(n+3)', cooling); // building over a park warms: blue stands for cooler, so that table has none
    renderDrawnTable();
  }

  // The shapes drawn on this visit, the latest first.
  function renderDrawnTable() {
    $('details-drawn').hidden = !draw.results.length;
    fillTable('table-drawn', 'sum-drawn', ['shape', 'ha', 'change', 'band'], draw.results.map(function (s) {
      return {
        show: function () { setSheet(false); selectScenario(s); },
        cells: function () {
          return [t(s.city === 'zurich' ? 'draw.rowAir' : 'draw.row', { n: s.number, change: t('whatif.to.' + s.cover) }), hectares(s.area_ha),
                  s.inside ? signed(s.inside.change_c) : t('noValue'), s.inside ? range(s.inside) : t('noValue')];
        }
      };
    }));
  }

  function showOnMap(layer, toggle) {
    if (!$(toggle).checked) $(toggle).click();
    setSheet(false);
    if (layer.getBounds) map.fitBounds(layer.getBounds().pad(0.8), { animate: false, maxZoom: 16 });
    else map.setView(layer.getLatLng(), Math.max(map.getZoom(), 13), { animate: false });
    layer.openPopup();
    announce(t('shown'));
  }

  function clearReading() {
    $('readout').textContent = idleText();
    setMarker(null);
  }

  // ------------------------------------------------------------------ parks and sealed sites

  function siteStyle(feature) {
    var p = feature.properties;
    if (p.kind === 'sealed') {
      return { color: INK, weight: 1.2, dashArray: '4 3', fillColor: '#52514e', fillOpacity: 0.6 }; // dashed: not a park, whatever the colours look like
    }
    return { color: INK, weight: 1.5, fillColor: colour(meta.sites.ramp, meta.sites.domain, p.delta_c), fillOpacity: 0.92 };
  }

  function sitePopup(p) {
    var sealed = p.kind === 'sealed';
    var kind = sealed ? t('site.sealed', { kind: t('kind.' + p.size_class) }) : t('site.park', { size: t('size.' + p.size_class) });
    return '<h4>' + esc(siteName(p)) + '</h4>' +
      '<p class="dim">' + esc(kind) + ' · ' + plain(p.area_ha) + ' ha</p>' +
      '<p><span class="big">' + signed(p.delta_c) + ' °C</span> ' + esc(t(sealed ? 'site.againstMean' : 'site.against')) + '</p>' +
      '<table>' +
      '<tr><th>' + esc(t('site.middle')) + '</th><td>' + t('range', { a: signed(p.q25_c), b: signed(p.q75_c) }) + ' °C</td></tr>' +
      '<tr><th>' + esc(t('site.scenes')) + '</th><td>' + p.scenes + '</td></tr>' +
      '<tr><th>' + esc(t('site.median')) + '</th><td>' + plain(p.surface_c) + ' °C</td></tr>' +
      '<tr><th>' + esc(t('site.ndvi')) + '</th><td>' + plain(p.ndvi, 2) + '</td></tr>' +
      '<tr><th>' + esc(t('site.water')) + '</th><td>' + t(p.near_water ? 'yes' : 'no') + '</td></tr>' +
      '</table>' +
      '<p class="dim">' + esc(t('site.when')) + '</p>';
  }

  // What kind of place a row of the table is: "small park, by water", "sealed, industry".
  function siteKind(p) {
    if (p.kind === 'sealed') return t('row.sealed', { kind: t('kind.' + p.size_class) });
    return t('row.park.' + p.size_class) + (p.near_water ? t('row.water') : '');
  }

  function addSites(collection) {
    collection.features.sort(function (a, b) { return b.properties.area_ha - a.properties.area_ha; });
    // A light casing sets a park apart from the layer under it without help from its colour:
    // to someone who cannot tell red from green, a green park on a red district is one patch.
    var casing = L.geoJSON(collection, {
      pane: 'sites', interactive: false,
      filter: function (feature) { return feature.properties.kind === 'park'; },
      style: { color: PAPER, weight: 4.5, opacity: 0.9, fill: false }
    });
    var shapes = L.geoJSON(collection, {
      pane: 'sites', style: siteStyle, bubblingMouseEvents: false,
      onEachFeature: function (feature, layer) {
        var p = feature.properties;
        layer.bindTooltip(function () { return esc(siteName(p)) + ': ' + signed(p.delta_c) + ' °C'; }, { sticky: true, direction: 'top' });
        layer.bindPopup(function () {
          var site = whatIf.ofPark[p.name];
          return sitePopup(p) + (site ? '<h4 class="wi-head">' + esc(t('whatif.park')) + '</h4>' + whatIfBlock(site) : '');
        }, { maxWidth: 300 });
        if (whatIf.ofPark[p.name]) whatIf.ofPark[p.name].park = layer;
        layer.on('mouseover', function () { layer.setStyle({ weight: 3 }); clearReading(); });
        layer.on('mouseout', function () { shapes.resetStyle(layer); });
        siteRows.push({
          delta: p.delta_c, layer: layer, toggle: 'show-sites',
          cells: function () { return [siteName(p), siteKind(p), plain(p.area_ha), signed(p.delta_c)]; }
        });
        var sealed = p.kind === 'sealed';
        search.index.push(C.entry(sealed ? [p.name, TEXTS.de.names.sites[p.name] || p.name] : [p.name], {
          name: function () { return siteName(p); },
          detail: function () { return sealed ? t('search.kind.sealed') : t('site.park', { size: t('size.' + p.size_class) }); },
          pick: function () { showOnMap(layer, 'show-sites'); }
        }));
      }
    });
    layers.sites = L.layerGroup([casing, shapes]).addTo(map);
    layers.siteShapes = shapes;
    siteRows.sort(function (a, b) { return a.delta - b.delta; });
  }

  // ------------------------------------------------------------------ stations and sensors

  function pointColour(value) {
    return missing(value) ? PAPER : colour(meta.stations.ramp, meta.stations.domain, value);
  }

  function stationPopup(p) {
    function row(window, extra) {
      var v = p[window + '_dev_c'];
      return '<tr><th>' + esc(t('window.' + window)) + '</th><td>' + (missing(v) ? esc(t('station.notInGroup')) : signed(v) + ' °C') +
        '</td><td class="dim wrap">' + extra + '</td></tr>';
    }
    function night(window) {
      var model = p[window + '_model_c'];
      return esc(t('station.night', { a: signed(p[window + '_q25_c']), b: signed(p[window + '_q75_c']), n: p[window + '_nights'] }) +
        (missing(model) ? '' : t('station.model', { v: signed(model) })));
    }
    return '<h4>' + esc(p.name) + '</h4>' +
      '<p class="dim">' + esc(t('station.where', { alt: p.altitude_m, green: percent(p.green_300m), built: percent(p.built_300m) })) + '</p>' +
      '<p>' + esc(t('station.intro')) + '</p>' +
      '<table>' + row('night', night('night')) + row('evening', night('evening')) + row('day', '') + '</table>' +
      (missing(p.day_gap_c) ? '' : '<p>' + t('station.day', { // the text has its own mark-up; its values are numbers
        n: p.day_scenes, air: plain(p.day_air_c), surface: plain(p.day_surface_c), gap: signed(p.day_gap_c)
      }) + '</p>') +
      (p.in_reference ? '' : '<p class="dim">' + esc(t('station.high')) + '</p>') +
      '<p class="dim">' + esc(t('station.when')) + '</p>';
  }

  function sensorText(p) {
    var sensor = sensorName(p);
    if (state.window === 'day') return esc(t('sensor.noDay', { sensor: sensor }));
    var v = p[state.window + '_dev_c'], m = p[state.window + '_model_c'];
    if (missing(v)) return esc(t('sensor.few', { sensor: sensor }));
    return esc(t('sensor.text', {
      sensor: sensor, alt: p.altitude_m, v: signed(v), m: signed(m), how: t(p.held_out ? 'sensor.heldOut' : 'sensor.transfer')
    }));
  }

  function addStations(stations, sensors) {
    layers.stations = L.layerGroup().addTo(map);
    sensors.features.forEach(function (f) {
      var p = f.properties, at = [f.geometry.coordinates[1], f.geometry.coordinates[0]];
      var dot = L.circleMarker(at, { pane: 'points', radius: 5, color: INK, weight: 1, fillOpacity: 1, interactive: false });
      // the dot is 10 px wide: an unseen ring around it takes the pointer and the finger
      var hit = L.circleMarker(at, { pane: 'points', radius: 12, stroke: false, fillOpacity: 0, bubblingMouseEvents: false });
      hit.bindTooltip(function () { return sensorText(p); }, { direction: 'top' });
      hit.on('mouseover', clearReading);
      hit.bindPopup(function () { return '<p>' + sensorText(p) + '</p>'; });
      dot.properties = p;
      layers.stations.addLayer(dot).addLayer(hit);
      stationMarkers.push(dot);
      sensorRows.push({
        layer: hit, toggle: 'show-stations',
        cells: function () {
          return [t('sensor.row', { city: placeName(p.city), name: p.name }), signed(p.night_dev_c), signed(p.night_model_c)];
        }
      });
      search.index.push(C.entry([p.name, 'Sensor ' + p.name], {
        name: function () { return t('search.sensor', { name: p.name }); },
        detail: function () { return t('search.kind.sensor', { city: placeName(p.city) }); },
        pick: function () { showOnMap(hit, 'show-stations'); }
      }));
    });
    stations.features.forEach(function (f) {
      var p = f.properties, at = [f.geometry.coordinates[1], f.geometry.coordinates[0]];
      var halo = L.circleMarker(at, { pane: 'points', radius: 11.5, stroke: false, fillColor: PAPER, fillOpacity: 1, interactive: false })
        .addTo(layers.stations);
      var marker = L.circleMarker(at, { pane: 'points', radius: 9, color: INK, weight: 1.5, fillOpacity: 1, bubblingMouseEvents: false });
      marker.halo = halo;
      marker.bindTooltip('', { permanent: true, direction: 'right', offset: [11, 0], className: 'station-label' });
      marker.bindPopup(function () { return stationPopup(p); }, { maxWidth: 340 });
      marker.on('mouseover', clearReading);
      marker.properties = p;
      marker.isStation = true;
      marker.addTo(layers.stations);
      stationMarkers.push(marker);
      stationRows.push({
        layer: marker, toggle: 'show-stations',
        cells: function () { return [p.name, signed(p.night_dev_c), signed(p.evening_dev_c), signed(p.day_dev_c)]; }
      });
      search.index.push(C.entry([p.name], {
        name: function () { return p.name; },
        detail: function () { return t('search.kind.station'); },
        pick: function () { showOnMap(marker, 'show-stations'); }
      }));
    });
  }

  function setWindow(window) {
    state.window = window;
    pressOnly($('stations-legend'), 'data-window', window);
    var sc = scale(), air = !!sc && sc.kind === 'air'; // on any other scale a coloured dot would be read off the wrong one
    stationMarkers.forEach(function (marker) {
      var v = marker.properties[window + '_dev_c'];
      var shown = air && !missing(v) && (state.band === null || bandOf(v, sc.domain) === state.band);
      marker.setStyle({ fillColor: shown ? pointColour(v) : PAPER, dashArray: missing(v) ? '3 3' : null });
    });
    labelStations();
  }

  function labelStations() {
    var named = map.getZoom() >= NAMES_FROM_ZOOM;
    stationMarkers.forEach(function (marker) {
      if (!marker.isStation) return;
      marker.setRadius(named ? 9 : 6.5); // seen from afar, the full-size dots would cover the city they stand in
      marker.halo.setRadius(named ? 11.5 : 8.5);
      var v = marker.properties[state.window + '_dev_c'];
      var value = missing(v) ? (named ? '' : t('noValue')) : signed(v);
      marker.setTooltipContent(named ? esc(marker.properties.name) + (value ? ' ' + value : '') : value);
    });
  }

  // ------------------------------------------------------------------ scenarios

  function scenarioValue(part) {
    if (!part || missing(part.change_c)) return t('noValue');
    return signed(part.change_c) + ' °C';
  }

  function range(part) { return t('range', { a: signed(part.low_c), b: signed(part.high_c) }); }

  // The cards of the scenarios, in the language of the page.
  function buildCards() {
    $('cards-surface').innerHTML = '';
    $('cards-air').innerHTML = '';
    meta.scenarios.forEach(function (s) {
      var card = document.createElement('button');
      card.type = 'button';
      card.className = 'card';
      card.setAttribute('data-scenario', s.id);
      card.setAttribute('aria-pressed', String(state.scenario === s));
      card.innerHTML = '<span class="card-title">' + esc(scenarioTitle(s)) + '</span>' +
        '<span class="card-value">' + scenarioValue(s.inside) + '</span>' +
        '<span class="card-detail">' + esc(t('card.detail', {
          ha: plain(s.area_ha), low: signed(s.inside.low_c), high: signed(s.inside.high_c), around: scenarioValue(s.around)
        })) + '</span>';
      card.addEventListener('click', function () { selectScenario(state.scenario === s ? null : s); });
      $('cards-' + s.model).appendChild(card);
    });
    tint('#cards-surface .card', cooling); // surface and air are two quantities: each list has its own largest
    tint('#cards-air .card', cooling);
  }

  // One outline per distinct area; several scenarios can share it (tree park and lawn on the same car park).
  function drawOutlines() {
    if (layers.outlines) map.removeLayer(layers.outlines);
    layers.outlines = L.layerGroup();
    var groups = {};
    whatIf.outlines = {};
    meta.scenarios.forEach(function (s) {
      // the example "largest car park" is one of the prepared car parks: on the map it is that site, drawn once
      var twin = meta.what_if && s.model === meta.what_if.model && whatIf.sites.some(function (site) {
        var b = site.scenarios[0].bounds, c = [(s.bounds[0][0] + s.bounds[1][0]) / 2, (s.bounds[0][1] + s.bounds[1][1]) / 2];
        return site.p.kind === 'car_park' && Math.abs(site.p.area_ha - s.area_ha) < 0.1 &&
          c[0] > b[0][0] && c[0] < b[1][0] && c[1] > b[0][1] && c[1] < b[1][1];
      });
      if (twin && state.scenario !== s) return;
      var key = s.model + JSON.stringify(s.bounds);
      (groups[key] = groups[key] || []).push(s);
    });
    if (state.scenario && state.scenario.drawn) groups.drawn = [state.scenario];
    // every car park that was prepared; a park has its own shape, and gets an outline here only while its change is shown
    whatIf.sites.forEach(function (site) {
      if (site.p.kind === 'car_park' || (state.scenario && state.scenario.whatIf === site)) groups['site ' + site.p.site] = site.scenarios;
    });
    Object.keys(groups).sort(function (a, b) { return groups[b][0].area_ha - groups[a][0].area_ha; }).forEach(function (key) {
      var here = groups[key], site = here[0].whatIf;
      var showsCells = state.scenario && state.scenario.model === here[0].model;
      // a light casing under the dashes keeps the outline readable on dark red and dark blue
      L.geoJSON(here[0].outline, { pane: 'outlines', interactive: false, style: { color: PAPER, weight: 4.5, opacity: 0.85, fill: false } })
        .addTo(layers.outlines);
      var outline = L.geoJSON(here[0].outline, {
        pane: 'outlines', interactive: !showsCells, bubblingMouseEvents: false,
        style: { color: SCENARIO, weight: 2.5, dashArray: '7 5', fillColor: SCENARIO, fillOpacity: showsCells ? 0 : 0.12 }
      });
      if (!showsCells && site) {
        outline.bindTooltip(function () { return esc(t('whatif.tip', { site: siteLabel(site) })); }, { sticky: true, direction: 'top' });
        outline.bindPopup(function () {
          return '<h4>' + esc(siteLabel(site)) + '</h4><p class="dim">' +
            esc(t('whatif.kind.car_park', { ha: plain(site.p.area_ha), district: site.p.district_name })) + '</p>' + whatIfBlock(site);
        }, { maxWidth: 300 });
      } else if (!showsCells) {
        outline.bindTooltip(function () {
          return esc(t('outline.tip', { titles: here.map(scenarioTitle).join(' / ') }));
        }, { sticky: true, direction: 'top' });
        outline.bindPopup(function () {
          return '<h4>' + esc(t('outline.title', { place: placeName(here[0].place) })) + '</h4><p class="dim">' +
            esc(t('model.' + here[0].model)) + ' · ' + plain(here[0].area_ha) + ' ha</p>' +
            here.map(function (s) {
              return '<p><strong>' + esc(scenarioTitle(s)) + ':</strong> ' + scenarioValue(s.inside) + ' (' + range(s.inside) + ')</p>' +
                '<button class="pick" type="button" data-pick="' + s.id + '">' + esc(t('outline.show')) + '</button>';
            }).join('');
        }, { maxWidth: 300 });
      }
      if (site) whatIf.outlines[site.p.site] = outline;
      outline.addTo(layers.outlines);
    });
    if ($('show-scenarios').checked) layers.outlines.addTo(map);
  }

  // ------------------------------------------------------------------ what if: the prepared sites

  // Each site of data/what_if.geojson with its changes; a change is a scenario like the examples, with its own cells.
  function addWhatIf(collection) {
    collection.features.forEach(function (f) {
      var p = f.properties, b = L.geoJSON(f).getBounds(), site = { p: p, park: null };
      site.scenarios = p.changes.map(function (c) {
        return {
          id: c.id, whatIf: site, cover: c.cover, model: meta.what_if.model, place: meta.what_if.place, area_ha: p.area_ha,
          cells_file: c.cells_file, cell_m: meta.what_if.cell_m, outline: f.geometry,
          bounds: [[b.getSouth(), b.getWest()], [b.getNorth(), b.getEast()]],
          inside: c.inside || null, around: c.around || null, strongest: c.strongest_change_c,
          cells_outside_training_range: c.cells_outside_training_range
        };
      });
      whatIf.sites.push(site);
      whatIf.scenarios = whatIf.scenarios.concat(site.scenarios);
      if (p.kind === 'park') whatIf.ofPark[p.name] = site;
    });
  }

  function changeOf(site, cover) {
    var s = site.scenarios.filter(function (x) { return x.cover === cover; })[0];
    return s && s.inside ? signed(s.inside.change_c) : t('noValue');
  }

  // After the parks and the car parks are on the map: their rows in the tables and their names in the search.
  function listWhatIf() {
    whatIf.sites.forEach(function (site) {
      var p = site.p, car = p.kind === 'car_park';
      (car ? carParkRows : parkRows).push({
        show: function () { showWhatIfSite(site); },
        cells: function () {
          return [siteLabel(site), plain(p.area_ha)].concat(site.scenarios.map(function (s) { return changeOf(site, s.cover); }));
        }
      });
      if (!car) return; // a park is in the search already, and its popup holds the choice
      search.index.push(C.entry([p.name, TEXTS.en.ui['whatif.carpark'].replace('{district}', p.district_name).replace('{n}', p.number)], {
        name: function () { return siteLabel(site); },
        detail: function () { return t('search.kind.carpark', { ha: plain(p.area_ha) }); },
        pick: function () { showWhatIfSite(site); }
      }));
    });
  }

  // What the model says about a site today and after each change, with a button per change that redraws the cells.
  function whatIfBlock(site) {
    var p = site.p, first = site.scenarios[0];
    var html = p.kind === 'car_park' && p.building_share >= 0.4
      ? '<p class="dim">' + esc(t('whatif.building', { share: percent(p.building_share) })) + '</p>' : '';
    if (first.inside) html += '<p>' + esc(t('whatif.today', { before: signed(first.inside.before_c), n: first.inside.cells })) + '</p>';
    site.scenarios.forEach(function (s) {
      var name = t('whatif.to.' + s.cover), text;
      name = name.charAt(0).toUpperCase() + name.slice(1);
      if (s.inside) {
        text = t('whatif.result', {
          after: signed(s.inside.before_c + s.inside.change_c), change: signed(s.inside.change_c),
          low: signed(s.inside.low_c), high: signed(s.inside.high_c)
        }) + (s.inside.low_c < 0 && s.inside.high_c > 0 ? ' ' + t('whatif.zero') : '');
      } else text = t('whatif.noInside', { strongest: signed(s.strongest) });
      html += '<p><strong>' + esc(name) + ':</strong> ' + esc(text) + '</p>' +
        '<button class="pick" type="button" data-pick="' + s.id + '">' + esc(t('outline.show')) + '</button>';
    });
    return html + '<p class="dim">' + esc(t('whatif.foot')) + '</p>';
  }

  // A site picked in a table or in the search: on the map, with its popup open.
  function showWhatIfSite(site) {
    if (state.scenario) selectScenario(null); // while cells are shown the sites do not take clicks
    if (site.park) { showOnMap(site.park, 'show-sites'); return; }
    if (!$('show-scenarios').checked) $('show-scenarios').click();
    showOnMap(whatIf.outlines[site.p.site], 'show-scenarios');
  }

  // While a park's change is shown, the park's own shape would cover the cells: it leaves the map for that time.
  function hidePark(layer) {
    if (whatIf.hidden === layer) return;
    if (whatIf.hidden) layers.siteShapes.addLayer(whatIf.hidden);
    whatIf.hidden = layer;
    if (layer) layers.siteShapes.removeLayer(layer);
  }

  function cellValue(cell, mode) {
    return mode === 'before' ? cell[2] : mode === 'after' ? cell[2] + cell[3] : cell[3];
  }

  function cellText(cell) {
    return t('cell.text', { // the text has its own line break; its values are numbers
      before: signed(cell[2], 2), after: signed(cell[2] + cell[3], 2), change: signed(cell[3], 2),
      low: signed(cell[4], 2), high: signed(cell[5], 2)
    }) + (cell[6] ? '<br>' + esc(t('cell.inside')) : '') + (cell[7] ? '<br>' + esc(t('cell.beyond')) : '');
  }

  // The cell of the shown scenario under a point: its corners are its centre plus and minus u and v.
  function cellAt(latlng) {
    var s = state.scenario, table = s && layers.cells && cellCache[s.id];
    if (!table) return null;
    var u = table.u, v = table.v, det = u[0] * v[1] - u[1] * v[0];
    for (var i = 0; i < table.cells.length; i++) {
      var c = table.cells[i], dx = latlng.lng - c[0], dy = latlng.lat - c[1];
      var a = (dx * v[1] - dy * v[0]) / det, b = (u[0] * dy - u[1] * dx) / det;
      if (Math.abs(a) <= 1 && Math.abs(b) <= 1) return c;
    }
    return null;
  }

  // Without a pointer: the numbers of the cell at the middle of the map, aloud and in its popup.
  function readCell() {
    var centre = map.getCenter(), cell = cellAt(centre);
    if (!cell) { announce(t('cell.none')); return; }
    var text = t('cell.read', {
      before: signed(cell[2], 2), after: signed(cell[2] + cell[3], 2), change: signed(cell[3], 2), low: signed(cell[4], 2), high: signed(cell[5], 2)
    }) + (cell[6] ? ' ' + t('cell.inside') + '.' : '') + (cell[7] ? ' ' + t('cell.beyond') + '.' : '');
    announce(text);
    setMarker(cellValue(cell, state.mode));
    keepClear();
    L.popup({ maxWidth: 260 }).setLatLng(centre).setContent('<p>' + cellText(cell) + '</p>').openOn(map);
  }

  function styleCells() {
    var s = state.scenario;
    if (!s || !layers.cells) return;
    var domain = state.mode === 'change' ? meta.change_domain[s.model] : meta.before_domain[s.model];
    layers.cells.eachLayer(function (layer) {
      var v = cellValue(layer.cell, state.mode), c = colour('diverging', domain, v);
      var faint = state.band !== null && bandOf(v, domain) !== state.band, beyond = layer.cell[7] > 0;
      // a cell where a feature lies beyond the training range has a dark dashed edge: it does not rest on colour
      layer.setStyle({ fillColor: c, color: beyond ? INK : c, weight: beyond ? 1.6 : 0.6, dashArray: beyond ? '3 2' : null,
                       fillOpacity: faint ? 0.12 : 1, opacity: faint ? 0.12 : 1 });
    });
  }

  function showCells(s, table) {
    if (state.scenario !== s) return; // another one was picked while this one loaded
    var renderer = L.canvas({ pane: 'cells' });
    var u = table.u, v = table.v;
    layers.cells = L.featureGroup();
    table.cells.forEach(function (cell) {
      var lon = cell[0], lat = cell[1];
      var ring = [[lat - u[1] - v[1], lon - u[0] - v[0]], [lat + u[1] - v[1], lon + u[0] - v[0]],
                  [lat + u[1] + v[1], lon + u[0] + v[0]], [lat - u[1] + v[1], lon - u[0] + v[0]]];
      var square = L.polygon(ring, { renderer: renderer, weight: 0.6, fillOpacity: 1, bubblingMouseEvents: false });
      square.cell = cell;
      layers.cells.addLayer(square);
    });
    layers.cells.bindTooltip(function (layer) { return cellText(layer.cell); }, { sticky: true, direction: 'top' });
    layers.cells.bindPopup(function (layer) { return '<p>' + cellText(layer.cell) + '</p>'; });
    layers.cells.on('mouseover', function (event) { setMarker(cellValue(event.propagatedFrom.cell, state.mode)); });
    layers.cells.addTo(map);
    styleCells();
    goTo(layers.cells.getBounds(), { padding: [24, 24] });
    noteScenario();
  }

  // The line under the scenario's buttons: what is shown, loading, or that it could not be loaded.
  function noteScenario() {
    var s = state.scenario, note = $('scenario-note');
    if (!s) return;
    if (s.failed) { note.textContent = t('scenario.failed'); return; }
    if (!cellCache[s.id]) { note.textContent = t('scenario.loading'); return; }
    note.innerHTML = t(s.inside ? 'scenario.note' : 'scenario.noteNone', { // the text has its own mark-up; the names are escaped here
      title: esc(scenarioTitle(s)), place: esc(placeName(s.place)), ha: plain(s.area_ha),
      inside: s.inside ? scenarioValue(s.inside) : '', range: s.inside ? range(s.inside) : '',
      around: scenarioValue(s.around), cells: cellCache[s.id].cells.length, m: s.cell_m
    }) + (s.cells_outside_training_range ? esc(t('scenario.beyond', { n: s.cells_outside_training_range })) : '') +
      (s.drawn && s.city === 'zurich' ? ' ' + esc(t('draw.airLabel')) : '') +
      (s.drawn && s.inside ? ' ' + esc(t(s.city === 'zurich' ? 'draw.todayAfterAir' : 'draw.todayAfter',
        { before: signed(s.inside.before_c), after: signed(s.inside.before_c + s.inside.change_c) })) : '') +
      (s.drawn && s.inside && s.inside.low_c < 0 && s.inside.high_c > 0 ? ' ' + esc(t('whatif.zero')) : '') +
      (s.drawn ? ' ' + esc(t(s.city === 'zurich' ? 'draw.airFoot' : 'whatif.foot')) : '');
  }

  function selectScenario(s) {
    state.scenario = s;
    if (layers.cells) { map.removeLayer(layers.cells); layers.cells = null; }
    Array.prototype.forEach.call(document.querySelectorAll('.card'), function (card) {
      card.setAttribute('aria-pressed', String(!!s && card.getAttribute('data-scenario') === s.id));
    });
    $('scenario-legend').hidden = !s;
    $('draw-share').hidden = !(s && s.drawn);
    $('draw-edit').hidden = !(s && s.drawn);
    $('draw-link').hidden = true;
    $('draw-link-status').textContent = '';
    pressOnly($('scenario-legend'), 'data-mode', state.mode);
    map.closePopup();
    hidePark(s && s.whatIf ? s.whatIf.park : null);
    drawOutlines();
    if (!s) { refresh(); return; }
    setRaster(s.model === 'surface' ? 'surface_model' : 'air_night');
    s.failed = false;
    noteScenario();
    $('scenario-legend').scrollIntoView({ block: 'nearest' });
    if (cellCache[s.id]) return showCells(s, cellCache[s.id]);
    getJSON(s.cells_file).then(function (table) {
      cellCache[s.id] = table;
      showCells(s, table);
    }).catch(function () { s.failed = true; noteScenario(); });
  }

  // ------------------------------------------------------------------ draw your own

  // The reader sets corners on the map (a click, a tap, or Enter and the button at the cross in the middle), picks a
  // cover, and site/scenario-worker.js runs site/scenario.js on the shape. The result is a scenario like the prepared
  // ones: its cells on the map, its number with the band in the note. A drawn shape is not written into the address.

  function hectares(ha) { return plain(ha, ha < 1 ? 2 : 1); }

  // Corners are kept to 0.000001° (about 10 cm), so that a link holds exactly the corners that were computed.
  function sixth(v) { return Math.round(v * 1e6) / 1e6; }

  var COVERS = ['trees', 'lawn', 'housing', 'car_park'];
  var MAX_LINK_CORNERS = 400; // over all rings

  // A drawn shape in the address: "draw=trees&corners=16.42,48.26;16.43,48.26;…". Further rings follow after "~",
  // a cut-out as "h:…" and a further part as "p:…"; a link of one ring reads as it did before rings were drawn.
  var RING_MARK = { hole: 'h:', part: 'p:' };
  function drawAddress(s) {
    return '&draw=' + s.cover + '&corners=' + s.rings.map(function (r, k) {
      return (k ? RING_MARK[r.kind] || '' : '') + r.corners.map(function (c) { return c[0] + ',' + c[1]; }).join(';');
    }).join('~');
  }

  // The shape an address asks for: {cover, rings}, false when the address has one that cannot be read, or null.
  function readDrawn(found) {
    if (found.draw === undefined && found.corners === undefined) return null;
    var count = 0;
    var rings = decodeURIComponent(found.corners || '').split('~').map(function (part, k) {
      var kind = k ? (part.slice(0, 2) === 'h:' ? 'hole' : part.slice(0, 2) === 'p:' ? 'part' : null) : 'outer';
      var corners = (k ? part.slice(2) : part).split(';').map(function (pair) {
        var c = pair.split(',').map(Number);
        return c.length === 2 && c.every(isFinite) && Math.abs(c[0]) <= 180 && Math.abs(c[1]) <= 90 ? [sixth(c[0]), sixth(c[1])] : null;
      });
      count += corners.length;
      return kind && corners.length >= 3 && corners.every(function (c) { return c; }) ? { kind: kind, corners: corners } : null;
    });
    var fine = COVERS.indexOf(found.draw) >= 0 && count <= MAX_LINK_CORNERS && rings.every(function (r) { return r; });
    return fine ? { cover: found.draw, rings: rings } : false;
  }

  // The status line under the button and the line in the bar on the map: kept as text keys, so they follow the language.
  function drawSay(key, values) {
    draw.status = key ? { key: key, values: values || {} } : null;
    writeDraw();
  }

  function sayDraw(said) {
    if (!said) return '';
    return t(said.key, typeof said.values === 'function' ? said.values() : said.values);
  }

  function writeDraw() {
    if (!$('draw-status')) return;
    $('draw-status').textContent = sayDraw(draw.status);
    // while drawing, the bar first says which city's model the shape goes to
    // The bar stays small, for a phone: the instructions until the first corner is set (or the reason a shape was
    // refused), then only the city, the ring being drawn and its corners. The buttons for cut-outs and further parts
    // show once the ring has three corners.
    var first = !allCorners().length;
    $('draw-hint').textContent = draw.on ? t('draw.mode.' + draw.place) + ' ' + (draw.why ? sayDraw(draw.why) + ' ' : first ? t('draw.hint') + ' ' : '') +
      (draw.rings.length > 1 ? t('draw.drawing', { ring: ringName(draw.active) }) + ' ' : '') + t('draw.count', { n: ring().corners.length })
      : sayDraw(draw.status);
    var closed = draw.on && ring().corners.length >= 3;
    $('draw-hole').hidden = !closed;
    $('draw-part').hidden = !closed;
  }

  // The shape being drawn is a list of rings: its outline, and any cut-out areas and further parts, each with its
  // corners. New corners go to the ring being drawn (`draw.active`). Every ring is redrawn with every change; its
  // corners are markers. While corners are set, a corner of any ring can be dragged, or reached with Tab and moved
  // with the arrow keys (Delete removes it, + adds one after it); a small circle halfway along each edge adds a corner
  // there. Undo takes back the last change of any kind.
  // While corners are set, the worker already fetches the model and the tiles around them (half a second after the
  // last change): the reader spends that time drawing, and less is left to load at "Done".
  function ring() { return draw.rings[draw.active]; }
  function allCorners(rings) { return [].concat.apply([], (rings || draw.rings).map(function (r) { return r.corners; })); }
  function copyRings(rings) { return rings.map(function (r) { return { kind: r.kind, corners: r.corners.map(function (c) { return c.slice(); }) }; }); }

  function warmSoon() {
    if (!draw.worker || !draw.on) return;
    clearTimeout(draw.warmTimer);
    draw.warmTimer = setTimeout(function () {
      var corners = allCorners();
      if (draw.on && corners.length) draw.worker.postMessage({ warm: corners.map(function (c) { return c.slice(); }), city: draw.place });
    }, 500);
  }

  function drawOutline() {
    warmSoon();
    if (draw.layer) draw.layer.clearLayers(); else draw.layer = L.layerGroup().addTo(map);
    var latlngs = draw.rings.map(function (r) { return r.corners.map(function (c) { return [c[1], c[0]]; }); });
    var closed = latlngs.filter(function (r) { return r.length >= 3; });
    if (closed.length) { // filled even-odd, as the model fills the rings: a cut-out stays open
      L.polygon(closed, { pane: 'drawing', stroke: false, fillColor: SCENARIO, fillOpacity: 0.15, interactive: false }).addTo(draw.layer);
    }
    latlngs.forEach(function (points, k) {
      if (points.length < 2) return;
      var line = points.concat(points.length >= 3 ? [points[0]] : []), hole = draw.rings[k].kind === 'hole';
      // a light casing under the line, as under the outlines of the sites; a cut-out's line is dashed
      L.polyline(line, { pane: 'drawing', color: PAPER, weight: 6, opacity: 0.85, interactive: false }).addTo(draw.layer);
      L.polyline(line, { pane: 'drawing', color: SCENARIO, weight: 3, dashArray: hole ? '6 5' : null, interactive: false }).addTo(draw.layer);
    });
    if (!draw.on) {
      allCorners().forEach(function (c) {
        L.circleMarker([c[1], c[0]], { pane: 'drawing', radius: 5, color: PAPER, weight: 2, fillColor: SCENARIO, fillOpacity: 1, interactive: false })
          .addTo(draw.layer);
      });
    }
  }

  function markerOf(k, i) { return draw.markers.filter(function (m) { return m.ring === k && m.corner === i; })[0]; }

  function drawLayer(focus) {
    drawOutline();
    if (draw.handles) draw.handles.clearLayers(); else draw.handles = L.layerGroup().addTo(map);
    draw.markers = [];
    if (!draw.on) return;
    var s = draw.selected;
    if (s && (!draw.rings[s.ring] || s.corner >= draw.rings[s.ring].corners.length)) draw.selected = null;
    draw.rings.forEach(function (r, k) { r.corners.forEach(function (c, i) { draw.markers.push(cornerMarker(c, k, i)); }); });
    midpoints();
    selectCorner(draw.selected, false);
    var f = focus && markerOf(focus.ring, focus.corner);
    if (f) f.getElement().focus({ preventScroll: true });
  }

  function cornerLabel(k, i) {
    return t('draw.cornerLabel', { n: i + 1, of: draw.rings[k].corners.length }) + (draw.rings.length > 1 ? ', ' + ringName(k) : '');
  }

  // "the outline", "cut-out 1", "part 2": what a ring is, for the bar and for a screen reader
  function ringName(k) {
    var kind = draw.rings[k].kind, n = 0;
    for (var j = 0; j <= k; j++) if (draw.rings[j].kind === kind) n++;
    return t('draw.ring.' + kind, { n: kind === 'part' ? n + 1 : n });
  }

  function cornerMarker(c, k, i) {
    var marker = L.marker([c[1], c[0]], {
      pane: 'corners', draggable: true, keyboard: true, autoPanOnFocus: false,
      icon: L.divIcon({ className: 'corner' + (draw.rings[k].kind === 'hole' ? ' corner-hole' : ''), iconSize: [44, 44], html: '<span></span>' })
    }).addTo(draw.handles);
    marker.ring = k;
    marker.corner = i;
    var el = marker.getElement(), at = { ring: k, corner: i }, corners = draw.rings[k].corners;
    el.setAttribute('aria-label', cornerLabel(k, i));
    marker.on('dragstart', function () { draw.dragging = true; remember(); selectCorner(at, false); });
    marker.on('drag', function () {
      var ll = marker.getLatLng();
      corners[i] = [ll.lng, ll.lat];
      drawOutline();
    });
    marker.on('dragend', function () {
      var ll = marker.getLatLng(), kept = document.activeElement === el;
      draw.dragging = false;
      corners[i] = [sixth(ll.lng), sixth(ll.lat)];
      afterEdit(kept ? at : undefined);
      announce(t('draw.cornerMoved', { n: i + 1 }));
    });
    marker.on('click', function () { selectCorner(at, true); });
    el.addEventListener('focus', function () { if (!sameCorner(draw.selected, at)) selectCorner(at, true); });
    el.addEventListener('keydown', function (event) {
      var step = event.shiftKey ? 1 : 5, moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
      if (moves[event.key]) { event.preventDefault(); event.stopPropagation(); moveCorner(at, moves[event.key]); }
      else if (event.key === 'Delete' || event.key === 'Backspace') { event.preventDefault(); deleteCorner(at); }
      else if (event.key === '+' || event.key === 'Insert') { event.preventDefault(); insertCorner(k, i + 1, null); }
    });
    return marker;
  }

  function sameCorner(a, b) { return !!a && !!b && a.ring === b.ring && a.corner === b.corner; }

  function midpoints() {
    draw.rings.forEach(function (r, k) {
      var n = r.corners.length;
      for (var i = 0; i < n; i++) {
        if (i === n - 1 && n < 3) break; // the closing edge only once the ring is closed
        var a = r.corners[i], b = r.corners[(i + 1) % n];
        var pa = map.latLngToContainerPoint([a[1], a[0]]), pb = map.latLngToContainerPoint([b[1], b[0]]);
        if (pa.distanceTo(pb) < 48) continue; // too short: the circle would lie on the corners
        var handle = L.marker(map.containerPointToLatLng(pa.add(pb).divideBy(2)), {
          pane: 'corners', draggable: true, keyboard: false,
          icon: L.divIcon({ className: 'corner-mid', iconSize: [32, 32], html: '<span></span>' })
        }).addTo(draw.handles);
        handle.getElement().setAttribute('aria-hidden', 'true'); // without a pointer, + on a corner does the same
        (function (at, handle) {
          handle.on('click', function () { insertCorner(k, at, handle.getLatLng()); });
          handle.on('dragend', function () { insertCorner(k, at, handle.getLatLng()); });
        })(i + 1, handle);
      }
    });
  }

  function selectCorner(at, say) {
    draw.selected = at || null;
    draw.markers.forEach(function (m) { m.getElement().classList.toggle('selected', sameCorner(draw.selected, { ring: m.ring, corner: m.corner })); });
    $('draw-delete').hidden = !draw.selected; // only while a corner is selected: the bar stays small
    $('draw-insert').hidden = !draw.selected;
    if (say && draw.selected) {
      announce(t('draw.cornerSelected', { n: at.corner + 1, of: draw.rings[at.ring].corners.length }) +
               (draw.rings.length > 1 ? ' ' + ringName(at.ring) + '.' : ''));
    }
  }

  function remember() {
    draw.history.push({ rings: copyRings(draw.rings), active: draw.active });
    if (draw.history.length > 200) draw.history.shift();
  }

  function afterEdit(focus) {
    draw.why = null;
    drawLayer(focus);
    writeDraw();
  }

  function moveCorner(at, by) {
    remember();
    var corners = draw.rings[at.ring].corners, c = corners[at.corner];
    var ll = map.containerPointToLatLng(map.latLngToContainerPoint([c[1], c[0]]).add(by));
    corners[at.corner] = [sixth(ll.lng), sixth(ll.lat)];
    markerOf(at.ring, at.corner).setLatLng([corners[at.corner][1], corners[at.corner][0]]);
    drawOutline();
    draw.handles.eachLayer(function (layer) { if (draw.markers.indexOf(layer) < 0) draw.handles.removeLayer(layer); });
    midpoints();
    map.panInside(L.latLng(corners[at.corner][1], corners[at.corner][0]), { padding: [60, 60] });
    writeDraw();
  }

  function deleteCorner(at) {
    if (!at || !draw.rings[at.ring] || at.corner >= draw.rings[at.ring].corners.length) return;
    remember();
    var m = markerOf(at.ring, at.corner), keyboard = m && document.activeElement === m.getElement();
    var corners = draw.rings[at.ring].corners;
    corners.splice(at.corner, 1);
    if (!corners.length && draw.rings.length > 1) { // an empty cut-out or part goes; the outline stays
      draw.rings.splice(at.ring, 1);
      draw.active = Math.min(draw.active, draw.rings.length - 1);
      draw.selected = null;
    } else {
      draw.selected = corners.length ? { ring: at.ring, corner: Math.min(at.corner, corners.length - 1) } : null;
    }
    afterEdit(keyboard && draw.selected ? draw.selected : undefined);
    announce(t('draw.cornerDeleted', { n: corners.length }));
  }

  // A new corner in ring k at position `at`: at `latlng`, or halfway to the next corner.
  function insertCorner(k, at, latlng) {
    var corners = draw.rings[k] && draw.rings[k].corners, n = corners ? corners.length : 0;
    if (!n) return;
    remember();
    var keyboard = draw.markers.some(function (m) { return document.activeElement === m.getElement(); }) ||
      document.activeElement === $('draw-insert');
    if (!latlng) {
      var a = corners[(at - 1 + n) % n], b = corners[at % n];
      var pa = map.latLngToContainerPoint([a[1], a[0]]), pb = map.latLngToContainerPoint([b[1], b[0]]);
      latlng = map.containerPointToLatLng(n > 1 ? pa.add(pb).divideBy(2) : pa.add([24, 0]));
    }
    corners.splice(at, 0, [sixth(latlng.lng), sixth(latlng.lat)]);
    draw.selected = { ring: k, corner: at };
    afterEdit(keyboard ? draw.selected : undefined);
    announce(t('draw.cornerAdded', { n: at + 1, of: corners.length }));
  }

  // "Cut out an area" and "Add another part": the ring being drawn is closed, and corners go to a new one.
  function newRing(kind) {
    if (ring().corners.length < 3) { draw.why = { key: 'draw.why.corners', values: {} }; writeDraw(); announce(sayDraw(draw.why)); return; }
    remember();
    draw.rings.push({ kind: kind, corners: [] });
    draw.active = draw.rings.length - 1;
    draw.selected = null;
    afterEdit();
    announce(t('draw.started.' + kind));
    map.getContainer().focus({ preventScroll: true });
  }

  function chosenCover() {
    var picked = document.querySelector('input[name="draw-cover"]:checked');
    return picked ? picked.value : 'trees';
  }

  // Rings to begin with: none for a new shape, those of a shape whose files could not be loaded, or those of the
  // drawn shape on the map when its corners are changed (Cancel then brings its result back).
  function startDraw(rings) {
    if (!draw.worker) return;
    if (state.scenario) selectScenario(null);
    map.closePopup();
    draw.job++; // a computation still running is no longer waited for
    draw.pending = null;
    draw.on = true;
    draw.why = null;
    draw.rings = copyRings(Array.isArray(rings) ? rings : draw.retry || [{ kind: 'outer', corners: [] }]);
    draw.active = draw.rings.length - 1;
    draw.retry = null;
    draw.history = [];
    draw.selected = null;
    var corners = allCorners();
    // the city the map shows, or that of the corners to begin with: its model computes the shape
    draw.place = corners.length ? cityOf(corners) : DRAW_CITIES[state.city] ? state.city : 'vienna';
    setSheet(false);
    $('app').classList.add('drawing'); // on a phone the map takes the whole screen while corners are set
    map.invalidateSize();
    map.doubleClickZoom.disable();
    $('draw-bar').classList.remove('busy');
    $('draw-bar').hidden = false;
    draw.worker.postMessage({ warm: [], city: draw.place }); // the model, while the first corners are set
    drawSay(null);
    // every corner in reach: clear of the colour scale above and of the bar below. Without animation, fitBounds also
    // ends a flight to the last result, which would otherwise end by moving the corners away under the pointer.
    // (map.stop() would not do: in the middle of a flight it starts a zoom animation of its own.)
    if (corners.length) {
      map.fitBounds(L.latLngBounds(corners.map(function (c) { return [c[1], c[0]]; })), {
        paddingTopLeft: [60, legendBottom() + 40], paddingBottomRight: [60, $('draw-bar').offsetHeight + 70], animate: false
      });
    } else { // a new shape begins on a still map: a flight still under way would carry the first corners off
      map.setView(map.getCenter(), Math.round(map.getZoom() * 4) / 4, { animate: false });
    }
    drawLayer();
    writeDraw();
    map.getContainer().focus({ preventScroll: true });
  }

  function editDrawn() {
    var s = state.scenario;
    if (!s || !s.drawn) return;
    draw.editing = s;
    each('input[name="draw-cover"]', function (input) { input.checked = input.value === s.cover; });
    startDraw(s.rings);
  }

  function addCorner(latlng) {
    remember();
    ring().corners.push([sixth(latlng.lng), sixth(latlng.lat)]);
    draw.why = null;
    drawLayer();
    writeDraw();
    announce(t('draw.corner', { n: ring().corners.length }));
  }

  function undoCorner() {
    if (!draw.history.length) return;
    var last = draw.history.pop();
    draw.rings = last.rings;
    draw.active = last.active;
    afterEdit();
    announce(t('draw.undone', { n: ring().corners.length }));
  }

  function stopDraw() {
    draw.on = false;
    $('app').classList.remove('drawing');
    map.invalidateSize();
    map.doubleClickZoom.enable();
    $('draw-bar').hidden = true;
    if (draw.layer) draw.layer.clearLayers();
    if (draw.handles) draw.handles.clearLayers();
    draw.markers = [];
  }

  function cancelDraw() {
    var back = draw.editing;
    draw.job++;
    draw.pending = null;
    draw.editing = null;
    stopDraw();
    drawSay('draw.cancelled');
    announce(t('draw.cancelled'));
    if (back) selectScenario(back); // the shape whose corners were being changed, as it was
    $('draw-start').focus({ preventScroll: true });
  }

  function finishDraw() { computeDrawn(draw.rings, chosenCover(), false, draw.place); }

  // The city whose model a shape goes to: Zurich (the night air) where its first corner lies in Zurich's box,
  // Vienna (the surface by day) otherwise. Links from before Zurich could be drawn name no city and are Vienna's.
  function cityOf(corners) {
    var z = cities.zurich, c = corners[0] && typeof corners[0][0] !== 'number' ? allCorners(corners)[0] : corners[0];
    return z && c && z.contains(L.latLng(c[1], c[0])) ? 'zurich' : 'vienna';
  }

  // A shape from the corners just set, or from a link: checked, then handed to the worker.
  function computeDrawn(rings, cover, fromLink, place) {
    place = DRAW_CITIES[place] ? place : 'vienna';
    var shape = S.drawnShape(rings, draw.cityRings[place], null, DRAW_CITIES[place].zone);
    if (!shape.ok) {
      var area = shape.area_ha;
      var why = { key: 'draw.why.' + shape.reason, values: function () {
        return { ha: missing(area) ? '' : hectares(area), min: plain(S.LIMITS.min_ha), max: plain(S.LIMITS.max_ha, 0),
                 city: t('city.' + place) };
      } };
      if (fromLink) {
        drawSay('draw.linkBad', function () { return { why: sayDraw(why) }; });
        announce(sayDraw(draw.status));
        return;
      }
      draw.why = why;
      writeDraw();
      announce(sayDraw(draw.why));
      return;
    }
    var job = { id: ++draw.job, rings: copyRings(rings), cover: cover, place: place, started: Date.now() };
    draw.rings = copyRings(job.rings);
    draw.active = draw.rings.length - 1;
    draw.place = place;
    $('draw-bar').hidden = false;
    draw.pending = job;
    draw.on = false; // no more corners; the bar stays for the progress, with its cancel button
    $('app').classList.remove('drawing');
    map.invalidateSize();
    map.doubleClickZoom.enable();
    $('draw-bar').classList.add('busy');
    $('draw-cancel').focus({ preventScroll: true });
    drawLayer();
    progress({ stage: 'model' });
    draw.worker.postMessage({ id: job.id, shape: job.rings, cover: job.cover, city: place });
  }

  function progress(p) {
    var mb = function (b) { return plain(b / 1e6, 1); };
    if (p.stage === 'tiles' && p.done < p.total) drawSay('draw.progress.tiles', { done: mb(p.done), total: mb(p.total) });
    else drawSay(p.stage === 'model' ? 'draw.progress.model' : 'draw.progress.cells');
  }

  function drawnScenario(job, result) {
    var sum = result.summary, all = allCorners(job.rings);
    var lons = all.map(function (c) { return c[0]; }), lats = all.map(function (c) { return c[1]; });
    var part = function (x) {
      return x ? { change_c: x.mean_change_c, low_c: x.mean_low_c, high_c: x.mean_high_c, before_c: x.before_c, cells: x.cells } : null;
    };
    var air = job.place === 'zurich'; // Zurich: the night air, as the air examples on the map
    return {
      id: 'drawn-' + (++draw.count), number: draw.count, drawn: true, cover: job.cover, city: job.place,
      model: air ? 'air' : meta.what_if ? meta.what_if.model : 'surface',
      place: air ? 'Zurich' : meta.what_if ? meta.what_if.place : 'Vienna', area_ha: sum.area_ha,
      cell_m: result.table.cell_m, outline: outlineOf(job.rings),
      bounds: [[Math.min.apply(null, lats), Math.min.apply(null, lons)], [Math.max.apply(null, lats), Math.max.apply(null, lons)]],
      inside: part(sum.inside), around: part(sum.around), cells_outside_training_range: sum.cells_outside_training_range,
      rings: job.rings
    };
  }

  // The rings as a GeoJSON MultiPolygon: each part with the cut-outs whose first corner lies in it.
  function outlineOf(rings) {
    var close = function (r) { return r.corners.concat([r.corners[0]]); };
    var polygons = rings.filter(function (r) { return r.kind !== 'hole'; }).map(function (r) { return [close(r)]; });
    rings.filter(function (r) { return r.kind === 'hole'; }).forEach(function (h) {
      var c = h.corners[0];
      var home = polygons.filter(function (p) { return L.polygon(p[0].map(function (q) { return [q[1], q[0]]; })).getBounds().contains([c[1], c[0]]); })[0];
      (home || polygons[0]).push(close(h));
    });
    return { type: 'MultiPolygon', coordinates: polygons };
  }

  function fromWorker(event) {
    var m = event.data, job = draw.pending;
    if (!job || m.id !== job.id || job.id !== draw.job) return; // an answer to a shape that was given up
    if (m.progress) { progress(m.progress); return; }
    draw.pending = null;
    stopDraw();
    if (m.error) {
      if (m.error === 'load') draw.retry = job.rings;
      if (m.error === 'nogzip') $('draw-start').disabled = true; // trying again would end the same way
      drawSay('draw.failed.' + (m.error === 'shape' ? 'run' : m.error));
      announce(sayDraw(draw.status));
      $('draw-start').focus({ preventScroll: true });
      return;
    }
    if (!m.result.table.cells.length) {
      draw.retry = job.rings;
      drawSay('draw.empty');
      announce(sayDraw(draw.status));
      return;
    }
    draw.editing = null;
    var s = drawnScenario(job, m.result), seconds = (Date.now() - job.started) / 1000;
    cellCache[s.id] = m.result.table;
    draw.results.unshift(s);
    renderDrawnTable();
    drawSay('draw.ready', function () { return { title: scenarioTitle(s), s: plain(seconds, 1) }; });
    announce(sayDraw(draw.status));
    selectScenario(s);
  }

  // A shape from a link: computed again, as if it had just been drawn.
  function openDrawn(asked) {
    if (asked === false) { drawSay('draw.linkBroken'); announce(t('draw.linkBroken')); return; }
    if (!draw.worker) return; // the status line says why already
    var s = state.scenario;
    if (s && s.drawn && s.cover === asked.cover && JSON.stringify(s.rings) === JSON.stringify(asked.rings)) return;
    if (draw.pending && draw.pending.cover === asked.cover && JSON.stringify(draw.pending.rings) === JSON.stringify(asked.rings)) return;
    if (s) selectScenario(null);
    if (draw.on) stopDraw();
    each('input[name="draw-cover"]', function (input) { input.checked = input.value === asked.cover; });
    computeDrawn(asked.rings, asked.cover, true, cityOf(asked.rings));
    goTo(L.latLngBounds(allCorners(asked.rings).map(function (c) { return [c[1], c[0]]; })), { padding: [40, 40] });
  }

  // The link of the drawn shape on the map: to the clipboard, and into the field below the button in any case.
  function shareDrawn() {
    writeAddress();
    var link = location.href, field = $('draw-link');
    field.value = link;
    field.hidden = false;
    var said = function (key) { $('draw-link-status').textContent = t(key); announce(t(key)); };
    var byHand = function () { field.focus(); field.select(); said('draw.copyHand'); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(link).then(function () { said('draw.copied'); }, byHand);
    else byHand();
  }

  function wireDraw(boundary) {
    boundary.features.forEach(function (f) { // each city's line, for the check that every corner lies inside it
      var name = f.properties.name.toLowerCase();
      if (DRAW_CITIES[name]) draw.cityRings[name] = f.geometry.type === 'Polygon' ? f.geometry.coordinates[0] : f.geometry.coordinates[0][0];
    });
    map.createPane('drawing').style.zIndex = 440;
    try { draw.worker = window.Worker && S && draw.cityRings.vienna ? new Worker('scenario-worker.js') : null; } catch (e) { draw.worker = null; }
    if (!draw.worker) { $('draw-start').disabled = true; drawSay('draw.noWorker'); return; }
    draw.worker.onmessage = fromWorker;
    draw.worker.onerror = function (event) {
      event.preventDefault();
      if (draw.pending) fromWorker({ data: { id: draw.pending.id, error: 'run' } });
    };
    $('draw-start').addEventListener('click', function () { draw.editing = null; startDraw(); });
    $('draw-edit').addEventListener('click', editDrawn);
    $('draw-delete').addEventListener('click', function () { deleteCorner(draw.selected); });
    $('draw-insert').addEventListener('click', function () { if (draw.selected) insertCorner(draw.selected.ring, draw.selected.corner + 1, null); });
    $('draw-hole').addEventListener('click', function () { newRing('hole'); });
    $('draw-part').addEventListener('click', function () { newRing('part'); });
    $('draw-add').addEventListener('click', function () { addCorner(map.getCenter()); });
    $('draw-undo').addEventListener('click', undoCorner);
    $('draw-done').addEventListener('click', finishDraw);
    $('draw-cancel').addEventListener('click', cancelDraw);
    $('draw-share').addEventListener('click', shareDrawn);
    $('cell-read').addEventListener('click', readCell);
    each('input[name="draw-cover"]', function (input) {
      input.addEventListener('change', function () {
        var s = state.scenario;
        if (!draw.on && s && s.drawn && input.checked && input.value !== s.cover) computeDrawn(s.rings, input.value, false, s.city);
      });
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && (draw.on || draw.pending)) { event.preventDefault(); cancelDraw(); }
    });
  }

  // ------------------------------------------------------------------ the address: layer, scenario and view, to pass on

  // English is the page as it comes and is not written into the address: links from before still say the same.
  function writeAddress() {
    var language = state.lang === 'en' ? '' : 'lang=' + state.lang;
    if (!started) { // no map yet: only the language can be kept
      if (language || /(^#|&)lang=/.test(location.hash)) history.replaceState(null, '', language ? '#' + language : location.pathname + location.search);
      return;
    }
    var centre = map.getCenter();
    history.replaceState(null, '', '#' + (language ? language + '&' : '') + 'layer=' + state.raster +
      (state.scenario && !state.scenario.drawn ? '&scenario=' + state.scenario.id : '') +
      (state.scenario && state.scenario.drawn ? drawAddress(state.scenario) : '') +
      '&at=' + map.getZoom() + '/' + centre.lat.toFixed(4) + '/' + centre.lng.toFixed(4));
  }

  // What an address asks for, as far as it names things this page has.
  function readAddress() {
    var found = {};
    location.hash.slice(1).split('&').forEach(function (part) {
      var at = part.indexOf('=');
      if (at > 0) found[part.slice(0, at)] = part.slice(at + 1);
    });
    var view = (found.at || '').split('/').map(Number);
    var known = found.layer === 'none' || Object.prototype.hasOwnProperty.call(RASTERS, found.layer);
    return {
      lang: LANGUAGES.indexOf(found.lang) >= 0 ? found.lang : null,
      layer: known ? found.layer : null,
      scenario: meta && allScenarios().filter(function (s) { return s.id === decodeURIComponent(found.scenario || ''); })[0] || null,
      drawn: readDrawn(found),
      view: view.length === 3 && view.every(isFinite) && Math.abs(view[1]) <= 85 && Math.abs(view[2]) <= 180 ? view : null
    };
  }

  function follow(address) {
    chooseRaster(address.layer || state.raster);
    if (address.view) {
      map.setView([address.view[1], address.view[2]], Math.max(8, Math.min(18, address.view[0])), { animate: false });
    }
    if (address.scenario) selectScenario(address.scenario);
    if (address.drawn !== null && address.drawn !== undefined) openDrawn(address.drawn);
  }

  // ------------------------------------------------------------------ wiring

  // The words on the handle say what a press does; a state read out with them ("Back to the map, expanded")
  // would say the opposite.
  function setSheet(open) {
    if (open && !$('app').classList.contains('sheet-open')) map.closePopup(); // on the little map left over it would lie under the scale
    $('app').classList.toggle('sheet-open', open);
    $('sheet-toggle-text').textContent = t(open ? 'sheet.close' : 'sheet.open');
    map.invalidateSize();
  }

  function toggleLayer(checkboxId, name, legendId) {
    $(checkboxId).addEventListener('change', function (event) {
      var layer = layers[name];
      if (layer) { if (event.target.checked) layer.addTo(map); else map.removeLayer(layer); }
      if (legendId) $(legendId).hidden = !event.target.checked;
      refresh(); // without a layer the scale is that of the stations, as long as they are shown
    });
  }

  function start(parts) {
    meta = parts[0];
    meta.ramps.diverging.forEach(function (hex, i) {
      var key = rgbKey(parseInt(hex.substr(1, 2), 16), parseInt(hex.substr(3, 2), 16), parseInt(hex.substr(5, 2), 16));
      if (lookup[key] === undefined) lookup[key] = i;
    });

    map = L.map('map', { minZoom: 8, maxZoom: 18, zoomSnap: 0.25 });
    map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19 }).addTo(map);
    L.control.scale({ imperial: false }).addTo(map);
    // the corners of a shape being drawn come first, so that Tab from the map reaches them before any shape on it
    [['corners', 650], ['mask', 340], ['raster', 350], ['cells', 405], ['sites', 410], ['outlines', 420], ['points', 430]].forEach(function (pane) {
      map.createPane(pane[0]).style.zIndex = pane[1];
    });
    map.fitBounds(L.latLngBounds(meta.rasters.surface_observed.bounds));

    addLimits(parts[1]);
    if (parts[5]) addWhatIf(parts[5]);
    Object.keys(cities).forEach(function (view) { // before the parks: a city's own name comes first in the search
      search.index.push(C.entry([TEXTS.en.ui['city.' + view], TEXTS.de.ui['city.' + view]], {
        name: function () { return t('city.' + view); },
        detail: function () { return t('search.kind.city'); },
        pick: function () { showCity(view); }
      }));
    });
    addSites(parts[2]);
    addStations(parts[3], parts[4]);
    listWhatIf();
    meta.scenarios.forEach(function (s) {
      search.index.push(C.entry([s.title, TEXTS.de.names.scenarios[s.id] || s.title], {
        name: function () { return scenarioTitle(s); },
        detail: function () { return t('search.kind.scenario', { place: placeName(s.place) }) + ' · ' + t('model.' + s.model); },
        pick: function () { setSheet(false); selectScenario(s); }
      }));
    });
    drawOutlines();
    writeMap();
    tint('.tile', cooling);

    wireDraw(parts[1]); // before the address is followed: it may hold a drawn shape
    var address = readAddress();
    follow(address);
    if (!address.view && !address.scenario && !address.drawn) map.fitBounds(cities.vienna, Object.assign({ animate: false }, underLegend()));
    started = true;
    markCity();
    labelMap();
    $('load-error').hidden = true;
    writeAddress();
    ['table-sites', 'table-stations', 'table-sensors', 'table-carparks', 'table-parks', 'table-drawn'].forEach(function (id) {
      $(id).addEventListener('click', function (event) {
        var i = event.target.getAttribute('data-row');
        if (i === null) return;
        var row = tables[id][i];
        if (row.show) row.show(); else showOnMap(row.layer, row.toggle);
      });
    });

    Array.prototype.forEach.call(document.querySelectorAll('input[name="raster"]'), function (radio) {
      radio.addEventListener('change', function () { chooseRaster(radio.value); });
    });
    $('opacity').addEventListener('input', paintRaster);
    toggleLayer('show-sites', 'sites', 'sites-legend');
    toggleLayer('show-stations', 'stations', 'stations-legend');
    toggleLayer('show-scenarios', 'outlines');
    $('stations-legend').addEventListener('click', function (event) {
      var window = event.target.getAttribute('data-window');
      if (window) setWindow(window);
    });
    $('scenario-legend').addEventListener('click', function (event) {
      var mode = event.target.getAttribute('data-mode');
      if (!mode) return;
      state.mode = mode;
      pressOnly($('scenario-legend'), 'data-mode', mode);
      refresh();
    });
    $('scenario-clear').addEventListener('click', function () { selectScenario(null); });
    $('legend-bands').addEventListener('click', function (event) {
      var band = event.target.getAttribute('data-band');
      if (band !== null) pickBand(Number(band));
    });
    $('legend-all').addEventListener('click', function () {
      var button = $('legend-bands').children[state.band];
      pickBand(state.band);
      button.focus(); // "Show all" is gone now: the focus goes back to where it came from
    });
    document.addEventListener('click', function (event) {
      var view = event.target.getAttribute && event.target.getAttribute('data-view');
      if (view && cities[view]) showCity(view);
      var pick = event.target.getAttribute && event.target.getAttribute('data-pick');
      if (pick) selectScenario(allScenarios().filter(function (s) { return s.id === pick; })[0]);
    });

    map.on('zoomend', function () {
      updateCrisp();
      labelStations();
      if (!draw.on || draw.dragging) return; // the circles on the edges follow the zoom; a corner in focus keeps it
      var focused = draw.markers.map(function (m) { return m.getElement(); }).indexOf(document.activeElement);
      drawLayer(focused >= 0 ? focused : undefined);
    });
    map.on('moveend', function () { writeAddress(); markCity(); });
    map.on('click', function (event) { if (draw.on) addCorner(event.latlng); else readAt(event.latlng); });
    // Without a pointer: with the map in focus the arrow keys move it, and Enter reads the value at its middle,
    // where a cross stands as long as the keyboard is on the map.
    map.getContainer().addEventListener('keydown', function (event) {
      if (event.key !== 'Enter' || event.target !== map.getContainer()) return;
      event.preventDefault();
      if (draw.on) { addCorner(map.getCenter()); return; }
      if (state.scenario && layers.cells) { readCell(); return; }
      if (!readAt(map.getCenter(), 'read.centre')) announce(t(RASTERS[state.raster] ? 'read.nothing' : 'read.noLayer'));
    });
    var pending = null, queued = false;
    map.on('mousemove', function (event) {
      pending = event.latlng;
      if (queued) return;
      queued = true;
      requestAnimationFrame(function () {
        queued = false;
        var hit = sample(pending);
        $('readout').textContent = readoutText(hit) || idleText();
        setMarker(hit ? hit.value : null);
      });
    });
    map.on('mouseout', clearReading);
    // on a phone a popup needs the map's full height: the sheet goes back down
    map.on('popupopen', function (event) {
      if ($('app').classList.contains('sheet-open')) setSheet(false);
      var close = event.popup.getElement().querySelector('.leaflet-popup-close-button');
      if (close) close.setAttribute('aria-label', t('popup.close'));
    });
    wireSearch();

    $('sheet-toggle').addEventListener('click', function () { setSheet(!$('app').classList.contains('sheet-open')); });
    window.addEventListener('resize', function () { map.invalidateSize(); });
  }

  // ------------------------------------------------------------------ the language of the page

  // index.html is the English page. What it says is kept, so that the page can go back to it.
  function rememberEnglish() {
    each('[data-i18n]', function (el) { english.page[el.getAttribute('data-i18n')] = el.innerHTML; });
    ['aria-label', 'placeholder'].forEach(function (name) {
      each('[data-i18n-' + name + ']', function (el) {
        english.attributes.push({ el: el, name: name, key: el.getAttribute('data-i18n-' + name), text: el.getAttribute(name) });
      });
    });
    each('[data-n]', function (el) { if (!el.closest('[data-i18n]')) english.numbers.push({ el: el, text: el.textContent }); });
    english.description = document.querySelector('meta[name="description"]').getAttribute('content');
  }

  // The texts of index.html in the language of the page. A German text has no numbers of the results in it:
  // each <span data-n> takes the number of the English text it stands for, written the German way.
  function writePage() {
    var other = state.lang === 'en' ? null : TEXTS[state.lang];
    each('[data-i18n]', function (el) {
      var key = el.getAttribute('data-i18n'), source = english.page[key];
      if (!other || other.page[key] === undefined) { el.innerHTML = source; return; }
      var numbers = {}, holder = document.createElement('div');
      holder.innerHTML = source;
      each('[data-n]', function (n) { numbers[n.getAttribute('data-n')] = n.textContent; }, holder);
      el.innerHTML = other.page[key];
      each('[data-n]', function (n) { n.textContent = C.pageNumber(numbers[n.getAttribute('data-n')] || '', state.lang); }, el);
    });
    english.attributes.forEach(function (a) {
      a.el.setAttribute(a.name, other && other.attributes[a.key] !== undefined ? other.attributes[a.key] : a.text);
    });
    english.numbers.forEach(function (n) { n.el.textContent = C.pageNumber(n.text, state.lang); });
    document.documentElement.lang = state.lang;
    document.title = document.querySelector('h1').textContent;
    document.querySelector('meta[name="description"]').setAttribute('content', other ? t('doc.description') : english.description);
    pressOnly($('lang'), 'data-lang', state.lang);
    $('then-and-now-link').setAttribute('href', 'then-and-now.html' + (state.lang === 'en' ? '' : '#lang=' + state.lang)); // in the same language
    if (failure !== null) $('load-error').textContent = t('error.load', { message: failure });
  }

  // What the script writes on and around the map, in the language of the page.
  function writeMap() {
    map.closePopup();
    renderTables();
    buildCards();
    drawLegend('sites-ramp', 'sites-ticks', meta.sites.ramp, meta.sites.domain, meta.sites.domain[1], meta.sites.domain[0], 5,
      function (v) { return v === 0 ? '0' : signed(v, Math.abs(v) % 1 ? 1 : 0); });
    renderLegend(true);
    setWindow(state.window);
    noteScenario();
    labelMap();
    $('sheet-toggle-text').textContent = t($('app').classList.contains('sheet-open') ? 'sheet.close' : 'sheet.open');
    overlays.forEach(function (o) { if (o.getElement()) o.getElement().alt = t('raster.' + state.raster); });
    if (credit) map.attributionControl.removeAttribution(credit);
    credit = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' + esc(t('attr.contributors')) +
      '. <span class="attr-long">' + esc(t('attr.data')) + '</span><a href="#h-sources"><span class="attr-long">' +
      esc(t('attr.all')) + '</span><span class="attr-short">' + esc(t('attr.short')) + '</span></a>';
    map.attributionControl.addAttribution(credit);
    [['in', 'zoom.in'], ['out', 'zoom.out']].forEach(function (button) {
      var el = map.getContainer().querySelector('.leaflet-control-zoom-' + button[0]);
      el.title = t(button[1]);
      el.setAttribute('aria-label', t(button[1]));
    });
    if (search.marker) nameFound();
    listPlaces();
    writeDraw();
  }

  function setLanguage(lang) {
    if (lang === state.lang) return;
    state.lang = lang;
    writePage();
    if (started) { writeMap(); tint('.tile', cooling); }
    writeAddress();
  }

  // ------------------------------------------------------------------ the place search

  function searchInput() { return $('search-input'); }

  // On a narrow map the search is a button that opens into the field; on a wide one the field always stands there.
  function openSearch(open) {
    $('search').classList.toggle('open', open);
    $('search-open').setAttribute('aria-expanded', String(open));
    if (open) searchInput().focus();
    else { showList(false); if ($('search').contains(document.activeElement) && $('search-open').offsetParent) $('search-open').focus(); }
  }

  function showList(open) {
    $('search-drop').hidden = !open;
    searchInput().setAttribute('aria-expanded', String(open));
    if (!open) searchInput().removeAttribute('aria-activedescendant');
  }

  function activate(i) {
    search.active = i;
    each('#search-list li', function (li, k) {
      li.setAttribute('aria-selected', String(k === i));
      if (k === i) li.scrollIntoView({ block: 'nearest' });
    });
    if (i >= 0) searchInput().setAttribute('aria-activedescendant', 'search-option-' + i);
    else searchInput().removeAttribute('aria-activedescendant');
  }

  // The city an address is looked for in: the one that was typed, or else the one the map shows.
  function addressCity(typed) { return C.cityNamed(typed) || state.city; }

  // The list under the field: the page's own places that fit what was typed, then the addresses that were
  // asked for, or the line that asks for them. Nothing is sent anywhere by typing.
  function listPlaces(status) {
    var typed = searchInput().value.trim(), a = search.addresses, items = [];
    $('search-clear').hidden = !searchInput().value;
    C.rank(search.index, typed, 6).forEach(function (e) {
      items.push({ name: e.data.name(), detail: e.data.detail(), run: function () { pickPlace(e.data.name(), e.data.pick); } });
    });
    var own = items.length, asked = a && a.typed === typed;
    if (asked) {
      a.places.forEach(function (place) {
        items.push({ name: place.name, detail: place.detail, run: function () { pickPlace(place.name, function () { showFound(place); }); } });
      });
    }
    var next = !GEOCODER || C.fold(typed).length < 3 ? null : !asked ? addressCity(typed) : a.left[0];
    if (next && !(asked && a.busy)) {
      items.push({
        name: t('search.address', { typed: typed, city: t('city.' + next) }), detail: t('search.sends'), action: true,
        run: function () { findAddresses(typed, next); }
      });
    }
    if (!status && asked && a.busy) status = t('search.searching');
    if (!status && C.fold(typed).length >= 2 && !own && !asked) status = t('search.noneLocal');
    search.items = items;
    $('search-list').innerHTML = items.map(function (item, i) {
      return '<li role="option" id="search-option-' + i + '" data-option="' + i + '" aria-selected="false"' +
        (item.action ? ' class="so-action"' : '') + '><span class="so-name">' + esc(item.name) + '</span>' +
        (item.detail ? '<span class="so-detail">' + esc(item.detail) + '</span>' : '') + '</li>';
    }).join('');
    $('search-list').hidden = !items.length;
    $('search-status').hidden = !status;
    $('search-status').textContent = status || '';
    $('search-credit').hidden = !(asked && a.places.length);
    var open = (items.length > 0 || !!status) && document.activeElement === searchInput();
    showList(open);
    activate(items.length ? 0 : -1);
    return status;
  }

  // An address search, started by the reader. One city at a time; if the first has nothing, the other follows.
  function findAddresses(typed, city) {
    var a = search.addresses && search.addresses.typed === typed ? search.addresses : null;
    if (!a) {
      var inText = C.cityNamed(typed); // "… Zürich" is looked for in Zurich only
      a = search.addresses = {
        typed: typed, places: [], tried: [],
        left: inText ? [inText] : [city].concat(Object.keys(cities).filter(function (c) { return c !== city; }))
      };
    }
    a.left = a.left.filter(function (c) { return c !== city; });
    a.tried.push(city);
    a.busy = true;
    listPlaces();
    announce(t('search.searching'));
    var key = city + '|' + state.lang + '|' + C.fold(typed);
    function done(error, places) {
      if (search.addresses !== a) return; // something else was typed meanwhile
      a.busy = false;
      if (error) { a.left = []; announce(listPlaces(t('search.failed'))); return; }
      search.cache[key] = places;
      a.places = a.places.concat(places);
      if (!a.places.length && a.left.length) return findAddresses(typed, a.left[0]);
      var none = a.places.length ? '' : t('search.none', { typed: typed, city: a.tried.map(function (c) { return t('city.' + c); }).join(', ') });
      listPlaces(none);
      announce(none || t('search.count', { n: search.items.length }));
    }
    if (search.cache[key]) return done(null, search.cache[key]);
    var box = cities[city], stop = window.AbortController ? new AbortController() : null;
    search.space(function () {
      var timer = setTimeout(function () { if (stop) stop.abort(); }, GEOCODER.patience);
      fetch(C.geocodeUrl(GEOCODER.url, typed, [[box.getSouth(), box.getWest()], [box.getNorth(), box.getEast()]], state.lang),
        { signal: stop ? stop.signal : undefined, headers: { Accept: 'application/json' } })
        .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
        .then(function (answer) { clearTimeout(timer); done(null, C.geocodePlaces(answer)); })
        .catch(function (error) { clearTimeout(timer); done(error); });
    });
  }

  function pickPlace(name, show) {
    searchInput().value = name;
    $('search-clear').hidden = false;
    showList(false);
    setSheet(false);
    openSearch(false);
    show();
  }

  function forgetFound() {
    if (search.marker) map.removeLayer(search.marker);
    search.marker = search.place = null;
  }

  function nameFound() {
    var el = search.marker.getElement(), name = t('search.marker', { name: search.place.name });
    if (el) { el.title = name; el.setAttribute('aria-label', name); }
  }

  function foundText() {
    return readoutText(sample(search.marker.getLatLng())) || t(RASTERS[state.raster] ? 'read.nothing' : 'read.noLayer');
  }

  // An address that was found: a pin on the map, and under it what a click there would have read.
  function showFound(place) {
    forgetFound();
    map.closePopup();
    var at = L.latLng(place.lat, place.lon);
    if (cities.zurich.contains(at) && RASTERS[state.raster] && !RASTERS[state.raster].perCity) chooseRaster('air_night'); // as the Zurich button does
    search.place = place;
    search.marker = L.marker(at, {
      icon: L.divIcon({
        className: 'found', iconSize: [44, 44], iconAnchor: [22, 42], popupAnchor: [0, -36],
        html: '<svg viewBox="0 0 28 38" width="28" height="38" aria-hidden="true"><path d="M14 1.5C7.1 1.5 1.5 7 1.5 13.8c0 9 12.5 22.2 12.5 22.2s12.5-13.2 12.5-22.2C26.5 7 20.9 1.5 14 1.5z"/><circle cx="14" cy="14" r="4.5"/></svg>'
      })
    }).addTo(map);
    nameFound();
    search.marker.bindPopup(function () {
      return '<h4>' + esc(place.name) + '</h4>' + (place.detail ? '<p class="dim">' + esc(place.detail) + '</p>' : '') +
        '<p>' + esc(foundText()) + '</p>';
    }, { maxWidth: 280 });
    map.setView(at, Math.max(map.getZoom(), 15), { animate: false });
    whenReadable(function () {
      if (search.place !== place) return;
      readFound(true);
      keepClear();
      search.marker.openPopup();
    });
  }

  // The value under the found place, in the card and on the scale as after a click.
  function readFound(say) {
    var hit = sample(search.marker.getLatLng()), text = foundText();
    $('readout').textContent = text;
    setMarker(hit ? hit.value : null);
    if (say) announce(t('search.found', { name: search.place.name, text: text }));
  }

  // Another layer, or another language: the open popup of the found place says the new value.
  function rereadFound() {
    if (!search.marker || !search.marker.isPopupOpen()) return;
    whenReadable(function () {
      if (!search.marker || !search.marker.isPopupOpen()) return;
      search.marker.getPopup().update();
      readFound(false);
    });
  }

  function wireSearch() {
    var input = searchInput(), list = $('search-list');
    search.space = C.spaced(GEOCODER ? GEOCODER.gap : 0);
    input.addEventListener('input', function () { listPlaces(); });
    input.addEventListener('focus', function () { listPlaces(); });
    input.addEventListener('keydown', function (event) {
      var n = search.items.length, open = !$('search-drop').hidden;
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        if (!open) { listPlaces(); return; }
        if (n) activate((search.active + (event.key === 'ArrowDown' ? 1 : n - 1)) % n);
      } else if (event.key === 'Enter') {
        event.preventDefault();
        if (!open) listPlaces();
        else if (search.items[search.active]) search.items[search.active].run();
      } else if (event.key === 'Escape') {
        if (open) showList(false);
        else if ($('search').classList.contains('open')) openSearch(false);
        else if (input.value) { input.value = ''; listPlaces(); }
      }
    });
    $('search').addEventListener('submit', function (event) { event.preventDefault(); });
    $('search').addEventListener('focusout', function (event) {
      if (!$('search').contains(event.relatedTarget)) showList(false);
    });
    list.addEventListener('mousedown', function (event) { event.preventDefault(); }); // the field keeps the focus
    list.addEventListener('click', function (event) {
      var li = event.target.closest('li');
      if (li) search.items[Number(li.getAttribute('data-option'))].run();
    });
    $('search-clear').addEventListener('click', function () {
      input.value = '';
      search.addresses = null;
      forgetFound();
      map.closePopup();
      clearReading();
      input.focus();
      listPlaces();
    });
    $('search-open').addEventListener('click', function () { openSearch(!$('search').classList.contains('open')); });
    $('skip-search').addEventListener('click', function (event) { event.preventDefault(); openSearch(true); });
  }

  // ------------------------------------------------------------------ the start

  rememberEnglish();
  state.lang = readAddress().lang || 'en';
  writePage();
  $('lang').addEventListener('click', function (event) {
    var lang = event.target.getAttribute('data-lang');
    if (lang) setLanguage(lang);
  });
  window.addEventListener('hashchange', function () {
    var asked = readAddress();
    if (asked.lang || asked.layer) setLanguage(asked.lang || 'en'); // an address of the map without a language is English
    if (started && (asked.layer || asked.drawn !== null)) follow(asked); // anything else is a link to a part of the panel
  });

  getJSON('meta.json').then(function (m) {
    return Promise.all([m, getJSON(m.boundary.file), getJSON(m.sites.file), getJSON(m.stations.file), getJSON(m.sensors.file),
      m.what_if ? getJSON(m.what_if.file) : null]);
  }).then(start).catch(function (error) {
    failure = error.message;
    $('load-error').hidden = false;
    $('load-error').textContent = t('error.load', { message: failure });
  });
})();
