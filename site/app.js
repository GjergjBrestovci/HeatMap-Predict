/* Results map of HeatMap-Predict. Plain Leaflet, no build step.
   Everything it shows comes from data/, written by `python -m uhi.site_export`. */
(function () {
  'use strict';

  var DATA = 'data/';
  var MINUS = '−';
  var INK = '#0b0b0b';   // the map is light in both colour schemes: what is drawn on it does not follow the CSS variables
  var PAPER = '#fcfcfb';
  var SCENARIO = '#6250d6';
  var CRISP_FROM_ZOOM = 13; // from here on the overlay is enlarged: show its cells as squares
  var NAMES_FROM_ZOOM = 11; // below it the station labels would collide: show the value only

  // The three map layers of the panel. `files` are keys of meta.rasters; `kind` is what the colours stand for.
  var RASTERS = {
    surface_observed: {
      files: ['surface_observed'], kind: 'surface', window: 'day', name: 'Surface by day, measured',
      title: 'Surface by day: °C against the city average'
    },
    surface_model: {
      files: ['surface_model'], kind: 'surface', window: 'day', name: 'Surface by day, model',
      title: 'Surface, model: °C against the city average'
    },
    air_night: {
      files: ['air_night_vienna', 'air_night_zurich'], kind: 'air', window: 'night', name: 'Air at night, model',
      title: 'Night air, model: °C against the '
    }
  };
  var AIR_REFERENCE = { vienna: 'station mean', zurich: 'sensor mean' }; // what the air layer is measured against, per city
  var REFERENCE = {
    surface_observed: 'the city average',
    surface_model: 'the city average',
    air_night_vienna: 'the six low stations',
    air_night_zurich: 'the sensor network'
  };
  var NO_VALUE = {
    surface_observed: 'No surface temperature here: outside the city or a gap in the Landsat product.',
    surface_model: 'No value here: the model is shown only where the satellite has a temperature.',
    air_night_vienna: 'No value here: outside the city limits, or water.',
    air_night_zurich: 'No value here: outside the city limits, or water.'
  };
  var SIZE_LABEL = { small: 'small (1–3 ha)', medium: 'medium (3–30 ha)', large: 'large (≥ 30 ha)' };
  var WINDOW_LABEL = { night: 'Night 02–04 h', evening: 'Evening 20–22 h', day: 'Day, about 11:40' };

  var meta, map;
  var state = { raster: 'surface_observed', window: 'day', scenario: null, mode: 'after', band: null, city: 'vienna' };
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

  // ------------------------------------------------------------------ small helpers

  function $(id) { return document.getElementById(id); }

  function esc(text) {
    return String(text).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function missing(v) { return v === null || v === undefined || isNaN(v); }

  // "+2.7", "−0.3", "0.0": a difference, with a real minus sign.
  function signed(v, digits) {
    if (missing(v)) return 'no value';
    var text = Math.abs(v).toFixed(digits === undefined ? 1 : digits);
    if (parseFloat(text) === 0) return text;
    return (v < 0 ? MINUS : '+') + text;
  }

  function plain(v, digits) {
    if (missing(v)) return 'no value';
    return (v < 0 ? MINUS : '') + Math.abs(v).toFixed(digits === undefined ? 1 : digits);
  }

  function percent(share) { return missing(share) ? 'no value' : Math.round(share * 100) + ' %'; }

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
      var v = parseFloat((el.querySelector('.card-value') || el).textContent.replace(MINUS, '-'));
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

  // Room for the colour scale, which lies over the top of the map, and for the credits at its bottom.
  function underLegend() { return { paddingTopLeft: [0, $('map-legend').offsetHeight + 18], paddingBottomRight: [0, 30] }; }

  // ------------------------------------------------------------------ the colour scale

  // What blue to red stands for right now. The map carries one such scale at a time:
  // whatever would need another one is drawn without colour, or not at all.
  function scale() {
    var s = state.scenario, config = RASTERS[state.raster];
    if (s && state.mode === 'change') {
      return { kind: 'change', title: 'Scenario: predicted change in °C', domain: meta.change_domain[s.model] };
    }
    if (config) {
      return {
        kind: config.kind, domain: meta.rasters[config.files[0]].domain,
        title: config.title + (config.kind === 'air' ? AIR_REFERENCE[state.city] : '')
      };
    }
    if ($('show-stations').checked) {
      return { kind: 'air', title: 'Stations: air in °C against their mean', domain: meta.stations.domain };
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
    if (band === 0) return 'below ' + signed(low + step, digits) + ' °C'; // the ends also hold what lies beyond them
    if (band === n - 1) return 'above ' + signed(low, digits) + ' °C';
    return signed(low, digits) + ' to ' + signed(low + step, digits) + ' °C';
  }

  // What the card says while no value is being read: what is picked, or what can be done.
  function idleText() {
    var sc = scale();
    if (sc && state.band !== null) return 'Only ' + bandText(sc.domain, state.band) + ' is in colour.';
    return 'Pick a place or a range.';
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

  function renderLegend() {
    var sc = scale();
    $('map-legend').hidden = !sc;
    if (!sc) { state.band = null; scaleKey = ''; return; }
    $('legend-title').textContent = sc.title;
    // popups open below the card and above the credits, not under them
    L.Popup.mergeOptions({ autoPanPaddingTopLeft: [10, $('map-legend').offsetHeight + 20], autoPanPaddingBottomRight: [10, 44] });
    var key = sc.kind + sc.domain.join();
    if (key === scaleKey) return;
    scaleKey = key;
    state.band = null; // on another scale the picked range would mean something else
    var max = sc.domain[1];
    drawLegend('legend-ramp', 'legend-ticks', 'diverging', sc.domain, sc.domain[0], max, 3,
      function (v) { return signed(v, max % 1 ? 1 : 0); });
    // the two ends and zero under their places on the bar, and the two words between them:
    // which end is the cool one must not hang on telling blue from red
    var ticks = $('legend-ticks'), last = ticks.children.length - 1;
    Array.prototype.forEach.call(ticks.children, function (tick, k) { tick.style.left = k / last * 100 + '%'; });
    ticks.insertAdjacentHTML('beforeend', '<span class="ml-word" style="left:' + 50 / last + '%">cooler</span>' +
      '<span class="ml-word" style="left:' + (100 - 50 / last) + '%">warmer</span>');
    var html = '';
    for (var i = 0; i < bandCount(sc.domain); i++) {
      var text = bandText(sc.domain, i);
      html += '<button type="button" data-band="' + i + '" aria-pressed="false" title="' + text +
        '" aria-label="Only ' + text + '"></button>';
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
    announce(state.band === null ? 'All ranges are shown again.' : idleText());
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
    };
    image.src = DATA + meta.rasters[key].file;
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
    if (hit.value === null) return NO_VALUE[hit.key];
    var size = plain(Math.abs(hit.value)) + ' °C';
    if (parseFloat(size) === 0) return 'The same as ' + REFERENCE[hit.key];
    return (hit.atLimit ? 'At least ' : '') + size + (hit.value < 0 ? ' cooler than ' : ' warmer than ') + REFERENCE[hit.key];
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
        var overlay = L.imageOverlay(DATA + r.file, r.bounds, { pane: 'raster', alt: config.name }).addTo(map);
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
    $('map').setAttribute('aria-label', 'Map of ' + nearest.charAt(0).toUpperCase() + nearest.slice(1) + ' with the result layers');
    renderLegend(); // the air layer is measured against stations in Vienna and against sensors in Zurich
  }

  // ------------------------------------------------------------------ the values as tables

  // A table whose first column is a button that shows the row's place on the map.
  function fillTable(id, heads, rows) {
    $(id).innerHTML = '<table><thead><tr>' +
      heads.map(function (h) { return '<th scope="col">' + h + '</th>'; }).join('') + '</tr></thead><tbody>' +
      rows.map(function (row, i) {
        return '<tr><th scope="row"><button class="link" type="button" data-row="' + i + '">' + esc(row.cells[0]) +
          '</button></th>' + row.cells.slice(1).map(function (c) { return '<td>' + esc(c) + '</td>'; }).join('') + '</tr>';
      }).join('') + '</tbody></table>';
    $(id).addEventListener('click', function (event) {
      var i = event.target.getAttribute('data-row');
      if (i !== null) showOnMap(rows[i].layer, rows[i].toggle);
    });
  }

  function showOnMap(layer, toggle) {
    if (!$(toggle).checked) $(toggle).click();
    setSheet(false);
    if (layer.getBounds) map.fitBounds(layer.getBounds().pad(0.8), { animate: false, maxZoom: 16 });
    else map.setView(layer.getLatLng(), Math.max(map.getZoom(), 13), { animate: false });
    layer.openPopup();
    announce('Shown on the map, with its numbers in a popup.');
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
    var kind = sealed ? 'Sealed reference site (' + esc(p.size_class) + ')' : 'Park, ' + SIZE_LABEL[p.size_class];
    return '<h4>' + esc(p.name) + '</h4>' +
      '<p class="dim">' + kind + ' · ' + plain(p.area_ha) + ' ha</p>' +
      '<p><span class="big">' + signed(p.delta_c) + ' °C</span> ' +
      (sealed ? 'against the mean of the eleven sealed sites' : 'against the sealed sites') + '</p>' +
      '<table>' +
      '<tr><th>Middle half of the scenes</th><td>' + signed(p.q25_c) + ' to ' + signed(p.q75_c) + ' °C</td></tr>' +
      '<tr><th>Scenes</th><td>' + p.scenes + '</td></tr>' +
      '<tr><th>Median surface temperature</th><td>' + plain(p.surface_c) + ' °C</td></tr>' +
      '<tr><th>NDVI (Sentinel-2, summer)</th><td>' + plain(p.ndvi, 2) + '</td></tr>' +
      '<tr><th>Within 100 m of water</th><td>' + (p.near_water ? 'yes' : 'no') + '</td></tr>' +
      '</table>' +
      '<p class="dim">Surface temperature, late morning, summers 2013–2026.</p>';
  }

  function addSites(collection) {
    var rows = [];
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
        layer.bindTooltip(esc(p.name) + ': ' + signed(p.delta_c) + ' °C', { sticky: true, direction: 'top' });
        layer.bindPopup(sitePopup(p), { maxWidth: 300 });
        layer.on('mouseover', function () { layer.setStyle({ weight: 3 }); clearReading(); });
        layer.on('mouseout', function () { shapes.resetStyle(layer); });
        rows.push({
          delta: p.delta_c, layer: layer, toggle: 'show-sites',
          cells: [p.name, p.kind === 'sealed' ? 'sealed, ' + p.size_class : p.size_class + ' park' +
            (p.near_water ? ', by water' : ''), plain(p.area_ha), signed(p.delta_c)]
        });
      }
    });
    layers.sites = L.layerGroup([casing, shapes]).addTo(map);
    rows.sort(function (a, b) { return a.delta - b.delta; });
    fillTable('table-sites', ['Place', 'Kind', 'ha', '°C'], rows);
  }

  // ------------------------------------------------------------------ stations and sensors

  function pointColour(value) {
    return missing(value) ? PAPER : colour(meta.stations.ramp, meta.stations.domain, value);
  }

  function stationPopup(p) {
    function row(window, extra) {
      var v = p[window + '_dev_c'];
      return '<tr><th>' + WINDOW_LABEL[window] + '</th><td>' + (missing(v) ? 'not in the group' : signed(v) + ' °C') +
        '</td><td class="dim wrap">' + extra + '</td></tr>';
    }
    function night(window) {
      var model = p[window + '_model_c'];
      return 'middle half ' + signed(p[window + '_q25_c']) + ' to ' + signed(p[window + '_q75_c']) + ', ' +
        p[window + '_nights'] + ' nights' + (missing(model) ? '' : '; model ' + signed(model));
    }
    return '<h4>' + esc(p.name) + '</h4>' +
      '<p class="dim">' + p.altitude_m + ' m · within 300 m: ' + percent(p.green_300m) + ' green, ' +
      percent(p.built_300m) + ' built-up</p>' +
      '<p>Air at 2 m against the mean of the six stations below 300 m:</p>' +
      '<table>' + row('night', night('night')) + row('evening', night('evening')) + row('day', '') + '</table>' +
      (missing(p.day_gap_c) ? '' : '<p>By day, medians over ' + p.day_scenes + ' overpasses: air ' + plain(p.day_air_c) +
        ' °C, surface within 300 m ' + plain(p.day_surface_c) + ' °C, surface minus air <strong>' +
        signed(p.day_gap_c) + ' °C</strong>.</p>') +
      (p.in_reference ? '' : '<p class="dim">At 450 m this station is not part of the reference group.</p>') +
      '<p class="dim">Nights: hot, calm and clear, summers 2013–2026.</p>';
  }

  function sensorText(p) {
    if (state.window === 'day') return esc(p.city) + ' sensor ' + esc(p.name) + ': no daytime value';
    var v = p[state.window + '_dev_c'], m = p[state.window + '_model_c'];
    if (missing(v)) return esc(p.city) + ' sensor ' + esc(p.name) + ': too few nights';
    return esc(p.city) + ' sensor ' + esc(p.name) + ' (' + p.altitude_m + ' m): measured ' + signed(v) + ' °C, model ' +
      signed(m) + ' °C ' + (p.held_out ? '(held out)' : '(trained on Zurich)') + ', against the network mean';
  }

  function addStations(stations, sensors) {
    var stationRows = [], sensorRows = [];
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
        cells: [p.city + ' ' + p.name, signed(p.night_dev_c), signed(p.night_model_c)], layer: hit, toggle: 'show-stations'
      });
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
        cells: [p.name, signed(p.night_dev_c), signed(p.evening_dev_c), signed(p.day_dev_c)], layer: marker, toggle: 'show-stations'
      });
    });
    fillTable('table-stations', ['Station', 'Night', 'Evening', 'Day'], stationRows);
    fillTable('table-sensors', ['Sensor', 'Measured', 'Model'], sensorRows);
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
      var value = missing(v) ? (named ? '' : 'no value') : signed(v);
      marker.setTooltipContent(named ? esc(marker.properties.name) + (value ? ' ' + value : '') : value);
    });
  }

  // ------------------------------------------------------------------ scenarios

  function scenarioValue(part) {
    return signed(part.change_c) + ' °C';
  }

  function range(part) { return signed(part.low_c) + ' to ' + signed(part.high_c); }

  function buildCards() {
    meta.scenarios.forEach(function (s) {
      var card = document.createElement('button');
      card.type = 'button';
      card.className = 'card';
      card.setAttribute('data-scenario', s.id);
      card.setAttribute('aria-pressed', 'false');
      card.innerHTML = '<span class="card-title">' + esc(s.title) + '</span>' +
        '<span class="card-value">' + scenarioValue(s.inside) + '</span>' +
        '<span class="card-detail">' + plain(s.area_ha) + ' ha · band ' + range(s.inside) + ' · around it ' +
        scenarioValue(s.around) + '</span>';
      card.addEventListener('click', function () { selectScenario(state.scenario === s ? null : s); });
      $('cards-' + s.model).appendChild(card);
    });
  }

  // One outline per distinct area; several scenarios can share it (tree park and lawn on the same car park).
  function drawOutlines() {
    if (layers.outlines) map.removeLayer(layers.outlines);
    layers.outlines = L.layerGroup();
    var groups = {};
    meta.scenarios.forEach(function (s) {
      var key = s.model + JSON.stringify(s.bounds);
      (groups[key] = groups[key] || []).push(s);
    });
    Object.keys(groups).sort(function (a, b) { return groups[b][0].area_ha - groups[a][0].area_ha; }).forEach(function (key) {
      var here = groups[key];
      var showsCells = state.scenario && state.scenario.model === here[0].model;
      // a light casing under the dashes keeps the outline readable on dark red and dark blue
      L.geoJSON(here[0].outline, { pane: 'outlines', interactive: false, style: { color: PAPER, weight: 4.5, opacity: 0.85, fill: false } })
        .addTo(layers.outlines);
      var outline = L.geoJSON(here[0].outline, {
        pane: 'outlines', interactive: !showsCells, bubblingMouseEvents: false,
        style: { color: SCENARIO, weight: 2.5, dashArray: '7 5', fillColor: SCENARIO, fillOpacity: showsCells ? 0 : 0.12 }
      });
      if (!showsCells) {
        outline.bindTooltip('Scenario site: ' + esc(here.map(function (s) { return s.title; }).join(' / ')), { sticky: true, direction: 'top' });
        outline.bindPopup(function () {
          var kind = here[0].model === 'surface' ? 'Surface by day' : 'Air at night';
          return '<h4>Scenario site, ' + esc(here[0].place) + '</h4><p class="dim">' + kind + ' · ' + plain(here[0].area_ha) + ' ha</p>' +
            here.map(function (s) {
              return '<p><strong>' + esc(s.title) + ':</strong> ' + scenarioValue(s.inside) + ' (' + range(s.inside) + ')' +
                '<button class="link" type="button" data-pick="' + s.id + '">Show the cells before and after</button></p>';
            }).join('');
        }, { maxWidth: 300 });
      }
      outline.addTo(layers.outlines);
    });
    if ($('show-scenarios').checked) layers.outlines.addTo(map);
  }

  function cellValue(cell, mode) {
    return mode === 'before' ? cell[2] : mode === 'after' ? cell[2] + cell[3] : cell[3];
  }

  function cellText(cell) {
    return 'Before ' + signed(cell[2], 2) + ' °C, after ' + signed(cell[2] + cell[3], 2) + ' °C<br>change ' +
      signed(cell[3], 2) + ' °C (band ' + signed(cell[4], 2) + ' to ' + signed(cell[5], 2) + ')' +
      (cell[6] ? '<br>inside the changed area' : '') +
      (cell[7] ? '<br>beyond what the model was trained on' : '');
  }

  function styleCells() {
    var s = state.scenario;
    if (!s || !layers.cells) return;
    var domain = state.mode === 'change' ? meta.change_domain[s.model] : meta.before_domain[s.model];
    layers.cells.eachLayer(function (layer) {
      var v = cellValue(layer.cell, state.mode), c = colour('diverging', domain, v);
      var faint = state.band !== null && bandOf(v, domain) !== state.band;
      layer.setStyle({ fillColor: c, color: c, fillOpacity: faint ? 0.12 : 1, opacity: faint ? 0.12 : 1 });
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
    $('scenario-note').innerHTML = '<strong>' + esc(s.title) + '</strong>, ' + esc(s.place) + ', ' + plain(s.area_ha) +
      ' ha. Inside: ' + scenarioValue(s.inside) + ' (' + range(s.inside) + '). Within 500 m around: ' +
      scenarioValue(s.around) + '. ' + table.cells.length + ' cells of ' + s.cell_m + ' m; hover or tap one for its numbers.' +
      (s.cells_outside_training_range ? ' In ' + s.cells_outside_training_range +
        ' of them a feature lies beyond what the model was trained on.' : '');
  }

  function selectScenario(s) {
    state.scenario = s;
    if (layers.cells) { map.removeLayer(layers.cells); layers.cells = null; }
    Array.prototype.forEach.call(document.querySelectorAll('.card'), function (card) {
      card.setAttribute('aria-pressed', String(!!s && card.getAttribute('data-scenario') === s.id));
    });
    $('scenario-legend').hidden = !s;
    pressOnly($('scenario-legend'), 'data-mode', state.mode);
    map.closePopup();
    drawOutlines();
    if (!s) { refresh(); return; }
    setRaster(s.model === 'surface' ? 'surface_model' : 'air_night');
    $('scenario-note').textContent = 'Loading the cells …';
    $('scenario-legend').scrollIntoView({ block: 'nearest' });
    if (cellCache[s.id]) return showCells(s, cellCache[s.id]);
    getJSON(s.cells_file).then(function (table) {
      cellCache[s.id] = table;
      showCells(s, table);
    }).catch(function () { $('scenario-note').textContent = 'The cells of this scenario could not be loaded. Pick it again to retry.'; });
  }

  // ------------------------------------------------------------------ the address: layer, scenario and view, to pass on

  function writeAddress() {
    if (!started) return;
    var centre = map.getCenter();
    history.replaceState(null, '', '#layer=' + state.raster + (state.scenario ? '&scenario=' + state.scenario.id : '') +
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
      layer: known ? found.layer : null,
      scenario: meta.scenarios.filter(function (s) { return s.id === found.scenario; })[0] || null,
      view: view.length === 3 && view.every(isFinite) && Math.abs(view[1]) <= 85 && Math.abs(view[2]) <= 180 ? view : null
    };
  }

  function follow(address) {
    chooseRaster(address.layer || state.raster);
    if (address.view) {
      map.setView([address.view[1], address.view[2]], Math.max(8, Math.min(18, address.view[0])), { animate: false });
    }
    if (address.scenario) selectScenario(address.scenario);
  }

  // ------------------------------------------------------------------ wiring

  function setSheet(open) {
    $('app').classList.toggle('sheet-open', open);
    $('sheet-toggle').setAttribute('aria-expanded', String(open));
    $('sheet-toggle-text').textContent = open ? 'Back to the map' : 'More layers and results';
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
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    map.attributionControl.addAttribution('<span class="attr-long">Data: USGS Landsat, Stadt Wien – data.wien.gv.at, ' +
      'GeoSphere Austria, Stadt Zürich, ESA, Copernicus. </span><a href="#h-sources"><span class="attr-long">All sources and licences</span>' +
      '<span class="attr-short">Sources</span></a>');
    L.control.scale({ imperial: false }).addTo(map);
    [['mask', 340], ['raster', 350], ['cells', 405], ['sites', 410], ['outlines', 420], ['points', 430]].forEach(function (pane) {
      map.createPane(pane[0]).style.zIndex = pane[1];
    });
    map.fitBounds(L.latLngBounds(meta.rasters.surface_observed.bounds));

    addLimits(parts[1]);
    addSites(parts[2]);
    addStations(parts[3], parts[4]);
    buildCards();
    drawOutlines();
    drawLegend('sites-ramp', 'sites-ticks', meta.sites.ramp, meta.sites.domain, meta.sites.domain[1], meta.sites.domain[0], 5,
      function (v) { return v === 0 ? '0' : signed(v, Math.abs(v) % 1 ? 1 : 0); });
    tint('.tile', cooling);
    tint('#cards-surface .card', cooling); // surface and air are two quantities: each list has its own largest
    tint('#cards-air .card', cooling);
    tint('#table-sites td:nth-child(3)', Math.log); // 1 to 370 ha: in equal steps all but three parks would look alike
    tint('#table-sites td:nth-child(4)', cooling);
    tint('#table-stations td', cooling);
    tint('#table-sensors td', cooling);

    var address = readAddress();
    follow(address);
    if (!address.view && !address.scenario) map.fitBounds(cities.vienna, Object.assign({ animate: false }, underLegend()));
    started = true;
    markCity();
    $('load-error').hidden = true;
    window.addEventListener('hashchange', function () {
      var asked = readAddress();
      if (asked.layer) follow(asked); // anything else is a link to a part of the panel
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
      if (view && cities[view]) {
        if (view === 'zurich') chooseRaster('air_night'); // Zurich has the night air layer only
        goTo(cities[view], underLegend());
      }
      var pick = event.target.getAttribute && event.target.getAttribute('data-pick');
      if (pick) selectScenario(meta.scenarios.filter(function (s) { return s.id === pick; })[0]);
    });

    map.on('zoomend', function () { updateCrisp(); labelStations(); });
    map.on('moveend', function () { writeAddress(); markCity(); });
    map.on('click', function (event) {
      var hit = sample(event.latlng), text = readoutText(hit);
      if (!text) return;
      $('readout').textContent = text;
      announce(text);
      setMarker(hit.value);
      L.popup({ maxWidth: 260 }).setLatLng(event.latlng).setContent('<p>' + esc(text) + '</p>').openOn(map);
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
    map.on('popupopen', function () { if ($('app').classList.contains('sheet-open')) setSheet(false); });

    $('sheet-toggle').addEventListener('click', function () { setSheet(!$('app').classList.contains('sheet-open')); });
    window.addEventListener('resize', function () { map.invalidateSize(); });
  }

  getJSON('meta.json').then(function (m) {
    return Promise.all([m, getJSON(m.boundary.file), getJSON(m.sites.file), getJSON(m.stations.file), getJSON(m.sensors.file)]);
  }).then(start).catch(function (error) {
    var box = $('load-error');
    box.hidden = false;
    box.textContent = 'The map could not be loaded. Reload the page to try again. (' + error.message +
      '. For developers: the page must be served, not opened as a file: python -m http.server --directory site)';
  });
})();
