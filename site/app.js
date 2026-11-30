/* Results map of HeatMap-Predict. Plain Leaflet, no build step.
   Everything it shows comes from data/, written by `python -m uhi.site_export`. */
(function () {
  'use strict';

  var DATA = 'data/';
  var MINUS = '−';
  var INK = '#0b0b0b';
  var PAPER = '#fcfcfb';
  var SCENARIO = '#6250d6';
  var CRISP_FROM_ZOOM = 13; // from here on the overlay is enlarged: show its cells as squares
  var NAMES_FROM_ZOOM = 11; // below it the station labels would collide: show the value only

  // The three map layers of the panel. `files` are keys of meta.rasters.
  var RASTERS = {
    surface_observed: {
      files: ['surface_observed'], window: 'day', name: 'Surface by day, measured',
      title: 'Surface temperature against the city mean (°C)'
    },
    surface_model: {
      files: ['surface_model'], window: 'day', name: 'Surface by day, model',
      title: 'Predicted surface temperature against the city mean (°C)'
    },
    air_night: {
      files: ['air_night_vienna', 'air_night_zurich'], window: 'night', name: 'Air at night, model',
      title: 'Predicted night air against the reference (°C)'
    }
  };
  var REFERENCE = {
    surface_observed: 'against the city mean',
    surface_model: 'against the city mean (model)',
    air_night_vienna: 'against the six low weather stations (model)',
    air_night_zurich: 'against the sensor network mean (model)'
  };
  var NO_VALUE = {
    surface_observed: 'No surface temperature here: outside the city or a gap in the Landsat product.',
    surface_model: 'No value here: the model is shown only where the satellite has a temperature.',
    air_night_vienna: 'No value here (water).',
    air_night_zurich: 'No value here (water).'
  };
  var SIZE_LABEL = { small: 'small (1–3 ha)', medium: 'medium (3–30 ha)', large: 'large (≥ 30 ha)' };
  var WINDOW_LABEL = { night: 'Night 02–04 h', evening: 'Evening 20–22 h', day: 'Day 09:40 UTC' };

  var meta, map;
  var state = { raster: 'surface_observed', window: 'night', scenario: null, mode: 'after' };
  var overlays = [];      // the image overlays of the active map layer
  var samplers = {};      // raster key -> canvas context for reading values
  var lookup = {};        // 'r,g,b' -> palette index of the diverging ramp
  var layers = {};        // sites, stations, sensors, outlines, cells
  var stationMarkers = [];
  var cellCache = {};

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
    };
    image.src = DATA + meta.rasters[key].file;
  }

  function paletteIndex(r, g, b) {
    var hit = lookup[r + ',' + g + ',' + b];
    if (hit !== undefined) return hit;
    var colours = meta.ramps.diverging, best = 0, bestDistance = Infinity; // a browser that altered the colour slightly
    for (var i = 0; i < colours.length; i++) {
      var c = colours[i];
      var d = Math.abs(parseInt(c.substr(1, 2), 16) - r) + Math.abs(parseInt(c.substr(3, 2), 16) - g) +
        Math.abs(parseInt(c.substr(5, 2), 16) - b);
      if (d < bestDistance) { bestDistance = d; best = i; }
    }
    return best;
  }

  // The value of the active map layer at a point: null outside it, {value: null} where it is blank.
  function sample(latlng) {
    var config = RASTERS[state.raster];
    if (!config) return null;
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
        atLimit: index === 0 ? 'or less' : index === levels - 1 ? 'or more' : ''
      };
    }
    return null;
  }

  function readoutText(hit) {
    if (!hit) return '';
    if (hit.value === null) return NO_VALUE[hit.key];
    return signed(hit.value) + ' °C ' + (hit.atLimit ? hit.atLimit + ' ' : '') + REFERENCE[hit.key];
  }

  // ------------------------------------------------------------------ the map layer (image overlays)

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
    $('raster-legend').hidden = !config;
    $('opacity').disabled = !config;
    if (!config) return;
    config.files.forEach(function (file) {
      var r = meta.rasters[file];
      overlays.push(L.imageOverlay(DATA + r.file, r.bounds, {
        pane: 'raster', opacity: $('opacity').value / 100, alt: config.name
      }).addTo(map));
      loadSampler(file);
    });
    var domain = meta.rasters[config.files[0]].domain;
    $('raster-legend-title').textContent = config.title;
    drawLegend('raster-ramp', 'raster-ticks', 'diverging', domain, domain[0], domain[1], 5, function (v) { return signed(v, 0); });
    $('readout').textContent = 'Click the map to read a value.';
    setWindow(config.window);
    updateCrisp();
  }

  function updateCrisp() {
    var crisp = map.getZoom() >= CRISP_FROM_ZOOM;
    overlays.forEach(function (o) { if (o.getElement()) o.getElement().classList.toggle('crisp', crisp); });
  }

  // ------------------------------------------------------------------ parks and sealed sites

  function siteStyle(feature) {
    var p = feature.properties;
    if (p.kind === 'sealed') {
      return { color: INK, weight: 0.6, fillColor: '#52514e', fillOpacity: 0.6 };
    }
    return { color: INK, weight: 1, fillColor: colour(meta.sites.ramp, meta.sites.domain, p.delta_c), fillOpacity: 0.92 };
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
    collection.features.sort(function (a, b) { return b.properties.area_ha - a.properties.area_ha; });
    layers.sites = L.geoJSON(collection, {
      pane: 'sites', style: siteStyle, bubblingMouseEvents: false,
      onEachFeature: function (feature, layer) {
        var p = feature.properties;
        layer.bindTooltip(esc(p.name) + ': ' + signed(p.delta_c) + ' °C', { sticky: true, direction: 'top' });
        layer.bindPopup(sitePopup(p), { maxWidth: 300 });
        layer.on('mouseover', function () { layer.setStyle({ weight: 3 }); });
        layer.on('mouseout', function () { layers.sites.resetStyle(layer); });
      }
    }).addTo(map);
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
    layers.stations = L.layerGroup().addTo(map);
    sensors.features.forEach(function (f) {
      var at = [f.geometry.coordinates[1], f.geometry.coordinates[0]];
      var marker = L.circleMarker(at, { pane: 'points', radius: 5, color: INK, weight: 1, fillOpacity: 1, bubblingMouseEvents: false });
      marker.bindTooltip(function () { return sensorText(f.properties); }, { direction: 'top' });
      marker.bindPopup(function () { return '<p>' + sensorText(f.properties) + '</p>'; });
      marker.properties = f.properties;
      marker.addTo(layers.stations);
      stationMarkers.push(marker);
    });
    stations.features.forEach(function (f) {
      var at = [f.geometry.coordinates[1], f.geometry.coordinates[0]];
      L.circleMarker(at, { pane: 'points', radius: 11.5, stroke: false, fillColor: PAPER, fillOpacity: 1, interactive: false })
        .addTo(layers.stations);
      var marker = L.circleMarker(at, { pane: 'points', radius: 9, color: INK, weight: 1.5, fillOpacity: 1, bubblingMouseEvents: false });
      marker.bindTooltip('', { permanent: true, direction: 'right', offset: [11, 0], className: 'station-label' });
      marker.bindPopup(function () { return stationPopup(f.properties); }, { maxWidth: 340 });
      marker.properties = f.properties;
      marker.isStation = true;
      marker.addTo(layers.stations);
      stationMarkers.push(marker);
    });
  }

  function setWindow(window) {
    state.window = window;
    pressOnly($('stations-legend'), 'data-window', window);
    stationMarkers.forEach(function (marker) {
      var v = marker.properties[window + '_dev_c'];
      marker.setStyle({ fillColor: pointColour(v) });
    });
    labelStations();
  }

  function labelStations() {
    var named = map.getZoom() >= NAMES_FROM_ZOOM;
    stationMarkers.forEach(function (marker) {
      if (!marker.isStation) return;
      var v = marker.properties[state.window + '_dev_c'];
      var value = missing(v) ? (named ? '' : 'n/a') : signed(v);
      marker.setTooltipContent(named ? esc(marker.properties.name) + (value ? ' ' + value : '') : value);
    });
  }

  // ------------------------------------------------------------------ scenarios

  function scenarioValue(part) {
    return signed(part.change_c) + ' °C';
  }

  function band(part) { return signed(part.low_c) + ' to ' + signed(part.high_c); }

  function buildCards() {
    meta.scenarios.forEach(function (s) {
      var card = document.createElement('button');
      card.type = 'button';
      card.className = 'card';
      card.setAttribute('data-scenario', s.id);
      card.setAttribute('aria-pressed', 'false');
      card.innerHTML = '<span class="card-title">' + esc(s.title) + '</span>' +
        '<span class="card-value">' + scenarioValue(s.inside) + '</span>' +
        '<span class="card-detail">' + plain(s.area_ha) + ' ha · band ' + band(s.inside) + ' · around it ' +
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
              return '<p><strong>' + esc(s.title) + ':</strong> ' + scenarioValue(s.inside) + ' (' + band(s.inside) + ')' +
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
    var change = state.mode === 'change';
    var domain = change ? meta.change_domain[s.model] : meta.before_domain[s.model];
    layers.cells.eachLayer(function (layer) {
      var c = colour('diverging', domain, cellValue(layer.cell, state.mode));
      layer.setStyle({ fillColor: c, color: c });
    });
    pressOnly($('scenario-legend'), 'data-mode', state.mode);
    var what = s.model === 'surface' ? 'surface temperature against the city mean' : 'night air against the sensor network mean';
    $('scenario-legend-title').textContent = change ? 'Predicted change (°C)' :
      'Predicted ' + what + ' (°C), ' + state.mode + ' the change';
    drawLegend('scenario-ramp', 'scenario-ticks', 'diverging', domain, domain[0], domain[1], 5,
      function (v) { return signed(v, Math.abs(domain[1]) % 2 ? 1 : 0); });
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
    layers.cells.addTo(map);
    styleCells();
    goTo(layers.cells.getBounds(), { padding: [24, 24] });
    $('scenario-note').innerHTML = '<strong>' + esc(s.title) + '</strong>, ' + esc(s.place) + ', ' + plain(s.area_ha) +
      ' ha. Inside: ' + scenarioValue(s.inside) + ' (' + band(s.inside) + '). Within 500 m around: ' +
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
    map.closePopup();
    drawOutlines();
    if (!s) return;
    setRaster(s.model === 'surface' ? 'surface_model' : 'air_night');
    $('scenario-note').textContent = 'Loading the cells …';
    $('scenario-legend').scrollIntoView({ block: 'nearest' });
    if (cellCache[s.id]) return showCells(s, cellCache[s.id]);
    getJSON(s.cells_file).then(function (table) {
      cellCache[s.id] = table;
      showCells(s, table);
    }).catch(function () { $('scenario-note').textContent = 'The cells of this scenario could not be loaded.'; });
  }

  // ------------------------------------------------------------------ wiring

  function toggleLayer(checkboxId, name, legendId) {
    $(checkboxId).addEventListener('change', function (event) {
      var layer = layers[name];
      if (layer) { if (event.target.checked) layer.addTo(map); else map.removeLayer(layer); }
      if (legendId) $(legendId).hidden = !event.target.checked;
    });
  }

  function start(parts) {
    meta = parts[0];
    meta.ramps.diverging.forEach(function (hex, i) {
      var key = parseInt(hex.substr(1, 2), 16) + ',' + parseInt(hex.substr(3, 2), 16) + ',' + parseInt(hex.substr(5, 2), 16);
      if (lookup[key] === undefined) lookup[key] = i;
    });

    map = L.map('map', { minZoom: 8, maxZoom: 18, zoomSnap: 0.25 });
    map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    map.attributionControl.addAttribution('Data: USGS Landsat, Stadt Wien – data.wien.gv.at, GeoSphere Austria, ' +
      'Stadt Zürich, ESA, Copernicus (<a href="#h-sources">all sources and licences</a>)');
    L.control.scale({ imperial: false }).addTo(map);
    [['raster', 350], ['cells', 405], ['sites', 410], ['outlines', 420], ['points', 430]].forEach(function (pane) {
      map.createPane(pane[0]).style.zIndex = pane[1];
    });
    var vienna = L.latLngBounds(meta.rasters.surface_observed.bounds);
    var zurich = L.latLngBounds(meta.rasters.air_night_zurich.bounds);
    map.fitBounds(vienna);

    L.geoJSON(parts[1], { pane: 'sites', interactive: false, style: { color: INK, weight: 1.2, opacity: 0.55, fill: false } }).addTo(map);
    addSites(parts[2]);
    addStations(parts[3], parts[4]);
    buildCards();
    drawOutlines();
    drawLegend('sites-ramp', 'sites-ticks', meta.sites.ramp, meta.sites.domain, meta.sites.domain[1], meta.sites.domain[0], 5,
      function (v) { return v === 0 ? '0' : signed(v, Math.abs(v) % 1 ? 1 : 0); });
    setRaster(state.raster);
    setWindow('night');

    Array.prototype.forEach.call(document.querySelectorAll('input[name="raster"]'), function (radio) {
      radio.addEventListener('change', function () { setRaster(radio.value); });
    });
    $('opacity').addEventListener('input', function (event) {
      overlays.forEach(function (o) { o.setOpacity(event.target.value / 100); });
    });
    toggleLayer('show-sites', 'sites', 'sites-legend');
    toggleLayer('show-stations', 'stations', 'stations-legend');
    toggleLayer('show-scenarios', 'outlines');
    $('stations-legend').addEventListener('click', function (event) {
      var window = event.target.getAttribute('data-window');
      if (window) setWindow(window);
    });
    $('scenario-legend').addEventListener('click', function (event) {
      var mode = event.target.getAttribute('data-mode');
      if (mode) { state.mode = mode; styleCells(); }
    });
    $('scenario-clear').addEventListener('click', function () { selectScenario(null); });
    document.addEventListener('click', function (event) {
      var view = event.target.getAttribute && event.target.getAttribute('data-view');
      if (view === 'vienna') goTo(vienna);
      if (view === 'zurich') { setRaster('air_night'); goTo(zurich); }
      var pick = event.target.getAttribute && event.target.getAttribute('data-pick');
      if (pick) selectScenario(meta.scenarios.filter(function (s) { return s.id === pick; })[0]);
    });

    map.on('zoomend', function () { updateCrisp(); labelStations(); });
    map.on('click', function (event) {
      var text = readoutText(sample(event.latlng));
      if (!text) return;
      $('readout').textContent = text;
      L.popup({ maxWidth: 260 }).setLatLng(event.latlng).setContent('<p>' + esc(text) + '</p>').openOn(map);
    });
    var pending = null, queued = false;
    map.on('mousemove', function (event) {
      pending = event.latlng;
      if (queued) return;
      queued = true;
      requestAnimationFrame(function () {
        queued = false;
        var text = readoutText(sample(pending));
        $('readout').textContent = text ? 'Under the cursor: ' + text : 'Click the map to read a value.';
      });
    });

    $('sheet-toggle').addEventListener('click', function () {
      var open = $('app').classList.toggle('sheet-open');
      $('sheet-toggle').setAttribute('aria-expanded', String(open));
      $('sheet-toggle-text').textContent = open ? 'Show the map' : 'Show more';
      map.invalidateSize();
    });
    window.addEventListener('resize', function () { map.invalidateSize(); });
  }

  getJSON('meta.json').then(function (m) {
    return Promise.all([m, getJSON(m.boundary.file), getJSON(m.sites.file), getJSON(m.stations.file), getJSON(m.sensors.file)]);
  }).then(start).catch(function (error) {
    var box = $('load-error');
    box.hidden = false;
    box.textContent = 'The map data could not be loaded (' + error.message + '). If you opened the file directly, ' +
      'serve the folder instead: python -m http.server --directory site';
  });
})();
