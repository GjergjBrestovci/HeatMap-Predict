/* "Then and now": land Vienna has built on since 2014, the change of its surface that the satellite saw, and what the
   model of this project predicts for it. Everything the page shows comes from data/backtest.json, written by
   `python -m uhi.site_export --only backtest` from the results of `python -m uhi.backtest`; the aerial photos come
   live from the city's map service.

   The parts that need no page (the verdicts, the rows of the score table, the range of the scatter) are exported
   for tests/test_site_page.py, which runs them with Node. */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.HeatBacktest = api;
})(this, function () {
  'use strict';

  // The city's aerial photos as Web Mercator tiles: 2014, and the newest, which the service names Orthofoto 2022.
  var PHOTOS = {
    then: { url: 'https://maps.wien.gv.at/wmts/lb2014/farbe/google3857/{z}/{y}/{x}.jpeg', year: 2014 },
    now: { url: 'https://maps.wien.gv.at/wmts/lb/farbe/google3857/{z}/{y}/{x}.jpeg', year: 2022 }
  };
  var CREDIT = 'Datenquelle: Stadt Wien – <a href="https://data.wien.gv.at">data.wien.gv.at</a>';
  var SAME = 0.03; // errors per site closer than this (°C) count as the same
  var FIRST = 10; // sites the table shows until the reader asks for all

  // ------------------------------------------------------------------ the parts that need no page

  // Is a site's prediction within the noise of its observation: inside the band that land that did not change
  // shows between the same summers?
  function verdict(site, z) {
    return Math.abs(site.predicted_change_c - site.observed_change_c) <= z * site.noise_sd_c ? 'inside' : 'outside';
  }

  // Is the model right on average? The mean of its errors over the sites, against the margin that chance alone
  // allows that mean: z standard errors.
  function onAverage(sites, z) {
    var errors = sites.map(function (s) { return s.predicted_change_c - s.observed_change_c; });
    var n = errors.length, mean = errors.reduce(function (a, e) { return a + e; }, 0) / n;
    var spread = Math.sqrt(errors.reduce(function (a, e) { return a + (e - mean) * (e - mean); }, 0) / (n - 1));
    var margin = z * spread / Math.sqrt(n);
    return { mean: mean, margin: margin, verdict: Math.abs(mean) <= margin ? 'right' : 'off' };
  }

  // The model's error per site against a guess's: 'smaller', 'same' or 'larger'.
  function comparison(mae, guess) {
    if (mae < guess - SAME) return 'smaller';
    if (mae > guess + SAME) return 'larger';
    return 'same';
  }

  // The range of the scatter in whole degrees: every observation with its noise, every prediction, and zero.
  function extent(sites, z) {
    var lo = 0, hi = 0;
    sites.forEach(function (s) {
      lo = Math.min(lo, s.observed_change_c - z * s.noise_sd_c, s.predicted_change_c);
      hi = Math.max(hi, s.observed_change_c + z * s.noise_sd_c, s.predicted_change_c);
    });
    return [Math.floor(lo), Math.ceil(hi)];
  }

  // The rows of the score table: the observation, each reading of the model, and the two guesses.
  function scoreRows(all) {
    function row(key, s, extra) {
      var out = { key: key, average: s.predicted_mean_c, mae: s.mae_c, r: s.r };
      Object.keys(extra || {}).forEach(function (k) { out[k] = extra[k]; });
      return out;
    }
    var m = all.model_out_of_fold, b = all.baselines;
    return [
      { key: 'observed', average: m.observed_mean_c },
      row('oof', m, { main: true }),
      row('five', all.model_five_with_band, { inside: all.model_five_with_band.observed_inside_band }),
      row('seen', all.model_seen_by_four),
      row('nearby', all.model_with_nearby_out_of_fold),
      row('planner', all.planner_out_of_fold),
      { key: 'same', average: m.observed_mean_c, mae: b.same_average_everywhere_mae_c, guess: true, first: true },
      { key: 'none', average: 0, mae: b.no_change_mae_c, guess: true }
    ];
  }

  var api = { PHOTOS: PHOTOS, verdict: verdict, onAverage: onAverage, comparison: comparison, extent: extent, scoreRows: scoreRows };
  if (typeof window === 'undefined' || typeof document === 'undefined') return api;

  // ------------------------------------------------------------------ the page

  var C = window.HeatCore, TEXTS = window.HEAT_TEXTS, L = window.L;
  var state = { lang: 'en', data: null, site: null, maps: null, fitted: null, width: 0, resizing: null, allSites: false };
  var english = {};
  function $(id) { return document.getElementById(id); }
  function each(selector, fn) { Array.prototype.forEach.call(document.querySelectorAll(selector), fn); }
  function esc(text) {
    return String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function t(key, values) { return C.text(TEXTS, state.lang, key, values); }
  function signed(v, digits) { return C.signed(v, digits === undefined ? 1 : digits, state.lang); }
  function plain(v, digits) { return C.plain(v, digits === undefined ? 1 : digits, state.lang); }
  function degrees(v, digits) { return signed(v, digits) + '\u00a0°C'; } // the unit stays with its number
  function years(span) { return String(span).replace('-', '–'); }
  // A class of the city's land-use map (German in the data) in the language of the page; one without a
  // translation keeps its German name.
  function landUse(name) {
    var key = 'bt.use.' + name, found = t(key);
    return found === key ? name : found;
  }
  function siteTitle(s) {
    return t('bt.site.title', { district: s.district_name || t('bt.site.nodistrict'), ha: plain(s.ha), no: s.site.replace(/^site-/, '') });
  }
  function byId(id) { return state.data.sites.filter(function (s) { return s.site === id; })[0] || null; }
  // The check by eye: built or a building site already in the city's photo of the end of its before window.
  function flagged(s) { return s.photo_seen === 'built' || s.photo_seen === 'building site'; }
  function flag(s, long) {
    return t('bt.flag.' + (long ? 'long.' : '') + (s.photo_seen === 'built' ? 'built' : 'site'), { year: s.photo_year });
  }

  // ---- the address: language and site, so that a link opens the same view
  function readAddress() {
    var found = {};
    location.hash.slice(1).split('&').forEach(function (part) {
      var at = part.indexOf('=');
      if (at > 0) found[part.slice(0, at)] = decodeURIComponent(part.slice(at + 1));
    });
    return found;
  }
  function writeAddress() {
    var parts = [];
    if (state.lang !== 'en') parts.push('lang=' + state.lang);
    if (state.site) parts.push('site=' + state.site.site);
    history.replaceState(null, '', parts.length ? '#' + parts.join('&') : location.pathname + location.search);
    $('bt-back').setAttribute('href', state.lang === 'en' ? './' : './#lang=' + state.lang);
  }

  // ---- the page's own words: English as then-and-now.html has them, German from texts.js
  function writePage() {
    var other = state.lang === 'en' ? null : TEXTS[state.lang].then_and_now;
    each('[data-i18n]', function (el) {
      var key = el.getAttribute('data-i18n');
      if (english[key] === undefined) english[key] = el.innerHTML;
      el.innerHTML = other && other[key] !== undefined ? other[key] : english[key];
    });
    var description = document.querySelector('meta[name="description"]');
    if (english.description === undefined) english.description = description.getAttribute('content');
    description.setAttribute('content', other ? t('bt.description') : english.description);
    document.documentElement.lang = state.lang;
    document.title = document.querySelector('h1').textContent;
    each('#lang button', function (b) { b.setAttribute('aria-pressed', String(b.getAttribute('data-lang') === state.lang)); });
  }

  // ---- the answer: two paragraphs, their verdicts chosen by the numbers
  function writeAnswer() {
    var all = state.data.summary.all, m = all.model_out_of_fold, b = all.baselines, z = state.data.noise_z;
    var sites = state.data.sites, mean = onAverage(sites, z);
    var inside = sites.filter(function (s) { return verdict(s, z) === 'inside'; }).length;
    $('bt-headline').innerHTML = t('bt.headline.' + mean.verdict, {
      n: sites.length, observed: degrees(m.observed_mean_c, 2), predicted: degrees(m.predicted_mean_c, 2), margin: plain(mean.margin, 2)
    });
    $('bt-persite').innerHTML = t('bt.persite', {
      noise: plain(z * all.noise_sd_median_c), inside: inside, n: sites.length, mae: plain(m.mae_c, 2),
      same: plain(b.same_average_everywhere_mae_c, 2), none: plain(b.no_change_mae_c, 2),
      verdict: t('bt.vs.' + comparison(m.mae_c, b.same_average_everywhere_mae_c))
    });
    // two more readings of the observation, among the limits: against fields that stayed fields, and with the
    // before window ending a summer earlier
    var fields = all.against_stable_farmland_out_of_fold, raw = m.observed_mean_c, adjusted = fields.observed_mean_c;
    var between = (m.predicted_mean_c - adjusted) * (m.predicted_mean_c - raw) <= 0;
    $('bt-fields').hidden = false;
    $('bt-fields').innerHTML = t('bt.limit.fields.' + (between ? 'between' : 'outside'),
                                 { trend: degrees(raw - adjusted, 2), adjusted: degrees(adjusted, 2), predicted: degrees(m.predicted_mean_c, 2) });
    var early = all.before_a_summer_earlier, green = all.green_in_the_photo, check = state.data.summary.photo_check;
    $('bt-lag').hidden = !early;
    if (early && green && check) {
      $('bt-lag').innerHTML = t('bt.limit.photos', {
        flagged: check.seen.built + check.seen['building site'], n: sites.length,
        observed: degrees(green.model_out_of_fold.observed_mean_c, 2), predicted: degrees(green.model_out_of_fold.predicted_mean_c, 2),
        early_observed: degrees(early.model_out_of_fold.observed_mean_c, 2), early_predicted: degrees(early.model_out_of_fold.predicted_mean_c, 2) });
    } else if (early) {
      $('bt-lag').innerHTML = t('bt.limit.lag', { n: early.model_out_of_fold.sites, observed: degrees(early.model_out_of_fold.observed_mean_c, 2),
                                                  predicted: degrees(early.model_out_of_fold.predicted_mean_c, 2) });
    }
    var land = state.data.summary.land_use;
    $('bt-count').textContent = t('bt.count', { ha: plain(land.built_over_ha, 0), all: land.sites_at_least_min_ha, measured: land.sites_measured });
  }

  // ---- the scatter: an SVG as wide as its box, so that its words keep their size
  function writeScatter() {
    var box = $('bt-scatter'), sites = state.data.sites, z = state.data.noise_z, range = extent(sites, z);
    state.width = box.clientWidth;
    var W = Math.max(280, Math.min(560, state.width || 420)), H = Math.round(W * 0.9);
    var left = 44, right = 8, top = 8, bottom = 44;
    var sx = (W - left - right) / (range[1] - range[0]), sy = (H - top - bottom) / (range[1] - range[0]);
    function x(v) { return (left + (v - range[0]) * sx).toFixed(1); }
    function y(v) { return (H - bottom - (v - range[0]) * sy).toFixed(1); }
    function line(cls, x1, y1, x2, y2) {
      return '<line class="' + cls + '" x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '"/>';
    }
    var parts = [];
    for (var v = range[0]; v <= range[1]; v++) {
      parts.push(line(v === 0 ? 'bt-zero' : 'bt-grid', x(v), top, x(v), H - bottom));
      parts.push(line(v === 0 ? 'bt-zero' : 'bt-grid', left, y(v), W - right, y(v)));
      parts.push('<text class="bt-tick" x="' + x(v) + '" y="' + (H - bottom + 16) + '" text-anchor="middle">' + esc(signed(v, 0)) + '</text>');
      parts.push('<text class="bt-tick" x="' + (left - 6) + '" y="' + (Number(y(v)) + 4) + '" text-anchor="end">' + esc(signed(v, 0)) + '</text>');
    }
    parts.push(line('bt-diagonal', x(range[0]), y(range[0]), x(range[1]), y(range[1])));
    sites.forEach(function (s) {
      parts.push(line('bt-noise', x(s.observed_change_c - z * s.noise_sd_c), y(s.predicted_change_c),
                      x(s.observed_change_c + z * s.noise_sd_c), y(s.predicted_change_c)));
    });
    // the picked site last, so that it lies on top
    sites.filter(function (s) { return s !== state.site; }).concat(state.site ? [state.site] : []).forEach(function (s) {
      parts.push('<circle class="bt-dot' + (flagged(s) ? ' bt-flagged' : '') + (s === state.site ? ' bt-picked' : '') + '" data-site="' + esc(s.site) + '" cx="' + x(s.observed_change_c) +
                 '" cy="' + y(s.predicted_change_c) + '" r="' + Math.min(4 + 1.4 * s.cells, 13).toFixed(1) + '"><title>' +
                 esc(siteTitle(s) + ': ' + t('bt.dot', { observed: degrees(s.observed_change_c), predicted: degrees(s.predicted_change_c) }) +
                     (flagged(s) ? ' (' + flag(s) + ')' : '')) +
                 '</title></circle>');
    });
    parts.push('<text class="bt-axis" x="' + ((left + W - right) / 2) + '" y="' + (H - 8) + '" text-anchor="middle">' + esc(t('bt.axis.x')) + '</text>');
    parts.push('<text class="bt-axis" transform="translate(13 ' + ((top + H - bottom) / 2) + ') rotate(-90)" text-anchor="middle">' +
               esc(t('bt.axis.y')) + '</text>');
    var m = state.data.summary.all.model_out_of_fold;
    box.innerHTML = '<svg width="' + W + '" height="' + H + '" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' +
      esc(t('bt.scatter.label', { n: m.sites, r: plain(m.r, 2) })) + '">' + parts.join('') + '</svg>';
  }

  // ---- the score table
  function writeScores() {
    var head = ['what', 'average', 'mae', 'r'].map(function (h) { return '<th scope="col">' + esc(t('bt.th.' + h)) + '</th>'; }).join('');
    var body = scoreRows(state.data.summary.all).map(function (row) {
      var label = t('bt.row.' + row.key) + (row.inside === undefined ? '' : ' ' + t('bt.inside', { p: Math.round(row.inside * 100) }));
      var cls = row.main ? 'bt-main-row' : row.first ? 'bt-guess bt-first-guess' : row.guess ? 'bt-guess' : '';
      return '<tr' + (cls ? ' class="' + cls + '"' : '') + '><th scope="row">' + esc(label) + '</th><td>' + esc(degrees(row.average, 2)) +
        '</td><td>' + (row.mae === undefined ? '' : esc(plain(row.mae, 2) + '\u00a0°C')) + '</td><td>' +
        (row.r === undefined || row.r === null ? '' : esc(plain(row.r, 2))) + '</td></tr>';
    }).join('');
    $('bt-scores').innerHTML = '<table class="bt-table bt-scores"><caption class="sr-only">' + esc(t('bt.scores.caption')) +
      '</caption><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table>';
  }

  // ---- the sites: a table whose first column picks a site, the largest first; the first ten until the reader asks
  // for all (a site picked in the scatter shows in any case)
  function writeSites() {
    var z = state.data.noise_z, sites = state.data.sites.slice().sort(function (a, b) { return b.ha - a.ha; });
    var head = ['site', 'observed', 'predicted'].map(function (h) { return '<th scope="col">' + esc(t('bt.th.' + h)) + '</th>'; }).join('');
    var body = sites.map(function (s, i) {
      var picked = s === state.site, shown = state.allSites || i < FIRST || picked;
      return '<tr' + (picked ? ' class="bt-picked-row"' : '') + (shown ? '' : ' hidden') + '><th scope="row"><button class="link" type="button" data-site="' + esc(s.site) +
        '" aria-pressed="' + picked + '">' + esc(siteTitle(s)) + '</button><span class="bt-use">' +
        esc(landUse(s.class_2014) + ' → ' + landUse(s.class_2024)) + '</span>' + (flagged(s) ? '<span class="bt-flag">' + esc(flag(s)) + '</span>' : '') +
        '</th><td>' + esc(signed(s.observed_change_c)) +
        ' <span class="bt-pm">±\u00a0' + esc(plain(z * s.noise_sd_c)) + '</span></td><td>' + esc(signed(s.predicted_change_c)) + '</td></tr>';
    }).join('');
    var more = sites.length <= FIRST ? '' : '<button class="link bt-more" type="button" id="bt-more" aria-controls="bt-sites-table" aria-expanded="' +
      state.allSites + '">' + esc(state.allSites ? t('bt.sites.fewer', { first: FIRST }) : t('bt.sites.all', { n: sites.length })) + '</button>';
    $('bt-sites').innerHTML = '<table class="bt-table bt-sites" id="bt-sites-table"><caption class="sr-only">' + esc(t('bt.sites.caption')) +
      '</caption><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table>' + more;
  }

  // ---- one site: its two photos, side by side and moving together, and its numbers
  function photoMap(id, photo) {
    // Inside a page that scrolls, the wheel scrolls; on a touch screen one finger scrolls and two move the photo.
    var map = L.map(id, { zoomSnap: 0.5, scrollWheelZoom: false, dragging: !L.Browser.mobile });
    map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
    L.tileLayer(photo.url, { maxZoom: 20, maxNativeZoom: 19, attribution: CREDIT }).addTo(map);
    map.outline = L.layerGroup().addTo(map);
    map.getContainer().setAttribute('role', 'group');
    return map;
  }

  function ensureMaps() {
    if (state.maps) return state.maps;
    var then = photoMap('bt-map-then', PHOTOS.then), now = photoMap('bt-map-now', PHOTOS.now), moving = false;
    function follow(from, to) {
      from.on('move', function () {
        if (moving) return;
        moving = true;
        to.setView(from.getCenter(), from.getZoom(), { animate: false });
        moving = false;
      });
    }
    follow(then, now);
    follow(now, then);
    state.maps = { then: then, now: now };
    return state.maps;
  }

  function writeDetail() {
    var s = state.site;
    $('bt-detail').hidden = !s;
    if (!s) return;
    var z = state.data.noise_z, maps = ensureMaps();
    $('bt-detail-title').textContent = siteTitle(s);
    $('bt-detail-what').textContent = t(s.cells === 1 ? 'bt.site.what1' : 'bt.site.what',
                                        { from: landUse(s.class_2014), to: landUse(s.class_2024), cells: s.cells });
    $('bt-detail-flag').hidden = !flagged(s);
    $('bt-detail-flag').textContent = flagged(s) ? flag(s, true) : '';
    $('bt-cap-then').textContent = t('bt.cap.then');
    $('bt-cap-now').textContent = t('bt.cap.now');
    var items = [
      [t('bt.n.before', { years: years(s.before_summers), n: s.scenes_before }), degrees(s.before_c)],
      [t('bt.n.after', { years: years(s.after_summers), n: s.scenes_after }), degrees(s.after_c)],
      [t('bt.n.observed'), degrees(s.observed_change_c) + ' ' + t('bt.n.noise', { low: signed(s.noise_low_c), high: signed(s.noise_high_c) })],
      [t('bt.n.predicted'), degrees(s.predicted_change_c)],
      [t('bt.n.five'), degrees(s.predicted_five_c) + ' ' + t('bt.n.band', { low: signed(s.predicted_low_c), high: signed(s.predicted_high_c) })],
      [t('bt.n.seen'), degrees(s.predicted_seen_c)],
      [t('bt.n.nearby', { ha: plain(s.other_built_over_nearby_ha) }), degrees(s.predicted_with_nearby_c)],
      [t('bt.n.planner'), degrees(s.planned_change_c)]
    ];
    $('bt-numbers').innerHTML = items.map(function (it) { return '<dt>' + esc(it[0]) + '</dt><dd>' + esc(it[1]) + '</dd>'; }).join('');
    $('bt-verdict').textContent = t('bt.verdict.' + verdict(s, z), { band: plain(z * s.noise_sd_c) });
    var fresh = state.fitted !== s.site;
    ['then', 'now'].forEach(function (when) {
      var map = maps[when];
      map.getContainer().setAttribute('aria-label', t('bt.map.label', { year: PHOTOS[when].year }));
      map.invalidateSize();
      if (!fresh) return;
      map.outline.clearLayers();
      L.geoJSON(s.outline, { interactive: false, style: { color: '#fcfcfb', weight: 5, opacity: 0.9, fill: false } }).addTo(map.outline);
      L.geoJSON(s.outline, { interactive: false, style: { color: '#6250d6', weight: 2.5, dashArray: '6 4', fill: false } }).addTo(map.outline);
    });
    if (fresh) {
      maps.then.fitBounds(L.geoJSON(s.outline).getBounds(), { padding: [24, 24], maxZoom: 18, animate: false });
      state.fitted = s.site;
    }
  }

  function pick(site) {
    state.site = site;
    writeAddress();
    writeSites();
    writeScatter();
    writeDetail();
    $('bt-detail').scrollIntoView({ block: 'start' });
    $('bt-detail-title').focus({ preventScroll: true });
  }

  function writeAll() {
    writePage();
    if (!state.data) return;
    writeAnswer();
    writeScatter();
    writeScores();
    writeSites();
    writeDetail();
    writeAddress();
  }

  function start() {
    var asked = readAddress();
    state.lang = TEXTS[asked.lang] ? asked.lang : 'en';
    writePage();
    $('lang').addEventListener('click', function (event) {
      var lang = event.target.getAttribute('data-lang');
      if (!lang || lang === state.lang || !TEXTS[lang]) return;
      state.lang = lang;
      writeAll();
    });
    // a site is picked with its button in the table, or with its dot in the scatter
    document.addEventListener('click', function (event) {
      if (event.target.id === 'bt-more') {
        state.allSites = !state.allSites;
        writeSites();
        $('bt-more').focus();
        return;
      }
      var id = event.target.getAttribute && event.target.getAttribute('data-site');
      var site = id && state.data ? byId(id) : null;
      if (site) pick(site);
    });
    window.addEventListener('resize', function () {
      if (!state.data || $('bt-scatter').clientWidth === state.width) return;
      clearTimeout(state.resizing);
      state.resizing = setTimeout(writeScatter, 150);
    });
    fetch('data/backtest.json').then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (data) {
      state.data = data;
      state.site = asked.site ? byId(asked.site) : null;
      $('bt-status').hidden = true;
      writeAll();
      if (state.site) $('bt-detail').scrollIntoView({ block: 'start' }); // a link to a site opens at it
    }).catch(function () {
      $('bt-status').removeAttribute('data-i18n'); // the message stays when the language changes
      $('bt-status').textContent = t('bt.error');
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
  return api;
});
