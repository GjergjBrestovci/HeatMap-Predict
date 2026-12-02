/* The parts of the results map that need no page: how numbers and texts are written in each language,
   and how the place search matches names and talks to the address service.
   app.js uses them in the browser; tests/test_site_page.py runs them with Node. */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.HeatCore = api;
})(this, function () {
  'use strict';

  var MINUS = '−';

  // ------------------------------------------------------------------ numbers

  function missing(v) { return v === null || v === undefined || isNaN(v); }

  // A number the script has formatted ("2.7"), as the language writes it: German has a decimal comma.
  function decimal(text, lang) { return lang === 'de' ? text.replace('.', ',') : text; }

  // "+2.7", "−0.3", "0.0": a difference, with a real minus sign. null where there is none.
  function signed(v, digits, lang) {
    if (missing(v)) return null;
    var text = Math.abs(v).toFixed(digits === undefined ? 1 : digits);
    if (parseFloat(text) === 0) return decimal(text, lang);
    return (v < 0 ? MINUS : '+') + decimal(text, lang);
  }

  function plain(v, digits, lang) {
    if (missing(v)) return null;
    return (v < 0 ? MINUS : '') + decimal(Math.abs(v).toFixed(digits === undefined ? 1 : digits), lang);
  }

  // A number as index.html writes it in English ("0.67", "1,569", "−3.1"), in the language of the page:
  // German swaps the two marks ("0,67", "1.569").
  function pageNumber(text, lang) {
    if (lang !== 'de') return text;
    return text.replace(/[.,]/g, function (mark) { return mark === '.' ? ',' : '.'; });
  }

  // Back from what is shown ("−3,1 °C", "+2.7") to a number, in either language.
  function shownNumber(text) { return parseFloat(String(text).replace(MINUS, '-').replace(',', '.')); }

  // ------------------------------------------------------------------ texts

  // "{name}: {value} °C" with its values put in.
  function fill(template, values) {
    return String(template).replace(/\{(\w+)\}/g, function (whole, key) {
      return values && values[key] !== undefined && values[key] !== null ? values[key] : whole;
    });
  }

  // The text for `key` in `lang`; English where the language has none, the key itself where nothing has.
  function text(texts, lang, key, values) {
    var found = texts[lang] && texts[lang].ui[key];
    if (found === undefined) found = texts.en.ui[key];
    return found === undefined ? key : fill(found, values);
  }

  // ------------------------------------------------------------------ names, for the search

  // A name as it is compared: lower case, no accents, "ß" as "ss", signs as spaces.
  // With `spelledOut`, umlauts are written the long way first ("ü" as "ue"), as on a keyboard without them.
  function fold(name, spelledOut) {
    var s = String(name).toLowerCase();
    if (spelledOut) s = s.replace(/ä/g, 'ae').replace(/ö/g, 'oe').replace(/ü/g, 'ue');
    s = s.replace(/ß/g, 'ss');
    if (s.normalize) s = s.normalize('NFD').replace(/[̀-ͯ]/g, '');
    return s.replace(/[^a-z0-9]+/g, ' ').trim();
  }

  // How well a folded name fits the folded words that were typed: 0 the same, 1 it starts with them,
  // 2 each typed word starts one of its words, 3 each typed word is somewhere in it; -1 not at all.
  function fit(name, typed) {
    if (name === typed) return 0;
    if (name.indexOf(typed) === 0) return 1;
    var words = name.split(' '), tokens = typed.split(' ');
    var starts = tokens.every(function (t) { return words.some(function (w) { return w.indexOf(t) === 0; }); });
    if (starts) return 2;
    return tokens.every(function (t) { return name.indexOf(t) >= 0; }) ? 3 : -1;
  }

  // An entry of the search list. `names` are all the names it answers to; the first is the one it is sorted by.
  function entry(names, data) {
    var forms = [];
    names.forEach(function (name) {
      [fold(name), fold(name, true)].forEach(function (form) { if (form && forms.indexOf(form) < 0) forms.push(form); });
    });
    return { names: names, forms: forms, data: data };
  }

  // The entries that fit what was typed, the best first; at most `limit` of them.
  function rank(entries, typed, limit) {
    var wanted = fold(typed);
    if (wanted.length < 2) return [];
    var found = [];
    entries.forEach(function (e, order) {
      var best = -1;
      e.forms.forEach(function (form) {
        var f = fit(form, wanted);
        if (f >= 0 && (best < 0 || f < best)) best = f;
      });
      if (best >= 0) found.push({ entry: e, fit: best, order: order });
    });
    found.sort(function (a, b) {
      return a.fit - b.fit || a.entry.forms[0].length - b.entry.forms[0].length || a.order - b.order;
    });
    return found.slice(0, limit || 6).map(function (f) { return f.entry; });
  }

  // The city that what was typed names, if it names one: an address search then goes to that city only.
  function cityNamed(typed) {
    var words = ' ' + fold(typed) + ' ';
    if (/ (wien|vienna) /.test(words)) return 'vienna';
    if (/ (zurich|zuerich) /.test(words)) return 'zurich';
    return null;
  }

  // ------------------------------------------------------------------ the address service (Nominatim)

  // One search inside `box` ([[south, west], [north, east]]): nothing outside it comes back.
  function geocodeUrl(service, typed, box, lang) {
    return service + '?format=jsonv2&addressdetails=1&limit=6&bounded=1' +
      '&viewbox=' + [box[0][1], box[1][0], box[1][1], box[0][0]].join(',') +
      '&accept-language=' + (lang === 'de' ? 'de' : 'en') +
      '&q=' + encodeURIComponent(typed);
  }

  // What the service answered, as places: a name, a line that says where, and the point.
  // Anything that is not a list of places with a point gives no places.
  function geocodePlaces(answer) {
    if (!Array.isArray(answer)) return [];
    var places = [];
    answer.forEach(function (r) {
      var lat = parseFloat(r.lat), lon = parseFloat(r.lon), a = r.address || {};
      if (!isFinite(lat) || !isFinite(lon) || Math.abs(lat) > 85 || Math.abs(lon) > 180) return;
      var street = a.road ? a.road + (a.house_number ? ' ' + a.house_number : '') : '';
      var name = r.name || street || String(r.display_name || '').split(',')[0].trim();
      if (!name) return;
      var town = a.city || a.town || a.village || a.municipality || '';
      var where = [];
      if (street && street !== name) where.push(street);
      var district = a.city_district || a.suburb || '';
      if (district && district !== name && district !== town) where.push(district);
      if (town || a.postcode) where.push(((a.postcode || '') + ' ' + town).trim());
      var detail = where.length ? where.join(', ')
        : String(r.display_name || '').split(',').slice(1, 4).map(function (s) { return s.trim(); }).join(', ');
      places.push({ name: String(name), detail: detail, lat: lat, lon: lon, address: !r.name && !!street });
    });
    // the address itself before the shops and offices that share it; otherwise in the order of the service
    return places.filter(function (p) { return p.address; }).concat(places.filter(function (p) { return !p.address; }));
  }

  // Calls go out one at a time and at least `gap` ms apart, as the service asks. `now` and `later` can be
  // given for a test; in the page they are the clock and setTimeout.
  function spaced(gap, now, later) {
    now = now || function () { return Date.now(); };
    later = later || function (fn, ms) { return setTimeout(fn, ms); };
    var free = 0;
    return function (call) {
      var wait = Math.max(0, free - now());
      free = now() + wait + gap;
      if (wait) later(call, wait); else call();
      return wait;
    };
  }

  return {
    MINUS: MINUS, missing: missing, decimal: decimal, signed: signed, plain: plain, pageNumber: pageNumber,
    shownNumber: shownNumber, fill: fill, text: text, fold: fold, fit: fit, entry: entry, rank: rank,
    cityNamed: cityNamed, geocodeUrl: geocodeUrl, geocodePlaces: geocodePlaces, spaced: spaced
  };
});
