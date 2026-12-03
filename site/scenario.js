/* The scenario tool of the surface model, in the browser: what would the late-morning summer surface
   temperature do if a shape got a new cover? It follows uhi/scenario.py step by step and reads the files
   that `python -m uhi.browser_export` writes (site/data/model): model.json, trees.bin.gz and the tiles.

   Nothing here touches the page. `HeatScenario.engine(meta, trees, getTile)` takes model.json (parsed),
   the trees (decompressed bytes) and a function that gives a tile's decompressed bytes (or null when the
   tile was not written), and returns `run(shape, cover)`. app.js gives it fetch; tests/scenario_check.js
   gives it the files on disk and holds its answers against the committed what-if results.

   The numbers are those of uhi/scenario.py, step for step:
   - the 10 m pixels whose centre lies in the shape get the new cover (as GDAL rasterizes);
   - the 30 m pixels are means of 3 x 3 such pixels, added up in 64 bits and kept in 32;
   - the means within 150 m and 500 m are sums of whole numbers (values in steps of 2^-20), so they come
     out exactly as in Python, whatever the order of the additions;
   - the distance to water is the distance to the nearest 30 m pixel that is at least half water, at most
     2 km, in 30 m steps as SciPy's distance transform gives it;
   - "built over" draws the covers with numpy's generator (PCG64, seeded with 0), number for number;
   - the trees decide on 32-bit features as the fitted models do; a model's answer is its baseline plus
     its leaves, added up in 64 bits.
*/
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.HeatScenario = api;
})(this, function () {
  'use strict';

  var FINE = 3;                       // 10 m pixels per 30 m pixel, 30 m pixels per 90 m cell
  var MEAN_STEP = Math.pow(2, -20);   // as uhi.features.MEAN_STEP
  var MIN_CHANGE = 1e-4;              // a feature that moves less counts as untouched (uhi.scenario)
  var DEFAULT_HEIGHT_M = 18;
  var LEAF = 1, MISSING_LEFT = 2;
  var f32 = Math.fround;

  if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) throw new Error('This computer stores numbers big-endian; the files are little-endian.');

  // ------------------------------------------------------------------ longitude and latitude to UTM 33N

  // Transverse Mercator after Krüger, to the sixth power of the third flattening (as PROJ's etmerc):
  // well below a millimetre from PROJ within the zone.
  // A projector to any northern UTM zone; Vienna lies in zone 33, Zurich in zone 32.
  function utm(zone) {
    var a = 6378137, f = 1 / 298.257223563, n = f / (2 - f), k0 = 0.9996, lon0 = (zone * 6 - 183) * Math.PI / 180;
    var n2 = n * n, n3 = n2 * n, n4 = n3 * n, n5 = n4 * n, n6 = n5 * n;
    var A = a / (1 + n) * (1 + n2 / 4 + n4 / 64 + n6 / 256);
    var alpha = [
      n / 2 - 2 / 3 * n2 + 5 / 16 * n3 + 41 / 180 * n4 - 127 / 288 * n5 + 7891 / 37800 * n6,
      13 / 48 * n2 - 3 / 5 * n3 + 557 / 1440 * n4 + 281 / 630 * n5 - 1983433 / 1935360 * n6,
      61 / 240 * n3 - 103 / 140 * n4 + 15061 / 26880 * n5 + 167603 / 181440 * n6,
      49561 / 161280 * n4 - 179 / 168 * n5 + 6601661 / 7257600 * n6,
      34729 / 80640 * n5 - 3418889 / 1995840 * n6,
      212378941 / 319334400 * n6
    ];
    var e = 2 * Math.sqrt(n) / (1 + n);
    return function (lon, lat) {
      var phi = lat * Math.PI / 180, lam = lon * Math.PI / 180 - lon0, s = Math.sin(phi);
      var t = Math.sinh(Math.atanh(s) - e * Math.atanh(e * s));
      var xi1 = Math.atan2(t, Math.cos(lam)), eta1 = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
      var xi = xi1, eta = eta1;
      for (var j = 1; j <= 6; j++) {
        xi += alpha[j - 1] * Math.sin(2 * j * xi1) * Math.cosh(2 * j * eta1);
        eta += alpha[j - 1] * Math.cos(2 * j * xi1) * Math.sinh(2 * j * eta1);
      }
      return [500000 + k0 * A * eta, k0 * A * xi];
    };
  }
  var utm33 = utm(33);

  // A GeoJSON Polygon or MultiPolygon geometry (longitude, latitude) as a list of rings in UTM 33N.
  function ringsOf(geometry) {
    var polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    var rings = [];
    polygons.forEach(function (polygon) {
      polygon.forEach(function (ring) { rings.push(ring.map(function (p) { return utm33(p[0], p[1]); })); });
    });
    return rings;
  }

  // Area in hectares (outer rings count, holes are taken off: their sense of turning is the other one).
  function areaHa(rings) {
    var polygons = 0;
    rings.forEach(function (ring) {
      var s = 0;
      for (var i = 0, j = ring.length - 1; i < ring.length; j = i++) s += (ring[j][0] - ring[i][0]) * (ring[j][1] + ring[i][1]);
      polygons += s / 2;
    });
    return Math.abs(polygons) / 1e4;
  }

  // UTM 33N back to longitude and latitude: Krüger's series to the third power for a start, then Newton steps
  // on `utm33`, so that the two are each other's inverse to far below a millimetre.
  function lonlat33(x, y) { return lonlatUtm(33, x, y); }

  function lonlatUtm(zone, x, y) {
    var forward = zone === 33 ? utm33 : utm(zone);
    var a = 6378137, f = 1 / 298.257223563, n = f / (2 - f), k0 = 0.9996, e2 = f * (2 - f), e = Math.sqrt(e2);
    var A = a / (1 + n) * (1 + n * n / 4 + Math.pow(n, 4) / 64);
    var beta = [n / 2 - 2 / 3 * n * n + 37 / 96 * n * n * n, n * n / 48 + n * n * n / 15, 17 / 480 * n * n * n];
    var xi = y / (k0 * A), eta = (x - 500000) / (k0 * A), xi1 = xi, eta1 = eta;
    for (var j = 1; j <= 3; j++) {
      xi1 -= beta[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
      eta1 -= beta[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta);
    }
    var tau1 = Math.sin(xi1) / Math.sqrt(Math.sinh(eta1) * Math.sinh(eta1) + Math.cos(xi1) * Math.cos(xi1)), tau = tau1;
    for (var k = 0; k < 5; k++) {  // conformal latitude back to latitude (Karney 2011)
      var s = Math.sinh(e * Math.atanh(e * tau / Math.sqrt(1 + tau * tau)));
      var ti = tau * Math.sqrt(1 + s * s) - s * Math.sqrt(1 + tau * tau);
      tau += (tau1 - ti) / Math.sqrt(1 + ti * ti) * (1 + (1 - e2) * tau * tau) / ((1 - e2) * Math.sqrt(1 + tau * tau));
    }
    var lon = zone * 6 - 183 + Math.atan2(Math.sinh(eta1), Math.cos(xi1)) * 180 / Math.PI, lat = Math.atan(tau) * 180 / Math.PI;
    for (var step = 0; step < 3; step++) {
      var p = forward(lon, lat), h = 1e-6, px = forward(lon + h, lat), py = forward(lon, lat + h);
      var a11 = (px[0] - p[0]) / h, a12 = (py[0] - p[0]) / h, a21 = (px[1] - p[1]) / h, a22 = (py[1] - p[1]) / h;
      var dx = x - p[0], dy = y - p[1], det = a11 * a22 - a12 * a21;
      lon += (a22 * dx - a12 * dy) / det; lat += (a11 * dy - a21 * dx) / det;
    }
    return [lon, lat];
  }

  // ------------------------------------------------------------------ a shape the reader draws

  // 0.1 ha: ten pixels of 10 m. 400 ha: above the Prater, the largest prepared site. A corner may lie up to 50 m beyond
  // the city's line: the page's boundary is simplified, and the tiles reach 1.3 km beyond the city.
  var LIMITS = { min_ha: 0.1, max_ha: 400, city_margin_m: 50 };

  function nearRing(ring, p, metres) {  // is the point p within `metres` of an edge of the ring (all in UTM)
    for (var i = 0; i + 1 < ring.length; i++) {
      var a = ring[i], b = ring[i + 1], dx = b[0] - a[0], dy = b[1] - a[1], len = dx * dx + dy * dy;
      var s = len ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len)) : 0;
      var ex = a[0] + s * dx - p[0], ey = a[1] + s * dy - p[1];
      if (ex * ex + ey * ey <= metres * metres) return true;
    }
    return false;
  }
  var cityCache = { ring: null, utm: null };

  function insideRing(ring, x, y) {
    var odd = false;
    for (var i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      var a = ring[i], b = ring[j];
      if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
    }
    return odd;
  }

  function crosses(p, q, r, s) {  // do the segments pq and rs cross (touching ends do not count)
    function side(a, b, c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); }
    var d1 = side(r, s, p), d2 = side(r, s, q), d3 = side(p, q, r), d4 = side(p, q, s);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
  }

  function signedArea(ring) {  // closed ring; positive when its corners turn anticlockwise (x east, y north)
    var s = 0;
    for (var i = 0; i + 1 < ring.length; i++) s += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1];
    return s / 2;
  }

  /* A shape a reader drew, as rings the engine takes, or why not. `shape` is the corners of one ring ([lon, lat], in
     order, not closed), or a list of rings {kind, corners}: "outer" (the outline), "hole" (an area cut out of a part)
     and "part" (a further part). `reason` is "corners" (a ring with fewer than three), "crossing" (edges cross, within
     a ring or between two), "hole" (a cut-out not inside a part, or a part or cut-out inside another), "outside"
     (a corner lies in `city`, a ring of [lon, lat], nor within LIMITS.city_margin_m of it), "small" or "big" (the
     area without the cut-outs, see LIMITS). The rings come back closed, parts anticlockwise and cut-outs clockwise,
     so that their signed areas add up to the shape's. */
  function drawnShape(shape, city, limits, zone) {
    limits = limits || LIMITS;
    var project = !zone || zone === 33 ? utm33 : utm(zone);
    var parts = shape.length && typeof shape[0][0] === 'number' ? [{ kind: 'outer', corners: shape }] : shape;
    if (!parts.length || parts.some(function (p) { return p.corners.length < 3; })) return { ok: false, reason: 'corners' };
    var rings = parts.map(function (p) {
      var ring = p.corners.map(function (c) { return project(c[0], c[1]); });
      ring.push(ring[0]);
      var a = signedArea(ring);
      return (p.kind === 'hole') === (a > 0) ? ring.slice().reverse() : ring;
    });
    var area = rings.reduce(function (s, r) { return s + signedArea(r); }, 0) / 1e4;
    // no two edges cross: within a ring (neighbours share a corner) and between rings
    var edges = [];
    rings.forEach(function (r, k) { for (var i = 0; i + 1 < r.length; i++) edges.push([k, i, r[i], r[i + 1], r.length - 1]); });
    for (var a1 = 0; a1 < edges.length; a1++) {
      var e = edges[a1];
      for (var b1 = a1 + 1; b1 < edges.length; b1++) {
        var f = edges[b1];
        if (e[0] === f[0] && (f[1] === e[1] + 1 || (e[1] === 0 && f[1] === e[4] - 1))) continue;
        if (crosses(e[2], e[3], f[2], f[3])) return { ok: false, reason: 'crossing', area_ha: area };
      }
    }
    // a cut-out lies in one part and in no other cut-out; a part lies in no other part
    for (var k = 0; k < rings.length; k++) {
      var p0 = rings[k][0], inParts = 0, inHoles = 0;
      for (var j = 0; j < rings.length; j++) {
        if (j === k || !insideRing(rings[j], p0[0], p0[1])) continue;
        if (parts[j].kind === 'hole') inHoles++; else inParts++;
      }
      if (parts[k].kind === 'hole' ? inParts !== 1 || inHoles : inParts || inHoles) return { ok: false, reason: 'hole', area_ha: area };
    }
    if (city) {
      if (cityCache.ring !== city || cityCache.zone !== zone) {
        cityCache.ring = city; cityCache.zone = zone; cityCache.utm = city.map(function (c) { return project(c[0], c[1]); });
      }
      var away = parts.some(function (p) {
        return p.corners.some(function (c) {
          return !insideRing(city, c[0], c[1]) && !nearRing(cityCache.utm, project(c[0], c[1]), limits.city_margin_m);
        });
      });
      if (away) return { ok: false, reason: 'outside', area_ha: area };
    }
    if (area < limits.min_ha) return { ok: false, reason: 'small', area_ha: area };
    if (area > limits.max_ha) return { ok: false, reason: 'big', area_ha: area };
    return { ok: true, rings: rings, area_ha: area };
  }

  /* The cells of a result as the page draws them (uhi.site_export.cell_table): rows of [lon, lat, before,
     change, low, high, inside, features outside the training range], and two half-edge vectors in degrees. */
  function cellTable(cells, cellM, zone) {
    var back = function (x, y) { return lonlatUtm(zone || 33, x, y); };
    var out = { columns: ['lon', 'lat', 'before_c', 'change_c', 'low_c', 'high_c', 'inside', 'outside_training'],
                cell_m: cellM, u: [0, 0], v: [0, 0], cells: [] };
    if (!cells.length) return out;
    var cx = 0, cy = 0;
    cells.forEach(function (c) { cx += c.x / cells.length; cy += c.y / cells.length; });
    var o = back(cx, cy), e = back(cx + cellM / 2, cy), nn = back(cx, cy + cellM / 2);
    out.u = [e[0] - o[0], e[1] - o[1]];
    out.v = [nn[0] - o[0], nn[1] - o[1]];
    out.cells = cells.map(function (c) {
      var p = back(c.x, c.y);
      return [p[0], p[1], c.before_c, c.change_c, c.low_c, c.high_c, c.inside ? 1 : 0, c.features_outside_training];
    });
    return out;
  }

  // ------------------------------------------------------------------ the shape on a grid

  // The pixels of a north-up grid whose centre lies in the rings, as GDAL fills polygons (rasterio's
  // `rasterize`, which uhi.layout.polygon_mask uses): a scan line through the centres of each row, the
  // crossings of all edges sorted, and the pixels from one crossing to the next filled.
  // `grid` is {x0, y0, size, width, height}. Returns, row by row, [row, firstCol, endCol) stretches.
  // Map coordinates become pixel coordinates as GDAL makes them, through the inverse geotransform
  // (-x0 / size + x * (1 / size)): where an edge runs exactly through a pixel centre, as the diagonal edges of an
  // outline traced from a raster do, (x - x0) / size can round the other way.
  function scanRings(rings, grid) {
    var edges = [], top = Infinity, bottom = -Infinity;
    var ix0 = -grid.x0 / grid.size, ix1 = 1 / grid.size, iy0 = -grid.y0 / -grid.size, iy1 = 1 / -grid.size;
    rings.forEach(function (ring) {
      var px = ring.map(function (p) { return [ix0 + p[0] * ix1, iy0 + p[1] * iy1]; });
      for (var i = 0; i < px.length - 1; i++) {
        var p = px[i], q = px[i + 1];
        if (p[1] === q[1]) continue;
        var lo = p[1] < q[1] ? p : q, hi = p[1] < q[1] ? q : p;
        edges.push([lo[0], lo[1], hi[0], hi[1]]);
        top = Math.min(top, lo[1]); bottom = Math.max(bottom, hi[1]);
      }
    });
    var runs = [];
    var first = Math.max(0, Math.floor(top)), last = Math.min(grid.height - 1, Math.ceil(bottom));
    for (var row = first; row <= last; row++) {
      var y = row + 0.5, xs = [];
      for (var k = 0; k < edges.length; k++) {
        var ed = edges[k];
        if (y >= ed[1] && y < ed[3]) xs.push((y - ed[1]) * (ed[2] - ed[0]) / (ed[3] - ed[1]) + ed[0]);
      }
      xs.sort(function (u, v) { return u - v; });
      for (var m = 0; m + 1 < xs.length; m += 2) {
        var c0 = Math.max(0, Math.floor(xs[m] + 0.5)), c1 = Math.min(grid.width, Math.floor(xs[m + 1] + 0.5));
        if (c1 > c0) runs.push([row, c0, c1]);
      }
    }
    return runs;
  }

  // ------------------------------------------------------------------ numpy's generator, for "built over"

  // PCG64 as numpy has it (step, then XSL-RR output), from the state numpy reaches when seeded with 0.
  function pcg64(state, inc) {
    var MULT = (BigInt('2549297995355413924') << BigInt(64)) + BigInt('4865540595714422341');
    var MASK128 = (BigInt(1) << BigInt(128)) - BigInt(1), MASK64 = (BigInt(1) << BigInt(64)) - BigInt(1);
    var s = BigInt(state), c = BigInt(inc), B64 = BigInt(64), B122 = BigInt(122), B11 = BigInt(11);
    return function random() {  // Generator.random(): 53 bits of the next 64, as a number in [0, 1)
      s = (s * MULT + c) & MASK128;
      var x = ((s >> B64) ^ s) & MASK64, r = s >> B122;
      var out = ((x >> r) | (x << ((B64 - r) & BigInt(63)))) & MASK64;
      return Number(out >> B11) * (1 / 9007199254740992);
    };
  }

  // numpy's Generator.choice(len(p), size, p=p): the running sum of p, scaled to end at 1, searched
  // from the right for each uniform number.
  function choices(p, size, random) {
    var total = p.reduce(function (s, v) { return s + v; }, 0), cdf = [], run = 0;
    p.forEach(function (v) { run += v / total; cdf.push(run); });
    var end = cdf[cdf.length - 1];
    cdf = cdf.map(function (v) { return v / end; });
    var out = new Uint8Array(size);
    for (var i = 0; i < size; i++) {
      var u = random(), lo = 0, hi = cdf.length;
      while (lo < hi) { var mid = (lo + hi) >> 1; if (cdf[mid] <= u) lo = mid + 1; else hi = mid; }
      out[i] = lo;
    }
    return out;
  }

  // ------------------------------------------------------------------ the trees

  function forest(meta, bytes) {
    var arrays = meta.trees.arrays, buffer = bytes.buffer, base = bytes.byteOffset;
    function view(name) {
      var spec = arrays[name], T = spec.type === 'f4' ? Float32Array : Uint8Array;
      if (spec.type === 'f4' && (base + spec.offset) % 4) return new Float32Array(bytes.slice(spec.offset, spec.offset + 4 * spec.length).buffer);
      return new T(buffer, base + spec.offset, spec.length);
    }
    var nodes = view('tree_nodes'), feature = view('feature'), flags = view('flags'), left = view('left'),
        right = view('right'), threshold = view('threshold'), value = view('value');
    var starts = new Int32Array(nodes.length), at = 0;
    for (var t = 0; t < nodes.length; t++) { starts[t] = at; at += nodes[t]; }
    // Every model's prediction for one row of 32-bit features.
    return function predict(x) {
      var out = [], tree = 0;
      meta.trees.models.forEach(function (model) {
        var total = model.baseline;
        for (var k = 0; k < model.trees; k++, tree++) {
          var first = starts[tree], node = 0;
          while (!(flags[first + node] & LEAF)) {
            var i = first + node, v = x[feature[i]];
            var goLeft = v !== v ? (flags[i] & MISSING_LEFT) !== 0 : v <= threshold[i];
            node = goLeft ? left[i] : right[i];
          }
          total += value[first + node];
        }
        out.push(total);
      });
      return out;
    };
  }

  // ------------------------------------------------------------------ the city around a shape

  // The layers of a block of tiles, at 10 m, with the cells' elevation and distance to water.
  // `present` is 0 for pixels beyond the grid or in a tile that was not written: they count as nothing.
  function readTile(bytes, layers, side) {
    var count = side * side, cells = side / 9, at = 0, out = {};
    function plane(size, n) {
      var raw = new Uint8Array(size * n);
      for (var b = 0; b < size; b++) for (var i = 0; i < n; i++) raw[i * size + b] = bytes[at + b * n + i];
      at += size * n;
      return raw.buffer;
    }
    out.cover = bytes.subarray(0, count); at = count;
    out.canopy = bytes.subarray(at, at + count); at += count;
    out.height = new Uint16Array(plane(2, count));
    out.ndvi = new Float32Array(plane(4, count));
    out.elevation = new Float32Array(plane(4, cells * cells));
    out.water_dist_m = new Float32Array(plane(4, cells * cells));
    if (at !== bytes.length) throw new Error('A tile has ' + bytes.length + ' bytes, not ' + at + '.');
    return out;
  }

  // water.bin.gz (decompressed): every cell's distance to water, and per 30 m pixel whether it is at least half water.
  function readWater(meta, bytes) {
    var w = meta.water, n = w.cells[0] * w.cells[1], m = w.pixels[0] * w.pixels[1];
    if (bytes.length !== 4 * n + m) throw new Error('water.bin.gz has ' + bytes.length + ' bytes, not ' + (4 * n + m) + '.');
    return { dist: new Float32Array(bytes.slice(0, 4 * n).buffer), mask: bytes.subarray(4 * n) };
  }

  // `getWater` (optional): water.bin.gz, decompressed, or a function that gives it (or a promise of it) when first
  // asked: only a shape that adds or takes away water needs it. With it, such a shape needs no tiles for the distance
  // to water beyond those around the cells whose distance changes; without it, the tiles within 2 km.
  function engine(meta, treeBytes, getTile, getWater) {
    var waterMap = null, waterReady = null;
    if (getWater instanceof Uint8Array && meta.water) waterMap = readWater(meta, getWater);
    function needWater() {
      if (waterMap || typeof getWater !== 'function' || !meta.water) return Promise.resolve(waterMap);
      if (!waterReady) {
        waterReady = Promise.resolve(getWater()).then(function (bytes) { waterMap = readWater(meta, bytes); return waterMap; });
        waterReady.catch(function () { waterReady = null; }); // asked for again with the next shape
      }
      return waterReady;
    }
    var L = meta.layers, side = L.pixels, grid30 = meta.grid30, t30 = grid30.transform;
    var H10 = L.grid10.height, W10 = L.grid10.width, H30 = grid30.height, W30 = grid30.width;
    var CH = L.cells.height, CW = L.cells.width;
    var x0 = t30[2], y0 = t30[5], cellM = t30[0] * FINE;
    var codes = meta.covers.codes, fractions = meta.covers.fractions;
    var canopyValues = L.canopy_values.map(f32);
    var featureIndex = {};
    meta.features.forEach(function (name, i) { featureIndex[name] = i; });
    var predict = forest(meta, treeBytes);
    var written = {};
    L.tiles.forEach(function (rc) { written[rc[0] + '/' + rc[1]] = true; });
    var cache = {};
    var water = codes.indexOf('water'), building = codes.indexOf('building');
    var quantities = fractions.concat(['height', 'canopy', 'ndvi']);
    var radii = {};
    quantities.forEach(function (q) { radii[q] = q === 'canopy' ? meta.canopy_radii_m : meta.radii_m; });
    var discs = {};
    meta.radii_m.forEach(function (r) { discs[r] = disc(r / t30[0]); });
    var cap = meta.water_distance_cap_m, capPx = Math.ceil(cap / t30[0]);

    function tile(r, c) {
      var key = r + '/' + c;
      if (!written[key]) return Promise.resolve(null);
      if (!cache[key]) { // a tile that could not be fetched is asked for again next time
        cache[key] = Promise.resolve(getTile(r, c)).then(function (bytes) { return bytes && readTile(bytes, L, side); });
        cache[key].catch(function () { delete cache[key]; });
      }
      return cache[key];
    }

    // The 10 m layers of the tiles rows r0..r1, cols c0..c1 (inclusive), as one block.
    function block(r0, r1, c0, c1) {
      var wanted = [];
      for (var r = r0; r <= r1; r++) for (var c = c0; c <= c1; c++) wanted.push([r, c]);
      return Promise.all(wanted.map(function (rc) { return tile(rc[0], rc[1]); })).then(function (tiles) {
        var h = (r1 - r0 + 1) * side, w = (c1 - c0 + 1) * side, cs = side / 9, ch = h / 9, cw = w / 9;
        var b = { row0: r0 * side, col0: c0 * side, h: h, w: w, cover: new Uint8Array(h * w), canopy: new Float32Array(h * w),
                  height: new Float32Array(h * w), ndvi: new Float32Array(h * w).fill(NaN), present: new Uint8Array(h * w),
                  elevation: new Float32Array(ch * cw).fill(NaN), water_dist_m: new Float32Array(ch * cw).fill(NaN) };
        tiles.forEach(function (t, k) {
          if (!t) return;
          var tr = wanted[k][0] - r0, tc = wanted[k][1] - c0;
          for (var i = 0; i < side; i++) {
            var gr = wanted[k][0] * side + i;
            if (gr >= H10) break;
            for (var j = 0; j < side; j++) {
              var gc = wanted[k][1] * side + j;
              if (gc >= W10) break;
              var src = i * side + j, dst = (tr * side + i) * w + tc * side + j;
              b.cover[dst] = t.cover[src];
              b.canopy[dst] = canopyValues[t.canopy[src]];
              b.height[dst] = f32(t.height[src] * L.height_step_m);
              b.ndvi[dst] = t.ndvi[src];
              b.present[dst] = 1;
            }
          }
          for (var ci = 0; ci < cs; ci++) for (var cj = 0; cj < cs; cj++) {
            var dstc = (tr * cs + ci) * cw + tc * cs + cj;
            b.elevation[dstc] = t.elevation[ci * cs + cj];
            b.water_dist_m[dstc] = t.water_dist_m[ci * cs + cj];
          }
        });
        return b;
      });
    }

    // The 30 m layers (uhi.features: cover_fractions and block_mean) of a 10 m block: NaN where absent.
    function thirty(b) {
      var h = b.h / FINE, w = b.w / FINE, out = {};
      quantities.forEach(function (q) { out[q] = new Float32Array(h * w).fill(NaN); });
      var unmapped = [codes.indexOf('none'), codes.indexOf('other')];
      var codeOf = fractions.map(function (name) { return codes.indexOf(name); });
      var counts = new Int32Array(codes.length);
      for (var r = 0; r < h; r++) for (var c = 0; c < w; c++) {
        var top = (r * FINE) * b.w + c * FINE;
        if (!b.present[top]) continue;
        counts.fill(0);
        var hs = 0, cs = 0, ns = 0, nn = 0;
        for (var i = 0; i < FINE; i++) for (var j = 0; j < FINE; j++) {
          var p = top + i * b.w + j;
          counts[b.cover[p]]++;
          hs += b.height[p]; cs += b.canopy[p];
          var v = b.ndvi[p];
          if (v === v) { ns += v; nn++; }
        }
        var k = r * w + c;
        fractions.forEach(function (name, f) {
          var n = name === 'unmapped' ? counts[unmapped[0]] + counts[unmapped[1]] : counts[codeOf[f]];
          out[name][k] = f32(n / 9);
        });
        out.height[k] = f32(hs / 9); out.canopy[k] = f32(cs / 9);
        out.ndvi[k] = nn ? f32(ns / nn) : NaN;
      }
      out.h = h; out.w = w; out.row0 = b.row0 / FINE; out.col0 = b.col0 / FINE;
      return out;
    }

    function disc(radiusPx) {
      var r = Math.floor(radiusPx), offsets = [];
      for (var dy = -r; dy <= r; dy++) {
        var half = Math.floor(Math.sqrt(radiusPx * radiusPx - dy * dy));
        for (var dx = -half; dx <= half; dx++) offsets.push([dy, dx]);
      }
      return { r: r, offsets: offsets };
    }

    // Mean of the finite values within the disc around (r, c), as uhi.features.disc_mean.
    function discMean(a, s, r, c, d) {
      var total = 0, count = 0, offs = d.offsets;
      for (var k = 0; k < offs.length; k++) {
        var rr = r + offs[k][0], cc = c + offs[k][1];
        if (rr < 0 || cc < 0 || rr >= s.h || cc >= s.w) continue;
        var v = a[rr * s.w + cc];
        if (v !== v) continue;
        total += Math.floor(v / MEAN_STEP + 0.5); count++;
      }
      return count ? f32(total / count * MEAN_STEP) : NaN;
    }

    function blockMean(a, s, r, c) {
      var total = 0, count = 0;
      for (var i = 0; i < FINE; i++) for (var j = 0; j < FINE; j++) {
        var v = a[(r + i) * s.w + c + j];
        if (v === v) { total += v; count++; }
      }
      return count ? f32(total / count) : NaN;
    }

    // The feature row of cell (row, col) of the 90 m grid from 30 m layers `s` and the cell layers of `b`.
    function features(s, b, row, col, waterDist) {
      var x = new Array(meta.features.length).fill(NaN);
      var r = row * FINE - s.row0, c = col * FINE - s.col0;
      quantities.forEach(function (q) {
        x[featureIndex[q]] = blockMean(s[q], s, r, c);
        radii[q].forEach(function (radius) { x[featureIndex[q + '_' + radius + 'm']] = discMean(s[q], s, r + 1, c + 1, discs[radius]); });
      });
      var k = (row - b.row0 / 9) * (b.w / 9) + (col - b.col0 / 9);
      x[featureIndex.elevation] = b.elevation[k];
      x[featureIndex.water_dist_m] = waterDist === undefined ? b.water_dist_m[k] : waterDist;
      return x.map(f32);
    }

    // The 10 m layers of block `b` with the pixels of `runs` turned into `cover` (uhi.features.apply_edit).
    function edit(b, runs, cover, heightM) {
      var out = { cover: b.cover.slice(), canopy: b.canopy.slice(), height: b.height.slice(), ndvi: b.ndvi.slice(),
                  present: b.present, h: b.h, w: b.w, row0: b.row0, col0: b.col0 };
      var pixels = [];
      runs.forEach(function (run) {
        for (var c = run[1]; c < run[2]; c++) pixels.push((run[0] - b.row0) * b.w + (c - b.col0));
      });
      var recipe = meta.housing;
      if (cover === 'housing' && recipe) {
        var names = codes.filter(function (name) { return name in recipe.shares; });  // the order numpy drew in
        var draw = choices(names.map(function (n) { return recipe.shares[n]; }), pixels.length,
                           pcg64(meta.housing_draw.state, meta.housing_draw.inc));
        var height = f32(heightM === undefined || heightM === null ? recipe.height_m : heightM), ndvi = f32(recipe.ndvi);
        pixels.forEach(function (p, i) {
          var code = codes.indexOf(names[draw[i]]);
          out.cover[p] = code; out.canopy[p] = 0; out.height[p] = code === building ? height : 0; out.ndvi[p] = ndvi;
        });
        return out;
      }
      if (cover === 'housing') throw new Error('No recipe for "housing" in model.json.');
      var e = meta.edits[cover];
      if (!e) throw new Error('Unknown cover "' + cover + '".');
      var code = codes.indexOf(e.cover), canopy = f32(e.canopy), ndviE = f32(e.ndvi);
      var h = code === building ? f32(heightM === undefined || heightM === null ? DEFAULT_HEIGHT_M : heightM) : 0;
      pixels.forEach(function (p) { out.cover[p] = code; out.canopy[p] = canopy; out.height[p] = h; out.ndvi[p] = ndviE; });
      return out;
    }

    function differs(a, b) { return a !== b && (a === a || b === b); }

    // Distance to the nearest 30 m pixel that is at least half water, at most the cap (as SciPy's
    // distance transform and np.minimum give it in uhi.features.build_features).
    function waterDistance(s, r, c) {
      var best = Infinity;
      for (var dy = -capPx; dy <= capPx; dy++) {
        var rr = r + dy;
        if (rr < 0 || rr >= s.h) continue;
        for (var dx = -capPx; dx <= capPx; dx++) {
          var cc = c + dx;
          if (cc < 0 || cc >= s.w) continue;
          if (s.water[rr * s.w + cc] >= 0.5) { var d2 = dy * dy + dx * dx; if (d2 < best) best = d2; }
        }
      }
      return f32(Math.min(Math.sqrt(best) * t30[0], cap));
    }

    // Boxes of 30 m pixels: [first row, last row, first column, last column] of the whole grid, inclusive.
    function grow(box, m) { return [box[0] - m, box[1] + m, box[2] - m, box[3] + m]; }
    function union(boxes) {
      return boxes.reduce(function (u, b) { return [Math.min(u[0], b[0]), Math.max(u[1], b[1]), Math.min(u[2], b[2]), Math.max(u[3], b[3])]; });
    }
    function boxOf(pixels) { return union(pixels.map(function (p) { return [p[0], p[0], p[1], p[1]]; })); }
    function maskBox(runs) {
      return union(runs.map(function (run) { return [Math.floor(run[0] / FINE), Math.floor(run[0] / FINE), Math.floor(run[1] / FINE), Math.floor((run[2] - 1) / FINE)]; }));
    }

    /* While the reader still sets corners: the tiles a shape over these corners ([lon, lat]) will need first, fetched
       into the cache, and nothing computed. They are those within the reach of the means around the corners' box, the
       window `run` starts with. A box that would take more than `most` tiles is left alone. Resolves to the number of
       tiles asked for. */
    function warm(corners, most) {
      if (!corners || !corners.length) return Promise.resolve(0);
      var pts = corners.map(function (c) { return utm33(c[0], c[1]); });
      var rows = pts.map(function (p) { return Math.floor((y0 - p[1]) / t30[0]); });
      var cols = pts.map(function (p) { return Math.floor((p[0] - x0) / t30[0]); });
      var reach = discs[meta.radii_m[meta.radii_m.length - 1]].r, near = 2 * (reach + 1) + FINE, per = side / FINE;
      var box = grow([Math.min.apply(null, rows), Math.max.apply(null, rows), Math.min.apply(null, cols), Math.max.apply(null, cols)], near);
      var r0 = Math.max(0, Math.floor(box[0] / per)), r1 = Math.min(Math.ceil(H10 / side) - 1, Math.floor(box[1] / per));
      var c0 = Math.max(0, Math.floor(box[2] / per)), c1 = Math.min(Math.ceil(W10 / side) - 1, Math.floor(box[3] / per));
      if (r1 < r0 || c1 < c0 || (r1 - r0 + 1) * (c1 - c0 + 1) > (most || 64)) return Promise.resolve(0);
      var asked = [];
      for (var r = r0; r <= r1; r++) for (var c = c0; c <= c1; c++) asked.push(tile(r, c));
      return Promise.all(asked).then(function () { return asked.length; });
    }

    // The city in the tiles that hold a box, before and after the edit. The box always holds the whole shape.
    function prepare(box, runs, cover, heightM) {
      var per = side / FINE;  // 30 m pixels per tile
      var t = [Math.max(0, Math.floor(box[0] / per)), Math.min(Math.ceil(H10 / side) - 1, Math.floor(box[1] / per)),
               Math.max(0, Math.floor(box[2] / per)), Math.min(Math.ceil(W10 / side) - 1, Math.floor(box[3] / per))];
      return block(t[0], t[1], t[2], t[3]).then(function (b) {
        return { b: b, s0: thirty(b), s1: thirty(edit(b, runs, cover, heightM)) };
      });
    }

    // The 30 m pixels the edit changed (their box), and those that stopped or started being at least half water.
    function changes(w) {
      var s0 = w.s0, s1 = w.s1, box = null, removed = [], added = [];
      for (var r = 0; r < s0.h; r++) for (var c = 0; c < s0.w; c++) {
        var k = r * s0.w + c, moved = false;
        for (var q = 0; q < quantities.length && !moved; q++) moved = differs(s0[quantities[q]][k], s1[quantities[q]][k]);
        if (!moved) continue;
        var g = [s0.row0 + r, s0.col0 + c];
        box = box ? union([box, [g[0], g[0], g[1], g[1]]]) : [g[0], g[0], g[1], g[1]];
        var was = s0.water[k] >= 0.5, is = s1.water[k] >= 0.5;
        if (was && !is) removed.push(g); else if (is && !was) added.push(g);
      }
      return { box: box, removed: removed, added: added };
    }

    function nearest(pixels, r, c) {  // squared distance in 30 m pixels to the nearest of `pixels`
      var best = Infinity;
      for (var i = 0; i < pixels.length; i++) {
        var dr = pixels[i][0] - r, dc = pixels[i][1] - c, d2 = dr * dr + dc * dc;
        if (d2 < best) best = d2;
      }
      return best;
    }

    /* The same from water.bin.gz, without tiles: the cells' stored distances, and the search on the grid's "at least
       half water" map with the shape's flipped pixels changed. Returns {at: cell -> new distance, box} for the cells
       whose distance changes. */
    function waterFromFile(ch) {
      var at = {}, box = null, after = waterMap.mask.slice(); // the grid's water with the shape's changes
      ch.removed.forEach(function (p) { after[p[0] * W30 + p[1]] = 0; });
      ch.added.forEach(function (p) { after[p[0] * W30 + p[1]] = 1; });
      // The nearest water within the cap, on the whole grid as SciPy searches it. Rows are searched outward from the
      // cell's own, and the search stops at the first row that lies farther than the nearest water found.
      var search = function (r, c) {
        var best = Infinity, c0 = Math.max(0, c - capPx), c1 = Math.min(W30 - 1, c + capPx);
        for (var k = 0; k <= capPx && k * k < best; k++) {
          for (var side = 0; side < (k ? 2 : 1); side++) {
            var rr = side ? r - k : r + k;
            if (rr < 0 || rr >= H30) continue;
            for (var cc = c0, base = rr * W30; cc <= c1; cc++) {
              if (!after[base + cc]) continue;
              var d2 = k * k + (cc - c) * (cc - c);
              if (d2 < best) best = d2;
            }
          }
        }
        return f32(Math.min(Math.sqrt(best) * t30[0], cap));
      };
      var reachBox = grow(boxOf(ch.removed.concat(ch.added)), capPx);
      for (var row = Math.max(0, Math.floor((reachBox[0] - 1) / FINE)); row <= Math.min(CH - 1, Math.floor((reachBox[1] - 1) / FINE)); row++) {
        for (var col = Math.max(0, Math.floor((reachBox[2] - 1) / FINE)); col <= Math.min(CW - 1, Math.floor((reachBox[3] - 1) / FINE)); col++) {
          var before = waterMap.dist[row * CW + col];
          if (before !== before) continue;
          var r = row * FINE + 1, c = col * FINE + 1, now;
          if (ch.removed.length && Math.sqrt(nearest(ch.removed, r, c)) * t30[0] <= before + 1e-3) {
            now = search(r, c); // its nearest water may be gone: the search sees the added water too
          } else if (ch.added.length) {
            now = f32(Math.min(Math.sqrt(nearest(ch.added, r, c)) * t30[0], cap)); // only nearer water counts
            if (!(now < before)) continue;
          } else continue;
          if (now === before) continue;
          at[row * CW + col] = now;
          box = box ? union([box, [r, r, c, c]]) : [r, r, c, c];
        }
      }
      return { at: at, box: box };
    }

    /* Where the distance to water changes, from the cells' stored distances (`w` holds the tiles within the cap of
       every flipped pixel). Removing water matters only to a cell whose nearest water was removed: it is searched
       again ("search"), which needs the map within the cap around it. Added water gives a cell the nearer of the two.
       Returns {at: cell -> distance or "search", searchBox, box}. */
    function waterAfter(w, ch) {
      var at = {}, searchBox = null, box = null, b = w.b, cw = b.w / 9;
      var reachBox = grow(boxOf(ch.removed.concat(ch.added)), capPx);
      for (var row = Math.max(0, Math.floor((reachBox[0] - 1) / FINE)); row <= Math.min(CH - 1, Math.floor((reachBox[1] - 1) / FINE)); row++) {
        for (var col = Math.max(0, Math.floor((reachBox[2] - 1) / FINE)); col <= Math.min(CW - 1, Math.floor((reachBox[3] - 1) / FINE)); col++) {
          var lr = row - b.row0 / 9, lc = col - b.col0 / 9;
          if (lr < 0 || lc < 0 || lr >= b.h / 9 || lc >= cw) continue;
          var before = b.water_dist_m[lr * cw + lc];
          if (before !== before) continue;
          var r = row * FINE + 1, c = col * FINE + 1, key = row * CW + col, cellBox = [r, r, c, c];
          if (ch.removed.length && Math.sqrt(nearest(ch.removed, r, c)) * t30[0] <= before + 1e-3) {
            at[key] = 'search';
            searchBox = searchBox ? union([searchBox, cellBox]) : cellBox;
          } else if (ch.added.length) {
            var now = f32(Math.min(Math.sqrt(nearest(ch.added, r, c)) * t30[0], cap));
            if (now < before) { at[key] = now; box = box ? union([box, cellBox]) : cellBox; }
          }
        }
      }
      return { at: at, searchBox: searchBox, box: box };
    }

    function inside(rings, x, y) {
      var odd = false;
      rings.forEach(function (ring) {
        for (var i = 0, j = ring.length - 1; i < ring.length; j = i++) {
          var a = ring[i], b = ring[j];
          if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
        }
      });
      return odd;
    }

    /* The scenario tool for one shape: `rings` in UTM 33N (see `ringsOf`), `cover` one of the edits of
       model.json or "housing", `heightM` for a building. Resolves to {cells, summary} with the columns and
       keys of uhi.scenario.run. */
    function run(rings, cover, heightM, options) {
      var keep = options && options.features;
      var grid10 = { x0: x0, y0: y0, size: t30[0] / FINE, width: W10, height: H10 };
      var runs = scanRings(rings, grid10);
      var area = areaHa(rings);
      if (!runs.length) return Promise.resolve({ cells: [], summary: summarize([], area, 0) });
      var reach = discs[meta.radii_m[meta.radii_m.length - 1]].r;  // 30 m pixels a mean reaches
      var near = 2 * (reach + 1) + FINE;  // the changed cells, and the means around them
      var first = grow(maskBox(runs), near);
      return prepare(first, runs, cover, heightM).then(function (w) {
        var ch = changes(w);
        if (!ch.box) return [];
        if (!ch.removed.length && !ch.added.length) return cellsOf(w, ch.box, {});
        return needWater().then(function (map) { return map ? withWaterFile(w, ch) : withTiles(w, ch); });
      }).then(function (cells) {
        cells.forEach(function (cell) {
          if (!keep) { delete cell.features_before; delete cell.features_after; }
          var x = x0 + (cell.col + 0.5) * cellM, y = y0 - (cell.row + 0.5) * cellM;
          cell.inside = inside(rings, x, y);
        });
        return { cells: cells, summary: summarize(cells, area, cells.length) };
      });

      // the water of the whole grid at hand: only the cells whose distance changes need their tiles, for their features
      function withWaterFile(w, ch) {
        var found = waterFromFile(ch), keep2 = [first];
        if (found.box) keep2.push(grow(found.box, reach + 2 * FINE));
        var all = union(keep2);
        var inFirst = all[0] >= first[0] && all[1] <= first[1] && all[2] >= first[2] && all[3] <= first[3];
        return (inFirst ? Promise.resolve(w) : prepare(all, runs, cover, heightM)).then(function (w3) { return cellsOf(w3, ch.box, found.at); });
      }

      // without it: the stored distances of the cells within the cap from the tiles, then the map around the cells that change
      function withTiles(w, ch) {
        var flips = boxOf(ch.removed.concat(ch.added));
        return prepare(union([first, grow(flips, capPx + FINE)]), runs, cover, heightM).then(function (w2) {
          var water = waterAfter(w2, ch), boxes = [first];
          if (water.searchBox) boxes.push(grow(water.searchBox, capPx + FINE));
          if (water.box) boxes.push(grow(water.box, reach + 2 * FINE));
          var last = union(boxes);
          var fits = last[0] >= first[0] && last[1] <= first[1] && last[2] >= first[2] && last[3] <= first[3];
          return (fits ? Promise.resolve(w) : prepare(last, runs, cover, heightM)).then(function (w3) { return cellsOf(w3, ch.box, water.at); });
        });
      }
    }

    /* The cells whose features changed, in the order of the grid: those whose means reach a changed pixel, and those
       whose distance to water changed (`water`: cell -> distance, or "search" for the map's own answer). */
    function cellsOf(w, changedBox, water) {
      var b = w.b, s0 = w.s0, s1 = w.s1, reach = discs[meta.radii_m[meta.radii_m.length - 1]].r, wanted = {};
      var lo = grow(changedBox, reach);
      for (var row = Math.max(0, Math.floor((lo[0] - 1) / FINE)); row <= Math.min(CH - 1, Math.floor(lo[1] / FINE)); row++) {
        for (var col = Math.max(0, Math.floor((lo[2] - 1) / FINE)); col <= Math.min(CW - 1, Math.floor(lo[3] / FINE)); col++) wanted[row * CW + col] = true;
      }
      Object.keys(water).forEach(function (key) { wanted[key] = true; });
      var cells = [];
      Object.keys(wanted).map(Number).sort(function (a, z) { return a - z; }).forEach(function (key) {
        var row = Math.floor(key / CW), col = key % CW;
        var lr = row * FINE - s0.row0, lc = col * FINE - s0.col0;
        if (lr < 0 || lc < 0 || lr + FINE > s0.h || lc + FINE > s0.w) return;
        if (!b.present[(lr * FINE) * b.w + lc * FINE]) return;
        var wd = water[key] === 'search' ? waterDistance(s1, lr + 1, lc + 1) : water[key];
        var xb = features(s0, b, row, col), xa = features(s1, b, row, col, wd);
        var most = NaN;
        for (var i = 0; i < xb.length; i++) {
          var dlt = Math.abs(xa[i] - xb[i]);
          if (dlt === dlt && !(most >= dlt)) most = dlt;
        }
        if (most > MIN_CHANGE) cells.push(cell(row, col, xb, xa));
      });
      return cells;
    }

    function cell(row, col, xb, xa) {
      var pb = predict(xb), pa = predict(xa), n = pb.length;
      var delta = pa.map(function (v, i) { return v - pb[i]; });
      var mean = delta.reduce(function (s, v) { return s + v; }, 0) / n;
      var variance = delta.reduce(function (s, v) { return s + (v - mean) * (v - mean); }, 0) / n;
      var half = Math.sqrt(Math.pow(1.96 * Math.sqrt(variance), 2) + Math.pow(meta.held_out_mae_c, 2));
      var lim = meta.training_range, outside = 0;
      xa.forEach(function (v, i) { if (v < lim.low[i] - lim.tolerance || v > lim.high[i] + lim.tolerance) outside++; });
      return {
        row: row, col: col, x: x0 + (col + 0.5) * cellM, y: y0 - (row + 0.5) * cellM,
        before_c: pb.reduce(function (s, v) { return s + v; }, 0) / n,
        change_c: mean, low_c: mean - half, high_c: mean + half, features_outside_training: outside,
        features_before: xb, features_after: xa
      };
    }

    function summarize(cells, area, changed) {
      var summary = { area_ha: area, cells_changed: changed };
      [['inside', true], ['around', false]].forEach(function (part) {
        var some = cells.filter(function (c) { return c.inside === part[1]; });
        if (!some.length) return;
        var mean = function (key) { return some.reduce(function (s, c) { return s + c[key]; }, 0) / some.length; };
        var strongest = some.reduce(function (best, c) { return Math.abs(c.change_c) > Math.abs(best.change_c) ? c : best; }, some[0]);
        summary[part[0]] = { cells: some.length, mean_change_c: mean('change_c'), mean_low_c: mean('low_c'), mean_high_c: mean('high_c'),
                             strongest_change_c: strongest.change_c, before_c: mean('before_c') };
      });
      summary.cells_outside_training_range = cells.filter(function (c) { return c.features_outside_training > 0; }).length;
      if (!summary.inside) summary.note = 'The polygon holds no 90 m cell centre; its effect is spread over neighbours.';
      return summary;
    }

    return { run: run, predict: predict, warm: warm };
  }

  // ------------------------------------------------------------------ Zurich: the night air

  /* The scenario tool of the night-air model (uhi/air_scenario.py) on the files of `python -m uhi.air_browser_export`
     (site/data/air). A cell is a 30 m pixel. The model is linear: per model, intercept + sum(coef * z) with
     z = (x - mean) / scale kept in 32 bits; the change is the full model's, the band combines the five fold models'
     spread with the model's error. `run(rings, cover)` takes rings in the city's UTM zone (meta.utm_zone). */
  function airEngine(meta, getTile) {
    var L = meta.layers, side = L.pixels, t30 = meta.grid30.transform, px = t30[0], x0 = t30[2], y0 = t30[5];
    var H10 = L.grid10.height, W10 = L.grid10.width, H30 = meta.grid30.height, W30 = meta.grid30.width;
    var codes = meta.covers.codes, sealed = meta.covers.sealed, names = meta.features;
    var parts = ['trees', 'water'].concat(sealed);
    var codeOf = {};
    parts.forEach(function (name) { codeOf[name] = codes.indexOf(name); });
    var discs = {};
    meta.radii_m.forEach(function (r) {
      var radius = r / px, half = Math.floor(radius), offsets = [];
      for (var dy = -half; dy <= half; dy++) {
        var w = Math.floor(Math.sqrt(radius * radius - dy * dy));
        for (var dx = -w; dx <= w; dx++) offsets.push([dy, dx]);
      }
      discs[r] = { r: half, offsets: offsets };
    });
    var reach = discs[meta.radii_m[meta.radii_m.length - 1]].r;
    var ref = f32(meta.elevation_ref_m), lim = meta.training_range;
    var models = [meta.models.full].concat(meta.models.folds).map(function (m) {
      return { mean: m.mean.map(f32), scale: m.scale.map(f32), coef: m.coef, intercept: m.intercept };
    });
    var written = {}, cache = {};
    L.tiles.forEach(function (rc) { written[rc[0] + '/' + rc[1]] = true; });

    function readTile(bytes) {
      var n = side * side, n30 = (side / FINE) * (side / FINE), at = 0;
      function plane(count) {
        var raw = new Uint8Array(4 * count);
        for (var b = 0; b < 4; b++) for (var i = 0; i < count; i++) raw[i * 4 + b] = bytes[at + b * count + i];
        at += 4 * count;
        return new Float32Array(raw.buffer);
      }
      var cover = bytes.subarray(0, n); at = n;
      var out = { cover: cover, ndvi: plane(n), elevation: plane(n30), elevation_rel_1km: plane(n30) };
      if (at !== bytes.length) throw new Error('A Zurich tile has ' + bytes.length + ' bytes, not ' + at + '.');
      return out;
    }

    function tile(r, c) {
      var key = r + '/' + c;
      if (!written[key]) return Promise.resolve(null);
      if (!cache[key]) {
        cache[key] = Promise.resolve(getTile(r, c)).then(function (bytes) { return bytes && readTile(bytes); });
        cache[key].catch(function () { delete cache[key]; });
      }
      return cache[key];
    }

    // The 30 m layers the features need, over the tiles that hold a box of 30 m pixels: NaN where absent.
    function prepare(box, runs, cover, phase) {
      var per = side / FINE;
      var r0 = Math.max(0, Math.floor(box[0] / per)), r1 = Math.min(Math.ceil(H10 / side) - 1, Math.floor(box[1] / per));
      var c0 = Math.max(0, Math.floor(box[2] / per)), c1 = Math.min(Math.ceil(W10 / side) - 1, Math.floor(box[3] / per));
      var wanted = [];
      for (var r = r0; r <= r1; r++) for (var c = c0; c <= c1; c++) wanted.push([r, c]);
      return Promise.all(wanted.map(function (rc) { return tile(rc[0], rc[1]); })).then(function (tiles) {
        var h = (r1 - r0 + 1) * side, w = (c1 - c0 + 1) * side, h30 = h / FINE, w30 = w / FINE, s30 = side / FINE;
        var b = { row0: r0 * side, col0: c0 * side, h: h, w: w, cover: new Uint8Array(h * w), ndvi: new Float32Array(h * w).fill(NaN),
                  present: new Uint8Array(h * w), elevation: new Float32Array(h30 * w30).fill(NaN), erel: new Float32Array(h30 * w30).fill(NaN) };
        tiles.forEach(function (tl, k) {
          if (!tl) return;
          var tr = wanted[k][0] - r0, tc = wanted[k][1] - c0;
          for (var i = 0; i < side && wanted[k][0] * side + i < H10; i++) {
            for (var j = 0; j < side && wanted[k][1] * side + j < W10; j++) {
              var dst = (tr * side + i) * w + tc * side + j, src = i * side + j;
              b.cover[dst] = tl.cover[src]; b.ndvi[dst] = tl.ndvi[src]; b.present[dst] = 1;
            }
          }
          for (var ci = 0; ci < s30; ci++) for (var cj = 0; cj < s30; cj++) {
            b.elevation[(tr * s30 + ci) * w30 + tc * s30 + cj] = tl.elevation[ci * s30 + cj];
            b.erel[(tr * s30 + ci) * w30 + tc * s30 + cj] = tl.elevation_rel_1km[ci * s30 + cj];
          }
        });
        return { b: b, s0: thirty(b), s1: thirty(edit(b, runs, cover, phase)) };
      });
    }

    // uhi.eu_layout.apply_edit: "housing" lays rows of building, paving and lawn, counted from the scenario window.
    function edit(b, runs, cover, phase) {
      var out = { cover: b.cover.slice(), ndvi: b.ndvi.slice(), present: b.present, h: b.h, w: b.w, row0: b.row0, col0: b.col0 };
      var hs = meta.housing;
      if (cover !== 'housing' && !meta.edits[cover]) throw new Error('Unknown cover "' + cover + '".');
      runs.forEach(function (run) {
        var row = run[0], kind = cover;
        if (cover === 'housing') {
          var k = ((row - phase) % hs.period_px + hs.period_px) % hs.period_px;
          kind = k < hs.building_px ? 'building' : k < hs.building_px + hs.paved_px ? 'paved' : 'lawn';
        }
        var e = meta.edits[kind], code = codes.indexOf(e.cover), ndvi = f32(e.ndvi);
        for (var c = run[1]; c < run[2]; c++) {
          var p = (row - b.row0) * b.w + (c - b.col0);
          out.cover[p] = code;
          out.ndvi[p] = ndvi;
        }
      });
      return out;
    }

    function thirty(b) {
      var h = b.h / FINE, w = b.w / FINE, out = { h: h, w: w, row0: b.row0 / FINE, col0: b.col0 / FINE };
      parts.concat(['ndvi']).forEach(function (q) { out[q] = new Float32Array(h * w).fill(NaN); });
      var counts = new Int32Array(codes.length);
      for (var r = 0; r < h; r++) for (var c = 0; c < w; c++) {
        var top = (r * FINE) * b.w + c * FINE;
        if (!b.present[top]) continue;
        counts.fill(0);
        var ns = 0, nn = 0;
        for (var i = 0; i < FINE; i++) for (var j = 0; j < FINE; j++) {
          var p = top + i * b.w + j;
          counts[b.cover[p]]++;
          var v = b.ndvi[p];
          if (v === v) { ns += v; nn++; }
        }
        var k = r * w + c;
        for (var q = 0; q < parts.length; q++) out[parts[q]][k] = f32(counts[codeOf[parts[q]]] / 9);
        out.ndvi[k] = nn ? f32(ns / nn) : NaN;
      }
      return out;
    }

    function discMean(a, s, r, c, d) {
      var total = 0, count = 0;
      for (var k = 0; k < d.offsets.length; k++) {
        var rr = r + d.offsets[k][0], cc = c + d.offsets[k][1];
        if (rr < 0 || cc < 0 || rr >= s.h || cc >= s.w) continue;
        var v = a[rr * s.w + cc];
        if (v !== v) continue;
        total += Math.floor(v / MEAN_STEP + 0.5); count++;
      }
      return count ? f32(total / count * MEAN_STEP) : NaN;
    }

    // The model's features of the 30 m pixel (r, c) of the window: uhi.air_model_stats.derive and map_matrix.
    function features(s, b, r, c) {
      var f = {};
      meta.radii_m.forEach(function (radius) {
        var d = discs[radius], sfx = '_' + radius + 'm';
        f['ndvi' + sfx] = discMean(s.ndvi, s, r, c, d);
        parts.forEach(function (q) { f[q + sfx] = discMean(s[q], s, r, c, d); });
        var sum = 0; // Python's sum(): 0, then each share added in 32 bits, in the order of SEALED_PARTS
        sealed.forEach(function (q) { sum = f32(sum + f[q + sfx]); });
        f['sealed' + sfx] = sum;
      });
      f.elevation_rel_1km = b.erel[r * s.w + c];
      f.elevation_above_ref = f32(b.elevation[r * s.w + c] - ref);
      return names.map(function (n) { return f32(f[n]); });
    }

    function predict(x) {
      return models.map(function (m) {
        var y = 0;
        for (var i = 0; i < x.length; i++) y += f32(f32(x[i] - m.mean[i]) / m.scale[i]) * m.coef[i];
        return y + m.intercept;
      });
    }

    // The scenario tool's window around the rings (uhi.air_scenario.window_of): first row and column, rows and columns.
    function windowOf(rings) {
      var b = [Infinity, Infinity, -Infinity, -Infinity], m = meta.scenario_margin_m;
      rings.forEach(function (ring) {
        ring.forEach(function (p) { b = [Math.min(b[0], p[0]), Math.min(b[1], p[1]), Math.max(b[2], p[0]), Math.max(b[3], p[1])]; });
      });
      var c0 = Math.max(Math.floor((b[0] - m - x0) / px), 0), c1 = Math.min(Math.ceil((b[2] + m - x0) / px), W30);
      var r0 = Math.max(Math.floor((b[3] + m - y0) / -px), 0), r1 = Math.min(Math.ceil((b[1] - m - y0) / -px), H30);
      return { r0: r0, c0: c0, rows: r1 - r0, cols: c1 - c0 };
    }

    // Pixels whose centre lies in the rings, found on the window's own grid as the scenario tool does (its origin is
    // not the city grid's, and a point right on an edge falls the same way only if it is computed from the same one).
    function scanWindow(rings, win, size) {
      var k = px / size, origin = { x0: x0 + win.c0 * px, y0: y0 - win.r0 * px, size: size, width: win.cols * k, height: win.rows * k };
      return scanRings(rings, origin).map(function (run) { return [run[0] + win.r0 * k, run[1] + win.c0 * k, run[2] + win.c0 * k]; });
    }

    function run(rings, cover) {
      var win = windowOf(rings), runs = scanWindow(rings, win, px / FINE), area = areaHa(rings);
      if (!runs.length) return Promise.resolve({ cells: [], summary: summary([], area) });
      var phase = FINE * win.r0; // the rows of houses are counted from the window's first row
      var box = runs.reduce(function (u, run) {
        return [Math.min(u[0], Math.floor(run[0] / FINE)), Math.max(u[1], Math.floor(run[0] / FINE)),
                Math.min(u[2], Math.floor(run[1] / FINE)), Math.max(u[3], Math.floor((run[2] - 1) / FINE))];
      }, [Infinity, -Infinity, Infinity, -Infinity]);
      var m = 2 * reach + 1;
      return prepare([box[0] - m, box[1] + m, box[2] - m, box[3] + m], runs, cover, phase).then(function (w) {
        var s0 = w.s0, s1 = w.s1, lo = null, all = parts.concat(['ndvi']);
        for (var r = 0; r < s0.h; r++) for (var c = 0; c < s0.w; c++) {
          var k = r * s0.w + c, moved = false;
          for (var q = 0; q < all.length && !moved; q++) {
            var a = s0[all[q]][k], z = s1[all[q]][k];
            moved = a !== z && (a === a || z === z);
          }
          if (!moved) continue;
          lo = lo ? [Math.min(lo[0], r), Math.max(lo[1], r), Math.min(lo[2], c), Math.max(lo[3], c)] : [r, r, c, c];
        }
        if (!lo) return [];
        var inside30 = {};
        scanWindow(rings, win, px).forEach(function (run) {
          for (var c = run[1]; c < run[2]; c++) inside30[run[0] * W30 + c] = true;
        });
        var cells = [];
        for (var rr = Math.max(0, lo[0] - reach); rr <= Math.min(s0.h - 1, lo[1] + reach); rr++) {
          for (var cc = Math.max(0, lo[2] - reach); cc <= Math.min(s0.w - 1, lo[3] + reach); cc++) {
            var row = s0.row0 + rr, col = s0.col0 + cc;
            if (row >= H30 || col >= W30 || !w.b.present[(rr * FINE) * w.b.w + cc * FINE]) continue;
            var xb = features(s0, w.b, rr, cc), xa = features(s1, w.b, rr, cc), most = 0, ok = true;
            for (var i = 0; i < xb.length; i++) {
              if (xb[i] !== xb[i] || xa[i] !== xa[i]) { ok = false; break; }
              most = Math.max(most, Math.abs(xa[i] - xb[i]));
            }
            if (!ok || !(most > meta.min_change)) continue;
            cells.push(airCell(row, col, xb, xa, inside30[row * W30 + col]));
          }
        }
        return cells;
      }).then(function (cells) { return { cells: cells, summary: summary(cells, area) }; });
    }

    function airCell(row, col, xb, xa, inside) {
      var pb = predict(xb), pa = predict(xa), n = pb.length - 1, change = pa[0] - pb[0], folds = [];
      for (var j = 1; j <= n; j++) folds.push(pa[j] - pb[j]);
      var mean = folds.reduce(function (a, v) { return a + v; }, 0) / n;
      var sd = Math.sqrt(folds.reduce(function (a, v) { return a + (v - mean) * (v - mean); }, 0) / n);
      var half = Math.sqrt(Math.pow(1.96 * sd, 2) + Math.pow(meta.error_c, 2)), outside = 0;
      xa.forEach(function (v, i) { if (v < lim.low[i] - lim.tolerance || v > lim.high[i] + lim.tolerance) outside++; });
      return { row: row, col: col, x: x0 + (col + 0.5) * px, y: y0 - (row + 0.5) * px, before_c: pb[0], change_c: change,
               low_c: change - half, high_c: change + half, features_outside_training: outside, inside: !!inside };
    }

    function summary(cells, area) {
      var out = { label: meta.label, area_ha: area, cells_changed: cells.length };
      [['inside', true], ['around', false]].forEach(function (part) {
        var some = cells.filter(function (c) { return c.inside === part[1]; });
        if (!some.length) return;
        var mean = function (key) { return some.reduce(function (s, c) { return s + c[key]; }, 0) / some.length; };
        var strongest = some.reduce(function (best, c) { return Math.abs(c.change_c) > Math.abs(best.change_c) ? c : best; }, some[0]);
        out[part[0]] = { cells: some.length, mean_change_c: mean('change_c'), mean_low_c: mean('low_c'), mean_high_c: mean('high_c'),
                         strongest_change_c: strongest.change_c, before_c: mean('before_c') };
      });
      out.cells_outside_training_range = cells.filter(function (c) { return c.features_outside_training > 0; }).length;
      if (!out.inside) out.note = 'The polygon holds no 30 m cell centre; its effect is spread over neighbours.';
      return out;
    }

    // While corners are set: the tiles a shape over these corners ([lon, lat]) will need, fetched into the cache.
    function warm(corners, most) {
      if (!corners || !corners.length) return Promise.resolve(0);
      var project = utm(meta.utm_zone), pts = corners.map(function (c) { return project(c[0], c[1]); });
      var rows = pts.map(function (p) { return Math.floor((y0 - p[1]) / px); }), cols = pts.map(function (p) { return Math.floor((p[0] - x0) / px); });
      var m = 2 * reach + 1, per = side / FINE;
      var r0 = Math.max(0, Math.floor((Math.min.apply(null, rows) - m) / per)), r1 = Math.min(Math.ceil(H10 / side) - 1, Math.floor((Math.max.apply(null, rows) + m) / per));
      var c0 = Math.max(0, Math.floor((Math.min.apply(null, cols) - m) / per)), c1 = Math.min(Math.ceil(W10 / side) - 1, Math.floor((Math.max.apply(null, cols) + m) / per));
      if (r1 < r0 || c1 < c0 || (r1 - r0 + 1) * (c1 - c0 + 1) > (most || 64)) return Promise.resolve(0);
      var asked = [];
      for (var r = r0; r <= r1; r++) for (var c = c0; c <= c1; c++) asked.push(tile(r, c));
      return Promise.all(asked).then(function () { return asked.length; });
    }

    return { run: run, predict: predict, warm: warm, meta: meta };
  }

  return { engine: engine, airEngine: airEngine, utm: utm, lonlatUtm: lonlatUtm, utm33: utm33, lonlat33: lonlat33,
           ringsOf: ringsOf, areaHa: areaHa, scanRings: scanRings,
           pcg64: pcg64, choices: choices, LIMITS: LIMITS, drawnShape: drawnShape, cellTable: cellTable };
});
