"""The browser's scenario tool (site/scenario.js) against uhi.scenario, with Node. No network.

The main test runs the committed what-if scenarios of a few sites from the files in site/data/model and
the outlines in tests/data, and asks for the committed numbers again. All 304 take a minute and a half:
HEATMAP_ALL_SCENARIOS=1 runs them all.
"""

import gzip
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from uhi import browser_export as be

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "site" / "scenario.js"
CHECK = ROOT / "tests" / "scenario_check.js"
NODE = shutil.which("node")
TOLERANCE_C = 0.05  # what the page promises: the precomputed numbers within five hundredths of a degree
ROUNDING_C = 1e-4  # what it reaches: the committed tables have four decimals

# The largest car park; one without a 90 m cell centre inside; parks with holes, with several parts, with
# ponds whose removal moves the distance to water (Wasserpark, Florian-Berndl-Gasse), and Schönbrunn.
SAMPLE = ["car_park-18058", "car_park-1597", "park-3", "park-5", "park-14", "park-75"]

pytestmark = pytest.mark.skipif(not NODE, reason="Node is not installed")


def node(script: str, *args: str, stdin: str | None = None, timeout: int = 600) -> str:
    run = subprocess.run([NODE, "-e", script, str(SCENARIO), *args], input=stdin, capture_output=True, text=True, encoding="utf-8",
                         timeout=timeout, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.fixture(scope="module")
def checked():
    sites = [] if os.environ.get("HEATMAP_ALL_SCENARIOS") else ["--sites", ",".join(SAMPLE)]
    run = subprocess.run([NODE, str(CHECK), *sites], capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_browser_gives_the_committed_what_if_numbers(checked):
    assert checked["scenarios"] == (304 if os.environ.get("HEATMAP_ALL_SCENARIOS") else 2 * len(SAMPLE))
    assert checked["within"] == checked["scenarios"] and checked["same_cells"] == checked["scenarios"]
    assert checked["worst_cell_c"] <= ROUNDING_C and checked["worst_summary_c"] <= ROUNDING_C
    assert ROUNDING_C < TOLERANCE_C
    for result in checked["results"]:
        assert all(mine == theirs for mine, theirs in result["counts"].values()), result["site"]
        assert result["inside_differs"] == 0 and result["outside_training_differs"] == 0, result["site"]
        assert result["area_gap_ha"] < 1e-3, result["site"]


def test_a_shape_without_a_cell_centre_says_so(checked):
    penzing = [r for r in checked["results"] if r["site"] == "car_park-1597"]
    assert penzing and all(r["counts"]["inside_cells"] == [0, 0] for r in penzing)


def test_longitude_and_latitude_become_the_model_grid_as_with_proj():
    pyproj = pytest.importorskip("pyproj")
    features = json.loads((ROOT / "results" / "what_if" / "sites.geojson").read_text(encoding="utf-8"))["features"]
    points = []
    for f in features[::5]:
        polygons = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        points += [p for polygon in polygons for ring in polygon for p in ring[::9]]
    points += [[16.18183, 48.1179], [16.57745, 48.32267], [8.54, 47.37]]  # Vienna's corners, and Zurich far west of the zone
    mine = json.loads(node("const S = require(process.argv[1]); const p = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
                           "console.log(JSON.stringify(p.map(q => S.utm33(q[0], q[1]))));", stdin=json.dumps(points)))
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
    worst = max(max(abs(a - b) for a, b in zip(m, to_utm.transform(*p))) for m, p in zip(mine, points))
    assert worst < 1e-3  # metres


def test_shapes_are_rasterized_as_rasterio_does():
    pytest.importorskip("rasterio")
    from rasterio.features import rasterize
    from affine import Affine
    exact = json.loads(gzip.decompress((ROOT / "tests" / "data" / "what_if_outlines_utm33.geojson.gz").read_bytes()))
    features = [f for f in exact["features"] if f["properties"]["site"] in SAMPLE + ["park-1", "park-7"]]
    grid = {"x0": 587445.0, "y0": 5354205.0, "size": 10.0, "width": 3018, "height": 2502}
    script = ("const S = require(process.argv[1]); const fs = require('fs'); const g = JSON.parse(fs.readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(g.features.map(f => { const p = f.geometry.type === 'Polygon' ? [f.geometry.coordinates]"
              " : f.geometry.coordinates; return S.scanRings([].concat(...p), g.grid); })));")
    runs = json.loads(node(script, stdin=json.dumps({"features": features, "grid": grid})))
    transform = Affine(10.0, 0, grid["x0"], 0, -10.0, grid["y0"])
    for feature, stretches in zip(features, runs):
        theirs = rasterize([(feature["geometry"], 1)], out_shape=(grid["height"], grid["width"]), transform=transform,
                           fill=0, dtype="uint8").astype(bool)
        mine = np.zeros_like(theirs)
        for row, first, end in stretches:
            mine[row, first:end] = True
        assert mine.any() and np.array_equal(mine, theirs), feature["properties"]["site"]


def test_built_over_draws_the_covers_as_numpy_does():
    meta = json.loads((ROOT / "site" / "data" / "model" / "model.json").read_text(encoding="utf-8"))
    assert meta["housing_draw"] == be.housing_draw()
    shares = meta["housing"]["shares"]
    names = [n for n in meta["covers"]["codes"] if n in shares]  # the order uhi.features.development_recipe gives
    p = np.array([shares[n] for n in names])
    script = ("const S = require(process.argv[1]); const m = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "const random = S.pcg64(m.state, m.inc); const first = [random(), random(), random()];"
              "const again = S.pcg64(m.state, m.inc); again(); again(); again();"
              "console.log(JSON.stringify({first, draws: Array.from(S.choices(m.p, 20000, again))}));")
    out = json.loads(node(script, stdin=json.dumps({**meta["housing_draw"], "p": list(p)})))
    assert out["first"] == list(np.random.default_rng(0).random(3))
    np.testing.assert_array_equal(out["draws"], np.random.default_rng(0).choice(len(names), size=20003, p=p / p.sum())[3:])


# ---------------------------------------------------------------------------- a shape the reader draws


def test_prepared_sites_drawn_corner_for_corner_give_the_committed_numbers():
    """The draw path: corners in longitude and latitude, the page's checks, back to the grid, the engine, the cell table.

    car_park-17197 has a corner half a metre beyond the page's simplified city line: it must still be taken. Schönbrunn
    (park-3) has holes and park-5 several parts: drawn as cut-out areas and further parts, they give their numbers too.
    """
    sites = SAMPLE + ["car_park-17197"]
    run = subprocess.run([NODE, str(CHECK), "--drawn", "--sites", ",".join(sites)], capture_output=True, text=True, encoding="utf-8",
                         timeout=900, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    drawable = {r["site"] for r in out["results"]}
    assert out["refused"] == {}
    assert drawable == set(sites) - {s for s in out["refused"]} and "car_park-17197" in drawable
    assert out["within"] == out["scenarios"] == 2 * len(drawable) and out["same_cells"] == out["scenarios"]
    assert out["worst_cell_c"] <= ROUNDING_C and out["worst_summary_c"] <= ROUNDING_C
    assert max(r["table_gap_m"] for r in out["results"]) < 1e-3  # the page's cell centres, back on the grid


def test_shapes_that_cannot_be_computed_say_why():
    city = json.loads((ROOT / "site" / "data" / "boundary.geojson").read_text(encoding="utf-8"))
    vienna = next(f for f in city["features"] if f["properties"]["name"] == "Vienna")["geometry"]["coordinates"][0]
    square = lambda lon, lat, d: [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d]]
    shapes = {
        "corners": [[16.37, 48.21], [16.38, 48.21]],
        "crossing": [[16.37, 48.21], [16.38, 48.22], [16.38, 48.21], [16.37, 48.22]],
        "small": square(16.37, 48.21, 0.0001),  # about 15 m by 22 m
        "big": square(16.37, 48.21, 0.02),  # about 3 km by 4.5 km
        "outside": square(16.325, 48.305, 0.002),  # Klosterneuburg
        "ok": square(16.37, 48.21, 0.002),
    }
    script = ("const S = require(process.argv[1]); const i = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "const out = {}; for (const k in i.shapes) { const s = S.drawnShape(i.shapes[k], i.city);"
              "out[k] = { ok: s.ok, reason: s.reason, area: s.area_ha }; } out.limits = S.LIMITS; console.log(JSON.stringify(out));")
    out = json.loads(node(script, stdin=json.dumps({"shapes": shapes, "city": vienna})))
    for reason in ("corners", "crossing", "small", "big", "outside"):
        assert out[reason] == {**out[reason], "ok": False, "reason": reason}, reason
    assert out["ok"]["ok"] and 10 < out["ok"]["area"] < 15
    assert out["limits"] == {"min_ha": 0.1, "max_ha": 400, "city_margin_m": 50}
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert "Between 0.1 and 400 ha" in page  # the limits the page states are the ones it applies


def test_the_cell_table_of_a_drawn_shape_is_the_one_the_export_writes():
    pytest.importorskip("pyproj")
    import pandas as pd
    from uhi import site_export
    cells = pd.read_csv(ROOT / "results" / "what_if" / "cells.csv")
    cells = cells[(cells["site"] == "car_park-18058") & (cells["cover"] == "trees")]
    theirs = site_export.cell_table(cells, 90.0, "EPSG:32633")
    rows = [{"x": r.x, "y": r.y, "before_c": r.before_c, "change_c": r.change_c, "low_c": r.low_c, "high_c": r.high_c,
             "inside": bool(r.inside), "features_outside_training": int(r.features_outside_training)} for r in cells.itertuples()]
    mine = json.loads(node("const S = require(process.argv[1]);"
                           "console.log(JSON.stringify(S.cellTable(JSON.parse(require('fs').readFileSync(0, 'utf8')), 90)));",
                           stdin=json.dumps(rows)))
    assert mine["columns"] == theirs["columns"] and mine["cell_m"] == theirs["cell_m"]
    np.testing.assert_allclose(mine["u"], theirs["u"], atol=1e-8)
    np.testing.assert_allclose(mine["v"], theirs["v"], atol=1e-8)
    a, b = np.array(mine["cells"], dtype=float), np.array(theirs["cells"], dtype=float)
    np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-6)  # the export keeps six decimals of a degree
    np.testing.assert_allclose(a[:, 2:6], b[:, 2:6], atol=1e-3)  # and three of a degree Celsius
    np.testing.assert_array_equal(a[:, 6:], b[:, 6:])


def test_the_page_offers_drawing_to_every_reader():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    worker = (ROOT / "site" / "scenario-worker.js").read_text(encoding="utf-8")
    script = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    covers = re.findall(r'<input type="radio" name="draw-cover" value="(\w+)"', html)
    assert covers == ["trees", "lawn", "housing", "car_park"]  # the covers of the prepared sites
    assert '<legend data-i18n="draw.cover">' in html and 'id="draw-status" role="status"' in html
    assert 'id="draw-bar" role="group"' in html and 'data-i18n-aria-label="draw.bar"' in html
    for button in ("draw-start", "draw-add", "draw-undo", "draw-done", "draw-cancel"):
        assert re.findall(rf'<button[^>]*type="button"[^>]*id="{button}"|<button[^>]*id="{button}"[^>]*type="button"', html), button
    assert ".draw-buttons button {" in css and "min-height: 44px" in css.split(".draw-buttons button {")[1].split("}")[0]
    assert "min-height: var(--tap)" in css.split(".draw-covers label {")[1].split("}")[0]
    assert ".drawing .crosshair { display: block; }" in css  # the cross for corners set without a pointer
    assert "if (draw.on) { addCorner(map.getCenter()); return; }" in script  # Enter on the map sets a corner
    assert "importScripts('scenario.js')" in worker and "new Worker('scenario-worker.js')" in script
    assert "dashArray: beyond ? '3 2' : null" in script  # cells beyond the training range: an edge, not a colour



def test_a_drawn_shape_can_be_passed_on_as_a_link_and_its_limits_are_said():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    texts = json.loads((ROOT / "site" / "texts.js").read_text(encoding="utf-8").split("window.HEAT_TEXTS = ", 1)[1].rstrip().rstrip(";"))
    # the link: corners kept to 0.000001° as they are set, so that the link holds exactly the corners computed
    assert "ring().corners.push([sixth(latlng.lng), sixth(latlng.lat)]);" in script
    assert "'&draw=' + s.cover + '&corners=' + s.rings.map(" in script and "drawn: readDrawn(found)," in script
    assert "MAX_LINK_CORNERS = 400" in script and "RING_MARK = { hole: 'h:', part: 'p:' }" in script and "COVERS = ['trees', 'lawn', 'housing', 'car_park']" in script
    assert re.search(r'<button class="link draw-share" type="button" id="draw-share" data-i18n="draw.share" hidden>', html)
    assert re.search(r'<input class="draw-link" id="draw-link" type="text" readonly hidden aria-label="[^"]+" data-i18n-aria-label="draw.linkLabel">', html)
    assert 'id="draw-link-status" role="status"' in html
    # the limits of a drawn shape, in both languages: training range and dashed cells among them
    limits = re.findall(r'<li data-i18n="(draw\.limit\.\w+)">', html)
    assert limits == ["draw.limit.what", "draw.limit.small", "draw.limit.beyond", "draw.limit.built", "draw.limit.zurich"]
    assert all(key in texts["de"]["page"] for key in limits)
    beyond = html.split('data-i18n="draw.limit.beyond">')[1].split("</li>")[0]
    assert "trained on" in beyond and "dark dashed edge" in beyond
    assert "trainieren" in texts["de"]["page"]["draw.limit.beyond"].lower() and "gestrichelt" in texts["de"]["page"]["draw.limit.beyond"]


def test_a_shape_that_removes_water_loads_only_the_tiles_it_needs():
    """Ponds in the sample: the distance to water is searched again only around the cells whose nearest water went.

    The bytes a first shape fetches (model, trees, tiles), measured with an engine of its own per scenario. Before
    the narrower search Schönbrunn needed 5.6 MB, Wasserpark 4.6 MB and Florian-Berndl-Gasse 4.6 MB; before
    water.bin.gz, 2.9, 2.2 and 1.9 MB.
    """
    run = subprocess.run([NODE, str(CHECK), "--sizes", "--sites", "park-3,park-14,park-75,car_park-18058"],
                         capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["within"] == out["scenarios"] == 8 and out["worst_cell_c"] <= ROUNDING_C
    sizes = {r["site"]: r["download_bytes"] for r in out["results"]}
    # with water.bin.gz (fetched only for these, as they change water): 1.75, 1.46 and 1.09 MB
    assert sizes["park-3"] < 1.8e6 and sizes["park-14"] < 1.5e6 and sizes["park-75"] < 1.1e6
    assert sizes["car_park-18058"] < 1.25e6


def test_cells_can_be_read_without_a_pointer_and_drawn_shapes_are_listed():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    texts = json.loads((ROOT / "site" / "texts.js").read_text(encoding="utf-8").split("window.HEAT_TEXTS = ", 1)[1].rstrip().rstrip(";"))
    # Enter at the cross, or the button, reads the cell under it: for drawn shapes and prepared what-ifs alike
    assert "if (state.scenario && layers.cells) { readCell(); return; }" in script
    assert re.search(r'<button class="link cell-read" type="button" id="cell-read" data-i18n="cells.read">', html)
    for lang in ("en", "de"):
        for key in ("cell.read", "cell.none", "draw.todayAfter", "draw.row", "th.shape", "th.change", "th.band"):
            assert texts[lang]["ui"][key].strip(), (lang, key)
        assert set(re.findall(r"\{(\w+)\}", texts[lang]["ui"]["cell.read"])) == {"before", "after", "change", "low", "high"}
    # the drawn shapes in the tables, and another cover computes the same corners again
    assert 'id="details-drawn" hidden' in html and 'id="table-drawn"' in html and "'table-drawn'" in script
    assert "if (!draw.on && s && s.drawn && input.checked && input.value !== s.cover) computeDrawn(s.rings, input.value, false, s.city);" in script


def test_the_draw_tool_is_tested_in_a_browser_on_every_run():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  browser:\n", 1)[1]
    assert "playwright-core@" in job and "node tests/draw_smoke.js" in job and "python3 -m http.server 8765" in job


def test_the_corners_of_a_drawn_shape_can_be_edited_with_a_pointer_and_without():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    texts = json.loads((ROOT / "site" / "texts.js").read_text(encoding="utf-8").split("window.HEAT_TEXTS = ", 1)[1].rstrip().rstrip(";"))
    for button in ("draw-delete", "draw-insert"):
        assert re.search(rf'<button type="button" id="{button}" data-i18n="[\w.]+" hidden>', html), button  # shown with a selected corner
    assert re.search(r'<button class="link draw-share" type="button" id="draw-edit" data-i18n="draw.edit" hidden>', html)
    # corners: draggable markers that Tab reaches first, 44 px targets, moved by the arrow keys; Delete and + on them
    assert "pane: 'corners', draggable: true, keyboard: true" in script and "iconSize: [44, 44]" in script
    assert script.index("['corners', 650]") < script.index("['mask', 340]")
    for key in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "'Delete'", "'+'"):
        assert key in script, key
    assert ".corner.selected span {" in css  # the selected corner is larger and ringed, not only another colour
    for lang in ("en", "de"):
        for key in ("draw.cornerLabel", "draw.cornerSelected", "draw.cornerMoved", "draw.cornerDeleted", "draw.cornerAdded"):
            assert texts[lang]["ui"][key].strip(), (lang, key)
    for key in ("draw.delete", "draw.insert", "draw.edit"):
        assert texts["de"]["page"][key].strip()


def test_the_worker_fetches_ahead_while_corners_are_set_and_counts_in_megabytes():
    script = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    worker = (ROOT / "site" / "scenario-worker.js").read_text(encoding="utf-8")
    engine = (ROOT / "site" / "scenario.js").read_text(encoding="utf-8")
    texts = json.loads((ROOT / "site" / "texts.js").read_text(encoding="utf-8").split("window.HEAT_TEXTS = ", 1)[1].rstrip().rstrip(";"))
    assert "draw.worker.postMessage({ warm: [], city: draw.place });" in script and "warmSoon();" in script  # the model at once, tiles as corners come
    assert "e.warm(m.warm, MOST_WARM_TILES)" in worker and "return { run: run, predict: predict, warm: warm };" in engine
    assert "meta.layers.sizes" in worker  # bytes known before a tile is fetched
    for lang in ("en", "de"):
        assert "MB" in texts[lang]["ui"]["draw.progress.tiles"] and "{done}" in texts[lang]["ui"]["draw.progress.tiles"]
    assert "if (m.error === 'nogzip') $('draw-start').disabled = true;" in script
