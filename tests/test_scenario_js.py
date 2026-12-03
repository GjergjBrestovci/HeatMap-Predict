"""The browser's scenario tool (site/scenario.js) against uhi.scenario, with Node. No network.

The main test runs the committed what-if scenarios of a few sites from the files in site/data/model and
the outlines in tests/data, and asks for the committed numbers again. All 304 take a minute and a half:
HEATMAP_ALL_SCENARIOS=1 runs them all.
"""

import gzip
import json
import os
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
    run = subprocess.run([NODE, "-e", script, str(SCENARIO), *args], input=stdin, capture_output=True, text=True,
                         timeout=timeout, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.fixture(scope="module")
def checked():
    sites = [] if os.environ.get("HEATMAP_ALL_SCENARIOS") else ["--sites", ",".join(SAMPLE)]
    run = subprocess.run([NODE, str(CHECK), *sites], capture_output=True, text=True, timeout=900, cwd=ROOT)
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
