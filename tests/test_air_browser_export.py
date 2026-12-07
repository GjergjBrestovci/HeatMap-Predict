"""The files for the browser in Zurich (site/data/air) and the night-air scenario tool in the browser (airEngine)."""

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from uhi import air_browser_export as abe

ROOT = Path(__file__).resolve().parents[1]
AIR = ROOT / "site" / "data" / "air"
NODE = shutil.which("node")


def _meta():
    return json.loads((AIR / "model.json").read_text(encoding="utf-8"))


def test_tiles_give_back_the_layers_bit_for_bit(tmp_path):
    rng = np.random.default_rng(3)
    layers = {"cover": rng.integers(1, 12, size=(300, 390)).astype("u1"), "ndvi": rng.normal(size=(300, 390)).astype("f4"),
              "elevation": (400 + rng.random((100, 130)) * 100).astype("f4")}
    meta = abe.write_tiles(layers, tmp_path)
    assert len(meta["tiles"]) == 3 * 4 and meta["sizes"] == [p.stat().st_size for p in
                                                            (tmp_path / "tiles" / f"r{r:02d}c{c:02d}.bin.gz" for r, c in meta["tiles"])]
    back = abe.read_tile(gzip.decompress((tmp_path / "tiles" / "r01c02.bin.gz").read_bytes()))
    np.testing.assert_array_equal(back["cover"][:, :126], layers["cover"][126:252, 252:378])
    np.testing.assert_array_equal(back["ndvi"], layers["ndvi"][126:252, 252:378])
    np.testing.assert_array_equal(back["elevation_rel_1km"].shape, (42, 42))


def test_committed_files_are_what_model_json_says():
    meta = _meta()
    stats = json.loads((ROOT / "results" / "air_browser_export" / "stats.json").read_text(encoding="utf-8"))
    there = {p.name: p for p in (AIR / "tiles").glob("*.bin.gz")}
    listed = [f"r{r:02d}c{c:02d}.bin.gz" for r, c in meta["layers"]["tiles"]]
    assert set(there) == set(listed) and len(listed) == stats["tiles"]["written"] == 156
    assert meta["layers"]["sizes"] == [there[n].stat().st_size for n in listed]
    assert all(there[n].read_bytes()[4:8] == b"\0\0\0\0" for n in listed)  # no time stamps
    assert len(gzip.decompress(there[listed[40]].read_bytes())) == meta["layers"]["bytes"]
    assert meta["check"]["worst_difference_c"] <= abe.MAX_DIFFERENCE_C and len(meta["models"]["folds"]) == 5
    assert meta["features"] == ["ndvi_150m", "ndvi_500m", "sealed_150m", "sealed_500m", "trees_150m", "trees_500m",
                                "water_500m", "elevation_rel_1km", "elevation_above_ref"]
    assert meta["utm_zone"] == 32 and meta["crs"] == "EPSG:32632" and meta["label"] == "air, night, transferred from other cities"


def test_the_plain_ridge_is_the_fitted_model():
    bundle_path = ROOT / "data" / "cache" / "air_model" / "bundle.joblib"
    if not bundle_path.exists():
        pytest.skip("no air model bundle here (it is an artifact of the analysis workflow)")
    import joblib
    wb = joblib.load(bundle_path)["windows"]["night"]
    X = np.random.default_rng(5).normal(size=(2000, 9)).astype("float32") * 0.3 + np.asarray(wb["model"].named_steps["standardscaler"].mean_, dtype="float32")
    meta = _meta()
    for fitted, mine in [(wb["model"], meta["models"]["full"])] + list(zip(wb["fold_models"], meta["models"]["folds"])):
        assert np.abs(fitted.predict(X) - abe.predict(mine, X)).max() <= abe.MAX_DIFFERENCE_C


@pytest.mark.skipif(not NODE, reason="Node is not installed")
def test_the_browser_gives_the_committed_zurich_examples():
    """The four night-air examples of results/air_model/scenarios, outlines projected by PROJ as the scenario tool
    projects them: the same cells, and the committed numbers to their three decimals (and the small difference
    the committed field example has to a fresh run)."""
    pyproj = pytest.importorskip("pyproj")
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    examples = json.loads((ROOT / "results" / "air_model" / "scenarios" / "examples.geojson").read_text(encoding="utf-8"))
    jobs = []
    for f in examples["features"]:
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        rings = [[list(to_utm.transform(*p)) for p in ring] for poly in polys for ring in poly]
        jobs.append({"name": f["properties"]["name"], "cover": f["properties"]["cover"], "rings": rings})
    script = r"""
      const fs = require('fs'), zlib = require('zlib'), S = require(process.argv[1]), A = process.argv[2];
      const meta = JSON.parse(fs.readFileSync(A + '/model.json'));
      const e = S.airEngine(meta, (r, c) => new Uint8Array(zlib.gunzipSync(fs.readFileSync(A + '/tiles/r' + String(r).padStart(2, '0') + 'c' + String(c).padStart(2, '0') + '.bin.gz'))));
      const jobs = JSON.parse(fs.readFileSync(0, 'utf8'));
      (async () => { const out = []; for (const j of jobs) { const g = await e.run(j.rings, j.cover); out.push({ name: j.name, summary: g.summary,
        cells: g.cells.map(c => [c.row, c.col, c.before_c, c.change_c, c.low_c, c.high_c]) }); } console.log(JSON.stringify(out)); })();
    """
    run = subprocess.run([NODE, "-e", script, str(ROOT / "site" / "scenario.js"), str(AIR)], input=json.dumps(jobs),
                         capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert run.returncode == 0, run.stderr
    import pandas as pd
    for got in json.loads(run.stdout):
        ref = pd.read_csv(ROOT / "results" / "air_model" / "scenarios" / f"{got['name']}_zurich_night_cells.csv", comment="#")
        mine = pd.DataFrame(got["cells"], columns=["row", "col", "before_c", "change_c", "low_c", "high_c"])
        both = ref.merge(mine, on=["row", "col"], suffixes=("", "_js"))
        assert len(both) == len(ref) == len(mine), got["name"]
        worst = max(float((both[c] - both[c + "_js"]).abs().max()) for c in ("before_c", "change_c", "low_c", "high_c"))
        assert worst <= 1e-3, (got["name"], worst)
        assert got["summary"]["label"] == "air, night, transferred from other cities"


@pytest.mark.skipif(not NODE, reason="Node is not installed")
def test_longitude_and_latitude_become_zurichs_utm_zone_as_with_proj():
    pyproj = pytest.importorskip("pyproj")
    points = [[8.44 + 0.019 * i, 47.32 + 0.012 * j] for i in range(11) for j in range(11)]
    mine = json.loads(subprocess.run([NODE, "-e", "const S = require(process.argv[1]); const p = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
                                      "console.log(JSON.stringify(p.map(q => { const u = S.utm(32)(q[0], q[1]); return [u, S.lonlatUtm(32, u[0], u[1])]; })));",
                                      str(ROOT / "site" / "scenario.js")], input=json.dumps(points), capture_output=True, text=True, encoding="utf-8").stdout)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    assert max(max(abs(a - b) for a, b in zip(m[0], to_utm.transform(*p))) for m, p in zip(mine, points)) < 1e-6
    assert max(max(abs(a - b) for a, b in zip(m[1], p)) for m, p in zip(mine, points)) < 1e-9


@pytest.mark.skipif(not NODE, reason="Node is not installed")
def test_the_browser_gives_the_committed_zurich_what_if_numbers():
    """results/air_what_if (python -m uhi.air_what_if on Actions, with the same model as site/data/air): the same
    cells and the committed numbers to the tables' four decimals, plus the ridge's 0.000001 °C. A few sites on every
    run; HEATMAP_ALL_SCENARIOS=1 runs all of them."""
    import os
    results = ROOT / "results" / "air_what_if"
    if not (results / "summary.csv").exists():
        pytest.skip("results/air_what_if is not committed yet (step air-what-if of the analysis workflow)")
    import pandas as pd
    summary = pd.read_csv(results / "summary.csv")
    stats = json.loads((results / "stats.json").read_text(encoding="utf-8"))
    sites = [] if os.environ.get("HEATMAP_ALL_SCENARIOS") else \
        ["--sites", ",".join(summary.drop_duplicates("kind")["site"].tolist() + summary.drop_duplicates("site")["site"].tolist()[-2:])]
    run = subprocess.run([NODE, str(ROOT / "tests" / "air_check.js"), *sites], capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["scenarios"] > 0 and out["within"] == out["scenarios"] and out["same_cells"] == out["scenarios"]
    assert out["worst_cell_c"] <= 1e-4 and out["worst_summary_c"] <= 1e-4
    assert stats["label"] == "air, night, transferred from other cities"
