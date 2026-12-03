"""The files for the browser: the packed trees and the tiles of the city. No network.

The first half makes small models and layers; the second half reads the committed files in site/data/model
and holds them against the committed what-if results, which the fitted model wrote.
"""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from sklearn.ensemble import HistGradientBoostingRegressor

from uhi import browser_export as be
from uhi import features as ft

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "site" / "data" / "model"
WHAT_IF = ROOT / "results" / "what_if"


def _fitted(seed=0, rows=600, features=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, features)).astype("float32")
    X[rng.random(X.shape) < 0.05] = np.nan  # missing values take the side the tree learned for them
    y = np.where(np.isnan(X[:, 0]), 1.0, X[:, 0] * 2) + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(scale=0.1, size=rows)
    model = HistGradientBoostingRegressor(max_iter=30, learning_rate=0.2, max_leaf_nodes=15, random_state=seed).fit(X, y)
    return model, X


def test_thresholds_in_32_bits_decide_as_the_model_does():
    rng = np.random.default_rng(1)
    t64 = np.concatenate([rng.normal(size=2000), [0.1, 1 / 3, -2.5e-7, 1e30, np.inf]])
    t32 = be.threshold32(t64)
    assert t32.dtype == np.float32 and (t32.astype("float64") <= t64).all()
    for x in (t64.astype("float32"), np.nextafter(t64.astype("float32"), np.float32(np.inf)),
              np.nextafter(t64.astype("float32"), np.float32(-np.inf))):  # the 32-bit values next to every threshold
        np.testing.assert_array_equal(x.astype("float64") <= t64, x <= t32)


def test_packed_trees_predict_as_the_fitted_models():
    models = [_fitted(0)[0], _fitted(1)[0]]
    X = _fitted(2, rows=400)[1]
    trees, blob = be.pack(models)
    assert [m["trees"] for m in trees["models"]] == [30, 30] and trees["bytes"] == len(blob)
    for name in ("threshold", "value"):
        assert trees["arrays"][name]["offset"] % 4 == 0  # a page can lay 32-bit numbers over the bytes
    own = np.stack([m.predict(X) for m in models])
    packed = be.predict(trees, blob, X)
    assert packed.shape == own.shape and np.abs(packed - own).max() < 1e-5
    check = be.check(models, trees, blob, X)
    assert check["rows"] == 400 and check["worst_difference_c"] < 1e-5
    # another model's trees are found out
    other, _ = be.pack([_fitted(3)[0], _fitted(4)[0]])
    with pytest.raises(SystemExit, match="differ from the fitted models"):
        be.check(models, other, be.pack([_fitted(3)[0], _fitted(4)[0]])[1], X)


def _layers(seed=5, height10=300, width10=390):
    rng = np.random.default_rng(seed)
    cover = rng.integers(0, len(ft.COVER_NAMES), size=(height10, width10)).astype("uint8")
    return {
        "cover": cover,
        "height": np.where(cover == ft.BUILDING, np.round(rng.uniform(3, 215.2, cover.shape), 1), 0).astype("float32"),
        "canopy": rng.choice(np.linspace(0, 1, 117).astype("float32"), size=cover.shape),
        "ndvi": rng.normal(0.3, 0.3, cover.shape).astype("float32"),
        "elevation": rng.uniform(150, 500, (height10 // 3, width10 // 3)).astype("float32"),
    }


def test_tiles_give_back_the_layers_bit_for_bit(tmp_path):
    layers = _layers()
    features = ft.build_features(layers)
    wanted = [(0, 0), (0, 3), (2, 1), (2, 3)]  # the last one lies half outside the grid
    entry = be.write_tiles(layers, features, wanted, tmp_path)
    assert entry["tiles"] == [list(t) for t in wanted] and entry["pixels"] == 126
    assert entry["bytes"] == sum(np.dtype(l["type"]).itemsize * l["values"] for l in entry["layout"]) == 126 * 126 * 8 + 196 * 8
    values = np.array(entry["canopy_values"], dtype="float32")
    for row, col in wanted:
        tile = be.read_tile(gzip.decompress((tmp_path / "tiles" / f"r{row:02d}c{col:02d}.bin.gz").read_bytes()), values)
        r, c = row * 126, col * 126
        for name in ("cover", "height", "canopy", "ndvi"):
            part = layers[name][r:r + 126, c:c + 126]
            assert tile[name].dtype == layers[name].dtype
            assert tile[name][:part.shape[0], :part.shape[1]].tobytes() == part.tobytes(), name
        cells = features["elevation"][row * 14:row * 14 + 14, col * 14:col * 14 + 14]
        assert tile["elevation"][:cells.shape[0], :cells.shape[1]].tobytes() == cells.tobytes()
        assert tile["water_dist_m"].shape == (14, 14)
    half = be.read_tile(gzip.decompress((tmp_path / "tiles" / "r02c03.bin.gz").read_bytes()), values)
    assert np.isnan(half["ndvi"][-1, -1]) and half["cover"][-1, -1] == 0  # beyond the grid: nothing
    assert entry["grid10"] == {"height": 300, "width": 390} and entry["cells"] == {"height": 33, "width": 43}


def test_layers_that_cannot_be_stored_exactly_stop_the_export():
    layers = _layers()
    features = ft.build_features(layers)
    odd = dict(layers, height=layers["height"] + np.float32(0.03))
    with pytest.raises(SystemExit, match="heights"):
        be.encode_layers(odd, features)
    many = dict(layers, canopy=np.random.default_rng(0).random(layers["cover"].shape).astype("float32"))
    with pytest.raises(SystemExit, match="canopy"):
        be.encode_layers(many, features)


def test_the_same_input_gives_the_same_bytes(tmp_path):
    layers = _layers()
    bundle = {"models": [_fitted(0, features=37)[0]], "features": None, "held_out_mae": 0.67,
              "limits": np.zeros((2, 37)), "ndvi_of": {k: 0.3 for k in ("lawn", "trees", "road", "paved", "building", "water")},
              "housing": None, "grid30": {"transform": [30, 0, 0, 0, -30, 0], "width": 130, "height": 100}}
    names = sorted(ft.build_features(layers))
    assert len(names) == 37
    bundle["features"] = names
    files = []
    for folder in (tmp_path / "a", tmp_path / "b"):
        be.write(bundle, layers, [(0, 0), (1, 2)], folder)
        files.append({p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()})
    assert files[0] == files[1] and set(files[0]) == {"model.json", "trees.bin.gz", "water.bin.gz", "tiles/r00c00.bin.gz", "tiles/r01c02.bin.gz"}
    for name, content in files[0].items():
        if name.endswith(".gz"):
            assert content[4:8] == b"\0\0\0\0", name  # no time stamp in the compressed file
    meta = json.loads(files[0]["model.json"])
    assert list(meta) == sorted(meta) and meta["format"] == be.FORMAT
    assert meta["trees"]["sha256"] == hashlib.sha256(gzip.decompress(files[0]["trees.bin.gz"])).hexdigest()
    assert meta["edits"]["trees"] == {"cover": "grass", "canopy": 0.7, "ndvi": 0.3}


# ---------------------------------------------------------------------------- the committed files


def _meta():
    return json.loads((MODEL / "model.json").read_text(encoding="utf-8"))


def test_committed_files_are_what_model_json_says():
    meta = _meta()
    stats = json.loads((ROOT / "results" / "browser_export" / "stats.json").read_text(encoding="utf-8"))
    blob = gzip.decompress((MODEL / "trees.bin.gz").read_bytes())
    assert len(blob) == meta["trees"]["bytes"] == stats["trees"]["bytes"]
    assert hashlib.sha256(blob).hexdigest() == meta["trees"]["sha256"] == stats["trees"]["sha256"]
    assert (MODEL / "trees.bin.gz").stat().st_size == meta["trees"]["compressed_bytes"]
    assert sum(m["trees"] for m in meta["trees"]["models"]) == meta["trees"]["arrays"]["tree_nodes"]["length"] == stats["trees"]["trees"]
    assert meta["check"]["worst_difference_c"] <= be.MAX_DIFFERENCE_C and len(meta["features"]) == 37
    listed = {f"r{r:02d}c{c:02d}.bin.gz" for r, c in meta["layers"]["tiles"]}
    there = {p.name: p for p in (MODEL / "tiles").glob("*")}
    assert set(there) == listed and len(listed) == stats["tiles"]["written"]
    sizes = [p.stat().st_size for p in there.values()]
    assert meta["layers"]["sizes"] == [there[f"r{r:02d}c{c:02d}.bin.gz"].stat().st_size for r, c in meta["layers"]["tiles"]]
    assert sum(sizes) == meta["layers"]["compressed_bytes"]["total"] and max(sizes) == meta["layers"]["compressed_bytes"]["largest"]
    for path in list(there.values()) + [MODEL / "trees.bin.gz"]:
        assert path.read_bytes()[4:8] == b"\0\0\0\0", path.name  # no time stamps
    some = sorted(there.values(), key=lambda p: p.name)[::40]
    assert all(len(gzip.decompress(p.read_bytes())) == meta["layers"]["bytes"] for p in some)


def test_a_first_drawn_shape_costs_a_reader_little_and_the_site_stays_far_below_the_limit():
    meta = _meta()
    assert be.first_download(meta, MODEL) < 1.5e6  # the model and the nine largest tiles
    folder = sum(p.stat().st_size for p in MODEL.rglob("*") if p.is_file())
    assert folder < 30e6  # GitHub Pages publishes up to 1 GB


def _from_tiles(meta, rows, cols):
    """The layers and the two fixed features of a block of tiles, put together again."""
    values = np.array(meta["layers"]["canopy_values"], dtype="float32")
    tiles = [[be.read_tile(gzip.decompress((MODEL / "tiles" / f"r{r:02d}c{c:02d}.bin.gz").read_bytes()), values)
              for c in cols] for r in rows]
    return {name: np.block([[t[name] for t in row] for row in tiles]) for name in tiles[0][0]}


@pytest.mark.parametrize("site", ["car_park-4638", "park-29", "car_park-3966"])
def test_tiles_and_trees_give_the_committed_what_if_results_before_any_change(site):
    # The fitted model wrote results/what_if on GitHub Actions. From the tiles around a site and the packed trees
    # alone, the cells' value "before" must come out again: the files hold the model and the city it sees.
    meta = _meta()
    cells = pd.read_csv(WHAT_IF / "cells.csv")
    cells = cells[cells["site"] == site].drop_duplicates(["row", "col"])
    rows = range(cells["row"].min() // 14 - 1, cells["row"].max() // 14 + 2)  # a tile more on every side: 1.26 km
    cols = range(cells["col"].min() // 14 - 1, cells["col"].max() // 14 + 2)
    block = _from_tiles(meta, rows, cols)
    features = ft.build_features({k: block[k] for k in ("cover", "height", "canopy", "ndvi")} | {"elevation": np.zeros((len(rows) * 42, len(cols) * 42), "float32")})
    features["elevation"], features["water_dist_m"] = block["elevation"], block["water_dist_m"]  # as the model was given them
    X = ft.matrix(features, meta["features"]).reshape(len(rows) * 14, len(cols) * 14, -1)
    mine = X[cells["row"] - rows[0] * 14, cells["col"] - cols[0] * 14]
    blob = gzip.decompress((MODEL / "trees.bin.gz").read_bytes())
    before = be.predict(meta["trees"], blob, mine).mean(axis=0)
    assert len(cells) > 100 and np.abs(before - cells["before_c"].to_numpy()).max() < 1e-3  # the table has four decimals


def test_the_water_file_is_the_water_the_tiles_and_the_model_know():
    """water.bin.gz: every cell's distance to water as the tiles hold it, and the "at least half water" pixels that
    the tiles' cover gives (checked on a block of tiles)."""
    meta = _meta()
    w = meta["water"]
    blob = gzip.decompress((MODEL / w["file"]).read_bytes())
    assert len(blob) == w["bytes"] and hashlib.sha256(blob).hexdigest() == w["sha256"]
    assert (MODEL / w["file"]).stat().st_size == w["compressed_bytes"] and (MODEL / w["file"]).read_bytes()[4:8] == b"\0\0\0\0"
    ch, cw = w["cells"]
    ph, pw = w["pixels"]
    dist = np.frombuffer(blob, dtype="<f4", count=ch * cw).reshape(ch, cw)
    mask = np.frombuffer(blob, dtype="u1", offset=4 * ch * cw).reshape(ph, pw)
    assert (ch, cw) == (meta["layers"]["cells"]["height"], meta["layers"]["cells"]["width"]) and (ph, pw) == (meta["grid30"]["height"], meta["grid30"]["width"])
    tiles = _from_tiles(meta, range(6, 9), range(13, 16))
    r0, c0 = 6 * 14, 13 * 14
    np.testing.assert_array_equal(tiles["water_dist_m"], dist[r0:r0 + 42, c0:c0 + 42])
    water = (ft.cover_fractions(tiles["cover"])["water"] >= 0.5).astype("u1")
    np.testing.assert_array_equal(water, mask[r0 * 3:r0 * 3 + 126, c0 * 3:c0 * 3 + 126])
