"""Browser export: the surface model as files a web page can compute with.

Usage (from the repository root, after the model step has run):
    python -m uhi.browser_export [--out site/data/model]

Writes `model.json` (what the files are, and everything the scenario tool takes from
the model bundle besides the trees), `trees.bin.gz` (the five fitted tree models) and
`tiles/` (the city as the model sees it, cut into squares of 1.26 km). The page does
not use them yet: they are the ground for a "draw your own" what-if.

Everything is exact. A tree model answers in steps: a cell whose value lies right at
a threshold jumps when the value moves at all, so layers stored coarsely change a few
cells by tenths of a degree however fine the steps (`bit_depth_table` measures it).
The tiles therefore hold the layers as they are, and before a tile is written it is
read back and compared bit by bit.

The same input gives the same bytes: fixed compression, no time stamps, sorted keys.

The trees are written so that a reader of the file gets the model's own numbers:

- A split sends a value left when it is not above the threshold. The model keeps
  thresholds in 64 bits and is given features in 32 bits. Each threshold is stored as
  the largest 32-bit number not above it: for every 32-bit feature value the split
  then decides exactly as in the model.
- Leaf values are stored in 32 bits. A prediction is a sum of 400 of them per model;
  the difference to the model's own sum is measured when the file is written and
  stored in `model.json` (`check.worst_difference_c`), and the export stops if it is
  not far below a thousandth of a degree.

`predict` in this module reads the file format back with numpy. It is the description
of the format that the page's JavaScript has to follow, and the tests hold it against
the fitted models.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import data, layout, scenario
from . import features as ft
from . import model_stats as ms

FORMAT = 1
TILE = 126  # 10 m pixels: 1.26 km, 42 pixels of 30 m, 14 cells of 90 m
TILE_MARGIN_M = 1300.0  # tiles this far around the city are written: a change reaches 500 m, its cells' means another 500 m
HEIGHT_STEP_M = 0.1  # the building heights of the layout are multiples of it
LEAF, MISSING_LEFT = 1, 2  # bits of a node's flags
MAX_DIFFERENCE_C = 1e-4  # packed trees against the fitted models; the export stops above it
ARRAYS = (("tree_nodes", "u1"), ("feature", "u1"), ("flags", "u1"), ("left", "u1"), ("right", "u1"),
          ("threshold", "<f4"), ("value", "<f4"))


def threshold32(thresholds: np.ndarray) -> np.ndarray:
    """The largest 32-bit numbers not above the given 64-bit thresholds.

    For a 32-bit value x, `x <= threshold` in 64 bits is the same as `x <= threshold32`.
    """
    t64 = np.asarray(thresholds, dtype="float64")
    t32 = t64.astype("float32")
    above = t32.astype("float64") > t64  # rounded up: take the next 32-bit number below
    t32[above] = np.nextafter(t32[above], np.float32(-np.inf))
    return t32


def tree_nodes(model) -> list[np.ndarray]:
    """The node tables of a fitted HistGradientBoostingRegressor, one per boosting step."""
    trees = []
    for step in model._predictors:
        if len(step) != 1:
            raise SystemExit("The model has more than one tree per boosting step: not a single regression.")
        trees.append(step[0].nodes)
    return trees


def pack(models: list) -> tuple[dict, bytes]:
    """The fitted models as one block of bytes and the table of what lies where in it.

    All nodes of all trees of all models stand one after the other. Per tree:
    `tree_nodes` (how many nodes it has). Per node: `feature` (which column), `flags`
    (bit 1: a leaf; bit 2: a missing value goes left), `left` and `right` (the next node,
    counted within the tree), `threshold` and `value` (the leaf's part of the
    prediction). A model's prediction is its `baseline` plus the leaf values of its trees.
    """
    columns = {name: [] for name, _ in ARRAYS}
    described = []
    for model in models:
        trees = tree_nodes(model)
        described.append({"trees": len(trees), "baseline": float(np.asarray(model._baseline_prediction).ravel()[0])})
        for nodes in trees:
            if len(nodes) > 255 or (len(nodes) and int(nodes["feature_idx"].max()) > 255):
                raise SystemExit("A tree has more than 255 nodes or features: the file format has one byte for each.")
            if nodes["is_categorical"].any():
                raise SystemExit("The model has categorical splits: the file format has none.")
            leaf = nodes["is_leaf"].astype(bool)
            columns["tree_nodes"].append(np.array([len(nodes)], dtype="u1"))
            columns["feature"].append(np.where(leaf, 0, nodes["feature_idx"]).astype("u1"))
            columns["flags"].append((leaf * LEAF + nodes["missing_go_to_left"].astype(bool) * MISSING_LEFT).astype("u1"))
            columns["left"].append(np.where(leaf, 0, nodes["left"]).astype("u1"))
            columns["right"].append(np.where(leaf, 0, nodes["right"]).astype("u1"))
            columns["threshold"].append(np.where(leaf, 0, threshold32(nodes["num_threshold"])).astype("<f4"))
            columns["value"].append(np.where(leaf, nodes["value"], 0).astype("<f4"))
    blob, arrays = bytearray(), {}
    for name, dtype in ARRAYS:
        data = np.concatenate(columns[name]).astype(dtype)
        blob += b"\0" * (-len(blob) % 4)  # 32-bit numbers start at a multiple of four bytes
        arrays[name] = {"type": dtype.lstrip("<"), "offset": len(blob), "length": int(len(data))}
        blob += data.tobytes()
    return {"models": described, "arrays": arrays, "bytes": len(blob)}, bytes(blob)


def unpack(trees: dict, blob: bytes) -> dict[str, np.ndarray]:
    return {name: np.frombuffer(blob, dtype=("<" if spec["type"] == "f4" else "") + spec["type"],
                                count=spec["length"], offset=spec["offset"])
            for name, spec in trees["arrays"].items()}


def predict(trees: dict, blob: bytes, X: np.ndarray) -> np.ndarray:
    """Predictions of every packed model for the rows of `X` (32-bit features): shape (models, rows)."""
    a = unpack(trees, blob)
    X = np.asarray(X, dtype="float32")
    rows = np.arange(len(X))
    out = np.empty((len(trees["models"]), len(X)), dtype="float64")
    tree, first = 0, 0  # the tree's number, and where its nodes begin
    for m, model in enumerate(trees["models"]):
        total = np.full(len(X), model["baseline"], dtype="float64")
        for _ in range(model["trees"]):
            node = np.zeros(len(X), dtype="int64")
            while True:
                at = first + node
                inner = (a["flags"][at] & LEAF) == 0
                if not inner.any():
                    break
                x = X[rows, a["feature"][at]]
                left = np.where(np.isnan(x), (a["flags"][at] & MISSING_LEFT) != 0, x <= a["threshold"][at])
                node = np.where(inner, np.where(left, a["left"][at], a["right"][at]), node)
            total += a["value"][first + node]
            first += int(a["tree_nodes"][tree])
            tree += 1
        out[m] = total
    return out


# ---------------------------------------------------------------------------- the layers, as tiles


def _shuffled(a: np.ndarray) -> bytes:
    """The bytes of an array plane by plane (all first bytes, all second ones, ...): they compress better."""
    return np.ascontiguousarray(a).view("u1").reshape(-1, a.dtype.itemsize).T.tobytes()


def _unshuffled(blob: bytes, dtype: str, count: int) -> np.ndarray:
    size = np.dtype(dtype).itemsize
    return np.frombuffer(blob, dtype="u1", count=size * count).reshape(size, count).T.copy().view(dtype).ravel()


def tile_layout(tile: int = TILE) -> list[tuple[str, str, int]]:
    """What a tile holds, in the order of its bytes: name, type, how many values.

    At 10 m: `cover` (codes), `canopy` (index into `canopy_values`), `height` (in steps of
    `height_step_m`) and `ndvi`; numbers of more than one byte are stored plane by plane
    (`_shuffled`), little-endian. Per 90 m cell: the two features that no change touches,
    `elevation` and `water_dist_m`, as the model was given them.
    """
    cells = (tile // (ft.FINE * ft.FINE)) ** 2
    return [("cover", "u1", tile * tile), ("canopy", "u1", tile * tile), ("height", "<u2", tile * tile),
            ("ndvi", "<f4", tile * tile), ("elevation", "<f4", cells), ("water_dist_m", "<f4", cells)]


def _padded(a: np.ndarray, row: int, col: int, size: int, fill) -> np.ndarray:
    """A `size` square of `a` from (row, col); beyond the edge of `a` it is `fill`."""
    out = np.full((size, size), fill, dtype=a.dtype)
    part = a[row:row + size, col:col + size]
    out[:part.shape[0], :part.shape[1]] = part
    return out


def encode_layers(layers: dict, features: dict) -> dict:
    """The layers as the whole numbers and floats the tiles store, and the tables to read them back.

    Stops if a layer cannot be stored exactly this way (heights off the 0.1 m steps, more
    than 256 different canopy shares).
    """
    height = layers["height"].astype("float32")
    steps = np.round(height.astype("float64") / HEIGHT_STEP_M)
    if steps.max() > 65535 or not np.array_equal((steps * HEIGHT_STEP_M).astype("float32"), height):
        raise SystemExit("Building heights are not multiples of 0.1 m below 6.5 km: they cannot be stored exactly.")
    canopy = layers["canopy"].astype("float32")
    values = np.unique(canopy)
    if len(values) > 256 or np.isnan(values).any():
        raise SystemExit("The canopy layer has more than 256 different values: it cannot be stored as an index.")
    return {
        "cover": layers["cover"].astype("u1"), "canopy": np.searchsorted(values, canopy).astype("u1"),
        "height": steps.astype("<u2"), "ndvi": layers["ndvi"].astype("<f4"),
        "elevation": features["elevation"].astype("<f4"), "water_dist_m": features["water_dist_m"].astype("<f4"),
        "canopy_values": values,
    }


def tile_bytes(encoded: dict, row: int, col: int, tile: int = TILE) -> bytes:
    """One tile, not yet compressed. `row` and `col` count tiles from the north-west corner of the grid."""
    cells = tile // (ft.FINE * ft.FINE)
    parts = []
    for name, dtype, _ in tile_layout(tile):
        coarse = name in ("elevation", "water_dist_m")
        size = cells if coarse else tile
        fill = np.nan if coarse or name == "ndvi" else 0
        square = _padded(encoded[name], row * size, col * size, size, fill)
        parts.append(_shuffled(square) if square.dtype.itemsize > 1 else square.tobytes())
    return b"".join(parts)


def read_tile(blob: bytes, canopy_values: np.ndarray, tile: int = TILE) -> dict[str, np.ndarray]:
    """A tile as the layers it was cut from (float heights and canopy shares again). The page's reader follows this."""
    cells, out, at = tile // (ft.FINE * ft.FINE), {}, 0
    for name, dtype, count in tile_layout(tile):
        size = np.dtype(dtype).itemsize
        values = _unshuffled(blob[at:at + size * count], dtype, count)
        at += size * count
        side = cells if name in ("elevation", "water_dist_m") else tile
        out[name] = values.reshape(side, side)
    out["height"] = (out["height"].astype("float64") * HEIGHT_STEP_M).astype("float32")
    out["canopy"] = np.asarray(canopy_values, dtype="float32")[out["canopy"]]
    return out


def tiles_near(shape10: tuple[int, int], transform10, area, tile: int = TILE) -> list[tuple[int, int]]:
    """The tiles (row, col) of a 10 m grid that touch `area` (a shapely geometry in the grid's CRS)."""
    from shapely.geometry import box
    found = []
    for row in range(-(-shape10[0] // tile)):
        for col in range(-(-shape10[1] // tile)):
            x0, y1 = transform10 * (col * tile, row * tile)
            x1, y0 = transform10 * ((col + 1) * tile, (row + 1) * tile)
            if box(x0, y0, x1, y1).intersects(area):
                found.append((row, col))
    return found


def write_tiles(layers: dict, features: dict, wanted: list[tuple[int, int]], out: Path, tile: int = TILE) -> dict:
    """Every wanted tile as `tiles/rRRcCC.bin.gz`; returns their entry for `model.json`.

    A tile is read back before it is written and must be, bit for bit, the layers it was cut from.
    """
    folder = out / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.bin.gz"):
        old.unlink()
    encoded = encode_layers(layers, features)
    cells, sizes = tile // (ft.FINE * ft.FINE), []
    originals = {"cover": layers["cover"].astype("u1"), "canopy": layers["canopy"].astype("float32"),
                 "height": layers["height"].astype("float32"), "ndvi": layers["ndvi"].astype("float32"),
                 "elevation": encoded["elevation"], "water_dist_m": encoded["water_dist_m"]}
    for row, col in wanted:
        blob = tile_bytes(encoded, row, col, tile)
        back = read_tile(blob, encoded["canopy_values"], tile)
        for name, original in originals.items():
            size = cells if name in ("elevation", "water_dist_m") else tile
            fill = 0 if name in ("cover", "canopy", "height") else np.nan
            expected = _padded(original, row * size, col * size, size, fill)
            if back[name].tobytes() != expected.astype(back[name].dtype).tobytes():
                raise SystemExit(f"Tile {row}/{col}: the layer {name} does not come back as it went in.")
        packed = gzip.compress(blob, compresslevel=9, mtime=0)
        (folder / f"r{row:02d}c{col:02d}.bin.gz").write_bytes(packed)
        sizes.append(len(packed))
    grid = features["elevation"].shape
    return {
        "folder": "tiles", "name": "r{row:02}c{col:02}.bin.gz", "pixels": tile, "pixel_m": 10.0,
        "layout": [{"name": name, "type": dtype.lstrip("<"), "values": count} for name, dtype, count in tile_layout(tile)],
        "bytes": len(tile_bytes(encoded, *wanted[0], tile)) if wanted else 0,
        "grid10": {"height": int(layers["cover"].shape[0]), "width": int(layers["cover"].shape[1])},
        "cells": {"height": int(grid[0]), "width": int(grid[1])},
        "height_step_m": HEIGHT_STEP_M, "canopy_values": [float(v) for v in encoded["canopy_values"]],
        "tiles": [[int(r), int(c)] for r, c in wanted],
        # each tile's size as it lies on the server, in the order of "tiles": the page says how much is still to load
        "sizes": [int(s) for s in sizes],
        "compressed_bytes": {"total": int(sum(sizes)), "median": int(np.median(sizes)) if sizes else 0,
                             "largest": int(max(sizes)) if sizes else 0},
    }


def bit_depth_table(bundle: dict, layers: dict) -> list[dict]:
    """What storing the layers coarsely would do to the model's answer, over every cell of the grid.

    For the record of why the tiles are exact: the worst cell hardly improves with more bits.
    """
    def stepped(a, low, high, levels):
        step = (high - low) / (levels - 1)
        return (np.clip(np.round((a - low) / step), 0, levels - 1) * step + low).astype("float32")

    exact = ms.ensemble_predict(bundle["models"], scenario.features_of(bundle, layers)).mean(axis=0)
    height, canopy, ndvi = layers["height"], layers["canopy"], layers["ndvi"]
    trials = {
        "all layers in 8 bits": {"height": stepped(height, 0, 255, 256), "canopy": stepped(canopy, 0, 1, 256),
                                 "ndvi": stepped(ndvi, -1, 1, 256)},
        "height in 8 bits (1 m)": {"height": stepped(height, 0, 255, 256)},
        "canopy in 8 bits": {"canopy": stepped(canopy, 0, 1, 256)},
        "ndvi in 8 bits": {"ndvi": stepped(ndvi, -1, 1, 256)},
        "ndvi in 12 bits": {"ndvi": stepped(ndvi, -1, 1, 4096)},
        "ndvi in 16 bits": {"ndvi": stepped(ndvi, -1, 1, 65536)},
    }
    table = []
    for label, changed in trials.items():
        off = np.abs(ms.ensemble_predict(bundle["models"], scenario.features_of(bundle, {**layers, **changed})).mean(axis=0) - exact)
        off = off[np.isfinite(off)]
        table.append({"layers": label, "cells": int(len(off)), "worst_c": float(off.max()),
                      "within_for_999_of_1000_c": float(np.quantile(off, 0.999)), "median_c": float(np.median(off)),
                      "cells_off_by_more_than_0.1_c": int((off > 0.1).sum())})
    return table


def housing_draw() -> dict:
    """Where numpy's generator starts when `apply_edit` scatters the covers of `housing`.

    `default_rng(0)` is PCG64 from a seed sequence; the page takes its state from here as
    decimal strings (128-bit numbers) and steps it on as numpy does, so it draws the same covers.
    """
    state = np.random.default_rng(0).bit_generator.state
    if state["bit_generator"] != "PCG64":
        raise SystemExit(f"numpy's default generator is {state['bit_generator']}, not PCG64: the page draws as PCG64.")
    return {"generator": "PCG64", "seed": 0, "state": str(state["state"]["state"]), "inc": str(state["state"]["inc"])}


def describe(bundle: dict) -> dict:
    """What the scenario tool takes from the bundle besides the trees, and the rules it applies."""
    return {
        "features": list(bundle["features"]),
        "held_out_mae_c": float(bundle["held_out_mae"]),
        "band": "sqrt((1.96 * standard deviation of the models' changes)^2 + held_out_mae_c^2) on either side of their mean",
        "training_range": {"low": [float(v) for v in bundle["limits"][0]], "high": [float(v) for v in bundle["limits"][1]],
                           "tolerance": 1e-6},
        "grid30": bundle["grid30"],
        "covers": {"codes": list(ft.COVER_NAMES), "fractions": list(ft.FRACTION_NAMES),
                   "unmapped": ["none", "other"]},
        "edits": {name: {"cover": ft.COVER_NAMES[code], "canopy": canopy, "ndvi": float(bundle["ndvi_of"][key])}
                  for name, (code, canopy, key) in ft.EDIT_COVERS.items()},
        "housing": bundle.get("housing"),
        "housing_draw": housing_draw(),
        "radii_m": list(ft.RADII_M), "canopy_radii_m": [ft.RADII_M[0]], "pixels_per_cell": ft.FINE,
        "water_distance_cap_m": ft.WATER_DIST_CAP_M,
    }


def check(models: list, trees: dict, blob: bytes, X: np.ndarray) -> dict:
    """The packed trees against the fitted models on the rows of `X`. Stops when they are not the same model."""
    rows = X[~np.isnan(X).all(axis=1)]
    own = ms.ensemble_predict(models, rows)
    packed = predict(trees, blob, rows)
    worst = float(np.abs(packed - own).max())
    mean = float(np.abs(packed.mean(axis=0) - own.mean(axis=0)).max())
    if not worst <= MAX_DIFFERENCE_C:
        raise SystemExit(f"The packed trees differ from the fitted models by up to {worst:.6f} °C.")
    return {"rows": int(len(rows)), "worst_difference_c": worst, "worst_difference_of_the_mean_c": mean}


def water_bytes(layers: dict, features: dict) -> tuple[bytes, dict]:
    """The water of the whole grid in one small file: every 90 m cell's distance to water as the model was given it
    (32-bit, row by row) and, per 30 m pixel, whether it is at least half water (one byte, 1 or 0).

    A shape that takes water away changes the distance up to 2 km off. With this file the page finds the cells
    whose nearest water was removed, and their new distance, without the tiles around them: it searches this map
    with the shape's own changes applied, as SciPy's distance transform searches the whole grid.
    """
    dist = features["water_dist_m"].astype("<f4")
    water = (ft.cover_fractions(layers["cover"])["water"] >= 0.5).astype("u1")
    entry = {"file": "water.bin.gz", "cells": list(dist.shape), "pixels": list(water.shape),
             "layout": [{"name": "water_dist_m", "type": "f4", "values": int(dist.size)},
                        {"name": "water", "type": "u1", "values": int(water.size)}]}
    return dist.tobytes() + water.tobytes(), entry


def write(bundle: dict, layers: dict, wanted: list[tuple[int, int]], out: Path) -> dict:
    """`model.json`, `trees.bin.gz`, `water.bin.gz` and the tiles in `out`; returns what `model.json` holds."""
    out.mkdir(parents=True, exist_ok=True)
    features = ft.build_features(layers)
    X = ft.matrix(features, bundle["features"])
    trees, blob = pack(bundle["models"])
    packed = gzip.compress(blob, compresslevel=9, mtime=0)  # no time stamp: the same model gives the same file
    (out / "trees.bin.gz").write_bytes(packed)
    trees.update(file="trees.bin.gz", compressed_bytes=len(packed), sha256=hashlib.sha256(blob).hexdigest())
    water, water_entry = water_bytes(layers, features)
    packed_water = gzip.compress(water, compresslevel=9, mtime=0)
    (out / water_entry["file"]).write_bytes(packed_water)
    water_entry.update(bytes=len(water), compressed_bytes=len(packed_water), sha256=hashlib.sha256(water).hexdigest())
    meta = {"format": FORMAT, "trees": trees, "check": check(bundle["models"], trees, blob, X), "water": water_entry,
            "layers": write_tiles(layers, features, wanted, out), **describe(bundle)}
    (out / "model.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
                                    encoding="utf-8")
    return meta


def first_download(meta: dict, out: Path, tiles: int = 9) -> int:
    """Bytes a reader fetches for a first drawn shape at the worst: the model and the nine largest tiles."""
    sizes = sorted((p.stat().st_size for p in (out / "tiles").glob("*.bin.gz")), reverse=True)
    return (out / "model.json").stat().st_size + meta["trees"]["compressed_bytes"] + sum(sizes[:tiles])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--out", default=Path("site/data/model"), type=Path)
    parser.add_argument("--stats", default=Path("results/browser_export/stats.json"), type=Path)
    parser.add_argument("--no-table", action="store_true", help="leave out the table of coarser layers (half a minute)")
    args = parser.parse_args()
    bundle, layers = scenario.load_bundle(args.cache)
    grid10 = layout.fine_grid(scenario.bundle_grid(bundle))
    city = data.wfs("LANDESGRENZEOGD", args.cache).geometry.union_all()
    wanted = tiles_near(layers["cover"].shape, grid10.transform, city.buffer(TILE_MARGIN_M))
    meta = write(bundle, layers, wanted, args.out)
    stats = {
        "trees": {k: meta["trees"][k] for k in ("bytes", "compressed_bytes", "sha256")} | {
            "models": len(meta["trees"]["models"]), "trees": sum(m["trees"] for m in meta["trees"]["models"]),
            "nodes": meta["trees"]["arrays"]["feature"]["length"]},
        "trees_against_the_fitted_models": meta["check"],
        "tiles": {"written": len(wanted), "of_the_grid": -(-layers["cover"].shape[0] // TILE) * -(-layers["cover"].shape[1] // TILE),
                  "side_m": TILE * 10, "bytes_each": meta["layers"]["bytes"], "compressed_bytes": meta["layers"]["compressed_bytes"],
                  "read_back": "every tile, bit for bit, before it was written"},
        "folder_bytes": sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()),
        "first_download_bytes_at_most": first_download(meta, args.out),
    }
    if not args.no_table:
        stats["if_the_layers_were_stored_coarsely"] = bit_depth_table(bundle, layers)
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
