"""Browser export for Zurich: the night-air model and the city's layers as files a web page can compute with.

Usage (from the repository root, after `python -m uhi.air_model` and the Zurich layers of `uhi.eu_layout`):
    python -m uhi.air_browser_export [--out site/data/air]

Writes `model.json` (the ridge models, everything the scenario tool takes from the bundle and the layout code,
and the tiles' table) and `tiles/` (Zurich at 10 m in squares of 1.26 km). The page computes a drawn shape in
Zurich from them as `uhi.air_scenario.run` does; `site/scenario.js` (`airEngine`) follows this file's format.

The model is a ridge regression (imputer, scaler, ridge) on nine features, a full model and the five fold
models of the cross-validation. It is linear, so it has no thresholds to land on. Its numbers are stored as
the pipelines hold them, and the export holds a plain re-computation from them against the fitted pipelines
on every pixel of the city before it writes anything (`MAX_DIFFERENCE_C`).

A tile holds what an edit can change, at 10 m: the cover and the greenness; and per 30 m pixel what it cannot:
the elevation and its height above the mean within 1 km (`elevation_rel_1km`, computed over the whole grid; the
scenario tool computes it on a window with 2 km around the shape, which gives the same numbers wherever a shape
can change a pixel). Every tile is read back and compared bit by bit before it is written; the same input gives
the same bytes.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import air_model_stats as ams
from . import air_scenario
from . import browser_export as be
from . import eu_layout as eu
from . import features as ft

FORMAT = 1
CITY = "zurich"
WINDOW = "night"
TILE = 126  # 10 m pixels: 1.26 km, 42 pixels of 30 m
# The plain ridge against the fitted pipelines; the export stops above it. The fitted ridge keeps its coefficients in
# 32 bits and lets its BLAS library add up the nine products in 32 bits, in an order of its own; the page adds them up
# in 64 bits. That leaves differences below a millionth of a degree (8.6e-7 °C on Zurich's 261,360 pixels).
MAX_DIFFERENCE_C = 2e-6


def tile_layout(tile: int = TILE) -> list[tuple[str, str, int]]:
    """What a tile holds, in the order of its bytes: at 10 m `cover` (codes of `eu_layout`) and `ndvi`; per 30 m
    pixel `elevation` and `elevation_rel_1km`. Numbers of more than one byte are stored plane by plane."""
    px30 = (tile // ft.FINE) ** 2
    return [("cover", "u1", tile * tile), ("ndvi", "<f4", tile * tile),
            ("elevation", "<f4", px30), ("elevation_rel_1km", "<f4", px30)]


def layers_for_tiles(layers: dict) -> dict:
    return {"cover": layers["cover"].astype("u1"), "ndvi": layers["ndvi"].astype("<f4"),
            "elevation": layers["elevation"].astype("<f4"),
            "elevation_rel_1km": eu.relative_elevation(layers["elevation"].astype("float32")).astype("<f4")}


def tile_bytes(encoded: dict, row: int, col: int, tile: int = TILE) -> bytes:
    parts = []
    for name, dtype, _ in tile_layout(tile):
        coarse = name in ("elevation", "elevation_rel_1km")
        size = tile // ft.FINE if coarse else tile
        fill = 0 if name == "cover" else np.nan
        square = be._padded(encoded[name], row * size, col * size, size, fill)
        parts.append(be._shuffled(square) if square.dtype.itemsize > 1 else square.tobytes())
    return b"".join(parts)


def read_tile(blob: bytes, tile: int = TILE) -> dict[str, np.ndarray]:
    out, at = {}, 0
    for name, dtype, count in tile_layout(tile):
        size = np.dtype(dtype).itemsize
        values = be._unshuffled(blob[at:at + size * count], dtype, count)
        at += size * count
        side = tile // ft.FINE if name in ("elevation", "elevation_rel_1km") else tile
        out[name] = values.reshape(side, side)
    return out


def write_tiles(layers: dict, out: Path, tile: int = TILE) -> dict:
    folder = out / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.bin.gz"):
        old.unlink()
    encoded = layers_for_tiles(layers)
    h10, w10 = encoded["cover"].shape
    wanted = [(r, c) for r in range(-(-h10 // tile)) for c in range(-(-w10 // tile))]
    sizes = []
    for row, col in wanted:
        blob = tile_bytes(encoded, row, col, tile)
        back = read_tile(blob, tile)
        for name, original in encoded.items():
            coarse = name in ("elevation", "elevation_rel_1km")
            size = tile // ft.FINE if coarse else tile
            expected = be._padded(original, row * size, col * size, size, 0 if name == "cover" else np.nan)
            if back[name].tobytes() != expected.astype(back[name].dtype).tobytes():
                raise SystemExit(f"Tile {row}/{col}: the layer {name} does not come back as it went in.")
        packed = gzip.compress(blob, compresslevel=9, mtime=0)
        (folder / f"r{row:02d}c{col:02d}.bin.gz").write_bytes(packed)
        sizes.append(len(packed))
    return {
        "folder": "tiles", "name": "r{row:02}c{col:02}.bin.gz", "pixels": tile, "pixel_m": 10.0,
        "layout": [{"name": n, "type": d.lstrip("<"), "values": c} for n, d, c in tile_layout(tile)],
        "bytes": len(tile_bytes(encoded, 0, 0, tile)),
        "grid10": {"height": int(h10), "width": int(w10)},
        "tiles": [[int(r), int(c)] for r, c in wanted], "sizes": [int(s) for s in sizes],
        "compressed_bytes": {"total": int(sum(sizes)), "median": int(np.median(sizes)), "largest": int(max(sizes))},
    }


def ridge(pipeline) -> dict:
    """A fitted imputer-scaler-ridge pipeline as its numbers. A row x of 32-bit features gives
    intercept + sum(coef * z) with z = (x - mean) / scale, where mean and scale are taken in 32 bits and z is kept
    in 32 bits after the subtraction and after the division, as the scaler does with 32-bit input."""
    steps = dict(pipeline.named_steps)
    scaler, model = steps["standardscaler"], steps["ridgecv"]
    return {"mean": [float(v) for v in scaler.mean_], "scale": [float(v) for v in scaler.scale_],
            "coef": [float(v) for v in np.ravel(model.coef_)], "intercept": float(np.ravel(model.intercept_)[0]),
            "alpha": float(model.alpha_)}


def predict(r: dict, X: np.ndarray) -> np.ndarray:
    """`ridge`'s numbers applied to the rows of `X` (32-bit, no gaps): the description the page follows."""
    z = (X.astype("float32") - np.asarray(r["mean"], dtype="float32")).astype("float32")
    z = (z / np.asarray(r["scale"], dtype="float32")).astype("float32")
    return z.astype("float64") @ np.asarray(r["coef"], dtype="float64") + r["intercept"]


def check(wb: dict, models: dict, X: np.ndarray) -> dict:
    """The plain ridge against the fitted pipelines on every pixel without a gap. Stops when they differ."""
    rows = X[np.isfinite(X).all(axis=1)]
    worst = 0.0
    for fitted, mine in [(wb["model"], models["full"])] + list(zip(wb["fold_models"], models["folds"])):
        worst = max(worst, float(np.abs(fitted.predict(rows) - predict(mine, rows)).max()))
    if not worst <= MAX_DIFFERENCE_C:
        raise SystemExit(f"The ridge numbers differ from the fitted models by up to {worst:.2e} °C.")
    return {"rows": int(len(rows)), "worst_difference_c": worst}


def describe(bundle: dict, layers: dict) -> dict:
    wb = bundle["windows"][WINDOW]
    grid30 = eu.city_grid(CITY)
    return {
        "city": CITY, "window": WINDOW, "label": air_scenario.label(WINDOW), "crs": eu.city_crs(CITY),
        "utm_zone": int(eu.city_crs(CITY).split(":")[1]) - 32600,
        "trained_on": bundle.get("trained_on"), "kind": wb["kind"],
        "features": list(bundle["features"]), "elevation_ref_m": float(bundle["elevation_ref"][CITY]),
        "error_c": float(wb["error_c"]), "band_note": air_scenario.BAND_NOTE,
        "training_range": {"low": [float(v) for v in wb["limits"][0]], "high": [float(v) for v in wb["limits"][1]],
                           "tolerance": 1e-6},
        "grid30": {"transform": list(grid30.transform)[:6], "width": grid30.width, "height": grid30.height},
        "covers": {"codes": list(eu.COVER_NAMES), "fractions": list(eu.FRACTION_NAMES), "unmapped": ["none"],
                   "sealed": list(ams.SEALED_PARTS)},
        "edits": {name: {"cover": eu.COVER_NAMES[code], "ndvi": float(eu.typical_ndvi(layers)[key])}
                  for name, (code, key) in eu.EDIT_COVERS.items()},
        "housing": {"period_px": ft.HOUSING_PERIOD_PX, "building_px": ft.HOUSING_BUILDING_PX,
                    "paved_px": ft.HOUSING_PAVED_PX, "rows_from": "the scenario window's first row"},
        "scenario_margin_m": air_scenario.MARGIN_M, "min_change": air_scenario.MIN_CHANGE,
        "radii_m": list(eu.RADII_M), "pixels_per_30m": ft.FINE,
    }


def write(bundle: dict, layers: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    wb = bundle["windows"][WINDOW]
    models = {"full": ridge(wb["model"]), "folds": [ridge(m) for m in wb["fold_models"]]}
    X = ams.map_matrix(eu.build_features(layers), float(bundle["elevation_ref"][CITY]), bundle["features"])
    meta = {"format": FORMAT, "models": models, "check": check(wb, models, X), "layers": write_tiles(layers, out),
            **describe(bundle, layers)}
    (out / "model.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
                                    encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache/air_model"), type=Path)
    parser.add_argument("--root", default=eu.CACHE_ROOT, type=Path)
    parser.add_argument("--out", default=Path("site/data/air"), type=Path)
    parser.add_argument("--stats", default=Path("results/air_browser_export/stats.json"), type=Path)
    args = parser.parse_args()
    bundle, layers = air_scenario.load_bundle(args.cache), air_scenario.city_layers(CITY, args.root)
    meta = write(bundle, layers, args.out)
    stats = {"check": meta["check"], "tiles": {"written": len(meta["layers"]["tiles"]), "side_m": TILE * 10,
             "bytes_each": meta["layers"]["bytes"], "compressed_bytes": meta["layers"]["compressed_bytes"],
             "read_back": "every tile, bit for bit, before it was written"},
             "model_json_bytes": (args.out / "model.json").stat().st_size,
             "folder_bytes": sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())}
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
