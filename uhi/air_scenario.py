"""Scenario tool for the night air: what would a new cover do to the air temperature at night?

Usage (from the repository root, after `python -m uhi.air_model`):
    python -m uhi.air_scenario scenarios/my_idea.geojson [--city zurich] [--window night]

Same GeoJSON as `uhi.scenario`: polygons (longitude/latitude) with a `cover` of lawn, trees,
car_park, paved, building, housing or water; building and housing take `height_m`.
All polygons of one file are applied together, unless the file has a `name` column: then each
name is its own scenario (as in results/air_model/scenarios/examples.geojson).

The answer is the predicted change of the air temperature at 2-3 m on hot, calm, clear
nights, per 30 m cell, from a model trained on Zurich's street sensors. Every output carries
the label "air, night, transferred from other cities". Zurich is the main case; Vienna
(`--city vienna`) is a bonus: the model has never seen a Vienna sensor. The band combines
the spread of the cross-validation models with the larger of the in-city and the
cross-city error, so it is wide; it is not a confidence interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from affine import Affine
from rasterio import features as rfeatures
from scipy import ndimage
from shapely.geometry import box, shape
from shapely.ops import unary_union

from . import air_model_stats as ams
from . import data, layout
from . import eu_layout as eu
from . import features as ft

DEFAULT_HEIGHT_M = 15.0
MARGIN_M = 2000.0  # around the polygons: 500 m features and the 1 km relative elevation stay complete
MIN_CHANGE = 1e-4
POCKET_PARK_M = 100.0
BONUS_CITIES = ("vienna",)
BAND_NOTE = ("The band combines the spread of the cross-validation models with the larger of the in-city "
             "and the cross-city error. It is not a confidence interval.")


def load_bundle(cache: Path = Path("data/cache/air_model")) -> dict:
    path = cache / "bundle.joblib"
    if not path.exists():
        raise SystemExit(f"No air model in {path}. Run `python -m uhi.air_model` first "
                         "(or download the air-model-bundle artifact there).")
    return joblib.load(path)


def city_layers(city: str, root: Path = eu.CACHE_ROOT) -> dict:
    if city not in eu.CITIES:
        raise SystemExit(f"Unknown city '{city}'. Known: {sorted(eu.CITIES)}")
    return eu.load_layers(city, root)  # fails with a clear message if the layers are not built


def label(window: str) -> str:
    return f"air, {window}, transferred from other cities"


def read_edits(path: Path, city: str) -> gpd.GeoDataFrame:
    edits = gpd.read_file(path)
    if "cover" not in edits.columns:
        raise SystemExit(f"{path}: every polygon needs a 'cover' property")
    if edits.crs is None:
        edits = edits.set_crs("EPSG:4326")
    if "height_m" not in edits.columns:
        edits["height_m"] = np.nan
    return edits.to_crs(eu.city_crs(city))


def window_of(grid30: data.Grid, bounds, margin_m: float = MARGIN_M):
    """Rows/columns of `grid30` around `bounds` plus a margin, and that window's 30 m grid."""
    t = grid30.transform
    minx, miny, maxx, maxy = bounds
    c0 = max(int(np.floor((minx - margin_m - t.c) / t.a)), 0)
    c1 = min(int(np.ceil((maxx + margin_m - t.c) / t.a)), grid30.width)
    r0 = max(int(np.floor((maxy + margin_m - t.f) / t.e)), 0)
    r1 = min(int(np.ceil((miny - margin_m - t.f) / t.e)), grid30.height)
    if r1 <= r0 or c1 <= c0:
        raise SystemExit("The scenario lies outside the city's layers")
    sub = data.Grid(Affine(t.a, 0, t.c + c0 * t.a, 0, t.e, t.f + r0 * t.e), c1 - c0, r1 - r0)
    return (slice(r0, r1), slice(c0, c1)), sub


def crop_layers(layers: dict, rows: slice, cols: slice) -> dict:
    f = ft.FINE
    r10, c10 = slice(rows.start * f, rows.stop * f), slice(cols.start * f, cols.stop * f)
    return {"cover": layers["cover"][r10, c10], "height": layers["height"][r10, c10],
            "ndvi": layers["ndvi"][r10, c10], "elevation": layers["elevation"][rows, cols]}


def run(bundle: dict, layers: dict, edits: gpd.GeoDataFrame, city: str, window: str = "night",
        grid30: data.Grid | None = None):
    """Apply all polygons (in the city's CRS) and predict the change per 30 m cell, with a band."""
    if window not in bundle["windows"]:
        raise SystemExit(f"No model for window '{window}'; have {sorted(bundle['windows'])}")
    wb = bundle["windows"][window]
    ref = bundle["elevation_ref"].get(city)
    if ref is None:
        ref = float(np.nanmean(layers["elevation"]))
    grid30 = grid30 or eu.city_grid(city)
    (rows, cols), sub30 = window_of(grid30, edits.total_bounds)
    sub10 = layout.fine_grid(sub30)
    before = crop_layers(layers, rows, cols)
    ndvi_of = eu.typical_ndvi(layers)
    after = before
    for e in edits.itertuples():
        height = getattr(e, "height_m", None)
        height = None if height is None or not np.isfinite(height) else float(height)
        if height is None and e.cover in ("building", "housing"):
            height = DEFAULT_HEIGHT_M
        after = eu.apply_edit(after, layout.polygon_mask(e.geometry, sub10), e.cover, height, ndvi_of)
    Xb = ams.map_matrix(eu.build_features(before), ref, bundle["features"])
    Xa = ams.map_matrix(eu.build_features(after), ref, bundle["features"])
    ok = np.isfinite(Xb).all(axis=1) & np.isfinite(Xa).all(axis=1)
    touched = np.flatnonzero(ok & (np.abs(Xa - Xb).max(axis=1, initial=0) > MIN_CHANGE))
    pb, pa = wb["model"].predict(Xb[touched]), wb["model"].predict(Xa[touched])
    fb = np.stack([m.predict(Xb[touched]) for m in wb["fold_models"]])
    fa = np.stack([m.predict(Xa[touched]) for m in wb["fold_models"]])
    change, low, high = ams.change_band(pa - pb, fa - fb, wb["error_c"])
    r, c = np.unravel_index(touched, sub30.shape)
    t = sub30.transform
    inside_map = layout.polygon_mask(edits.geometry.union_all(), sub30)
    cells = pd.DataFrame({
        "row": r + rows.start, "col": c + cols.start,
        "x": t.c + (c + 0.5) * t.a, "y": t.f + (r + 0.5) * t.e,
        "before_c": pb, "change_c": change, "low_c": low, "high_c": high,
        "features_outside_training": ams.outside_range(Xa[touched], wb["limits"]),
        "inside": inside_map[r, c],
    })
    summary = {"label": label(window), "city": city, "window": window,
               "bonus": city in BONUS_CITIES,
               "model": f"{wb['kind']} trained on {bundle.get('trained_on', 'Zurich street sensors')}",
               "area_ha": float(edits.geometry.union_all().area / 1e4), "cells_changed": int(len(cells)),
               "band_error_c": float(wb["error_c"]), "band_note": BAND_NOTE}
    if city in BONUS_CITIES:
        summary["bonus_note"] = ("Bonus: the model has never seen a sensor in this city; its features come "
                                 "from the city's own map instead of OSM.")
    for name, part in (("inside", cells[cells["inside"]]), ("around", cells[~cells["inside"]])):
        if len(part):
            summary[name] = {"cells": int(len(part)), "mean_change_c": float(part["change_c"].mean()),
                             "mean_low_c": float(part["low_c"].mean()), "mean_high_c": float(part["high_c"].mean()),
                             "strongest_change_c": float(part.loc[part["change_c"].abs().idxmax(), "change_c"])}
    summary["cells_outside_training_range"] = int((cells["features_outside_training"] > 0).sum())
    if "inside" not in summary:
        summary["note"] = "The polygon holds no 30 m cell centre; its effect is spread over neighbours."
    return cells, summary


def write_cells(cells: pd.DataFrame, summary: dict, path: Path) -> None:
    """Cells as CSV; the first line is a comment with the label (read with `comment="#"`)."""
    with open(path, "w") as fh:
        fh.write(f"# {summary['label']}; city {summary['city']}; change in °C; {BAND_NOTE}\n")
        cells.round(3).to_csv(fh, index=False)


# ------------------------------------------------------------------------ examples


def largest_car_park(city: str, root: Path):
    """The largest OSM car park (closed way) inside the city box."""
    crs, grid30 = eu.city_crs(city), eu.city_grid(city)
    ways = eu.fetch_osm(eu.city_dir(city, root), grid30, crs)
    gdf = eu.osm_to_gdf(ways, crs)
    parks = gdf[gdf["kind"] == "parking"]
    inner = gpd.GeoSeries([box(*eu.CITIES[city])], crs="EPSG:4326").to_crs(crs).iloc[0]
    parks = parks[parks.geometry.within(inner)]
    if not len(parks):
        return None
    return parks.geometry.loc[parks.area.idxmax()]


def largest_field(city: str, layers: dict):
    """The largest connected patch of cropland (WorldCover) inside the city box, as a polygon."""
    crs, grid10 = eu.city_crs(city), layout.fine_grid(eu.city_grid(city))
    inner = gpd.GeoSeries([box(*eu.CITIES[city])], crs="EPSG:4326").to_crs(crs).iloc[0]
    in_box = layout.polygon_mask(inner, grid10)
    crop = (layers["cover"] == eu.CROP) & in_box
    labels, n = ndimage.label(crop)
    if n == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    biggest = labels == sizes.argmax()
    polys = [shape(g) for g, v in rfeatures.shapes(biggest.astype("uint8"), mask=biggest,
                                                    transform=grid10.transform) if v == 1]
    return unary_union(polys).simplify(10)


def demo_scenarios(city: str, root: Path = eu.CACHE_ROOT) -> gpd.GeoDataFrame:
    """Examples chosen by rule: the largest car park as a tree park, as a lawn, a 1 ha pocket park
    in it, and the largest field built over with housing."""
    layers = city_layers(city, root)
    rows = []
    car_park = largest_car_park(city, root)
    if car_park is not None:
        c = car_park.representative_point()
        half = POCKET_PARK_M / 2
        pocket = box(c.x - half, c.y - half, c.x + half, c.y + half).intersection(car_park)
        rows += [("car_park_to_tree_park", "trees", np.nan, car_park),
                 ("car_park_to_lawn", "lawn", np.nan, car_park),
                 ("pocket_park_in_car_park", "trees", np.nan, pocket)]
    field = largest_field(city, layers)
    if field is not None:
        rows.append(("field_to_housing", "housing", DEFAULT_HEIGHT_M, field))
    return gpd.GeoDataFrame(rows, columns=["name", "cover", "height_m", "geometry"], crs=eu.city_crs(city))


def main() -> None:
    from . import air_model_plots as amp

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="GeoJSON files, one scenario each")
    parser.add_argument("--city", default="zurich", help="zurich (main), winterthur, or vienna (bonus)")
    parser.add_argument("--window", default="night", choices=("night", "evening"))
    parser.add_argument("--cache", default=Path("data/cache/air_model"), type=Path)
    parser.add_argument("--root", default=eu.CACHE_ROOT, type=Path, help="eu_layout cache")
    parser.add_argument("--out", default=Path("results/air_scenarios"), type=Path)
    args = parser.parse_args()
    layers = city_layers(args.city, args.root)
    bundle = load_bundle(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        for scenario, edits in scenarios_in(read_edits(path, args.city), path.stem):
            cells, summary = run(bundle, layers, edits, args.city, args.window)
            name = f"{scenario}_{args.city}_{args.window}"
            write_cells(cells, summary, args.out / f"{name}_cells.csv")
            (args.out / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            amp.scenario_map(cells, edits, name, summary["label"], args.out / f"{name}.png")
            print(f"{name}: {json.dumps(summary, ensure_ascii=False)}")


def scenarios_in(edits: gpd.GeoDataFrame, default: str) -> list[tuple[str, gpd.GeoDataFrame]]:
    """One scenario per distinct `name` if the file has that column, else the whole file as one."""
    if "name" not in edits.columns:
        return [(default, edits)]
    return [(str(n), edits[edits["name"] == n]) for n in dict.fromkeys(edits["name"])]


if __name__ == "__main__":
    main()
