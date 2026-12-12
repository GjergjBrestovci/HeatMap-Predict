"""The park comparison and the surface model for any city, from data that exists everywhere.

Usage (from the repository root):
    python -m uhi.cities --city graz          # one city
    python -m uhi.cities --city all           # every city in `CITIES`
    python -m uhi.cities --compare            # the tables over all cities that have run (on this machine:
                                              # it needs their cells in data/cache/cities)

Vienna's own analysis (`multi_scene`, `model`) rests on the city's land-use maps. This
module repeats its two satellite parts with layers that cover the whole world, so the
same numbers can be made for other cities and compared:

* **Evaluation:** parks against sealed reference sites, as in `multi_scene`. Landsat 8/9
  surface temperature (Planetary Computer); parks (`leisure=park`) and sealed sites (the
  largest industrial, retail, commercial and railway areas) from OpenStreetMap.
* **Prediction:** the surface model, as in `model`: surface temperature minus the city
  mean on 90 m cells, from ESA WorldCover shares, Landsat NDVI and the Copernicus DEM,
  for the cell and within 150 m and 500 m, scored on 2 km blocks the model has not seen.
* **Test:** what the model predicts for each park (from blocks it was not trained on)
  against what was measured there, and the model trained on Vienna against the measured
  map of every other city.

A city is a square box around its centre, not its administrative area. The season is the
three hottest months, or the clear ones where the hot season is the rainy one.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.errors import RasterioIOError
from rasterio.features import geometry_mask
from rasterio.warp import transform, transform_bounds
from scipy import ndimage
from shapely.geometry import LineString, box, shape
from shapely.ops import polygonize, unary_union

from . import core, data, layout, model, model_plots, plots, summary
from . import eu_layout as eul
from . import features as ft
from . import model_stats as ms

NORTH, SOUTH = (6, 7, 8), (12, 1, 2)
# key: (name, group, longitude, latitude of the centre, months of the season)
CITIES = {
    "vienna": ("Vienna", "Austria", 16.3731, 48.2084, NORTH),
    "graz": ("Graz", "Austria", 15.4395, 47.0707, NORTH),
    "linz": ("Linz", "Austria", 14.2858, 48.3069, NORTH),
    "salzburg": ("Salzburg", "Austria", 13.0450, 47.8000, NORTH),
    "innsbruck": ("Innsbruck", "Austria", 11.3945, 47.2692, NORTH),
    "klagenfurt": ("Klagenfurt", "Austria", 14.3053, 46.6247, NORTH),
    "st_poelten": ("St. Pölten", "Austria", 15.6256, 48.2047, NORTH),
    "bregenz": ("Bregenz", "Austria", 9.7471, 47.5031, NORTH),
    "eisenstadt": ("Eisenstadt", "Austria", 16.5231, 47.8457, NORTH),
    "warsaw": ("Warsaw", "Eastern Europe", 21.0122, 52.2297, NORTH),
    "paris": ("Paris", "Western Europe", 2.3522, 48.8566, NORTH),
    "stockholm": ("Stockholm", "Northern Europe", 18.0686, 59.3293, NORTH),
    "madrid": ("Madrid", "Southern Europe", -3.7038, 40.4168, NORTH),
    "hong_kong": ("Hong Kong", "Asia", 114.1694, 22.3193, (9, 10, 11)),  # summer is the cloudy monsoon
    "lagos": ("Lagos", "Africa", 3.3792, 6.5244, SOUTH),  # the dry season
    "cape_town": ("Cape Town", "Africa", 18.4241, -33.9249, SOUTH),
    "melbourne": ("Melbourne", "Australia", 144.9631, -37.8136, SOUTH),
    "new_york": ("New York", "North America", -73.9712, 40.7831, NORTH),
    "buenos_aires": ("Buenos Aires", "South America", -58.3816, -34.6037, SOUTH),
}
REFERENCE_CITY = "vienna"  # the transfer test trains here
HALF_KM = 8.0  # the box reaches this far from the centre
MAX_ITEMS = 80  # the clearest Landsat scenes of the season
MAX_SCENE_CLOUD = 70.0
MIN_CLEAR = 0.8  # of the land in the box
MIN_SITE_VALID = 0.8
SEALED_KINDS = ("industrial", "retail", "commercial", "railway")
SEALED_PER_KIND = 3
COVERS = ("builtup", "trees", "grass", "crop", "bare", "water")
MIN_CHECK_CELLS = 3


def city_grid(key: str) -> tuple[data.Grid, str]:
    """The 30 m grid of a city's box (edges at 15 m + k * 30 m, like Landsat) and its UTM CRS."""
    _, _, lon, lat, _ = CITIES[key]
    crs = eul.utm_crs(lon, lat)
    (x,), (y,) = transform("EPSG:4326", crs, [lon], [lat])
    m = HALF_KM * 1000
    return data.make_grid((x - m, y - m, x + m, y + m), 30.0, 15.0), crs


# ----------------------------------------------------------------------------- downloads


def landsat_scenes(cache: Path, grid: data.Grid, crs: str, months, years, max_items: int, refresh: bool):
    """Raw bands of the clearest Landsat 8/9 scenes of the season that cover the whole box."""
    bbox = transform_bounds(crs, "EPSG:4326", *grid.bounds)
    found = data._search(
        cache / "landsat", f"{years[0]}-{years[1]}", refresh, collections=["landsat-c2-l2"], bbox=bbox,
        datetime=f"{years[0]}-01-01/{years[1]}-12-31", query={"platform": {"in": list(data.LANDSAT_89)}},
    )
    area = box(*bbox)
    items = {}
    for item in sorted(found, key=lambda i: i.properties["eo:cloud_cover"]):
        ok = (item.datetime.month in months and item.properties["eo:cloud_cover"] < MAX_SCENE_CLOUD
              and shape(item.geometry).contains(area))
        if ok:  # two rows of one overpass count once
            items.setdefault(f"{item.datetime:%Y-%m-%d}_{item.properties['platform']}", item)
    items = dict(sorted(list(items.items())[:max_items]))

    def load(item):  # a few files on the server cannot be read; such a scene is left out
        try:
            return data._landsat_item_arrays(item, grid, cache, crs)
        except RasterioIOError as exc:
            print(f"  {item.id}: not readable, left out ({str(exc)[-60:]})")

    with ThreadPoolExecutor(8) as pool:
        arrays = list(pool.map(load, items.values()))
    return {scene: a for scene, a in zip(items, arrays) if a is not None}, len(found)


def overpass_query(south: float, west: float, north: float, east: float) -> str:
    area = f"({south:.5f},{west:.5f},{north:.5f},{east:.5f})"
    kinds = "|".join(SEALED_KINDS)
    return ("[out:json][timeout:240];(\n"
            f'way["leisure"="park"]{area};\nrelation["leisure"="park"]{area};\n'
            f'way["landuse"~"^({kinds})$"]{area};\nrelation["landuse"~"^({kinds})$"]{area};\n'
            ");out geom tags;")


def osm_polygons(elements: list[dict], crs: str) -> gpd.GeoDataFrame:
    """Parks and sealed land-use areas of an Overpass answer: columns name, kind, geometry.

    shortcut: holes of multipolygons are filled, upgrade when a park with a built-up hole matters.
    """
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        kind = "park" if tags.get("leisure") == "park" else tags.get("landuse")
        if el["type"] == "way":
            rings = [el.get("geometry", [])]
        else:
            rings = [m.get("geometry", []) for m in el.get("members", [])
                     if m.get("type") == "way" and m.get("role") != "inner"]
        lines = [LineString([(p["lon"], p["lat"]) for p in pts]) for pts in rings if len(pts) >= 2]
        geom = unary_union(list(polygonize(unary_union(lines)))) if lines else None
        if geom is not None and not geom.is_empty:
            rows.append({"name": tags.get("name") or f"{kind} {el['id']}", "kind": kind, "geometry": geom})
    frame = pd.DataFrame(rows, columns=["name", "kind", "geometry"])
    return gpd.GeoDataFrame(frame, geometry="geometry", crs="EPSG:4326").to_crs(crs)


def fetch_osm(cache: Path, grid: data.Grid, crs: str, refresh: bool) -> gpd.GeoDataFrame:
    path = cache / "osm_sites.json.gz"
    if path.exists() and not refresh:
        elements = json.loads(gzip.decompress(path.read_bytes()))
    else:
        w, s, e, n = transform_bounds(crs, "EPSG:4326", *grid.bounds)
        elements = eul._post_overpass(overpass_query(s, w, n, e))["elements"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(elements).encode()))
    return osm_polygons(elements, crs)


# ---------------------------------------------------------------------------------- sites


def pick_sites(osm: gpd.GeoDataFrame, grid: data.Grid, water_dist: np.ndarray, gap: np.ndarray) -> gpd.GeoDataFrame:
    """Parks of at least 1 ha and, per sealed kind, the largest usable areas, all inside the box.

    Usable is the rule of `data.largest_usable_cluster`: at least 5 ha, at most 10 % of the
    pixels within 100 m of water and at most 10 % in permanent gaps of the temperature product.
    """
    inside = box(*grid.bounds)
    rows = []
    parks = osm[osm["kind"] == "park"]
    for geom in data.clusters(parks.geometry, 0.0):
        if geom.area / 1e4 >= data.PARK_MIN_HA and inside.contains(geom):
            members = parks[parks.intersects(geom)]
            rows.append((members.loc[members.area.idxmax(), "name"], "park", core.size_class(geom.area / 1e4), geom))
    for kind in SEALED_KINDS:
        found = 0
        for geom in data.clusters(osm.loc[osm["kind"] == kind].geometry, data.SEALED_CLUSTER_GAP_M):
            if geom.area / 1e4 < data.SEALED_MIN_HA or found == SEALED_PER_KIND:
                break  # sorted by area
            px = geometry_mask([geom], grid.shape, grid.transform, invert=True)
            if (inside.contains(geom) and px.any() and gap[px].mean() <= data.SEALED_MAX_GAP_SHARE
                    and (water_dist[px] <= data.NEAR_WATER_M).mean() <= data.SEALED_MAX_WATER_SHARE):
                found += 1
                rows.append((f"{kind} {found}", "sealed", kind, geom))
    sites = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["site", "kind", "size_class", "geometry"]),
                             geometry="geometry", crs=osm.crs)
    twin = sites.groupby("site").cumcount()
    sites.loc[twin > 0, "site"] += " #" + (twin[twin > 0] + 1).astype(str)
    sites["area_ha"] = (sites.area / 1e4).round(2)
    pixels = data.rasterize_sites(sites, grid)
    sites["near_water"] = [len(pixels[s]) > 0 and float(water_dist.ravel()[pixels[s]].min()) <= data.NEAR_WATER_M
                           for s in sites["site"]]
    return sites


def park_comparison(raw: pd.DataFrame, sites: gpd.GeoDataFrame, n_used: int) -> dict:
    """Parks minus the mean of the sealed sites per scene, summarised like `multi_scene`."""
    seen = raw["site"].value_counts()
    sealed = [s for s in sites.loc[sites["kind"] == "sealed", "site"] if seen.get(s, 0) >= 0.8 * n_used]
    if not sealed or not (sites["kind"] == "park").any():
        return {"note": "no sealed reference site or no park in OpenStreetMap for this box"}
    table = summary.with_baselines(raw, {"citywide": sealed})
    n_scenes = table["scene"].nunique()
    per_site = sites.drop(columns="geometry").merge(core.summarize_sites(table), on="site").merge(
        table.groupby("site").agg(lst_median_c=("lst_mean_c", "median"), ndvi=("ndvi_landsat", "median")).reset_index(),
        on="site")
    per_site = per_site[per_site["scenes"] >= max(3, min(10, n_scenes // 2))]
    parks = per_site[per_site["kind"] == "park"]
    if parks.empty:
        return {"note": "no park was clear in enough scenes"}
    table = table[table["site"].isin(per_site["site"])]
    dry = summary.park_subsets(parks)["away from water"]
    classes = summary.class_summary(table, parks)
    headline = classes[classes["subset"] == "away from water"]
    stats = {
        "scenes": int(n_scenes), "sealed_sites": sealed, "parks": len(parks),
        "parks_near_water": int(parks["near_water"].sum()),
        "away_from_water_median_delta_c": float(dry["delta_median_c"].median()),
        "by_size_away_from_water_c": {str(r.size_class): float(r.delta_median_c) for r in headline.itertuples()},
    }
    if len(dry) >= 5:  # the fit has three terms
        relation = summary.relation(dry.rename(columns={"ndvi": "ndvi_s2"}))
        stats["relation_away_from_water"] = {k.replace("ndvi_s2", "ndvi"): v for k, v in relation.items()}
    return {"table": table, "site_summary": per_site, "classes": classes, "parks": parks, "stats": stats}


# ---------------------------------------------------------------------------------- model


def build_features(frac: dict[str, np.ndarray], ndvi30: np.ndarray, elev30: np.ndarray) -> dict[str, np.ndarray]:
    """Feature maps on the 90 m cells: cover shares and NDVI at three scales, terrain, water.

    shortcut: no building footprints or heights (OSM, GHSL), upgrade when the built-up share is not enough.
    """
    out = {}
    for name in COVERS:
        out.update(ft.multi_scale(name, frac[name]))
    out.update(ft.multi_scale("ndvi", ndvi30))
    out["elevation_rel_city"] = ft.block_mean(elev30) - np.nanmean(elev30)  # no absolute height: cities differ
    out["elevation_rel_1km"] = ft.cell_centres(eul.relative_elevation(elev30))
    water = frac["water"] >= 0.5
    dist = ndimage.distance_transform_edt(~water) * 30.0 if water.any() else np.full(water.shape, np.inf)
    out["water_dist_m"] = ft.cell_centres(np.minimum(dist, ft.WATER_DIST_CAP_M).astype("float32"))
    return out


def site_check(sites: gpd.GeoDataFrame, cells: data.Grid, target: np.ndarray, oof: np.ndarray) -> tuple:
    """Per park: measured and predicted (held-out) anomaly, and both minus the sealed sites."""
    rows = []
    for s in sites.itertuples():
        mask = layout.polygon_mask(s.geometry, cells) & np.isfinite(target) & np.isfinite(oof)
        if mask.sum() >= MIN_CHECK_CELLS:
            rows.append({"site": s.site, "kind": s.kind, "size_class": s.size_class, "near_water": s.near_water,
                         "cells": int(mask.sum()), "observed_c": float(target[mask].mean()),
                         "predicted_c": float(oof[mask].mean())})
    table = pd.DataFrame(rows, columns=["site", "kind", "size_class", "near_water", "cells", "observed_c", "predicted_c"])
    parks, sealed = table[table["kind"] == "park"].copy(), table[table["kind"] == "sealed"]
    if len(parks) < 3:
        return parks, {"parks": len(parks)}
    obs, pred = parks["observed_c"], parks["predicted_c"]
    stats = {"parks": len(parks), "r": float(obs.corr(pred)), "mae_c": float((obs - pred).abs().mean()),
             "slope_predicted_per_observed": float(np.polyfit(obs, pred, 1)[0])}
    if len(sealed):
        parks["observed_delta_c"] = obs - sealed["observed_c"].mean()
        parks["predicted_delta_c"] = pred - sealed["predicted_c"].mean()
        dry = parks[~parks["near_water"].astype(bool)]
        stats["sealed_sites"] = len(sealed)
        stats["park_minus_sealed_away_from_water_c"] = {
            "observed": float(dry["observed_delta_c"].median()), "predicted": float(dry["predicted_delta_c"].median())}
    return parks, stats


def analyse(scenes: dict[str, dict], wc10: np.ndarray, elev30: np.ndarray, osm: gpd.GeoDataFrame,
            grid: data.Grid) -> dict:
    """Both parts for one city from its raw layers; no network, no files."""
    frac = eul.cover_fractions(eul.map_worldcover(wc10))
    land = frac["water"] < 0.5
    n_clear, n_missing = np.zeros(grid.shape, "int32"), np.zeros(grid.shape, "int32")
    for raw in scenes.values():
        clear = core.landsat_clear(raw["qa_pixel"])
        n_clear += clear
        n_missing += clear & (raw["lwir11"] == 0)
    gap = core.permanent_gap(n_clear, n_missing)
    reference = land & ~gap
    water_dist = ndimage.distance_transform_edt(land) * 30.0 if (~land).any() else np.full(grid.shape, np.inf)
    sites = pick_sites(osm, grid, water_dist, gap)
    site_pixels = data.rasterize_sites(sites, grid)

    rows, log, anomalies, ndvis = [], [], [], []
    for scene, raw in scenes.items():
        clear = core.landsat_clear(raw["qa_pixel"])
        clear_frac = float(clear[reference].mean())
        log.append({"scene": scene, "clear_frac": round(clear_frac, 3), "used": clear_frac >= MIN_CLEAR})
        if clear_frac < MIN_CLEAR:
            continue
        lst = core.landsat_st_celsius(raw["lwir11"])
        ndvi = core.ndvi(core.landsat_reflectance(raw["nir08"]), core.landsat_reflectance(raw["red"]))
        stats = core.site_stats(lst, ndvi, clear, site_pixels, MIN_SITE_VALID)
        stats.insert(0, "scene", scene)
        rows.append(stats)
        anomalies.append(ft.scene_anomaly(lst, clear, reference))
        ndvis.append(np.where(clear, ndvi, np.nan).astype("float32"))
    n_used = len(anomalies)
    out = {"sites": sites, "log": pd.DataFrame(log), "scenes_used": n_used,
           "gap_share_of_land": float(gap[land].mean())}  # land that never has a temperature in the product
    if n_used < 3:
        return out | {"note": f"only {n_used} clear scenes"}
    out["parks"] = park_comparison(pd.concat(rows, ignore_index=True), sites, n_used)

    min_scenes = 10 if n_used >= 20 else max(3, n_used // 2)
    target = ft.to_cells(ft.composite(anomalies, min_scenes))
    features = build_features(frac, ft.composite(ndvis, 1), elev30)
    names = sorted(features)
    usable = ft.block_mean(frac["water"]) < 0.5
    folds = ms.block_folds(target.shape)
    fit = model.fit_and_score(features, names, target, usable, folds, ms.near_other_fold(folds))
    check, check_stats = site_check(sites, layout.cell_grid(grid), target, fit["oof_map"])
    out["model"] = {
        "target": target, "oof": fit["oof_map"], "usable": usable, "X": fit["X"], "y": fit["y"], "names": names,
        "check": check,
        "stats": {
            "min_scenes_per_pixel": min_scenes, "cells": int(len(fit["y"])), "spread_c": float(fit["y"].std()),
            "p05_c": float(np.percentile(fit["y"], 5)), "p95_c": float(np.percentile(fit["y"], 95)),
            "cross_validation": fit["report"], "check_parks": check_stats,
        },
    }
    return out


# ------------------------------------------------------------------------------- one city


def run_city(key: str, cache_root: Path, out_root: Path, years: tuple[int, int], max_items: int, refresh: bool) -> dict:
    name, group, lon, lat, months = CITIES[key]
    cache, out = cache_root / key, out_root / key
    out.mkdir(parents=True, exist_ok=True)
    grid, crs = city_grid(key)
    print(f"\n{name}: {grid.height} x {grid.width} pixels of 30 m, {crs}, months {months}")
    scenes, n_found = landsat_scenes(cache, grid, crs, months, years, max_items, refresh)
    wc10 = eul.worldcover(cache, layout.fine_grid(grid), crs, refresh)
    elev30 = eul.elevation(cache, grid, crs)
    result = analyse(scenes, wc10, elev30, fetch_osm(cache, grid, crs, refresh), grid)

    stats = {
        "city": name, "group": group, "centre_lon_lat": [lon, lat], "box_km": 2 * HALF_KM, "crs": crs,
        "months": list(months), "years": list(years), "landsat_items_found": n_found,
        "scenes_read": len(scenes), "scenes_used": result["scenes_used"],
        "temperature_gap_share_of_land": result["gap_share_of_land"],
        "sites": result["sites"]["kind"].value_counts().to_dict(),
    }
    result["log"].to_csv(out / "scenes.csv", index=False)
    if "note" in result:
        stats["note"] = result["note"]
    else:
        parks, fitted = result["parks"], result["model"]
        stats["park_comparison"] = parks.get("stats", {"note": parks.get("note")})
        if "table" in parks:
            parks["table"].drop(columns="sealed_mean_c").round(2).to_csv(out / "scene_site.csv", index=False)
            parks["site_summary"].round(2).to_csv(out / "site_summary.csv", index=False)
            parks["classes"].round(2).to_csv(out / "class_summary.csv", index=False)
            plots.cooling_by_size(parks["parks"], parks["stats"]["scenes"], out / "cooling_by_size.png")
        stats["model"] = fitted["stats"]
        fitted["check"].round(3).to_csv(out / "parks_check.csv", index=False)
        model_plots.maps(fitted["target"], fitted["oof"], fitted["usable"], out / "maps.png")
        np.savez_compressed(cache / "cells.npz", X=fitted["X"], y=fitted["y"], names=np.array(fitted["names"]))
    stats = model._json(stats)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: stats.get(k) for k in ("scenes_used", "sites", "note")}))
    return stats


# ------------------------------------------------------------------------------ all cities


def transfer(train: dict, test: dict) -> dict:
    """A model fitted on one city's cells, scored on another's; both centred on their own mean."""
    if list(train["names"]) != list(test["names"]):
        raise SystemExit("the two cities have different features; run both with the same code")
    fitted = ms.make_model("boosting").fit(train["X"], train["y"])
    y, pred = test["y"] - test["y"].mean(), fitted.predict(test["X"])
    pred = pred - pred.mean()
    return {"r": float(np.corrcoef(y, pred)[0, 1]), "slope_predicted_per_observed": float(np.polyfit(y, pred, 1)[0]),
            **ms.scores(y, pred), "mae_predict_zero": float(np.abs(y).mean())}


def compare(cache_root: Path, out_root: Path) -> pd.DataFrame:
    """One row per city: the park comparison, the held-out score and the Vienna model there.

    The Vienna model needs the cells of every city with a model. `run_city` leaves them in the cache, which is
    not in the repository; without them nothing is written, since the table would lose its Vienna columns.
    """
    def cells(key):
        path = cache_root / key / "cells.npz"
        return dict(np.load(path)) if path.exists() else None

    stats = {key: json.loads(path.read_text(encoding="utf-8")) for key in CITIES
             if (path := out_root / key / "stats.json").exists()}
    missing = [key for key, s in stats.items() if "model" in s and not (cache_root / key / "cells.npz").exists()]
    if missing:
        raise SystemExit(f"No cells in {cache_root} for: {', '.join(missing)}. The table needs them for the Vienna "
                         f"model, so {out_root / 'summary.csv'} is left as it is. "
                         f"Run first: python -m uhi.cities --city {' '.join(missing)}")
    reference = cells(REFERENCE_CITY)
    rows = []
    for key, s in stats.items():
        parks, fitted = s.get("park_comparison", {}), s.get("model", {})
        check = fitted.get("check_parks", {})
        delta = check.get("park_minus_sealed_away_from_water_c", {})
        cv = fitted.get("cross_validation", {}).get("boosting", {}).get("away_from_training_blocks", {})
        row = {
            "city": s["city"], "group": s["group"], "scenes_used": s["scenes_used"],
            "no_temperature_share": s.get("temperature_gap_share_of_land"),
            "parks_in_osm": s["sites"].get("park", 0), "parks": parks.get("parks"),
            "sealed_sites": len(parks.get("sealed_sites", [])) or None,
            "parks_minus_sealed_c": parks.get("away_from_water_median_delta_c"),
            "held_out_r2": cv.get("r2"), "held_out_mae_c": cv.get("mae"), "spread_c": fitted.get("spread_c"),
            "parks_check_r": check.get("r"), "parks_check_mae_c": check.get("mae_c"),
            "parks_minus_sealed_composite_c": delta.get("observed"), "parks_minus_sealed_predicted_c": delta.get("predicted"),
            "note": s.get("note") or parks.get("note"),
        }
        own = cells(key)
        if reference is not None and own is not None and key != REFERENCE_CITY:
            t = transfer(reference, own)
            row.update({"vienna_model_r": t["r"], "vienna_model_slope": t["slope_predicted_per_observed"],
                        "vienna_model_mae_c": t["mae"], "predict_zero_mae_c": t["mae_predict_zero"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.round(2).to_csv(out_root / "summary.csv", index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--city", nargs="*", default=[], help=f"all, or any of: {', '.join(CITIES)}")
    parser.add_argument("--compare", action="store_true", help="write the table over all cities that have run")
    parser.add_argument("--years", default="2019-2026", help="first-last year")
    parser.add_argument("--max-items", default=MAX_ITEMS, type=int, help="the clearest scenes of the season")
    parser.add_argument("--cache", default=Path("data/cache/cities"), type=Path)
    parser.add_argument("--out", default=Path("results/cities"), type=Path)
    parser.add_argument("--refresh", action="store_true", help="repeat the catalogue searches and OSM queries")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # city names on a Windows console
    years = tuple(int(y) for y in args.years.split("-"))
    failed = []
    for key in (list(CITIES) if args.city == ["all"] else args.city):
        if key not in CITIES:
            raise SystemExit(f"Unknown city '{key}'. Use one of: {', '.join(CITIES)}")
        try:
            run_city(key, args.cache, args.out, years, args.max_items, args.refresh)
        except (SystemExit, OSError, ValueError) as exc:  # one city must not stop the others
            print(f"{key}: failed, {type(exc).__name__}: {exc}")
            failed.append(key)
    if args.compare:
        print(compare(args.cache, args.out).round(2).to_markdown(index=False))
    if failed:  # the others have run, but the run as a whole has not worked
        raise SystemExit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
