"""Site export: the project's results as small web files for the map page in `site/`.

Usage (from the repository root):
    python -m uhi.site_export [--years 2013-2026] [--out site/data]

Reads the result tables in `results/`, the Landsat windows and city layers in
`data/cache/`, and the two fitted models (artifacts `model-bundle` and
`air-model-bundle` of the analysis workflow, unpacked into `data/cache/`).
Writes PNG overlays in Web Mercator with their bounds, GeoJSON for the sites,
stations and scenarios, and `meta.json`, which tells the page what each file is.

Nothing is analysed anew. The maps are recomputed the way the analysis steps
compute them and compared with the numbers in `results/` before anything is
written; a mismatch (for example a model bundle from another run) stops the export.

    python -m uhi.site_export --only what-if

writes only the what-if sites (`results/what_if`, made by `python -m uhi.what_if`)
and their entry in `meta.json`. That part needs no cache and no model: the cells are
in the results, and they must give the numbers of the table. `--only backtest` does the same
for the page "Then and now" (`results/backtest`, made by `python -m uhi.backtest`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from PIL import Image
from rasterio.features import geometry_mask
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform
from shapely.geometry import mapping, shape

from . import air_model, air_scenario, data, layout, model, scenario, what_if
from . import air_model_stats as ams
from . import eu_layout as eu
from . import features as ft
from . import model_stats as ms

WEB_MERCATOR = "EPSG:3857"  # what Leaflet draws in: an image on this grid needs no warping in the browser
LEVELS = 255  # colour steps of an overlay; palette index 0 is "no value"
COORD_DIGITS = 6  # decimals of longitude/latitude, about 0.1 m

# Two poles and a neutral middle: cooler (blue), no difference (grey), warmer (red).
DIVERGING = ("#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef", "#cde2fb", "#f0efec",
             "#fbd5d0", "#f1a59b", "#e66f67", "#d03b3b", "#a82a2e", "#7a1a22")
# One hue, light to dark: how much cooler a park is than the sealed sites.
COOLING = ("#e3f6ee", "#b5e6d2", "#80d2b2", "#47b890", "#1f9a72", "#107a58", "#0a5c42", "#06402e")

# Colour scale limits in °C. The diverging ones are symmetric around zero.
SURFACE_LIMIT_C = 8.0  # surface minus city mean: 98 % of the cells lie within
AIR_LIMIT_C = 4.0  # night air against the reference; the stations span -3.3 to +3.0
SURFACE_CHANGE_LIMIT_C = 4.0
AIR_CHANGE_LIMIT_C = 2.5  # building on the field warms single cells by up to 2.4
PARK_COOLING_LIMIT_C = -10.0  # the coolest park, the Prater, is -8.9

SCENARIO_TITLES = {
    "car_park_to_tree_park": "Car park → park with trees",
    "car_park_to_lawn": "Car park → lawn",
    "pocket_park_in_car_park": "1 ha of the car park → pocket park with trees",
    "field_to_housing": "Field → built over",
    # the air model's housing is a fixed pattern (rows of building, paving and lawn), not Vienna's mix
    ("air", "field_to_housing"): "Field → housing, 15 m high",
}
STATION_PREFIX = "Wien "
# The twelve districts that make up the city of Zurich (Open Data Stadt Zürich, CC0).
ZURICH_DISTRICTS_URL = ("https://www.ogd.stadt-zuerich.ch/wfs/geoportal/Stadtkreise?service=WFS&version=1.1.0"
                        "&request=GetFeature&outputFormat=GeoJSON&typename=adm_stadtkreise_v")


# ---------------------------------------------------------------------------- colours


def palette(stops: tuple[str, ...], n: int = LEVELS) -> np.ndarray:
    """`n` colours evenly spaced along `stops` (hex), as an (n, 3) uint8 array."""
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], dtype=float)
    at = np.linspace(0, len(stops) - 1, n)
    out = np.stack([np.interp(at, np.arange(len(stops)), rgb[:, c]) for c in range(3)], axis=1)
    return np.round(out).astype("uint8")


def palette_hex(stops: tuple[str, ...], n: int = LEVELS) -> list[str]:
    return ["#%02x%02x%02x" % tuple(c) for c in palette(stops, n)]


def encode(values: np.ndarray, vmin: float, vmax: float, n: int = LEVELS) -> np.ndarray:
    """Palette index per cell: 0 where there is no value, 1..n from `vmin` to `vmax` (clipped)."""
    v = np.asarray(values, dtype=float)
    scaled = (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin) * (n - 1)
    return np.where(np.isfinite(v), np.round(scaled) + 1, 0).astype("uint8")


def decode(index: np.ndarray, vmin: float, vmax: float, n: int = LEVELS) -> np.ndarray:
    """The value a palette index stands for (the page does the same on a click); NaN for 0."""
    i = np.asarray(index, dtype=float)
    return np.where(i > 0, vmin + (i - 1) / (n - 1) * (vmax - vmin), np.nan)


# ---------------------------------------------------------------------------- rasters


def to_web_mercator(values: np.ndarray, src_transform, crs: str, oversample: int = 1):
    """A map on a north-up grid in `crs`, resampled (nearest cell) to Web Mercator.

    Returns the array and its bounds as [[south, west], [north, east]] in degrees,
    the form Leaflet's image overlay takes. `oversample` splits every cell, so
    that cell edges, which are slightly rotated against the new grid, stay sharp.
    """
    h, w = values.shape
    left, bottom, right, top = array_bounds(h, w, src_transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(crs, WEB_MERCATOR, w, h, left, bottom, right, top)
    if oversample > 1:
        dst_transform, dst_w, dst_h = calculate_default_transform(
            crs, WEB_MERCATOR, w, h, left, bottom, right, top, resolution=dst_transform.a / oversample)
    out = np.full((dst_h, dst_w), np.nan, dtype="float32")
    reproject(np.asarray(values, dtype="float32"), out, src_transform=src_transform, src_crs=crs,
              dst_transform=dst_transform, dst_crs=WEB_MERCATOR, src_nodata=np.nan, dst_nodata=np.nan,
              resampling=Resampling.nearest)
    west, south, east, north = array_bounds(dst_h, dst_w, dst_transform)
    lon, lat = transform(WEB_MERCATOR, "EPSG:4326", [west, east], [south, north])
    bounds = [[round(lat[0], COORD_DIGITS), round(lon[0], COORD_DIGITS)],
              [round(lat[1], COORD_DIGITS), round(lon[1], COORD_DIGITS)]]
    return out, bounds


def write_png(path: Path, index: np.ndarray, colours: np.ndarray) -> None:
    """An 8-bit palette PNG: index 0 transparent, index k the colour `colours[k - 1]`."""
    image = Image.fromarray(index, mode="P")
    image.putpalette([0, 0, 0] + colours.ravel().tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, transparency=0, optimize=True)


def clip_index(index: np.ndarray, bounds: list, limits) -> np.ndarray:
    """An overlay with palette index 0 ("no value") wherever a pixel's centre lies outside `limits`.

    `bounds` are the overlay's [[south, west], [north, east]], `limits` a shape in
    longitude/latitude. The page then colours the city and nothing around it.
    """
    (south, west), (north, east) = bounds
    (x0, x1), (y0, y1) = transform("EPSG:4326", WEB_MERCATOR, [west, east], [south, north])
    h, w = index.shape
    outline = gpd.GeoSeries([limits], crs="EPSG:4326").to_crs(WEB_MERCATOR).iloc[0]
    inside = geometry_mask([outline], (h, w), from_bounds(x0, y0, x1, y1, w, h), invert=True)
    return np.where(inside, index, 0).astype("uint8")


def write_overlay(path: Path, values: np.ndarray, grid: data.Grid, crs: str, limit: float,
                  oversample: int = 1, limits=None) -> dict:
    """Write `values` (°C, NaN = no value) as a diverging overlay; returns its entry for `meta.json`.

    With `limits` (a shape in longitude/latitude) only what lies inside is drawn;
    `cells` still counts every cell of the analysis.
    """
    warped, bounds = to_web_mercator(values, grid.transform, crs, oversample)
    index = encode(warped, -limit, limit)
    write_png(path, index if limits is None else clip_index(index, bounds, limits), palette(DIVERGING))
    return {"file": path.name, "bounds": bounds, "width": int(warped.shape[1]), "height": int(warped.shape[0]),
            "domain": [-limit, limit], "ramp": "diverging", "cell_m": abs(float(grid.transform.a)),
            "cells": int(np.isfinite(values).sum())}


# ---------------------------------------------------------------------------- vectors


def _rounded(obj, digits: int = COORD_DIGITS):
    if isinstance(obj, (list, tuple)):
        return [_rounded(o, digits) for o in obj]
    return round(float(obj), digits)


def geometry_json(geom, digits: int = COORD_DIGITS) -> dict:
    """A shapely geometry (longitude/latitude) as GeoJSON with rounded coordinates."""
    g = mapping(geom)
    return {"type": g["type"], "coordinates": _rounded(g["coordinates"], digits)}


def _clean(value, digits: int = 3):
    """A table value as JSON: NaN becomes null, floats are rounded, numpy types unwrapped.

    Three decimals, as in the result tables: the page rounds once more for display, and
    rounding 0.247 to 0.25 here would make it show 0.3.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else round(float(value), digits)
    return None if value is None else str(value)


def feature(geometry: dict, properties: dict) -> dict:
    return {"type": "Feature", "properties": {k: _clean(v) for k, v in properties.items()}, "geometry": geometry}


def write_geojson(path: Path, features: list[dict]) -> None:
    write_json(path, {"type": "FeatureCollection", "features": features})


def zurich_limits(cache: Path):
    """The city of Zurich in its metric CRS: its twelve districts merged, downloaded once."""
    path = cache / "wfs" / "zurich_stadtkreise.geojson"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(ZURICH_DISTRICTS_URL, timeout=300)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    # one district outline touches itself, which the merge does not accept as it comes
    return gpd.read_file(path).to_crs(eu.city_crs("zurich")).geometry.make_valid().union_all()


def limits_feature(name: str, limits, crs: str) -> dict:
    """A city's limits (a shape in the metric `crs`) as a GeoJSON feature, simplified to 10 m."""
    wgs = gpd.GeoSeries([limits.simplify(10.0)], crs=crs).to_crs("EPSG:4326").iloc[0]
    return feature(geometry_json(wgs, 5), {"name": name})


def sites_features(sites: gpd.GeoDataFrame, summary: pd.DataFrame, simplify_m: float = 1.0) -> list[dict]:
    """Parks and sealed reference sites of the multi-scene analysis, with their results.

    `sites` holds the outlines (columns site, geometry; any projected CRS), `summary` is
    `results/multi_scene/site_summary.csv`. Every site of the summary must have its
    outline, with the same area: otherwise the outlines are not the ones that were analysed.
    """
    outlines = sites.set_index("site")
    missing = sorted(set(summary["site"]) - set(outlines.index))
    if missing:
        raise SystemExit(f"No outline for {len(missing)} analysed sites, e.g. {missing[:3]}")
    geoms = outlines.geometry.loc[summary["site"]]
    area_ha = geoms.area.to_numpy() / 1e4
    off = np.abs(area_ha - summary["area_ha"].to_numpy()) > 0.01 + 0.001 * area_ha
    if off.any():
        raise SystemExit(f"Outline and analysed area differ for {summary['site'][off].tolist()[:3]}")
    wgs = geoms.simplify(simplify_m).to_crs("EPSG:4326")
    out = []
    for row, geom in zip(summary.itertuples(), wgs):
        out.append(feature(geometry_json(geom), {
            "name": row.site, "kind": row.kind, "size_class": row.size_class, "area_ha": row.area_ha,
            "near_water": row.near_water, "ndvi": row.ndvi_s2, "scenes": row.scenes,
            "delta_c": row.delta_median_c, "q25_c": row.delta_q25_c, "q75_c": row.delta_q75_c,
            "surface_c": row.lst_median_c,
        }))
    return out


def stations_features(night: pd.DataFrame, day: pd.DataFrame, check: pd.DataFrame) -> list[dict]:
    """Vienna's weather stations: night and evening deviation, the day result, the air model's answer.

    `night` is `results/night_stations/station_summary.csv` (one row per station and
    window), `day` is `results/stations/station_summary.csv`, `check` is
    `results/air_model/vienna_check.csv`.
    """
    day = day.assign(id=day["id"].astype(str)).set_index("id")
    night = night.assign(station_id=night["station_id"].astype(str))
    check = check.assign(station_id=check["station_id"].astype(str)).set_index(["station_id", "window"])
    out = []
    for sid, rows in night.groupby("station_id", sort=False):
        first = rows.iloc[0]
        props = {
            "name": first["name"].removeprefix(STATION_PREFIX), "altitude_m": int(first["altitude_m"]),
            "green_300m": first["green_300m"], "built_300m": first["built_300m"], "built_500m": first["built_500m"],
            "in_reference": bool(ams.low_station_reference([first["altitude_m"]])[0]),
            "day_dev_c": first["day_median_dev_c"],
        }
        for row in rows.itertuples():
            w = row.window
            props.update({f"{w}_dev_c": row.median_dev_c, f"{w}_q25_c": row.q25_c, f"{w}_q75_c": row.q75_c,
                          f"{w}_nights": row.n_nights})
            if (sid, w) in check.index:
                props[f"{w}_model_c"] = check.loc[(sid, w), "predicted_dev_ridge_c"]
        if sid in day.index:
            d = day.loc[sid]
            props.update({"day_air_c": d["air_median_c"], "day_surface_c": d["lst_median_c"],
                          "day_gap_c": d["gap_median_c"], "day_scenes": d["scenes"]})
        point = {"type": "Point", "coordinates": _rounded([first["lon"], first["lat"]], 4)}
        out.append(feature(point, props))
    return out


def sensors_features(predictions: pd.DataFrame) -> list[dict]:
    """The street sensors of Zurich and Winterthur: observed anomaly and what the model said.

    `predictions` is `results/air_model/station_predictions.csv`. For Zurich the model
    value is the held-out one, for Winterthur the one transferred from Zurich.
    """
    out = []
    for (city, sid), rows in predictions.groupby(["city", "station_id"], sort=False):
        first = rows.iloc[0]
        props = {"name": str(sid), "city": city, "altitude_m": int(first["elevation_m"]),
                 "held_out": city == "Zurich"}
        for row in rows.itertuples():
            model_c = row.cv_ridge_c if city == "Zurich" else row.transfer_ridge_c
            props.update({f"{row.window}_dev_c": row.observed_c, f"{row.window}_model_c": model_c})
        point = {"type": "Point", "coordinates": _rounded([first["lon"], first["lat"]], 4)}
        out.append(feature(point, props))
    return out


def cell_table(cells: pd.DataFrame, cell_m: float, crs: str) -> dict:
    """The changed cells of a scenario, compact: one row per cell and two half-edge vectors.

    `cells` has the columns the scenario tools write (x and y of the cell centre in
    `crs`, before_c, change_c, low_c, high_c, inside, features_outside_training).
    A row is [lon, lat, before, change, low, high, inside, features outside the
    training range]. The cells are squares in `crs`; their corners are the centre
    plus and minus `u` (half an edge eastwards) and `v` (northwards), both in
    degrees. Over the few kilometres of a scenario one pair of vectors fits every
    cell to within centimetres.
    """
    x, y = cells["x"].to_numpy(dtype=float), cells["y"].to_numpy(dtype=float)
    lon, lat = (np.asarray(a) for a in transform(crs, "EPSG:4326", x.tolist(), y.tolist()))
    half = cell_m / 2
    cx, cy = float(x.mean()), float(y.mean())
    (lon0, lon_e, lon_n), (lat0, lat_e, lat_n) = transform(crs, "EPSG:4326", [cx, cx + half, cx], [cy, cy, cy + half])
    rows = [
        [round(float(lo), COORD_DIGITS), round(float(la), COORD_DIGITS), _clean(r.before_c), _clean(r.change_c),
         _clean(r.low_c), _clean(r.high_c), int(bool(r.inside)), int(r.features_outside_training)]
        for lo, la, r in zip(lon, lat, cells.itertuples())
    ]
    return {"columns": ["lon", "lat", "before_c", "change_c", "low_c", "high_c", "inside", "outside_training"],
            "cell_m": cell_m, "u": [round(lon_e - lon0, 8), round(lat_e - lat0, 8)],
            "v": [round(lon_n - lon0, 8), round(lat_n - lat0, 8)], "cells": rows}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def scenario_entry(model_id: str, name: str, cover: str, summary: dict, geometry_wgs, cells_file: str,
                   cell_m: float, place: str) -> dict:
    """One example scenario for `meta.json`: where it is, what changes, the result with its band."""
    w, s, e, n = geometry_wgs.bounds
    title = SCENARIO_TITLES.get((model_id, name)) or SCENARIO_TITLES.get(name, name)
    entry = {
        "id": f"{model_id}_{name}", "model": model_id, "name": name, "title": title,
        "place": place, "cover": cover, "area_ha": round(float(summary["area_ha"]), 1),
        "cells_file": cells_file, "cell_m": cell_m,
        "bounds": [[round(s, 5), round(w, 5)], [round(n, 5), round(e, 5)]],
        "outline": geometry_json(geometry_wgs.simplify(1e-5)),
        "cells_outside_training_range": int(summary.get("cells_outside_training_range", 0)),
    }
    for part in ("inside", "around"):
        if summary.get(part):
            p = summary[part]
            entry[part] = {"cells": int(p["cells"]), "change_c": _clean(float(p["mean_change_c"])),
                           "low_c": _clean(float(p["mean_low_c"])), "high_c": _clean(float(p["mean_high_c"]))}
    return entry


def what_if_sites(folder: Path, out: Path, simplify_m: float = 1.0) -> list[dict]:
    """The what-if sites as GeoJSON features, each with its changes, and a cell file per change.

    `folder` is `results/what_if`: `summary.csv` (one row per site and cover), `cells.csv`
    (every changed cell of every row) and `sites.geojson` (the outlines). Before a
    cell file is written its cells are counted and averaged again; they must give the
    row of the table.
    """
    summary = pd.read_csv(folder / "summary.csv")
    cells = {key: part for key, part in pd.read_csv(folder / "cells.csv").groupby(["site", "cover"], sort=False)}
    outlines = gpd.read_file(folder / "sites.geojson").set_index("site")
    if set(outlines.index) != set(summary["site"]):
        raise SystemExit("What if: the outlines are not those of the sites in the table.")
    shapes = outlines.geometry.to_crs(data.CRS).simplify(simplify_m).to_crs("EPSG:4326")
    features = []
    for site, rows in summary.groupby("site", sort=False):
        first = rows.iloc[0]
        changes = []
        for row in rows.itertuples():
            part = cells.get((site, row.cover))
            what = f"What if, {site} as {row.cover}"
            if part is None:
                raise SystemExit(f"{what}: no cells in the results.")
            own, rest = part[part["inside"].astype(bool)], part[~part["inside"].astype(bool)]
            close(len(part), row.cells_changed, f"{what}, cells", 0)
            close(len(own), row.inside_cells, f"{what}, cells inside", 0)
            close(len(rest), row.around_cells, f"{what}, cells around", 0)
            change = {"id": f"what_if_{site}_{row.cover}", "cover": row.cover, "cells": int(len(part)),
                      "cells_file": f"what_if/{site}_{row.cover}.json",
                      "cells_outside_training_range": int(row.cells_outside_training_range),
                      "strongest_change_c": _clean(row.strongest_change_c)}
            for name, group, columns in (("inside", own, ("change_c", "low_c", "high_c")),
                                         ("around", rest, ("around_change_c", "around_low_c", "around_high_c"))):
                if not len(group):
                    continue
                for column, cell_column in zip(columns, ("change_c", "low_c", "high_c")):
                    close(group[cell_column].mean(), getattr(row, column), f"{what}, {column}")
                change[name] = {"cells": int(len(group)), "change_c": _clean(getattr(row, columns[0])),
                                "low_c": _clean(getattr(row, columns[1])), "high_c": _clean(getattr(row, columns[2]))}
            if len(own):
                close(own["before_c"].mean(), row.before_c, f"{what}, before")
                change["inside"]["before_c"] = _clean(row.before_c)
            write_json(out / change["cells_file"], cell_table(part, 90.0, data.CRS))
            changes.append(change)
        properties = {"site": site, "kind": first["kind"], "name": first["name"], "area_ha": round(float(first["area_ha"]), 2),
                      "building_share": round(float(first["building_share"]), 2)}
        if first["kind"] == "car_park":
            properties.update(district=int(first["district"]), district_name=what_if.DISTRICTS[int(first["district"])],
                              number=int(first["number"]))
        entry = feature(geometry_json(shapes.loc[site]), properties)
        entry["properties"]["changes"] = changes
        features.append(entry)
    return features


BACKTEST_SITE_COLUMNS = (  # what the page shows of a site
    "site", "district_name", "ha", "cells", "class_2014", "class_2024",
    "before_summers", "after_summers", "scenes_before", "scenes_after", "before_c", "after_c",
    "observed_change_c", "noise_sd_c", "noise_low_c", "noise_high_c",
    "predicted_change_c", "predicted_seen_c", "predicted_five_c", "predicted_low_c", "predicted_high_c",
    "planned_change_c", "predicted_with_nearby_c", "other_built_over_nearby_ha",
)
BACKTEST_PHOTO_COLUMNS = ("photo_year", "photo_seen")  # the check by eye, where the results carry it
# the scores the page shows, each with the columns of the site table it comes from: prediction, and its band
BACKTEST_SCORES = {
    "model_out_of_fold": ("predicted_change_c", None, None),
    "model_five_with_band": ("predicted_five_c", "predicted_low_c", "predicted_high_c"),
    "model_seen_by_four": ("predicted_seen_c", None, None),
    "model_with_nearby_out_of_fold": ("predicted_with_nearby_c", None, None),
    "planner_out_of_fold": ("planned_change_c", None, None),
}


def backtest_export(res: Path, out: Path) -> dict:
    """`backtest.json` for the page "Then and now", from `results/backtest` (made by `python -m uhi.backtest`).

    Nothing is computed anew, but everything is checked: each site's observed change must be the mean of its cells,
    and every score the page shows must be the one its sites give. A mismatch stops the export.
    """
    from . import backtest

    folder = res / "backtest"
    stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    table = pd.read_csv(folder / "sites.csv")
    cells = pd.read_csv(folder / "cells.csv")
    outlines = gpd.read_file(folder / "sites.geojson").set_index("site")
    per_site = cells.groupby("site")["observed_change_c"].mean()
    for row in table.itertuples():
        close(per_site[row.site], row.observed_change_c, f"{row.site}: observed change from its cells", 2e-4)
    obs = table["observed_change_c"]
    for name, (column, low, high) in BACKTEST_SCORES.items():
        found = backtest.scores(obs, table[column], None if low is None else table[low], None if high is None else table[high])
        for key, value in found.items():
            if key == "sites":
                if value != stats["all"][name]["sites"]:
                    raise SystemExit(f"{name}: {value} sites in the table, {stats['all'][name]['sites']} in stats.json")
            elif value is not None:
                close(value, stats["all"][name][key], f"{name} {key}", 2e-4)
    for key, value in backtest.baselines(obs).items():
        close(value, stats["all"]["baselines"][key], f"baseline {key}", 2e-4)
    # the two readings of the observation the page names besides: against fields that stayed fields, and with the
    # before window ending a summer earlier (on the sites that window measures)
    others = [("against_stable_farmland_out_of_fold", table, "observed_vs_stable_farmland_c", "predicted_change_c")]
    if "green_in_the_photo" in stats["all"]:
        others.append(("green_in_the_photo", table[table["photo_seen"] == "green"], "observed_change_c", "predicted_change_c"))
    if "before_a_summer_earlier" in stats["all"]:
        early = table[np.isfinite(table["early_observed_change_c"])]
        others.append(("before_a_summer_earlier", early, "early_observed_change_c", "early_predicted_change_c"))
    for name, part, observed, predicted in others:
        expected = stats["all"][name].get("model_out_of_fold", stats["all"][name])
        for key, value in backtest.scores(part[observed], part[predicted]).items():
            if key == "sites":
                if value != expected["sites"]:
                    raise SystemExit(f"{name}: {value} sites in the table, {expected['sites']} in stats.json")
            elif value is not None:
                close(value, expected[key], f"{name} {key}", 2e-4)
    close(table["noise_sd_c"].median(), stats["all"]["noise_sd_median_c"], "median noise", 0.006)
    if len(table) != stats["land_use"]["sites_measured"] or set(outlines.index) != set(table["site"]):
        raise SystemExit("the sites of sites.csv, sites.geojson and stats.json are not the same")
    columns = BACKTEST_SITE_COLUMNS + tuple(c for c in BACKTEST_PHOTO_COLUMNS if c in table)
    sites = []
    for row in table.itertuples():
        entry = {c: _clean(getattr(row, c)) for c in columns}
        entry["outline"] = geometry_json(outlines.geometry[row.site])
        sites.append(entry)
    summary = {k: stats[k] for k in ("land_use", "all", "photo_check") if k in stats}
    write_json(out / "backtest.json", {"summary": summary, "noise_z": backtest.NOISE_Z, "sites": sites})
    return {"file": "backtest.json", "sites": len(sites)}


def what_if_export(res: Path, out: Path) -> dict:
    """Write the what-if files and return their entry for `meta.json`."""
    features = what_if_sites(res / "what_if", out)
    write_geojson(out / "what_if.geojson", features)
    return {"file": "what_if.geojson", "cell_m": 90.0, "model": "surface", "place": "Vienna",
            "sites": len(features), "changes": sum(len(f["properties"]["changes"]) for f in features)}


# -------------------------------------------------------------------- recomputed maps


def close(found: float, expected: float, what: str, tolerance: float = 0.002) -> None:
    """Stop when a recomputed number is not the one in `results/`."""
    if not abs(float(found) - float(expected)) <= tolerance:
        raise SystemExit(f"{what}: recomputed {found:.4f}, results say {expected:.4f}. "
                         "The cache or the model bundle is not the one these results came from.")


def held_out_map(models: list, X: np.ndarray, fold: np.ndarray, rows: np.ndarray, shape) -> np.ndarray:
    """Every cell predicted by the model that was not trained on its fold (model k never saw fold k)."""
    pred = np.full(len(rows), np.nan)
    for k, fitted in zip(sorted(set(fold.tolist())), models):
        test = fold == k
        pred[test] = fitted.predict(X[test])
    out = np.full(shape, np.nan, dtype="float32")
    out.ravel()[rows] = pred
    return out


def surface_maps(cache: Path, first: int, last: int, bundle: dict, layers: dict, gap: np.ndarray,
                 passes: dict, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Observed and held-out predicted surface anomaly on 90 m cells, as `uhi.model` makes them."""
    grid30 = scenario.bundle_grid(bundle)
    cells = layout.cell_grid(grid30)
    city_geom = data.wfs("LANDESGRENZEOGD", cache).geometry.union_all()
    city = geometry_mask([city_geom], grid30.shape, grid30.transform, invert=True)
    groups, _, _ = model.scene_stacks(passes, grid30, cache, city & ~gap, first, last, set(), 0.8)
    target = ft.to_cells(ft.composite(groups["recent"], 10))
    usable = ft.to_cells(np.where(city, 1.0, np.nan)) == 1.0
    rows = np.flatnonzero((usable & np.isfinite(target)).ravel())
    y = target.ravel()[rows]
    expect = stats["target"]
    close(len(groups["recent"]), expect["scenes_recent"], "Surface target, scenes", 0)
    close(len(rows), expect["cells_with_target"], "Surface target, cells", 0)
    close(np.percentile(y, 5), expect["p05_c"], "Surface target, 5th percentile")
    close(np.percentile(y, 95), expect["p95_c"], "Surface target, 95th percentile")

    X = ft.matrix(ft.build_features(layers), bundle["features"])[rows]
    fold = ms.block_folds(cells.shape).ravel()[rows]
    predicted = held_out_map(bundle["models"], X, fold, rows, target.shape)
    score = ms.scores(y, predicted.ravel()[rows])
    expect = stats["cross_validation"]["boosting"]["all_test_cells"]
    close(score["mae"], expect["mae"], "Surface model, held-out error")
    close(score["r2"], expect["r2"], "Surface model, held-out R²")
    return np.where(usable, target, np.nan), predicted


def air_maps(bundle: dict, root: Path, night: pd.DataFrame, stats: dict) -> dict[str, np.ndarray]:
    """The night air anomaly per 30 m cell for Zurich and Vienna, as `uhi.air_model` makes them."""
    fitted = bundle["windows"][air_model.MAIN_WINDOW]["model"]
    zurich = air_model.predict_map(fitted, air_model.city_features("zurich", root), bundle["elevation_ref"]["zurich"])
    feats = air_model.city_features("vienna", root)
    ref = bundle["elevation_ref"]["vienna"]
    stations = night.drop_duplicates("station_id").reset_index(drop=True)
    at_stations = fitted.predict(ams.model_matrix(
        air_model.sample("vienna", feats, stations["lon"], stations["lat"]), ref))
    low = ams.low_station_reference(stations["altitude_m"])
    vienna = air_model.predict_map(fitted, feats, ref) - at_stations[low].mean()
    maps = {"zurich": zurich, "vienna": vienna}
    for city, values in maps.items():
        expect = stats["maps"][f"{city}_{air_model.MAIN_WINDOW}"]
        found = air_model.map_summary(values)
        close(found["cells"], expect["cells"], f"Air map of {city}, cells", 0)
        for key in ("p05_c", "p50_c", "p95_c"):
            close(found[key], expect[key], f"Air map of {city}, {key}")
    return maps


def surface_scenarios(bundle: dict, layers: dict, examples: Path, stats: dict, out: Path) -> list[dict]:
    """Run the surface model's example scenarios again; they must give the committed summaries."""
    grid30 = scenario.bundle_grid(bundle)
    edits = scenario.read_edits(examples)
    entries = []
    for name in dict.fromkeys(edits["name"]):
        one = edits[edits["name"] == name]
        cells, summary = scenario.run(bundle, layers, one, grid30)
        expect = stats["scenarios"][name]
        close(summary["cells_changed"], expect["cells_changed"], f"Scenario {name}, cells", 0)
        for part in ("inside", "around"):
            close(summary[part]["mean_change_c"], expect[part]["mean_change_c"], f"Scenario {name}, {part}")
        file = f"scenarios/surface_{name}.json"
        write_json(out / file, cell_table(cells, 90.0, data.CRS))
        shape = one.to_crs("EPSG:4326").geometry.union_all()
        entries.append(scenario_entry("surface", name, one["cover"].iloc[0], summary, shape, file, 90.0, "Vienna"))
    return entries


def air_scenarios(folder: Path, out: Path, city: str = "zurich") -> list[dict]:
    """The air model's example scenarios, from the cells and summaries the air-scenario step wrote."""
    examples = gpd.read_file(folder / "examples.geojson")
    entries = []
    for name in dict.fromkeys(examples["name"]):
        stem = f"{name}_{city}_{air_model.MAIN_WINDOW}"
        cells = pd.read_csv(folder / f"{stem}_cells.csv", comment="#")
        summary = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
        file = f"scenarios/air_{name}.json"
        write_json(out / file, cell_table(cells, eu.PIXEL_M, eu.city_crs(city)))
        one = examples[examples["name"] == name]
        entries.append(scenario_entry("air", name, one["cover"].iloc[0], summary, one.geometry.union_all(),
                                      file, eu.PIXEL_M, air_model.CITY_NAMES[city]))
    return entries


def folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


# ------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", default="2013-2026", help="first-last summer of Landsat 8/9, as in the analyses")
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--results", default=Path("results"), type=Path)
    parser.add_argument("--out", default=Path("site/data"), type=Path)
    parser.add_argument("--only", choices=["what-if", "backtest"], help="write only this part and its entry in meta.json")
    args = parser.parse_args()
    first, last = (int(y) for y in args.years.split("-"))
    res, out = args.results, args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.only == "backtest":
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        meta["backtest"] = backtest_export(res, out)
        write_json(out / "meta.json", meta)
        print(f"{meta['backtest']['sites']} backtest sites; the whole page: {folder_bytes(out.parent) / 1e6:.2f} MB")
        return
    if args.only == "what-if":
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        meta["what_if"] = what_if_export(res, out)
        write_json(out / "meta.json", meta)
        print(f"{meta['what_if']['sites']} what-if sites with {meta['what_if']['changes']} changes; "
              f"the whole page: {folder_bytes(out.parent) / 1e6:.2f} MB")
        return

    # Landsat windows: the gap mask decides the sealed sites, the scenes make the surface map
    grid30 = data.landsat_grid()
    items = data.landsat_items(args.cache, range(first, last + 1), 70.0)
    data.fetch_landsat(items, grid30, args.cache)
    passes = data.landsat_passes(items)
    gap = data.landsat_gap_mask(passes, grid30, args.cache)

    # Parks and sealed sites
    sites = data.build_sites(args.cache, grid30, gap)
    summary = pd.read_csv(res / "multi_scene" / "site_summary.csv")
    write_geojson(out / "sites.geojson", sites_features(sites, summary))
    # City limits: drawn as outlines, and the air maps are shown inside them only
    boundaries = [
        limits_feature("Vienna", data.wfs("LANDESGRENZEOGD", args.cache).geometry.union_all(), data.CRS),
        limits_feature("Zurich", zurich_limits(args.cache), eu.city_crs("zurich")),
    ]
    write_geojson(out / "boundary.geojson", boundaries)
    limits = {b["properties"]["name"].lower(): shape(b["geometry"]) for b in boundaries}

    # Stations and street sensors
    night = pd.read_csv(res / "night_stations" / "station_summary.csv")
    write_geojson(out / "stations.geojson", stations_features(
        night, pd.read_csv(res / "stations" / "station_summary.csv"),
        pd.read_csv(res / "air_model" / "vienna_check.csv")))
    write_geojson(out / "sensors.geojson", sensors_features(
        pd.read_csv(res / "air_model" / "station_predictions.csv")))

    # Surface: observed and held-out predicted map, example scenarios
    bundle, layers = scenario.load_bundle(args.cache)
    model_stats = json.loads((res / "model" / "stats.json").read_text(encoding="utf-8"))
    observed, predicted = surface_maps(args.cache, first, last, bundle, layers, gap, passes, model_stats)
    cells = layout.cell_grid(scenario.bundle_grid(bundle))
    rasters = {
        "surface_observed": write_overlay(out / "surface_observed.png", observed, cells, data.CRS,
                                          SURFACE_LIMIT_C, oversample=3),
        "surface_model": write_overlay(out / "surface_model.png", predicted, cells, data.CRS,
                                       SURFACE_LIMIT_C, oversample=3),
    }
    scenarios = surface_scenarios(bundle, layers, res / "model" / "scenarios" / "examples.geojson", model_stats, out)

    # Night air: Vienna (bonus) and Zurich (where the model was trained), example scenarios
    air_bundle = air_scenario.load_bundle(args.cache / "air_model")
    air_stats = json.loads((res / "air_model" / "stats.json").read_text(encoding="utf-8"))
    for city, values in air_maps(air_bundle, args.cache / "eu_layout", night, air_stats).items():
        rasters[f"air_night_{city}"] = write_overlay(out / f"air_night_{city}.png", values, eu.city_grid(city),
                                                     eu.city_crs(city), AIR_LIMIT_C, limits=limits[city])
    scenarios += air_scenarios(res / "air_model" / "scenarios", out)

    meta = {
        "ramps": {"diverging": palette_hex(DIVERGING), "cooling": palette_hex(COOLING)},
        "rasters": rasters,
        "sites": {"file": "sites.geojson", "ramp": "cooling", "domain": [0.0, PARK_COOLING_LIMIT_C]},
        "stations": {"file": "stations.geojson", "ramp": "diverging", "domain": [-AIR_LIMIT_C, AIR_LIMIT_C]},
        "sensors": {"file": "sensors.geojson", "ramp": "diverging", "domain": [-AIR_LIMIT_C, AIR_LIMIT_C]},
        "boundary": {"file": "boundary.geojson"},
        "change_domain": {"surface": [-SURFACE_CHANGE_LIMIT_C, SURFACE_CHANGE_LIMIT_C],
                          "air": [-AIR_CHANGE_LIMIT_C, AIR_CHANGE_LIMIT_C]},
        "before_domain": {"surface": [-SURFACE_LIMIT_C, SURFACE_LIMIT_C], "air": [-AIR_LIMIT_C, AIR_LIMIT_C]},
        "scenarios": scenarios,
    }
    if (res / "what_if" / "summary.csv").exists():
        meta["what_if"] = what_if_export(res, out)
    if (res / "backtest" / "stats.json").exists():
        meta["backtest"] = backtest_export(res, out)
    write_json(out / "meta.json", meta)

    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        print(f"{path.stat().st_size / 1e3:9.1f} kB  {path.relative_to(out)}")
    print(f"{folder_bytes(out) / 1e6:.2f} MB in {out}; the whole page: {folder_bytes(out.parent) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
