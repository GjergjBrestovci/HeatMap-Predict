"""What if, in Zurich: car parks as parks and parks built over, through the night-air scenario tool.

Usage (from the repository root, after the air-model step; on Actions the step `air-what-if`):
    python -m uhi.air_what_if [--out results/air_what_if]

The sites come from OpenStreetMap through one Overpass query over Zurich's city box, kept inside the city line
of site/data/boundary.geojson:

- **Car parks:** closed ways tagged amenity=parking of at least `MIN_CAR_PARK_HA`. Each becomes a park with trees
  (`trees`) and a lawn (`lawn`). OSM gives no address with them here: a car park is called by its rank by size.
- **Parks:** closed ways tagged leisure=park of at least `MIN_PARK_HA`, with their OSM name where there is one.
  Each is built over (`housing`: rows of houses, paths and lawn) and becomes a car park (`car_park`).
  Parks mapped as multipolygon relations are left out (a reader cannot draw holes either).

Every change goes through `uhi.air_scenario.run`, exactly as a GeoJSON file given to `python -m uhi.air_scenario`
would. The numbers are the predicted change of the air temperature at 2-3 m on hot, calm, clear nights, per 30 m
cell, from a model trained on Zurich's street sensors: "air, night, transferred from other cities".

Besides the tables, the run writes the outlines as it used them, in the model's CRS at full precision
(`outlines_utm32.geojson.gz`): the browser's scenario tool is held against the tables with those.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, mapping

from . import air_scenario, layout
from . import eu_layout as eu

CITY = "zurich"
MIN_CAR_PARK_HA = 0.5
MIN_PARK_HA = 1.0
MOSTLY_BUILDING = 0.4  # share of a car park under a roof from which it counts as a multi-storey one
CHANGES = {"car_park": ("trees", "lawn"), "park": ("housing", "car_park")}
BOUNDARY = Path("site/data/boundary.geojson")
SITE_COLUMNS = ["site", "kind", "id", "name", "number", "area_ha", "lon", "lat"]
SUMMARY_COLUMNS = SITE_COLUMNS + [
    "building_share", "cover", "cells_changed", "inside_cells", "before_c", "change_c", "low_c", "high_c",
    "around_cells", "around_change_c", "around_low_c", "around_high_c", "strongest_change_c",
    "cells_outside_training_range",
]
CELL_COLUMNS = ["site", "cover", "row", "col", "x", "y", "before_c", "change_c", "low_c", "high_c", "inside",
                "features_outside_training"]


def query(south: float, west: float, north: float, east: float) -> str:
    box = f"({south},{west},{north},{east})"
    return f'[out:json][timeout:180];(way["amenity"="parking"]{box};way["leisure"="park"]{box};);out tags geom;'


def fetch_sites(cache: Path, refresh: bool = False) -> list[dict]:
    """The parking and park ways of the city box, from Overpass; the raw answer is cached."""
    path = cache / "air_what_if" / "osm.json.gz"
    if path.exists() and not refresh:
        return json.loads(gzip.decompress(path.read_bytes()))["elements"]
    w, s, e, n = eu.CITIES[CITY]
    payload = eu._post_overpass(query(s, w, n, e))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    return payload["elements"]


def sites_of(elements: list[dict], city_line) -> gpd.GeoDataFrame:
    """Closed ways as polygons in the model's CRS, inside the city line, large enough; the largest first per kind."""
    rows = []
    for el in elements:
        geom, tags = el.get("geometry"), el.get("tags", {})
        if el.get("type") != "way" or not geom or len(geom) < 4 or geom[0] != geom[-1]:
            continue
        kind = "car_park" if tags.get("amenity") == "parking" else "park" if tags.get("leisure") == "park" else None
        if kind:
            rows.append({"kind": kind, "id": int(el["id"]), "osm_name": tags.get("name", ""),
                         "geometry": Polygon([(p["lon"], p["lat"]) for p in geom])})
    sites = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_crs(eu.city_crs(CITY))
    sites = sites[sites.is_valid & sites.within(city_line)].copy()
    sites["area_ha"] = sites.area / 1e4
    keep = ((sites["kind"] == "car_park") & (sites["area_ha"] >= MIN_CAR_PARK_HA)) | \
           ((sites["kind"] == "park") & (sites["area_ha"] >= MIN_PARK_HA))
    sites = sites[keep].sort_values(["kind", "area_ha", "id"], ascending=[True, False, True]).reset_index(drop=True)
    sites["number"] = sites.groupby("kind").cumcount() + 1
    sites["name"] = np.where(sites["kind"] == "park", sites["osm_name"], "")
    sites["site"] = sites["kind"] + "-" + sites["id"].astype(str)
    centre = sites.geometry.representative_point().to_crs("EPSG:4326")
    sites["lon"], sites["lat"] = centre.x.round(5), centre.y.round(5)
    return sites[SITE_COLUMNS + ["geometry"]]


def city_line() -> object:
    city = gpd.read_file(BOUNDARY).to_crs(eu.city_crs(CITY))
    return city[city["name"].str.lower() == CITY].geometry.iloc[0]


def building_share(geometry, layers: dict) -> float:
    grid10 = layout.fine_grid(eu.city_grid(CITY))
    mask = layout.polygon_mask(geometry, grid10)
    return float((layers["cover"][mask] == eu.BUILDING).mean()) if mask.any() else float("nan")


def summary_row(site, cover: str, cells: pd.DataFrame, summary: dict, share: float) -> dict:
    inside, around = summary.get("inside") or {}, summary.get("around") or {}
    own = cells[cells["inside"].astype(bool)] if len(cells) else cells
    row = {c: getattr(site, c) for c in SITE_COLUMNS}
    row.update({
        "area_ha": summary["area_ha"], "building_share": share, "cover": cover, "cells_changed": summary["cells_changed"],
        "inside_cells": inside.get("cells", 0), "before_c": float(own["before_c"].mean()) if len(own) else np.nan,
        "change_c": inside.get("mean_change_c", np.nan), "low_c": inside.get("mean_low_c", np.nan),
        "high_c": inside.get("mean_high_c", np.nan), "around_cells": around.get("cells", 0),
        "around_change_c": around.get("mean_change_c", np.nan), "around_low_c": around.get("mean_low_c", np.nan),
        "around_high_c": around.get("mean_high_c", np.nan),
        "strongest_change_c": max((p["strongest_change_c"] for p in (inside, around) if p), key=abs, default=np.nan),
        "cells_outside_training_range": summary["cells_outside_training_range"],
    })
    return row


def run_all(bundle: dict, layers: dict, sites: gpd.GeoDataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tables = [], []
    for site in sites.itertuples():
        share = building_share(site.geometry, layers)
        for cover in CHANGES[site.kind]:
            edits = gpd.GeoDataFrame({"cover": [cover], "height_m": [np.nan]}, geometry=[site.geometry], crs=sites.crs)
            cells, summary = air_scenario.run(bundle, layers, edits, CITY, "night")
            rows.append(summary_row(site, cover, cells, summary, share))
            tables.append(cells.assign(site=site.site, cover=cover)[CELL_COLUMNS])
            log(f"{site.site} {site.name or site.number}, {cover}: {rows[-1]['change_c']:+.2f} °C inside, {len(cells)} cells")
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS), pd.concat(tables, ignore_index=True)


def stats(summary: pd.DataFrame, bundle_sha: str | None) -> dict:
    out = {"source": "OpenStreetMap contributors (ODbL), amenity=parking and leisure=park closed ways, through Overpass",
           "label": air_scenario.label("night"), "sites": int(summary["site"].nunique()), "scenarios": int(len(summary)),
           "min_ha": {"car_park": MIN_CAR_PARK_HA, "park": MIN_PARK_HA}, "air_model_bundle_sha256": bundle_sha, "kinds": {}}
    for kind, part in summary.groupby("kind"):
        sites = part.drop_duplicates("site")
        entry = {"sites": int(len(sites)), "area_ha": {"min": float(sites["area_ha"].min()), "max": float(sites["area_ha"].max()),
                                                       "total": float(sites["area_ha"].sum())}, "covers": {}}
        if kind == "car_park":
            entry["mostly_building"] = int((sites["building_share"] >= MOSTLY_BUILDING).sum())
        for cover, runs in part.groupby("cover"):
            change = runs["change_c"].dropna()
            entry["covers"][cover] = {
                "with_a_cell_inside": int(len(change)), "min_change_c": float(change.min()),
                "median_change_c": float(change.median()), "max_change_c": float(change.max()),
                "band_excludes_zero": int(((runs["high_c"] < 0) | (runs["low_c"] > 0)).sum()),
                "cells": int(runs["cells_changed"].sum()),
            }
        out["kinds"][kind] = entry
    return out


def write(sites: gpd.GeoDataFrame, summary: pd.DataFrame, cells: pd.DataFrame, out: Path, bundle_sha: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    degrees = {c: 4 for c in summary.columns if c.endswith("_c")}
    summary.round({"area_ha": 3, "building_share": 3, **degrees}).to_csv(out / "summary.csv", index=False)
    cells.round({"x": 1, "y": 1, "before_c": 4, "change_c": 4, "low_c": 4, "high_c": 4}).to_csv(out / "cells.csv", index=False)
    outlines = sites.drop(columns=["lon", "lat"]).to_crs("EPSG:4326")
    outlines["area_ha"] = outlines["area_ha"].round(3)
    outlines.to_file(out / "sites.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    exact = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:{eu.city_crs(CITY).replace(':', '::')}"}},
             "features": [{"type": "Feature", "properties": {"site": s}, "geometry": mapping(g)} for s, g in zip(sites["site"], sites.geometry)]}
    lists = lambda o: [lists(v) for v in o] if isinstance(o, (list, tuple)) else {k: lists(v) for k, v in o.items()} if isinstance(o, dict) else o
    (out / "outlines_utm32.geojson.gz").write_bytes(gzip.compress(json.dumps(lists(exact), separators=(",", ":")).encode(), 9, mtime=0))
    (out / "stats.json").write_text(json.dumps(stats(summary, bundle_sha), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    import hashlib
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--out", default=Path("results/air_what_if"), type=Path)
    parser.add_argument("--limit", type=int, help="only the first so many sites of each kind (for a trial)")
    parser.add_argument("--refresh", action="store_true", help="ask Overpass again instead of using the cached answer")
    args = parser.parse_args()
    bundle_path = args.cache / "air_model" / "bundle.joblib"
    bundle, layers = air_scenario.load_bundle(bundle_path.parent), air_scenario.city_layers(CITY, args.cache / "eu_layout")
    sites = sites_of(fetch_sites(args.cache, args.refresh), city_line())
    for kind, part in sites.groupby("kind"):
        print(f"{len(part)} sites of kind {kind}, {part['area_ha'].sum():.0f} ha together")
    if args.limit:
        sites = sites.groupby("kind").head(args.limit).reset_index(drop=True)
    started = time.time()
    summary, cells = run_all(bundle, layers, sites)
    write(sites, summary, cells, args.out, hashlib.sha256(bundle_path.read_bytes()).hexdigest())
    print(json.dumps(stats(summary, None), indent=2, ensure_ascii=False))
    print(f"{len(summary)} scenarios in {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
