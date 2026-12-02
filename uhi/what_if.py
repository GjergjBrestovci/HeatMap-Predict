"""What if? Every large car park of Vienna as a park, and every park of the study built over.

Usage (from the repository root, after the model step has run):
    python -m uhi.what_if [--out results/what_if]

Two kinds of sites, each with two changes, each change a scenario of its own:

- **Car parks:** the polygons of at least 1 ha in the class "Parkplätze u. Parkhäuser"
  of the city's 2022 land-use map (Realnutzungskartierung), the map the example
  scenario "the largest car park" was chosen from. Each becomes a park with trees
  (`trees`) and a lawn (`lawn`).
- **Parks:** the parks of the multi-scene study (`results/multi_scene/site_summary.csv`),
  with the outlines that study used. Each is built over the way Vienna has built on
  green land since 2014 (`housing`) and becomes a car park (`car_park`).

Every change goes through `uhi.scenario.run`, exactly as a GeoJSON file given to
`python -m uhi.scenario` would: the covers are the scenario tool's, and the numbers
mean what the example scenarios mean. They are the predicted change of the
late-morning summer surface temperature per 90 m cell, with a band; not air
temperature.

The land-use map has no names or addresses. A car park is called by its district and
its rank by size among the car parks of that district ("Parkplatz Simmering 1" is the
largest in Simmering); its `id` is the object number in the land-use map. A park keeps
its name; its `id` is its place among the parks in `site_summary.csv`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import data, layout, scenario
from . import features as ft

LANDUSE = "REALNUT2022OGD"
CAR_PARK = "Parkplätze u. Parkhäuser"  # NUTZUNG_LEVEL3; multi-storey car parks are in this class too
MIN_HA = 1.0
CHANGES = {"car_park": ("trees", "lawn"), "park": ("housing", "car_park")}  # kind of site -> the covers it gets
MOSTLY_BUILDING = 0.4  # share of a car park under a roof from which it counts as a multi-storey one
DISTRICTS = {
    1: "Innere Stadt", 2: "Leopoldstadt", 3: "Landstraße", 4: "Wieden", 5: "Margareten", 6: "Mariahilf",
    7: "Neubau", 8: "Josefstadt", 9: "Alsergrund", 10: "Favoriten", 11: "Simmering", 12: "Meidling",
    13: "Hietzing", 14: "Penzing", 15: "Rudolfsheim-Fünfhaus", 16: "Ottakring", 17: "Hernals", 18: "Währing",
    19: "Döbling", 20: "Brigittenau", 21: "Floridsdorf", 22: "Donaustadt", 23: "Liesing",
}
SITE_COLUMNS = ["site", "kind", "id", "name", "district", "number", "area_ha", "lon", "lat"]
SUMMARY_COLUMNS = SITE_COLUMNS + [
    "building_share", "cover", "cells_changed", "inside_cells", "before_c", "change_c", "low_c", "high_c",
    "around_cells", "around_change_c", "around_low_c", "around_high_c", "strongest_change_c",
    "cells_outside_training_range",
]
CELL_COLUMNS = ["site", "cover", "row", "col", "x", "y", "before_c", "change_c", "low_c", "high_c", "inside",
                "features_outside_training"]


def _finish(sites: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    sites["site"] = sites["kind"] + "-" + sites["id"].astype(str)
    centre = sites.geometry.representative_point().to_crs("EPSG:4326")
    sites["lon"], sites["lat"] = centre.x.round(5), centre.y.round(5)
    return sites[SITE_COLUMNS + ["geometry"]].reset_index(drop=True)


def car_parks(landuse: gpd.GeoDataFrame, min_ha: float = MIN_HA) -> gpd.GeoDataFrame:
    """The car parks of at least `min_ha`, the largest first, each with an id and a name.

    `landuse` is the land-use map in `data.CRS` with the columns OBJECTID, BEZ and
    NUTZUNG_LEVEL3.
    """
    parks = landuse[landuse["NUTZUNG_LEVEL3"] == CAR_PARK].copy()
    parks["area_ha"] = parks.area / 1e4
    parks = parks[parks["area_ha"] >= min_ha].sort_values(["area_ha", "OBJECTID"], ascending=[False, True])
    parks["kind"] = "car_park"
    parks["id"] = parks["OBJECTID"].astype(int)
    parks["district"] = parks["BEZ"].astype(int)
    parks["number"] = parks.groupby("district").cumcount() + 1  # by size within the district
    parks["name"] = "Parkplatz " + parks["district"].map(DISTRICTS) + " " + parks["number"].astype(str)
    return _finish(parks)


def parks(outlines: gpd.GeoDataFrame, summary: pd.DataFrame) -> gpd.GeoDataFrame:
    """The parks of the multi-scene study, in the order of its table, with the outlines it used.

    `outlines` is `data.park_sites(cache)`, `summary` is `site_summary.csv`. A park of the
    table without its outline, or with another area, stops the run: the outlines would
    not be the analysed ones.
    """
    table = summary[summary["kind"] == "park"].reset_index(drop=True)
    by_name = outlines.set_index("site")
    missing = sorted(set(table["site"]) - set(by_name.index))
    if missing:
        raise SystemExit(f"No outline for {len(missing)} parks of the study, e.g. {missing[:3]}")
    geoms = by_name.geometry.loc[table["site"]]
    area_ha = geoms.area.to_numpy() / 1e4
    off = np.abs(area_ha - table["area_ha"].to_numpy()) > 0.01 + 0.001 * area_ha
    if off.any():
        raise SystemExit(f"Outline and analysed area differ for {table['site'][off].tolist()[:3]}")
    out = gpd.GeoDataFrame({
        "kind": "park", "id": np.arange(1, len(table) + 1), "name": table["site"].to_numpy(),
        "district": pd.array([pd.NA] * len(table), dtype="Int64"), "number": pd.array([pd.NA] * len(table), dtype="Int64"),
        "area_ha": area_ha,
    }, geometry=list(geoms), crs=outlines.crs)
    return _finish(out)


def building_share(geometry, cover10: np.ndarray, grid10: data.Grid) -> float:
    """Share of the polygon that is a building in the model's map: high for a multi-storey car park."""
    mask = layout.polygon_mask(geometry, grid10)
    return float((cover10[mask] == ft.BUILDING).mean()) if mask.any() else float("nan")


def summary_row(site, cover: str, cells: pd.DataFrame, summary: dict, share: float) -> dict:
    """One line of the table: the site, its new cover, and what the scenario tool said."""
    inside, around = summary.get("inside") or {}, summary.get("around") or {}
    own = cells[cells["inside"].astype(bool)] if len(cells) else cells
    row = {c: getattr(site, c) for c in SITE_COLUMNS}
    row.update({
        "area_ha": summary["area_ha"], "building_share": share, "cover": cover,
        "cells_changed": summary["cells_changed"],
        "inside_cells": inside.get("cells", 0),
        "before_c": float(own["before_c"].mean()) if len(own) else np.nan,  # today, against the city average
        "change_c": inside.get("mean_change_c", np.nan),
        "low_c": inside.get("mean_low_c", np.nan), "high_c": inside.get("mean_high_c", np.nan),
        "around_cells": around.get("cells", 0),
        "around_change_c": around.get("mean_change_c", np.nan),
        "around_low_c": around.get("mean_low_c", np.nan), "around_high_c": around.get("mean_high_c", np.nan),
        "strongest_change_c": max((p["strongest_change_c"] for p in (inside, around) if p), key=abs, default=np.nan),
        "cells_outside_training_range": summary["cells_outside_training_range"],
    })
    return row


def run_all(bundle: dict, layers: dict, sites: gpd.GeoDataFrame, grid30: data.Grid, changes=CHANGES,
            log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every site with every cover of its kind, each as a scenario of its own. Returns the table and all cells."""
    grid10 = layout.fine_grid(grid30)
    before = scenario.features_of(bundle, layers)  # the city as it is: the same for every scenario
    rows, tables = [], []
    for site in sites.itertuples():
        share = building_share(site.geometry, layers["cover"], grid10)
        for cover in changes[site.kind]:
            started = time.time()
            edits = gpd.GeoDataFrame({"cover": [cover], "height_m": [np.nan]}, geometry=[site.geometry], crs=data.CRS)
            cells, summary = scenario.run(bundle, layers, edits, grid30, before)
            rows.append(summary_row(site, cover, cells, summary, share))
            tables.append(cells.assign(site=site.site, cover=cover)[CELL_COLUMNS])
            log(f"{site.site} {site.name}, {cover}: {rows[-1]['change_c']:+.2f} °C inside, "
                f"{len(cells)} cells, {time.time() - started:.0f} s")
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS), pd.concat(tables, ignore_index=True)


def stats(summary: pd.DataFrame) -> dict:
    """The run in a few numbers: how many sites, and per kind and cover the smallest, middle and largest change."""
    out = {"car_park_source": f"Stadt Wien, Realnutzungskartierung 2022 ({LANDUSE}), class '{CAR_PARK}', at least {MIN_HA:g} ha",
           "park_source": "the parks of results/multi_scene/site_summary.csv, outlines from Stadt Wien, OEFFGRUENFLOGD",
           "sites": int(summary["site"].nunique()), "scenarios": int(len(summary)), "kinds": {}}
    for kind, part in summary.groupby("kind"):
        sites = part.drop_duplicates("site")
        entry = {"sites": int(len(sites)), "area_ha": {"min": float(sites["area_ha"].min()), "max": float(sites["area_ha"].max()),
                                                       "total": float(sites["area_ha"].sum())}, "covers": {}}
        if kind == "car_park":
            entry["mostly_building"] = int((sites["building_share"] >= MOSTLY_BUILDING).sum())
        for cover, runs in part.groupby("cover"):
            change = runs["change_c"].dropna()
            entry["covers"][cover] = {
                "with_a_cell_inside": int(len(change)), "without_a_cell_inside": int(runs["change_c"].isna().sum()),
                "min_change_c": float(change.min()), "median_change_c": float(change.median()),
                "max_change_c": float(change.max()),
                "band_excludes_zero": int(((runs["high_c"] < 0) | (runs["low_c"] > 0)).sum()),
                "cells": int(runs["cells_changed"].sum()),
            }
        out["kinds"][kind] = entry
    return out


def write(sites: gpd.GeoDataFrame, summary: pd.DataFrame, cells: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    degrees = {c: 4 for c in summary.columns if c.endswith("_c")}
    summary.round({"area_ha": 3, "building_share": 3, **degrees}).to_csv(out / "summary.csv", index=False)
    cells.round({"x": 1, "y": 1, "before_c": 4, "change_c": 4, "low_c": 4, "high_c": 4}).to_csv(out / "cells.csv", index=False)
    outlines = sites.drop(columns=["lon", "lat"]).to_crs("EPSG:4326")
    outlines["area_ha"] = outlines["area_ha"].round(3)
    outlines.to_file(out / "sites.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    (out / "stats.json").write_text(json.dumps(stats(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--results", default=Path("results"), type=Path)
    parser.add_argument("--out", default=Path("results/what_if"), type=Path)
    parser.add_argument("--limit", type=int, help="only the first so many sites of each kind (for a trial)")
    args = parser.parse_args()
    bundle, layers = scenario.load_bundle(args.cache)
    grid30 = scenario.bundle_grid(bundle)
    kinds = [car_parks(data.wfs(LANDUSE, args.cache)),
             parks(data.park_sites(args.cache), pd.read_csv(args.results / "multi_scene" / "site_summary.csv"))]
    for kind in kinds:
        print(f"{len(kind)} sites of kind {kind['kind'].iloc[0]}, {kind['area_ha'].sum():.0f} ha together")
    if args.limit:
        kinds = [kind.head(args.limit) for kind in kinds]
    sites = gpd.GeoDataFrame(pd.concat(kinds, ignore_index=True), crs=data.CRS)
    started = time.time()
    summary, cells = run_all(bundle, layers, sites, grid30)
    write(sites, summary, cells, args.out)
    print(json.dumps(stats(summary), indent=2, ensure_ascii=False))
    print(f"{len(summary)} scenarios in {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
