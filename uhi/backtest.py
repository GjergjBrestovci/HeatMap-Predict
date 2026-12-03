"""Then and now: land Vienna built over between 2014 and 2022, what its surface did, and what the model says.

Usage (from the repository root, after the model step; on Actions the analysis step `backtest`):
    python -m uhi.backtest [--out results/backtest]

**Sites.** The city's land-use map (Realnutzungskartierung), put on the 30 m Landsat grid: land that is green
(farmland, forest or other green) in the editions of 2012 and 2014 and built (building land or traffic) in those of
2022 and 2024. Connected pixels (eight neighbours) form a site; sites of at least `MIN_SITE_HA` are kept. The
editions of 2016, 2018 and 2020 date each change: by the majority of a site's pixels, the last edition that still
shows it green and the first that shows it built.

**Observed.** Every Landsat 8/9 summer scene 2013-2026 with at least `MIN_CITY_CLEAR` of the city clear: the surface
temperature minus the mean of the clear city, as the model's target is defined; per scene the mean of a 90 m cell's
pixels, then per cell the median over the scenes of a window. Before: the summers from 2013 to the last edition that
shows the site green. After: from the first edition that shows it built, to 2026; the years in between, when it was
a building site, are left out. A site is the 90 m cells at least half inside it. The observed change is the mean
over those cells of after minus before. The land-use map can lag behind the ground: the city's aerial photo of a
site's last green year sometimes shows it built or bared already. So a second reading ends the before window
`BEFORE_LAG` summer earlier, with its own noise; and `data/backtest_photos.csv` holds a check by eye of every
measured site in the city's aerial photo of the end of its before window: green, a building site, or built. A
third reading keeps only the sites that photo shows green.

**Noise.** The same windows on land that did not change: the cells of the site, in the same arrangement, laid on
every place where all of them fall on land of the site's old kind that stayed so in every edition ("placebo sites").
The spread of their changes is what a site of that shape shows without being built on; `NOISE_Z` of it either side
is the noise band of the observed change.

**Predicted.** The surface model of `uhi.model`, through the scenario tool's own steps. After: today's layout at
10 m, as built. Before: today's layout with the site turned back into its 2014 cover (farmland as field, forest as
forest, other green as grass; height 0) at the typical greenness of that cover in Vienna today, the scenario tool's
own assumption; no 10 m map of 2014 exists. The model learnt from 2019-2026 temperatures of the city as it is now,
these sites included, so each cell is predicted by the one fold model that never saw it (out of fold). The five
models together, with their band, are reported as the map reports them; the four that did see a cell show how much
that matters (the leakage control). Two more readings: what a planner would have got in 2014 by asking the tool for
"built over" on the outline; and the prediction with every other piece of land built over within `NEARBY_M` turned
back as well, since the observation sees those too.

**Baselines.** The same average change for every site (the observed mean: the strongest form of that guess), and no
change at all. A model that does not beat them per site has no skill per site, however right its average is.

The reverse direction (sealed land made green) is left out: the land-use map shows too few dated cases (see
`stats.json`, `reverse`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

from . import core, data, history, layout, scenario
from . import features as ft
from . import model_stats as ms
from . import split_stats as st
from .what_if import DISTRICTS

EDITION_YEARS = (2012, 2014, 2016, 2018, 2020, 2022, 2024)
BEFORE, AFTER = (2012, 2014), (2022, 2024)  # green in both, built in both
FIRST_SUMMER, LAST_SUMMER = 2013, 2026
MIN_SITE_HA = 1.0
PIXEL_HA = 0.09  # a 30 m pixel
MIN_CELL_SHARE = 0.5  # a 90 m cell belongs to a site when at least half of its pixels do
MIN_CITY_CLEAR = 0.5  # more scenes before than the model's 0.8, and no more noise (see stats.json, scenes)
MIN_SCENES_BEFORE, MIN_SCENES_AFTER = 3, 5  # per cell, for its median
BEFORE_LAG = 1  # the second reading: the before window ends this many summers before the last green edition
PHOTOS = Path(__file__).resolve().parents[1] / "data" / "backtest_photos.csv"  # the check by eye (third reading)
PHOTO_SEEN = ("green", "building site", "built")
MAX_SCENE_CLOUD = 70.0
NOISE_Z = 1.96
MIN_PLACEBOS = 50
NEARBY_M = 500.0
MANY_CELLS = 3  # sites of at least this many cells are also scored apart


# ---------------------------------------------------------------------------- land use: sites and their timing


def green(groups: np.ndarray) -> np.ndarray:
    return np.isin(groups, st.GREEN_GROUPS)


def built(groups: np.ndarray) -> np.ndarray:
    return groups == st.BUILT


def built_over(editions: dict[int, np.ndarray], inside: np.ndarray) -> np.ndarray:
    """Pixels green in every edition of `BEFORE` and built in every edition of `AFTER`."""
    return (np.logical_and.reduce([green(editions[y]) for y in BEFORE])
            & np.logical_and.reduce([built(editions[y]) for y in AFTER]) & inside)


def greened(editions: dict[int, np.ndarray], inside: np.ndarray) -> np.ndarray:
    """The reverse: built in every edition of `BEFORE`, green in every edition of `AFTER`."""
    return (np.logical_and.reduce([built(editions[y]) for y in BEFORE])
            & np.logical_and.reduce([green(editions[y]) for y in AFTER]) & inside)


def stable(editions: dict[int, np.ndarray], groups: tuple[int, ...], inside: np.ndarray) -> np.ndarray:
    """Pixels in one of `groups` in every edition."""
    return np.logical_and.reduce([np.isin(editions[y], groups) for y in sorted(editions)]) & inside


def label_sites(mask: np.ndarray, min_ha: float = MIN_SITE_HA) -> list[np.ndarray]:
    """Connected parts of `mask` (eight neighbours) of at least `min_ha`, as full-size masks, in label order."""
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
    sites = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        own = np.zeros(mask.shape, bool)
        own[sl] = labels[sl] == k
        if own.sum() * PIXEL_HA >= min_ha:
            sites.append(own)
    return sites


def edition_state(values: np.ndarray) -> str:
    """"green" or "built" when at least half of the pixels are, else "other"."""
    if np.isin(values, st.GREEN_GROUPS).mean() >= 0.5:
        return "green"
    if (values == st.BUILT).mean() >= 0.5:
        return "built"
    return "other"


def timing(states: dict[int, str]) -> tuple[int, int]:
    """The last edition up to 2020 that shows the site green, and the first after it that shows it built.

    The before window ends with the first, the after window begins with the second; the years between are left out.
    """
    last_green = max([y for y, s in states.items() if s == "green" and y <= 2020] or [2014])
    first_built = min([y for y, s in states.items() if s == "built" and y > last_green] or [2022])
    return last_green, first_built


def before_summers(last_green: int, lag: int = 0) -> tuple[int, int]:
    """The first and last summer of the before window: from 2013 to the last green edition, `lag` summers fewer."""
    return FIRST_SUMMER, last_green - lag


def cells_of(site30: np.ndarray, min_share: float = MIN_CELL_SHARE) -> np.ndarray:
    """The 90 m cells at least `min_share` inside a site given at 30 m."""
    return ft.block_mean(site30.astype("float32")) >= min_share


def within(mask30: np.ndarray, metres: float, pixel_m: float = 30.0) -> np.ndarray:
    """Pixels whose centre lies within `metres` of a pixel of `mask30` (the mask itself included)."""
    reach = int(np.ceil(metres / pixel_m)) + 1
    rows, cols = np.nonzero(mask30)
    r0, r1 = max(rows.min() - reach, 0), min(rows.max() + reach + 1, mask30.shape[0])
    c0, c1 = max(cols.min() - reach, 0), min(cols.max() + reach + 1, mask30.shape[1])
    out = np.zeros(mask30.shape, bool)
    out[r0:r1, c0:c1] = ndimage.distance_transform_edt(~mask30[r0:r1, c0:c1]) * pixel_m <= metres
    return out


def kind_of(values: np.ndarray) -> int:
    """The site's old kind: the green group that holds most of its pixels."""
    counts = [(np.sum(values == g), g) for g in st.GREEN_GROUPS]
    return max(counts)[1]


def load_photos(path: Path = PHOTOS) -> pd.DataFrame | None:
    """The check by eye: per site the year of the city's aerial photo looked at (the end of its before window) and
    what it shows there: green, a building site, or built. None when the file is missing."""
    if not path.exists():
        return None
    photos = pd.read_csv(path, dtype={"site": str, "seen": str, "note": str}, keep_default_na=False)
    unknown = set(photos["seen"]) - set(PHOTO_SEEN)
    if unknown or photos["site"].duplicated().any():
        raise ValueError(f"{path.name}: verdicts must be one of {PHOTO_SEEN}, one per site (found {sorted(unknown)})")
    return photos


def with_photos(table: pd.DataFrame, photos: pd.DataFrame | None) -> pd.DataFrame:
    """The site table with the photo check's year and verdict (`photo_year`, `photo_seen`); a site the check does
    not name stays empty ("unchecked") and is in no reading of its own."""
    if photos is None or not len(table):
        return table
    named = photos[["site", "photo", "seen"]].rename(columns={"photo": "photo_year", "seen": "photo_seen"})
    return table.merge(named, on="site", how="left")


# ---------------------------------------------------------------------------- observed: scenes, windows, noise


def composite(stack: np.ndarray, years: np.ndarray, first: int, last: int, min_scenes: int) -> np.ndarray:
    """Per cell the median over the scenes of the summers `first`-`last`; NaN where fewer than `min_scenes`."""
    sub = stack[(years >= first) & (years <= last)]
    if not len(sub):
        return np.full(stack.shape[1:], np.nan, dtype="float32")
    with np.errstate(all="ignore"):
        med = np.nanmedian(sub, axis=0)
    return np.where(np.isfinite(sub).sum(axis=0) >= min_scenes, med, np.nan).astype("float32")


def placebo_spread(change: np.ndarray, ok: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[float, int]:
    """The spread (standard deviation) of the mean change of the cells (`rows`, `cols`), laid in the same arrangement
    on every place where all of them fall on `ok` cells; and how many places there are."""
    r0, c0 = rows.min(), cols.min()
    dr, dc = rows - r0, cols - c0
    h, w = change.shape[0] - dr.max(), change.shape[1] - dc.max()
    if h <= 0 or w <= 0:
        return float("nan"), 0
    valid = np.ones((h, w), bool)
    total = np.zeros((h, w), dtype="float64")
    good = ok & np.isfinite(change)
    for a, b in zip(dr, dc):
        valid &= good[a:a + h, b:b + w]
        total += np.where(good[a:a + h, b:b + w], change[a:a + h, b:b + w], 0.0)
    means = total[valid] / len(rows)
    return (float(np.std(means)) if len(means) >= 2 else float("nan")), int(len(means))


# ---------------------------------------------------------------------------- predicted: the 2014 cover, and scores


REVERT = (  # 2014 group -> (cover code at 10 m, key of the typical NDVI, canopy)
    (st.FARMLAND, ft.FIELD, "field"),
    (st.FOREST, ft.FOREST, "forest"),
    (st.GREEN_OTHER, ft.GRASS, "lawn"),
)


def typical_cover(layers: dict) -> dict:
    """The typical NDVI of field, forest and lawn in Vienna today, and the typical canopy of forest."""
    cover, canopy, ndvi = layers["cover"], layers["canopy"], layers["ndvi"]
    med = lambda m: float(np.nanmedian(ndvi[m & np.isfinite(ndvi)]))
    return {"field": med(cover == ft.FIELD), "forest": med(cover == ft.FOREST), "lawn": med((cover == ft.GRASS) & (canopy == 0)),
            "forest_canopy": float(np.median(canopy[cover == ft.FOREST]))}


def revert(layers: dict, mask10: np.ndarray, groups10: np.ndarray, typical: dict) -> dict:
    """A copy of today's layers with the pixels of `mask10` turned back into their 2014 group (`groups10`)."""
    out = {k: v.copy() for k, v in layers.items()}
    for group, code, key in REVERT:
        m = mask10 & (groups10 == group)
        out["cover"][m] = code
        out["canopy"][m] = typical["forest_canopy"] if group == st.FOREST else 0.0
        out["height"][m] = 0.0
        out["ndvi"][m] = typical[key]
    return out


def to_fine(mask30: np.ndarray, shape10: tuple[int, int]) -> np.ndarray:
    """A 30 m array on the 10 m grid (each pixel 3 x 3)."""
    return np.kron(mask30, np.ones((ft.FINE, ft.FINE), mask30.dtype))[: shape10[0], : shape10[1]]


def out_of_fold(pred: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """Per row the prediction of the model that never saw its fold (`pred`: models x rows; model k left out fold k)."""
    return pred[fold_of, np.arange(pred.shape[1])]


def seen_by(pred: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """Per row the mean of the models that did see its fold."""
    keep = np.ones(pred.shape, bool)
    keep[fold_of, np.arange(pred.shape[1])] = False
    return np.where(keep, pred, 0.0).sum(axis=0) / keep.sum(axis=0)


def scores(observed, predicted, low=None, high=None) -> dict:
    """Mean of both, mean error (predicted minus observed), mean absolute error, correlation; and how often the
    observation falls inside [`low`, `high`] when given."""
    o, p = np.asarray(observed, float), np.asarray(predicted, float)
    out = {"sites": int(len(o)), "observed_mean_c": float(o.mean()), "predicted_mean_c": float(p.mean()),
           "mean_error_c": float((p - o).mean()), "mae_c": float(np.abs(p - o).mean()),
           "r": float(np.corrcoef(o, p)[0, 1]) if len(o) > 2 else None}
    if low is not None:
        out["observed_inside_band"] = float(((o >= np.asarray(low)) & (o <= np.asarray(high))).mean())
    return out


def baselines(observed) -> dict:
    """The mean absolute error of two guesses that need no model: the same average change for every site (the observed
    mean itself, the strongest form of that guess) and no change at all."""
    o = np.asarray(observed, float)
    return {"same_average_everywhere_mae_c": float(np.abs(o - o.mean()).mean()), "no_change_mae_c": float(np.abs(o).mean())}


# ---------------------------------------------------------------------------- outlines and names


def outline(site30: np.ndarray, grid30: data.Grid):
    """The site's pixels as one (multi)polygon in `data.CRS`: the land-use map on the Landsat grid."""
    parts = [shape(g) for g, v in shapes(site30.astype("uint8"), mask=site30, transform=grid30.transform, connectivity=8) if v == 1]
    return unary_union(parts)


def majority_class(polygon, layer: gpd.GeoDataFrame) -> str:
    """The land-use class (third level) that covers most of `polygon` in an edition."""
    columns = history.edition_scheme(layer)
    hits = layer.iloc[list(layer.sindex.query(polygon, predicate="intersects"))]
    if not len(hits):
        return ""
    areas = hits.geometry.intersection(polygon).area
    return str(hits.assign(_a=areas).groupby(columns[2])["_a"].sum().idxmax())


def district_of(point, layer: gpd.GeoDataFrame) -> int | None:
    hits = layer.iloc[list(layer.sindex.query(point, predicate="within"))]
    return int(hits["BEZ"].iloc[0]) if len(hits) and "BEZ" in hits else None


# ---------------------------------------------------------------------------- the run


def load_scenes(cache: Path, grid30: data.Grid, reference: np.ndarray, passes: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Per usable scene the cell anomalies; the scene's summer; and a log of every overpass."""
    stack, summers, log = [], [], []
    for scene, its in sorted(passes.items(), key=lambda kv: kv[1][0].datetime):
        raw = data.load_landsat_pass(its, grid30, cache)
        clear = core.landsat_clear(raw["qa_pixel"])
        frac = float(clear[reference].mean())
        d = its[0].datetime
        used = frac >= MIN_CITY_CLEAR
        log.append({"scene": scene, "date": f"{d:%Y-%m-%d}", "year": d.year, "city_clear_frac": round(frac, 3), "used": used})
        if used:
            stack.append(ft.to_cells(ft.scene_anomaly(core.landsat_st_celsius(raw["lwir11"]), clear, reference)))
            summers.append(d.year)
    return np.stack(stack), np.array(summers), pd.DataFrame(log)


def run(cache: Path, out: Path, log=print) -> dict:
    started = time.time()
    grid30 = data.landsat_grid()
    names = dict(history.EDITIONS)
    layers_by_year = {y: data.wfs(names[y], cache) for y in EDITION_YEARS}
    editions = {y: history.rasterize_named(layer, history.edition_scheme(layer), grid30) for y, layer in layers_by_year.items()}
    city_geom = data.wfs("LANDESGRENZEOGD", cache).geometry.union_all()
    city = geometry_mask([city_geom], grid30.shape, grid30.transform, invert=True)
    items = data.landsat_items(cache, range(FIRST_SUMMER, LAST_SUMMER + 1), MAX_SCENE_CLOUD, False)
    data.fetch_landsat(items, grid30, cache)
    passes = data.landsat_passes(items)
    gap = data.landsat_gap_mask(passes, grid30, cache)
    stack, summers, scene_log = load_scenes(cache, grid30, city & ~gap, passes)
    log(f"{len(summers)} scenes with at least {MIN_CITY_CLEAR:.0%} of the city clear, {time.time() - started:.0f} s")

    converted = built_over(editions, city)
    stable_by_kind = {g: ft.block_mean(stable(editions, (g,), city).astype("float32")) == 1.0 for g in st.GREEN_GROUPS}
    stable_green = ft.block_mean(stable(editions, st.GREEN_GROUPS, city).astype("float32")) == 1.0
    stable_farmland = stable_by_kind[st.FARMLAND]
    sites = label_sites(converted)

    bundle, layers = scenario.load_bundle(cache)
    bundle_sha = hashlib.sha256((cache / "model" / "bundle.joblib").read_bytes()).hexdigest()
    folds = ms.block_folds(layout.cell_grid(grid30).shape)
    today = scenario.features_of(bundle, layers)  # after: the layout as built
    typical = typical_cover(layers)
    shape10 = layers["cover"].shape
    groups10 = to_fine(editions[2014], shape10)
    windows_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    cell_grid = layout.cell_grid(grid30)
    t = cell_grid.transform
    rows_out, cells_out, polygons = [], [], []
    for number, own in enumerate(sites, start=1):
        cells = cells_of(own)
        if not cells.any():
            continue
        states = {y: edition_state(editions[y][own]) for y in EDITION_YEARS}
        last_green, first_built = timing(states)
        for lag in (0, BEFORE_LAG):
            key = (last_green, first_built, lag)
            if key not in windows_cache:
                windows_cache[key] = (composite(stack, summers, *before_summers(last_green, lag), MIN_SCENES_BEFORE),
                                      composite(stack, summers, first_built, LAST_SUMMER, MIN_SCENES_AFTER))
        before_obs, after_obs = windows_cache[(last_green, first_built, 0)]
        change = after_obs - before_obs
        early_before, _ = windows_cache[(last_green, first_built, BEFORE_LAG)]
        early_change = after_obs - early_before
        measured = cells & np.isfinite(change)
        if not measured.any():
            continue
        r, c = np.nonzero(measured)
        idx = np.flatnonzero(measured.ravel())
        kind = kind_of(editions[2014][own])
        spread, placebos = placebo_spread(change, stable_by_kind[kind], r, c)
        reference = st.GROUP_NAMES[kind]
        if placebos < MIN_PLACEBOS:  # too little stable land of that kind: any land that stayed green
            spread, placebos = placebo_spread(change, stable_green, r, c)
            reference = "green"
        # the second reading: the cells of the site that it measures too, and its noise on the same land as the first
        early = early_change.ravel()[idx]
        early_ok = np.isfinite(early)
        early_spread, _ = placebo_spread(early_change, stable_by_kind[kind] if reference != "green" else stable_green,
                                         r[early_ok], c[early_ok]) if early_ok.any() else (float("nan"), 0)

        # predicted: today against the 2014 cover, per model
        own10 = to_fine(own, shape10)
        before_layers = revert(layers, own10, groups10, typical)
        p_after = ms.ensemble_predict(bundle["models"], today[idx])
        p_before = ms.ensemble_predict(bundle["models"], scenario.features_of(bundle, before_layers)[idx])
        planned = ft.apply_edit(before_layers, own10, "housing", bundle["ndvi_of"], None, bundle.get("housing") or None)
        p_planned = ms.ensemble_predict(bundle["models"], scenario.features_of(bundle, planned)[idx])
        near = within(own, NEARBY_M) & converted
        p_near_before = ms.ensemble_predict(bundle["models"], scenario.features_of(bundle, revert(layers, to_fine(near, shape10), groups10, typical))[idx])
        fold_of = folds.ravel()[idx].astype(int)
        change_oof = out_of_fold(p_after, fold_of) - out_of_fold(p_before, fold_of)
        change_seen = seen_by(p_after, fold_of) - seen_by(p_before, fold_of)
        change_all, low_all, high_all = ms.change_band(p_before, p_after, bundle["held_out_mae"])
        planned_oof = out_of_fold(p_planned, fold_of) - out_of_fold(p_before, fold_of)
        planned_all, planned_low, planned_high = ms.change_band(p_before, p_planned, bundle["held_out_mae"])
        near_oof = out_of_fold(p_after, fold_of) - out_of_fold(p_near_before, fold_of)

        observed = change.ravel()[idx]
        geom = outline(own, grid30)
        centre = gpd.GeoSeries([geom.representative_point()], crs=data.CRS).to_crs("EPSG:4326").iloc[0]
        district = district_of(geom.representative_point(), layers_by_year[2024])
        site = f"site-{number}"
        polygons.append({"site": site, "geometry": geom})
        stable_far = stable_farmland & np.isfinite(change)
        rows_out.append({
            "site": site, "district": district, "district_name": DISTRICTS.get(district, ""),
            "ha": float(own.sum() * PIXEL_HA), "cells": int(len(idx)), "lon": round(centre.x, 5), "lat": round(centre.y, 5),
            "class_2014": majority_class(geom, layers_by_year[2014]), "class_2024": majority_class(geom, layers_by_year[2024]),
            "kind_2014": st.GROUP_NAMES[kind],
            "last_green_edition": last_green, "first_built_edition": first_built,
            "before_summers": f"{FIRST_SUMMER}-{last_green}", "after_summers": f"{first_built}-{LAST_SUMMER}",
            "scenes_before": int(((summers >= FIRST_SUMMER) & (summers <= last_green)).sum()),
            "scenes_after": int(((summers >= first_built) & (summers <= LAST_SUMMER)).sum()),
            "before_c": float(before_obs.ravel()[idx].mean()), "after_c": float(after_obs.ravel()[idx].mean()),
            "observed_change_c": float(observed.mean()),
            "early_before_summers": "{}-{}".format(*before_summers(last_green, BEFORE_LAG)),
            "early_scenes_before": int(((summers >= FIRST_SUMMER) & (summers <= last_green - BEFORE_LAG)).sum()),
            "early_cells": int(early_ok.sum()),
            "early_observed_change_c": float(early[early_ok].mean()) if early_ok.any() else float("nan"),
            "early_predicted_change_c": float(change_oof[early_ok].mean()) if early_ok.any() else float("nan"),
            "early_noise_sd_c": early_spread,
            "noise_sd_c": spread, "noise_low_c": float(observed.mean() - NOISE_Z * spread),
            "noise_high_c": float(observed.mean() + NOISE_Z * spread), "placebo_sites": placebos, "noise_reference": reference,
            "stable_farmland_change_c": float(np.median(change[stable_far])),
            "observed_vs_stable_farmland_c": float(observed.mean() - np.median(change[stable_far])),
            "predicted_change_c": float(change_oof.mean()),
            "predicted_seen_c": float(change_seen.mean()),
            "predicted_five_c": float(change_all.mean()), "predicted_low_c": float(low_all.mean()), "predicted_high_c": float(high_all.mean()),
            "planned_change_c": float(planned_oof.mean()), "planned_five_c": float(planned_all.mean()),
            "planned_low_c": float(planned_low.mean()), "planned_high_c": float(planned_high.mean()),
            "predicted_with_nearby_c": float(near_oof.mean()),
            "other_built_over_nearby_ha": float((near & ~own).sum() * PIXEL_HA),
        })
        for k, (i, rr, cc) in enumerate(zip(idx, r, c)):
            cells_out.append({"site": site, "row": int(rr), "col": int(cc), "x": t.c + (cc + 0.5) * t.a, "y": t.f + (rr + 0.5) * t.e,
                              "fold": int(fold_of[k]), "before_c": float(before_obs.ravel()[i]), "after_c": float(after_obs.ravel()[i]),
                              "observed_change_c": float(observed[k]), "predicted_change_c": float(change_oof[k]),
                              "predicted_five_c": float(change_all[k]), "predicted_low_c": float(low_all[k]),
                              "predicted_high_c": float(high_all[k])})
        log(f"{site}: {rows_out[-1]['ha']:.1f} ha, {len(idx)} cells, observed {observed.mean():+.2f} °C "
            f"(noise ±{NOISE_Z * spread:.2f}), predicted {change_oof.mean():+.2f} °C, {time.time() - started:.0f} s")

    table = with_photos(pd.DataFrame(rows_out), load_photos())
    cells_table = pd.DataFrame(cells_out)
    outlines = gpd.GeoDataFrame(polygons, geometry="geometry", crs=data.CRS) if polygons else gpd.GeoDataFrame(geometry=[], crs=data.CRS)

    # noise on land that did not change, in the common windows 2013-2015 and 2022-2026
    common = composite(stack, summers, 2022, 2026, MIN_SCENES_AFTER) - composite(stack, summers, FIRST_SUMMER, 2015, MIN_SCENES_BEFORE)
    noise = {}
    for name, m in (("farmland", stable_farmland), ("green", stable_green),
                    ("built", ft.block_mean(stable(editions, (st.BUILT,), city).astype("float32")) == 1.0)):
        ok = m & np.isfinite(common)
        noise[name] = {"cells": int(ok.sum()), "median_c": float(np.median(common[ok])), "sd_c": float(np.std(common[ok]))}

    reverse_mask = greened(editions, city)
    reverse_sites = label_sites(reverse_mask)
    stats = {
        "label": "surface, late morning, clear summer days; change of the anomaly against the city mean",
        "land_use": {"source": "Stadt Wien, Realnutzungskartierung (WFS), editions " + ", ".join(map(str, EDITION_YEARS)),
                     "built_over_ha": float(converted.sum() * PIXEL_HA), "sites_min_ha": MIN_SITE_HA,
                     "sites_at_least_min_ha": int(len(sites)), "sites_measured": int(len(table))},
        "reverse": {"greened_ha": float(reverse_mask.sum() * PIXEL_HA), "sites_at_least_min_ha": int(len(reverse_sites)),
                    "left_out": "too few dated cases: the land-use map shows little sealed land turned green, and not the large "
                                "new parks, which it files under street space or housing blocks"},
        "scenes": {"min_city_clear": MIN_CITY_CLEAR, "used": int(len(summers)),
                   "per_summer": {int(y): int((summers == y).sum()) for y in np.unique(summers)},
                   # the model's own rule asks for 80 % of the city clear: that leaves fewer scenes before
                   "by_rule": {f"{rule:.0%} of the city clear": {
                       f"{a}-{b}": int(((scene_log["year"] >= a) & (scene_log["year"] <= b) & (scene_log["city_clear_frac"] >= rule)).sum())
                       for a, b in ((2013, 2015), (2013, 2016), (2022, 2026))} for rule in (0.8, MIN_CITY_CLEAR)}},
        "noise_2013_2015_against_2022_2026": noise,
        "typical_cover": typical, "model_bundle_sha256": bundle_sha, "held_out_mae_c": float(bundle["held_out_mae"]),
    }
    if "photo_seen" in table:
        seen = table["photo_seen"].fillna("unchecked")
        stats["photo_check"] = {"file": "data/backtest_photos.csv", "seen": {k: int((seen == k).sum()) for k in (*PHOTO_SEEN, "unchecked")}}
    if len(table):
        for label, part in (("all", table), (f"at_least_{MANY_CELLS}_cells", table[table["cells"] >= MANY_CELLS])):
            if not len(part):
                continue
            obs = part["observed_change_c"]
            stats[label] = {
                "model_out_of_fold": scores(obs, part["predicted_change_c"]),
                "model_five_with_band": scores(obs, part["predicted_five_c"], part["predicted_low_c"], part["predicted_high_c"]),
                "model_seen_by_four": scores(obs, part["predicted_seen_c"]),
                "planner_out_of_fold": scores(obs, part["planned_change_c"]),
                "planner_five_with_band": scores(obs, part["planned_five_c"], part["planned_low_c"], part["planned_high_c"]),
                "model_with_nearby_out_of_fold": scores(obs, part["predicted_with_nearby_c"]),
                "against_stable_farmland_out_of_fold": scores(part["observed_vs_stable_farmland_c"], part["predicted_change_c"]),
                "baselines": baselines(obs),
                "noise_sd_median_c": float(part["noise_sd_c"].median()),
                "prediction_inside_noise_band": float(((part["predicted_change_c"] >= part["noise_low_c"])
                                                       & (part["predicted_change_c"] <= part["noise_high_c"])).mean()),
            }
            stats[label].update(photo_reading(part))
            early = part[np.isfinite(part["early_observed_change_c"])]
            if len(early) > 2:  # the second reading, on the cells it measures
                stats[label]["before_a_summer_earlier"] = {
                    "model_out_of_fold": scores(early["early_observed_change_c"], early["early_predicted_change_c"]),
                    "baselines": baselines(early["early_observed_change_c"]),
                    "noise_sd_median_c": float(early["early_noise_sd_c"].median()),
                }
    write(table, cells_table, outlines, stats, scene_log, out)
    log(f"{len(table)} sites in {(time.time() - started) / 60:.1f} minutes")
    return stats


def photo_reading(part: pd.DataFrame) -> dict:
    """The third reading: only the sites that the photo of the end of their before window shows green."""
    if "photo_seen" not in part:
        return {}
    green = part[part["photo_seen"] == "green"]
    if len(green) < 3:
        return {}
    return {"green_in_the_photo": {"model_out_of_fold": scores(green["observed_change_c"], green["predicted_change_c"]),
                                   "baselines": baselines(green["observed_change_c"]),
                                   "noise_sd_median_c": float(green["noise_sd_c"].median())}}


def write(table: pd.DataFrame, cells: pd.DataFrame, outlines: gpd.GeoDataFrame, stats: dict, scene_log: pd.DataFrame,
          out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    degrees = {c: 4 for c in table.columns if c.endswith("_c")}
    table.round({"ha": 2, **degrees}).to_csv(out / "sites.csv", index=False)
    cells.round({"x": 1, "y": 1, **{c: 4 for c in cells.columns if c.endswith("_c")}}).to_csv(out / "cells.csv", index=False)
    scene_log.to_csv(out / "scenes.csv", index=False)
    if len(outlines):
        lonlat = outlines.merge(table[["site", "ha"]], on="site").to_crs("EPSG:4326")
        lonlat["ha"] = lonlat["ha"].round(2)
        lonlat.to_file(out / "sites.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    (out / "stats.json").write_text(json.dumps(_rounded(stats), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if len(table):
        from .backtest_plots import scatter
        scatter(table, stats, out / "predicted_against_observed.png")


def _rounded(obj, digits=4):
    if isinstance(obj, dict):
        return {str(k): _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v, digits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), digits)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--out", default=Path("results/backtest"), type=Path)
    args = parser.parse_args()
    stats = run(args.cache, args.out)
    print(json.dumps(_rounded({k: v for k, v in stats.items() if k in ("all", f"at_least_{MANY_CELLS}_cells", "land_use", "reverse")}),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
