"""Fitting and checking the night-time air-temperature model: plain arrays, no network.

The training points are street stations (about 90 in Zurich), so everything here is
built for small samples: spatial blocks with a buffer for cross-validation, repeated
over several random block-to-fold assignments, and a small feature set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import eu_layout as eu

N_FOLDS = 5
N_REPEATS = 20
BLOCK_M = 1500.0  # spatial blocks of 1.5 km
BUFFER_M = 500.0  # training stations this close to a test station are left out (widest feature)
SEED = 0
LOW_STATION_MAX_M = 300.0  # Vienna: the reference is the mean of the stations below this altitude

SEALED_PARTS = ("building", "road", "rail", "parking", "paved", "builtup")
ELEVATION_FEATURE = "elevation_above_ref"  # terrain height minus the mean of the city's stations
# The first candidate set for ~90 training points: greenness, sealing, buildings, trees, height
# and water around the station, and where it sits in the terrain. No coordinates, no absolute
# elevation (Vienna lies 200-400 m lower than Zurich; the target is relative to each network).
FULL_FEATURES = [
    "ndvi_150m", "ndvi_500m",
    "sealed_150m", "sealed_500m",
    "building_150m", "building_500m",
    "trees_150m", "trees_500m",
    "height_150m",
    "water_500m",
    "elevation_rel_1km",
    ELEVATION_FEATURE,
]
# The model's set: the same without building share and height. In Vienna's centre the city map
# shows far more building area than OSM ways do (and so more GHSL height), while the sealed share
# agrees (see `vector_source_check` in air_model); without these features the Zurich
# cross-validation scores the same.
SOURCE_SENSITIVE = ("building_150m", "building_500m", "height_150m")
MODEL_FEATURES = [f for f in FULL_FEATURES if f not in SOURCE_SENSITIVE]
MODEL_KINDS = ("zero", "elevation", "ridge", "forest")


# ---------------------------------------------------------------------- features


def derive(features: dict[str, np.ndarray], elevation_ref: float) -> dict[str, np.ndarray]:
    """The eu_layout features plus the derived ones: sealed share at each scale, elevation above the reference."""
    out = dict(features)
    for suffix in ("", "_150m", "_500m"):
        out[f"sealed{suffix}"] = sum(np.asarray(features[f"{p}{suffix}"], dtype="float32") for p in SEALED_PARTS)
    out[ELEVATION_FEATURE] = (np.asarray(features["elevation"], dtype="float32") - elevation_ref).astype("float32")
    return out


def rows_to_dict(rows: np.ndarray) -> dict[str, np.ndarray]:
    """Rows from `eu_layout.sample_at_points` as a dict of columns."""
    return {name: rows[:, j] for j, name in enumerate(eu.FEATURE_NAMES)}


def model_matrix(rows: np.ndarray, elevation_ref: float, names=MODEL_FEATURES) -> np.ndarray:
    """Sampled feature rows (points x `eu_layout.FEATURE_NAMES`) as the model's matrix."""
    d = derive(rows_to_dict(rows), elevation_ref)
    return np.column_stack([d[n] for n in names]).astype("float32")


def map_matrix(features: dict[str, np.ndarray], elevation_ref: float, names=MODEL_FEATURES) -> np.ndarray:
    """Feature maps as one row per 30 m cell (row-major)."""
    d = derive(features, elevation_ref)
    return np.column_stack([np.asarray(d[n]).ravel() for n in names]).astype("float32")


# ---------------------------------------------------------------------- models


def make_model(kind: str, names=MODEL_FEATURES):
    if kind == "zero":
        return DummyRegressor(strategy="constant", constant=0.0)
    if kind == "elevation":
        pick = ColumnTransformer([("elev", "passthrough", [list(names).index(ELEVATION_FEATURE)])], remainder="drop")
        return make_pipeline(pick, SimpleImputer(strategy="median"), LinearRegression())
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeCV(alphas=np.logspace(-2, 3, 26)))
    if kind == "forest":
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1))
    raise ValueError(kind)


# ---------------------------------------------------------------------- folds


def block_ids(x: np.ndarray, y: np.ndarray, block_m: float = BLOCK_M) -> np.ndarray:
    """Id of the square block of `block_m` that holds each station (metric coordinates)."""
    col = np.floor(np.asarray(x) / block_m).astype(np.int64)
    row = np.floor(np.asarray(y) / block_m).astype(np.int64)
    return row * 1_000_003 + col


def spatial_folds(x, y, block_m: float = BLOCK_M, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold per station: whole blocks are assigned to folds at random (balanced by block count)."""
    blocks = block_ids(x, y, block_m)
    uniq, inverse = np.unique(blocks, return_inverse=True)
    assignment = np.random.default_rng(seed).permutation(len(uniq)) % n_folds
    return assignment[inverse].astype("int16")


def buffered_train(x, y, test: np.ndarray, buffer_m: float = BUFFER_M) -> np.ndarray:
    """Training stations: not in the test set and farther than `buffer_m` from every test station."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not test.any():
        return ~test
    d = np.hypot(x[:, None] - x[test][None, :], y[:, None] - y[test][None, :]).min(axis=1)
    return ~test & (d > buffer_m)


def cross_validate(X, target, x, y, kind: str, names=MODEL_FEATURES, n_repeats: int = N_REPEATS,
                   block_m: float = BLOCK_M, buffer_m: float = BUFFER_M, n_folds: int = N_FOLDS) -> dict:
    """Repeated spatial block CV.

    Returns `oof` (repeats x stations, each station predicted by a model that saw neither it
    nor any station within `buffer_m`), `models` (the fold models of the first repeat, used
    for the spread of scenario changes) and `train_sizes`.
    """
    oof = np.full((n_repeats, len(target)), np.nan)
    models, sizes = [], []
    for r in range(n_repeats):
        fold = spatial_folds(x, y, block_m, n_folds, seed=SEED + r)
        for k in range(n_folds):
            test = fold == k
            if not test.any():
                continue
            train = buffered_train(x, y, test, buffer_m)
            model = make_model(kind, names).fit(X[train], target[train])
            oof[r, test] = model.predict(X[test])
            sizes.append(int(train.sum()))
            if r == 0:
                models.append(model)
    return {"oof": oof, "models": models, "train_sizes": sizes}


# ---------------------------------------------------------------------- scores


def scores(obs, pred) -> dict:
    """R², MAE, RMSE, correlation and the slope of predicted on observed."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    keep = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[keep], pred[keep]
    out = {"n": int(len(obs))}
    if len(obs) < 3:
        return {**out, "r2": np.nan, "mae": np.nan, "rmse": np.nan, "r": np.nan, "slope_pred_per_obs": np.nan}
    resid = obs - pred
    flat = np.std(pred) < 1e-12
    out.update({
        "r2": float(1 - (resid**2).sum() / ((obs - obs.mean()) ** 2).sum()),
        "mae": float(np.abs(resid).mean()),
        "rmse": float(np.sqrt((resid**2).mean())),
        "r": np.nan if flat else float(np.corrcoef(obs, pred)[0, 1]),
        "slope_pred_per_obs": float(np.polyfit(obs, pred, 1)[0]),
        "spread_obs_c": float(obs.std()),
        "spread_pred_c": float(pred.std()),
    })
    return out


def repeated_scores(target, oof: np.ndarray) -> dict:
    """Scores per repeat, summarised as mean and standard deviation; plus the score of the mean prediction."""
    per = pd.DataFrame([scores(target, row) for row in oof])
    out = {"repeats": int(len(per))}
    for col in ("r2", "mae", "rmse", "r", "slope_pred_per_obs"):
        out[col] = float(per[col].mean())
        out[f"{col}_sd"] = float(per[col].std(ddof=0))
    out["n"] = int(per["n"].iloc[0])
    return out


def transfer_scores(obs, pred) -> dict:
    """Scores in a city the model was not trained in; predictions re-centred on their own network mean."""
    pred = np.asarray(pred, float)
    return scores(obs, pred - np.nanmean(pred))


def low_station_reference(altitude) -> np.ndarray:
    return np.asarray(altitude, float) < LOW_STATION_MAX_M


def deviation_from_reference(values, reference: np.ndarray) -> np.ndarray:
    """Values minus their mean over the reference stations (as in the Vienna station analysis)."""
    values = np.asarray(values, float)
    return values - values[reference].mean()


def vienna_check_scores(obs, pred, altitude) -> dict:
    """Predictions as deviation from the low-station mean, scored on the low stations only."""
    ref = low_station_reference(altitude)
    dev = deviation_from_reference(pred, ref)
    o, p = np.asarray(obs, float)[ref], dev[ref]
    s = scores(o, p)
    s["spearman"] = float(sps.spearmanr(o, p).statistic) if len(o) >= 3 else np.nan
    return s


# ---------------------------------------------------------------------- importance


def held_out_importance(X, target, x, y, kind: str, names=MODEL_FEATURES, n_repeats: int = 5,
                        block_m: float = BLOCK_M, buffer_m: float = BUFFER_M) -> pd.DataFrame:
    """Permutation importance on the held-out stations of each fold, averaged over folds and repeats."""
    total, count = np.zeros(len(names)), 0
    for r in range(n_repeats):
        fold = spatial_folds(x, y, block_m, N_FOLDS, seed=SEED + r)
        for k in range(N_FOLDS):
            test = fold == k
            if test.sum() < 3:
                continue
            train = buffered_train(x, y, test, buffer_m)
            model = make_model(kind, names).fit(X[train], target[train])
            res = permutation_importance(model, X[test], target[test], n_repeats=5, random_state=SEED,
                                         scoring="neg_mean_absolute_error")
            total += res.importances_mean
            count += 1
    out = pd.DataFrame({"feature": list(names), "mae_increase_c": total / max(count, 1)})
    return out.sort_values("mae_increase_c", ascending=False).reset_index(drop=True)


def ridge_coefficients(model, names=MODEL_FEATURES) -> pd.Series:
    """Standardised ridge coefficients (°C per standard deviation of the feature)."""
    return pd.Series(model[-1].coef_, index=list(names))


# ---------------------------------------------------------------------- scenario band


def band_error(in_city_mae: float, cross_city_mae: float) -> float:
    """The error added to every change: the larger of the in-city and the cross-city error."""
    return float(max(in_city_mae, cross_city_mae))


def change_band(full_change: np.ndarray, fold_changes: np.ndarray, error_c: float) -> tuple:
    """Change from the full model with a band: 1.96 sd of the fold models' changes combined with `error_c`.

    `error_c` is a whole-anomaly error, not an error of a change, so the band is
    deliberately wide; it is not a confidence interval.
    """
    full_change = np.asarray(full_change, float)
    spread = np.asarray(fold_changes, float).std(axis=0)
    half = np.sqrt((1.96 * spread) ** 2 + error_c**2)
    return full_change, full_change - half, full_change + half


def training_range(X: np.ndarray) -> np.ndarray:
    return np.stack([np.nanmin(X, axis=0), np.nanmax(X, axis=0)])


def outside_range(X: np.ndarray, limits: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ((X < limits[0] - tolerance) | (X > limits[1] + tolerance)).sum(axis=1)


# ---------------------------------------------------------------------- source check


QUANTILES = (5, 25, 50, 75, 95)


def compare_sources(a: dict, b: dict, names, mask: np.ndarray) -> pd.DataFrame:
    """Per feature, over the cells in `mask`: quantiles, mean and sd of both versions,
    the mean difference (b - a) and the per-cell correlation."""
    rows = []
    for name in names:
        va, vb = np.asarray(a[name])[mask].astype(float), np.asarray(b[name])[mask].astype(float)
        ok = np.isfinite(va) & np.isfinite(vb)
        va, vb = va[ok], vb[ok]
        row = {"feature": name, "cells": int(ok.sum())}
        for tag, v in (("a", va), ("b", vb)):
            for q, val in zip(QUANTILES, np.percentile(v, QUANTILES) if len(v) else [np.nan] * 5):
                row[f"q{q:02d}_{tag}"] = float(val)
            row[f"mean_{tag}"] = float(v.mean()) if len(v) else np.nan
            row[f"sd_{tag}"] = float(v.std()) if len(v) else np.nan
        row["mean_diff"] = float((vb - va).mean()) if len(va) else np.nan
        flat = len(va) < 3 or va.std() < 1e-12 or vb.std() < 1e-12
        row["r"] = np.nan if flat else float(np.corrcoef(va, vb)[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)
