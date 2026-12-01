"""Night-time air temperature from the layout of the city, trained on Zurich's street sensors.

Usage (from the repository root, after `python -m uhi.air_obs` and
`python -m uhi.eu_layout --city zurich|winterthur|vienna`):
    python -m uhi.air_model [--out results/air_model]

Target: how much warmer or cooler a street station is than its network's mean on hot,
calm, clear nights (`air_obs`), for the evening (20-22) and the night (02-04). Features:
a small set of pan-European layout features around the station (`eu_layout`). One model
per window: the same stations appear in both windows, so a window feature would double
the points without adding independent ones.

Checks: (a) spatial block cross-validation in Zurich against "predict zero" and
"elevation only"; (b) train on Zurich, test on Winterthur, and the reverse; (c) a bonus
check at Vienna's seven GeoSphere stations against the night station analysis; and a
check of how much Vienna's map depends on using the city's own map instead of OSM.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rasterio.warp import transform

from . import air_model_plots as amp
from . import air_model_stats as ams
from . import air_scenario
from . import eu_layout as eu
from . import features as ft

TRAIN_CITY, OTHER_CITY = "zurich", "winterthur"
CITY_NAMES = {"zurich": "Zurich", "winterthur": "Winterthur", "vienna": "Vienna"}
WINDOWS = ("evening", "night")
MAIN_WINDOW = "night"
CANDIDATES = ("ridge", "forest")
# The forest is chosen only if it beats ridge in CV by more than this (°C of MAE), else the simpler model.
PREFER_SIMPLE_MARGIN_C = 0.05
WATER_MASK = 0.5  # map cells with at least this water share are left blank
VIENNA_STATIONS = Path("results/night_stations/station_summary.csv")
LABEL = "air, {window}, transferred from other cities"


def _json(obj, digits=3):
    if isinstance(obj, dict):
        return {str(k): _json(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v, digits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), digits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ------------------------------------------------------------------------ inputs


def city_features(city: str, root: Path) -> dict[str, np.ndarray]:
    """The 30 m feature maps of a city (built from its cached layers if needed)."""
    path = eu.city_dir(city, root) / "features.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    feats = eu.build_features(eu.load_layers(city, root))
    np.savez_compressed(path, **feats)
    return feats


def station_xy(city: str, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    x, y = transform("EPSG:4326", eu.city_crs(city), list(map(float, lon)), list(map(float, lat)))
    return np.asarray(x), np.asarray(y)


def sample(city: str, feats: dict, lon, lat) -> np.ndarray:
    return eu.sample_at_points(feats, eu.city_grid(city), lon, lat, crs=eu.city_crs(city))


def elevation_of(rows: np.ndarray) -> np.ndarray:
    return rows[:, eu.FEATURE_NAMES.index("elevation")]


def vienna_stations(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"No {path}: the Vienna check is skipped (run the night station analysis first)")
        return None
    return pd.read_csv(path)


# ------------------------------------------------------------------------ fitting


def choose(cv: dict) -> str:
    """The simpler model unless the forest is clearly better."""
    return "forest" if cv["forest"]["mae"] < cv["ridge"]["mae"] - PREFER_SIMPLE_MARGIN_C else "ridge"


def fit_window(window: str, train: dict, other: dict, repeats: int) -> dict:
    """CV in the training city, cross-city tests both ways, the full models."""
    keep = train["keep"][window]
    X, y, sx, sy = train["X"][window], train["y"][window], train["x"][keep], train["y_m"][keep]
    cv, oof, fold_models = {}, {}, {}
    for kind in ams.MODEL_KINDS:
        res = ams.cross_validate(X, y, sx, sy, kind, n_repeats=repeats)
        cv[kind] = ams.repeated_scores(y, res["oof"])
        oof[kind] = np.nanmean(res["oof"], axis=0)
        fold_models[kind] = res["models"]
    chosen = choose(cv)
    full = {kind: ams.make_model(kind).fit(X, y) for kind in ams.MODEL_KINDS}

    Xo, yo = other["X"][window], other["y"][window]
    cross = {kind: ams.transfer_scores(yo, full[kind].predict(Xo)) for kind in ams.MODEL_KINDS}
    back = {}
    for kind in ams.MODEL_KINDS:
        reverse = ams.make_model(kind).fit(Xo, yo)
        back[kind] = ams.transfer_scores(y, reverse.predict(X))
    return {"cv": cv, "oof": oof, "fold_models": fold_models, "full": full, "chosen": chosen,
            "cross_city": cross, "reverse": back,
            "train_sizes": res["train_sizes"]}


# ------------------------------------------------------------------------ maps


def predict_map(model, feats: dict, elevation_ref: float, names=ams.MODEL_FEATURES) -> np.ndarray:
    """Predicted anomaly per 30 m cell; blank over water and where features are missing."""
    X = ams.map_matrix(feats, elevation_ref, names)
    ok = np.isfinite(X).all(axis=1)
    out = np.full(len(X), np.nan, dtype="float32")
    out[ok] = model.predict(X[ok])
    out = out.reshape(feats["building"].shape)
    return np.where(feats["water"] >= WATER_MASK, np.nan, out)


def map_summary(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    return {"cells": int(v.size), "p05_c": float(np.percentile(v, 5)), "p50_c": float(np.median(v)),
            "p95_c": float(np.percentile(v, 95)), "sd_c": float(v.std())}


# ------------------------------------------------------------------------ source check


CHECK_FEATURES = ["building_150m", "road_150m", "paved_150m", "parking_150m", "builtup_150m", "sealed_150m",
                  "sealed_500m", "building_500m", "height_150m", "trees_150m", "ndvi_150m"]


def _prediction_row(tile, label, p_osm, p_fm):
    diff = p_fm - p_osm
    return {"tile": tile, "feature": label, "cells": int(len(diff)),
            "mean_a": float(p_osm.mean()), "mean_b": float(p_fm.mean()),
            "sd_a": float(p_osm.std()), "sd_b": float(p_fm.std()),
            **{f"q{q:02d}_a": float(np.percentile(p_osm, q)) for q in ams.QUANTILES},
            **{f"q{q:02d}_b": float(np.percentile(p_fm, q)) for q in ams.QUANTILES},
            "mean_diff": float(diff.mean()), "r": float(np.corrcoef(p_osm, p_fm)[0, 1])}


def vector_source_check(models: dict, elevation_ref: float, root: Path) -> tuple[pd.DataFrame, dict]:
    """Vienna's features from OSM against those from the FMZK on the check tiles, and the effect on the map.

    `models` maps a label to (fitted model, feature names); the first is the model in use.
    """
    rows, summary = [], {}
    inner = int(np.ceil(eu.ELEV_REL_RADIUS_M / eu.PIXEL_M))  # 1 km from the tile edge
    for tile in eu.CHECK_TILES:
        fm_layers, osm_layers, mapped = eu.vector_source_check_layers(tile, root=root)
        fm = ams.derive(eu.build_features(fm_layers), elevation_ref)
        osm = ams.derive(eu.build_features(osm_layers), elevation_ref)
        covered = ft.disc_mean(mapped, 500 / eu.PIXEL_M) >= 0.98  # FMZK maps everything within 500 m
        mask = np.zeros(mapped.shape, dtype=bool)
        mask[inner:-inner, inner:-inner] = True
        mask &= covered & (fm["water"] < WATER_MASK)
        feats = list(dict.fromkeys(ams.FULL_FEATURES + CHECK_FEATURES))
        table = ams.compare_sources(osm, fm, feats, mask)
        table.insert(0, "tile", tile)
        extra, summary[tile] = [], {"cells_compared": int(mask.sum())}
        for label, (model, names) in models.items():
            p_osm = predict_map(model, osm, elevation_ref, names)[mask]
            p_fm = predict_map(model, fm, elevation_ref, names)[mask]
            ok = np.isfinite(p_osm) & np.isfinite(p_fm)
            row = _prediction_row(tile, f"predicted_night_anomaly_c ({label})", p_osm[ok], p_fm[ok])
            extra.append(row)
            diff = p_fm[ok] - p_osm[ok]
            summary[tile][label] = {
                "features": list(names),
                "prediction_osm_mean_c": row["mean_a"], "prediction_fmzk_mean_c": row["mean_b"],
                "prediction_osm_sd_c": row["sd_a"], "prediction_fmzk_sd_c": row["sd_b"],
                "difference_mean_c": row["mean_diff"], "difference_sd_c": float(diff.std()),
                "difference_p05_c": float(np.percentile(diff, 5)), "difference_p95_c": float(np.percentile(diff, 95)),
                "r_between_versions": row["r"],
            }
        rows.append(pd.concat([table, pd.DataFrame(extra)], ignore_index=True))
    table = pd.concat(rows, ignore_index=True)
    table = table.rename(columns=lambda c: c[:-2] + ("_osm" if c.endswith("_a") else "_fmzk")
                         if c.endswith(("_a", "_b")) else c)
    table = table.rename(columns={"mean_diff": "mean_diff_fmzk_minus_osm"})
    return table, summary


# ------------------------------------------------------------------------ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obs", default=Path("results/air_obs/station_anomalies.csv"), type=Path)
    parser.add_argument("--vienna-stations", default=VIENNA_STATIONS, type=Path)
    parser.add_argument("--root", default=eu.CACHE_ROOT, type=Path, help="eu_layout cache")
    parser.add_argument("--cache", default=Path("data/cache/air_model"), type=Path)
    parser.add_argument("--out", default=Path("results/air_model"), type=Path)
    parser.add_argument("--repeats", default=ams.N_REPEATS, type=int)
    parser.add_argument("--no-source-check", action="store_true", help="skip the Overpass check tiles in Vienna")
    args = parser.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    obs = pd.read_csv(args.obs)
    data, feats_by_city = {}, {}
    for city in (TRAIN_CITY, OTHER_CITY):
        feats_by_city[city] = city_features(city, args.root)
        sub = obs[obs["city"] == CITY_NAMES[city]]
        stations = sub.drop_duplicates("station_id").reset_index(drop=True)
        rows = sample(city, feats_by_city[city], stations["lon"], stations["lat"])
        dem = elevation_of(rows)
        ref = float(np.nanmean(dem))
        x, y = station_xy(city, stations["lon"], stations["lat"])
        entry = {"stations": stations, "rows": rows, "elevation_ref": ref, "x": x, "y_m": y, "X": {}, "y": {}, "keep": {},
                 "dem_minus_listed_m": float(np.nanmean(dem - stations["elevation_m"]))}
        for window in WINDOWS:
            w = sub[sub["window"] == window].set_index("station_id").reindex(stations["station_id"])
            keep = w["anomaly_c"].notna().to_numpy()
            entry["X"][window] = ams.model_matrix(rows, ref)[keep]
            entry["y"][window] = w["anomaly_c"].to_numpy()[keep]
            entry["keep"][window] = keep  # a few stations have too few nights in one window
        data[city] = entry
        print(f"{city}: {len(stations)} stations, elevation reference {ref:.0f} m")

    station_tables = []
    for city, d in data.items():
        t = pd.DataFrame(ams.model_matrix(d["rows"], d["elevation_ref"]), columns=ams.MODEL_FEATURES)
        t.insert(0, "station_id", d["stations"]["station_id"].to_numpy())
        t.insert(0, "city", CITY_NAMES[city])
        t["elevation_dem_m"] = elevation_of(d["rows"])
        station_tables.append(t)

    vienna = vienna_stations(args.vienna_stations)
    v_rows, v_ref = None, None
    if vienna is not None:
        feats_by_city["vienna"] = city_features("vienna", args.root)
        v_st = vienna.drop_duplicates("station_id").reset_index(drop=True)
        v_rows = sample("vienna", feats_by_city["vienna"], v_st["lon"], v_st["lat"])
        low = ams.low_station_reference(v_st["altitude_m"])
        v_ref = float(np.nanmean(elevation_of(v_rows)[low]))
        t = pd.DataFrame(ams.model_matrix(v_rows, v_ref), columns=ams.MODEL_FEATURES)
        t.insert(0, "station_id", v_st["station_id"].astype(str).to_numpy())
        t.insert(0, "city", "Vienna")
        t["elevation_dem_m"] = elevation_of(v_rows)
        station_tables.append(t)
    pd.concat(station_tables, ignore_index=True).round(4).to_csv(args.out / "station_features.csv", index=False)

    results, pred_rows, vienna_rows, cv_rows, imp_rows = {}, [], [], [], []
    for window in WINDOWS:
        fit = fit_window(window, data[TRAIN_CITY], data[OTHER_CITY], args.repeats)
        results[window] = fit
        for kind, s in fit["cv"].items():
            cv_rows.append({"window": window, "test": "zurich_block_cv", "model": kind, **s})
        for kind, s in fit["cross_city"].items():
            cv_rows.append({"window": window, "test": "train_zurich_test_winterthur", "model": kind, **s})
        for kind, s in fit["reverse"].items():
            cv_rows.append({"window": window, "test": "train_winterthur_test_zurich", "model": kind, **s})

        z, o = data[TRAIN_CITY], data[OTHER_CITY]
        zs, os_ = z["stations"][z["keep"][window]], o["stations"][o["keep"][window]]
        zp = pd.DataFrame({"city": "Zurich", "station_id": zs["station_id"], "window": window,
                           "lon": zs["lon"], "lat": zs["lat"],
                           "elevation_m": zs["elevation_m"], "observed_c": z["y"][window]})
        for kind in ams.MODEL_KINDS[1:]:
            zp[f"cv_{kind}_c"] = fit["oof"][kind]
        op = pd.DataFrame({"city": "Winterthur", "station_id": os_["station_id"], "window": window,
                           "lon": os_["lon"], "lat": os_["lat"],
                           "elevation_m": os_["elevation_m"], "observed_c": o["y"][window]})
        for kind in ams.MODEL_KINDS[1:]:
            p = fit["full"][kind].predict(o["X"][window])
            op[f"transfer_{kind}_c"] = p - p.mean()
        pred_rows += [zp, op]

        imp = ams.held_out_importance(z["X"][window], z["y"][window], z["x"][z["keep"][window]],
                                     z["y_m"][z["keep"][window]], fit["chosen"])
        coef = ams.ridge_coefficients(fit["full"]["ridge"])
        imp["ridge_coef_c_per_sd"] = imp["feature"].map(coef)
        imp.insert(0, "window", window)
        imp.insert(1, "model", fit["chosen"])
        imp_rows.append(imp)

        if vienna is not None:
            vw = vienna[vienna["window"] == window].set_index("station_id").reindex(v_st["station_id"])
            Xv = ams.model_matrix(v_rows, v_ref)
            vr = pd.DataFrame({"station_id": v_st["station_id"], "name": v_st["name"], "window": window,
                               "altitude_m": v_st["altitude_m"], "observed_dev_c": vw["median_dev_c"].to_numpy(),
                               "in_reference": low})
            check = {}
            for kind in ams.MODEL_KINDS[1:]:
                p = fit["full"][kind].predict(Xv)
                vr[f"predicted_dev_{kind}_c"] = ams.deviation_from_reference(p, low)
                check[kind] = ams.vienna_check_scores(vr["observed_dev_c"], p, v_st["altitude_m"])
            vr["features_outside_zurich_range"] = ams.outside_range(Xv, ams.training_range(z["X"][window]))
            fit["vienna"] = check
            vienna_rows.append(vr)

    # Maps: Zurich (main) and Vienna (bonus), the chosen model of each window
    maps = {}
    for window in WINDOWS:
        model = results[window]["full"][results[window]["chosen"]]
        zmap = predict_map(model, feats_by_city[TRAIN_CITY], data[TRAIN_CITY]["elevation_ref"])
        maps[("zurich", window)] = zmap
        if vienna is not None:
            vmap = predict_map(model, feats_by_city["vienna"], v_ref)
            p_st = model.predict(ams.model_matrix(v_rows, v_ref))
            maps[("vienna", window)] = vmap - p_st[low].mean()  # deviation from the six low stations
    amp.city_map(maps[("zurich", MAIN_WINDOW)], data[TRAIN_CITY], eu.city_grid("zurich"),
                 "Zurich: predicted night air temperature (02-04), relative to the network mean",
                 args.out / "map_zurich_night.png", crs=eu.city_crs("zurich"))
    amp.city_map(maps[("zurich", "evening")], data[TRAIN_CITY], eu.city_grid("zurich"),
                 "Zurich: predicted evening air temperature (20-22), relative to the network mean",
                 args.out / "map_zurich_evening.png", crs=eu.city_crs("zurich"))
    if vienna is not None:
        vienna_pts = {"stations": v_st.rename(columns={"altitude_m": "elevation_m"}), "x": None}
        amp.city_map(maps[("vienna", MAIN_WINDOW)], vienna_pts, eu.city_grid("vienna"),
                     "BONUS Vienna: night air (02-04) vs the six low stations, "
                     + LABEL.format(window="night"), args.out / "map_vienna_night.png", crs=eu.city_crs("vienna"))

    # Feature-source check (Vienna, night model)
    source_stats, source_table = {"skipped": True}, None
    if vienna is not None and not args.no_source_check:
        night = results[MAIN_WINDOW]
        z = data[TRAIN_CITY]
        keep = z["keep"][MAIN_WINDOW]
        contrast = ams.make_model("ridge", ams.FULL_FEATURES).fit(
            ams.model_matrix(z["rows"], z["elevation_ref"], ams.FULL_FEATURES)[keep], z["y"][MAIN_WINDOW])
        source_table, source_stats = vector_source_check(
            {"model_in_use": (night["full"][night["chosen"]], ams.MODEL_FEATURES),
             "ridge_with_building_and_height": (contrast, ams.FULL_FEATURES)}, v_ref, args.root)
        source_table.round(4).to_csv(args.out / "vienna_source_check.csv", index=False)

    # Bundle for the scenario tool
    bundle = {"features": ams.MODEL_FEATURES, "label": LABEL, "trained_on": "Zurich street sensors (UGZ)",
              "elevation_ref": {"zurich": data[TRAIN_CITY]["elevation_ref"],
                                "winterthur": data[OTHER_CITY]["elevation_ref"], **({"vienna": v_ref} if v_ref else {})},
              "windows": {}}
    for window, fit in results.items():
        k = fit["chosen"]
        in_city, cross = fit["cv"][k]["mae"], fit["cross_city"][k]["mae"]
        bundle["windows"][window] = {
            "kind": k, "model": fit["full"][k], "fold_models": fit["fold_models"][k],
            "limits": ams.training_range(data[TRAIN_CITY]["X"][window]),
            "in_city_mae": in_city, "cross_city_mae": cross, "error_c": ams.band_error(in_city, cross)}
    joblib.dump(bundle, args.cache / "bundle.joblib", compress=3)

    # Example scenarios in Zurich
    scen_dir = args.out / "scenarios"
    scen_dir.mkdir(exist_ok=True)
    demos = air_scenario.demo_scenarios("zurich", args.root)
    layers = eu.load_layers("zurich", args.root)
    demo_stats = {}
    for demo in demos.itertuples():
        edits = demos[demos["name"] == demo.name]
        cells, summary = air_scenario.run(bundle, layers, edits, "zurich", MAIN_WINDOW)
        demo_stats[demo.name] = {"cover": demo.cover, **summary}
        amp.scenario_map(cells, edits, demo.name, summary["label"], scen_dir / f"{demo.name}.png")
    if len(demos):
        demos.to_crs("EPSG:4326").to_file(scen_dir / "examples.geojson", driver="GeoJSON")

    # Tables, plots, stats
    cv_table = pd.DataFrame(cv_rows)
    cv_table.round(3).to_csv(args.out / "cv_scores.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).round(3).to_csv(args.out / "station_predictions.csv", index=False)
    importance = pd.concat(imp_rows, ignore_index=True)
    importance.round(4).to_csv(args.out / "importance.csv", index=False)
    if vienna_rows:
        pd.concat(vienna_rows, ignore_index=True).round(3).to_csv(args.out / "vienna_check.csv", index=False)
    for window in WINDOWS:
        amp.checks(results[window], data, pd.concat(vienna_rows) if vienna_rows else None, window,
                   args.out / f"checks_{window}.png")
    amp.cv_bars(cv_table, args.out / "cv_scores.png")
    amp.importance(importance[importance["window"] == MAIN_WINDOW], args.out / "importance.png")

    stats = {
        "label": LABEL.format(window=MAIN_WINDOW),
        "target": {
            city: {"stations": int(len(d["stations"])),
                   "stations_per_window": {w: int(d["keep"][w].sum()) for w in WINDOWS}, "elevation_ref_m": d["elevation_ref"],
                   "dem_minus_listed_elevation_m": d["dem_minus_listed_m"],
                   **{w: {"spread_c": float(np.std(d["y"][w])), "min_c": float(np.min(d["y"][w])),
                          "max_c": float(np.max(d["y"][w])),
                          "r_with_elevation": float(np.corrcoef(d["y"][w], d["X"][w][:, -1])[0, 1])}
                      for w in WINDOWS}}
            for city, d in data.items()},
        "features": ams.MODEL_FEATURES,
        "cv_setup": {"block_m": ams.BLOCK_M, "buffer_m": ams.BUFFER_M, "folds": ams.N_FOLDS, "repeats": args.repeats,
                     "median_training_stations": float(np.median(results[MAIN_WINDOW]["train_sizes"]))},
        "windows": {w: {"chosen": f["chosen"], "zurich_block_cv": f["cv"], "train_zurich_test_winterthur": f["cross_city"],
                        "train_winterthur_test_zurich": f["reverse"], "vienna_check": f.get("vienna"),
                        "band_error_c": bundle["windows"][w]["error_c"]}
                    for w, f in results.items()},
        "maps": {f"{c}_{w}": map_summary(m) for (c, w), m in maps.items()},
        "vienna_source_check": source_stats,
        "scenarios": demo_stats,
        "runtime_s": round(time.time() - t0),
    }
    if vienna is not None:
        stats["vienna_elevation_ref_m"] = v_ref
    stats = _json(stats)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for w in WINDOWS:
        print(f"\n== {w} ==")
        print(cv_table[cv_table["window"] == w][["test", "model", "r2", "mae", "r", "slope_pred_per_obs"]]
              .round(3).to_string(index=False))
        print("chosen:", results[w]["chosen"], "| vienna:", json.dumps(_json(results[w].get("vienna"))))
    print(json.dumps(stats["vienna_source_check"], indent=1))
    print(json.dumps(stats["scenarios"], indent=1))
    print(f"\nWrote {args.out}/ and {args.cache / 'bundle.joblib'} in {stats['runtime_s']} s")


if __name__ == "__main__":
    main()
