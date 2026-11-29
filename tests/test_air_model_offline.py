"""Night-time air-temperature model on synthetic data; no network."""

import numpy as np
import pandas as pd
import pytest

from uhi import air_model_stats as ams
from uhi import eu_layout as eu


# ---- spatial block cross-validation ---------------------------------------------------


def test_stations_in_the_same_block_share_a_fold():
    x = np.array([10.0, 900.0, 1600.0, 1700.0, 5000.0])
    y = np.array([10.0, 1400.0, 100.0, 1450.0, 5000.0])
    fold = ams.spatial_folds(x, y, block_m=1500.0, n_folds=3, seed=1)
    assert fold[0] == fold[1]            # both in block (0, 0)
    assert len(set(fold.tolist())) <= 3
    assert ams.block_ids(x, y, 1500.0)[2] != ams.block_ids(x, y, 1500.0)[0]


def test_folds_differ_between_seeds_but_blocks_stay_together():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10000, 80), rng.uniform(0, 10000, 80)
    blocks = ams.block_ids(x, y, 1500.0)
    a = ams.spatial_folds(x, y, 1500.0, 5, seed=0)
    b = ams.spatial_folds(x, y, 1500.0, 5, seed=1)
    assert not np.array_equal(a, b)
    for f in (a, b):
        for blk in np.unique(blocks):
            assert len(set(f[blocks == blk].tolist())) == 1


def test_training_stations_near_a_test_station_are_left_out():
    x = np.array([0.0, 300.0, 700.0, 3000.0])
    y = np.zeros(4)
    test = np.array([True, False, False, False])
    train = ams.buffered_train(x, y, test, buffer_m=500.0)
    assert train.tolist() == [False, False, True, True]


def test_cross_validation_keeps_every_test_station_unseen_and_scores_a_learnable_signal():
    rng = np.random.default_rng(3)
    n = 90
    x, y = rng.uniform(0, 12000, n), rng.uniform(0, 12000, n)
    X = rng.normal(size=(n, 4))
    target = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.2, size=n)
    out = ams.cross_validate(X, target, x, y, "ridge", n_repeats=3, block_m=1500.0, buffer_m=500.0)
    assert out["oof"].shape == (3, n)
    assert np.isfinite(out["oof"]).all()
    assert len(out["models"]) == ams.N_FOLDS
    s = ams.scores(target, out["oof"].mean(axis=0))
    assert s["r2"] > 0.9
    zero = ams.cross_validate(X, target, x, y, "zero", n_repeats=2)
    assert np.all(zero["oof"] == 0)


def test_elevation_only_baseline_uses_only_the_elevation_column():
    rng = np.random.default_rng(4)
    n = 60
    X = rng.normal(size=(n, 3))
    target = -2.0 * X[:, 2]
    names = ["a", "b", ams.ELEVATION_FEATURE]
    model = ams.make_model("elevation", names).fit(X, target)
    shuffled = X.copy()
    shuffled[:, :2] = rng.normal(size=(n, 2))
    assert np.allclose(model.predict(X), model.predict(shuffled))
    assert np.allclose(model.predict(X), target, atol=1e-6)


def test_scores_report_r2_mae_correlation_and_slope():
    obs = np.array([-1.0, 0.0, 1.0, 2.0])
    s = ams.scores(obs, 2 * obs)
    assert s["r"] == pytest.approx(1.0)
    assert s["slope_pred_per_obs"] == pytest.approx(2.0)
    assert s["mae"] == pytest.approx(np.abs(obs).mean())
    z = ams.scores(obs, np.zeros(4))
    assert z["r2"] < 0


# ---- feature rows -> model matrix ------------------------------------------------------


def _rows(n=3):
    rows = np.zeros((n, len(eu.FEATURE_NAMES)), dtype="float32")
    col = {name: i for i, name in enumerate(eu.FEATURE_NAMES)}
    for suffix in ("", "_150m", "_500m"):
        rows[:, col["building" + suffix]] = 0.2
        rows[:, col["road" + suffix]] = 0.1
        rows[:, col["paved" + suffix]] = 0.05
        rows[:, col["builtup" + suffix]] = 0.05
        rows[:, col["trees" + suffix]] = 0.3
        rows[:, col["ndvi" + suffix]] = 0.4
    rows[:, col["elevation"]] = [400.0, 450.0, 500.0][:n]
    return rows


def test_sampled_feature_rows_become_the_model_matrix_with_derived_columns():
    X = ams.model_matrix(_rows(), elevation_ref=450.0)
    assert X.shape == (3, len(ams.MODEL_FEATURES))
    c = {name: i for i, name in enumerate(ams.MODEL_FEATURES)}
    assert X[0, c["sealed_150m"]] == pytest.approx(0.4)        # building + road + paved + builtup
    assert X[:, c[ams.ELEVATION_FEATURE]].tolist() == [-50.0, 0.0, 50.0]
    assert X[0, c["trees_500m"]] == pytest.approx(0.3)
    assert not any(n in ("x", "y", "lon", "lat", "elevation") for n in ams.MODEL_FEATURES)


def test_derived_maps_have_the_same_shape_as_the_feature_maps():
    feats = {name: np.full((4, 5), 0.1, dtype="float32") for name in eu.FEATURE_NAMES}
    feats["elevation"] = np.full((4, 5), 420.0, dtype="float32")
    d = ams.derive(feats, elevation_ref=400.0)
    assert d["sealed_500m"].shape == (4, 5)
    assert d["sealed_500m"][0, 0] == pytest.approx(0.6)
    assert d[ams.ELEVATION_FEATURE][0, 0] == pytest.approx(20.0)


# ---- Vienna: deviation from the mean of the low stations --------------------------------


def test_vienna_predictions_are_turned_into_deviation_from_the_six_low_station_mean():
    pred = np.array([3.0, 1.0, 0.0, 0.0, -1.0, -3.0, -5.0])
    altitude = np.array([177.0, 160.0, 198.0, 200.0, 225.0, 191.0, 450.0])
    ref = ams.low_station_reference(altitude)
    assert ref.tolist() == [True] * 6 + [False]
    dev = ams.deviation_from_reference(pred, ref)
    assert dev[:6].mean() == pytest.approx(0.0)
    assert dev[0] == pytest.approx(3.0)
    assert dev[6] == pytest.approx(-5.0)


def test_vienna_check_reports_rank_correlation_and_error_on_the_low_stations():
    obs = np.array([3.0, 0.5, 0.2, 0.4, -3.3, -1.2, 1.0])
    pred = np.array([2.0, 0.6, 0.1, 0.0, -1.0, -0.8, -2.0])
    altitude = np.array([177.0, 160.0, 198.0, 200.0, 225.0, 191.0, 450.0])
    s = ams.vienna_check_scores(obs, pred, altitude)
    assert s["n"] == 6
    assert -1 <= s["spearman"] <= 1
    assert s["r"] > 0.9
    dev = ams.deviation_from_reference(pred, ams.low_station_reference(altitude))
    assert s["mae"] == pytest.approx(np.abs(dev[:6] - obs[:6]).mean())


# ---- scenario band ---------------------------------------------------------------------


def test_band_is_wider_than_the_model_spread_and_contains_the_cross_city_error():
    full_change = np.array([-0.4, 0.0])
    fold_changes = np.array([[-0.5, 0.0], [-0.3, 0.0], [-0.4, 0.0]])
    mean, low, high = ams.change_band(full_change, fold_changes, error_c=0.5)
    assert mean.tolist() == [-0.4, 0.0]
    assert (high - low)[1] == pytest.approx(1.0)            # no spread: +- the error
    assert (high - low)[0] > 1.0
    assert low[0] < -0.4 < high[0]


def test_band_error_term_takes_the_larger_of_in_city_and_cross_city_error():
    assert ams.band_error(0.4, 0.7) == pytest.approx(0.7)
    assert ams.band_error(0.9, 0.7) == pytest.approx(0.9)


# ---- feature-source shift check ---------------------------------------------------------


def test_source_comparison_reports_quantiles_correlation_and_mean_difference():
    rng = np.random.default_rng(5)
    a = {"road_150m": rng.uniform(0, 0.3, (20, 20)).astype("float32"),
         "ndvi_150m": rng.uniform(0, 0.8, (20, 20)).astype("float32")}
    b = {"road_150m": a["road_150m"] * 1.5, "ndvi_150m": a["ndvi_150m"].copy()}
    mask = np.ones((20, 20), dtype=bool)
    mask[:2] = False
    table = ams.compare_sources(a, b, ["road_150m", "ndvi_150m"], mask)
    road = table.set_index("feature").loc["road_150m"]
    assert road["cells"] == 18 * 20
    assert road["r"] == pytest.approx(1.0)
    assert road["mean_diff"] == pytest.approx(0.5 * a["road_150m"][mask].mean(), rel=1e-4)
    assert road["q50_b"] > road["q50_a"]
    ndvi = table.set_index("feature").loc["ndvi_150m"]
    assert ndvi["mean_diff"] == pytest.approx(0.0)
    assert {"q05_a", "q95_b", "sd_a", "sd_b"} <= set(table.columns)


# ---- scenario tool: label, band, bonus, missing layers -----------------------------------

import geopandas as gpd
from shapely.geometry import box
from sklearn.linear_model import LinearRegression

from uhi import air_scenario as asc
from uhi import data


def _city(n30=60):
    """A synthetic 1.8 km city: sealed west half, grass east half, gently sloping."""
    n = n30 * 3
    cover = np.full((n, n), eu.GRASS, dtype="uint8")
    cover[:, : n // 2] = eu.ROAD
    cover[::7, : n // 2] = eu.BUILDING
    height = np.where(cover == eu.BUILDING, 15.0, 0.0).astype("float32")
    ndvi = np.where(cover == eu.GRASS, 0.6, 0.15).astype("float32")
    elev = (420 + np.arange(n30, dtype="float32")[:, None] * np.ones((1, n30), dtype="float32"))
    grid = data.make_grid((465015, 5245005, 465015 + n30 * 30, 5245005 + n30 * 30), 30.0, 15.0)
    assert grid.shape == (n30, n30)
    return {"cover": cover, "height": height, "ndvi": ndvi, "elevation": elev}, grid


def _bundle(error_c=0.6):
    """Linear models: greener and less sealed within 150 m is cooler; fold models differ a little."""
    rng = np.random.default_rng(0)
    names = ams.MODEL_FEATURES
    X = rng.uniform(0, 1, size=(200, len(names)))
    coef = np.zeros(len(names))
    coef[names.index("ndvi_150m")] = -3.0
    coef[names.index("sealed_150m")] = 2.0

    def fit(scale):
        return LinearRegression().fit(X, X @ (coef * scale))

    return {"features": names, "elevation_ref": {"zurich": 450.0}, "trained_on": "synthetic",
            "windows": {"night": {"kind": "ridge", "model": fit(1.0), "fold_models": [fit(0.8), fit(1.0), fit(1.2)],
                                  "limits": ams.training_range(X), "error_c": error_c}}}


def _edits(grid, cover="lawn"):
    minx, miny, maxx, maxy = grid.bounds
    poly = box(minx + 300, miny + 600, minx + 600, miny + 900)  # 9 ha inside the sealed half
    return gpd.GeoDataFrame({"cover": [cover], "height_m": [np.nan]}, geometry=[poly], crs="EPSG:32632")


def test_scenario_carries_the_air_night_label_and_a_band_at_least_as_wide_as_the_error(tmp_path):
    layers, grid = _city()
    cells, summary = asc.run(_bundle(0.6), layers, _edits(grid), "zurich", "night", grid30=grid)
    assert summary["label"] == "air, night, transferred from other cities"
    assert summary["bonus"] is False
    assert summary["inside"]["mean_change_c"] < 0            # lawn on a road cools in this toy model
    width = cells["high_c"] - cells["low_c"]
    assert (width >= 2 * 0.6 - 1e-9).all()                     # never narrower than the error term
    assert (width > 2 * 0.6 + 1e-6).any()                      # fold models disagree somewhere
    assert ((cells["low_c"] <= cells["change_c"]) & (cells["change_c"] <= cells["high_c"])).all()
    assert "not a confidence interval" in summary["band_note"]

    path = tmp_path / "cells.csv"
    asc.write_cells(cells, summary, path)
    assert path.read_text().splitlines()[0].startswith("# air, night, transferred from other cities")
    back = pd.read_csv(path, comment="#")
    assert len(back) == len(cells) and "low_c" in back.columns


def test_scenario_in_vienna_is_flagged_as_the_bonus():
    layers, grid = _city()
    cells, summary = asc.run(_bundle(), layers, _edits(grid), "vienna", "night", grid30=grid)
    assert summary["bonus"] is True and "Bonus" in summary["bonus_note"]


def test_scenario_for_a_city_without_layers_fails_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="python -m uhi.eu_layout --city winterthur"):
        asc.city_layers("winterthur", tmp_path)
    with pytest.raises(SystemExit, match="Unknown city"):
        asc.city_layers("atlantis", tmp_path)


def test_a_file_with_a_name_column_holds_one_scenario_per_name():
    layers, grid = _city()
    edits = pd.concat([_edits(grid, "lawn"), _edits(grid, "building")], ignore_index=True)
    edits["name"] = ["a", "b"]
    groups = asc.scenarios_in(gpd.GeoDataFrame(edits, crs=edits.crs), "file")
    assert [n for n, _ in groups] == ["a", "b"]
    assert [len(g) for _, g in groups] == [1, 1]
    single = asc.scenarios_in(_edits(grid), "file")
    assert [n for n, _ in single] == ["file"] and len(single[0][1]) == 1


def test_scenario_without_a_trained_model_fails_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="uhi.air_model"):
        asc.load_bundle(tmp_path)
