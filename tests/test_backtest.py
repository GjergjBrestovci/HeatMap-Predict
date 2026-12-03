"""The backtest's logic on small arrays (no network, no model), and the committed results against themselves."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uhi import backtest as bt
from uhi import features as ft
from uhi import split_stats as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "backtest"
F, W, O, B = st.FARMLAND, st.FOREST, st.GREEN_OTHER, st.BUILT


def _editions(before, after, middle=None):
    """Seven editions: `before` in 2012 and 2014, `middle` (default `before`) in 2016-2020, `after` in 2022 and 2024."""
    middle = before if middle is None else middle
    return {2012: before, 2014: before, 2016: middle, 2018: middle, 2020: middle, 2022: after, 2024: after}


def test_built_over_needs_green_in_both_first_and_built_in_both_last_editions():
    before = np.array([[F, W, O, B, F]], dtype="uint8")
    after = np.array([[B, B, B, B, F]], dtype="uint8")
    editions = _editions(before, after)
    inside = np.ones(before.shape, bool)
    np.testing.assert_array_equal(bt.built_over(editions, inside), [[True, True, True, False, False]])
    editions[2014] = np.array([[F, B, O, B, F]], dtype="uint8")  # built already in 2014: not green in both
    np.testing.assert_array_equal(bt.built_over(editions, inside), [[True, False, True, False, False]])
    np.testing.assert_array_equal(bt.built_over(editions, np.array([[False, True, True, True, True]])), [[False, False, True, False, False]])
    # the reverse, and land that stayed of one kind
    back = _editions(np.array([[B, B]], dtype="uint8"), np.array([[O, B]], dtype="uint8"))
    np.testing.assert_array_equal(bt.greened(back, np.ones((1, 2), bool)), [[True, False]])
    np.testing.assert_array_equal(bt.stable(_editions(before, before), (F,), inside), [[True, False, False, False, True]])


def test_sites_are_connected_pixels_with_diagonals_and_need_the_minimum_area():
    mask = np.zeros((10, 10), bool)
    mask[0:3, 0:4] = True           # 12 pixels: 1.08 ha
    mask[3, 4] = True               # touches the first only at a corner: the same site
    mask[7:9, 7:9] = True           # 4 pixels: 0.36 ha, too small
    sites = bt.label_sites(mask, min_ha=1.0)
    assert len(sites) == 1 and sites[0].sum() == 13
    assert bt.label_sites(mask, min_ha=0.3)[1].sum() == 4


def test_a_site_is_dated_by_the_majority_of_its_pixels():
    assert bt.edition_state(np.array([F, F, B])) == "green"
    assert bt.edition_state(np.array([B, B, F, st.OTHER])) == "built"
    assert bt.edition_state(np.array([st.OTHER, st.OTHER, F])) == "other"
    states = {2012: "green", 2014: "green", 2016: "green", 2018: "other", 2020: "built", 2022: "built", 2024: "built"}
    assert bt.timing(states) == (2016, 2020)  # before: summers up to 2016; after: from 2020; 2017-2019 left out
    assert bt.timing({2012: "green", 2014: "green", 2016: "built", 2018: "built", 2020: "built", 2022: "built", 2024: "built"}) == (2014, 2016)
    assert bt.timing({2012: "green", 2014: "green", 2016: "green", 2018: "green", 2020: "green", 2022: "built", 2024: "built"}) == (2020, 2022)
    # the before window, and the second reading's, which ends a summer earlier in case the map lags behind the ground
    assert bt.before_summers(2016) == (2013, 2016) and bt.before_summers(2016, bt.BEFORE_LAG) == (2013, 2015)
    assert bt.before_summers(2014, bt.BEFORE_LAG) == (2013, 2013)


def test_a_cell_belongs_to_a_site_when_half_of_its_pixels_do():
    site = np.zeros((6, 6), bool)
    site[0:3, 0:3] = True            # a whole cell
    site[3:5, 3:6] = True            # 6 of 9 pixels of the cell below right
    site[0, 3:5] = True              # 2 of 9: not that cell
    np.testing.assert_array_equal(bt.cells_of(site), [[True, False], [False, True]])
    assert bt.kind_of(np.array([F, F, O])) == F and bt.kind_of(np.array([W, O, O])) == O


def test_the_composite_is_the_median_of_a_window_and_needs_enough_scenes():
    stack = np.array([[[1.0, np.nan]], [[3.0, 2.0]], [[2.0, np.nan]], [[10.0, 4.0]]], dtype="float32")  # 4 scenes, 1 x 2
    years = np.array([2013, 2014, 2015, 2022])
    np.testing.assert_array_equal(bt.composite(stack, years, 2013, 2015, 3), [[2.0, np.nan]])
    np.testing.assert_array_equal(bt.composite(stack, years, 2013, 2015, 1), [[2.0, 2.0]])
    assert np.isnan(bt.composite(stack, years, 2016, 2020, 1)).all()


def test_placebo_sites_are_the_same_cells_laid_on_land_that_did_not_change():
    rng = np.random.default_rng(1)
    change = rng.normal(size=(12, 15))
    ok = np.ones(change.shape, bool)
    ok[5, 5] = False                       # one cell of other land
    rows, cols = np.array([0, 0, 1]), np.array([0, 1, 1])  # an L of three cells
    spread, n = bt.placebo_spread(change, ok, rows + 4, cols + 7)  # where the site lies does not matter
    means = []
    for r in range(11):
        for c in range(14):
            cells = [(r, c), (r, c + 1), (r + 1, c + 1)]
            if all(ok[a, b] for a, b in cells):
                means.append(np.mean([change[a, b] for a, b in cells]))
    assert n == len(means) and spread == pytest.approx(np.std(means))
    assert bt.placebo_spread(np.full((6, 6), 0.7), np.ones((6, 6), bool), rows, cols) == (0.0, 25)  # no noise, no spread


def test_the_2014_cover_comes_back_only_inside_the_site():
    layers = {"cover": np.full((3, 3), ft.ROAD, dtype="uint8"), "canopy": np.full((3, 3), 0.3, dtype="float32"),
              "height": np.full((3, 3), 12.0, dtype="float32"), "ndvi": np.full((3, 3), 0.2, dtype="float32")}
    groups = np.array([[F, W, O], [F, W, O], [B, B, B]], dtype="uint8")
    mask = np.array([[True, True, True], [False, False, False], [True, False, False]])
    typical = {"field": 0.28, "forest": 0.88, "lawn": 0.58, "forest_canopy": 0.6}
    out = bt.revert(layers, mask, groups, typical)
    np.testing.assert_array_equal(out["cover"][0], [ft.FIELD, ft.FOREST, ft.GRASS])
    np.testing.assert_allclose(out["ndvi"][0], [0.28, 0.88, 0.58], rtol=1e-6)
    np.testing.assert_allclose(out["canopy"][0], [0.0, 0.6, 0.0])
    np.testing.assert_array_equal(out["height"][0], [0, 0, 0])
    assert out["cover"][2, 0] == ft.ROAD          # inside, but built in 2014: not turned back
    assert (out["cover"][1] == ft.ROAD).all() and layers["cover"][0, 0] == ft.ROAD  # outside unchanged; the input too
    np.testing.assert_array_equal(bt.to_fine(np.array([[1, 0]], dtype="uint8"), (3, 5)), [[1, 1, 1, 0, 0]] * 3)


def test_each_cell_is_predicted_by_the_model_that_never_saw_it():
    pred = np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0], [2.0, 12.0, 22.0]])  # 3 models x 3 cells
    folds = np.array([2, 0, 1])
    np.testing.assert_array_equal(bt.out_of_fold(pred, folds), [2.0, 10.0, 21.0])
    np.testing.assert_allclose(bt.seen_by(pred, folds), [0.5, 11.5, 21.0])


def test_scores_and_the_two_baselines():
    obs, pred = np.array([1.0, -1.0, 2.0, 0.0]), np.array([0.5, 0.0, 1.0, 1.5])  # errors -0.5, +1, -1, +1.5
    s = bt.scores(obs, pred, low=pred - 0.6, high=pred + 0.6)
    assert s["mean_error_c"] == pytest.approx(0.25) and s["mae_c"] == pytest.approx(1.0)
    assert s["observed_inside_band"] == pytest.approx(0.25) and s["r"] == pytest.approx(np.corrcoef(obs, pred)[0, 1])
    b = bt.baselines(obs)
    assert b["same_average_everywhere_mae_c"] == pytest.approx(1.0) and b["no_change_mae_c"] == pytest.approx(1.0)


def test_the_photo_check_names_each_site_and_the_third_reading_keeps_the_green_ones(tmp_path):
    photos = tmp_path / "photos.csv"
    photos.write_text("site,photo,seen,note\nsite-1,2014,built,a hall\nsite-2,2016,green,\nsite-3,2014,green,\n"
                      "site-4,2018,building site,cleared\nsite-5,2014,green,\n", encoding="utf-8")
    table = pd.DataFrame({"site": [f"site-{k}" for k in (1, 2, 3, 4, 5, 6)], "observed_change_c": [0.0, 1.0, -1.0, 2.0, 0.5, 9.0],
                          "predicted_change_c": [0.5, 0.5, 0.0, 1.0, 0.5, 0.0], "noise_sd_c": [1.0, 1.2, 0.8, 1.0, 1.4, 1.0]})
    merged = bt.with_photos(table, bt.load_photos(photos))
    assert merged["photo_seen"].fillna("unchecked").tolist() == ["built", "green", "green", "building site", "green", "unchecked"]
    assert merged["photo_year"].tolist()[:5] == [2014, 2016, 2014, 2018, 2014]
    green = bt.photo_reading(merged)["green_in_the_photo"]
    assert green["model_out_of_fold"]["sites"] == 3 and green["model_out_of_fold"]["observed_mean_c"] == pytest.approx(0.5 / 3)
    assert green["noise_sd_median_c"] == pytest.approx(1.2)
    assert bt.photo_reading(table) == {} and bt.with_photos(table, None) is table  # no check, no reading
    photos.write_text("site,photo,seen,note\nsite-1,2014,half built,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="verdicts"):
        bt.load_photos(photos)


@pytest.mark.skipif(not bt.PHOTOS.exists(), reason="no photo check")
def test_the_committed_photo_check_is_complete_and_says_what_it_saw():
    photos = bt.load_photos()
    assert photos["site"].str.fullmatch(r"site-\d+").all() and set(photos["seen"]) <= set(bt.PHOTO_SEEN)
    assert ((photos["seen"] == "green") == (photos["note"] == "")).all()  # a flagged site says what the photo shows
    assert photos["photo"].between(2014, 2020).all()


def test_within_a_distance_is_a_disc_not_a_diamond():
    mask = np.zeros((41, 41), bool)
    mask[20, 20] = True
    near = bt.within(mask, 300.0)  # ten pixels of 30 m
    assert near[20, 30] and near[27, 27] and not near[28, 28] and not near[20, 31]


# ---------------------------------------------------------------------------- the committed results


@pytest.mark.skipif(not (RESULTS / "stats.json").exists(), reason="results/backtest is not committed yet")
def test_the_committed_scores_are_those_of_the_committed_sites():
    stats = json.loads((RESULTS / "stats.json").read_text(encoding="utf-8"))
    sites = pd.read_csv(RESULTS / "sites.csv")
    assert len(sites) == stats["land_use"]["sites_measured"] == stats["all"]["model_out_of_fold"]["sites"]
    again = bt.scores(sites["observed_change_c"], sites["predicted_change_c"])
    for key in ("observed_mean_c", "predicted_mean_c", "mae_c", "r"):
        assert again[key] == pytest.approx(stats["all"]["model_out_of_fold"][key], abs=2e-4), key
    base = bt.baselines(sites["observed_change_c"])
    assert base["same_average_everywhere_mae_c"] == pytest.approx(stats["all"]["baselines"]["same_average_everywhere_mae_c"], abs=2e-4)
    assert (sites["ha"] >= bt.MIN_SITE_HA).all() and (sites["cells"] >= 1).all()
    assert (sites["noise_low_c"] < sites["observed_change_c"]).all() and (sites["observed_change_c"] < sites["noise_high_c"]).all()
    cells = pd.read_csv(RESULTS / "cells.csv")
    per_site = cells.groupby("site")["observed_change_c"].mean()
    np.testing.assert_allclose(per_site.loc[sites["site"]].to_numpy(), sites["observed_change_c"].to_numpy(), atol=2e-4)
