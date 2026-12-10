"""Offline tests for uhi.air_multicity: synthetic cities, no network and no layout files."""

import numpy as np
import pandas as pd
import pytest

from uhi import air_model_stats as ams
from uhi import air_multicity as mc


def test_training_sets_are_every_combination_smallest_first():
    assert len(mc.training_sets()) == 15             # Zurich, Bern, Freiburg, Biel
    sets = mc.training_sets(("zurich", "bern", "freiburg"))
    assert sets[0] == ("zurich",) and sets[-1] == ("zurich", "bern", "freiburg") and len(sets) == 7


def _city(rng, n, gain):
    """A city whose anomaly is `gain` x the first feature: a bigger gain is a stronger city effect."""
    X = rng.normal(size=(n, len(ams.MODEL_FEATURES))).astype("float32")
    y = gain * X[:, 0] + rng.normal(0, 0.05, n)
    return {"X": {"evening": X, "night": X}, "y": {"evening": y, "night": y}}


def test_evaluate_scores_every_city_outside_the_training_set_and_pooling_tames_the_spread():
    rng = np.random.default_rng(0)
    data = {"zurich": _city(rng, 90, 1.0), "bern": _city(rng, 55, 0.3), "freiburg": _city(rng, 44, 0.3),
            "winterthur": _city(rng, 23, 0.4)}
    scores = mc.evaluate(data, None)
    assert not ((scores["train"].str.contains("zurich")) & (scores["test"] == "zurich")).any()
    assert set(scores["test"]) == {"zurich", "bern", "freiburg", "winterthur"}

    def ratio(train):
        r = scores[(scores["window"] == "night") & (scores["train"] == train) & (scores["test"] == "winterthur")
                   & (scores["model"] == "ridge")]
        return r["spread_ratio"].iloc[0]

    assert ratio("zurich") == pytest.approx(2.5, rel=0.15)          # too strong, like Zurich -> Winterthur
    assert ratio("zurich+bern+freiburg") < ratio("zurich")           # weaker cities pull the slope down
    head = mc.headline(scores, "ridge")
    assert head["night"]["winterthur"]["before_zurich_only"]["spread_ratio"] == pytest.approx(ratio("zurich"))
    assert head["night"]["leave_one_city_out"]["bern"]["trained_on"] == "zurich+freiburg"


def test_vienna_is_scored_on_the_low_stations(monkeypatch):
    rng = np.random.default_rng(1)
    data = {"zurich": _city(rng, 60, 1.0)}
    X = rng.normal(size=(7, len(ams.MODEL_FEATURES))).astype("float32")
    vienna = {"X": X, "obs": {"evening": X[:, 0], "night": X[:, 0]},
              "altitude": np.array([150, 170, 200, 190, 160, 180, 400.0])}
    scores = mc.evaluate(data, vienna, sets=[("zurich",)])
    v = scores[(scores["test"] == "vienna") & (scores["model"] == "ridge")]
    assert (v["n"] == 6).all() and (v["r"] > 0.9).all()


def test_a_city_without_stations_in_a_window_is_left_out_of_that_window():
    rng = np.random.default_rng(2)
    biel = _city(rng, 30, 0.5)
    biel["X"]["evening"], biel["y"]["evening"] = biel["X"]["evening"][:0], biel["y"]["evening"][:0]
    data = {"zurich": _city(rng, 60, 1.0), "biel": biel}
    scores = mc.evaluate(data, None)
    evening = scores[scores["window"] == "evening"]
    assert evening.empty or not (evening["train"].str.contains("biel") | (evening["test"] == "biel")).any()
    night = scores[scores["window"] == "night"]
    assert {"zurich", "biel"} <= set(night["test"])
    assert set(night[night["test"] == "biel"]["train"]) == {"zurich"}
