"""The night-time station comparison on synthetic data. No network, no real data."""

import numpy as np
import pandas as pd
import pytest

from uhi import night_station_stats as ns

LOW = ["A", "B", "C", "D", "E", "F"]


def _utc(*stamps):
    return pd.to_datetime(list(stamps), utc=True)


def _names(out):
    """Window names with None where a time is in no window (pandas stores that as NaN)."""
    return [w if isinstance(w, str) else None for w in out["window"]]


def test_windows_follow_local_time_in_summer():
    # CEST = UTC+2: 20-22 local is 18-20 UTC, 02-04 local is 00-02 UTC
    t = _utc("2021-07-10T17:50", "2021-07-10T18:00", "2021-07-10T19:50", "2021-07-10T20:00",
             "2021-07-11T00:00", "2021-07-11T01:50", "2021-07-11T02:00")
    out = ns.assign_window(t)
    assert _names(out) == [None, "evening", "evening", None, "night", "night", None]


def test_windows_follow_local_time_in_winter():
    # CET = UTC+1: the same UTC hours are one local hour earlier, so 18:00 UTC is 19:00 local
    t = _utc("2021-01-10T18:00", "2021-01-10T19:00", "2021-01-10T20:50", "2021-01-10T21:00")
    out = ns.assign_window(t)
    assert _names(out) == [None, "evening", "evening", None]


def test_windows_switch_at_the_dst_change():
    # Clocks go forward on 2021-03-28: 19:00 UTC is 20:00 local before and 21:00 local after
    before = ns.assign_window(_utc("2021-03-27T19:00"))
    after = ns.assign_window(_utc("2021-03-28T19:00"))
    assert before["window"].iloc[0] == "evening"
    assert after["window"].iloc[0] == "evening"
    assert _names(ns.assign_window(_utc("2021-03-27T18:00"))) == [None]
    assert ns.assign_window(_utc("2021-03-28T18:00"))["window"].iloc[0] == "evening"


def test_night_belongs_to_the_evening_before():
    t = _utc("2021-07-10T18:30", "2021-07-11T00:30")  # 20:30 on the 10th, 02:30 on the 11th
    out = ns.assign_window(t)
    assert out["night"].tolist() == ["2021-07-10", "2021-07-10"]


def _readings(station, start_utc, values, col="air_c"):
    t = pd.date_range(start_utc, periods=len(values), freq="10min", tz="UTC")
    return pd.DataFrame({"time": t, "station": station, col: values})


def test_window_means_need_enough_readings():
    full = _readings("A", "2021-07-10T18:00", [20.0] * 6 + [22.0] * 6)  # 12 readings
    sparse = _readings("B", "2021-07-10T18:00", [20.0] * 5 + [np.nan] * 7)
    out = ns.window_means(pd.concat([full, sparse]), "air_c", min_readings=10)
    assert out["station"].tolist() == ["A"]
    assert out["air_c"].iloc[0] == pytest.approx(21.0)
    assert out["window"].iloc[0] == "evening" and out["night"].iloc[0] == "2021-07-10"


def test_possible_sunshine_matches_vienna_day_lengths():
    assert ns.possible_sunshine_h("2021-06-21", 48.25) == pytest.approx(16.2, abs=0.3)
    assert ns.possible_sunshine_h("2021-12-21", 48.25) == pytest.approx(8.1, abs=0.3)


def _hohe_warte(day_max, sun_s_per_reading, wind, date="2021-07-10"):
    """One local day (CEST) of 10-minute readings at Hohe Warte, plus the following night."""
    start = pd.Timestamp(date, tz="Europe/Vienna").tz_convert("UTC")
    t = pd.date_range(start, periods=144 * 2, freq="10min", tz="UTC")
    air = np.full(len(t), 22.0)
    air[60] = day_max
    return pd.DataFrame({"time": t, "station": "Hohe Warte", "air_c": air,
                         "wind_ms": wind, "sun_s": sun_s_per_reading})


def test_conditions_and_selection_hot_calm_clear():
    # Local day: sunshine in every reading from 05:00 to 20:00 is about 15 h = 93 % of 16.2 h
    hw = _hohe_warte(32.0, 0.0, 1.5)
    local = hw["time"].dt.tz_convert("Europe/Vienna")
    hw["sun_s"] = np.where((local.dt.hour >= 5) & (local.dt.hour < 20), 600.0, 0.0)
    cond = ns.night_conditions(hw, lat=48.25)
    row = cond[(cond["night"] == "2021-07-09") | (cond["night"] == "2021-07-10")]
    evening = cond[(cond["night"] == "2021-07-10") & (cond["window"] == "evening")].iloc[0]
    assert evening["tmax_c"] == pytest.approx(32.0)
    assert evening["sun_share"] == pytest.approx(15 / 16.2, abs=0.03)
    assert evening["wind_ms"] == pytest.approx(1.5)
    assert len(row) >= 2
    sel = ns.select(cond, "hot_calm_clear")
    assert sel[(cond["night"] == "2021-07-10") & (cond["window"] == "evening")].all()


@pytest.mark.parametrize(
    "tmax, wind, sun, expected",
    [
        (32.0, 1.5, 600.0, True),
        (28.0, 1.5, 600.0, False),  # not hot
        (32.0, 5.0, 600.0, False),  # windy
        (32.0, 1.5, 100.0, False),  # cloudy
    ],
)
def test_selection_thresholds(tmax, wind, sun, expected):
    hw = _hohe_warte(tmax, sun, wind)
    cond = ns.night_conditions(hw, lat=48.25)
    row = cond[(cond["night"] == "2021-07-10") & (cond["window"] == "evening")]
    assert bool(ns.select(cond, "hot_calm_clear")[row.index[0]]) is expected


def test_sensitivity_selections():
    hw = _hohe_warte(27.0, 600.0, 1.5)  # warm but not hot, sunny all day, calm
    cond = ns.night_conditions(hw, lat=48.25)
    i = cond[(cond["night"] == "2021-07-10") & (cond["window"] == "evening")].index[0]
    assert not ns.select(cond, "hot_calm_clear")[i]
    assert ns.select(cond, "tmax25_calm_clear")[i]
    assert ns.select(cond, "all_summer")[i]


def _means(rows):
    return pd.DataFrame(rows, columns=["night", "window", "station", "air_c"])


def test_deviation_from_the_low_station_group():
    rows = [("2021-07-10", "night", s, 20.0 + i) for i, s in enumerate(LOW)]  # mean 22.5
    rows.append(("2021-07-10", "night", "H", 18.0))  # hill station, not in the group
    dev = ns.deviation(_means(rows), LOW).set_index("station")["dev_c"]
    assert dev["A"] == pytest.approx(-2.5)
    assert dev["F"] == pytest.approx(2.5)
    assert dev["H"] == pytest.approx(-4.5)  # against the mean of the six, not of seven


def test_deviation_skips_nights_with_a_missing_group_member():
    rows = [("2021-07-10", "night", s, 20.0) for s in LOW[:5]]
    assert ns.deviation(_means(rows), LOW).empty


def test_summary_median_quartiles_and_count():
    dev = pd.DataFrame({"night": [f"n{i}" for i in range(5)], "window": "night",
                        "station": "A", "dev_c": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = ns.station_window_summary(dev).iloc[0]
    assert (out["median_dev_c"], out["q25_c"], out["q75_c"], out["n_nights"]) == (3.0, 2.0, 4.0, 5)


def test_relation_slope_and_r():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    out = ns.relation(x, 2.0 * x - 1.0)
    assert out["slope"] == pytest.approx(2.0)
    assert out["r"] == pytest.approx(1.0)
    assert out["n"] == 6


def test_bootstrap_interval_contains_a_real_effect_and_zero_when_none():
    rng = np.random.default_rng(1)
    share = pd.Series(np.linspace(0.05, 0.6, 6), index=LOW)
    nights = [f"n{i}" for i in range(80)]

    def table(effect):
        rows = []
        for n in nights:
            noise = rng.normal(0, 0.3, 6)
            for s, e in zip(LOW, noise):
                rows.append((n, "night", s, -effect * (share[s] - share.mean()) + e))
        return pd.DataFrame(rows, columns=["night", "window", "station", "dev_c"])

    real = ns.bootstrap_relation(table(3.0), share, n_boot=300, seed=0)
    none = ns.bootstrap_relation(table(0.0), share, n_boot=300, seed=0)
    assert real["slope_ci"][1] < 0  # cooler with more green, interval clear of zero
    assert none["slope_ci"][0] < 0 < none["slope_ci"][1]


def test_leave_one_station_out_gives_one_slope_per_station():
    x = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], index=LOW)
    y = pd.Series([1.0, 0.8, 0.5, 0.4, 0.1, -0.2], index=LOW)
    out = ns.leave_one_out(x, y)
    assert set(out["dropped"]) == set(LOW)
    assert (out["slope"] < 0).all()


def test_parse_geosphere_csv():
    text = (
        "time,station,tl,ffam,so,substation\n"
        "2021-07-10T18:00+00:00,105,24.5,1.2,0.0,105\n"
        "2021-07-10T18:10+00:00,105,,1.4,,105\n"
    )
    out = ns.parse_csv(text)
    assert out["station"].tolist() == ["105", "105"]
    assert out["air_c"].iloc[0] == 24.5 and np.isnan(out["air_c"].iloc[1])
    assert out["wind_ms"].iloc[1] == 1.4 and out["sun_s"].iloc[0] == 0.0
    assert str(out["time"].dt.tz) == "UTC"


def test_parse_geosphere_csv_reports_missing_columns():
    with pytest.raises(SystemExit, match="lacks"):
        ns.parse_csv("time,station,tl\n")
