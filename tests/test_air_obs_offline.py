"""Offline tests for uhi.air_obs: synthetic frames and tiny in-test fixtures, no network."""

import io
import json

import numpy as np
import pandas as pd
import pytest

from uhi import air_obs as ao

# ---------------------------------------------------------------- parsing

ZURICH_STATIONS = (
    '﻿"locationID","EKoord","NKoord","latDecimal","lonDecimal","masl","streetName"\n'
    '"A10",2678150,1248450,47.38224,8.47355,454,"Friedhofstrasse"\n'
    '"A7",2677937,1250077,47.3969,8.47102,396,"Vulkanstrasse/Juchhof 1"\n'
)


def test_zurich_stations_are_parsed_despite_the_bom():
    st = ao.parse_zurich_stations(ZURICH_STATIONS)
    assert list(st["station_id"]) == ["A10", "A7"]
    assert st.loc[0, "lon"] == pytest.approx(8.47355)
    assert st.loc[0, "elevation_m"] == 454


def test_zurich_temperatures_keep_only_passed_qc_and_the_t_parameter():
    st = ao.parse_zurich_stations(ZURICH_STATIONS)
    raw = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2023-07-01T18:00:00Z", "2023-07-01T18:15:00Z", "2023-07-01T18:30:00Z",
                 "2023-07-01T18:45:00Z", "2023-07-01T19:00:00Z"],
                utc=True,
            ),
            "locationID": ["A10", "A10", "A10", "A7", "A99"],
            "parameter": ["T", "T", "RH", "T", "T"],
            "value": [25.0, 99.0, 50.0, 24.0, 20.0],
            "qc_flag": [0, 4, 0, 0, 0],
            "rc_flag": [1, 1, 1, 1, 1],
        }
    )
    out = ao.parse_zurich_temperatures(raw, st)
    assert list(ao.STANDARD_COLUMNS) == list(out.columns)
    # flagged value, humidity row and unknown station are dropped
    assert list(out["station_id"]) == ["A10", "A7"]
    assert list(out["t_air_c"]) == [25.0, 24.0]
    assert (out["city"] == "Zurich").all() and (out["source"] == "ugz_meteoblue").all()
    assert str(out["timestamp_utc"].dt.tz) == "UTC"


WINTERTHUR_STATIONS = (
    "station_id,station_name,laengengrad,breitengrad,hoehe_in_meter_ueber_meeresspiegel,daten_von,daten_bis\n"
    "2206LH002,Stadel,8.7654,47.5329,468.0,2022-11-01T00:00:00,2026-11-29T00:00:00\n"
    "2206LH003,Graben,8.7309,47.4980,443.0,2022-11-01T00:00:00,2026-11-29T00:00:00\n"
)
WINTERTHUR_DATA = (
    "station_id,zeitstempel_utc,mittelwert_lufttemperatur_grad_celcius,"
    "mittelwert_relative_luftfeuchtigkeit_prozent,mittelwert_globale_sonneneinstrahlung_watt_per_m2\n"
    "2206LH002,2025-07-05T18:00:00,22.5,60,0.0\n"
    "2206LH003,2025-07-05T18:00:00,21.5,62,0.0\n"
    "2206LH003,2025-01-05T18:00:00,1.5,62,0.0\n"
    "2206LH003,2025-07-05T18:10:00,,62,0.0\n"
)


def test_winterthur_files_are_parsed_to_the_standard_table_summer_only():
    st = ao.parse_winterthur_stations(WINTERTHUR_STATIONS)
    out = ao.parse_winterthur_measurements(pd.read_csv(io.StringIO(WINTERTHUR_DATA)), st)
    assert list(out.columns) == list(ao.STANDARD_COLUMNS)
    # January row and the empty value are dropped; time is read as UTC
    assert sorted(out["station_id"]) == ["2206LH002", "2206LH003"]
    assert str(out["timestamp_utc"].dt.tz) == "UTC"
    assert out["timestamp_utc"].dt.month.eq(7).all()
    assert out.set_index("station_id").loc["2206LH003", "elevation_m"] == 443.0


# ---------------------------------------------------------------- QC


def _series(station, values, start="2025-07-05T18:00:00Z", freq="10min"):
    idx = pd.date_range(start, periods=len(values), freq=freq)
    return pd.DataFrame(
        {"source": "s", "city": "C", "station_id": station, "lon": 8.0, "lat": 47.0,
         "elevation_m": 400.0, "timestamp_utc": idx, "t_air_c": values}
    )


def test_gross_range_values_are_removed():
    df = _series("a", [20.0, 80.0, 21.0, -60.0])
    out = ao.qc_raw_sensors(df)
    assert list(out["t_air_c"]) == [20.0, 21.0]


def test_flatliner_runs_are_removed_but_a_normal_series_is_kept():
    wiggly = _series("ok", [20 + 0.1 * (i % 5) for i in range(30)])
    stuck = _series("stuck", [20.0] * 30)
    out = ao.qc_raw_sensors(pd.concat([wiggly, stuck], ignore_index=True))
    assert set(out["station_id"]) == {"ok"}
    assert len(out) == 30


def test_a_short_flat_stretch_is_not_a_flatliner():
    vals = [20.0] * 5 + [20.5, 20.7, 20.4, 20.9, 21.0]
    out = ao.qc_raw_sensors(_series("a", vals))
    assert len(out) == len(vals)


def test_spatial_outliers_are_dropped_against_the_network_median():
    wm = pd.DataFrame(
        {"station_id": list("abcde"), "city": "C", "window": "night", "night": pd.Timestamp("2025-07-05").date(),
         "t_air_c": [20.0, 20.5, 21.0, 21.5, 30.0]}
    )
    out = ao.drop_spatial_outliers(wm, max_dev_c=5.0)
    assert list(out["station_id"]) == list("abcd")


# ---------------------------------------------------------------- weather parsing

SMN_DAILY = (
    "station_abbr;reference_timestamp;tre200d0;tre200dx;tre200dn;sre000d0;sremaxdv\n"
    "SMA;01.07.2023 00:00;24.0;31.2;17.0;800;88\n"
    "SMA;02.07.2023 00:00;20.0;26.0;15.0;;\n"
)
SMN_HOURLY = (
    "station_abbr;reference_timestamp;tre200h0;fkl010h0\n"
    "SMA;01.07.2023 19:00;22.0;1.5\n"
    "SMA;01.07.2023 20:00;21.0;2.5\n"
)


def test_meteoswiss_daily_has_tmax_and_relative_sunshine():
    d = ao.parse_meteoswiss_daily(SMN_DAILY)
    assert d.loc[pd.Timestamp("2023-07-01").date(), "tmax_c"] == pytest.approx(31.2)
    assert d.loc[pd.Timestamp("2023-07-01").date(), "sunshine_rel"] == pytest.approx(0.88)
    assert d.loc[pd.Timestamp("2023-07-01").date(), "sunshine_h"] == pytest.approx(800 / 60)
    assert np.isnan(d.loc[pd.Timestamp("2023-07-02").date(), "sunshine_rel"])


def test_meteoswiss_hourly_is_utc_wind_in_ms():
    h = ao.parse_meteoswiss_hourly(SMN_HOURLY)
    assert list(h["wind_ms"]) == [1.5, 2.5]
    assert h["timestamp_utc"].iloc[0] == pd.Timestamp("2023-07-01T19:00:00Z")


# ---------------------------------------------------------------- local windows and DST


def test_summer_utc_times_fall_into_the_local_windows_and_night_belongs_to_the_evening_date():
    ts = pd.Series(pd.to_datetime(
        ["2023-07-01T18:00:00Z",   # 20:00 CEST, evening of 1 July
         "2023-07-01T19:59:00Z",   # 21:59 CEST, evening
         "2023-07-01T20:00:00Z",   # 22:00 CEST, outside
         "2023-07-02T00:00:00Z",   # 02:00 CEST, night of the evening of 1 July
         "2023-07-02T01:50:00Z",   # 03:50 CEST, night
         "2023-07-02T02:00:00Z"],  # 04:00 CEST, outside
        utc=True))
    lab = ao.label_windows(ts)
    assert list(lab["window"].fillna("-")) == ["evening", "evening", "-", "night", "night", "-"]
    assert lab["night"].iloc[0] == pd.Timestamp("2023-07-01").date()
    assert lab["night"].iloc[3] == pd.Timestamp("2023-07-01").date()
    assert lab["night"].iloc[4] == pd.Timestamp("2023-07-01").date()


def test_windows_follow_the_clock_across_the_dst_change_not_a_fixed_utc_offset():
    # Winter time (UTC+1): 20:00 local is 19:00 UTC. After the spring change (UTC+2) it is 18:00 UTC.
    ts = pd.Series(pd.to_datetime(
        ["2024-03-30T19:00:00Z",   # 20:00 CET -> evening of 30 March
         "2024-03-30T18:00:00Z",   # 19:00 CET -> outside
         "2024-03-31T18:00:00Z",   # 20:00 CEST -> evening of 31 March
         "2024-03-31T19:00:00Z",   # 21:00 CEST -> evening
         "2024-03-31T01:00:00Z",   # 03:00 CEST (clock jumped 02->03 at 01:00 UTC) -> night of 30 March
         "2024-03-31T00:30:00Z"],  # 01:30 CET -> outside
        utc=True))
    lab = ao.label_windows(ts)
    assert list(lab["window"].fillna("-")) == ["evening", "-", "evening", "evening", "night", "-"]
    assert lab["night"].iloc[4] == pd.Timestamp("2024-03-30").date()


# ---------------------------------------------------------------- window means


def _obs_for_night(station, night, window_values, interval="15min", city="C"):
    """Samples of one evening window (18:00 UTC = 20:00 CEST) at the given interval."""
    start = pd.Timestamp(f"{night}T18:00:00Z")
    idx = pd.date_range(start, periods=len(window_values), freq=interval)
    return pd.DataFrame(
        {"source": "s", "city": city, "station_id": station, "lon": 8.0, "lat": 47.0,
         "elevation_m": 400.0, "timestamp_utc": idx, "t_air_c": window_values}
    )


def test_window_mean_is_valid_with_three_quarters_of_the_samples():
    full = _obs_for_night("a", "2023-07-01", [20.0] * 8)            # 8 x 15 min = 2 h
    six = _obs_for_night("b", "2023-07-01", [22.0] * 6)              # 6/8 = 75 %
    five = _obs_for_night("c", "2023-07-01", [24.0] * 5)             # 5/8 = 62 %
    wm = ao.window_means(pd.concat([full, six, five]), interval_min=15)
    assert dict(zip(wm["station_id"], wm["n_samples"])) == {"a": 8, "b": 6}
    assert wm.set_index("station_id").loc["b", "t_air_c"] == pytest.approx(22.0)
    assert set(wm["window"]) == {"evening"}


# ---------------------------------------------------------------- night selection


def _weather(tmax=32.0, sun=0.9, wind=1.0, window="evening", night="2023-07-01"):
    return pd.DataFrame(
        {"city": ["C"], "night": [pd.Timestamp(night).date()], "window": [window],
         "tmax_c": [tmax], "sunshine_rel": [sun], "sunshine_h": [13.0], "wind_ms": [wind]}
    )


def test_a_night_that_is_hot_calm_and_clear_is_selected():
    assert len(ao.select_nights(_weather(), tmax_min_c=30.0)) == 1


@pytest.mark.parametrize(
    "kw",
    [dict(tmax=29.9), dict(sun=0.74), dict(wind=3.1), dict(wind=np.nan)],
)
def test_a_night_failing_one_criterion_is_rejected(kw):
    assert len(ao.select_nights(_weather(**kw), tmax_min_c=30.0)) == 0


def test_thresholds_are_inclusive_at_the_boundary():
    w = _weather(tmax=30.0, sun=0.75, wind=3.0)
    assert len(ao.select_nights(w, tmax_min_c=30.0)) == 1


def test_the_tmax_threshold_is_a_parameter():
    w = _weather(tmax=27.0)
    assert len(ao.select_nights(w, tmax_min_c=30.0)) == 0
    assert len(ao.select_nights(w, tmax_min_c=25.0)) == 1


def test_sunshine_falls_back_to_hours_when_the_relative_value_is_missing():
    w = _weather(sun=np.nan)
    w["sunshine_h"] = 10.5
    assert len(ao.select_nights(w, tmax_min_c=30.0)) == 1
    w["sunshine_h"] = 9.0
    assert len(ao.select_nights(w, tmax_min_c=30.0)) == 0


def test_weather_for_windows_uses_tmax_of_the_evening_date_and_wind_of_the_window():
    daily = ao.parse_meteoswiss_daily(SMN_DAILY)
    # hourly stamps are interval ends: 19:00 and 20:00 UTC cover 18-20 UTC = 20-22 CEST
    hourly = ao.parse_meteoswiss_hourly(SMN_HOURLY)
    w = ao.weather_for_windows(daily, hourly, city="C")
    ev = w[(w["window"] == "evening") & (w["night"] == pd.Timestamp("2023-07-01").date())].iloc[0]
    assert ev["tmax_c"] == pytest.approx(31.2)
    assert ev["wind_ms"] == pytest.approx(2.0)


# ---------------------------------------------------------------- anomalies


def _wm(rows):
    return pd.DataFrame(rows, columns=["source", "city", "station_id", "window", "night", "t_air_c"])


def _d(s):
    return pd.Timestamp(s).date()


def test_anomaly_is_station_minus_the_mean_of_valid_stations():
    wm = _wm([("s", "C", "a", "evening", _d("2023-07-01"), 20.0),
              ("s", "C", "b", "evening", _d("2023-07-01"), 22.0),
              ("s", "C", "c", "evening", _d("2023-07-01"), 24.0)])
    an = ao.night_anomalies(wm, min_valid_share=0.7).set_index("station_id")
    assert an["anomaly_c"].to_dict() == pytest.approx({"a": -2.0, "b": 0.0, "c": 2.0})


def test_a_night_with_too_few_valid_stations_is_skipped():
    # 10 stations are active in 2023 (all have data on 2 July); on 1 July only 6 report.
    rows = []
    for i in range(10):
        rows.append(("s", "C", f"s{i}", "evening", _d("2023-07-02"), 20.0 + i))
    for i in range(6):
        rows.append(("s", "C", f"s{i}", "evening", _d("2023-07-01"), 20.0 + i))
    for i in range(7):
        rows.append(("s", "C", f"s{i}", "evening", _d("2023-07-03"), 20.0 + i))
    an = ao.night_anomalies(_wm(rows), min_valid_share=0.7)
    nights = set(an["night"])
    assert _d("2023-07-01") not in nights          # 6/10 = 60 %
    assert _d("2023-07-02") in nights              # 100 %
    assert _d("2023-07-03") in nights              # 70 % counts


def test_anomalies_are_computed_per_city_and_window():
    wm = _wm([("s", "C", "a", "evening", _d("2023-07-01"), 20.0),
              ("s", "C", "b", "evening", _d("2023-07-01"), 22.0),
              ("s", "C", "a", "night", _d("2023-07-01"), 15.0),
              ("s", "C", "b", "night", _d("2023-07-01"), 15.0),
              ("t", "D", "x", "evening", _d("2023-07-01"), 30.0)])
    an = ao.night_anomalies(wm, min_valid_share=0.7)
    got = {(r.city, r.station_id, r.window): r.anomaly_c for r in an.itertuples()}
    assert got[("C", "a", "evening")] == pytest.approx(-1.0)
    assert got[("C", "a", "night")] == pytest.approx(0.0)
    assert got[("D", "x", "evening")] == pytest.approx(0.0)


# ---------------------------------------------------------------- station summary


def _meta():
    return pd.DataFrame(
        {"source": ["s", "s"], "city": ["C", "C"], "station_id": ["a", "b"],
         "lon": [8.0, 8.1], "lat": [47.0, 47.1], "elevation_m": [400.0, 410.0]}
    )


def test_station_summary_has_median_quartiles_and_counts_and_the_exact_columns():
    nights = pd.date_range("2023-07-01", periods=11).date
    an = pd.DataFrame(
        {"source": "s", "city": "C", "station_id": "a", "window": "night",
         "night": nights, "anomaly_c": np.arange(11, dtype=float)}
    )
    out = ao.station_summary(an, _meta(), min_nights=10)
    assert list(out.columns) == ao.SUMMARY_COLUMNS
    assert ao.SUMMARY_COLUMNS == ["source", "city", "station_id", "lon", "lat", "elevation_m",
                                  "window", "anomaly_c", "q25_c", "q75_c", "n_nights"]
    r = out.iloc[0]
    assert (r["anomaly_c"], r["q25_c"], r["q75_c"], r["n_nights"]) == (5.0, 2.5, 7.5, 11)
    assert r["lon"] == 8.0


def test_stations_with_fewer_than_ten_nights_are_dropped():
    nights = pd.date_range("2023-07-01", periods=9).date
    an = pd.DataFrame(
        {"source": "s", "city": "C", "station_id": "a", "window": "night",
         "night": nights, "anomaly_c": 1.0}
    )
    assert ao.station_summary(an, _meta(), min_nights=10).empty


# ---------------------------------------------------------------- threshold choice


def test_threshold_defaults_to_30_when_both_windows_have_20_nights_else_25():
    counts = {30.0: {"evening": 25, "night": 20}, 25.0: {"evening": 60, "night": 55}}
    assert ao.choose_threshold(counts) == 30.0
    counts[30.0]["night"] = 19
    assert ao.choose_threshold(counts) == 25.0


def test_an_explicit_threshold_wins():
    counts = {30.0: {"evening": 1, "night": 1}, 25.0: {"evening": 1, "night": 1}}
    assert ao.choose_threshold(counts, forced=27.0) == 27.0


# ---------------------------------------------------------------- registry and end to end


def test_a_new_source_is_one_registered_loader():
    reg = {}

    def loader(cache):
        return _series("z", [1.0])

    ao.register_source(
        ao.Source(key="toy", city="Toyville", loader=loader, weather_station="SMA", interval_min=10,
                  meta={"licence": "CC0", "attribution": "me", "urls": ["http://x"], "period": "2020"}),
        registry=reg,
    )
    assert "toy" in reg and reg["toy"].city == "Toyville"
    with pytest.raises(ValueError):
        ao.register_source(reg["toy"], registry=reg)   # duplicate key


def test_the_default_registry_has_the_four_networks():
    assert {s.city for s in ao.SOURCES.values()} == {"Zurich", "Winterthur", "Bern", "Freiburg", "Biel"}
    for s in ao.SOURCES.values():
        assert {"licence", "attribution", "urls", "period"} <= set(s.meta)


def test_run_end_to_end_with_a_toy_source(tmp_path):
    rng = np.random.default_rng(1)
    nights = [d.date() for d in pd.date_range("2023-06-20", periods=12)]
    offsets = {"a": -1.0, "b": 0.0, "c": 1.0, "d": 0.0}
    frames = []
    for night in nights:
        for window, start in (("evening", "18:00"), ("night", "00:00")):
            day = pd.Timestamp(night) + (pd.Timedelta(days=1) if window == "night" else pd.Timedelta(0))
            t0 = pd.Timestamp(f"{day:%Y-%m-%d}T{start}:00Z")
            idx = pd.date_range(t0, periods=8, freq="15min")
            for sid, off in offsets.items():
                frames.append(pd.DataFrame(
                    {"source": "toy", "city": "Toyville", "station_id": sid,
                     "lon": 8.0 + off / 10, "lat": 47.0, "elevation_m": 400.0,
                     "timestamp_utc": idx, "t_air_c": 20 + off + rng.normal(0, 0.01)}))
    obs = pd.concat(frames, ignore_index=True)

    daily = pd.DataFrame(
        {"tmax_c": 32.0, "sunshine_rel": 0.9, "sunshine_h": 13.0},
        index=pd.Index(nights, name="date"),
    )
    hours = pd.date_range("2023-06-20T00:00:00Z", periods=24 * 14, freq="h")
    hourly = pd.DataFrame({"timestamp_utc": hours, "wind_ms": 1.0})

    src = ao.Source(key="toy", city="Toyville", loader=lambda cache: obs, weather_station="SMA",
                    interval_min=15,
                    meta={"licence": "CC0", "attribution": "toy", "urls": ["http://x"], "period": "2023"})
    out = tmp_path / "out"
    ao.run(out=out, cache=tmp_path / "cache", sources={"toy": src},
           weather_loader=lambda station, years, cache: (daily, hourly))

    summary = pd.read_csv(out / "station_anomalies.csv")
    assert list(summary.columns) == ao.SUMMARY_COLUMNS
    a = summary[(summary["station_id"] == "a") & (summary["window"] == "evening")].iloc[0]
    assert a["anomaly_c"] == pytest.approx(-1.0, abs=0.05)   # offsets average 0, so the anomaly is the offset
    assert a["n_nights"] == 12
    assert (out / "nights.csv").exists()
    meta = json.loads((out / "sources.json").read_text())
    assert meta["sources"]["toy"]["licence"] == "CC0"
    assert meta["selection"]["tmax_min_c"] == 25.0   # only 12 nights, fewer than 20


# ---------------------------------------------------------------- FAIRUrbTemp and DWD

SEF_TEXT = (
    "SEF\t1.0.0\nID\tCHE_BRN_log_45\nName\tCHE_BRN_Zytglogge\nLat\t46.9483\nLon\t7.4474\nAlt\tNA\n"
    "Source\tUniversity of Bern\nLink\thttps://boris.unibe.ch/161882/\nVbl\tta\nStat\tpoint\nUnits\t°C\n"
    "Meta\tURBNET Project |qc = gross_errors\n"
    "Year\tMonth\tDay\tHour\tMinute\tPeriod\tValue\tMeta\n"
    "2019\t05\t31\t22\t00\t0\t 8.58\torig.time=2019-06-01 00:00:00 I \n"
    "2019\t06\t30\t22\t00\t0\t 21.50\torig.time=2019-07-01 00:00:00 I \n"
    "2019\t06\t30\t22\t10\t0\t   NA\torig.time=2019-07-01 00:10:00 I \n"
    "2019\t07\t01\t00\t20\t0\t 20.25\torig.time=2019-07-01 02:20:00 I \n"
)


def test_sef_header_and_utc_values_summer_only_without_failed_values():
    header, df = ao.parse_sef(io.StringIO(SEF_TEXT))
    assert header["ID"] == "CHE_BRN_log_45" and header["Lat"] == "46.9483"
    assert list(df["t_air_c"]) == [21.5, 20.25]                      # May and the NA row are gone
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2019-06-30T22:00:00Z")


def test_fairurbtemp_zip_reads_only_the_qc_folder(tmp_path):
    import zipfile

    path = tmp_path / "city.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("X//SEF_output/QC/Log_45_AirTemp_10min_UTC.tsv", SEF_TEXT)
        zf.writestr("X//SEF_output/RAW/Log_45_AirTemp_10min_UTC.tsv", SEF_TEXT.replace("21.50", "99.0"))
    df = ao.parse_fairurbtemp_zip(path, "fairurbtemp_bern", "Bern")
    assert list(df.columns) == ao.STANDARD_COLUMNS
    assert len(df) == 2 and df["t_air_c"].max() == 21.5
    assert df["station_id"].iloc[0] == "CHE_BRN_log_45" and np.isnan(df["elevation_m"].iloc[0])
    assert df["lon"].iloc[0] == pytest.approx(7.4474)


def test_bern_and_freiburg_are_registered_with_their_weather():
    assert ao.SOURCES["fairurbtemp_bern"].weather_station == "BER"
    fr = ao.SOURCES["fairurbtemp_freiburg"]
    assert fr.weather_loader is ao.load_dwd_weather and fr.interval_min == 1
    for s in (ao.SOURCES["fairurbtemp_bern"], fr):
        assert "CC BY 4.0" in s.meta["licence"] and "10.48620/93247" in s.meta["attribution"]


def test_possible_sunshine_is_about_16_hours_at_midsummer_in_freiburg():
    h = ao.possible_sunshine_h([pd.Timestamp("2023-06-21"), pd.Timestamp("2023-08-31")], 48.0)
    assert h[0] == pytest.approx(16.0, abs=0.3) and 13.0 < h[1] < 14.0


def test_dwd_daily_has_tmax_and_sunshine_relative_to_day_length():
    text = ("STATIONS_ID;MESS_DATUM;QN_3;  FX;  FM;QN_4; RSK;RSKF; SDK;SHK_TAG;  NM; VPM;  PM; TMK; UPM; TXK; TNK; TGK;eor\n"
            "       1443;20230621;   10;  14.8;   4.4;    9;  0.0;   6;   14.000;   0;   6.0;  12.2;  990.80;   16.1;   67.00;   31.3;   11.1;    7.0;eor\n"
            "       1443;20230622;   10;  14.8;   4.4;    9;  0.0;   6;   -999;   0;   6.0;  12.2;  990.80;   16.1;   67.00;   -999;   11.1;    7.0;eor\n")
    d = ao.parse_dwd_daily(text, 48.0)
    first = d.loc[pd.Timestamp("2023-06-21").date()]
    assert first["tmax_c"] == 31.3 and first["sunshine_h"] == 14.0
    assert first["sunshine_rel"] == pytest.approx(14.0 / 16.0, abs=0.02)
    assert d.iloc[1].isna().all()


def test_dwd_hourly_wind_is_utc():
    text = "STATIONS_ID;MESS_DATUM;QN_3;   F;   D;eor\n       1443;2023070100;   10;   1.4; 210;eor\n       1443;2023070101;   10;-999; 210;eor\n"
    h = ao.parse_dwd_hourly_wind(text)
    assert h["timestamp_utc"].iloc[0] == pd.Timestamp("2023-07-01T00:00:00Z")
    assert h["wind_ms"].iloc[0] == 1.4 and np.isnan(h["wind_ms"].iloc[1])


def test_a_source_with_its_own_weather_loader_uses_it(tmp_path):
    nights = [d.date() for d in pd.date_range("2023-06-20", periods=12)]
    frames = []
    for night in nights:
        t0 = pd.Timestamp(f"{night:%Y-%m-%d}T18:00:00Z")
        for sid, off in {"a": -1.0, "b": 1.0}.items():
            frames.append(pd.DataFrame({"source": "toy", "city": "Toyville", "station_id": sid, "lon": 8.0, "lat": 47.0,
                                        "elevation_m": 400.0, "timestamp_utc": pd.date_range(t0, periods=8, freq="15min"),
                                        "t_air_c": 20 + off}))
    obs = pd.concat(frames, ignore_index=True)
    daily = pd.DataFrame({"tmax_c": 32.0, "sunshine_rel": 0.9, "sunshine_h": 13.0}, index=pd.Index(nights, name="date"))
    hourly = pd.DataFrame({"timestamp_utc": pd.date_range("2023-06-20T00:00:00Z", periods=24 * 14, freq="h"), "wind_ms": 1.0})
    called = []

    def own(station, years, cache):
        called.append(station)
        return daily, hourly

    def default(station, years, cache):
        raise AssertionError("the default weather loader must not be used")

    src = ao.Source(key="toy", city="Toyville", loader=lambda cache: obs, weather_station="01443", interval_min=15,
                    weather_loader=own, meta={"licence": "CC0", "attribution": "t", "urls": [], "period": "2023"})
    summary = ao.run(out=tmp_path / "out", cache=tmp_path / "c", sources={"toy": src}, weather_loader=default)
    assert called == ["01443"]
    assert set(summary[summary["window"] == "evening"]["station_id"]) == {"a", "b"}
