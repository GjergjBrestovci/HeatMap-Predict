"""Night-time station comparison logic. Pure numpy/pandas: no network, no geo libraries."""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

TZ = "Europe/Vienna"  # local time with daylight saving: CEST in summer, so 20-22 local is 18-20 UTC
# Local hours [start, end) of the two windows.
WINDOWS = {"evening": (20, 22), "night": (2, 4)}
READINGS_PER_WINDOW = 12  # 10-minute readings in two hours
MIN_WINDOW_SHARE = 0.8  # a window mean needs this share of its readings
READINGS_PER_DAY = 144
MIN_DAY_SHARE = 0.9  # a daily maximum or sunshine total needs this share of the day's readings

# Night selection, judged at Hohe Warte, the long-running reference station of the city.
HOT_TMAX_C = 30.0  # daily maximum of the day the evening belongs to (Hitzetag)
CALM_WIND_MS = 3.0  # mean wind at 10 m over the window; above it the air is mixed and sites even out
# Share of the astronomically possible sunshine. A share instead of fixed hours, because the
# day is 16.3 h long in June and 14.4 h at the end of August; 75 % is 12 h on 21 June.
CLEAR_SUN_SHARE = 0.75
SELECTIONS = {
    # name: (minimum daily maximum or None, calm required, clear required)
    "hot_calm_clear": (HOT_TMAX_C, True, True),
    "hot_only": (HOT_TMAX_C, False, False),
    "tmax25_calm_clear": (25.0, True, True),
    "all_summer": (None, False, False),
}
MAIN_SELECTION = "hot_calm_clear"
LAPSE_C_PER_M = 0.0065  # standard atmosphere, for how much of a height difference is altitude


def parse_csv(text: str) -> pd.DataFrame:
    """The API's CSV (columns time, station, tl, ffam, so, ...) as time (UTC), station, air_c,
    wind_ms (arithmetic mean at 10 m) and sun_s (seconds of sunshine in the 10 minutes)."""
    df = pd.read_csv(io.StringIO(text))
    need = {"time": "time", "station": "station", "tl": "air_c", "ffam": "wind_ms", "so": "sun_s"}
    missing = set(need) - set(df.columns)
    if missing:
        raise SystemExit(f"Station CSV lacks {sorted(missing)}; has {list(df.columns)}")
    out = pd.DataFrame(
        {
            "time": pd.to_datetime(df["time"], utc=True),
            "station": df["station"].astype(str),
        }
    )
    for src, dst in need.items():
        if dst not in out:
            out[dst] = pd.to_numeric(df[src], errors="coerce")
    return out


def assign_window(times) -> pd.DataFrame:
    """Window name ("evening", "night" or None) and night label for UTC timestamps.

    The night label is the local date of the evening: the 02:00-04:00 window on the
    11th belongs to the night of the 10th. The conversion uses tz-aware timestamps,
    so the UTC hours of the windows move with daylight saving.
    """
    local = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_convert(TZ)
    hour = local.hour
    window = np.full(len(local), None, dtype=object)
    for name, (start, end) in WINDOWS.items():
        window[(hour >= start) & (hour < end)] = name
    day = local.normalize()
    night_day = pd.DatetimeIndex(np.where(window == "night", day - pd.Timedelta(days=1), day))
    label = pd.Series(night_day.strftime("%Y-%m-%d"), dtype=object)
    label[pd.isna(window)] = None
    return pd.DataFrame({"window": window, "night": label.to_numpy()})


def window_means(readings: pd.DataFrame, col: str, min_readings: int | None = None) -> pd.DataFrame:
    """Mean of `col` per station, night and window, from long 10-minute readings.

    Windows with fewer than `min_readings` valid readings are left out.
    """
    need = min_readings or math.ceil(MIN_WINDOW_SHARE * READINGS_PER_WINDOW)
    d = readings.reset_index(drop=True)
    d = pd.concat([d, assign_window(d["time"])], axis=1)
    d = d.dropna(subset=["window", col])
    g = d.groupby(["night", "window", "station"])[col]
    out = pd.DataFrame({col: g.mean(), "n": g.count()}).reset_index()
    return out[out["n"] >= need].drop(columns="n").reset_index(drop=True)


def possible_sunshine_h(date, lat: float) -> float:
    """Astronomically possible sunshine duration (hours) on `date` at latitude `lat`.

    Sun's upper limb at the horizon (-0.833 degrees, refraction included); no terrain.
    """
    doy = pd.Timestamp(date).day_of_year
    decl = math.radians(23.44) * math.sin(2 * math.pi * (doy - 81) / 365)
    phi = math.radians(lat)
    cos_h = (math.sin(math.radians(-0.833)) - math.sin(phi) * math.sin(decl)) / (
        math.cos(phi) * math.cos(decl)
    )
    return 2 * math.degrees(math.acos(max(-1.0, min(1.0, cos_h)))) / 15.0


def night_conditions(hw: pd.DataFrame, lat: float) -> pd.DataFrame:
    """Per night and window at Hohe Warte: daily maximum, sunshine share, window wind.

    `hw` holds the 10-minute readings of that one station (time, air_c, wind_ms, sun_s).
    The maximum and the sunshine are those of the local day the evening belongs to, for
    both windows (for the night window that is the day before it).
    """
    d = hw.reset_index(drop=True).copy()
    local = d["time"].dt.tz_convert(TZ)
    d["day"] = local.dt.strftime("%Y-%m-%d")
    min_day = math.ceil(MIN_DAY_SHARE * READINGS_PER_DAY)
    g = d.groupby("day")
    daily = pd.DataFrame(
        {
            "tmax_c": g["air_c"].max().where(g["air_c"].count() >= min_day),
            "sun_h": (g["sun_s"].sum() / 3600).where(g["sun_s"].count() >= min_day),
        }
    )
    daily["sun_share"] = [
        h / possible_sunshine_h(day, lat) for day, h in zip(daily.index, daily["sun_h"])
    ]
    wind = window_means(d[["time", "station", "wind_ms"]] if "station" in d else
                        d.assign(station="hw")[["time", "station", "wind_ms"]], "wind_ms")
    wind = wind.drop(columns="station")
    out = wind.merge(daily[["tmax_c", "sun_h", "sun_share"]], left_on="night", right_index=True, how="left")
    return out.sort_values(["night", "window"]).reset_index(drop=True)


def select(cond: pd.DataFrame, selection: str) -> pd.Series:
    """True for the nights and windows of a named selection (see `SELECTIONS`)."""
    tmax_min, calm, clear = SELECTIONS[selection]
    ok = pd.Series(True, index=cond.index)
    if tmax_min is not None:
        ok &= cond["tmax_c"] >= tmax_min
    if calm:
        ok &= cond["wind_ms"] <= CALM_WIND_MS
    if clear:
        ok &= cond["sun_share"] >= CLEAR_SUN_SHARE
    return ok.fillna(False).astype(bool)


def deviation(means: pd.DataFrame, group: list[str], col: str = "air_c") -> pd.DataFrame:
    """Each station's window mean minus the mean of the `group` stations, per night and window.

    Windows where any group station is missing are left out, so that the reference does not
    change with the stations that happen to report.
    """
    wide = means.pivot_table(index=["night", "window"], columns="station", values=col)
    present = [s for s in group if s in wide.columns]
    if len(present) < len(group):
        return pd.DataFrame(columns=["night", "window", "station", "dev_c", col])
    wide = wide.dropna(subset=group)
    ref = wide[group].mean(axis=1)
    out = wide.sub(ref, axis=0).stack().rename("dev_c").reset_index()
    values = wide.stack().rename(col).reset_index()
    out = out.merge(values, on=["night", "window", "station"])
    return out.sort_values(["night", "window", "station"]).reset_index(drop=True)


def station_window_summary(dev: pd.DataFrame) -> pd.DataFrame:
    """Median deviation with quartiles and number of nights per station and window."""
    g = dev.groupby(["station", "window"])["dev_c"]
    out = pd.DataFrame(
        {
            "median_dev_c": g.median(),
            "q25_c": g.quantile(0.25),
            "q75_c": g.quantile(0.75),
            "n_nights": g.count(),
        }
    )
    return out.reset_index()


def relation(x, y) -> dict:
    """Slope of y on x and Pearson r."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.var(x) == 0 or np.var(y) == 0:
        return {"n": int(len(x)), "slope": float("nan"), "r": float("nan")}
    return {
        "n": int(len(x)),
        "slope": float(np.polyfit(x, y, 1)[0]),
        "r": float(np.corrcoef(x, y)[0, 1]),
    }


def bootstrap_relation(dev: pd.DataFrame, x: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    """Uncertainty of the slope and r of median deviation on `x` (indexed by station).

    Nights are resampled with replacement, the same nights for every station, then each
    station's median is taken again and the line refitted. `dev` is for one window.
    """
    wide = dev.pivot_table(index="night", columns="station", values="dev_c").dropna()
    stations = [s for s in x.index if s in wide.columns]
    mat, xs = wide[stations].to_numpy(), x[stations].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    slopes, rs = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(mat), len(mat))
        rel = relation(xs, np.median(mat[pick], axis=0))
        slopes.append(rel["slope"])
        rs.append(rel["r"])
    point = relation(xs, np.median(mat, axis=0))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"nights": int(len(mat)), "slope": point["slope"], "r": point["r"],
            "slope_ci": ci(slopes), "r_ci": ci(rs)}


def leave_one_out(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Slope and r with each station left out in turn (x and y indexed by station)."""
    rows = []
    for s in x.index:
        rest = [t for t in x.index if t != s]
        rows.append({"dropped": s, **{k: v for k, v in relation(x[rest], y[rest]).items() if k != "n"}})
    return pd.DataFrame(rows)


def altitude_effect_c(altitude_m: float, low_altitudes_m) -> float:
    """Expected temperature difference of a station at `altitude_m` against the low group,
    from the standard lapse rate (negative: cooler)."""
    return -LAPSE_C_PER_M * (altitude_m - float(np.mean(low_altitudes_m)))
