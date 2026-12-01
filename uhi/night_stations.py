"""Ground truth at night: air temperature between Vienna's stations on hot, calm, clear nights.

Usage (from the repository root):
    python -m uhi.night_stations [--years 2013-2026] [--out results/night_stations]

Station data come from the GeoSphere Austria Data Hub (open, no key, CC BY 4.0),
dataset klima-v2-10min, June-August only, three parameters (air temperature, wind,
sunshine). Meant to run in GitHub Actions (see .github/workflows/analysis.yml);
everything downloaded is cached in data/cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from . import data, layout, night_station_plots, stations as day
from . import night_station_stats as ns
from . import station_stats as ss

PARAMETERS = "tl,ffam,so"  # air temperature 2 m, wind 10 m (arithmetic mean), sunshine seconds
REFERENCE = "Wien Hohe Warte"  # where hot, calm and clear are judged
LOW_ALTITUDE_M = 300.0  # the reference group of #6: stations below this
RINGS_M = (300, 500)
BUILT_COVERS = (layout.ft.BUILDING, layout.ft.ROAD, layout.ft.PAVED, layout.ft.RAIL)
SUMMER_MONTHS = (6, 7, 8)
LAYOUT_COLUMNS = ["green_300m", "built_300m", "built_500m"]


def fetch_year(year: int, ids: list[str], cache: Path) -> pd.DataFrame:
    """June-August of one year for all stations, with the evening before and the morning after
    so that the first day and the last night are complete."""
    path = cache / "night_stations" / f"{year}.csv"
    if not path.exists():
        params = {
            "parameters": PARAMETERS,
            "station_ids": ",".join(ids),
            "start": f"{year}-05-31T20:00",
            "end": f"{year}-09-01T04:00",
            "output_format": "csv",
        }
        resp = requests.get(day.API, params=params, timeout=600)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    return ns.parse_csv(path.read_text())


def built_shares(rows: pd.DataFrame, cache: Path) -> dict[str, dict]:
    """Share of buildings plus sealed or paved surface (roads, paving, rail) within each ring.

    Cut from the Flaechenmehrzweckkarte (FMZK), the base map the model uses, for a small
    box around each station. `rows` has id, x, y (metres, `data.CRS`).
    """
    path = cache / "night_stations" / "built.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for row in rows.itertuples():
        if row.id in done:
            continue
        reach = max(RINGS_M) + 50
        bounds = (row.x - reach, row.y - reach, row.x + reach, row.y + reach)
        geoms = []
        for name in (*layout.SURFACE_LAYERS, layout.BUILDING_LAYER):
            frame = layout.fetch_tile(name, bounds)
            codes = frame["F_KLASSE"].map(layout.FMZK_COVER)
            geoms += [g for g in frame.geometry[codes.isin(BUILT_COVERS)] if g is not None and not g.is_empty]
        built = gpd.GeoSeries(geoms, crs=data.CRS).make_valid().union_all() if geoms else None
        done[row.id] = {}
        for r in RINGS_M:
            disc = Point(row.x, row.y).buffer(r)
            done[row.id][str(r)] = float(disc.intersection(built).area / disc.area) if built else 0.0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(done))
    return done


def day_deviations(low: list[str], scene_csv: Path) -> pd.DataFrame | None:
    """The 09:40 UTC air deviations of #6 (same reference group), from its committed table."""
    if not scene_csv.exists():
        return None
    table = pd.read_csv(scene_csv)
    anom = ss.spatial_anomalies(table[table["station"].isin(low)], "lst_ring_c")
    return anom.rename(columns={"scene": "night", "air_anom_c": "dev_c"})[["night", "station", "dev_c"]]


def _r(v, n=2):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def relations(summary: pd.DataFrame, dev: pd.DataFrame, n_boot: int) -> dict:
    """Median deviation across the low stations against green and built share.

    `summary` is the per-station summary of one window, `dev` the nights behind it.
    """
    y = summary.set_index("name")["median_dev_c"]
    out = {"range_of_medians_c": _r(y.max() - y.min())}
    for col in LAYOUT_COLUMNS:
        x = summary.set_index("name")[col]
        rel = ns.relation(x, y[x.index])
        boot = ns.bootstrap_relation(dev.rename(columns={"name": "station"}), x, n_boot)
        loo = ns.leave_one_out(x, y[x.index])
        out[col] = {
            "slope_c_per_unit_share": _r(rel["slope"]),
            "r": _r(rel["r"]),
            "slope_ci95": [_r(v) for v in boot["slope_ci"]],
            "r_ci95": [_r(v) for v in boot["r_ci"]],
            "leave_one_out_slope_range": [_r(loo["slope"].min()), _r(loo["slope"].max())],
            "leave_one_out_r_range": [_r(loo["r"].min()), _r(loo["r"].max())],
        }
    return out


def separate_station(row: pd.Series, low_altitudes) -> dict:
    """A station outside the group: its median deviation and how much altitude explains."""
    expect = ns.altitude_effect_c(float(row["altitude_m"]), low_altitudes)
    return {
        "median_dev_c": _r(row["median_dev_c"]),
        "altitude_m": float(row["altitude_m"]),
        "expected_from_altitude_c": _r(expect),
        "left_after_altitude_c": _r(row["median_dev_c"] - expect),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", default="2013-2026", help="first-last summer")
    parser.add_argument("--cache", default=Path("data/cache"), type=Path)
    parser.add_argument("--out", default=Path("results/night_stations"), type=Path)
    parser.add_argument("--day-scenes", default=Path("results/stations/station_scene.csv"), type=Path,
                        help="table of the daytime comparison (#6), for the side-by-side")
    parser.add_argument("--n-boot", default=2000, type=int)
    parser.add_argument("--refresh", action="store_true",
                        help="accepted for the workflow; downloads are cached and not repeated")
    args = parser.parse_args()
    first, last = (int(y) for y in args.years.split("-"))
    args.out.mkdir(parents=True, exist_ok=True)

    meta = day.station_metadata(args.cache)
    id_name = dict(zip(meta["id"], meta["name"]))
    raw = pd.concat(
        [fetch_year(y, meta["id"].tolist(), args.cache) for y in range(first, last + 1)],
        ignore_index=True,
    )
    raw["name"] = raw["station"].map(id_name)
    raw = raw.dropna(subset=["name"])
    # Some stations are listed under two ids; keep one series per station and time.
    one = ss.one_series_per_station(
        raw.rename(columns={"time": "scene", "station": "station_id", "name": "station"})
    ).rename(columns={"scene": "time"})
    print(f"Readings: {len(one)} for {one['station'].nunique()} stations, {first}-{last}")

    # Layout around each station
    st = meta.drop_duplicates("name").copy()
    st = st[st["name"].isin(one["station"].unique())].reset_index(drop=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(st["lon"], st["lat"]), crs="EPSG:4326").to_crs(data.CRS)
    st["x"], st["y"] = pts.x.to_numpy(), pts.y.to_numpy()
    st["green_300m"] = day.green_share(pts, args.cache)
    built = built_shares(st, args.cache)
    for r in RINGS_M:
        st[f"built_{r}m"] = [built[i][str(r)] for i in st["id"]]
    st = st.rename(columns={"id": "station_id", "altitude": "altitude_m"})
    low = st.loc[st["altitude_m"] < LOW_ALTITUDE_M, "name"].tolist()
    high = st.loc[st["altitude_m"] >= LOW_ALTITUDE_M, "name"].tolist()
    if len(low) < 4 or REFERENCE not in low:
        raise SystemExit(f"Reference group too small or without {REFERENCE}: {low}")
    print(f"Reference group ({len(low)} below {LOW_ALTITUDE_M:.0f} m): {low}; separate: {high}")
    print(st[["name", "altitude_m", *LAYOUT_COLUMNS]].round(3).to_markdown(index=False))

    # Window means, conditions at the reference station, deviations from the group
    in_summer = lambda night: pd.to_datetime(night).dt.month.isin(SUMMER_MONTHS)  # noqa: E731
    means = ns.window_means(one[["time", "station", "air_c"]], "air_c")
    means = means[in_summer(means["night"])]
    ref = one[one["station"] == REFERENCE]
    lat = float(st.loc[st["name"] == REFERENCE, "lat"].iloc[0])
    cond = ns.night_conditions(ref[["time", "air_c", "wind_ms", "sun_s"]], lat)
    cond = cond[in_summer(cond["night"])].reset_index(drop=True)
    for name in ns.SELECTIONS:
        cond[name] = ns.select(cond, name)
    dev = ns.deviation(means, low).rename(columns={"station": "name"})
    table = dev.merge(cond, on=["night", "window"]).merge(st[["name", "station_id"]], on="name")

    # Summaries for every selection; the first is the main result
    day_dev = day_deviations(low, args.day_scenes)
    stats = {
        "reference_station": REFERENCE,
        "reference_group": low,
        "separate_stations": high,
        "thresholds": {"tmax_c": ns.HOT_TMAX_C, "wind_ms": ns.CALM_WIND_MS, "sun_share": ns.CLEAR_SUN_SHARE},
        "summer_nights_with_data": int(cond["night"].nunique()),
        "nights_per_selection": {
            n: {w: int(cond.loc[cond[n] & (cond["window"] == w), "night"].nunique()) for w in ns.WINDOWS}
            for n in ns.SELECTIONS
        },
        "selections": {},
    }
    low_altitudes = st.loc[st["name"].isin(low), "altitude_m"]
    parts = []
    for name in ns.SELECTIONS:
        sel = table[table[name]]
        s = ns.station_window_summary(sel.rename(columns={"name": "station"}))
        s = s.rename(columns={"station": "name"}).merge(
            st[["name", "station_id", "lon", "lat", "altitude_m", *LAYOUT_COLUMNS]], on="name"
        )
        s["selection"] = name
        parts.append(s)
        block = {}
        for window in ns.WINDOWS:
            sw, dw = s[s["window"] == window], sel[sel["window"] == window]
            if len(sw) < len(low) or dw.empty:
                continue
            sw_low = sw[sw["name"].isin(low)]
            block[window] = {
                "nights": int(dw["night"].nunique()),
                **relations(sw_low, dw[dw["name"].isin(low)], args.n_boot),
                **{h: separate_station(sw[sw["name"] == h].iloc[0], low_altitudes)
                   for h in high if (sw["name"] == h).any()},
            }
        stats["selections"][name] = block
    full = pd.concat(parts, ignore_index=True)

    # The daytime result of #6, with the same reference group and the same layout numbers
    if day_dev is not None:
        dd = day_dev.groupby("station")["dev_c"].median()
        full["day_median_dev_c"] = full["name"].map(dd)
        lay = st[st["name"].isin(low)].set_index("name")
        stats["daytime_0940_utc"] = {
            "overpasses": int(day_dev["night"].nunique()),
            "range_of_medians_c": _r(dd[low].max() - dd[low].min()),
            **{col: {k: _r(v) for k, v in ns.relation(lay[col], dd[lay.index]).items() if k != "n"}
               for col in LAYOUT_COLUMNS},
            "median_dev_c": {k: _r(v) for k, v in dd.items()},
        }

    main_s = full[full["selection"] == ns.MAIN_SELECTION].drop(columns="selection")
    first_cols = ["station_id", "name", "lon", "lat", "altitude_m", "window", "median_dev_c", "q25_c",
                  "q75_c", "n_nights", "green_300m", "built_300m", "built_500m"]
    main_s = main_s[first_cols + [c for c in main_s.columns if c not in first_cols]]
    main_s = main_s.sort_values(["window", "green_300m"], ascending=[True, True]).reset_index(drop=True)
    long = table[["night", "window", "station_id", "name", "air_c", "dev_c", "tmax_c", "wind_ms",
                  "sun_share", *ns.SELECTIONS]]

    long.round(3).to_csv(args.out / "station_night.csv", index=False)
    main_s.round(3).to_csv(args.out / "station_summary.csv", index=False)
    full.round(3).to_csv(args.out / "station_summary_sensitivity.csv", index=False)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    night_station_plots.deviation_per_station(main_s, low, args.out / "deviation_per_station.png")
    night_station_plots.deviation_vs_layout(main_s, low, args.out / "deviation_vs_layout.png")

    print(main_s.round(2).to_markdown(index=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nWrote results to {args.out}/")


if __name__ == "__main__":
    main()
