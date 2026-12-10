"""Air-temperature observations from open street-level networks, as a training target.

Usage (from the repository root):
    python -m uhi.air_obs [--out results/air_obs] [--cache data/cache/air] [--tmax 30]

For the evening (20-22 local) and the night (02-04 local) of hot, calm, clear summer
days, every station of a city network gets one number per window: how much warmer or
cooler its 2 m air is than the city mean, as the median over the selected nights.
That anomaly is the target of the night-time air-temperature model.

Sources (open, no account, no key):
    Zurich      UGZ / meteoblue street network, 15-min, ~90 stations, 2019-2026 (CC0).
    Winterthur  city MeteoHelix network, 10-min, ~25 stations, 2023-2026 (raw data,
                so QC is done here: gross range, flatliners, spatial outliers).
    Bern        University of Bern logger network, 10-min, ~55 stations, 2019-2022, from the
    Biel        University of Bern logger network in Biel/Bienne, 10-min, ~39 stations, 2023 only;
    Freiburg    FAIRUrbTemp compilation (CC BY 4.0, Amini et al.); University of Freiburg
                street-light network, 1-min, ~40 stations, 2022-2023, same compilation. Its
                QC version is used (values that failed its seven checks are NA there).
    Weather     MeteoSwiss open data (CC BY 4.0): Zurich/Fluntern (SMA) for Zurich;
                Aadorf/Taenikon (TAE, about 13 km from Winterthur, has Tmax, sunshine
                and wind) for Winterthur; Bern/Zollikofen (BER) for Bern; Grenchen (GRE, ~10 km) for Biel. DWD open data
                (CC BY 4.0) for Freiburg: station 1443 Freiburg, inside the network.

Night selection (named constants below): daily Tmax >= TMAX_DEFAULT_C on the day the
evening belongs to (for 02-04, the day before), mean wind <= CALM_WIND_MS over the window,
sunshine >= CLEAR_SUNSHINE_REL of the possible duration that day. Zurich is cooler than
Vienna, so the counts are also made at TMAX_FALLBACK_C; the default is 30 if Zurich has
at least MIN_QUALIFYING_NIGHTS in both windows, else 25. The choice is logged and written
to sources.json. A night counts for a city only if at least MIN_CITY_VALID_SHARE of its
stations (those with any valid window that year) have a valid window mean.

Adding a source
---------------
A source is one loader plus a metadata dict, registered in SOURCES:

    def load_vienna_crowd(cache: Path) -> pd.DataFrame:
        # return the standard long table, STANDARD_COLUMNS:
        # source, city, station_id, lon, lat, elevation_m, timestamp_utc (tz-aware UTC),
        # t_air_c (degrees Celsius, 2 m air); summer months only; already QC'd
        ...

    register_source(Source(
        key="vienna_crowd", city="Vienna", loader=load_vienna_crowd,
        weather_station="HOHE", interval_min=60,          # sample spacing for the 75 % rule
        outlier_c=5.0,                                      # optional spatial-outlier QC
        meta={"licence": ..., "attribution": ..., "urls": [...], "period": ...}))

ECOSTRESS pixels as pseudo-stations work the same way: one row per pixel and overpass with
the pixel centre as lon/lat and the pixel id as station_id. The weather station is a key of
the MeteoSwiss open data (lower case in the URL); other weather sources can replace
load_weather. Everything after the loader (windows, selection, anomalies, outputs) is shared.

Downloads are cached in data/cache/air (delete a file there to fetch it again).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("uhi.air_obs")

# ---- windows and selection thresholds ------------------------------------------------
LOCAL_TZ = "Europe/Zurich"
WINDOWS = {"evening": (20, 22), "night": (2, 4)}  # local hours [start, end)
SUMMER_MONTHS = (6, 7, 8)
MIN_WINDOW_COVERAGE = 0.75  # share of the expected samples needed for a window mean
MIN_CITY_VALID_SHARE = 0.70  # share of the city's stations valid for a night to count
MIN_NIGHTS = 10  # nights per station and window to keep the station
TMAX_DEFAULT_C = 30.0
TMAX_FALLBACK_C = 25.0
MIN_QUALIFYING_NIGHTS = 20  # per window in Zurich, to keep TMAX_DEFAULT_C
REFERENCE_CITY = "Zurich"
CALM_WIND_MS = 3.0
CLEAR_SUNSHINE_REL = 0.75  # of the possible sunshine duration
CLEAR_SUNSHINE_H_FALLBACK = 10.0  # hours, when the relative value is missing
# ---- QC of raw sensors ---------------------------------------------------------------
GROSS_RANGE_C = (-30.0, 50.0)
FLATLINER_SAMPLES = 12  # identical readings in a row (2 h at 10 min) are a stuck sensor
FLATLINER_GAP = pd.Timedelta(hours=1)  # a longer gap ends a run
SPATIAL_OUTLIER_C = 5.0  # |window mean - network median|

STANDARD_COLUMNS = ["source", "city", "station_id", "lon", "lat", "elevation_m", "timestamp_utc", "t_air_c"]
SUMMARY_COLUMNS = ["source", "city", "station_id", "lon", "lat", "elevation_m", "window",
                   "anomaly_c", "q25_c", "q75_c", "n_nights"]

ZURICH_STATIONS_URL = ("https://data.stadt-zuerich.ch/dataset/ugz_stadtklima_zuerich_messorte_messnetz_meteoblue/"
                       "download/ugz_stadtklima_zuerich_messorte_messnetz_meteoblue.csv")
ZURICH_DATA_URL = ("https://data.stadt-zuerich.ch/dataset/ugz_stadtklima_zuerich_temperaturmessungen_messnetz_meteoblue/"
                   "download/ugz_stadtklima_zuerich_temperaturmessungen_messnetz_meteoblue_2019-aktuell.parquet")
CATALOGUE_URL = "https://www.web.statistik.zh.ch/ogd/daten/zhweb.json"
WINTERTHUR_ID = "2142@stadt-winterthur"
WINTERTHUR_YEARS = range(2023, 2027)  # the network started in November 2022: no summer in 2022
SMN_BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
# FAIRUrbTemp (Amini et al. 2026, Sci. Data, doi:10.1038/s41597-026-06804-4; data doi:10.48620/93247,
# CC BY 4.0). The figshare mirror serves the same files without the BORIS portal's browser check.
FIGSHARE_FILE = "https://ndownloader.figshare.com/files/{}"
FAIRURBTEMP_FILES = {"bern": 57457048, "freiburg": 57457066, "biel": 57457030}  # QualityControl..._SEF_output.zip
FAIRURBTEMP_DOI = "https://doi.org/10.48620/93247"
FAIRURBTEMP_CITATION = ("Amini, S. et al. (2026): Comprehensive compilation and quality assessment of street-level "
                        "urban air temperature measurements across European networks. Scientific Data, "
                        "doi:10.1038/s41597-026-06804-4; dataset doi:10.48620/93247 (CC BY 4.0)")
SEF_HEADER_LINES = 12  # "SEF 1.0.0" ... "Meta"; the column names follow
DWD_BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate"

DOWNLOADED: list[tuple[str, int]] = []  # (url, bytes) of this process, for reporting


# ---- downloading --------------------------------------------------------------------


def download(url: str, dest: Path) -> Path:
    """Stream url to dest (via a temporary file), following redirects; log the size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    size = 0
    with requests.get(url, stream=True, timeout=300, allow_redirects=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                size += len(chunk)
    tmp.replace(dest)
    DOWNLOADED.append((url, size))
    log.info("downloaded %s (%.1f MB)", url, size / 1e6)
    return dest


# ---- parsing of the sources ----------------------------------------------------------


def summer_only(df: pd.DataFrame, col: str = "timestamp_utc") -> pd.DataFrame:
    return df[df[col].dt.month.isin(SUMMER_MONTHS)]


def parse_zurich_stations(text: str) -> pd.DataFrame:
    import io

    df = pd.read_csv(io.StringIO(text.lstrip("﻿")), dtype={"locationID": str})
    return pd.DataFrame(
        {"station_id": df["locationID"], "lon": df["lonDecimal"].astype(float),
         "lat": df["latDecimal"].astype(float), "elevation_m": df["masl"].astype(float)}
    )


def parse_zurich_temperatures(raw: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """UGZ long table (timestamp, locationID, parameter, value, qc_flag) as the standard table.

    Keeps parameter "T", qc_flag == 0 (passed) and finite values, in summer months.
    """
    df = raw[(raw["parameter"] == "T") & (raw["qc_flag"] == 0) & raw["value"].notna()]
    df = pd.DataFrame(
        {"station_id": df["locationID"].astype(str).to_numpy(),
         "timestamp_utc": pd.to_datetime(df["timestamp"], utc=True).to_numpy(),
         "t_air_c": df["value"].astype(float).to_numpy()}
    )
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = summer_only(df).merge(stations, on="station_id", how="inner")
    df["source"], df["city"] = "ugz_meteoblue", "Zurich"
    return df[STANDARD_COLUMNS].reset_index(drop=True)


def parse_winterthur_stations(text: str) -> pd.DataFrame:
    import io

    df = pd.read_csv(io.StringIO(text), dtype={"station_id": str})
    return pd.DataFrame(
        {"station_id": df["station_id"], "lon": df["laengengrad"].astype(float),
         "lat": df["breitengrad"].astype(float),
         "elevation_m": df["hoehe_in_meter_ueber_meeresspiegel"].astype(float)}
    )


def parse_winterthur_measurements(raw: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Winterthur's yearly file (UTC time, air temperature) as the standard table, summer only."""
    df = pd.DataFrame(
        {"station_id": raw["station_id"].astype(str).to_numpy(),
         "timestamp_utc": pd.to_datetime(raw["zeitstempel_utc"], utc=True).to_numpy(),
         "t_air_c": pd.to_numeric(raw["mittelwert_lufttemperatur_grad_celcius"], errors="coerce").to_numpy()}
    )
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = summer_only(df.dropna(subset=["t_air_c"])).merge(stations, on="station_id", how="inner")
    df["source"], df["city"] = "winterthur_meteohelix", "Winterthur"
    return df[STANDARD_COLUMNS].reset_index(drop=True)


def qc_raw_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """Gross range and flatliners (runs of FLATLINER_SAMPLES identical readings) removed."""
    lo, hi = GROSS_RANGE_C
    df = df[df["t_air_c"].between(lo, hi)]
    df = df.sort_values(["station_id", "timestamp_utc"])
    same_station = df["station_id"].eq(df["station_id"].shift())
    same_value = df["t_air_c"].round(1).eq(df["t_air_c"].round(1).shift())
    close = df["timestamp_utc"].diff() <= FLATLINER_GAP
    run_id = (~(same_station & same_value & close)).cumsum()
    run_len = df.groupby(run_id)["t_air_c"].transform("size")
    return df[run_len < FLATLINER_SAMPLES].reset_index(drop=True)


def drop_spatial_outliers(wm: pd.DataFrame, max_dev_c: float = SPATIAL_OUTLIER_C) -> pd.DataFrame:
    """Window means more than max_dev_c from the median of the city that night and window."""
    med = wm.groupby(["city", "window", "night"])["t_air_c"].transform("median")
    return wm[(wm["t_air_c"] - med).abs() <= max_dev_c]


# ---- the loaders ---------------------------------------------------------------------


def load_zurich(cache: Path) -> pd.DataFrame:
    summer = cache / "zurich_summer.parquet"
    if summer.exists():
        return pd.read_parquet(summer)
    stations_csv = cache / "zurich_stations.csv"
    if not stations_csv.exists():
        download(ZURICH_STATIONS_URL, stations_csv)
    stations = parse_zurich_stations(stations_csv.read_text(encoding="utf-8"))
    raw_path = cache / "zurich_T.parquet"
    if not raw_path.exists():
        download(ZURICH_DATA_URL, raw_path)
    raw = pd.read_parquet(raw_path, filters=[("qc_flag", "==", 0), ("parameter", "==", "T")])
    months = raw["timestamp"].str.slice(5, 7).astype(int)
    out = parse_zurich_temperatures(raw[months.isin(SUMMER_MONTHS)], stations)
    out.to_parquet(summer)
    return out


def winterthur_resources(cache: Path) -> dict[str, str]:
    """Resource title -> download URL of the Winterthur dataset, from the canton's catalogue."""
    path = cache / "winterthur_resources.json"
    if not path.exists():
        resp = requests.get(CATALOGUE_URL, timeout=300)
        resp.raise_for_status()
        DOWNLOADED.append((CATALOGUE_URL, len(resp.content)))
        entry = next(d for d in resp.json()["dataset"] if d.get("identifier") == WINTERTHUR_ID)
        urls = {r["title"]: r.get("downloadUrl") or r.get("accessUrl") for r in entry["distribution"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(urls, indent=1))
    return json.loads(path.read_text())


def load_winterthur(cache: Path) -> pd.DataFrame:
    res = winterthur_resources(cache)
    st_csv = cache / "winterthur_stations.csv"
    if not st_csv.exists():
        download(res["Standorte-Stationen"], st_csv)
    stations = parse_winterthur_stations(st_csv.read_text(encoding="utf-8"))
    parts = []
    for year in WINTERTHUR_YEARS:
        summer = cache / f"winterthur_{year}_summer.parquet"
        if not summer.exists():
            title = f"Messdaten_{year}"
            if title not in res:
                log.warning("Winterthur: no resource %s", title)
                continue
            raw_csv = download(res[title], cache / f"winterthur_{year}_raw.csv")
            usecols = ["station_id", "zeitstempel_utc", "mittelwert_lufttemperatur_grad_celcius"]
            raw = pd.read_csv(raw_csv, usecols=usecols, dtype={"station_id": str})
            parse_winterthur_measurements(raw, stations).to_parquet(summer)
            raw_csv.unlink()  # only the summer part is kept
        parts.append(pd.read_parquet(summer))
    return qc_raw_sensors(pd.concat(parts, ignore_index=True))


def parse_sef(fh) -> tuple[dict, pd.DataFrame]:
    """One Station Exchange Format file (text handle): its header and (timestamp_utc, t_air_c), summer only.

    The time columns of FAIRUrbTemp's files are UTC (the local time is kept in the Meta column);
    values that failed its quality control are NA and are dropped here.
    """
    header = {}
    for _ in range(SEF_HEADER_LINES):
        key, _, value = fh.readline().rstrip("\r\n").partition("\t")
        header[key] = value.strip()
    import io

    # pandas may rewind a handle it is given, so the rest of the file is passed as a new one
    df = pd.read_csv(io.StringIO(fh.read()), sep="\t", usecols=["Year", "Month", "Day", "Hour", "Minute", "Value"],
                     na_values=["NA"], skipinitialspace=True)
    df = df[df["Month"].isin(SUMMER_MONTHS)].dropna(subset=["Value"])
    ts = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]]
                        .set_axis(["year", "month", "day", "hour", "minute"], axis=1), utc=True)
    return header, pd.DataFrame({"timestamp_utc": ts.to_numpy(), "t_air_c": df["Value"].astype(float).to_numpy()}
                                ).assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))


def _header_float(header: dict, key: str) -> float:
    try:
        return float(header.get(key, ""))
    except ValueError:
        return float("nan")


def parse_fairurbtemp_zip(path: Path, source: str, city: str) -> pd.DataFrame:
    """The QC files of one FAIRUrbTemp city archive as the standard table (summer, passed values only)."""
    import io
    import zipfile

    parts = []
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if "/QC/" in m and m.endswith(".tsv")]
        for name in sorted(members):
            with zf.open(name) as raw:
                header, df = parse_sef(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            if df.empty:
                continue
            df["station_id"] = header.get("ID") or Path(name).stem
            df["lon"], df["lat"] = _header_float(header, "Lon"), _header_float(header, "Lat")
            df["elevation_m"] = _header_float(header, "Alt")
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["source"], out["city"] = source, city
    return out[STANDARD_COLUMNS]


def load_fairurbtemp(city_key: str, city: str, cache: Path) -> pd.DataFrame:
    summer = cache / f"fairurbtemp_{city_key}_summer.parquet"
    if summer.exists():
        return pd.read_parquet(summer)
    zpath = download(FIGSHARE_FILE.format(FAIRURBTEMP_FILES[city_key]), cache / f"fairurbtemp_{city_key}.zip")
    out = parse_fairurbtemp_zip(zpath, f"fairurbtemp_{city_key}", city)
    out.to_parquet(summer)
    zpath.unlink()  # only the summer part is kept
    return out


def load_bern(cache: Path) -> pd.DataFrame:
    return load_fairurbtemp("bern", "Bern", cache)


def load_freiburg(cache: Path) -> pd.DataFrame:
    return load_fairurbtemp("freiburg", "Freiburg", cache)


def load_biel(cache: Path) -> pd.DataFrame:
    return load_fairurbtemp("biel", "Biel", cache)


# ---- weather -------------------------------------------------------------------------


def _smn_time(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%d.%m.%Y %H:%M", utc=True)


def parse_meteoswiss_daily(text: str) -> pd.DataFrame:
    """MeteoSwiss daily CSV as a frame indexed by date: tmax_c, sunshine_rel (0-1), sunshine_h."""
    import io

    df = pd.read_csv(io.StringIO(text), sep=";")
    date = _smn_time(df["reference_timestamp"]).dt.date
    out = pd.DataFrame(
        {"tmax_c": pd.to_numeric(df["tre200dx"], errors="coerce").to_numpy(),
         "sunshine_rel": pd.to_numeric(df["sremaxdv"], errors="coerce").to_numpy() / 100.0,
         "sunshine_h": pd.to_numeric(df["sre000d0"], errors="coerce").to_numpy() / 60.0},
        index=pd.Index(date, name="date"),
    )
    return out[~out.index.duplicated(keep="last")]


def parse_meteoswiss_hourly(text: str) -> pd.DataFrame:
    """MeteoSwiss hourly CSV: timestamp_utc (the END of each hour) and wind_ms (hourly mean)."""
    import io

    df = pd.read_csv(io.StringIO(text), sep=";")
    return pd.DataFrame(
        {"timestamp_utc": _smn_time(df["reference_timestamp"]).to_numpy(),
         "wind_ms": pd.to_numeric(df["fkl010h0"], errors="coerce").to_numpy()}
    ).assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))


def load_weather(station: str, years: list[int], cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily, hourly) of one MeteoSwiss station for the given years, summer months, cached."""
    abbr = station.lower()
    base = f"{SMN_BASE}/{abbr}/ogd-smn_{abbr}"
    dpath, hpath = cache / f"smn_{abbr}_daily.parquet", cache / f"smn_{abbr}_hourly.parquet"
    if not (dpath.exists() and hpath.exists()):
        dparts, hparts = [], []
        for name in ("d_historical", "d_recent"):
            f = download(f"{base}_{name}.csv", cache / f"smn_{abbr}_{name}.csv")
            dparts.append(parse_meteoswiss_daily(f.read_text(encoding="latin-1")))
            f.unlink()
        decades = sorted({y // 10 * 10 for y in years})
        names = [f"h_historical_{d}-{d + 9}" for d in decades] + ["h_recent"]
        for name in names:
            try:
                f = download(f"{base}_{name}.csv", cache / f"smn_{abbr}_{name}.csv")
            except requests.HTTPError as err:
                log.warning("MeteoSwiss %s: %s missing (%s)", station, name, err)
                continue
            hparts.append(summer_only(parse_meteoswiss_hourly(f.read_text(encoding="latin-1"))))
            f.unlink()
        daily = pd.concat(dparts)
        daily = daily[~daily.index.duplicated(keep="last")].sort_index()
        daily = daily[[d.month in SUMMER_MONTHS for d in daily.index]]
        hourly = pd.concat(hparts, ignore_index=True).drop_duplicates("timestamp_utc")
        daily.to_parquet(dpath)
        hourly.to_parquet(hpath)
    return pd.read_parquet(dpath), pd.read_parquet(hpath)


DWD_STATIONS = {"01443": {"name": "Freiburg", "lat": 48.0232, "lon": 7.8343}}


def possible_sunshine_h(dates, lat: float) -> np.ndarray:
    """Astronomical day length (hours, sun centre 0.833 deg below the horizon) for the dates at latitude lat."""
    doy = pd.DatetimeIndex(pd.to_datetime(list(dates))).day_of_year.to_numpy()
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    phi = np.radians(lat)
    cos_w = (np.sin(np.radians(-0.833)) - np.sin(phi) * np.sin(decl)) / (np.cos(phi) * np.cos(decl))
    return 2 * np.degrees(np.arccos(np.clip(cos_w, -1, 1))) / 15.0


def parse_dwd_daily(text: str, lat: float) -> pd.DataFrame:
    """DWD daily climate file (produkt_klima_tag): tmax_c (TXK), sunshine_h (SDK), sunshine_rel by day length.

    DWD gives no possible sunshine duration, so the relative value is SDK over the astronomical day length
    (MeteoSwiss's sremaxdv is relative to the possible duration as well).
    """
    import io

    df = pd.read_csv(io.StringIO(text), sep=";", skipinitialspace=True, na_values=["-999"])
    df.columns = [c.strip() for c in df.columns]
    date = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d").dt.date
    sun_h = pd.to_numeric(df["SDK"], errors="coerce").to_numpy()
    out = pd.DataFrame({"tmax_c": pd.to_numeric(df["TXK"], errors="coerce").to_numpy(),
                        "sunshine_rel": sun_h / possible_sunshine_h(date, lat), "sunshine_h": sun_h},
                       index=pd.Index(date, name="date"))
    return out[~out.index.duplicated(keep="last")]


def parse_dwd_hourly_wind(text: str) -> pd.DataFrame:
    """DWD hourly wind file (produkt_ff_stunde): timestamp_utc (MESS_DATUM, UTC, end of the hour) and wind_ms (F)."""
    import io

    df = pd.read_csv(io.StringIO(text), sep=";", skipinitialspace=True, na_values=["-999"])
    df.columns = [c.strip() for c in df.columns]
    ts = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d%H", utc=True)
    return pd.DataFrame({"timestamp_utc": ts.to_numpy(), "wind_ms": pd.to_numeric(df["F"], errors="coerce").to_numpy()}
                        ).assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))


def _dwd_files(path: str, station: str, cache: Path) -> list[str]:
    """URLs of the historical and recent zip files of one DWD station in a CDC folder."""
    import re

    urls = []
    for part in ("historical", "recent"):
        resp = requests.get(f"{DWD_BASE}/{path}/{part}/", timeout=120)
        resp.raise_for_status()
        names = sorted(set(re.findall(rf'href="([^"]*_{station}_[^"]*\.zip)"', resp.text)))
        urls += [f"{DWD_BASE}/{path}/{part}/{n}" for n in names]
    return urls


def _dwd_product(url: str, cache: Path) -> str:
    import zipfile

    zpath = download(url, cache / Path(url).name)
    with zipfile.ZipFile(zpath) as zf:
        name = next(n for n in zf.namelist() if n.startswith("produkt"))
        text = zf.read(name).decode("latin-1")
    zpath.unlink()
    return text


def load_dwd_weather(station: str, years: list[int], cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily, hourly) of one DWD station, the same columns as `load_weather`, summer months, cached."""
    dpath, hpath = cache / f"dwd_{station}_daily.parquet", cache / f"dwd_{station}_hourly.parquet"
    if not (dpath.exists() and hpath.exists()):
        lat = DWD_STATIONS[station]["lat"]
        daily = pd.concat([parse_dwd_daily(_dwd_product(u, cache), lat) for u in _dwd_files("daily/kl", station, cache)])
        daily = daily[~daily.index.duplicated(keep="last")].sort_index()
        daily = daily[[d.month in SUMMER_MONTHS and d.year >= min(years) for d in daily.index]]
        hourly = pd.concat([summer_only(parse_dwd_hourly_wind(_dwd_product(u, cache)))
                            for u in _dwd_files("hourly/wind", station, cache)], ignore_index=True)
        hourly = hourly[hourly["timestamp_utc"].dt.year >= min(years)].drop_duplicates("timestamp_utc", keep="last")
        daily.to_parquet(dpath)
        hourly.reset_index(drop=True).to_parquet(hpath)
    return pd.read_parquet(dpath), pd.read_parquet(hpath)


# ---- registry ------------------------------------------------------------------------


@dataclass
class Source:
    key: str
    city: str
    loader: Callable[[Path], pd.DataFrame]
    weather_station: str
    interval_min: int
    meta: dict = field(default_factory=dict)
    outlier_c: float | None = None  # spatial-outlier QC on window means, None = off
    weather_loader: Callable | None = None  # None: the default (MeteoSwiss, or what `run` is given)


def register_source(source: Source, registry: dict | None = None) -> Source:
    registry = SOURCES if registry is None else registry
    if source.key in registry:
        raise ValueError(f"source {source.key!r} is already registered")
    registry[source.key] = source
    return source


SOURCES: dict[str, Source] = {}
register_source(Source(
    key="ugz_meteoblue", city="Zurich", loader=load_zurich, weather_station="SMA", interval_min=15,
    meta={"licence": "CC0 1.0 (Open Data Stadt Zuerich)",
          "attribution": "Stadt Zuerich, Umwelt- und Gesundheitsschutz (UGZ); measured with meteoblue sensors",
          "urls": [ZURICH_STATIONS_URL, ZURICH_DATA_URL],
          "period": "2019-08 to 2026-08, 15-min means, qc_flag == 0"}))
register_source(Source(
    key="winterthur_meteohelix", city="Winterthur", loader=load_winterthur, weather_station="TAE",
    interval_min=10, outlier_c=SPATIAL_OUTLIER_C,
    meta={"licence": "NonCommercialAllowed-CommercialAllowed-ReferenceNotRequired (opendata.swiss open use)",
          "attribution": "Stadt Winterthur, Fachstelle Umwelt (Stadtklimamessungen Winterthur, raw meteoblue API data)",
          "urls": [CATALOGUE_URL + " (dataset " + WINTERTHUR_ID + ")"],
          "period": "2023-2026 summers (network started 2022-11), 10-min means, own QC"}))
register_source(Source(
    key="fairurbtemp_bern", city="Bern", loader=load_bern, weather_station="BER", interval_min=10,
    outlier_c=SPATIAL_OUTLIER_C,
    meta={"licence": "CC BY 4.0 (FAIRUrbTemp)",
          "attribution": "University of Bern (URBNET logger network, M. Gubler et al.), compiled in FAIRUrbTemp: "
                         + FAIRURBTEMP_CITATION,
          "urls": [FAIRURBTEMP_DOI, FIGSHARE_FILE.format(FAIRURBTEMP_FILES["bern"])],
          "period": "2019-2022, May-September, 10-min, FAIRUrbTemp QC version"}))
register_source(Source(
    key="fairurbtemp_freiburg", city="Freiburg", loader=load_freiburg, weather_station="01443", interval_min=1,
    outlier_c=SPATIAL_OUTLIER_C, weather_loader=load_dwd_weather,
    meta={"licence": "CC BY 4.0 (FAIRUrbTemp)",
          "attribution": "University of Freiburg, Environmental Meteorology (street-light network, A. Christen, "
                         "M. Zeeman), compiled in FAIRUrbTemp: " + FAIRURBTEMP_CITATION,
          "urls": [FAIRURBTEMP_DOI, FIGSHARE_FILE.format(FAIRURBTEMP_FILES["freiburg"])],
          "period": "2022-2023, 1-min, FAIRUrbTemp QC version"}))
register_source(Source(
    key="fairurbtemp_biel", city="Biel", loader=load_biel, weather_station="GRE", interval_min=10,
    outlier_c=SPATIAL_OUTLIER_C,
    meta={"licence": "CC BY 4.0 (FAIRUrbTemp)",
          "attribution": "University of Bern, Climatology Unit (Biel/Bienne logger network, M. Gubler), compiled in "
                         "FAIRUrbTemp: " + FAIRURBTEMP_CITATION,
          "urls": [FAIRURBTEMP_DOI, FIGSHARE_FILE.format(FAIRURBTEMP_FILES["biel"])],
          "period": "2023, May-September, 10-min, FAIRUrbTemp QC version"}))

WEATHER_NOTES = {
    "SMA": "MeteoSwiss Zuerich/Fluntern, inside the Zurich network",
    "TAE": "MeteoSwiss Aadorf/Taenikon, nearest station to Winterthur (about 13 km) with Tmax, sunshine and "
           "hourly wind; Zuerich/Kloten (KLO) is about 15 km away, Fluntern about 20 km",
    "GRE": "MeteoSwiss Grenchen, about 10 km north-east of Biel on the same plain at the foot of the Jura; Biel "
           "itself has no MeteoSwiss station",
    "BER": "MeteoSwiss Bern/Zollikofen, about 5 km north of Bern's old town, at the edge of the network",
    "01443": "DWD Freiburg (station 1443), inside the Freiburg network; sunshine relative to the astronomical "
             "day length",
}
WEATHER_META = {"licence": "CC BY 4.0",
                "attribution": "MeteoSwiss, open government data (ogd-smn); Deutscher Wetterdienst, CDC open data",
                "urls": [SMN_BASE + "/<station>/ogd-smn_<station>_{d,h}_{historical,recent}.csv",
                         DWD_BASE + "/{daily/kl,hourly/wind}/{historical,recent}/"]}


# ---- windows -------------------------------------------------------------------------


def label_windows(ts: pd.Series) -> pd.DataFrame:
    """For UTC timestamps: the local window ("evening", "night" or NaN) and the night it belongs to.

    The night is the local date of the evening; the hours 02-04 belong to the evening before.
    Conversion is tz-aware (Europe/Zurich), so it follows the daylight-saving change.
    """
    local = pd.to_datetime(ts, utc=True).dt.tz_convert(LOCAL_TZ)
    hour = local.dt.hour
    window = pd.Series(np.nan, index=ts.index, dtype=object)
    for name, (h0, h1) in WINDOWS.items():
        window[(hour >= h0) & (hour < h1)] = name
    shifted = local.where(window != "night", local - pd.Timedelta(days=1))
    return pd.DataFrame({"window": window, "night": shifted.dt.date})


def window_means(obs: pd.DataFrame, interval_min: int) -> pd.DataFrame:
    """Window mean per station and night; valid with at least MIN_WINDOW_COVERAGE of the samples."""
    lab = label_windows(obs["timestamp_utc"])
    df = obs.assign(window=lab["window"], night=lab["night"]).dropna(subset=["window"])
    grp = df.groupby(["source", "city", "station_id", "window", "night"], sort=False)["t_air_c"]
    out = grp.agg(n_samples="count", t_air_c="mean").reset_index()
    first, last = next(iter(WINDOWS.values())), None
    expected = (first[1] - first[0]) * 60 / interval_min
    return out[out["n_samples"] >= MIN_WINDOW_COVERAGE * expected].reset_index(drop=True)


# ---- weather per night and window, selection -----------------------------------------


def weather_for_windows(daily: pd.DataFrame, hourly: pd.DataFrame, city: str) -> pd.DataFrame:
    """Tmax, sunshine and mean wind per night and window.

    Tmax and sunshine are those of the night's evening date. Hourly MeteoSwiss values are stamped
    at the end of the hour, so the hour starting at the stamp minus one hour is what is averaged.
    """
    h = hourly.copy()
    lab = label_windows(h["timestamp_utc"] - pd.Timedelta(hours=1))
    h = h.assign(window=lab["window"], night=lab["night"]).dropna(subset=["window"])
    wind = h.groupby(["night", "window"])["wind_ms"].agg(["mean", "count"])
    wind = wind["mean"].where(wind["count"] >= 2).rename("wind_ms").reset_index()  # both hours present
    rows = [(night, w) for night in daily.index for w in WINDOWS]
    base = pd.DataFrame(rows, columns=["night", "window"])
    base = base.join(daily, on="night").merge(wind, on=["night", "window"], how="left")
    base.insert(0, "city", city)
    return base[["city", "night", "window", "tmax_c", "sunshine_rel", "sunshine_h", "wind_ms"]]


def select_nights(weather: pd.DataFrame, tmax_min_c: float) -> pd.DataFrame:
    """Rows of hot, calm, clear nights. Missing values never qualify (sunshine falls back to hours)."""
    hot = weather["tmax_c"] >= tmax_min_c
    calm = weather["wind_ms"] <= CALM_WIND_MS
    clear = np.where(weather["sunshine_rel"].notna(),
                     weather["sunshine_rel"] >= CLEAR_SUNSHINE_REL,
                     weather["sunshine_h"] >= CLEAR_SUNSHINE_H_FALLBACK)
    return weather[hot & calm & clear].reset_index(drop=True)


def choose_threshold(counts: dict, forced: float | None = None) -> float:
    """TMAX_DEFAULT_C if every window has MIN_QUALIFYING_NIGHTS in the reference counts, else the fallback."""
    if forced is not None:
        return float(forced)
    if min(counts[TMAX_DEFAULT_C].values()) >= MIN_QUALIFYING_NIGHTS:
        return TMAX_DEFAULT_C
    return TMAX_FALLBACK_C


# ---- anomalies -----------------------------------------------------------------------


def night_anomalies(wm: pd.DataFrame, min_valid_share: float = MIN_CITY_VALID_SHARE) -> pd.DataFrame:
    """Station window mean minus the mean of the city's valid stations, for nights with enough of them.

    The station count a night is compared with is the number of stations of the city with any
    valid window mean in that calendar year (networks grow and lose sensors).
    """
    wm = wm.copy()
    wm["year"] = pd.to_datetime(wm["night"]).dt.year
    active = wm.groupby(["city", "year"])["station_id"].transform("nunique")
    g = wm.groupby(["city", "window", "night"])["t_air_c"]
    wm["n_valid"] = g.transform("size")
    wm["city_mean_c"] = g.transform("mean")
    wm["share"] = wm["n_valid"] / active
    wm["anomaly_c"] = wm["t_air_c"] - wm["city_mean_c"]
    wm = wm[wm["share"] >= min_valid_share - 1e-9]
    return wm[["source", "city", "station_id", "window", "night", "anomaly_c", "n_valid", "city_mean_c"]].reset_index(drop=True)


def station_summary(an: pd.DataFrame, meta: pd.DataFrame, min_nights: int = MIN_NIGHTS) -> pd.DataFrame:
    """Median, quartiles and night count per station and window; stations with enough nights only."""
    g = an.groupby(["source", "city", "station_id", "window"])["anomaly_c"]
    out = pd.DataFrame({"anomaly_c": g.median(), "q25_c": g.quantile(0.25),
                        "q75_c": g.quantile(0.75), "n_nights": g.size()}).reset_index()
    out = out[out["n_nights"] >= min_nights]
    out = out.merge(meta[["source", "city", "station_id", "lon", "lat", "elevation_m"]]
                    .drop_duplicates(["source", "city", "station_id"]),
                    on=["source", "city", "station_id"], how="left")
    return out[SUMMARY_COLUMNS].sort_values(["city", "window", "station_id"]).reset_index(drop=True)


# ---- run -----------------------------------------------------------------------------


def run(out: Path, cache: Path, sources: dict[str, Source] | None = None,
        weather_loader: Callable = load_weather, tmax: float | None = None) -> pd.DataFrame:
    sources = SOURCES if sources is None else sources
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    wms, metas, weathers, periods = [], [], {}, {}
    for key, src in sources.items():
        t0 = time.time()
        obs = src.loader(cache)
        obs = obs[obs["timestamp_utc"].dt.month.isin(SUMMER_MONTHS)]
        log.info("%s: %d samples, %d stations (%.0f s)", key, len(obs), obs["station_id"].nunique(), time.time() - t0)
        periods[key] = (obs["timestamp_utc"].min(), obs["timestamp_utc"].max())
        metas.append(obs[["source", "city", "station_id", "lon", "lat", "elevation_m"]].drop_duplicates())
        wm = window_means(obs, src.interval_min)
        if src.outlier_c is not None:
            before = len(wm)
            wm = drop_spatial_outliers(wm, src.outlier_c)
            log.info("%s: %d window means dropped as spatial outliers", key, before - len(wm))
        wms.append(wm)
        years = sorted(obs["timestamp_utc"].dt.year.unique().tolist())
        daily, hourly = (src.weather_loader or weather_loader)(src.weather_station, years, cache)
        weathers[src.city] = weather_for_windows(daily, hourly, src.city)
    wm = pd.concat(wms, ignore_index=True)
    wm = wm[pd.to_datetime(wm["night"]).dt.month.isin(SUMMER_MONTHS)]
    weather = pd.concat(weathers.values(), ignore_index=True)
    weather = weather[pd.to_datetime(weather["night"]).dt.month.isin(SUMMER_MONTHS)]
    meta = pd.concat(metas, ignore_index=True)

    an_all = night_anomalies(wm)  # nights with enough valid stations, every night
    keys = ["city", "night", "window"]

    def qualifying(thr: float) -> pd.DataFrame:
        sel = select_nights(weather, thr)[keys]
        return an_all.merge(sel, on=keys)

    cities = sorted(weather["city"].unique())
    counts = {}
    for thr in (TMAX_DEFAULT_C, TMAX_FALLBACK_C):
        q = qualifying(thr).drop_duplicates(keys)
        counts[thr] = {c: {w: int(((q["city"] == c) & (q["window"] == w)).sum()) for w in WINDOWS}
                       for c in cities}
        log.info("Tmax >= %.0f: qualifying nights per city and window: %s", thr, counts[thr])
    ref = REFERENCE_CITY if REFERENCE_CITY in cities else cities[0]
    chosen = choose_threshold({t: c[ref] for t, c in counts.items()}, forced=tmax)
    reason = (f"forced by --tmax" if tmax is not None else
              f"{ref} has >= {MIN_QUALIFYING_NIGHTS} qualifying nights per window at {TMAX_DEFAULT_C:.0f}"
              if chosen == TMAX_DEFAULT_C else
              f"{ref} has fewer than {MIN_QUALIFYING_NIGHTS} qualifying nights in a window at "
              f"{TMAX_DEFAULT_C:.0f}")
    log.info("using Tmax >= %.1f (%s)", chosen, reason)

    sel_an = qualifying(chosen)
    summary = station_summary(sel_an, meta)
    summary.to_csv(out / "station_anomalies.csv", index=False)

    nights = (select_nights(weather, chosen)
              .merge(sel_an.groupby(keys).agg(n_stations_valid=("n_valid", "first"),
                                              city_mean_c=("city_mean_c", "first")).reset_index(),
                     on=keys)
              .sort_values(keys))
    nights.to_csv(out / "nights.csv", index=False)

    info = {
        "sources": {k: {**s.meta, "city": s.city, "weather_station": s.weather_station,
                        "data_from": str(periods[k][0]), "data_to": str(periods[k][1])}
                    for k, s in sources.items()},
        "weather": {**WEATHER_META,
                    "stations": {s.city: {"station": s.weather_station,
                                          "note": WEATHER_NOTES.get(s.weather_station, "")}
                                 for s in sources.values()}},
        "selection": {
            "tmax_min_c": chosen, "reason": reason,
            "counts_qualifying_nights": {f"{t:g}": c for t, c in counts.items()},
            "calm_wind_ms": CALM_WIND_MS, "clear_sunshine_rel": CLEAR_SUNSHINE_REL,
            "windows_local": {k: list(v) for k, v in WINDOWS.items()}, "timezone": LOCAL_TZ,
            "min_window_coverage": MIN_WINDOW_COVERAGE, "min_city_valid_share": MIN_CITY_VALID_SHARE,
            "min_nights": MIN_NIGHTS,
        },
        "downloaded_bytes": {u: b for u, b in DOWNLOADED},
    }
    (out / "sources.json").write_text(json.dumps(info, indent=1))
    for (city, window), grp in summary.groupby(["city", "window"]):
        a = grp["anomaly_c"]
        log.info("%s %s: %d stations, anomaly %.2f to %.2f (sd %.2f)", city, window, len(grp),
                 a.min(), a.max(), a.std())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=Path("data/cache/air"), type=Path)
    parser.add_argument("--out", default=Path("results/air_obs"), type=Path)
    parser.add_argument("--tmax", default=None, type=float,
                        help=f"daily Tmax threshold; default {TMAX_DEFAULT_C:g} if enough Zurich nights, else "
                             f"{TMAX_FALLBACK_C:g}")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.out, args.cache, tmax=args.tmax)


if __name__ == "__main__":
    main()
