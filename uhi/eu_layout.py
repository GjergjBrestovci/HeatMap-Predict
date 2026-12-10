"""Layout features for any European city box, from open pan-European layers.

The Vienna model uses the city's own land-use map. This module builds the same
kind of feature table from data that exists everywhere, with no account or key:

* ESA WorldCover 10 m (2021), Planetary Computer: trees, grass/shrub, crops, bare, water,
  built-up;
* OpenStreetMap, Overpass API: building footprints, roads and railways (lines,
  buffered by a typical width per class), parking areas, paved squares;
* GHSL GHS-BUILT-H R2023A, 100 m average net building height, JRC open-data server;
* Sentinel-2 summer NDVI at 10 m (`data.s2_summer_ndvi`);
* Copernicus DEM GLO-30 (`layout.elevation`).

Vienna is the exception (`vector_source="fmzk"`, its default): fetching all of Vienna from
Overpass would be about 8 times the Zurich download, so its buildings, roads, rail and
paving come from the Flächenmehrzweckkarte rasters that the surface model already made
(`data/cache/model/layers.npz`, see `layout.py`), drawn over WorldCover the same way OSM is.
FMZK has no parking class (car parks are road or paving there) and maps traffic areas as
real polygons rather than buffered lines; `vector_source_check` compares both sources on
two 5 km tiles.

Cover and NDVI live on a 10 m grid, the features on the 30 m grid that holds 3 x 3
of those pixels. Each quantity is given for the 30 m pixel itself and as the mean
within 150 m and 500 m (disc around the pixel). There are no coordinates and no
city id among the features. CLI: `python -m uhi.eu_layout --city zurich`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform, transform_bounds
from scipy import ndimage
from shapely.geometry import LineString, Polygon

from . import data, layout
from . import features as ft

CACHE_ROOT = Path("data/cache/eu_layout")
USER_AGENT = "HeatMap-Predict research (open-source urban heat study)"
OVERPASS_URLS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                 "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
TILE_M = 5000.0
MARGIN_M = 700.0  # around the city box, so 500 m neighbourhoods are complete at its edge

# City boxes, lon/lat (west, south, east, north).
CITIES = {
    "zurich": (8.44, 47.32, 8.63, 47.44),
    "winterthur": (8.65, 47.44, 8.82, 47.56),
    "vienna": data.VIENNA_BBOX,
    # FAIRUrbTemp networks (uhi.air_obs), boxes around their stations; extra training cities only.
    "bern": (7.355, 46.89, 7.525, 47.00),
    "freiburg": (7.71, 47.93, 7.935, 48.065),
    "biel": (7.205, 47.11, 7.43, 47.19),
}

# Land cover at 10 m.
NONE, BUILDING, ROAD, RAIL, PARKING, PAVED, BUILTUP, TREES, GRASS, CROP, BARE, WATER = range(12)
COVER_NAMES = ("none", "building", "road", "rail", "parking", "paved", "builtup", "trees", "grass",
               "crop", "bare", "water")
FRACTION_NAMES = ("building", "road", "rail", "parking", "paved", "builtup", "trees", "grass", "crop",
                  "bare", "water", "unmapped")
RADII_M = ft.RADII_M
PIXEL_M = 30.0
ELEV_REL_RADIUS_M = 1000.0
WATER_DIST_CAP_M = ft.WATER_DIST_CAP_M
# Drawn in this order, the last one wins.
BURN_ORDER = ("paved", "parking", "rail", "road", "building")
VECTOR_SOURCES = ("osm", "fmzk")
FMZK_LAYERS = Path("data/cache/model/layers.npz")  # written by `python -m uhi.model` (artifact model-bundle)

# ESA WorldCover class -> cover code (everything not listed, and 0, is NONE).
WORLDCOVER = {10: TREES, 20: GRASS, 30: GRASS, 40: CROP, 50: BUILTUP, 60: BARE, 70: BARE, 80: WATER,
              90: GRASS, 95: TREES, 100: GRASS}

# Typical full width in metres of the paved surface of OSM `highway` lines, by class.
ROAD_WIDTH_M = {
    "motorway": 22.0, "motorway_link": 8.0, "trunk": 16.0, "trunk_link": 7.0, "primary": 14.0,
    "primary_link": 7.0, "secondary": 11.0, "secondary_link": 6.0, "tertiary": 9.0, "tertiary_link": 5.0,
    "unclassified": 7.0, "residential": 7.0, "living_street": 6.0, "service": 4.0, "pedestrian": 5.0,
    "track": 3.5, "footway": 2.5, "cycleway": 2.5, "path": 2.0, "steps": 2.0, "bridleway": 2.0,
}
# Full width of the track bed of OSM `railway` lines.
RAIL_WIDTH_M = {"rail": 7.0, "light_rail": 5.0, "narrow_gauge": 4.0, "tram": 3.0, "subway": 5.0, "funicular": 4.0}
FEATURE_NAMES = (
    [f"{base}{suffix}" for base in (*FRACTION_NAMES, "height", "ndvi")
     for suffix in ("", *(f"_{r}m" for r in RADII_M))]
    + ["elevation", "elevation_rel_1km", "water_dist_m"]
)

DOWNLOADED_BYTES: dict[str, int] = {}  # source -> bytes fetched in this process (whole files only)


# ---------------------------------------------------------------------------- grids


def utm_crs(lon: float, lat: float = 1.0) -> str:
    """EPSG code of the UTM zone containing the point."""
    return f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"


def city_crs(city: str) -> str:
    w, s, e, n = CITIES[city]
    return utm_crs((w + e) / 2, (s + n) / 2)


def city_grid(city: str) -> data.Grid:
    """30 m grid over the city box plus `MARGIN_M`; edges at 15 m + k * 30 m, like Landsat."""
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", city_crs(city), *CITIES[city])
    m = MARGIN_M
    return data.make_grid((minx - m, miny - m, maxx + m, maxy + m), PIXEL_M, 15.0)


def city_dir(city: str, root: Path = CACHE_ROOT) -> Path:
    return root / city


# ------------------------------------------------------------------------ OpenStreetMap


def overpass_query(south: float, west: float, north: float, east: float) -> str:
    box = f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"
    rails = "|".join(RAIL_WIDTH_M)
    return (
        "[out:json][timeout:240];(\n"
        f'way["building"]{box};\n'
        f'way["highway"]{box};\n'
        f'way["railway"~"^({rails})$"]{box};\n'
        f'way["amenity"="parking"]{box};\n'
        f'way["place"="square"]{box};\n'
        ");out geom tags;"
    )


def _post_overpass(query: str, retries: int = 8) -> dict:
    for attempt in range(retries):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            r = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=300)
            if r.status_code == 200:
                DOWNLOADED_BYTES["osm"] = DOWNLOADED_BYTES.get("osm", 0) + len(r.content)
                return r.json()
            print(f"  Overpass {url}: HTTP {r.status_code}, retrying")
        except (requests.RequestException, ValueError) as exc:
            print(f"  Overpass {url}: {type(exc).__name__}, retrying")
        time.sleep(min(15 * 2**attempt, 120))
    raise SystemExit("Overpass did not answer; try again later")


KEPT_TAGS = ("building", "highway", "area", "tunnel", "bridge", "layer", "railway", "amenity", "place")


def slim(payload: dict) -> dict:
    """The raw Overpass answer reduced to the tags that `classify_way` reads (the cache is gzipped)."""
    keep = [
        {"type": el["type"], "id": el["id"], "geometry": el.get("geometry", []),
         "tags": {k: v for k, v in el.get("tags", {}).items() if k in KEPT_TAGS}}
        for el in payload["elements"] if el["type"] == "way"
    ]
    return {"elements": keep}


OVERPASS_SPLIT_DEPTH = 2  # a tile the servers refuse is fetched as 2 x 2 parts, those again if needed


def fetch_box(south: float, west: float, north: float, east: float, depth: int = 0, post=None) -> dict:
    """The Overpass answer for one box; if the servers give up on it, the merged answers of its four quarters.

    Busy servers often refuse a large query again and again (HTTP 502/504) but answer smaller ones.
    """
    post = _post_overpass if post is None else post
    try:
        return post(overpass_query(south, west, north, east), retries=4 if depth < OVERPASS_SPLIT_DEPTH else 8)
    except SystemExit:
        if depth >= OVERPASS_SPLIT_DEPTH:
            raise
    print(f"  splitting the box into quarters (level {depth + 1})")
    mid_lat, mid_lon = (south + north) / 2, (west + east) / 2
    elements: dict[int, dict] = {}
    for s, n in ((south, mid_lat), (mid_lat, north)):
        for w, e in ((west, mid_lon), (mid_lon, east)):
            for el in fetch_box(s, w, n, e, depth + 1, post)["elements"]:
                elements[el["id"]] = el
    return {"elements": list(elements.values())}


def fetch_osm(cache: Path, grid: data.Grid, crs: str, refresh: bool = False) -> list[dict]:
    """All OSM ways of interest in the grid's box, fetched in tiles; raw responses are cached."""
    minx, miny, maxx, maxy = grid.bounds
    xs = np.arange(minx, maxx, TILE_M)
    ys = np.arange(miny, maxy, TILE_M)
    ways: dict[int, dict] = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            path = cache / "osm" / f"tile_{i}_{j}.json.gz"
            if path.exists() and not refresh:
                payload = json.loads(gzip.decompress(path.read_bytes()))
            else:
                w, s, e, n = transform_bounds(crs, "EPSG:4326", x, y, min(x + TILE_M, maxx), min(y + TILE_M, maxy))
                print(f"OSM: tile {i + 1 + j * len(xs)} of {len(xs) * len(ys)} ...")
                payload = fetch_box(s, w, n, e)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(gzip.compress(json.dumps(slim(payload)).encode()))
                time.sleep(2)
            for el in payload["elements"]:
                if el["type"] == "way" and "geometry" in el:
                    ways[el["id"]] = el
    return list(ways.values())


POLYGON_KINDS = ("building", "parking", "paved")


def classify_way(tags: dict) -> tuple[str, str] | None:
    """(kind, class) of an OSM way, or None if it does not matter here."""
    if "building" in tags:
        return "building", tags["building"]
    hw = tags.get("highway")
    if hw is not None:
        if tags.get("area") == "yes":
            return "paved", hw
        return ("highway", hw) if hw in ROAD_WIDTH_M else None
    rw = tags.get("railway")
    if rw in RAIL_WIDTH_M:
        return "rail", rw
    if tags.get("amenity") == "parking":
        return "parking", "parking"
    if tags.get("place") == "square":
        return "paved", "square"
    return None


def osm_to_gdf(ways: list[dict], crs: str) -> gpd.GeoDataFrame:
    """OSM ways as a GeoDataFrame in `crs` with columns kind, cls, tunnel, bridge."""
    rows, geoms = [], []
    for el in ways:
        tags = el.get("tags", {})
        found = classify_way(tags)
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if found is None or len(pts) < 2:
            continue
        kind, cls = found
        if kind in POLYGON_KINDS:
            if len(pts) < 4 or pts[0] != pts[-1]:
                continue
            geom = Polygon(pts)
        else:
            geom = LineString(pts)
        rows.append({
            "kind": kind, "cls": cls,
            "tunnel": tags.get("tunnel", "no") != "no" or str(tags.get("layer", "0")).startswith("-"),
            "bridge": tags.get("bridge", "no") != "no",
        })
        geoms.append(geom)
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326",
                           columns=["kind", "cls", "tunnel", "bridge", "geometry"])
    return gdf.to_crs(crs)


def buffer_lines(lines: gpd.GeoDataFrame, widths: dict[str, float]) -> gpd.GeoDataFrame:
    """Lines as polygons of the class width (flat ends); tunnels, bridges and unknown classes are dropped."""
    keep = lines["cls"].isin(widths) & ~lines["tunnel"].astype(bool)
    if "bridge" in lines:
        keep &= ~lines["bridge"].astype(bool)
    sel = lines[keep]
    half = sel["cls"].map(widths) / 2
    return gpd.GeoDataFrame(sel.drop(columns="geometry"), geometry=sel.geometry.buffer(half, cap_style="flat"),
                            crs=lines.crs)


def osm_shapes(gdf: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    """Polygons per cover kind: building, road, rail, parking, paved."""
    out = {k: gdf[gdf["kind"] == k] for k in ("building", "parking", "paved")}
    out["road"] = buffer_lines(gdf[gdf["kind"] == "highway"], ROAD_WIDTH_M)
    out["rail"] = buffer_lines(gdf[gdf["kind"] == "rail"], RAIL_WIDTH_M)
    return out


# ------------------------------------------------------------------------------ cover


def map_worldcover(wc: np.ndarray) -> np.ndarray:
    """ESA WorldCover classes as cover codes."""
    lut = np.zeros(256, dtype="uint8")
    for src, dst in WORLDCOVER.items():
        lut[src] = dst
    return lut[wc]


def assemble_cover(base: np.ndarray, shapes: dict[str, gpd.GeoDataFrame], grid10: data.Grid) -> np.ndarray:
    """Draw the OSM shapes over the WorldCover-based `base`; WorldCover built-up not covered by OSM stays `builtup`."""
    cover = base.copy()
    for name in BURN_ORDER:
        gdf = shapes.get(name)
        if gdf is None or len(gdf) == 0:
            continue
        burnt = rasterize(((g, 1) for g in gdf.geometry if not g.is_empty), out_shape=grid10.shape,
                          transform=grid10.transform, fill=0, dtype="uint8").astype(bool)
        cover[burnt] = COVER_NAMES.index(name)
    return cover


def cover_fractions(cover10: np.ndarray) -> dict[str, np.ndarray]:
    """Share of each cover per 30 m pixel."""
    out = {}
    for name in FRACTION_NAMES:
        mask = (cover10 == NONE) if name == "unmapped" else cover10 == COVER_NAMES.index(name)
        out[name] = ft.block_mean(mask.astype("float32"))
    return out


# FMZK cover (codes of `features`) -> eu cover. Only the built classes are vector data here,
# as with OSM; FMZK grass, forest, field, water and "other" are left to WorldCover.
FMZK_TO_EU = {ft.BUILDING: BUILDING, ft.ROAD: ROAD, ft.PAVED: PAVED, ft.RAIL: RAIL}


def map_fmzk(fmzk_cover: np.ndarray) -> np.ndarray:
    """FMZK cover codes as eu cover codes; NONE where FMZK is not used (green, water, unmapped)."""
    lut = np.zeros(256, dtype="uint8")
    for src, dst in FMZK_TO_EU.items():
        lut[src] = dst
    return lut[fmzk_cover]


def overlay_cover(base: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """`vector` drawn over `base` wherever it holds a class (not NONE)."""
    return np.where(vector != NONE, vector, base).astype("uint8")


def paste_onto(src: np.ndarray, src_grid: data.Grid, dst_grid: data.Grid, fill=0) -> np.ndarray:
    """`src` (on `src_grid`) copied into an array on `dst_grid`; both grids must share pixel edges."""
    s, d = src_grid.transform, dst_grid.transform
    if abs(s.a - d.a) > 1e-6 or abs(s.e - d.e) > 1e-6:
        raise ValueError("grids have different resolutions")
    col_f, row_f = (s.c - d.c) / d.a, (s.f - d.f) / d.e
    col0, row0 = int(round(col_f)), int(round(row_f))
    if abs(col_f - col0) > 1e-3 or abs(row_f - row0) > 1e-3:
        raise ValueError("grids are not aligned")
    out = np.full(dst_grid.shape, fill, dtype=src.dtype)
    r0, c0 = max(row0, 0), max(col0, 0)
    r1, c1 = min(row0 + src.shape[0], dst_grid.height), min(col0 + src.shape[1], dst_grid.width)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = src[r0 - row0: r1 - row0, c0 - col0: c1 - col0]
    return out


def default_vector_source(city: str) -> str:
    return "fmzk" if city == "vienna" else "osm"


def fmzk_vector(grid10: data.Grid, path: Path = FMZK_LAYERS) -> np.ndarray:
    """The FMZK built classes as eu cover on `grid10` (NONE outside Vienna and on green land)."""
    return map_fmzk(fmzk_raw(grid10, path))


def fmzk_raw(grid10: data.Grid, path: Path = FMZK_LAYERS) -> np.ndarray:
    """The FMZK cover codes (of `features`) on `grid10`; 0 where FMZK has nothing (outside Vienna)."""
    if not path.exists():
        raise SystemExit(
            f"{path} is missing. It holds the Flächenmehrzweckkarte rasters of the surface model: "
            "download them with `gh run download <model run id> --name model-bundle --dir data/cache/model` "
            "(36 MB) instead of running the model step, which fetches 2-3 GB.")
    with np.load(path) as z:
        fmzk = z["cover"]
    src_grid = layout.fine_grid(data.landsat_grid())
    if fmzk.shape != src_grid.shape:
        raise SystemExit(f"{path}: cover has shape {fmzk.shape}, expected {src_grid.shape}")
    return paste_onto(fmzk, src_grid, grid10, fill=ft.NONE)


# ---------------------------------------------------------------------- remote layers


def worldcover(cache: Path, grid10: data.Grid, crs: str, refresh: bool = False) -> np.ndarray:
    """ESA WorldCover 2021 class codes on the 10 m grid (0 where there is no data)."""
    path = cache / "worldcover.npz"
    if path.exists() and not refresh:
        with np.load(path) as z:
            return z["wc"]
    bbox = transform_bounds(crs, "EPSG:4326", *grid10.bounds)
    items = data._search(cache, "worldcover", refresh, collections=["esa-worldcover"], bbox=bbox,
                         datetime="2021-01-01/2021-12-31")
    if not items:
        raise SystemExit("No WorldCover tile found")
    out = np.zeros(grid10.shape, dtype="uint8")
    for item in items:
        part = data.read_to_grid(data._href(item, "map"), grid10, Resampling.nearest, crs)
        out = np.where(out == 0, part, out).astype("uint8")
    np.savez_compressed(path, wc=out)
    return out


GHSL_BASE = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/"
             "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/")
GHSL_STEM = "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0"
# Tiles of the Mollweide (ESRI:54009) 100 m product: 1000 km squares. Checked against the files:
# R4_C19 spans x -41,000 to 959,000 m and y 5,000,000 to 6,000,000 m.
GHSL_ORIGIN = (-18041000.0, 9000000.0)
GHSL_TILE_M = 1000000.0


def ghsl_tile_ids(bounds_lonlat: tuple[float, float, float, float]) -> list[str]:
    """Names (R<row>_C<col>) of the GHSL tiles that cover a lon/lat box."""
    w, s, e, n = bounds_lonlat
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", "ESRI:54009", w, s, e, n, densify_pts=21)
    c0, c1 = (int((x - GHSL_ORIGIN[0]) // GHSL_TILE_M) + 1 for x in (minx, maxx))
    r0, r1 = (int((GHSL_ORIGIN[1] - y) // GHSL_TILE_M) + 1 for y in (maxy, miny))
    return [f"R{r}_C{c}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def ghsl_height(cache: Path, grid10: data.Grid, crs: str, refresh: bool = False) -> np.ndarray:
    """GHSL average net building height (m) on the 10 m grid, nearest neighbour; 0 where unknown.

    Each tile zip is downloaded, read and deleted; only the cut-out is kept.
    """
    path = cache / "ghsl_height.npz"
    if path.exists() and not refresh:
        with np.load(path) as z:
            return z["height"]
    bbox = transform_bounds(crs, "EPSG:4326", *grid10.bounds)
    out = np.zeros(grid10.shape, dtype="float32")
    work = cache / "ghsl_tmp"
    for tile in ghsl_tile_ids(bbox):
        work.mkdir(parents=True, exist_ok=True)
        url = f"{GHSL_BASE}{GHSL_STEM}_{tile}.zip"
        zpath = work / f"{tile}.zip"
        print(f"GHSL: downloading {tile} ...")
        with requests.get(url, stream=True, timeout=300, headers={"User-Agent": USER_AGENT}) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        DOWNLOADED_BYTES["ghsl"] = DOWNLOADED_BYTES.get("ghsl", 0) + zpath.stat().st_size
        with zipfile.ZipFile(zpath) as z:
            tif = next(n for n in z.namelist() if n.lower().endswith(".tif"))
            z.extract(tif, work)
        part = data.read_to_grid(work / tif, grid10, Resampling.nearest, crs)
        out = np.where(out == 0, np.clip(part, 0, None), out).astype("float32")
    shutil.rmtree(work, ignore_errors=True)
    np.savez_compressed(path, height=out)
    return out


def building_height(cover: np.ndarray, ghsl: np.ndarray) -> np.ndarray:
    """Height in metres at building pixels from GHSL; 0 elsewhere.

    Building pixels where GHSL has no height get the median of the known heights.
    """
    building = cover == BUILDING
    known = building & (ghsl > 0)
    fill = float(np.median(ghsl[known])) if known.any() else 0.0
    return np.where(building, np.where(ghsl > 0, ghsl, fill), 0.0).astype("float32")


def fill_ndvi(cover: np.ndarray, ndvi: np.ndarray) -> np.ndarray:
    """Pixels without a clear Sentinel-2 value get the city median of their cover class."""
    out = ndvi.astype("float32").copy()
    for code in range(len(COVER_NAMES)):
        m = cover == code
        ok = m & np.isfinite(out)
        if m.any() and ok.any():
            out[m & ~np.isfinite(out)] = np.median(out[ok])
    return out


def elevation(cache: Path, grid30: data.Grid, crs: str) -> np.ndarray:
    """Copernicus DEM on the 30 m grid; NaN where there is no tile."""
    dem = layout.elevation(cache, grid30, crs)
    return np.where(dem == 0, np.nan, dem).astype("float32")


def build_layers(city: str, root: Path = CACHE_ROOT, s2_years: range = range(2022, 2025), s2_dates: int = 8,
                 refresh: bool = False, vector_source: str | None = None) -> dict[str, np.ndarray]:
    """The layers of a city: `cover`, `height`, `ndvi` at 10 m and `elevation` at 30 m.

    `vector_source` is "osm" (Overpass) or "fmzk" (Vienna's own map, see the module docstring);
    by default "fmzk" for Vienna and "osm" elsewhere.
    """
    vector_source = vector_source or default_vector_source(city)
    if vector_source not in VECTOR_SOURCES:
        raise SystemExit(f"vector_source must be one of {VECTOR_SOURCES}")
    if vector_source == "fmzk" and city != "vienna":
        raise SystemExit("The Flächenmehrzweckkarte only covers Vienna")
    cache = city_dir(city, root)
    path = cache / "layers.npz"
    if path.exists() and not refresh:
        return load_layers(city, root)
    crs, grid30 = city_crs(city), city_grid(city)
    grid10 = layout.fine_grid(grid30)
    print(f"{city}: grid {grid30.height} x {grid30.width} at 30 m, {crs}, vector source {vector_source}")
    wc = worldcover(cache, grid10, crs, refresh)
    if vector_source == "fmzk":
        cover = overlay_cover(map_worldcover(wc), fmzk_vector(grid10))
    else:
        gdf = osm_to_gdf(fetch_osm(cache, grid30, crs, refresh), crs)
        cover = assemble_cover(map_worldcover(wc), osm_shapes(gdf), grid10)
    height = building_height(cover, ghsl_height(cache, grid10, crs, refresh))
    ndvi, _ = data.s2_summer_ndvi(grid10, cache, s2_years, s2_dates, refresh=refresh, crs=crs)
    layers = {"cover": cover, "height": height, "ndvi": fill_ndvi(cover, ndvi),
              "elevation": elevation(cache, grid30, crs)}
    np.savez_compressed(path, **layers)
    (cache / "vector_source.txt").write_text(vector_source + "\n")
    return layers


def load_layers(city: str, root: Path = CACHE_ROOT) -> dict[str, np.ndarray]:
    path = city_dir(city, root) / "layers.npz"
    if not path.exists():
        raise SystemExit(f"No layers for {city} in {path.parent}. Build them first: python -m uhi.eu_layout --city {city}")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------- vector source check

# Two 5 km tiles of Vienna where the city's layers are built both ways (OSM and FMZK):
# the dense centre and a suburban edge with gardens, fields and vineyards.
CHECK_TILES = {"centre": (16.373, 48.208), "north_suburban": (16.420, 48.285)}  # lon/lat of the tile centre
CHECK_TILE_PX = 166  # 30 m pixels: 4.98 km, so one Overpass tile of `TILE_M`


def tile_slices(grid30: data.Grid, crs: str, lon: float, lat: float, n: int = CHECK_TILE_PX):
    """Rows/columns of an n x n window of `grid30` centred on a point, and the window's 30 m grid."""
    (x,), (y,) = transform("EPSG:4326", crs, [lon], [lat])
    t = grid30.transform
    col0 = int(round((x - t.c) / t.a)) - n // 2
    row0 = int(round((y - t.f) / t.e)) - n // 2
    if row0 < 0 or col0 < 0 or row0 + n > grid30.height or col0 + n > grid30.width:
        raise ValueError("tile reaches beyond the city grid")
    sub = data.Grid(Affine(t.a, 0, t.c + col0 * t.a, 0, t.e, t.f + row0 * t.e), n, n)
    return (slice(row0, row0 + n), slice(col0, col0 + n)), sub


def vector_source_check_layers(name: str, city: str = "vienna", root: Path = CACHE_ROOT,
                               refresh: bool = False) -> tuple[dict, dict, np.ndarray]:
    """The layers of one check tile built with FMZK and with OSM, and the share of each 30 m pixel FMZK maps.

    Both versions share WorldCover, GHSL, NDVI and the DEM of the city's cached layers;
    only the vector source differs. Building heights are filled with the tile's median in
    both. The OSM tile is fetched through Overpass (about 10-15 MB raw) and cached.
    """
    lon, lat = CHECK_TILES[name]
    crs, grid30 = city_crs(city), city_grid(city)
    cache = city_dir(city, root)
    (rows, cols), sub30 = tile_slices(grid30, crs, lon, lat)
    sub10 = layout.fine_grid(sub30)
    r10 = slice(rows.start * ft.FINE, rows.stop * ft.FINE)
    c10 = slice(cols.start * ft.FINE, cols.stop * ft.FINE)
    layers = load_layers(city, root)
    with np.load(cache / "worldcover.npz") as z:
        wc = z["wc"][r10, c10]
    with np.load(cache / "ghsl_height.npz") as z:
        ghsl = z["height"][r10, c10]
    base = map_worldcover(wc)
    osm = osm_to_gdf(fetch_osm(cache / "source_check" / name, sub30, crs, refresh), crs)
    covers = {"fmzk": overlay_cover(base, fmzk_vector(sub10)), "osm": assemble_cover(base, osm_shapes(osm), sub10)}
    out = {}
    for key, cover in covers.items():
        out[key] = {"cover": cover, "height": building_height(cover, ghsl), "ndvi": layers["ndvi"][r10, c10],
                    "elevation": layers["elevation"][rows, cols]}
    mapped = ft.block_mean((fmzk_raw(sub10) != ft.NONE).astype("float32"))
    return out["fmzk"], out["osm"], mapped


# -------------------------------------------------------------------------- features


def relative_elevation(elev30: np.ndarray, radius_m: float = ELEV_REL_RADIUS_M) -> np.ndarray:
    """Height above (+) or below (-) the mean terrain within `radius_m`; cold air collects below."""
    return (elev30 - ft.disc_mean(elev30, radius_m / PIXEL_M)).astype("float32")


def water_distance(cover10: np.ndarray, cap_m: float = WATER_DIST_CAP_M) -> np.ndarray:
    """Distance to the nearest water pixel in metres at 30 m (capped), from the 10 m cover."""
    water = cover10 == WATER
    res = PIXEL_M / ft.FINE
    if not water.any():
        return np.full((cover10.shape[0] // ft.FINE, cover10.shape[1] // ft.FINE), cap_m, dtype="float32")
    dist = np.minimum(ndimage.distance_transform_edt(~water) * res, cap_m)
    return ft.block_mean(dist.astype("float32"))


def multi_scale(name: str, a30: np.ndarray, radii=RADII_M) -> dict[str, np.ndarray]:
    """A 30 m map as features: the pixel itself and the mean within each radius (still 30 m)."""
    out = {name: a30}
    for radius in radii:
        out[f"{name}_{radius}m"] = ft.disc_mean(a30, radius / PIXEL_M)
    return out


def build_features(layers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Feature maps on the 30 m grid, keyed and ordered as `FEATURE_NAMES`."""
    base = cover_fractions(layers["cover"])
    base["height"] = ft.block_mean(layers["height"].astype("float32"))
    base["ndvi"] = ft.block_mean(layers["ndvi"].astype("float32"))
    out: dict[str, np.ndarray] = {}
    for name in (*FRACTION_NAMES, "height", "ndvi"):
        out.update(multi_scale(name, base[name]))
    elev = layers["elevation"].astype("float32")
    out["elevation"] = elev
    out["elevation_rel_1km"] = relative_elevation(elev)
    out["water_dist_m"] = water_distance(layers["cover"])
    return {n: out[n] for n in FEATURE_NAMES}


def sample_at_points(features: dict[str, np.ndarray], grid: data.Grid, lon, lat, crs: str | None = None,
                     max_fill_px: int = 2) -> np.ndarray:
    """The feature row at each point, from the 30 m cell that contains it.

    Returns an array (points x `FEATURE_NAMES`). A feature that is NaN in the cell
    is replaced by the mean of its finite neighbours within `max_fill_px` cells;
    points outside the grid give a row of NaN.
    """
    lon, lat = np.atleast_1d(np.asarray(lon, dtype=float)), np.atleast_1d(np.asarray(lat, dtype=float))
    crs = crs or utm_crs(float(lon.mean()), float(lat.mean()))
    x, y = transform("EPSG:4326", crs, lon.tolist(), lat.tolist())
    t = grid.transform
    col = np.floor((np.asarray(x) - t.c) / t.a).astype(int)
    row = np.floor((np.asarray(y) - t.f) / t.e).astype(int)
    inside = (row >= 0) & (row < grid.height) & (col >= 0) & (col < grid.width)
    out = np.full((len(lon), len(FEATURE_NAMES)), np.nan, dtype="float32")
    r = max_fill_px
    for j, name in enumerate(FEATURE_NAMES):
        a = features[name]
        for i in np.flatnonzero(inside):
            v = a[row[i], col[i]]
            if not np.isfinite(v) and r > 0:
                win = a[max(row[i] - r, 0): row[i] + r + 1, max(col[i] - r, 0): col[i] + r + 1]
                good = win[np.isfinite(win)]
                v = good.mean() if good.size else np.nan
            out[i, j] = v
    return out


# --------------------------------------------------------------------------- scenarios

# What a user can turn a polygon into: (cover code, key of the typical NDVI).
EDIT_COVERS = {
    "lawn": (GRASS, "lawn"),
    "trees": (TREES, "trees"),
    "car_park": (PARKING, "parking"),
    "paved": (PAVED, "paved"),
    "building": (BUILDING, "building"),
    "water": (WATER, "water"),
}


def typical_ndvi(layers: dict[str, np.ndarray]) -> dict[str, float]:
    """Median NDVI of each cover in the city today, used for edited pixels."""
    cover, ndvi = layers["cover"], layers["ndvi"]

    def med(code):
        values = ndvi[(cover == code) & np.isfinite(ndvi)]
        return float(np.median(values)) if len(values) else float("nan")

    return {"lawn": med(GRASS), "trees": med(TREES), "parking": med(PARKING), "paved": med(PAVED),
            "building": med(BUILDING), "water": med(WATER), "road": med(ROAD)}


def apply_edit(layers: dict[str, np.ndarray], mask10: np.ndarray, cover: str, height_m: float | None = None,
               ndvi_of: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """A copy of `layers` with the 10 m pixels in `mask10` turned into `cover`.

    Same semantics as `features.apply_edit`: new pixels get the city's typical NDVI
    for that cover (computed from `layers` unless `ndvi_of` is given), only
    buildings carry a height (`height_m`, 0 if not given), and `housing` lays out rows of
    20 m building, 10 m paving and 20 m lawn per 50 m. Rebuild the features with
    `build_features` afterwards.
    """
    ndvi_of = typical_ndvi(layers) if ndvi_of is None else ndvi_of
    out = {k: v.copy() for k, v in layers.items()}
    height_m = 0.0 if height_m is None else height_m
    if cover == "housing":
        row = np.arange(mask10.shape[0]) % ft.HOUSING_PERIOD_PX
        b, p = ft.HOUSING_BUILDING_PX, ft.HOUSING_PAVED_PX
        for name, rows in (("building", row < b), ("paved", (row >= b) & (row < b + p)), ("lawn", row >= b + p)):
            out = apply_edit(out, mask10 & rows[:, None], name, height_m, ndvi_of)
        return out
    if cover not in EDIT_COVERS:
        raise SystemExit(f"Unknown cover '{cover}'. Use one of {sorted(EDIT_COVERS) + ['housing']}")
    code, key = EDIT_COVERS[cover]
    out["cover"][mask10] = code
    out["height"][mask10] = height_m if code == BUILDING else 0.0
    out["ndvi"][mask10] = ndvi_of[key]
    return out


# ------------------------------------------------------------------------------- CLI


def folder_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--city", required=True, choices=sorted(CITIES))
    p.add_argument("--root", type=Path, default=CACHE_ROOT)
    p.add_argument("--s2-dates", type=int, default=8)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--vector-source", choices=VECTOR_SOURCES, default=None,
                   help="buildings, roads, rail, paving from OSM or (Vienna only) the Flächenmehrzweckkarte; "
                        "default fmzk for Vienna, osm elsewhere")
    args = p.parse_args()
    t0 = time.time()
    layers = build_layers(args.city, args.root, s2_dates=args.s2_dates, refresh=args.refresh,
                          vector_source=args.vector_source)
    feats = build_features(layers)
    np.savez_compressed(city_dir(args.city, args.root) / "features.npz", **feats)
    print(f"\n{args.city}: layers {({k: v.shape for k, v in layers.items()})}")
    print(f"features: {len(feats)} maps of shape {feats['building'].shape}")
    cover = layers["cover"]
    for code, name in enumerate(COVER_NAMES):
        print(f"  cover {name:9s} {100 * (cover == code).mean():5.1f} %")
    for n in ("building", "height", "ndvi", "elevation", "elevation_rel_1km", "water_dist_m"):
        print(f"  {n:18s} mean {np.nanmean(feats[n]):8.3f}  nan {100 * np.isnan(feats[n]).mean():.1f} %")
    print(f"downloaded whole files: { {k: round(v / 1e6, 1) for k, v in DOWNLOADED_BYTES.items()} } MB")
    print(f"cache on disk: {folder_mb(city_dir(args.city, args.root)):.1f} MB; runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
