"""The city pipeline on a synthetic city: known temperatures come out as known differences. No network."""

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box

from uhi import cities, core, data
from uhi import eu_layout as eul

SEALED_C, PARK_C = 40.0, 34.0
CLEAR = 21824
N = 198  # 30 m pixels: 66 cells of 90 m, 3 x 3 blocks


def _dn(celsius: np.ndarray) -> np.ndarray:
    return np.round((celsius + 273.15 - core.ST_OFFSET_K) / core.ST_SCALE)


def _way(ident, tags, ring):
    return {"type": "way", "id": ident, "tags": tags, "geometry": [{"lon": x, "lat": y} for x, y in ring]}


def test_osm_polygons_reads_ways_and_relations():
    ring = [(16.0, 48.0), (16.01, 48.0), (16.01, 48.01), (16.0, 48.01), (16.0, 48.0)]
    relation = {"type": "relation", "id": 7, "tags": {"landuse": "industrial"}, "members": [
        {"type": "way", "role": "outer", "geometry": [{"lon": x, "lat": y} for x, y in ring[:3]]},
        {"type": "way", "role": "outer", "geometry": [{"lon": x, "lat": y} for x, y in ring[2:]]},
    ]}
    out = cities.osm_polygons([_way(1, {"leisure": "park", "name": "Green"}, ring), relation], "EPSG:32633")
    assert out["kind"].tolist() == ["park", "industrial"]
    assert out["name"].tolist() == ["Green", "industrial 7"]
    assert out.area.iloc[0] == pytest.approx(out.area.iloc[1])  # the two half rings were joined


def test_analyse_on_a_synthetic_city():
    grid = data.make_grid((0, 0, N * 30, N * 30), 30.0, 0.0)
    squares = {"Park A": (600, 600, 1200), "Park B": (2400, 900, 3000), "Park C": (900, 3600, 1500),
               "Park D": (3900, 3900, 4500)}
    parks = {name: box(x, y, x + (hi - x), y + (hi - x)) for name, (x, y, hi) in squares.items()}
    plant = box(3000, 2100, 3600, 2700)  # 36 ha of industry
    osm = gpd.GeoDataFrame({"name": [*parks, "Plant"], "kind": ["park"] * len(parks) + ["industrial"],
                            "geometry": [*parks.values(), plant]}, crs="EPSG:32633")

    def raster(res):
        shape = (N * 30 // res, N * 30 // res)
        ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
        x, y = (xs + 0.5) * res, N * 30 - (ys + 0.5) * res
        return sum((x >= g.bounds[0]) & (x < g.bounds[2]) & (y >= g.bounds[1]) & (y < g.bounds[3])
                   for g in parks.values()).astype(bool)

    wc10 = np.where(raster(10), 10, 50).astype("uint8")  # trees in the parks, built-up elsewhere
    green = raster(30)
    rng = np.random.default_rng(0)
    scenes = {}
    for i in range(4):
        lst = np.where(green, PARK_C, SEALED_C) + i  # a warmer day shifts everything
        scenes[f"2024-07-0{i + 1}_landsat-8"] = {
            "lwir11": _dn(lst + rng.normal(0, 0.05, lst.shape)).astype("uint16"),
            "red": np.where(green, 8000, 12000).astype("uint16"),
            "nir08": np.where(green, 20000, 13000).astype("uint16"),
            "qa_pixel": np.full(lst.shape, CLEAR, dtype="uint16"),
        }
    elev30 = np.full(grid.shape, 200.0, dtype="float32")

    out = cities.analyse(scenes, wc10, elev30, osm, grid)

    assert out["scenes_used"] == 4
    assert out["sites"]["kind"].value_counts().to_dict() == {"park": 4, "sealed": 1}
    stats = out["parks"]["stats"]
    assert stats["sealed_sites"] == ["industrial 1"]
    assert stats["away_from_water_median_delta_c"] == pytest.approx(PARK_C - SEALED_C, abs=0.1)
    fitted = out["model"]["stats"]
    assert fitted["cross_validation"]["boosting"]["all_test_cells"]["r2"] > 0.7  # four small parks
    check = fitted["check_parks"]
    assert check["parks"] == 4
    assert check["park_minus_sealed_away_from_water_c"]["observed"] == pytest.approx(PARK_C - SEALED_C, abs=0.6)  # cells on a park edge are mixed
    assert check["park_minus_sealed_away_from_water_c"]["predicted"] == pytest.approx(PARK_C - SEALED_C, abs=1.5)
    # the Vienna-model test: a city against itself must come out as a near-perfect fit
    cells = {k: out["model"][k] for k in ("X", "y", "names")}
    assert cities.transfer(cells, cells)["r"] > 0.95


def test_every_city_has_a_grid_of_the_same_size():
    shapes = {cities.city_grid(key)[0].shape for key in cities.CITIES}
    assert all(abs(h - 534) <= 1 and abs(w - 534) <= 1 for h, w in shapes)
    assert cities.city_grid("buenos_aires")[1] == eul.utm_crs(-58.38, -34.6) == "EPSG:32721"
