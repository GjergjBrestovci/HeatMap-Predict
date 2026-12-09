"""The city pipeline on a synthetic city: known temperatures come out as known differences. No network."""

import json
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from rasterio.errors import RasterioIOError
from shapely.geometry import box, mapping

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


def _synthetic_city():
    """Four parks at PARK_C in built-up land at SEALED_C, one industrial site, four clear scenes."""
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
    return grid, scenes, wc10, np.full(grid.shape, 200.0, dtype="float32"), osm


def test_analyse_on_a_synthetic_city():
    grid, scenes, wc10, elev30, osm = _synthetic_city()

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


def _item(day, cloud, footprint, platform="landsat-8"):
    return SimpleNamespace(id=f"{platform} {day} {cloud}", datetime=datetime.fromisoformat(day),
                           geometry=mapping(footprint), properties={"eo:cloud_cover": cloud, "platform": platform})


def test_landsat_scenes_takes_the_clearest_whole_scenes_of_the_season(monkeypatch, tmp_path):
    grid, crs = cities.city_grid("graz")
    whole, west_missing = box(14, 46, 17, 48), box(15.44, 46, 17, 48)  # the second starts at the city centre
    found = [
        _item("2024-07-01", 5.0, whole),
        _item("2024-07-01", 2.0, whole),  # a second row of the same overpass, the clearer one
        _item("2024-07-09", 30.0, whole, "landsat-9"),
        _item("2024-08-02", 60.0, whole),  # the fourth clearest of three
        _item("2024-07-17", 80.0, whole),  # too cloudy
        _item("2024-05-30", 0.0, whole),  # not in the season
        _item("2024-07-25", 1.0, west_missing),  # does not cover the box
        _item("2024-06-15", 10.0, whole),  # its file cannot be read
    ]
    monkeypatch.setattr(data, "_search", lambda *args, **kwargs: found)

    def arrays(item, grid, cache, crs):
        if item.properties["eo:cloud_cover"] == 10.0:
            raise RasterioIOError("broken file")
        return item.id

    monkeypatch.setattr(data, "_landsat_item_arrays", arrays)

    scenes, n_found = cities.landsat_scenes(tmp_path, grid, crs, cities.NORTH, (2019, 2026), 3, False)

    assert n_found == 8
    assert scenes == {"2024-07-01_landsat-8": "landsat-8 2024-07-01 2.0",
                      "2024-07-09_landsat-9": "landsat-9 2024-07-09 30.0"}


def test_run_city_writes_the_results_and_leaves_the_cells_in_the_cache(monkeypatch, tmp_path):
    grid, scenes, wc10, elev30, osm = _synthetic_city()
    monkeypatch.setattr(cities, "city_grid", lambda key: (grid, "EPSG:32633"))
    monkeypatch.setattr(cities, "landsat_scenes", lambda *args: (scenes, 9))
    monkeypatch.setattr(eul, "worldcover", lambda *args: wc10)
    monkeypatch.setattr(eul, "elevation", lambda *args: elev30)
    monkeypatch.setattr(cities, "fetch_osm", lambda *args: osm)
    cache, out = tmp_path / "cache", tmp_path / "out"
    (cache / "graz").mkdir(parents=True)  # the downloads make it

    stats = cities.run_city("graz", cache, out, (2019, 2026), 80, False)

    assert stats == json.loads((out / "graz" / "stats.json").read_text(encoding="utf-8"))
    assert (stats["city"], stats["landsat_items_found"], stats["scenes_used"]) == ("Graz", 9, 4)
    assert stats["park_comparison"]["away_from_water_median_delta_c"] == pytest.approx(PARK_C - SEALED_C, abs=0.1)
    assert {path.name for path in (out / "graz").iterdir()} == {
        "stats.json", "scenes.csv", "scene_site.csv", "site_summary.csv", "class_summary.csv", "cooling_by_size.png",
        "parks_check.csv", "maps.png"}
    cells = np.load(cache / "graz" / "cells.npz")
    assert len(cells["X"]) == len(cells["y"]) > 0 and cells["X"].shape[1] == len(cells["names"])
    assert cities.compare(cache, out)["city"].tolist() == ["Graz"]  # the table reads what the run left


def test_compare_needs_the_cells_of_every_city_with_a_model(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "out"
    rng = np.random.default_rng(1)
    kinds = {"vienna": {"model": {}}, "graz": {"model": {}}, "linz": {"note": "too few clear scenes"}}
    for key, more in kinds.items():
        name, group = cities.CITIES[key][:2]
        (out / key).mkdir(parents=True)
        (out / key / "stats.json").write_text(
            json.dumps({"city": name, "group": group, "scenes_used": 4, "sites": {"park": 2}, **more}), encoding="utf-8")
        if "model" in more:  # one rule makes the temperature in both cities
            X = rng.normal(size=(400, 2))
            (cache / key).mkdir(parents=True)
            np.savez_compressed(cache / key / "cells.npz", X=X, y=3 * X[:, 0] + rng.normal(0, 0.1, 400),
                                names=np.array(["a", "b"]))

    table = cities.compare(cache, out).set_index("city")

    assert table.index.tolist() == ["Vienna", "Graz", "Linz"]
    assert table.loc["Graz", "vienna_model_r"] > 0.9
    assert table.loc[["Vienna", "Linz"], "vienna_model_r"].isna().all()  # Vienna itself, and a city without a model
    assert table.loc["Linz", "note"] == "too few clear scenes"
    written = (out / "summary.csv").read_bytes()
    assert b"vienna_model_r,vienna_model_slope,vienna_model_mae_c,predict_zero_mae_c" in written.splitlines()[0]

    (cache / "graz" / "cells.npz").unlink()
    with pytest.raises(SystemExit, match=r"for: graz\."):
        cities.compare(cache, out)
    assert (out / "summary.csv").read_bytes() == written  # not written again with the Vienna columns lost


def test_a_failed_city_fails_the_run_after_the_others_have_run(monkeypatch, tmp_path):
    ran = []

    def run_city(key, *args):
        ran.append(key)
        if key == "graz":
            raise OSError("no connection")

    monkeypatch.setattr(cities, "run_city", run_city)
    paths = ["--cache", str(tmp_path), "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["cities", "--city", "graz", "linz", *paths])
    with pytest.raises(SystemExit, match="^Failed: graz$"):
        cities.main()
    assert ran == ["graz", "linz"]
    monkeypatch.setattr(sys, "argv", ["cities", "--city", "linz", *paths])
    cities.main()  # no city failed: no error
