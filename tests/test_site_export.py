"""The site export: colours, overlays, vector files, and the committed page against the results. No network."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
gpd = pytest.importorskip("geopandas")
from affine import Affine
from PIL import Image
from rasterio.warp import transform
from shapely.geometry import box, shape

from uhi import data
from uhi import site_export as se

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
RESULTS = ROOT / "results"
X0, Y1 = 600000.0, 5345000.0  # a corner in UTM 33N, inside Vienna


def _luminance(colours):
    return colours.astype(float) @ np.array([0.2126, 0.7152, 0.0722])


def _lonlat_of_pixel(row, col, shape, bounds):
    """Centre of an overlay pixel as the page places it: linear in Web Mercator between the bounds."""
    (south, west), (north, east) = bounds
    merc = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    lon = west + (col + 0.5) / shape[1] * (east - west)
    y = merc(north) - (row + 0.5) / shape[0] * (merc(north) - merc(south))
    return lon, np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


# ---------------------------------------------------------------------------- colours


def test_palette_runs_through_its_stops():
    colours = se.palette(("#000000", "#ff0000", "#ffffff"), 5)
    assert colours.tolist() == [[0, 0, 0], [128, 0, 0], [255, 0, 0], [255, 128, 128], [255, 255, 255]]
    assert se.palette_hex(("#0d366b", "#7a1a22"), 2) == ["#0d366b", "#7a1a22"]


def test_every_step_of_the_diverging_ramp_is_its_own_colour():
    # The page reads a value back from the colour of a pixel, so no two steps may share one.
    colours = se.palette(se.DIVERGING)
    assert len({tuple(c) for c in colours}) == se.LEVELS


def test_ramps_run_light_to_dark_as_intended():
    div = _luminance(se.palette(se.DIVERGING, len(se.DIVERGING)))
    middle = len(se.DIVERGING) // 2
    assert np.all(np.diff(div[: middle + 1]) > 0) and np.all(np.diff(div[middle:]) < 0)  # grey middle is lightest
    assert np.all(np.diff(_luminance(se.palette(se.COOLING, len(se.COOLING)))) < 0)  # more cooling is darker


def test_encode_keeps_zero_for_no_value_and_clips():
    index = se.encode(np.array([np.nan, -9.0, -8.0, 0.0, 8.0, 20.0]), -8.0, 8.0)
    assert index.tolist() == [0, 1, 1, 128, 255, 255]


def test_decode_gives_back_the_value_within_half_a_step():
    values = np.linspace(-4, 4, 1001)
    back = se.decode(se.encode(values, -4.0, 4.0), -4.0, 4.0)
    assert np.abs(back - values).max() <= 8 / (se.LEVELS - 1) / 2 + 1e-9
    assert np.isnan(se.decode(np.array([0]), -4.0, 4.0))[0]


# ---------------------------------------------------------------------------- rasters


def test_overlay_cells_land_where_they_are():
    # A 90 m grid with three marked cells; after the move to Web Mercator each must sit at its own place.
    transform90 = Affine(90, 0, X0, 0, -90, Y1)
    values = np.full((60, 80), np.nan, dtype="float32")
    values[5:55, 5:75] = 0.0
    marks = {(10, 12): 3.0, (40, 70): -5.0, (52, 6): 7.0}
    for (r, c), v in marks.items():
        values[r, c] = v
    warped, bounds = se.to_web_mercator(values, transform90, data.CRS, oversample=3)
    assert set(np.unique(warped[np.isfinite(warped)]).tolist()) == {0.0, 3.0, -5.0, 7.0}  # nearest cell, no blending
    assert bounds[0][0] < bounds[1][0] and bounds[0][1] < bounds[1][1]
    for (r, c), v in marks.items():
        rows, cols = np.nonzero(warped == v)
        lon, lat = _lonlat_of_pixel(rows.mean(), cols.mean(), warped.shape, bounds)
        x, y = transform("EPSG:4326", data.CRS, [lon], [lat])
        assert abs(x[0] - (X0 + (c + 0.5) * 90)) < 20 and abs(y[0] - (Y1 - (r + 0.5) * 90)) < 20
    # the border that had no value stays empty
    assert np.isnan(warped[0, 0]) and np.isnan(warped[-1, -1])


def test_write_overlay_makes_a_palette_png_with_transparent_gaps(tmp_path):
    grid = data.Grid(Affine(30, 0, X0, 0, -30, Y1), 40, 30)
    values = np.linspace(-6, 6, 1200, dtype="float32").reshape(30, 40)
    values[:10, :10] = np.nan
    entry = se.write_overlay(tmp_path / "layer.png", values, grid, data.CRS, 4.0)
    image = Image.open(tmp_path / "layer.png")
    assert image.mode == "P" and image.info["transparency"] == 0
    assert image.size == (entry["width"], entry["height"])
    index = np.asarray(image)
    assert (index == 0).any() and index.max() == se.LEVELS
    palette = np.array(image.getpalette()[: 3 * (se.LEVELS + 1)]).reshape(-1, 3)
    np.testing.assert_array_equal(palette[1:], se.palette(se.DIVERGING))
    assert entry["domain"] == [-4.0, 4.0] and entry["cells"] == 1100 and entry["file"] == "layer.png"


def test_clip_empties_an_overlay_outside_the_city_limits(tmp_path):
    bounds = [[48.0, 16.0], [48.2, 16.3]]
    index = np.full((40, 60), 7, dtype="uint8")
    clipped = se.clip_index(index, bounds, box(16.1, 48.05, 16.2, 48.15))
    assert set(np.unique(clipped).tolist()) == {0, 7} and clipped[0, 0] == 0 and clipped[-1, -1] == 0
    row, col = np.argwhere(clipped == 7).mean(axis=0)
    lon, lat = _lonlat_of_pixel(row, col, clipped.shape, bounds)
    assert abs(lon - 16.15) < 0.003 and abs(lat - 48.10) < 0.003
    # the overlay writer applies it, and still counts every cell of the analysis
    grid = data.Grid(Affine(30, 0, X0, 0, -30, Y1), 40, 30)
    values = np.ones((30, 40), dtype="float32")
    lon, lat = transform(data.CRS, "EPSG:4326", [X0 + 300], [Y1 - 300])
    entry = se.write_overlay(tmp_path / "city.png", values, grid, data.CRS, 4.0,
                             limits=box(lon[0] - 0.002, lat[0] - 0.002, lon[0] + 0.002, lat[0] + 0.002))
    drawn = np.asarray(Image.open(tmp_path / "city.png")) > 0
    assert entry["cells"] == 1200 and 0 < drawn.sum() < drawn.size / 2


# ---------------------------------------------------------------------------- vectors


def test_geometry_and_values_are_rounded_for_json():
    geom = se.geometry_json(box(16.123456789, 48.2, 16.2, 48.3))
    assert geom["type"] == "Polygon"
    corners = {(16.123457, 48.2), (16.2, 48.2), (16.2, 48.3), (16.123457, 48.3)}
    assert {tuple(p) for p in geom["coordinates"][0]} == corners
    f = se.feature(geom, {"a": np.float64(1.23456), "b": np.nan, "c": np.int64(3), "d": np.bool_(True), "e": "Park"})
    assert f["properties"] == {"a": 1.235, "b": None, "c": 3, "d": True, "e": "Park"}
    json.dumps(f)


def _sites_and_summary():
    sites = gpd.GeoDataFrame(
        {"site": ["Big Park", "Rail yard", "Not analysed"]},
        geometry=[box(X0, Y1 - 400, X0 + 500, Y1), box(X0 + 1000, Y1 - 200, X0 + 1300, Y1),
                  box(X0, Y1 - 900, X0 + 100, Y1 - 800)],
        crs=data.CRS,
    )
    summary = pd.DataFrame({
        "site": ["Big Park", "Rail yard"], "kind": ["park", "sealed"], "size_class": ["medium", "railway"],
        "area_ha": [20.0, 6.0], "near_water": [True, False], "ndvi_s2": [0.71, 0.18], "scenes": [58, 59],
        "delta_median_c": [-4.26, 0.61], "delta_q25_c": [-5.0, 0.2], "delta_q75_c": [-3.9, 0.9],
        "lst_median_c": [33.1, 40.2],
    })
    return sites, summary


def test_sites_carry_their_results_and_only_analysed_sites_are_exported():
    sites, summary = _sites_and_summary()
    features = se.sites_features(sites, summary)
    assert [f["properties"]["name"] for f in features] == ["Big Park", "Rail yard"]
    park = features[0]
    assert park["properties"]["delta_c"] == -4.26 and park["properties"]["near_water"] is True
    assert park["properties"]["size_class"] == "medium" and park["properties"]["ndvi"] == 0.71
    lon, lat = park["geometry"]["coordinates"][0][0]
    assert 16.0 < lon < 17.0 and 48.0 < lat < 48.5  # longitude/latitude, not metres


def test_sites_stop_when_outlines_are_not_the_analysed_ones():
    sites, summary = _sites_and_summary()
    with pytest.raises(SystemExit, match="No outline"):
        se.sites_features(sites[sites["site"] != "Rail yard"], summary)
    summary.loc[0, "area_ha"] = 25.0
    with pytest.raises(SystemExit, match="area differ"):
        se.sites_features(sites, summary)


def test_stations_join_night_day_and_model():
    night = pd.DataFrame({
        "station_id": [5925, 5925, 5802, 5802], "name": ["Wien Innere Stadt"] * 2 + ["Wien Jubiläumswarte"] * 2,
        "lon": [16.367] * 2 + [16.265] * 2, "lat": [48.198] * 2 + [48.221] * 2, "altitude_m": [177.0] * 2 + [450.0] * 2,
        "window": ["evening", "night"] * 2, "median_dev_c": [2.686, 2.95, -1.2, 1.05],
        "q25_c": [2.0, 2.4, -1.8, -0.3], "q75_c": [3.2, 3.4, -0.5, 2.6], "n_nights": [141, 189, 141, 189],
        "green_300m": [0.061] * 2 + [0.97] * 2, "built_300m": [0.897] * 2 + [0.06] * 2,
        "built_500m": [0.877] * 2 + [0.07] * 2, "day_median_dev_c": [-0.319] * 2 + [np.nan] * 2,
    })
    day = pd.DataFrame({"station": ["Wien Innere Stadt"], "id": [5925], "air_median_c": [26.4],
                        "lst_median_c": [40.62], "gap_median_c": [14.4], "scenes": [74]})
    check = pd.DataFrame({"station_id": [5925], "window": ["night"], "predicted_dev_ridge_c": [2.84]})
    centre, hill = se.stations_features(night, day, check)
    p = centre["properties"]
    assert p["name"] == "Innere Stadt" and p["in_reference"] is True and p["altitude_m"] == 177
    assert p["night_dev_c"] == 2.95 and p["evening_dev_c"] == 2.686 and p["day_dev_c"] == -0.319
    assert p["night_model_c"] == 2.84 and "evening_model_c" not in p
    assert p["day_gap_c"] == 14.4 and p["day_scenes"] == 74
    assert centre["geometry"] == {"type": "Point", "coordinates": [16.367, 48.198]}
    assert hill["properties"]["in_reference"] is False and hill["properties"]["day_dev_c"] is None
    assert "day_gap_c" not in hill["properties"]


def test_sensors_take_the_held_out_value_in_zurich_and_the_transferred_one_elsewhere():
    predictions = pd.DataFrame({
        "city": ["Zurich", "Zurich", "Winterthur"], "station_id": ["P16", "P16", "W3"],
        "window": ["evening", "night", "night"],
        "lon": [8.5, 8.5, 8.72], "lat": [47.37, 47.37, 47.5], "elevation_m": [470.0, 470.0, 440.0],
        "observed_c": [-5.6, -3.1, 0.4], "cv_ridge_c": [-3.2, -2.5, np.nan], "transfer_ridge_c": [np.nan, np.nan, 0.9],
    })
    zurich, winterthur = se.sensors_features(predictions)
    assert zurich["properties"]["evening_dev_c"] == -5.6 and zurich["properties"]["night_model_c"] == -2.5
    assert zurich["properties"]["held_out"] is True
    assert winterthur["properties"]["night_model_c"] == 0.9 and winterthur["properties"]["held_out"] is False


def test_cell_squares_can_be_rebuilt_from_centre_and_half_edges():
    xs, ys = np.meshgrid(X0 + 45 + 90 * np.arange(0, 40, 13), Y1 - 45 - 90 * np.arange(0, 40, 13))
    cells = pd.DataFrame({
        "x": xs.ravel(), "y": ys.ravel(), "before_c": 4.123, "change_c": -2.671, "low_c": -3.61, "high_c": -1.74,
        "inside": [True] + [False] * (xs.size - 1), "features_outside_training": 0,
    })
    table = se.cell_table(cells, 90.0, data.CRS)
    assert table["columns"][:4] == ["lon", "lat", "before_c", "change_c"] and len(table["cells"]) == xs.size
    assert table["cells"][0][2:] == [4.123, -2.671, -3.61, -1.74, 1, 0] and table["cells"][1][6] == 0
    (ue, un), (ve, vn) = table["u"], table["v"]
    for (lon, lat, *_), x, y in zip(table["cells"], cells["x"], cells["y"]):
        # the page's corner: centre + u + v; it must be the cell's north-east corner to within centimetres
        cx, cy = transform("EPSG:4326", data.CRS, [lon + ue + ve], [lat + un + vn])
        assert abs(cx[0] - (x + 45)) < 0.2 and abs(cy[0] - (y + 45)) < 0.2


def test_scenario_entry_holds_the_result_with_its_band():
    summary = {"area_ha": 5.874, "cells_changed": 177, "cells_outside_training_range": 2,
               "inside": {"cells": 9, "mean_change_c": -2.673, "mean_low_c": -3.61, "mean_high_c": -1.737},
               "around": {"cells": 168, "mean_change_c": -0.093, "mean_low_c": -0.787, "mean_high_c": 0.601}}
    entry = se.scenario_entry("surface", "car_park_to_tree_park", "trees", summary, box(16.417, 48.267, 16.422, 48.271),
                              "scenarios/x.json", 90.0, "Vienna")
    assert entry["id"] == "surface_car_park_to_tree_park" and entry["title"] == "Car park → park with trees"
    assert entry["inside"] == {"cells": 9, "change_c": -2.673, "low_c": -3.61, "high_c": -1.737}
    assert entry["bounds"] == [[48.267, 16.417], [48.271, 16.422]] and entry["outline"]["type"] == "Polygon"
    # the air model's housing is a different recipe and is named differently
    air = se.scenario_entry("air", "field_to_housing", "housing", summary, box(8.46, 47.32, 8.47, 47.33), "y", 30.0,
                            "Zurich")
    assert air["title"] != se.SCENARIO_TITLES["field_to_housing"]


# -------------------------------------------------------------------- recomputed maps


class _Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_held_out_map_asks_each_fold_model_for_its_own_fold():
    fold = np.array([0, 1, 2, 2, 1, 0])
    rows = np.array([0, 1, 2, 5, 6, 7])
    out = se.held_out_map([_Constant(10), _Constant(11), _Constant(12)], np.zeros((6, 2)), fold, rows, (2, 4))
    np.testing.assert_array_equal(out, [[10, 11, 12, np.nan], [np.nan, 12, 11, 10]])


def test_close_stops_on_numbers_that_are_not_the_results():
    se.close(0.6412, 0.641, "error")
    with pytest.raises(SystemExit, match="not the one these results came from"):
        se.close(0.66, 0.641, "error")


# ------------------------------------------------------------- the committed page


def _meta():
    return json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))


def test_every_file_the_page_needs_is_there_and_small():
    meta = _meta()
    for entry in meta["rasters"].values():
        image = Image.open(SITE / "data" / entry["file"])
        assert image.size == (entry["width"], entry["height"]) and image.mode == "P"
        (south, west), (north, east) = entry["bounds"]
        assert south < north and west < east
    for key in ("sites", "stations", "sensors", "boundary"):
        assert (SITE / "data" / meta[key]["file"]).exists()
    assert len(meta["ramps"]["diverging"]) == se.LEVELS
    html = (SITE / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="((?!https?:|#|data:)[^"]+)"', html):
        assert (SITE / ref).exists(), ref
    assert se.folder_bytes(SITE) < 20e6


def test_air_layers_are_coloured_inside_their_city_only():
    meta = _meta()
    boundary = json.loads((SITE / "data" / meta["boundary"]["file"]).read_text(encoding="utf-8"))["features"]
    limits = {f["properties"]["name"].lower(): shape(f["geometry"]) for f in boundary}
    assert set(limits) == {"vienna", "zurich"}
    for city, outline in limits.items():
        entry = meta["rasters"][f"air_night_{city}"]
        index = np.asarray(Image.open(SITE / "data" / entry["file"]))
        assert (index > 0).mean() > 0.2  # the city itself is there
        np.testing.assert_array_equal(se.clip_index(index, entry["bounds"], outline), index)  # and nothing around it


def test_page_and_script_agree_on_element_ids():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    script = (SITE / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    used = set(re.findall(r"\$\('([^']+)'", script)) - {"cards-"}
    assert used and used <= ids | {"cards-surface", "cards-air"}, sorted(used - ids)
    assert {"cards-surface", "cards-air"} <= ids
    for value in re.findall(r'name="raster" value="([^"]+)"', html):
        assert value == "none" or f"{value}:" in script
    assert "tile.openstreetmap.org" in script and "OpenStreetMap" in script  # base map and its attribution


def test_exported_sites_are_the_analysed_ones():
    summary = pd.read_csv(RESULTS / "multi_scene" / "site_summary.csv")
    features = json.loads((SITE / "data" / "sites.geojson").read_text(encoding="utf-8"))["features"]
    props = pd.DataFrame([f["properties"] for f in features])
    assert props["name"].tolist() == summary["site"].tolist()
    assert (props["kind"] == "park").sum() == 95 and (props["kind"] == "sealed").sum() == 11
    np.testing.assert_allclose(props["delta_c"], summary["delta_median_c"], atol=1e-9)
    np.testing.assert_array_equal(props["near_water"], summary["near_water"])
    stations = json.loads((SITE / "data" / "stations.geojson").read_text(encoding="utf-8"))["features"]
    night = pd.read_csv(RESULTS / "night_stations" / "station_summary.csv")
    night = night[night["window"] == "night"].reset_index(drop=True)
    assert [s["properties"]["name"] for s in stations] == night["name"].str.removeprefix("Wien ").tolist()
    np.testing.assert_allclose([s["properties"]["night_dev_c"] for s in stations], night["median_dev_c"], atol=1e-9)


def test_exported_scenarios_are_the_committed_results():
    meta = _meta()
    surface = json.loads((RESULTS / "model" / "stats.json").read_text(encoding="utf-8"))["scenarios"]
    assert [s["id"] for s in meta["scenarios"]] == [f"surface_{n}" for n in surface] + [f"air_{n}" for n in surface]
    for s in meta["scenarios"]:
        if s["model"] == "surface":
            expect = surface[s["name"]]
        else:
            expect = json.loads((RESULTS / "air_model" / "scenarios" / f"{s['name']}_zurich_night.json").read_text(encoding="utf-8"))
        for part in ("inside", "around"):
            assert s[part]["cells"] == expect[part]["cells"]
            assert abs(s[part]["change_c"] - expect[part]["mean_change_c"]) <= 0.00051
            assert abs(s[part]["low_c"] - expect[part]["mean_low_c"]) <= 0.00051
        table = json.loads((SITE / "data" / s["cells_file"]).read_text(encoding="utf-8"))
        assert len(table["cells"]) == expect["cells_changed"] == s["inside"]["cells"] + s["around"]["cells"]
        inside = [c[3] for c in table["cells"] if c[6]]
        assert len(inside) == s["inside"]["cells"]
        assert abs(np.mean(inside) - expect["inside"]["mean_change_c"]) < 0.001


def _panel_numbers():
    """What every number in the page's side panel must be, from the result files."""
    load = lambda *parts: json.loads(RESULTS.joinpath(*parts).read_text(encoding="utf-8"))
    parks, stations = load("multi_scene", "stats.json"), load("stations", "stats.json")
    nights, split = load("night_stations", "stats.json"), load("warming_split", "stats.json")
    model, air = load("model", "stats.json"), load("air_model", "stats.json")
    night = pd.read_csv(RESULTS / "night_stations" / "station_summary.csv")
    night = night[night["window"] == "night"].set_index("name")["median_dev_c"]
    held_out = model["cross_validation"]["boosting"]["away_from_training_blocks"]
    air_night = air["windows"]["night"]
    headline = parks["headline_away_from_water_median_delta_c"]
    return {
        "model_scenes": model["target"]["scenes_recent"], "model_mae": held_out["mae"], "model_r2": held_out["r2"],
        "air_vienna_r": air_night["vienna_check"]["ridge"]["r"], "air_band": air_night["band_error_c"],
        "air_mae": air_night["zurich_block_cv"]["ridge"]["mae"], "air_r2": air_night["zurich_block_cv"]["ridge"]["r2"],
        "park_scenes": parks["overpasses_used"], "parks": parks["parks"], "parks_near_water": parks["parks_near_water"],
        "park_small": headline["small"], "park_medium": headline["medium"], "park_large": headline["large"],
        "park_near_water": parks["near_water_median_delta_c"],
        "park_ndvi_slope": -parks["relation_away_from_water"]["slope_c_per_0.1_ndvi"],
        "park_ndvi_r": parks["relation_away_from_water"]["pearson_r_delta_vs_ndvi_s2"],
        "gap_median": stations["surface_minus_air_median_c"], "gap_pairs": stations["station_scene_pairs"],
        "air_per_surface": stations["between_places_300m_below_300m_altitude"]["air_per_lst"],
        "night_range": nights["selections"]["hot_calm_clear"]["night"]["range_of_medians_c"],
        "day_range": nights["daytime_0940_utc"]["range_of_medians_c"],
        "night_innere_stadt": night["Wien Innere Stadt"], "night_mariabrunn": night["Wien Mariabrunn"],
        "warming_urban": split["headline"]["urban_air_warming_c"],
        "warming_regional": split["headline"]["regional_air_warming_c"],
        "warming_extra": split["headline"]["urban_extra_air_warming_c"],
        "converted_ha": split["surface"]["converted_ha"],
        "converted_farmland": split["surface"]["converted_land"]["stable_farmland"]["effect"]["weighted_mean_c"],
        "scenario_surface_tree_park": model["scenarios"]["car_park_to_tree_park"]["inside"]["mean_change_c"],
        "scenario_air_tree_park": air["scenarios"]["car_park_to_tree_park"]["inside"]["mean_change_c"],
    }


def test_numbers_in_the_side_panel_are_the_results():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    shown = re.findall(r'<span data-n="([^"]+)">([^<]+)</span>', html)
    expected = _panel_numbers()
    assert {key for key, _ in shown} == set(expected)
    for key, text in shown:
        number = text.replace("−", "-").replace(",", "").replace("+", "")
        decimals = len(number.split(".")[1]) if "." in number else 0
        assert abs(float(number) - expected[key]) <= 0.5 * 10**-decimals + 1e-6, (key, text, expected[key])
