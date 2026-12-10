"""Pan-European layout features on small synthetic arrays; no network."""

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from rasterio.warp import transform
from shapely.geometry import LineString, Polygon

from uhi import data
from uhi import eu_layout as eu

CRS = "EPSG:32632"


def _grid(n30=20, res=30.0):
    return data.make_grid((500000, 5200000, 500000 + n30 * res, 5200000 + n30 * res), res, 15.0)


def _layers(n30=20):
    n = n30 * 3
    cover = np.full((n, n), eu.GRASS, dtype="uint8")
    cover[:, : n // 2] = eu.BUILDING
    cover[:6, -6:] = eu.WATER
    cover[-6:, -6:] = eu.TREES
    height = np.where(cover == eu.BUILDING, 12.0, 0.0).astype("float32")
    ndvi = np.select([cover == eu.BUILDING, cover == eu.GRASS, cover == eu.TREES], [0.1, 0.5, 0.8], -0.05)
    yy = np.arange(n30, dtype="float32")[:, None] * np.ones((1, n30), dtype="float32")
    return {"cover": cover, "height": height, "ndvi": ndvi.astype("float32"), "elevation": 400 + 2 * yy}


def _lonlat_of_cell(grid, row, col):
    t = grid.transform
    x, y = t.c + (col + 0.5) * 30, t.f - (row + 0.5) * 30
    lon, lat = transform(CRS, "EPSG:4326", [x], [y])
    return np.array(lon), np.array(lat)


def test_cover_fractions_from_a_synthetic_class_raster():
    cover = np.full((6, 6), eu.GRASS, dtype="uint8")
    cover[:3, :3] = eu.BUILDING            # the first 30 m pixel is all building
    cover[3, 3:] = eu.ROAD                 # 3 of 9 in pixel (1, 1)
    cover[0, 5] = eu.NONE                  # 1 of 9 unmapped in pixel (0, 1)
    f = eu.cover_fractions(cover)
    assert f["building"].shape == (2, 2)
    assert f["building"][0, 0] == pytest.approx(1.0)
    assert f["road"][1, 1] == pytest.approx(3 / 9)
    assert f["unmapped"][0, 1] == pytest.approx(1 / 9)
    assert sum(f.values()) == pytest.approx(np.ones((2, 2)))


def test_road_lines_are_buffered_by_class_and_tunnels_are_dropped():
    lines = gpd.GeoDataFrame(
        {"cls": ["motorway", "footway", "residential"], "tunnel": [False, False, True]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)]),
                  LineString([(0, 80), (100, 80)])], crs=CRS)
    out = eu.buffer_lines(lines, eu.ROAD_WIDTH_M)
    assert len(out) == 2  # the tunnel is gone
    widths = (out.geometry.area / 100).tolist()
    assert widths[0] == pytest.approx(eu.ROAD_WIDTH_M["motorway"], abs=1.5)
    assert widths[1] == pytest.approx(eu.ROAD_WIDTH_M["footway"], abs=1.5)


def test_osm_shapes_are_rasterised_in_priority_order():
    grid10 = data.make_grid((0, 0, 100, 100), 10.0, 0.0)
    wc = np.full(grid10.shape, eu.GRASS, dtype="uint8")
    road = gpd.GeoDataFrame(geometry=[Polygon([(0, 40), (100, 40), (100, 60), (0, 60)])])
    bld = gpd.GeoDataFrame(geometry=[Polygon([(40, 30), (60, 30), (60, 70), (40, 70)])])
    cover = eu.assemble_cover(wc, {"road": road, "building": bld}, grid10)
    assert cover[5, 0] == eu.ROAD
    assert cover[5, 5] == eu.BUILDING      # the building is drawn over the road
    assert cover[0, 0] == eu.GRASS
    assert (cover == eu.ROAD).sum() == 2 * 10 - 4
    assert (cover == eu.BUILDING).sum() == 4 * 2


def test_worldcover_classes_are_mapped_and_built_up_becomes_other_built_up():
    wc = np.array([[10, 20, 30], [40, 50, 60], [80, 90, 0]], dtype="uint8")
    out = eu.map_worldcover(wc)
    assert out.tolist() == [[eu.TREES, eu.GRASS, eu.GRASS], [eu.CROP, eu.BUILTUP, eu.BARE],
                            [eu.WATER, eu.GRASS, eu.NONE]]


def test_relative_elevation_is_zero_on_a_plane_and_negative_in_a_pit():
    plane = np.full((80, 80), 300.0, dtype="float32")
    assert np.nanmax(np.abs(eu.relative_elevation(plane))) == pytest.approx(0, abs=1e-3)
    pit = plane.copy()
    pit[38:42, 38:42] = 290.0
    rel = eu.relative_elevation(pit)
    assert rel[40, 40] < -8
    assert rel[0, 0] == pytest.approx(0, abs=0.5)


def test_feature_names_match_the_built_dict_and_have_no_coordinates():
    feats = eu.build_features(_layers())
    assert list(feats) == eu.FEATURE_NAMES
    assert not any(n in ("x", "y", "lon", "lat", "city") for n in eu.FEATURE_NAMES)
    assert {a.shape for a in feats.values()} == {(20, 20)}
    assert feats["building"][10, 0] == pytest.approx(1.0)
    assert feats["height"][10, 0] == pytest.approx(12.0)
    assert feats["building_500m"][10, 0] < 1.0
    assert feats["water_dist_m"][10, 0] > feats["water_dist_m"][0, 18]


def test_sample_at_points_reads_the_containing_cell_and_nan_outside():
    feats = eu.build_features(_layers())
    grid = _grid()
    lon, lat = _lonlat_of_cell(grid, 10, 0)
    far_lon, far_lat = transform(CRS, "EPSG:4326", [grid.bounds[0] - 5000], [grid.bounds[3] - 300])
    rows = eu.sample_at_points(feats, grid, np.r_[lon, far_lon], np.r_[lat, far_lat], crs=CRS)
    assert rows.shape == (2, len(eu.FEATURE_NAMES))
    assert rows[0, eu.FEATURE_NAMES.index("building")] == pytest.approx(1.0)
    assert np.isnan(rows[1]).all()


def test_sample_at_points_fills_a_missing_cell_from_its_neighbours():
    feats = eu.build_features(_layers())
    feats["ndvi"] = feats["ndvi"].copy()
    feats["ndvi"][10, 10] = np.nan
    lon, lat = _lonlat_of_cell(_grid(), 10, 10)
    row = eu.sample_at_points(feats, _grid(), lon, lat, crs=CRS)[0]
    assert np.isfinite(row[eu.FEATURE_NAMES.index("ndvi")])


def test_typical_ndvi_per_cover():
    t = eu.typical_ndvi(_layers())
    assert t["building"] == pytest.approx(0.1)
    assert t["lawn"] == pytest.approx(0.5)
    assert t["trees"] == pytest.approx(0.8)


def test_apply_edit_changes_cover_ndvi_and_height_and_leaves_the_input_alone():
    layers = _layers()
    before = {k: v.copy() for k, v in layers.items()}
    mask = np.zeros(layers["cover"].shape, dtype=bool)
    mask[0:20, 40:50] = True                          # grass
    out = eu.apply_edit(layers, mask, "building", height_m=15.0)
    assert (out["cover"][mask] == eu.BUILDING).all()
    assert (out["height"][mask] == 15.0).all()
    assert out["ndvi"][mask] == pytest.approx(0.1)    # typical building NDVI
    for k in layers:
        assert np.array_equal(layers[k], before[k])
    f0, f1 = eu.build_features(layers), eu.build_features(out)
    assert f1["building"][3, 14] > f0["building"][3, 14]
    assert f1["ndvi_150m"][3, 14] < f0["ndvi_150m"][3, 14]

    trees = eu.apply_edit(layers, mask, "trees")
    assert (trees["cover"][mask] == eu.TREES).all() and (trees["height"][mask] == 0).all()
    assert trees["ndvi"][mask] == pytest.approx(0.8)
    water = eu.apply_edit(layers, mask, "water")
    assert eu.build_features(water)["water_dist_m"][5, 15] < eu.build_features(layers)["water_dist_m"][5, 15]


def test_apply_edit_housing_lays_rows_and_unknown_cover_is_rejected():
    layers = _layers()
    mask = np.zeros(layers["cover"].shape, dtype=bool)
    mask[:, 30:50] = True
    out = eu.apply_edit(layers, mask, "housing", height_m=9.0)
    share = (out["cover"][mask] == eu.BUILDING).mean()
    assert share == pytest.approx(0.4, abs=0.05)
    assert (out["height"][mask & (out["cover"] == eu.BUILDING)] == 9.0).all()
    with pytest.raises(SystemExit):
        eu.apply_edit(layers, mask, "lava")


# ---- Vienna: the Flächenmehrzweckkarte as the vector source -----------------------------

from uhi import features as ft


def test_fmzk_built_classes_map_onto_eu_cover_and_green_classes_are_left_to_worldcover():
    fm = np.array([[ft.BUILDING, ft.ROAD, ft.PAVED, ft.RAIL, ft.GRASS],
                   [ft.FOREST, ft.FIELD, ft.WATER, ft.OTHER, ft.NONE]], dtype="uint8")
    out = eu.map_fmzk(fm)
    assert out.tolist() == [[eu.BUILDING, eu.ROAD, eu.PAVED, eu.RAIL, eu.NONE],
                            [eu.NONE, eu.NONE, eu.NONE, eu.NONE, eu.NONE]]


def test_fmzk_is_drawn_over_worldcover_where_it_has_a_built_class():
    base = np.array([[eu.TREES, eu.BUILTUP], [eu.GRASS, eu.WATER]], dtype="uint8")
    vec = np.array([[eu.NONE, eu.BUILDING], [eu.ROAD, eu.NONE]], dtype="uint8")
    out = eu.overlay_cover(base, vec)
    assert out.tolist() == [[eu.TREES, eu.BUILDING], [eu.ROAD, eu.WATER]]
    assert base[0, 1] == eu.BUILTUP  # input untouched


def test_paste_onto_places_a_smaller_aligned_grid_inside_a_larger_one():
    big = data.make_grid((0, 0, 100, 80), 10.0, 0.0)        # 10 x 8 pixels
    small = data.make_grid((20, 30, 50, 60), 10.0, 0.0)     # 3 x 3, starting at col 2, row 2
    src = np.arange(9, dtype="uint8").reshape(3, 3) + 1
    out = eu.paste_onto(src, small, big, fill=0)
    assert out.shape == big.shape
    assert out[2:5, 2:5].tolist() == src.tolist()
    assert out.sum() == src.sum()
    # a source sticking out of the target is clipped
    wide = data.make_grid((80, 0, 120, 10), 10.0, 0.0)
    out2 = eu.paste_onto(np.ones((1, 4), dtype="uint8"), wide, big, fill=0)
    assert out2[7, 8:].tolist() == [1, 1] and out2.sum() == 2


def test_paste_onto_rejects_grids_that_are_not_aligned():
    big = data.make_grid((0, 0, 100, 100), 10.0, 0.0)
    off = data.make_grid((5, 5, 35, 35), 10.0, 5.0)
    with pytest.raises(ValueError):
        eu.paste_onto(np.zeros((3, 3)), off, big, fill=0)


def test_vector_source_defaults_to_fmzk_for_vienna_only():
    assert eu.default_vector_source("vienna") == "fmzk"
    assert eu.default_vector_source("zurich") == "osm"


def test_ghsl_tiles_of_the_three_cities_match_the_files():
    # R4_C19 spans x -41,000 to 959,000 m and y 5,000,000 to 6,000,000 m (read from the tile).
    assert eu.ghsl_tile_ids(eu.CITIES["zurich"]) == ["R4_C19"]
    assert eu.ghsl_tile_ids(eu.CITIES["winterthur"]) == ["R4_C19"]
    assert eu.ghsl_tile_ids(eu.CITIES["vienna"]) == ["R4_C20"]


def test_check_tile_window_is_centred_and_one_overpass_tile_wide():
    grid30 = eu.city_grid("vienna")
    crs = eu.city_crs("vienna")
    (rows, cols), sub = eu.tile_slices(grid30, crs, *eu.CHECK_TILES["centre"])
    assert rows.stop - rows.start == eu.CHECK_TILE_PX == sub.height
    assert sub.width * 30.0 < eu.TILE_M
    assert sub.transform.c == pytest.approx(grid30.transform.c + cols.start * 30.0)
    with pytest.raises(ValueError):
        eu.tile_slices(grid30, crs, 10.0, 48.2)


def test_a_refused_overpass_box_is_fetched_in_quarters_and_merged():
    calls = []

    def post(query, retries):
        calls.append(query)
        if len(calls) == 1:
            raise SystemExit("Overpass did not answer")
        return {"elements": [{"type": "way", "id": 7}, {"type": "way", "id": len(calls)}]}

    out = eu.fetch_box(47.0, 8.0, 47.1, 8.1, post=post)
    assert len(calls) == 5                       # the box, then its four quarters
    assert sorted(el["id"] for el in out["elements"]) == [2, 3, 4, 5, 7]   # way 7 is in every quarter, kept once


def test_overpass_gives_up_after_the_last_split_level():
    def post(query, retries):
        raise SystemExit("Overpass did not answer")

    with pytest.raises(SystemExit):
        eu.fetch_box(47.0, 8.0, 47.1, 8.1, post=post)
