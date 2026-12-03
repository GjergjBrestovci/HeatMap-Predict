"""The what-if step: which sites it takes, and how it writes down what the scenario tool says. No network.

The run itself, with a fitted model, is at the end of tests/test_model_offline.py; that the committed
table is what the page shows is in tests/test_site_export.py.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from uhi import data, what_if

X0, Y0 = 600000.0, 5340000.0


def _square(x, y, ha):
    side = (ha * 1e4) ** 0.5
    return box(X0 + x, Y0 + y, X0 + x + side, Y0 + y + side)


def _landuse():
    rows = [  # OBJECTID, district, class, hectares
        (11, "11", what_if.CAR_PARK, 1.2), (12, "11", what_if.CAR_PARK, 3.0), (13, "02", what_if.CAR_PARK, 2.0),
        (14, "11", what_if.CAR_PARK, 0.99), (15, "02", "Acker", 9.0), (16, "21", what_if.CAR_PARK, 1.0),
    ]
    return gpd.GeoDataFrame(
        {"OBJECTID": [r[0] for r in rows], "BEZ": [r[1] for r in rows], "NUTZUNG_LEVEL3": [r[2] for r in rows]},
        geometry=[_square(1000 * i, 0, r[3]) for i, r in enumerate(rows)], crs=data.CRS)


def test_car_parks_are_the_class_of_the_land_use_map_from_one_hectare_on():
    parks = what_if.car_parks(_landuse())
    assert parks["id"].tolist() == [12, 13, 11, 16]  # the largest first; 0.99 ha and the field are left out
    assert parks["site"].tolist() == ["car_park-12", "car_park-13", "car_park-11", "car_park-16"]
    assert parks["name"].tolist() == ["Parkplatz Simmering 1", "Parkplatz Leopoldstadt 1", "Parkplatz Simmering 2",
                                      "Parkplatz Floridsdorf 1"]  # numbered by size within the district
    assert parks["area_ha"].round(2).tolist() == [3.0, 2.0, 1.2, 1.0] and set(parks["kind"]) == {"car_park"}
    assert parks["lon"].between(16, 17).all() and parks["lat"].between(48, 48.5).all()  # a point in longitude/latitude
    assert len(set(what_if.DISTRICTS)) == 23


def _study():
    outlines = gpd.GeoDataFrame({"site": ["Small Park", "Big Park", "Not in the study"]},
                                geometry=[_square(0, 0, 2.0), _square(2000, 0, 30.0), _square(5000, 0, 4.0)], crs=data.CRS)
    summary = pd.DataFrame({"site": ["Big Park", "Small Park", "Rail yard"], "kind": ["park", "park", "sealed"],
                            "area_ha": [30.0, 2.0, 6.0]})
    return outlines, summary


def test_parks_are_those_of_the_study_in_its_order_with_its_outlines():
    outlines, summary = _study()
    parks = what_if.parks(outlines, summary)
    assert parks["name"].tolist() == ["Big Park", "Small Park"] and parks["site"].tolist() == ["park-1", "park-2"]
    assert parks["area_ha"].round(2).tolist() == [30.0, 2.0] and parks["district"].isna().all()
    with pytest.raises(SystemExit, match="No outline"):
        what_if.parks(outlines[outlines["site"] != "Big Park"], summary)
    summary.loc[0, "area_ha"] = 25.0
    with pytest.raises(SystemExit, match="area differ"):
        what_if.parks(outlines, summary)


def test_every_kind_of_site_gets_covers_the_scenario_tool_knows():
    from uhi import features as ft
    assert set(what_if.CHANGES) == {"car_park", "park"}
    for covers in what_if.CHANGES.values():
        assert len(covers) == 2 and set(covers) <= set(ft.EDIT_COVERS) | {"housing"}


def _cells(inside):
    return pd.DataFrame({"before_c": [4.0, 5.0, 1.0], "change_c": [-2.0, -3.0, -0.1], "inside": inside})


def test_a_line_of_the_table_is_what_the_scenario_tool_said():
    site = next(what_if.car_parks(_landuse()).itertuples())
    told = {"area_ha": 3.0, "cells_changed": 3, "cells_outside_training_range": 1,
            "inside": {"cells": 2, "mean_change_c": -2.5, "mean_low_c": -3.4, "mean_high_c": -1.6, "strongest_change_c": -3.0},
            "around": {"cells": 1, "mean_change_c": -0.1, "mean_low_c": -0.8, "mean_high_c": 0.6, "strongest_change_c": -0.1}}
    row = what_if.summary_row(site, "trees", _cells([True, True, False]), told, 0.02)
    assert list(row) == what_if.SUMMARY_COLUMNS
    assert (row["site"], row["cover"], row["inside_cells"], row["around_cells"]) == ("car_park-12", "trees", 2, 1)
    assert row["before_c"] == 4.5 and row["change_c"] == -2.5 and (row["low_c"], row["high_c"]) == (-3.4, -1.6)
    assert row["strongest_change_c"] == -3.0 and row["building_share"] == 0.02
    # a site that holds no cell centre has no number of its own: nothing is made up for it
    del told["inside"]
    row = what_if.summary_row(site, "lawn", _cells([False, False, False]), told, 0.0)
    assert row["inside_cells"] == 0 and np.isnan(row["change_c"]) and np.isnan(row["before_c"])
    assert row["around_change_c"] == -0.1 and row["strongest_change_c"] == -0.1


def test_stats_and_files(tmp_path):
    sites = what_if.car_parks(_landuse()).head(2)
    rows = []
    for site, (trees, lawn) in zip(sites.itertuples(), [(-2.5, -1.5), (np.nan, np.nan)]):
        for cover, change in (("trees", trees), ("lawn", lawn)):
            row = {c: getattr(site, c) for c in what_if.SITE_COLUMNS}
            row.update(building_share=0.5 if site.id == 13 else 0.0, cover=cover, cells_changed=120,
                       inside_cells=0 if np.isnan(change) else 3, before_c=4.0, change_c=change,
                       low_c=change - 0.9, high_c=change + 0.9, around_cells=117, around_change_c=-0.05,
                       around_low_c=-0.7, around_high_c=0.6, strongest_change_c=-3.0, cells_outside_training_range=0)
            rows.append(row)
    summary = pd.DataFrame(rows, columns=what_if.SUMMARY_COLUMNS)
    stats = what_if.stats(summary)
    assert stats["sites"] == 2 and stats["scenarios"] == 4
    kind = stats["kinds"]["car_park"]
    assert kind["sites"] == 2 and kind["mostly_building"] == 1 and kind["area_ha"]["total"] == pytest.approx(5.0)
    assert kind["covers"]["trees"] == {"with_a_cell_inside": 1, "without_a_cell_inside": 1, "min_change_c": -2.5,
                                       "median_change_c": -2.5, "max_change_c": -2.5, "band_excludes_zero": 1, "cells": 240}
    cells = pd.DataFrame({"site": "car_park-12", "cover": "trees", "row": [1], "col": [2], "x": [X0 + 45.04], "y": [Y0],
                          "before_c": [4.12346], "change_c": [-2.5], "low_c": [-3.4], "high_c": [-1.6], "inside": [True],
                          "features_outside_training": [0]})
    what_if.write(sites, summary, cells, tmp_path)
    back = pd.read_csv(tmp_path / "summary.csv")
    assert back.columns.tolist() == what_if.SUMMARY_COLUMNS and back["change_c"].isna().sum() == 2
    assert pd.read_csv(tmp_path / "cells.csv").loc[0, "before_c"] == 4.1235
    outlines = json.loads((tmp_path / "sites.geojson").read_text(encoding="utf-8"))["features"]
    assert [f["properties"]["site"] for f in outlines] == ["car_park-12", "car_park-13"]
    assert 16 < outlines[0]["geometry"]["coordinates"][0][0][0] < 17
    assert json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))["sites"] == 2
