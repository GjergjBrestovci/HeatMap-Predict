"""The written report: its numbers are the results, its figures exist, and the PDF is the Markdown."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from uhi import report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SOURCE = ROOT / "docs" / "report.md"
PDF = ROOT / "docs" / "report.pdf"


# --- layout helpers, on small pieces of HTML ---------------------------------------------


def test_an_image_with_an_italic_line_becomes_a_figure():
    html = '<p>Before.</p>\n<p><img alt="a" src="a.png"></p>\n<p><em>Figure 1. A <strong>plot</strong>.</em></p>\n<p><em>Not a caption.</em></p>'
    out = report.figures(html)
    assert '<figure><img alt="a" src="a.png"><figcaption>Figure 1. A <strong>plot</strong>.</figcaption></figure>' in out
    assert "<p><em>Not a caption.</em></p>" in out and "<p>Before.</p>" in out


def test_only_tables_with_many_rows_may_break_across_pages():
    row = "<tr><td>x</td></tr>"
    short, long = f"<table>{row * 4}</table>", f"<table>{row * 9}</table>"
    out = report.long_tables(short + "<p>between</p>" + long)
    assert out == short + "<p>between</p>" + long.replace("<table>", '<table class="long">')


def test_labels_and_table_lead_ins_stay_with_what_follows():
    html = "<p><strong>Limits.</strong></p><ul><li>one</li></ul><p>Plain <strong>text</strong>.</p><p>As follows:</p>\n<table></table>"
    out = report.labels(html)
    assert '<p class="label"><strong>Limits.</strong></p>' in out
    assert '<p class="label">As follows:</p>\n<table>' in out
    assert "<p>Plain <strong>text</strong>.</p>" in out


def test_sections_run_from_heading_to_heading():
    out = report.sections("<h1>T</h1><p>lead</p><h2>A</h2><p>a</p><h2>B</h2><p>b</p>")
    assert out == "<h1>T</h1><p>lead</p><section><h2>A</h2><p>a</p></section><section><h2>B</h2><p>b</p></section>"


def test_digest_ignores_line_endings_and_notices_a_changed_word():
    assert report.source_digest("a\r\nb\n") == report.source_digest("a\nb\n")
    assert report.source_digest("a\nb\n") != report.source_digest("a\nc\n")


def test_pdf_facts_counts_pages_and_reads_the_digest():
    digest = "ab" * 32
    data = (
        b"1 0 obj << /Type /Pages /Count 2 >> endobj 2 0 obj << /Type /Page >> endobj "
        b"3 0 obj <</Type/Page/Parent 1 0 R>> endobj 4 0 obj << /Keywords (" + report.DIGEST_LABEL.encode() + digest.encode() + b") >>"
    )
    assert report.pdf_facts(data) == {"pages": 2, "source_sha256": digest}
    assert report.pdf_facts(b"%PDF-1.7 nothing") == {"pages": 0, "source_sha256": None}


def test_document_carries_title_digest_and_fonts(tmp_path):
    pytest.importorskip("markdown")
    text = "# A & B\n\n*sub*\n\n## One\n\n| a | b |\n|---|---:|\n| 1 | 2 |\n\n![alt](x.png)\n\n*Figure 1. Caption.*\n"
    html = report.to_html(text, tmp_path)
    assert "<title>A &amp; B</title>" in html
    assert report.DIGEST_LABEL + report.source_digest(text) in html
    assert "<figcaption>Figure 1. Caption.</figcaption>" in html and "<section><h2>One</h2>" in html
    assert all(name in html for name in report.FONTS.values())
    with pytest.raises(SystemExit):
        report.to_html("no title here", tmp_path)


# --- the committed report ------------------------------------------------------------------


def _text():
    return SOURCE.read_text(encoding="utf-8")


def test_figures_are_result_files_and_links_are_absolute():
    text = _text()
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(images) >= 5
    for target in images:
        path = (SOURCE.parent / target).resolve()
        assert path.is_file() and RESULTS in path.parents, target
    captions = re.findall(r"^\*Figure (\d+)\. ", text, re.MULTILINE)
    assert captions == [str(i + 1) for i in range(len(images))]
    links = re.findall(r"(?<!!)\[[^\]]*\]\(([^)]+)\)", text) + re.findall(r"<(http[^>]+)>", text)
    assert links and all(link.startswith("https://") for link in links), links
    assert "https://gjergjbrestovci.github.io/HeatMap-Predict/" in links


def _expected():
    """Sentences and table rows of the report, each with the numbers the result files give for it."""
    load = lambda *parts: json.loads(RESULTS.joinpath(*parts).read_text())
    parks, stations = load("multi_scene", "stats.json"), load("stations", "stats.json")
    nights, split = load("night_stations", "stats.json"), load("warming_split", "stats.json")
    model, air = load("model", "stats.json"), load("air_model", "stats.json")

    headline, relation = parks["headline_away_from_water_median_delta_c"], parks["relation_away_from_water"]
    per_station = pd.read_csv(RESULTS / "stations" / "station_summary.csv").set_index("station")
    low = per_station[per_station["altitude"] < 300]
    low_places = stations["between_places_300m_below_300m_altitude"]
    night = pd.read_csv(RESULTS / "night_stations" / "station_summary.csv").set_index(["name", "window"])
    dev = lambda name, window: night.loc[(name, window), "median_dev_c"]
    hot = nights["selections"]["hot_calm_clear"]
    homogenised, surface = split["air"]["split_homogenised"], split["surface"]
    trend = lambda key: [homogenised[key]["change"], homogenised[key]["change_ci95"]]
    held_out = model["cross_validation"]["boosting"]["away_from_training_blocks"]
    built_over = model["check_conversions"]
    air_night, air_evening = air["windows"]["night"], air["windows"]["evening"]
    vienna = pd.read_csv(RESULTS / "air_model" / "vienna_check.csv")
    vienna = vienna[vienna["window"] == "night"].set_index("name")
    band = lambda scenario: [scenario["inside"][key] for key in ("mean_change_c", "mean_low_c", "mean_high_c")]
    both = lambda name: band(model["scenarios"][name]) + band(air["scenarios"][name])
    row = r" \| (\S+) °C \((\S+) to (\S+)\) \| (\S+) °C \((\S+) to (\S+)\) \|"
    area = lambda source, name: source["scenarios"][name]["area_ha"]

    return [
        # part 1
        (r"Landsat 8 and 9 from 2013 to 2026: (\d+) overpasses", [parks["overpasses_used"]]),
        (r"It covers (\d+) parks", [parks["parks"]]),
        (r"\| small \(1–3 ha\) \| 43 \| (\S+) °C", [headline["small"]]),
        (r"\| medium \(3–30 ha\) \| 20 \| (\S+) °C", [headline["medium"]]),
        (r"\| large \(≥ 30 ha\) \| 1 \| (\S+) °C", [headline["large"]]),
        (r"The (\d+) parks within 100 m of water", [parks["parks_near_water"]]),
        (r"their median is (\S+) °C and hardly", [parks["near_water_median_delta_c"]]),
        (r"Among the (\d+) parks away from water", [relation["parks"]]),
        (r"about (\S+) °C per 0\.1 NDVI \(r = (\S+)\)", [-relation["slope_c_per_0.1_ndvi"], relation["pearson_r_delta_vs_ndvi_s2"]]),
        (r"explain (\d+) % of the variation", [100 * relation["joint_fit_r2"]]),
        # part 2
        (r"For the (\d+) summer overpasses", [stations["overpasses_used"]]),
        (r": (\d+) station–overpass pairs", [stations["station_scene_pairs"]]),
        (r"\*\*(\S+) °C of air per °C of surface\*\* \(r = (\S+)\)", [low_places["air_per_lst"], low_places["r"]]),
        (r"by (\S+) °C in the median, from (\S+) °C at the forested Jubiläumswarte to (\S+) °C at Innere Stadt",
         [stations["surface_minus_air_median_c"], per_station.loc["Wien Jubiläumswarte", "gap_median_c"],
          per_station.loc["Wien Innere Stadt", "gap_median_c"]]),
        (r"differ by (\S+) °C in their median surface temperature", [low["lst_median_c"].max() - low["lst_median_c"].min()]),
        (r"at every station \(r = (\S+) to (\S+)\)", [per_station["r_over_scenes"].min(), per_station["r_over_scenes"].max()]),
        # part 3
        (r"That leaves (\d+) evenings and (\d+) nights", [hot["evening"]["nights"], hot["night"]["nights"]]),
        (r"spread out to \*\*(\S+) °C\*\* \((\S+) °C in the evening\)",
         [hot["night"]["range_of_medians_c"], hot["evening"]["range_of_medians_c"]]),
        (r"at the daytime overpass, the spread was (\S+) °C", [nights["daytime_0940_utc"]["range_of_medians_c"]]),
        (r"Innere Stadt is the warmest: (\S+) °C in the evening and (\S+) °C at night",
         [dev("Wien Innere Stadt", "evening"), dev("Wien Innere Stadt", "night")]),
        (r"By day it was the coolest \((\S+) °C\)", [nights["daytime_0940_utc"]["median_dev_c"]["Wien Innere Stadt"]]),
        (r"is the coolest: (\S+) °C and (\S+) °C", [dev("Wien Mariabrunn", "evening"), dev("Wien Mariabrunn", "night")]),
        (r"cooler air \(r = (\S+) in the evening, (\S+) at night\)", [hot["evening"]["green_300m"]["r"], hot["night"]["green_300m"]["r"]]),
        (r"warmer air \(r = (\S+) and (\S+)\)", [hot["evening"]["built_300m"]["r"], hot["night"]["built_300m"]["r"]]),
        # part 4
        (r"and (\d+) Landsat overpasses from 1984 to 2026", [surface["overpasses_used"]]),
        (r"\| Wien-Hohe Warte \| (\S+) °C \| ± (\S+) °C", trend("urban")),
        (r"\| Regional: mean of Eisenstadt, Retz, St\. Pölten \| (\S+) °C \| ± (\S+) °C", trend("regional")),
        (r"\| Urban extra: Hohe Warte minus the three towns \| (\S+) °C \| ± (\S+) °C", trend("urban_extra")),
        (r"- (\S+) ha, 3\.8 % of the city, changed from green to sealed", [surface["converted_ha"]]),
        (r"this land became (\S+) °C warmer than land that stayed farmland, and (\S+) °C warmer",
         [surface["converted_land"]["stable_farmland"]["effect"]["weighted_mean_c"],
          surface["converted_land"]["stable_green"]["effect"]["weighted_mean_c"]]),
        (r"measurably grown: (\S+) °C per decade",
         [surface["sealed_minus_green"]["built_minus_green_c"]["trend_holding_sun_elevation"]["slope_per_decade"]]),
        # part 5, surface model
        (r"the median of (\d+) clear scenes", [model["target"]["scenes_recent"]]),
        (r"predicted to within (\S+) °C\*\* \(mean error; R² (\S+)\)", [held_out["mae"], held_out["r2"]]),
        (r"between (\S+) °C \(forest, water\) and (\S+) °C \(dense city", [model["target"]["p05_c"], model["target"]["p95_c"]]),
        (r"For (\d+) parks of part 1, prediction and measurement agree closely \(r = (\S+), mean error (\S+) °C\)",
         [model["check_parks"]["parks"], model["check_parks"]["r"], model["check_parks"]["mae_c"]]),
        (r"On the (\d+) cells really built over", [built_over["with_ndvi"]["converted_cells"]]),
        (r"\(observed (\S+) °C, predicted (\S+) to (\S+) °C\)",
         [built_over["with_ndvi"]["converted"]["observed_mean_c"], built_over["without_ndvi"]["converted"]["predicted_mean_c"],
          built_over["with_ndvi"]["converted"]["predicted_mean_c"]]),
        (r"the link is weak \(r = (\S+) to (\S+)\)", [built_over["without_ndvi"]["converted"]["r"], built_over["with_ndvi"]["converted"]["r"]]),
        # part 5, air model
        (r"where the city runs (\d+) street sensors", [air["target"]["zurich"]["stations_per_window"]["night"]]),
        (r"predicted to within (\S+) °C at night\*\* \(R² (\S+)\)",
         [air_night["zurich_block_cv"]["ridge"]["mae"], air_night["zurich_block_cv"]["ridge"]["r2"]]),
        (r"Predicting no difference gives (\S+) °C, elevation alone (\S+) °C",
         [air_night["zurich_block_cv"]["zero"]["mae"], air_night["zurich_block_cv"]["elevation"]["mae"]]),
        (r"Winterthur \((\d+) sensors\), it ranks the places well in the evening \(r = (\S+)\) but only moderately at night \(r = (\S+)\)",
         [air["target"]["winterthur"]["stations"], air_evening["train_zurich_test_winterthur"]["ridge"]["r"],
          air_night["train_zurich_test_winterthur"]["ridge"]["r"]]),
        (r"nearly the right order at night \(r = (\S+)\): Innere Stadt (\S+) °C predicted against (\S+) °C measured, but Mariabrunn (\S+) °C against (\S+) °C",
         [air_night["vienna_check"]["ridge"]["r"], vienna.loc["Wien Innere Stadt", "predicted_dev_ridge_c"],
          vienna.loc["Wien Innere Stadt", "observed_dev_c"], vienna.loc["Wien Mariabrunn", "predicted_dev_ridge_c"],
          vienna.loc["Wien Mariabrunn", "observed_dev_c"]]),
        # scenarios
        (r"\| Car park → park with trees" + row, both("car_park_to_tree_park")),
        (r"\| Car park → lawn" + row, both("car_park_to_lawn")),
        (r"\| 1 ha of the car park → pocket park with trees" + row, both("pocket_park_in_car_park")),
        (r"\| Field → built over" + row, both("field_to_housing")),
        (r"The car park is (\S+) ha in Vienna and (\S+) ha in Zurich, the field (\S+) ha and (\S+) ha",
         [area(model, "car_park_to_tree_park"), area(air, "car_park_to_tree_park"),
          area(model, "field_to_housing"), area(air, "field_to_housing")]),
        (r"really built over warmed by (\S+) °C, just outside the band", [built_over["with_ndvi"]["converted"]["observed_mean_c"]]),
        (r"\((\S+) °C at the surface, (\S+) °C for the air\)", [held_out["mae"], air_night["band_error_c"]]),
        # what it adds up to
        (r"almost all regional: (\S+) of (\S+) °C", [homogenised["regional"]["change"], homogenised["urban"]["change"]]),
        (r"\"This car park becomes (\S+) °C cooler as a park\"", [-model["scenarios"]["car_park_to_tree_park"]["inside"]["mean_change_c"]]),
    ]


def test_numbers_in_the_report_are_the_results():
    text = " ".join(_text().split())
    for pattern, expected in _expected():
        found = re.findall(pattern, text)
        assert len(found) == 1, (pattern, found)
        shown = found[0] if isinstance(found[0], tuple) else (found[0],)
        assert len(shown) == len(expected), pattern
        for piece, value in zip(shown, expected):
            number = piece.replace("−", "-").replace(",", "").replace("+", "").rstrip(".:;)")
            decimals = len(number.split(".")[1]) if "." in number else 0
            assert abs(float(number) - value) <= 0.5 * 10**-decimals + 1e-6, (pattern, piece, value)


def test_pdf_is_built_from_this_markdown_and_has_six_to_eight_pages():
    facts = report.pdf_facts(PDF.read_bytes())
    assert facts["source_sha256"] == report.source_digest(_text()), "docs/report.md changed: run python -m uhi.report"
    assert 6 <= facts["pages"] <= 8, facts


def test_readme_and_map_page_link_to_the_report():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(docs/report.md)" in readme and "(docs/report.pdf)" in readme
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert 'href="https://gjergjbrestovci.github.io/HeatMap-Predict/report.pdf"' in page
    assert "/blob/main/docs/report.md" in page
    # only site/ is published, so the deploy has to put the PDF there, under the name the page links to
    deploy = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "cp docs/report.pdf site/report.pdf" in deploy and '"docs/report.pdf"' in deploy
