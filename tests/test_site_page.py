"""The pages in site/: their two languages, the map's place search, and "Then and now". No network, no browser.

The German texts are checked against the English page they stand for: the same keys, the same gaps, the same
numbers. The parts of the scripts that need no page (site/core.js, site/backtest.js) are run with Node where it is
installed.
"""

import json
import re
import shutil
import statistics
import subprocess
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
SERVICE = "nominatim.openstreetmap.org"


def _read(name):
    return (SITE / name).read_text(encoding="utf-8")


def _texts():
    source = _read("texts.js")
    return json.loads(source[source.index("window.HEAT_TEXTS = ") + len("window.HEAT_TEXTS = "):].rstrip().rstrip(";"))


class _Page(HTMLParser):
    """The English page: for every element with a data-i18n key its text (without the result numbers, which
    stand in <span data-n>) and the keys of those numbers; and the attributes that have a key."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []  # (tag, key of the text it opens, is a result number)
        self.texts, self.numbers, self.attributes = {}, {}, {}
        self.loose_numbers = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name, value in attrs.items():
            if name.startswith("data-i18n-"):
                self.attributes[value] = attrs[name[len("data-i18n-"):]]
        key = attrs.get("data-i18n")
        inside = next((k for _, k, _ in reversed(self.stack) if k), None)
        if key:
            assert inside is None, f"{key} stands inside {inside}"
            assert key not in self.texts, f"{key} is used twice"
            self.texts[key], self.numbers[key] = "", []
        if "data-n" in attrs:
            if key or inside:
                self.numbers[key or inside].append(attrs["data-n"])
            else:
                self.loose_numbers.append(attrs["data-n"])
        if tag not in VOID:
            self.stack.append((tag, key, "data-n" in attrs))

    def handle_endtag(self, tag):
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, data):
        if any(number for _, _, number in self.stack):
            return
        inside = next((k for _, k, _ in reversed(self.stack) if k), None)
        if inside:
            self.texts[inside] += data


def _page(name="index.html"):
    page = _Page()
    page.feed(_read(name))
    return page


def _plain(html):
    """A German text of the page without its mark-up."""
    return re.sub(r"<[^>]+>", "", html)


def _numbers(text, german):
    """Every number written in a text, as numbers: "02–04 h" and "2–4 Uhr" are the same two."""
    text = re.sub(r"\{\w+\}", " ", text)  # gaps that the script fills
    text = re.sub(r"(?<=\d),(?=\d)", "." if german else "", text)  # a decimal comma, or the comma of 1,569
    return Counter(float(n) for n in re.findall(r"\d+(?:\.\d+)?", text))


# ---------------------------------------------------------------------------- the two languages


def test_script_texts_have_both_languages_and_the_same_gaps():
    texts = _texts()
    english, german = texts["en"]["ui"], texts["de"]["ui"]
    assert set(english) == set(german)
    for key in english:
        assert english[key].strip() and german[key].strip(), key
        assert set(re.findall(r"\{(\w+)\}", english[key])) == set(re.findall(r"\{(\w+)\}", german[key])), key
        assert re.findall(r"<[^>]+>", english[key]) == re.findall(r"<[^>]+>", german[key]), key  # same mark-up


def test_every_text_the_script_asks_for_exists_and_none_is_left_over():
    texts, script = _texts()["en"]["ui"], _read("app.js") + _read("backtest.js")
    asked = set(re.findall(r"\bt\('([\w.]+)'", script))
    families = {k for k in asked if k.endswith(".")}  # built from data: t('kind.' + p.size_class)
    families |= set(re.findall(r"'([\w.]+\.)' \+", script))  # and handed on: drawSay('draw.why.' + shape.reason)
    assert asked - families <= set(texts), sorted(asked - families - set(texts))
    named = set(re.findall(r"'([\w.]+)'", script))  # also keys handed on: readAt(…, 'read.centre'), t(open ? 'a' : 'b')
    families |= {"th."}
    unused = [k for k in texts if k not in named and not any(k.startswith(f) for f in families)]
    assert not unused, unused
    meta = json.loads(_read("data/meta.json"))
    sites = json.loads(_read("data/sites.geojson"))["features"]
    needed = {f"raster.{k}" for k in ("surface_observed", "surface_model", "air_night")}
    needed |= {f"none.{k}" for k in meta["rasters"]} | {f"ref.{k}" for k in meta["rasters"]}
    needed |= {"scale.surface_observed", "scale.surface_model", "scale.air_night.vienna", "scale.air_night.zurich"}
    needed |= {f"model.{s['model']}" for s in meta["scenarios"]}
    for f in sites:
        p = f["properties"]
        needed |= {f"kind.{p['size_class']}"} if p["kind"] == "sealed" else {f"size.{p['size_class']}", f"row.park.{p['size_class']}"}
    needed |= {f"window.{w}" for w in ("night", "evening", "day")} | {"city.vienna", "city.zurich"}
    for f in json.loads(_read("data/what_if.geojson"))["features"]:
        needed |= {f"whatif.to.{change['cover']}" for change in f["properties"]["changes"]}
        needed |= {"whatif.kind.car_park", "whatif.carpark"} if f["properties"]["kind"] == "car_park" else {"whatif.park"}
    assert needed <= set(texts), sorted(needed - set(texts))
    heads = re.findall(r"fillTable\('[\w-]+', '[\w-]+', \[([^\]]+)\]", script)  # the heads of the three tables
    assert len(heads) == 6  # and the drawn shapes
    for row in heads:
        assert {f"th.{h}" for h in re.findall(r"'(\w+)'", row)} <= set(texts)


def test_german_page_has_a_text_for_every_key_of_the_english_page():
    page, german = _page(), _texts()["de"]
    assert set(page.texts) == set(german["page"])
    assert set(page.attributes) == set(german["attributes"])
    assert all(text.strip() for text in german["page"].values()) and all(german["attributes"].values())


def test_german_page_takes_the_result_numbers_from_the_english_page():
    # A German text holds no result: where the English has <span data-n="key">0.67</span> it has the empty
    # span, which the page fills from the English one. So the test of the numbers against results/ covers both.
    page, german = _page(), _texts()["de"]["page"]
    html = _read("index.html")
    assert sum(len(v) for v in page.numbers.values()) + len(page.loose_numbers) == html.count("data-n=") > 30
    assert page.loose_numbers == ["park_small", "park_medium", "park_large"]  # the three tiles, with no text around them
    for key, html in german.items():
        spans = re.findall(r'<span data-n="([^"]+)">([^<]*)</span>', html)
        assert all(text == "" for _, text in spans), key
        assert sorted(k for k, _ in spans) == sorted(page.numbers[key]), key
        assert html.count("data-n=") == len(spans), key


def test_german_texts_write_the_same_numbers_with_a_decimal_comma():
    page, texts = _page(), _texts()
    pairs = [(key, page.texts[key], _plain(html)) for key, html in texts["de"]["page"].items()]
    pairs += [(key, texts["en"]["ui"][key], _plain(text)) for key, text in texts["de"]["ui"].items()]
    scenarios = {s["id"]: s["title"] for s in json.loads(_read("data/meta.json"))["scenarios"]}
    pairs += [(key, scenarios[key], text) for key, text in texts["de"]["names"]["scenarios"].items()]
    for key, english, german in pairs:
        assert _numbers(english, german=False) == _numbers(german, german=True), (key, english, german)
        points = re.sub(r"(BY|CC0) \d\.0", "", german)  # the versions of the licences keep their point
        assert not re.search(r"\d\.\d", points), (key, german)


def test_names_that_come_with_the_data_have_a_german_form():
    names = _texts()["de"]["names"]
    sites = [f["properties"] for f in json.loads(_read("data/sites.geojson"))["features"]]
    assert set(names["sites"]) == {p["name"] for p in sites if p["kind"] == "sealed"} and len(names["sites"]) == 11
    meta = json.loads(_read("data/meta.json"))
    assert set(names["scenarios"]) == {s["id"] for s in meta["scenarios"]}
    sensors = json.loads(_read("data/sensors.geojson"))["features"]
    places = {s["place"] for s in meta["scenarios"]} | {f["properties"]["city"] for f in sensors}
    assert places <= set(names["places"])


def test_page_loads_its_scripts_in_order_and_keeps_what_the_script_fills():
    html, script = _read("index.html"), _read("app.js")
    order = re.findall(r'<script src="([^"]+)"></script>', html)
    assert order == ["vendor/leaflet/leaflet.js", "core.js", "scenario.js", "texts.js", "app.js"]
    assert {"de", "en"} == set(re.findall(r'data-lang="(\w+)"', html))
    for name in re.findall(r"\['aria-label', '(\w+)'\]", script):
        assert f"data-i18n-{name}=" in html
    # the language is part of the address, and English is the page without it
    assert "'lang=' + state.lang" in script and "state.lang === 'en' ? ''" in script


# ---------------------------------------------------------------------------- what if


def test_what_if_layer_is_on_the_page_with_its_choice_its_tables_and_its_limits():
    html, script, texts = _read("index.html"), _read("app.js"), _texts()
    meta = json.loads(_read("data/meta.json"))
    assert meta["what_if"]["file"] == "what_if.geojson" and "m.what_if ? getJSON(m.what_if.file)" in script
    # a change is picked with a real button, in a car park's popup and in a park's own popup
    block = script[script.index("function whatIfBlock("):script.index("function showWhatIfSite(")]
    assert '<button class="pick" type="button" data-pick="' in block and "whatif.zero" in block and "whatif.noInside" in block
    assert "whatIfBlock(site)" in script[script.index("function addSites("):script.index("function pointColour(")]
    assert "whatIfBlock(site)" in script[script.index("function drawOutlines("):script.index("function addWhatIf(")]
    # a picked change is a scenario like the examples: the same cells before, after and as a change, and in the address
    assert "allScenarios().filter(function (s) { return s.id === pick; })" in script
    assert "allScenarios().filter(function (s) { return s.id === decodeURIComponent(found.scenario" in script
    # the tables, the search, and the three limits in both languages
    page = _page()
    for key in ("tables.carparks", "tables.parks", "whatif.intro", "whatif.limit.what", "whatif.limit.small", "whatif.limit.built"):
        assert page.texts[key].strip() and texts["de"]["page"][key].strip()
    assert 'id="table-carparks"' in html and 'id="table-parks"' in html
    assert "search.kind.carpark" in script[script.index("function listWhatIf("):script.index("function whatIfBlock(")]
    for lang in ("en", "de"):
        for cover in ("trees", "lawn", "housing", "car_park"):
            assert texts[lang]["ui"][f"whatif.to.{cover}"]
    css = _read("style.css")
    assert re.search(r"\.leaflet-popup-content \.pick \{[^}]*min-height: var\(--tap\)", css)  # 44 px where the pointer is a finger


# ---------------------------------------------------------------------------- the place search


def test_typed_text_goes_to_the_address_service_only_when_asked_and_the_page_says_so():
    script, html, texts = _read("app.js"), _read("index.html"), _texts()
    assert script.count("fetch(") == 2  # the page's own data, and the address search
    assert script.count("GEOCODER.url") == 1 and f"https://{SERVICE}/search" in script
    typing = re.search(r"input\.addEventListener\('input', function \(\) \{([^}]*)\}\);", script).group(1)
    assert typing.strip() == "listPlaces();"  # typing only lists; findAddresses is started by a line of the list
    lister = script[script.index("function listPlaces("):script.index("function findAddresses(")]
    assert "fetch(" not in lister and lister.count("findAddresses(") == 1 and "run: function () { findAddresses" in lister
    for lang in ("en", "de"):
        assert SERVICE in texts[lang]["ui"]["search.sends"]
    page = _page()
    assert SERVICE in page.texts["sources.search"] and SERVICE in _plain(texts["de"]["page"]["sources.search"])
    for credit in (html[html.index('id="search-credit"'):html.index("</p>", html.index('id="search-credit"'))],
                   texts["de"]["page"]["search.credit"]):
        assert "Nominatim" in credit and "openstreetmap.org/copyright" in credit
    assert "operations.osmfoundation.org/policies/nominatim" in html


def test_search_field_is_a_labelled_combobox():
    html = _read("index.html")
    field = re.search(r'<input id="search-input"[^>]+>', html).group(0)
    for part in ('role="combobox"', 'aria-controls="search-list"', 'aria-expanded="false"', 'aria-autocomplete="list"'):
        assert part in field
    assert '<label class="sr-only" for="search-input"' in html and 'id="search-list" role="listbox"' in html
    assert re.search(r'<form[^>]+id="search"[^>]+role="search"', html)
    for button in ("search-open", "search-clear"):
        assert "aria-label=" in re.search(rf'<button[^>]+id="{button}"[^>]+>', html).group(0)


NODE = shutil.which("node")
CORE = r"""
const C = require(process.argv[1]);
const sites = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8')).features.map(f => f.properties.name);
const entries = sites.map(name => C.entry([name], name));
const names = typed => C.rank(entries, typed, 6).map(e => e.data);
const answer = [
  { lat: '48.2130337', lon: '16.3809742', name: 'StewART', display_name: 'StewART, 1, Praterstraße, Leopoldstadt, Wien, 1020, Österreich',
    address: { house_number: '1', road: 'Praterstraße', suburb: 'Leopoldstadt', city_district: 'Leopoldstadt', city: 'Wien', postcode: '1020' } },
  { lat: '48.2129', lon: '16.3811', name: '', display_name: '1, Praterstraße, Leopoldstadt, Wien, 1020, Österreich',
    address: { house_number: '1', road: 'Praterstraße', city_district: 'Leopoldstadt', city: 'Wien', postcode: '1020' } },
  { lat: '48.2167', lon: '16.3958', name: 'Praterstern', display_name: 'Praterstern, Leopoldstadt, Wien, 1020, Österreich' },
  { lat: 'x', lon: '16.4', name: 'No point' }, { lat: '95', lon: '16.4', name: 'Off the map' }, { lat: '48.2', lon: '16.4' }
];
let clock = 0; const waits = [], ran = [];
const space = C.spaced(1100, () => clock, (fn, ms) => { ran.push(ms); });
waits.push(space(() => {})); clock = 300; waits.push(space(() => {})); waits.push(space(() => {})); clock = 5000; waits.push(space(() => {}));
const texts = { en: { ui: { a: 'A {n}', b: 'only English' } }, de: { ui: { a: 'Ä {n}' } } };
console.log(JSON.stringify({
  signed: [C.signed(2.74, 1, 'en'), C.signed(-0.3, 1, 'de'), C.signed(0.04, 1, 'de'), C.signed(-2.671, 2, 'de'), C.signed(null, 1, 'de')],
  plain: [C.plain(373.52, 1, 'de'), C.plain(-1.5, 1, 'en'), C.plain(0.67, 2, 'de'), C.plain(NaN, 1, 'en')],
  page: ['0.67', '1,569', '−3.1', '+3.0', '55'].map(n => [C.pageNumber(n, 'en'), C.pageNumber(n, 'de')]),
  shown: ['−3,1 °C', '+2.7', '0,0', '373,5', 'kein Wert'].map(C.shownNumber),
  fold: [C.fold('Türkenschanzpark'), C.fold('Türkenschanzpark', true), C.fold('Kongreßpark'), C.fold('Alfred-Böhm-Park'), C.fold(' Westgürtel (road) ')],
  rank: { tuerken: names('tuerkenschanz'), turken: names('Turkenschanz'), kongress: names('kongresspark'), boehm: names('alfred böhm'),
          schoen: names('schön'), words: names('park schönbrunn'), prater: names('prater'), one: names('p'), none: names('xyzzy'), six: names('park').length },
  city: ['Bahnhofstrasse 1, Zürich', 'zuerich hb', 'Stephansplatz Wien', 'Vienna opera', 'Wiener Platz', 'Praterstern'].map(C.cityNamed),
  url: C.geocodeUrl('https://example.org/search', 'Praterstraße 1 & 2', [[48.1179, 16.18183], [48.32267, 16.57745]], 'de'),
  places: C.geocodePlaces(answer), nothing: [C.geocodePlaces(null), C.geocodePlaces({ error: 'x' }), C.geocodePlaces('<html>')],
  waits: waits, later: ran,
  text: [C.text(texts, 'de', 'a', { n: 3 }), C.text(texts, 'de', 'b'), C.text(texts, 'de', 'c'), C.fill('{a} and {b}', { a: 1 })]
}));
"""


@pytest.fixture(scope="module")
def core():
    if not NODE:
        pytest.skip("Node is not installed")
    run = subprocess.run([NODE, "-e", CORE, str(SITE / "core.js"), str(SITE / "data" / "sites.geojson")],
                         capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_numbers_are_written_as_each_language_writes_them(core):
    assert core["signed"] == ["+2.7", "−0,3", "0,0", "−2,67", None]
    assert core["plain"] == ["373,5", "−1.5", "0,67", None]
    assert core["page"] == [["0.67", "0,67"], ["1,569", "1.569"], ["−3.1", "−3,1"], ["+3.0", "+3,0"], ["55", "55"]]
    assert core["shown"][:4] == [-3.1, 2.7, 0.0, 373.5] and core["shown"][4] is None  # NaN: no number to shade by


def test_texts_fall_back_to_english_and_then_to_their_key(core):
    assert core["text"] == ["Ä 3", "only English", "c", "1 and {b}"]


def test_names_are_matched_without_accents_and_with_umlauts_spelled_out(core):
    assert core["fold"] == ["turkenschanzpark", "tuerkenschanzpark", "kongresspark", "alfred bohm park", "westgurtel road"]
    rank = core["rank"]
    assert rank["tuerken"] == rank["turken"] == ["Türkenschanzpark"]
    assert rank["kongress"] == ["Kongreßpark"] and rank["boehm"] == ["Alfred-Böhm-Park"]
    assert rank["schoen"][0] == "Schönbrunn" and "Schlosspark Schönbrunn" in rank["schoen"]
    assert rank["words"] == ["Schlosspark Schönbrunn"]  # every typed word has to fit
    assert rank["prater"][0] == "Prater"  # the name itself before names that only hold it
    assert rank["one"] == [] and rank["none"] == [] and rank["six"] == 6  # two letters at least; six lines at most


def test_a_city_in_the_typed_text_is_recognised(core):
    assert core["city"] == ["zurich", "zurich", "vienna", "vienna", None, None]


def test_address_question_is_bounded_to_the_city_and_asks_in_the_page_language(core):
    url = core["url"]
    assert url.startswith("https://example.org/search?format=jsonv2&")
    assert "&bounded=1&" in url and "&viewbox=16.18183,48.32267,16.57745,48.1179&" in url  # west, north, east, south
    assert "&accept-language=de&" in url and "&limit=6&" in url
    assert url.endswith("&q=Praterstra%C3%9Fe%201%20%26%202")
    assert "email" not in url and "key" not in url  # nothing about the reader or the project goes with it


def test_answers_of_the_address_service_become_places(core):
    places = core["places"]
    assert [p["name"] for p in places] == ["Praterstraße 1", "StewART", "Praterstern"]  # the address before the café at it
    assert places[0]["detail"] == "Leopoldstadt, 1020 Wien" and places[1]["detail"] == "Praterstraße 1, Leopoldstadt, 1020 Wien"
    assert places[2]["detail"] == "Leopoldstadt, Wien, 1020" and places[1]["lat"] == 48.2130337 and places[1]["lon"] == 16.3809742
    assert core["nothing"] == [[], [], []]  # an error page or anything else is not a place


def test_calls_to_the_address_service_are_at_least_a_second_apart(core):
    # at 0 ms, twice at 300 ms, once at 5000 ms: the second waits 800 ms, the third 1900 ms, the last not at all
    assert core["waits"] == [0, 800, 1900, 0] and core["later"] == [800, 1900]
    assert int(re.search(r"gap: (\d+)", _read("app.js")).group(1)) >= 1000


# ---------------------------------------------------------------------------- then and now


def test_then_and_now_has_a_german_text_for_every_key_of_its_english_page_with_the_same_numbers():
    page, texts = _page("then-and-now.html"), _texts()
    german = texts["de"]["then_and_now"]
    assert set(page.texts) == set(german) and not page.attributes and not any(page.numbers.values())
    assert not set(page.texts) & set(_page().texts)  # its keys are its own, apart from the map page's
    for key, html in german.items():
        plain = _plain(html)
        assert plain.strip(), key
        assert _numbers(page.texts[key], german=False) == _numbers(plain, german=True), (key, page.texts[key], plain)
        assert not re.search(r"\d\.\d", re.sub(r"(BY|CC0) \d\.0", "", plain)), (key, plain)


def test_then_and_now_loads_its_scripts_says_what_it_leaves_out_and_credits_the_photos():
    html, script, texts = _read("then-and-now.html"), _read("backtest.js"), _texts()
    assert re.findall(r'<script src="([^"]+)"></script>', html) == ["vendor/leaflet/leaflet.js", "core.js", "texts.js", "backtest.js"]
    assert {"de", "en"} == set(re.findall(r'data-lang="(\w+)"', html))
    assert "'lang=' + state.lang" in script and script.count("fetch(") == 1 and "fetch('data/backtest.json')" in script
    # the photos come live from the city's map service, credited on each photo and among the sources
    assert re.findall(r"'https://maps\.wien\.gv\.at/wmts/(\w+)/farbe/google3857/\{z\}/\{y\}/\{x\}\.jpeg'", script) == ["lb2014", "lb"]
    assert "Datenquelle: Stadt Wien – " in script and "attribution: CREDIT" in script
    for credit in (" ".join(_page("then-and-now.html").texts["bt.sources.photos"].split()),
                   _plain(texts["de"]["then_and_now"]["bt.sources.photos"])):
        assert "Orthofoto 2014" in credit and "Orthofoto 2022" in credit and "data.wien.gv.at" in credit
    # one line on why the reverse direction is left out
    assert "too few dated cases" in " ".join(_page("then-and-now.html").texts["bt.limit.reverse"].split())
    assert "zu wenige datierte Fälle" in texts["de"]["then_and_now"]["bt.limit.reverse"]
    # a check of the model, not a proof: the word is nowhere on the page, in either language
    words = [html] + list(texts["de"]["then_and_now"].values())
    words += [v for lang in ("en", "de") for k, v in texts[lang]["ui"].items() if k.startswith("bt.")]
    assert not re.search(r"prove|proof|bewei", " ".join(words), re.I)
    # the map page links to it, in the language it is in
    assert 'href="then-and-now.html"' in _read("index.html") and "'then-and-now.html' + (state.lang === 'en'" in _read("app.js")


@pytest.mark.skipif(not (SITE / "data" / "backtest.json").exists(), reason="site/data/backtest.json comes with the Actions results")
def test_then_and_now_data_has_an_english_name_for_every_land_use_and_its_entry_in_meta():
    data, texts = json.loads(_read("data/backtest.json")), _texts()
    uses = {s["class_2014"] for s in data["sites"]} | {s["class_2024"] for s in data["sites"]}
    assert {f"bt.use.{u}" for u in uses} <= set(texts["en"]["ui"]), sorted(uses)
    assert json.loads(_read("data/meta.json"))["backtest"] == {"file": "backtest.json", "sites": len(data["sites"])}


BACKTEST = r"""
const B = require(process.argv[1]);
const site = (o, p, sd) => ({ observed_change_c: o, predicted_change_c: p, noise_sd_c: sd });
const sites = [site(1, 0.5, 0.3), site(-1, 0, 0.6), site(2, 1, 0.2), site(0, 1.5, 1)];  // errors -0.5, +1, -1, +1.5
const s = (mean, mae, r, extra) => Object.assign({ predicted_mean_c: mean, mae_c: mae, r: r }, extra || {});
const all = { model_out_of_fold: s(0.75, 1, 0.2, { sites: 4, observed_mean_c: 0.5 }), model_five_with_band: s(0.8, 0.9, 0.3, { observed_inside_band: 0.5 }),
  model_seen_by_four: s(0.7, 1.1, 0.1), model_with_nearby_out_of_fold: s(0.9, 1, 0.2), planner_out_of_fold: s(0.4, 1.2, 0),
  baselines: { same_average_everywhere_mae_c: 1, no_change_mae_c: 0.9 } };
console.log(JSON.stringify({
  verdict: sites.map(x => B.verdict(x, 1.96)),
  average: B.onAverage(sites, 1.96), off: B.onAverage(sites.map(x => site(x.observed_change_c, x.predicted_change_c + 3, 0)), 1.96).verdict,
  comparison: [B.comparison(0.71, 0.67), B.comparison(0.69, 0.67), B.comparison(0.6, 0.67)],
  extent: B.extent(sites, 1.96), rows: B.scoreRows(all)
}));
"""


@pytest.fixture(scope="module")
def backtest_js():
    if not NODE:
        pytest.skip("Node is not installed")
    run = subprocess.run([NODE, "-e", BACKTEST, str(SITE / "backtest.js")], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_then_and_now_judges_each_site_and_the_average_by_their_noise(backtest_js):
    # a site: is the prediction within the noise band of its observation?
    assert backtest_js["verdict"] == ["inside", "inside", "outside", "inside"]
    # the average: is the mean error within what chance allows that mean (1.96 standard errors)?
    average = backtest_js["average"]
    assert average["mean"] == pytest.approx(0.25) and average["verdict"] == "right"
    assert average["margin"] == pytest.approx(1.96 * statistics.stdev([-0.5, 1, -1, 1.5]) / 2)
    assert backtest_js["off"] == "off"
    # the model's error per site against a guess: the same within 0.03 °C
    assert backtest_js["comparison"] == ["larger", "same", "smaller"]
    assert backtest_js["extent"] == [-3, 3]  # whole degrees around every noise band and every prediction


def test_then_and_now_puts_the_model_between_the_observation_and_the_two_guesses(backtest_js):
    rows = backtest_js["rows"]
    assert [r["key"] for r in rows] == ["observed", "oof", "five", "seen", "nearby", "planner", "same", "none"]
    assert rows[0] == {"key": "observed", "average": 0.5}
    assert rows[1]["main"] and (rows[1]["average"], rows[1]["mae"], rows[1]["r"]) == (0.75, 1, 0.2)
    assert rows[2]["inside"] == 0.5 and rows[3]["mae"] == 1.1
    assert rows[6] == {"key": "same", "average": 0.5, "mae": 1, "guess": True, "first": True}  # the observed mean itself
    assert rows[7] == {"key": "none", "average": 0, "mae": 0.9, "guess": True}
