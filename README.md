# HeatMap-Predict
Comparing different areas in Vienna to see how vegetation and urban areas influence heat maps.
Our project investigates how urban infrastructure and green spaces drive the Urban Heat Island (UHI) effect in our city. First, we will analyze satellite thermal heat maps and vegetation data alongside ground temperature measurements to compare the cooling influence of small, medium, and large parks against heavily sealed control areas (such as railway corridors, high-traffic roads, and dense apartment complexes). Second, we will examine historical satellite and weather data to separate the effects of long-term climate change from local urban expansion over the years. Finally, using these datasets, we will train a predictive Machine Learning (ML) model to simulate how local temperatures and heat maps would shift if a neighborhood's layout were modified—such as replacing a parking lot with a pocket park or adding a new housing block.

## Datasets

[docs/datasets.md](docs/datasets.md) lists the data sources for each part of the plan, with
licences, download routes and which ones need an account.

## Report

**[docs/report.pdf](docs/report.pdf)** is a short write-up of the whole project (8 pages) for
readers who do not know the code. The same text, with the figures, is in
[docs/report.md](docs/report.md).

<a href="docs/report.pdf"><img src="docs/report_page1.png" alt="First page of the report" width="330"></a>

It gives the question, the data, the five parts below with their key number, one figure and
the limits each, what the results add up to, and the references. Nothing is analysed anew:
every number is one of the results below, and the tests compare them with the files in
`results/`.

The Markdown file is the report; the PDF is built from it and has to be built again when the
text changes (a test notices when it was not):

```bash
# locally
pip install markdown weasyprint
python -m uhi.report --preview docs/report_page1.png

# or take it from GitHub Actions: the report workflow builds it on every pull request
# that touches the report, and can be started by hand
gh workflow run report.yml --ref my-branch
gh run download --name report --dir docs
```

The map page links to the PDF at <https://gjergjbrestovci.github.io/HeatMap-Predict/report.pdf>;
the Pages workflow puts a copy there when it publishes.

## Results map

**<https://gjergjbrestovci.github.io/HeatMap-Predict/>** shows the results below on one
interactive page (Leaflet on an OpenStreetMap base map, works on a phone), in English and
in German ([auf Deutsch](https://gjergjbrestovci.github.io/HeatMap-Predict/#lang=de)):

![The results map: surface temperature by day, parks, sealed sites and weather stations](docs/map/vienna_surface.jpg)

- **Map layers:** Vienna's surface temperature by day, measured and as the model predicts it
  for blocks it was not trained on; the night air temperature from the air model, for Vienna
  (bonus) and Zurich. Only the two cities are coloured: the layers end at the city boundaries
  and the land around them is paled. Click anywhere to read the value.
- **Colour scale on the map:** one scale at a time, with a mark at the value under the
  pointer. Pick a part of the scale and only that range stays in colour, with a dark line
  around it; station dots outside the range lose their colour too.
- **Parks and sealed sites:** the 95 parks coloured by their cooling against the sealed
  baseline, and the 11 sealed reference sites with a dashed outline. Click one for size, NDVI, median difference
  and whether it is near water.
- **Stations:** Vienna's seven weather stations with their night, evening and day deviations,
  and the street sensors of Zurich and Winterthur. Their dots take the colours of the scale on
  the air layer only; on the surface layers they show the number.
- **Scenarios:** the four examples of each model where they are, with the cells before and
  after and the change with its band.
- **What if:** click one of the 57 car parks of at least 1 ha (dashed violet outline) to see
  what the surface model says if it became a park with trees or a lawn; click one of the 95
  parks to see what building on it would do. The popup gives today's value, the value after
  and the change with its band for both choices; picking one redraws the cells of the map
  before, after and as a change, as the examples do. See "What if" below.
- **Tables:** parks, sealed sites, stations and sensors as numbers, each row a button that
  finds the place on the map, for anyone who cannot point at a colour.
- **Place search:** the field in the corner of the map (a button on a phone) finds the
  page's own parks, sealed sites, stations, sensors and scenarios by name while typing, with
  no network: "tuerkenschanz" and "Kongresspark" find Türkenschanzpark and Kongreßpark. An
  address or any other place in Vienna or Zurich is looked up only when the reader picks
  "Search addresses …" in the list. The map goes there, sets a pin and says what a click at
  that point would: the value of the layer in view.
- **German:** the DE/EN switch beside the title turns the whole page: panel, layer names,
  scale, popups, tables, search and error texts, with a decimal comma (−3,1 °C). The choice is
  part of the address (`#lang=de&layer=…`); an address without it is English.
- A side panel with what each layer is, the headline numbers, the words used, the limits, and
  the data sources with their licences. The address of the page holds the language, the layer,
  the scenario and the view, so a view can be passed on as a link.

**The address search uses the public Nominatim server of the OpenStreetMap Foundation**, under
its [usage policy](https://operations.osmfoundation.org/policies/nominatim/). What that asks
of this page, and how the page keeps to it:

| The policy asks | The page |
|---|---|
| no search while typing (auto-complete is forbidden) | typing only searches the page's own names; a call is made when the reader picks the search line |
| at most one request a second, one at a time | calls are queued 1.1 s apart; one city per call, the second city only if the first had nothing or the reader asks |
| no repeated identical queries | answers are kept for the visit and reused |
| a Referer that identifies the application | the browser sends the page's address; nothing else about the reader is added |
| attribution | "Addresses: Nominatim, © OpenStreetMap contributors" under the answers, and a line in "Data and licences" |
| be able to switch the service off or to another one | `GEOCODER` at the top of `site/app.js`: another `url`, or `null` for no address search |
| no personal data | the page says before the call that the typed text goes to nominatim.openstreetmap.org |

The limit of one request a second holds for all readers of the page together; with more than a
handful of readers searching at once, the page needs its own geocoder or a paid one. If the
service cannot be reached, the page says so and the search of its own places goes on working.

Nothing on the page is told by colour alone: the cool and the warm end of the scale are
named, every value can be read as a number and in words ("2.6 °C warmer than the city
average"), parks have a light casing, sealed sites a dashed outline, and a picked range a
dark edge. That is for readers who cannot tell red from green: checked with a simulation of
deuteranopia, protanopia and tritanopia. With no colour vision at all the cool and the warm
end of the scale are the same grey; the words, the numbers and the tables still tell them apart. On a phone the map sits on
top and the panel is a sheet below it; controls are 44 px high. Without a pointer: the first
Tab stop leads to the search, and with the map in focus the arrow keys move it and Enter
reads the value at its middle, where a cross stands.

The page is plain HTML and JavaScript in `site/`, with no build step: `index.html` is the
English page, `texts.js` holds the German of it and every text the script writes in both
languages, `core.js` the parts that need no page (number formats, name matching, the address
question), `app.js` the map. A German text has no result in it: where the English page has
`<span data-n="…">0.67</span>` the German text has the empty span and takes the number from
there, so there is one copy of every number and of every data file. Its data files in
`site/data/` (1.7 MB) are written by `python -m uhi.site_export`, which reads the tables in
`results/`, recomputes the maps the way the analysis steps do, and stops if they do not
match the committed numbers. Nothing new is analysed there.

```bash
# look at it locally
python3 -m http.server --directory site        # then open http://localhost:8000

# write the data files again, on GitHub Actions ...
gh workflow run analysis.yml -f step=site -f years=2013-2026
gh run download --name site-data --dir site/data

# ... or locally, with the Landsat windows in data/cache and the two fitted models
gh run download --name model-bundle --dir data/cache/model
gh run download --name air-model-bundle --dir data/cache
.venv/bin/python -m uhi.site_export
```

The fitted models are artifacts of the last `model` and `air-model` runs and expire after 90
days; after that, run those two steps again first. `.github/workflows/pages.yml` publishes
`site/` with GitHub Pages on every push to `main` that touches it. The tests check that the
numbers in the side panel and the exported sites and scenarios are the ones in `results/`
(`tests/test_site_export.py`), that the German page has a text for every key of the English
one with the same numbers and gaps, and, with Node, the number formats, the name matching and
the address question (`tests/test_site_page.py`). The page itself was checked in a headless
browser; that is not part of the test suite.

## Files for the browser: the model and the city, exact

`python -m uhi.browser_export` writes `site/data/model/`: `trees.bin.gz` (the five fitted tree
models, 0.6 MB), `tiles/` (the city as the model sees it at 10 m, in 395 squares of 1.26 km,
21.6 MB together, 54 kB a tile) and `model.json`, which describes both. The page does not use
them yet; they are the ground for a what-if on a shape the reader draws.

- **Exact, not coarse.** A tree model answers in steps: stored in 8 bits the layers would move
  101 of 93,130 cells by more than 0.1 °C and the worst by 0.45 °C, and finer steps do not help
  (greenness in 16 bits: still 0.28 °C in the worst cell). So the tiles hold land cover,
  building height, tree crowns and greenness as they are; each tile is read back and compared
  bit by bit before it is written. The numbers are in `results/browser_export/stats.json`.
- **The same model.** The packed trees give the fitted models' predictions to 0.0000001 °C on
  every cell. From the tiles and the packed trees alone, the "before" values of
  `results/what_if/cells.csv` come out again to the table's four decimals; a test does that
  for three sites on every run.
- **The same bytes.** The same input gives byte-identical files (fixed compression, no time
  stamps), so making them anew changes the repository only when the model or the city changed.
- **For a reader:** nothing until a shape is drawn. Then the model (0.61 MB) and the tiles around
  the shape, measured over the 304 prepared changes (`node tests/scenario_check.js --sizes`): 1.2 MB
  in the median, 1.0–1.35 MB for a car park, at most 3.3 MB (the Prater); 58 of the 304 need more
  than 1.25 MB, all of them large parks. Where a shape adds or takes away water, the distance to
  water can change up to 2 km off. For that the page fetches `water.bin.gz` (84 kB, only for such a
  shape): every cell's distance to water and, per 30 m pixel, whether it is at least half water. It
  searches that map with the shape's own changes, as SciPy's distance transform searches the whole
  grid, and loads tiles only around the cells whose distance changes. Before this file the worst case
  was 4.2 MB, and before the narrower search 8.6 MB.
- **Corners** by a click or a tap, or without a pointer: the arrow keys move the map, and Enter or
  "Corner at the cross" sets a corner at the cross in its middle. "Done" closes the shape; "Undo"
  takes back the last change; Escape or "Cancel" stops. On a phone the map takes the whole screen
  while corners are set. Every button is at least 44 px high.
- **Editing corners**, while drawing or with "Change the corners of this shape" on a result: drag a
  corner (mouse or finger); a small circle halfway along an edge adds a corner there; "Delete corner"
  and "Add a corner after it" act on the selected corner. Without a pointer, Tab reaches the corners
  (each is announced, "Corner 2 of 5"), the arrow keys move the one in focus (Shift for finer steps),
  Delete removes it and + adds one after it. "Done" computes the edited shape and the address follows;
  "Cancel" brings the shape back as it was.
- **Cut-out areas and further parts.** Once a ring has three corners, "Cut out an area" starts a ring of
  corners inside the shape that is left out, and "Add another part" starts a further part beside it; their
  corners are set, moved, added and deleted like the outline's (a cut-out's line is dashed and its corners
  hollow). A cut-out must lie inside a part, and no part or cut-out inside another; the size limits count
  the area without the cut-outs. A link carries the further rings after `~` (`h:` a cut-out, `p:` a part).
  To keep the bar small on a phone, its instructions show until the first corner is set, the buttons for a
  selected corner only while one is selected, and those for further rings once the current ring is closed.
- **Loading while drawing.** As soon as "Draw a shape on the map" is pressed, the worker fetches the
  model; half a second after each change of the corners it fetches the tiles a shape over them will
  need first (at most 64), so that much of the download happens while the reader is still drawing.
  The progress line says how much is left in MB ("1.2 of 2.4 MB"), counting tiles fetched ahead that
  are still on their way. `model.json` lists every tile's size for that. A browser without
  `DecompressionStream` is told so, and the draw button goes off.
- **Limits** (`HeatScenario.LIMITS`): from 0.1 ha (ten pixels of 10 m) to 400 ha (just above the
  Prater, the largest prepared site), every corner in Vienna or within 50 m of the page's simplified
  city line, no edges crossing. A shape beyond them is not computed, and the reason is said.
- **The cell at the cross.** While cells are shown (a drawn shape or a prepared what-if), Enter on
  the map, or "Read the cell in the middle of the map", reads the cell under the cross aloud and opens
  its popup: before, after, change and band.
- **Another cover, the same shape.** Picking another cover while a drawn result is shown computes the
  same corners again. Every drawn shape of the visit stands in the tables ("What if: your drawn
  shapes"), the latest first; a row shows its shape again. The note also says where the cells inside
  stand today and after the change.
- **A link to the shape.** While a drawn shape is shown, the page's address holds its cover and corners
  (`#…&draw=trees&corners=16.417866,48.270097;…`), and "Copy a link to this shape" copies it, showing
  it in a field as well, for browsers that do not allow copying. Opening the link computes the shape
  again, with the same numbers: corners are kept to 0.000001° (about 10 cm) as they are set, so the
  link holds exactly the shape that was computed. A damaged link (a wrong cover, fewer than three or
  more than 200 corners) or a shape beyond the limits says so and computes nothing.
- **What a drawn shape can and cannot say** stands under the draw button, in four points taken from
  the limits of the prepared sites: a comparison of surfaces on a summer late morning, not air or a
  forecast; small and thin shapes and a band across zero; cells beyond the training range, with
  their dashed edge, where the model answers as for the most extreme places it knows; and what
  "built over" means.
- **The same numbers.** `node tests/scenario_check.js --drawn` takes every prepared site from its exact
  outline, as a reader would draw it (the outline, further parts and cut-out areas), with its corners in
  longitude and latitude, through the page's checks and back: all 304 changes of the 152 sites, the 29 with
  holes or several parts among them, give the committed numbers to the tables' four decimals.
  `tests/test_scenario_js.py` does it for a few sites on every run, and checks the limits, the cell table
  against `uhi.site_export` and the page's controls.
- **In a browser:** `tests/draw_smoke.js` (headless Chromium through playwright-core; its own job,
  `browser`, in the tests workflow, with the screenshots as an artifact) draws with the mouse, with the keyboard only and on a phone, provokes each message, runs
  exact outlines through the worker and takes the screenshots in `docs/map/draw_*.jpg`.

## Zurich in the browser: the night-air model

`python -m uhi.air_browser_export` writes `site/data/air/`: `model.json` (the night-air ridge model, its five fold
models, and everything `uhi.air_scenario` takes from the bundle and the layout code) and `tiles/` (Zurich at
10 m in 156 squares of 1.26 km, 9.2 MB together, 61 kB a tile: the cover and the greenness, and per 30 m pixel
the elevation and its height above the mean within 1 km). The export recomputes the ridge from the stored
numbers on all 261,360 pixels and stops if it differs from the fitted models by more than 0.000002 °C (it
differs by at most 0.0000009 °C: the fitted ridge adds up in 32 bits, in its BLAS library's order); every tile
is read back bit for bit before it is written.

`airEngine` in `site/scenario.js` follows `uhi.air_scenario.run` step by step: cells of 30 m, the means within
150 m and 500 m as exact sums, "built over" as rows of houses counted from the scenario tool's window, and the
band from the fold models' spread and the model's error. Against `run` on 124 scenarios in Zurich (the four
committed examples and 30 shapes of 0.3 to 60 ha, each with the four covers) it gives the same cells and the
same numbers to 0.000001 °C. Shapes are rasterized as GDAL does, through the inverse geotransform; where an
outline traced from a raster runs exactly through pixel centres, even a nanometre of projection decides, so the
tests hand both sides the outlines as PROJ projects them.

**On the page,** "Draw your own" works in the city the map shows. In Zurich the worker loads `data/air` instead of
`data/model` and the shape goes to the night-air model: the bar says so ("Zurich: the air at night."), the result
shows as the night-air examples do (30 m cells on the night-air layer, against the mean of Zurich's sensor
network, labelled "air at night, transferred from other cities"), and a fifth point under the draw button says
what that model can and cannot say. A link's city follows from its corners, so links from before stay Vienna's.

**The bar for Zurich** is `results/air_what_if`: `python -m uhi.air_what_if` runs OSM car parks (at least 0.5 ha)
as trees and lawn and OSM parks (at least 1 ha) built over and as a car park through `uhi.air_scenario`, in the
analysis step `air-what-if`, which also writes `site/data/air` from the same model. `node tests/air_check.js`
holds the browser to it; `tests/test_air_browser_export.py` runs a few sites on every run.

From run 47154823051 (air model bundle `45835669…`, the one the committed `site/data/air` comes from; the files
that run wrote for the page are those committed, byte for byte once unpacked): 48 sites, 96 changes.

| Sites | Change | Smallest | Median | Largest | Whole band on one side of zero |
|---|---|---|---|---|---|
| 10 car parks, 0.5 to 1.7 ha | park with trees (`trees`) | −0.16 °C | −0.30 °C | −0.70 °C | 0 of 10 |
| | lawn (`lawn`) | −0.16 °C | −0.29 °C | −0.69 °C | 0 of 10 |
| 38 parks, 1.0 to 10.8 ha | built over (`housing`) | −0.27 °C | +0.20 °C | +0.67 °C | 0 of 38 |
| | car park (`car_park`) | −0.10 °C | +0.44 °C | +1.55 °C | 4 of 38 |

Predicted change of the air at 2–3 m on hot, calm, clear nights, mean of the 30 m cells inside the site; "air,
night, transferred from other cities". The changes are small, and the band of the five models takes in zero
for 92 of the 96. Three of the ten car parks are mostly under a roof (multi-storey).

`node tests/air_check.js` against these: all 96 within 0.05 °C, the same cells in every one, the largest
difference of a cell 0.00005 °C, which is the rounding of `cells.csv`.

## What if: car parks as parks, parks built over

`python -m uhi.what_if` runs the scenario tool of the surface model for 152 sites in Vienna,
two changes each, and writes `results/what_if/`: `summary.csv` (one row per site and change:
the mean change inside the site with its band, today's value, the cells around), `cells.csv`
(every changed 90 m cell of every row), `sites.geojson` (the outlines) and `stats.json`.

| Sites | Change | Smallest | Median | Largest | Whole band on one side of zero |
|---|---|---|---|---|---|
| 57 car parks, 1.0 to 5.9 ha | park with trees (`trees`) | +0.2 °C | −1.4 °C | −3.5 °C | 46 of 57 |
| | lawn (`lawn`) | +0.5 °C | −0.9 °C | −2.8 °C | 33 of 57 |
| 95 parks, 1.0 to 374 ha | built over (`housing`) | −0.3 °C | +1.4 °C | +6.8 °C | 75 of 95 |
| | car park (`car_park`) | +0.2 °C | +2.0 °C | +8.4 °C | 89 of 95 |

Predicted change of the late-morning summer surface temperature, mean of the 90 m cells whose
centre lies inside the site. It is not air temperature.

- **Car parks** are the polygons of at least 1 ha in the class "Parkplätze u. Parkhäuser" of
  the city's 2022 land-use map (Realnutzungskartierung), not OpenStreetMap: it is the map the
  example "the largest car park" was chosen from, one rule for the whole city, and already in
  the pipeline. It has no names: a car park goes by district and rank by size ("Parkplatz
  Simmering 1"). Four of the 57 are mostly a building (multi-storey); they are kept and marked,
  and the change takes the building away too. One holds no cell centre and has no number of
  its own.
- **Parks** are the 95 of the multi-scene study, with its outlines. `housing` is the scenario
  tool's cover of that name: built over the way Vienna has built on green land since 2014 (in
  those places about 28 % buildings of 13 m, 36 % grass, the rest mostly paved), not dense housing.
- **Every change is one call of `uhi.scenario.run`**, as a GeoJSON file given to
  `python -m uhi.scenario` would be; the unchanged city's features are computed once for all
  304 runs. Four rows were checked against that tool run on its own from the outline in
  `sites.geojson`: Parkplatz Favoriten 1 as trees (−2.4174 °C, band −3.1535 to −1.6814),
  Parkplatz Donaustadt 10 as lawn (+0.4113, −0.2963 to +1.1189) and Volksgarten built over
  (+1.6203, +0.7784 to +2.4621) are the same to four decimals; the Prater as a car park differs
  by 0.0003 °C, because the outline file rounds its corners to 0.1 m.
- **Limits.** The model compares places; it does not forecast. A car park here is often one to
  three cells: for 11 of the 57 the tree park cannot be told from no change, and such a site
  can move by several tenths of a degree with a small change of the model (when the model was
  fitted again on exact features, 28 of the 302 changes moved by more than 0.2 °C, one by
  0.55 °C). Read its band, not its second digit. Where Vienna really built on green land since
  2014 the surface warmed by 0.6 °C on average and the model said 0.9 °C for those places, so
  the direction of "built over" is safer than its size. A
  whole park as one car park is beyond anything the model was trained on (the Prater: 617 of
  1,647 cells have a feature outside the training range).

```bash
gh workflow run analysis.yml -f step=what-if -f years=2013-2026   # about 17 minutes
gh run download --name results-what-if --dir /tmp/what-if && cp /tmp/what-if/what_if/* results/what_if/
python -m uhi.site_export --only what-if    # the page's files; stops if the cells do not give the table
```

## Then and now: land built over since 2014, observed against the model

`python -m uhi.backtest` (analysis step `backtest`) takes the land that the city's land-use map shows green in
2012 and 2014 and built in 2022 and 2024, and asks of every site: how did its surface change between the
satellite summers before and after, and what does the surface model say that change should be? The page
`then-and-now.html` shows the answer site by site, with the city's aerial photos of 2014 and 2022 (live from the
city's map service; the page stores none).

**Answer: on average the model is right; per site the noise is as big as the signal.** From run 47167207016
(analysis step `backtest`, with the model of the model step, bundle `f3265254`); a local run gave the same numbers.

| 52 sites of 1.1 to 7.0 ha | Average change | Error per site | r |
|---|---:|---:|---:|
| Observed (Landsat 8/9) | +0.59 °C | | |
| Model, the fold model that never saw the site | +0.49 °C | 0.71 °C | 0.41 |
| Model, all five (as on the map); observed inside their band at 60 % of the sites | +0.49 °C | 0.75 °C | 0.36 |
| Model, the four that saw the site (leakage control) | +0.49 °C | 0.77 °C | 0.34 |
| Model, with other building within 500 m turned back too | +0.53 °C | 0.71 °C | 0.41 |
| What-if tool, "built over" on the outline (what a planner could have asked in 2014) | +0.45 °C | 0.78 °C | 0.14 |
| Guess: the same average change everywhere | +0.59 °C | 0.67 °C | |
| Guess: no change | 0.00 °C | 0.78 °C | |

- **The average.** The mean error, −0.11 °C, is within the ±0.25 °C that chance allows a mean over 52 sites
  (1.96 standard errors of the errors).
- **Per site.** Land that did not change, laid in each site's own cells ("placebo sites"), scatters by 1.36 °C
  (median standard deviation) between the same summers, ±2.7 °C for 95 %. So 50 of the 52 predictions lie
  inside their site's band, and per site the model does not beat the same average guessed everywhere (0.71
  against 0.67 °C). It beats "no change" (0.78 °C) and ranks the sites somewhat (r = 0.41). The 16 sites of at
  least three cells: r = 0.50, error 1.04 °C, the same-average guess 1.03 °C.
- **Leakage.** The model learnt from 2019–2026, these sites included. The four fold models that saw a site do no
  better than the one that did not (0.77 against 0.71 °C), so it has not learnt these places by heart.
- **Fields changed too.** Fields that stayed fields moved by +0.25 °C against the city mean between the same
  summers. Measured against them, the sites changed by +0.34 °C; the model's +0.49 °C lies between the two
  readings.
- **The land-use map lags behind the ground.** A check by eye of every site in the city's aerial photo of the end
  of its before window (`data/backtest_photos.csv`, with what each photo shows): 8 of the 52 are already built
  there and 11 a building site, so their "before" holds part of the change; the page marks them. Without them,
  the 33 left: observed +0.53 °C, predicted +0.45 °C (mean error −0.08 °C, within ±0.27 °C), error per site
  0.63 °C against 0.59 °C for the same-average guess. Ending every before window a summer earlier instead, all
  52: observed +0.59 °C, predicted +0.49 °C, error per site 0.90 °C (fewer scenes before).

**Limits.** Surface at late morning on clear summer days, against the city mean, as everywhere here: not the air,
not the night. The "before" is partly assumed: no 10 m map of 2014 exists, so the model sees today's layout with
the site turned back into its 2014 cover, at today's typical greenness of that cover. Most sites hold one to three
cells of 90 m, and one thermal measurement is 100 m wide, so their edges mix with the land around. **One
direction only:** sealed land made green is left out. The land-use map shows 78 ha of it, 10 sites of at least
1 ha, few of them dated, and files the large new parks under street space or housing blocks.

**Method** (in detail in the module's docstring). *Sites:* the land-use editions 2012–2024 on the 30 m Landsat
grid; green (farmland, forest, other green) in 2012 and 2014, built (building land, traffic) in 2022 and 2024;
eight-connected, at least 1 ha; the editions between date each site (last green, first built). *Observed:* every
Landsat 8/9 summer scene of 2013–2026 with at least half the city clear (103), surface minus the clear city mean;
per 90 m cell the median over the summers from 2013 to the last green edition, and from the first built edition
to 2026; the years between are left out. *Noise:* the same cells in the same arrangement on every place where
they all fall on land of the site's old kind that never changed; ±1.96 standard deviations of those changes.
*Predicted:* the scenario tool's own steps: today's layout at 10 m against the same with the site turned back,
each cell by the fold model that never saw it; the five-model band as on the map. *Guesses:* the observed mean
for every site, and zero. *Two more readings:* every before window a summer shorter (`BEFORE_LAG`), with its own
noise; and only the sites the photo check shows green.

**Run it.** `python -m uhi.backtest [--out results/backtest]` after the model step (it needs `data/cache/model`
or the `model-bundle` artifact) and with the Landsat cache; on Actions the step `backtest`, about 8 minutes.
It reads the photo check from `data/backtest_photos.csv`; a site the check does not name stays out of that reading.
Then `python -m uhi.site_export --only backtest` writes `site/data/backtest.json` for the page and stops if a
number is not that of its sites. `node tests/backtest_smoke.js` checks the page in a browser (see its header).
`results/backtest` holds `sites.csv`, `cells.csv`, `scenes.csv`, `sites.geojson`, `stats.json` and
`predicted_against_observed.png`.

## Multi-scene analysis: parks vs sealed areas, summers 2013–2026

`python -m uhi.multi_scene` repeats the park comparison on every usable summer Landsat scene
instead of one morning, for 95 parks instead of six.

### Result

Surface temperature of parks minus the mean of eleven sealed reference sites across the city,
in the same scene. Negative means the park is cooler. The headline is for **parks away from
water**:

| Park size | Parks | Median difference | Middle half of the parks | Middle half of the scenes |
|---|---:|---:|---:|---:|
| small (1–3 ha) | 43 | −3.1 °C | −3.7 to −2.2 °C | −3.3 to −2.8 °C |
| medium (3–30 ha) | 20 | −3.9 °C | −5.2 to −2.9 °C | −4.4 to −3.7 °C |
| large (≥ 30 ha) | 1 | −5.7 °C | Augarten only | −6.4 to −5.2 °C |

Every size class was cooler than the sealed sites in all 59 scenes.

**Water bodies cool more than vegetation.** The 31 parks within 100 m of mapped water (Danube,
Alte Donau, Donaukanal, Wienfluss) are reported separately: their median is −7.0 °C, against
−3.2 °C for the 64 parks away from water, and it hardly depends on size (−6.6 °C small,
−6.6 °C medium, −7.4 °C large). They are cool even with little vegetation, because a 100 m
thermal pixel at the bank is partly water. Mixed in with the others they hide the effect of
greenness (r = −0.04 over all 95 parks); among the parks away from water it is clear:
r = −0.66, about 1.2 °C cooler per 0.1 NDVI.

![Cooling by park size](results/multi_scene/cooling_by_size.png)

![Cooling against NDVI](results/multi_scene/cooling_vs_ndvi.png)

**The baseline hardly moves the headline.** With only the three original sealed sites in the
western inner city (Westbahn tracks, Westgürtel, dense housing in Neubau), the same parks on
the same 59 scenes come out 0.3 °C cooler:

| Park size, away from water | Citywide baseline (11 sites) | Western baseline (3 sites) | Shift |
|---|---:|---:|---:|
| small | −3.1 °C | −3.3 °C | +0.3 °C |
| medium | −3.9 °C | −4.2 °C | +0.3 °C |
| large | −5.7 °C | −5.9 °C | +0.3 °C |

The western sites are slightly hotter than sealed areas elsewhere, so parks looked slightly
cooler against them. The eleven sealed sites all lie within about 1 °C of their common mean
(−0.9 to +1.1 °C).

**Sealed reference sites.** Besides the three western sites, the citywide baseline takes, per
land-use class and district (Realnutzungskartierung 2022), the largest connected area that is
at least 5 ha, has at most 10 % of its area within 100 m of water and at most 10 % of its
pixels in the permanent gaps of the temperature product. All eight rules found a site:

| Site | Area |
|---|---:|
| Favoriten dense housing | 200 ha |
| Favoriten rail yard | 62 ha |
| Floridsdorf industry | 50 ha |
| Brigittenau dense housing | 47 ha |
| Liesing industry | 26 ha |
| Favoriten logistics | 17 ha |
| Donaustadt retail | 13 ha |
| Simmering industry | 6 ha |

No category dropped out, but industry is thinly represented for a reason: much of Vienna's
industrial land has no temperature in the Landsat product. In Liesing and Simmering the rule
had to pass over the largest industrial areas (150 ha and 41 ha, about half to all of their
pixels in gaps) and took much smaller ones. Car parks have no site of their own: no area of
that class is large enough, so retail in Donaustadt stands in for them.

**Scenes.** 320 Landsat 8/9 scenes from June to August 2013–2026 make 175 overpasses (two
scenes cut from the same overpass count once). 59 were used. 99 were dropped because less than
80 % of the city was clear or covered, and 17 because one of the eleven sealed sites was
masked (with three sites it was 7, leaving 69). A site is skipped in a scene when less than
80 % of its pixels are usable.

**Size and greenness together.** For the parks away from water, a fit with both gives 1.1 °C
per 0.1 NDVI and 1.5 °C per tenfold area, and explains 55 % of the variation between parks.
The two are nearly independent here (r = 0.13).

**Per year.** No trend is visible, and none should be read into this plot: summers have
between 1 and 10 scenes.

![Cooling per summer](results/multi_scene/cooling_per_year.png)

### What this can and cannot show

- **Small parks.** Landsat measures temperature at 100 m and delivers it resampled to 30 m.
  A 1 ha park is one real measurement that also sees the streets around it, so the −3.1 °C
  for small parks is a lower bound on their true surface cooling, and part of the "larger is
  cooler" pattern is the sensor rather than the parks. Parks under 1 ha were left out for
  this reason. Sentinel-2 gives NDVI at 10 m, but that does not sharpen the temperature.
- **Surface, not air; morning, not night.** All scenes are from about 09:40 UTC. How much
  cooler the air is, and what happens at night, is not in this data.
- **The reference is a handful of sealed sites.** Parks are compared against their mean, so
  distance, elevation and surroundings are mixed into the difference. The citywide baseline
  reduces this but does not remove it.
- **Gaps in the temperature product.** About 9 % of the Vienna window never has a surface
  temperature. 12 parks fall in these gaps and were dropped (listed in `stats.json`).
- **NDVI is a summer median of 12 clear Sentinel-2 dates from 2022–2026**, not matched to each
  Landsat date. Park outlines and land use are the current ones for all years.
- **"Near water" is a simple rule** (within 100 m of water in the 2022 land-use map). It also
  flags parks next to the concrete Wienfluss channel, such as the Stadtpark.

### Run it

The run downloads about 1.1 GB and is meant for GitHub Actions, not for a laptop or a shared
server:

```bash
gh workflow run analysis.yml -f step=multi-scene -f years=2013-2026
gh run watch
gh run download --name results-multi-scene --dir results
```

The workflow only reads the repository. It keeps the downloaded windows in the Actions cache,
so later runs do not fetch everything again, and uploads `results/` as an artifact. Committing the small
result files happens through a normal pull request.

Locally the same thing is:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uhi.multi_scene
```

No account or key is needed. The first run downloads about 320 Landsat windows and 12
Sentinel-2 dates for Vienna into `data/cache/` (not committed) and takes around 15 minutes.
Later runs read the cache, need no network and take under a minute. `--help` lists the
thresholds; `--refresh` repeats the catalogue search to pick up new scenes.

Outputs in `results/multi_scene/`:

| File | Content |
|---|---|
| `scene_site.csv` | one row per scene and site: mean temperature, Landsat NDVI, difference to the sealed mean |
| `site_summary.csv` | per site: area, size class, near-water flag, Sentinel-2 NDVI, median and quartiles of the difference |
| `class_summary.csv` | per baseline, subset (away from water, near water, all parks) and size class |
| `baseline_comparison.csv` | parks away from water: citywide baseline against the three western sites, same scenes |
| `year_summary.csv` | per summer and size class |
| `scenes.csv` | every overpass considered and why it was used or skipped |
| `stats.json` | counts, Sentinel-2 dates, dropped sites, correlations |
| `cooling_*.png` | the three plots above |

### Tests

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

The tests cover the unit conversions, cloud masking, site statistics, the summaries and the
raster reader on small synthetic arrays, and run the whole pipeline on a synthetic city, all
without network. GitHub Actions runs them on every pull request.

## Ground truth: surface temperature against weather stations

`python -m uhi.stations` asks how far the surface-temperature differences above can be read as
air-temperature differences, which is what people feel and what the model will have to predict.

### Answer

**Not directly.** At the late-morning Landsat overpass, the places that are hotter at the
surface are not measurably warmer in the air at 2 m. The park results above are differences
in surface temperature and should be reported as such.

- **The surface is much hotter than the air:** by 9.8 °C in the median (middle half 7.1 to
  12.1 °C) over 485 station–overpass pairs, from +3.0 °C at the forested Jubiläumswarte to
  +14.4 °C at Innere Stadt.
- **Between the six stations below 300 m, the surface differs a lot and the air hardly at
  all.** Their median surface temperatures span 6.1 °C (34.5 °C at Mariabrunn to 40.6 °C at
  Innere Stadt); their median air temperatures span about 1 °C, and Innere Stadt, the hottest
  surface, has the coolest air of the six. Scene by scene, a station's surface deviation from
  the group says nothing about its air deviation: slope 0.00 °C of air per °C of surface,
  r = 0.01.
- **The one apparent link is altitude.** With the Jubiläumswarte (450 m) included, the slope
  is 0.10 and r = 0.60. But its air is about 1.8 °C cooler than at the other stations, and
  250 m of height accounts for about 1.6 °C of that on its own.
- **Day to day the two do move together** at every station (r = 0.68 to 0.92 over scenes): a
  hot day is hot at the surface and in the air. That is weather, not a difference between
  places.

![Differences between stations](results/stations/between_places.png)

![Surface minus air per station](results/stations/gap_per_station.png)

| Station | Altitude | Green within 300 m | Overpasses | Air (median) | Surface (median) | Surface − air |
|---|---:|---:|---:|---:|---:|---:|
| Innere Stadt | 177 m | 6 % | 74 | 26.4 °C | 40.6 °C | +14.4 °C |
| Donaufeld | 160 m | 16 % | 74 | 27.4 °C | 37.3 °C | +10.9 °C |
| Hohe Warte | 198 m | 26 % | 74 | 26.9 °C | 34.6 °C | +8.2 °C |
| Unterlaa | 200 m | 33 % | 72 | 26.8 °C | 38.4 °C | +11.6 °C |
| Mariabrunn | 225 m | 41 % | 50 | 26.8 °C | 34.5 °C | +7.9 °C |
| Stammersdorf | 191 m | 65 % | 73 | 26.7 °C | 36.6 °C | +10.5 °C |
| Jubiläumswarte | 450 m | 97 % | 68 | 25.1 °C | 27.9 °C | +3.0 °C |

**Suspect points removed.** 9 of 494 station–overpass pairs had a surface colder than the air
(4 at the Jubiläumswarte, 2 each at Mariabrunn and Stammersdorf, 1 at Hohe Warte). In late
morning in summer that is most likely cloud or cloud shadow the Landsat mask missed, so they
are left out. The conclusion does not depend on them: with all 494 pairs the slope among the
low stations was also 0.00 (r = −0.02) and the median gap 9.6 °C.

### Limits: what the model will and will not predict

- The model in the third part of the plan predicts **land surface temperature**, as Landsat
  sees it in the late morning.
- The comparison above shows that surface-temperature differences between places **cannot be
  read as air-temperature differences**. A scenario result such as "this car park becomes
  4 °C cooler as a park" is a statement about the ground, not about what a person feels.
- Air temperature would need other data: night-time thermal scenes (ECOSTRESS, which needs a
  free NASA account that the project does not have for now) or measurements from sensors
  inside the neighbourhoods.

### What this does not show

- **It does not show that parks fail to cool the air.** Weather stations are placed on open,
  mostly grassed ground away from buildings, by design. None stands in a street canyon, on a
  rail yard or inside a small park, so the stations do not sample the contrast the park
  analysis is about. Seven stations cannot settle it.
- **One time of day.** All overpasses are around 09:40 to 09:45 UTC, late morning, when the
  air is well mixed. Air-temperature differences between city and green areas are largest in
  the evening and at night, which Landsat does not see.
- **The urban/green split is crude:** 50 % green land use within 300 m puts only Stammersdorf
  and the Jubiläumswarte in the green class, so `urban_vs_green.csv` (surface 5.0 °C, air
  0.6 °C) is mostly the hill station again.
- For the model this means: surface temperature is a target it can be trained on, but a
  claim about felt temperature needs air measurements inside the neighbourhoods, at the hours
  that matter.

### Method

1. Takes the summer Landsat overpasses with at least 80 % of the city clear: 76 of them. (The
   park analysis uses 59, because it also needs all sealed reference sites clear.)
2. Loads the Vienna stations of GeoSphere Austria's 10-minute dataset (`klima-v2-10min`,
   open, no key, CC BY 4.0) and interpolates air temperature at 2 m to the minute of each
   overpass. Three stations are listed under two ids; each station is counted once.
   Pairs where the surface reads colder than the air are dropped as likely cloud.
3. Reads the Landsat surface temperature at the station's pixel and as the mean within 300 m.
   The 300 m value is the main one, since one thermal measurement is 100 m wide; the single
   pixel gives the same picture.
4. Classes each station as "urban" or "green" by the share of green land use within 300 m
   (2022 land-use map, 50 % threshold).

Run it with `gh workflow run analysis.yml -f step=stations`, then
`gh run download --name results-stations --dir results`. Outputs in `results/stations/`:

| File | Content |
|---|---|
| `station_scene.csv` | one row per station and overpass: air temperature, surface temperature (pixel and 300 m) |
| `station_summary.csv` | per station: surface minus air (median, quartiles), correlation over scenes, green share, altitude |
| `urban_vs_green.csv` | per scene, urban stations minus green stations, for the surface and for the air |
| `stats.json` | overall bias and correlation; how much of a surface difference between places shows up in the air |
| `*.png` | surface against air, the gap per station, differences between stations below 300 m |

## Ground truth at night: air temperature between stations on hot nights

`python -m uhi.night_stations` repeats the station comparison above at the hours when air
differences between city and green areas are largest: the evening (20:00–22:00) and the night
(02:00–04:00), Vienna local time, on hot, calm, clear summer nights.

### Answer

**Yes, at night the stations differ, and the differences line up with how built-up the
surroundings are. The link is suggestive, not proven: it rests on six stations.**

- **The stations spread out at night.** On 141 hot, calm, clear evenings and 189 such nights
  (2013–2026), the median air temperatures of the six stations below 300 m span 5.4 °C in the
  evening and 6.2 °C at night. At the 09:40 UTC overpass they spanned 0.6 °C.
- **Innere Stadt is the warmest, by about 3 °C.** Its air is 2.7 °C warmer than the mean of the
  six in the evening and 3.0 °C warmer at night (middle half of nights: +2.0 to +3.2 °C in the evening, +2.4 to +3.4 °C at night).
  By day it was the coolest (−0.3 °C). Donaufeld, Unterlaa and Hohe Warte are within about
  1 °C of the mean.
- **Mariabrunn is the coolest, by about 3 °C** (−2.7 °C in the evening, −3.3 °C at night), more
  than its surroundings explain: it has 41 % green and 35 % built-up within 300 m, which is
  neither the greenest nor the most open place. Stammersdorf, the greenest low station, is
  1.2 to 1.8 °C below the mean.
- **Green share and built-up share both follow the deviation.** Among the six, 10 percentage
  points more green within 300 m goes with about 0.7 to 0.8 °C cooler air (slope −7.9 °C per unit
  of share in the evening, r = −0.83; −7.2, r = −0.72 at night). 10 points more built-up cover
  within 300 m goes with about 0.5 °C warmer air (+5.3, r = 0.73; +5.2, r = 0.68), and the 500 m
  ring is weaker (+4.4, r = 0.62; +4.5, r = 0.59). By day the same lines were flat or pointed
  the other way (green +0.3, r = 0.34; built −0.4, r = −0.52).
- **Six points is few.** The bootstrap over nights (green, evening: slope −8.3 to −7.3) only says
  that the nights are enough to place each station; it says nothing about stations that are
  not here. Dropping one station at a time keeps the sign everywhere, but the size moves a lot:
  green evening −13.1 to −6.3, green night −14.5 to −4.7; built-up 300 m evening +4.2 to +6.6,
  night +2.0 to +6.4; built-up 500 m at night −0.2 to +6.6. Without Innere Stadt the night
  correlations fall to r = −0.53 (green) and 0.19 (built-up, 300 m). Only the evening green
  result passes the usual 5 % line for six points (|r| > 0.81), and only narrowly.
- **Hotter nights show more.** The same fit on all summer nights gives a green slope of −4.3
  (evening) and −4.6 (night) and a spread of medians of 3.2 and 4.2 °C. Hot nights alone
  (Tmax ≥ 30 °C, without the calm and clear filter) give −5.0 and −5.5; Tmax ≥ 25 °C with calm
  and clear gives −8.0 and −7.1, about the same as the main selection.
- **The Jubiläumswarte (450 m)** is 1.2 °C cooler than the six in the evening, about what its
  height alone gives (standard lapse rate, 258 m above their mean altitude: −1.7 °C). At night it
  is 1.0 °C warmer, 2.7 °C more than altitude predicts, with a wide spread (−0.3 to +2.6 °C):
  on still, clear nights the hill stands above the cold air that collects lower down. It is left
  out of the fits.

![Air deviation per station](results/night_stations/deviation_per_station.png)

![Deviation against green and built-up share](results/night_stations/deviation_vs_layout.png)

Median air temperature minus the mean of the six stations below 300 m, hot, calm, clear nights
(middle half of nights in brackets), against the day result at 09:40 UTC:

| Station | Altitude | Green 300 m | Built-up 300 m | Built-up 500 m | Evening 20–22 h | Night 02–04 h | Day 09:40 UTC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Innere Stadt | 177 m | 6 % | 90 % | 88 % | +2.7 (+2.0 to +3.2) | +3.0 (+2.4 to +3.4) | −0.3 |
| Donaufeld | 160 m | 16 % | 50 % | 45 % | +1.1 (+0.8 to +1.5) | +0.5 (+0.3 to +0.8) | +0.3 |
| Hohe Warte | 198 m | 26 % | 40 % | 46 % | −0.1 (−0.4 to +0.1) | +0.2 (0.0 to +0.5) | 0.0 |
| Unterlaa | 200 m | 33 % | 21 % | 13 % | +0.6 (−0.1 to +1.4) | +0.5 (+0.1 to +0.8) | −0.1 |
| Mariabrunn | 225 m | 41 % | 35 % | 39 % | −2.7 (−3.2 to −2.1) | −3.3 (−3.7 to −2.5) | −0.1 |
| Stammersdorf | 191 m | 65 % | 13 % | 15 % | −1.8 (−2.4 to −0.9) | −1.2 (−1.6 to −0.8) | +0.1 |
| Jubiläumswarte | 450 m | 97 % | 6 % | 7 % | −1.2 (−1.8 to −0.5) | +1.0 (−0.3 to +2.6) | not in group |

(All °C. Evening: 141 nights, night: 189 nights. Day: 76 overpasses.)

### What this does not show

- **It does not show what a street canyon or a small park does.** The seven stations stand on
  open ground by design. Innere Stadt is the most built-up of them, but 90 % built-up around a
  station is not the same as a courtyard or a street.
- **Six stations, not six hundred.** Green share, built-up share, distance from the centre and
  position relative to the hills move together here, so the data cannot say which of them
  matters. Mariabrunn, the largest outlier, is not explained by either layout number, and the
  likely cause (cold air flowing down from the Wienerwald at the city's western edge, or
  something about the site) was not checked.
- **Only calm, clear, hot nights.** The selection is made at Hohe Warte; the other stations can
  be under a different wind. On windy or cloudy nights the differences are smaller (all summer
  nights: spread 3.2 and 4.2 °C).
- **Not independent nights.** Hot spells give runs of similar nights, and 14 summers
  contribute unevenly (2 evenings in 2014, 16 in 2015). The bootstrap treats nights as
  independent and so understates the uncertainty.
- **Air at 2 m at three hours of the night is not the daily mean or the daytime heat people
  feel.** Surface temperature at night is not measured here at all.
- The built-up share is buildings plus roads, paved areas and rail from the base map; trees
  over sealed ground and building height are not accounted for.

### Method

1. Downloads June–August of 2013–2026 from GeoSphere Austria's 10-minute dataset
   (`klima-v2-10min`, open, no key, CC BY 4.0) for the seven Vienna stations: air temperature
   at 2 m (`tl`), arithmetic mean wind at 10 m (`ffam`) and sunshine duration (`so`) only, one
   request per summer. Stations listed under two ids are counted once, as above.
2. Windows are 20:00–22:00 and 02:00–04:00 Vienna local time, cut with timezone-aware
   timestamps (CEST: 18–20 and 00–02 UTC). A station's window value is the mean of its readings,
   and needs at least 10 of 12. The 02:00–04:00 window belongs to the evening before.
3. A night is **hot, calm and clear** when, at Hohe Warte, the daily maximum of the day the
   evening belongs to is at least 30 °C (the day before, for the 02–04 window), the mean wind
   over the window is at most 3 m/s, and that day's sunshine is at least 75 % of the
   astronomically possible duration at the station's latitude. A share is used rather than
   fixed hours because the possible duration falls from 16.3 h in June to 14.4 h at the end of
   August; 75 % is 12 h on 21 June. Sensitivity runs: all summer nights; Tmax ≥ 30 °C only;
   Tmax ≥ 25 °C with calm and clear.
4. The deviation is each station's window value minus the mean of the six stations below 300 m
   (the group of the daytime comparison, including the station itself), for each night and
   window; nights where one of the six is missing are skipped. Medians and quartiles are over
   nights.
5. Layout around each station: green share within 300 m as in the daytime comparison (2022
   land-use map), and built-up share within 300 m and 500 m from the Flächenmehrzweckkarte
   (buildings, roads, paved areas, rail), by exact intersection of the circle.
6. Slope and r of the six median deviations on each layout number; bootstrap over nights
   (2000 draws, the same nights for all stations); leave-one-station-out. The daytime numbers
   are recomputed from `results/stations/station_scene.csv` with the same group.

### Run it

```bash
gh workflow run analysis.yml -f step=night-stations -f years=2013-2026
gh run download --name results-night-stations --dir results
# or locally (downloads about 14 CSV files of 10-minute readings and a few small map extracts)
python -m uhi.night_stations --years 2013-2026
```

Outputs in `results/night_stations/`:

| File | Content |
|---|---|
| `station_night.csv` | one row per station, night and window: air temperature, deviation, Tmax, wind, sunshine share, and a flag per night selection |
| `station_summary.csv` | per station and window, hot calm clear nights: median deviation, quartiles, nights, green and built-up share, daytime deviation |
| `station_summary_sensitivity.csv` | the same for all four night selections |
| `stats.json` | thresholds, nights per selection, slopes and r with bootstrap and leave-one-out ranges, Jubiläumswarte and altitude, the daytime result |
| `*.png` | deviation per station next to the day result; deviation against green and built-up share |

## Warming split: regional climate against city growth, summers 1981–2026

`python -m uhi.warming_split` is the second part of the plan: how much of Vienna's summer
warming since the 1980s is the regional climate, and how much comes from the city itself.

### Result

**Almost all of it is regional.** Of about 3.1 °C of summer warming at Wien-Hohe Warte
between 1981 and 2025, about 2.9 °C also happened in three towns 40–65 km away, and about
0.2 °C is extra in Vienna. At the surface, land that was built over since 1985 became
0.5 °C warmer than land that stayed farmland, and 1.9 °C warmer than all land that stayed
green.

| Summer (June–August) air temperature, trend line 1981–2025 | Change | 95 % interval |
|---|---:|---:|
| Wien-Hohe Warte | +3.1 °C | ± 0.9 °C |
| Regional: mean of Eisenstadt, Retz, St. Pölten | +2.9 °C | ± 0.9 °C |
| Urban extra: Hohe Warte minus the three towns | +0.18 °C | ± 0.11 °C |

These are the homogenised HISTALP series. The intervals of the first two rows are wide
because summers differ a lot from year to year; the difference is steadier because city and
towns share the same weather. **The references are small towns, not open country**, so the
urban extra is "Vienna against small towns" and probably a lower bound. It also differs by
reference: −0.02 °C per decade against Eisenstadt, +0.07 against Retz and St. Pölten.

![Summer air temperature, urban and rural](results/warming_split/air_trends.png)

**Cross-checks with the series that are not homogenised** give the same picture:

| Comparison | Summers | Urban extra | 95 % interval |
|---|---|---:|---:|
| Innere Stadt + Hohe Warte minus 5 rural stations | 1985–2026 (37) | +0.06 °C | ± 0.19 °C |
| Innere Stadt alone minus the same 5 | 1985–2026 | +0.19 °C | ± 0.17 °C |
| Hohe Warte alone minus the same 5 | 1983–2026 | −0.08 °C | ± 0.22 °C |
| SPARTACUS grid: built-up city minus rural ring | 1981–2026 | +0.10 °C | ± 0.06 °C |

The five rural stations (Bruckneudorf, Langenlebarn, Schwechat airport, Neusiedl am See,
Seibersdorf) warmed by 0.70 to 0.80 °C per decade, Hohe Warte by 0.72 and Innere Stadt by
0.85. The city is warmer than its surroundings, but it was already so in the 1980s: the
Innere Stadt is about 1.4 °C above the rural stations in the daily mean and the two urban
stations about 1.9 °C above them in the nightly minimum, then as now. Minimum and maximum
show no clearer urban trend than the mean (+0.16 ± 0.36 °C and +0.20 ± 0.22 °C).

**Land use.** 1,569 ha, 3.8 % of the city, changed from green to sealed between 1981 and
2024 in the strict sense used here (green in every map up to one edition, sealed in every
one after). About 800 ha of that happened between 1985 and 1997. Farmland shrank from
8,490 ha to 5,060 ha. GHSL agrees from an independent source: building footprints grew from
5,560 ha (1980) to 7,080 ha (2020), and on the converted pixels their share doubled from
15 % to 31 %, against 1 % → 1 % on stable green.

![Land use by map edition](results/warming_split/land_use.png)

**Surface, converted land.** Converted minus stable reference in the same scene, after
minus before:

| Converted between | Area | Against all stable green | Against stable farmland |
|---|---:|---:|---:|
| 1985 and 1997 | 801 ha | +2.2 °C | +0.4 °C |
| 2005 and 2016 | 306 ha | +1.6 °C | +1.0 °C |
| 2012 and 2024 | 147 ha | +1.2 °C | −0.1 °C |
| Area-weighted | | **+1.9 °C** | **+0.5 °C** |
| 2005 and 2007/08 (change of map scheme, not in the mean) | 233 ha | +1.2 °C | +0.7 °C |

The two references disagree, and the farmland one is the fairer: 64–85 % of the converted
land was farmland. In late-morning summer scenes Vienna's fields are almost as hot as its
sealed land (sealed minus farmland: 0.5 to 1.5 °C; sealed minus forest: 9 to 10 °C), because
by July much of the grain is ripe or cut. Building on a field therefore changes the
late-morning surface temperature little. Against "all green", which is one third forest, the
converted land was already 4.5 to 5.6 °C hotter before it was built on, and it was drifting
upwards before the conversion (left panel below), so +1.9 °C overstates the effect of
sealing. Vegetation did drop on the converted land (NDVI −0.07 against farmland, −0.13
against all green), so the conversions are real. With the same sensor before and after
(Landsat 5 only, first period), the numbers are +1.6 °C and −0.1 °C.

![Converted land before and after](results/warming_split/converted_land.png)

**Surface, sealed against green over time.** Land that stayed sealed minus land that stayed
green was 5.9 °C in the Landsat 4/5 scenes, 6.6 °C with Landsat 7 and 7.1 °C with Landsat
8/9: +0.31 ± 0.34 °C per decade. Most of that is the overpass time, which moved from about
08:45–09:35 UTC to 09:40–09:45 (sun 5° higher): each degree of sun elevation adds about
0.3 °C to the gap, and with it held fixed the trend is +0.03 °C per decade. So the surface
contrast itself has not measurably grown.

![Sealed minus green per summer](results/warming_split/surface_gap.png)

**Scenes.** 852 Landsat items make 479 summer overpasses 1984–2026; 211 were used (99
Landsat 4/5, 34 Landsat 7, 78 Landsat 8/9). 217 were too cloudy over the city, 46 did not
cover 60 % of it and 5 had a stable zone masked. 2012 has no usable scene.

### Limits

- **Air and surface answer different questions.** The air split is for the 2 m air
  temperature at weather stations, all day. The surface numbers are for the ground at about
  09:40 UTC on clear days. As the station comparison above shows, surface differences
  between places cannot be read as air differences.
- **Two urban stations.** Hohe Warte lies in a garden district and Innere Stadt in the old
  centre; neither stands in a newly built quarter. The stations therefore say
  that the existing city did not warm faster than its surroundings. They cannot say what
  happened to the air inside the 1,569 ha that were built over.
- **Homogenisation.** HISTALP removes breaks from station moves and instrument changes; its
  authors state that the series are "homogenised", not guaranteed "homogeneous". It offers
  no rural station in the Vienna basin up to now. The raw series contain moves: 10 of the
  13 stations changed site at least once since 1981 (`stations.csv`), which is why the raw
  split serves only as a cross-check. The trend intervals treat years as independent.
- **Old land-use codes.** The 1981–2005 maps were translated by overlap with 2007/08. Seven
  codes were unclear and count as neither green nor sealed (`landuse_codes.csv`); in 1981
  they cover 2,140 ha. The 2001, 2003 and 2005 editions show almost no change against 1997
  (10 ha converted), so conversions of those years surface only in 2007/08, mixed with the
  change of scheme. Land use is mapped per block, not per surface: a "sealed" block can
  hold gardens.
- **A quarter of the converted land has no surface temperature.** 26 % of it lies in the
  permanent holes of the Landsat product (10 % for the city), mostly industrial land.
  The surface numbers describe the rest.
- **Sensors.** Landsat 4/5 measures temperature at 120 m, Landsat 7 at 60 m, Landsat 8/9 at
  100 m; edges of each zone were removed (30–60 m), but small converted areas still mix
  with their surroundings, which pulls their effect towards zero. Only the first period has
  a same-sensor comparison, with 11 scenes before.
- **Landsat 7** did not bridge 2012: its striped gaps left no scene with enough of the
  city covered. It contributes 34 scenes from 1999–2011.
- **Morning overpass, drifting.** The overpass moved by up to an hour over the 42 years.
  The sealed-minus-green trend is corrected for sun elevation with one linear term; the
  before/after numbers for converted land are not.
- **Farmland is not a fixed reference.** Its temperature depends on crop and harvest date,
  which vary by year and may themselves shift with the climate.

### Method

1. **Air, regional against urban.** June–August mean air temperature per year. The main
   split uses the homogenised HISTALP series: Wien-Hohe Warte against Eisenstadt, Retz and
   St. Pölten, the nearest low-lying stations that HISTALP carries up to now. These three
   are small towns 40–65 km away, not open country, so this urban extra is "Vienna against
   small towns" and probably a lower bound. The cross-check
   uses GeoSphere Austria's monthly station series, which are not homogenised but include
   stations closer to the city. Urban there: Innere Stadt (from 1985) and Hohe Warte. Rural:
   every station within 45 km, below 300 m, outside the city, with at least 85 % of the
   summers and less than 10 % building footprint within 1 km (GHSL). The rural trend is the regional
   part; the trend of urban minus rural is the urban extra. Only summers in which all these
   stations have data are used, so the parts add up. The SPARTACUS 1 km grid, sampled every
   4 km in a ring 15–40 km around the centre, is a second regional series.
2. **Land use.** All 17 editions of the Realnutzungskartierung (1981–2024) are put on the
   30 m Landsat grid and reduced to sealed, farmland, forest, other green, water and other.
   A pixel is *converted* when it is green in every edition up to one point and sealed in
   every edition after it, with at least two editions on each side. Converted pixels are
   pooled into four periods (1985–1997, 1997–2005, 2005–2016, 2012–2024); pixels that never
   have a temperature in the Landsat product are left out. GHSL built-up surface
   (1975–2020) is a cross-check from an independent source.
3. **Surface.** Every usable summer scene of Landsat 4/5 (1984–2011), Landsat 7 (1999–2012)
   and Landsat 8/9 (2013–). Only differences within one scene are used: land that stayed
   sealed minus land that stayed green, over time; and converted land minus stable green,
   before against after the conversion. Scenes between the last green and the first sealed
   edition are left out.

HISTALP: Auer I. et al. (2007), HISTALP – historical instrumental climatological surface
time series of the Greater Alpine Region, Int. J. Climatol. 27, 17–46; data from
<https://www.zamg.ac.at/histalp/>, Austrian series free for non-commercial research. Only
the summer means used here are stored in this repository.

Two things in the data shaped this:

- **The editions up to 2005 have two-letter codes and no published legend.** The codes are
  translated by where each one lies in the 2007/08 edition, which names its classes
  (`landuse_codes.csv`). A code whose area is less than 70 % one group counts as unclear.
  Areas that flip from green to sealed exactly between 2005 and 2007/08 are reported but
  kept out of the headline, because that flip can be the change of scheme.
- **Landsat 7 is used only up to 2012**, to bridge the year between Landsat 5 and 8. After
  2013 it adds little, has striped gaps, and from 2017 its orbit drifted to an earlier hour.

Run it with `gh workflow run analysis.yml -f step=warming-split -f years=1981-2026`, then
`gh run download --name results-warming-split --dir results`. The first run downloads about
4 GB (852 Landsat windows); later runs read the Actions cache. Outputs in `results/warming_split/`:

| File | Content |
|---|---|
| `stats.json` | the headline split, all trends with intervals, counts |
| `air_homogenised.csv` | HISTALP summer means per station and year |
| `air_summer.csv`, `air_trends.csv` | raw series: summer mean, minimum and maximum per place and year; trend per place |
| `stations.csv` | stations used, their role, built-up share, relocations |
| `landuse_by_edition.csv` | hectares per group and edition, with GHSL built-up surface |
| `landuse_codes.csv` | the old two-letter codes and the group each was given |
| `scenes.csv` | every overpass: sensor, time, sun elevation, used or why not, temperature per zone |
| `surface_gap_by_year.csv` | sealed minus green per summer |
| `cohorts.csv`, `event_study.csv` | converted land per conversion period and reference, before and after |
| `*.png` | air trends, land use, sealed minus green, converted land |

## Model: surface temperature from the layout of the city

`python -m uhi.model` is the third part of the plan: a model that predicts the summer
surface temperature of a place from what is built and planted there, and a tool that
answers "what if this car park became a park?".

### Result

**The model reproduces the surface temperature map of places it has never seen to within
about 0.7 °C.** Its answers for a change of layout are plausible in direction and size for
parks; for building on fields it cannot tell a small warming from no change.

What is predicted: Landsat 8/9 surface temperature minus the city mean of the same scene,
as the median over the 55 clear summer scenes of 2019–2026, on 90 m cells. Across the
45,865 cells with a temperature this ranges from −7.5 °C (5th percentile: forest, water) to
+5.6 °C (95th percentile: dense city, industry).

![Observed, predicted and difference](results/model/maps.png)

**Check 1: places the model has not seen.** The city is cut into 2 km blocks in five
groups; each cell is predicted by a model trained on the other four groups.

| Model | Test cells | R² | Mean absolute error |
|---|---|---:|---:|
| Gradient boosting | all held-out cells (45,865) | 0.960 | 0.64 °C |
| Gradient boosting | at least 500 m from any training block (18,309) | 0.958 | 0.67 °C |
| Linear (ridge) | all held-out cells | 0.933 | 0.82 °C |
| Linear (ridge) | at least 500 m from any training block | 0.930 | 0.84 °C |

The 500 m buffer matters little: the widest feature reaches 500 m, so cells near a block
edge share surroundings with training cells, but leaving them out costs only 0.03 °C. The
second row is the honest score and the error the scenario tool uses.

**Check 2: parks.** For the 60 parks of the first part that hold at least three cells, the
prediction by models that did not see them follows the observed value closely: r = 0.97,
mean error 0.43 °C, slope 0.96. The model knows which parks are cooler than others.

**Check 3: land that was really built over.** 251 ha were green in the 2012 and 2014 land-use
maps and sealed in 2022 and 2024 (148 cells). A reduced model, with only the features that
exist for both dates, is trained on 2013–2016 and asked for 2019–2026:

| | Observed change | Predicted, with NDVI | Predicted, without NDVI |
|---|---:|---:|---:|
| Built-over cells (148) | +0.59 °C | +0.90 °C | +0.46 °C |
| Unchanged cells (42,697) | +0.05 °C | −0.07 °C | +0.03 °C |

The average is right in sign and size; cell by cell it is weak (r = 0.36 with NDVI, 0.13
without; mean error 0.9 °C). "With NDVI" knows how green the place is afterwards, which a
planner does not. This is a sanity check on a small sample with a weaker model, not a
validation of the scenario tool. The page "Then and now" (`python -m uhi.backtest`, see
[Then and now](#then-and-now-land-built-over-since-2014-observed-against-the-model)) repeats it site by site with the
full model.

![Parks and conversions, observed against predicted](results/model/checks.png)

**What the model relies on.** Greenness (NDVI) by far, then forest and water nearby, then
buildings and their height. Tree crowns from the Baumkataster add almost nothing once NDVI
is known. The surroundings count more than the cell itself: NDVI within 150 m is four times
as important as NDVI of the cell, as expected from a 100 m sensor.

![Importance](results/model/importance.png)

![Prediction against single features](results/model/partial_dependence.png)

**Hot days.** 30 of the 55 scenes fall on days with a maximum of 30 °C or more at Hohe
Warte. The model fitted on those alone scores the same (R² 0.955, error 0.70 °C away from
training blocks), and the hot-day map is the same map: r = 0.993 with the main target, the
contrasts 1 % larger. A separate hot-day model is not needed.

### Example scenarios

Chosen by rule from the 2022 land-use map: the largest car park and the largest field.
Change of the late-morning summer surface temperature, mean over the cells inside the
polygon, with the band in brackets:

| Scenario | Area | Predicted change inside | Cells around (within 500 m) |
|---|---:|---:|---:|
| Car park → park with trees | 5.9 ha | **−2.8 °C** (−3.8 to −1.9) | −0.1 °C |
| Car park → lawn | 5.9 ha | **−1.6 °C** (−2.4 to −0.8) | −0.1 °C |
| 1 ha of that car park → pocket park with trees | 1.0 ha | **−0.7 °C** (−1.5 to +0.1) | −0.0 °C |
| Field → built over | 205 ha | **−0.4 °C** (−1.3 to +0.4) | −0.1 °C |

- The tree park agrees with the first part of this project, where parks of 3–30 ha away from
  water were 3.9 °C cooler than sealed sites.
- The pocket park shows the dilution: the same change on 1 ha moves the 100 m measurement by
  a quarter as much, and the band includes zero.
- "Built over" means the mix found on the land Vienna built over since 2014: 28 % building
  (13 m high on average), 31 % roads and paving, 36 % grass, NDVI 0.31. The model predicts
  no clear change, in line with the second part (fields are almost as hot as sealed land in
  July). The real conversions warmed by +0.6 °C, just outside the band. So for building on
  fields the tool is right that the change is small and cannot be trusted on its sign.

![Car park to tree park](results/model/scenarios/car_park_to_tree_park.png)

### The scenario tool

A scenario is a GeoJSON file with one or more polygons (longitude/latitude). Each polygon has
a `cover`: `lawn`, `trees`, `car_park`, `paved`, `building`, `housing` or `water`;
`building` and `housing` take `height_m`. `results/model/scenarios/examples.geojson` holds
the four examples above as a template.

```bash
# on GitHub Actions: put the file under scenarios/ on a branch, then
gh workflow run analysis.yml --ref my-branch -f step=scenario -f scenarios="scenarios/my_idea.geojson"
gh run download --name results-scenario --dir results

# or locally, with the model from the last model run (36 MB, no other downloads)
gh run download --name model-bundle --dir data/cache/model
.venv/bin/python -m uhi.scenario scenarios/my_idea.geojson
```

Per scenario it writes the change per cell with its band (`*_cells.csv`), a summary
(`*.json`) and a map (`*.png`). The band combines how much the five models disagree about
the change with the model's held-out error of 0.67 °C. `features_outside_training` counts
features of a cell that lie beyond anything in today's Vienna; treat such cells with care.

### Limits

- **Surface, late morning, clear summer days.** About 09:40 UTC. Not air temperature, not
  the night, not what a person feels. The station comparison above found no link between
  surface and air differences at that hour.
- **Differences between places, not changes over time.** The model has learned that green
  places are cooler than sealed ones. It assumes that a place which is made green becomes
  like the places that are green. A park in a dense district also differs in other ways.
- **NDVI is a result of a layout, not an input.** Every new cover gets the typical NDVI of
  that cover in Vienna today (lawn 0.58, lawn with trees 0.68, road 0.20). A newly planted
  park is not that green for years, and a dry summer lowers it everywhere.
- **Small changes are diluted.** One thermal measurement is 100 m wide. A change below about
  1 ha moves it by a fraction, and the answer is then smaller than the band.
- **Fields.** In July the fields are nearly as hot as sealed land. Scenarios that start
  from farmland come out near zero, and check 3 shows the sign is not reliable there.
- **No temperature for 10 % of the city.** 5,232 of 51,097 cells lie in the permanent holes
  of the Landsat product, mostly large industrial sites. The model was not trained there
  and scenarios on such land rest on what it learned elsewhere.
- **The band is not a confidence interval in the strict sense.** It is the spread of five
  models combined with the typical held-out error. It does not cover the assumptions above.
- **Tree register.** The Baumkataster holds trees the city manages; private gardens and
  forests are missing, which is one reason crowns add little beside NDVI.
- **Land cover is the current Flächenmehrzweckkarte**, the target is 2019–2026. Places that
  changed in those years are slightly mislabelled.

### Method

1. **Target:** per scene, surface temperature minus the mean over the clear city pixels;
   median over scenes with at least 80 % of the city clear; mean of the 3×3 Landsat pixels
   of a cell (at least 6 valid).
2. **Layout at 10 m:** land cover and building height (roof level minus ground level) from
   the Flächenmehrzweckkarte, fetched in 4 km tiles; tree crowns from the Baumkataster;
   Sentinel-2 NDVI (median of 12 clear summer dates 2022–2026); elevation from the
   Copernicus DEM.
3. **Features, 37:** share of building, road and parking, other paving, rail, grass,
   forest, field, water and unmapped; building height; NDVI; each for the cell and as the
   mean within 150 m and 500 m. Tree crowns for the cell and 150 m. Elevation and distance
   to water. No coordinates and no district, so the model cannot learn where a cell is.
   The means within a radius are exact: every value is rounded to a millionth and whole
   numbers are added up with running sums along the rows of the disc, then divided once.
   Whole numbers are exact in 64-bit floats, so a share of zero is zero, a part of the city
   gives the same numbers as the whole city, and the feature table has the same fingerprint
   on every machine (`features_sha256` in `stats.json`).
4. **Models:** ridge regression as baseline, gradient boosting
   (`HistGradientBoostingRegressor`) as the model; five-fold cross-validation over 2 km
   blocks. The five boosting models together are the scenario tool.

**Fitted again on 2 December 2026.** Until then the means within 150 m and 500 m came from a
Fourier transform. Where a share is zero (no rail, field, water or forest nearby) that leaves
numbers of about 1e-17, half of them negative, in a pattern that depends on the size of the
array and the library. The trees split on it: 11,564 of the model's 60,000 splits sat on
such dust. The numbers published before were the fitted model's own and repeated exactly,
but only with the same code on the whole city, and part of every prediction hung on noise.
With exact means no split sits on dust (1,085 sit at exactly zero: "any rail nearby, or
none"). Old against new:

| | before | now |
|---|---|---|
| Error on blocks away from training, R² | 0.669 °C, 0.958 | 0.668 °C, 0.958 |
| Error on all held-out cells, R² | 0.641 °C, 0.961 | 0.643 °C, 0.960 |
| Prediction per cell in the city | | median shift 0.06 °C, 99 % within 0.36 °C, worst 0.96 °C |
| Car park → park with trees | −2.67 °C (−3.61 to −1.74) | −2.83 °C (−3.81 to −1.85) |
| Car park → lawn | −1.56 °C (−2.39 to −0.72) | −1.61 °C (−2.43 to −0.79) |
| Pocket park | −0.74 °C (−1.53 to +0.05) | −0.71 °C (−1.47 to +0.06) |
| Field → built over | −0.30 °C (−1.13 to +0.54) | −0.43 °C (−1.29 to +0.44) |
| Real conversions, predicted | +0.51 to +0.96 °C | +0.46 to +0.90 °C |
| What-if table, 302 changes with a number | | 91 moved by more than 0.1 °C, 28 by more than 0.2 °C, the largest by 0.55 °C |

The comparison also contains a little newer city data: the run fetched the city's map
again, and 106 of 7.5 million land-cover pixels, 20 building heights and 128 tree-crown
pixels differ from the copy of 27 November. `stats.json` now records a fingerprint of every
layer and the day it was fetched (`layers`), so that a later run can tell a changed model
from a changed map. The night-air model uses the same means; it is linear, its maps moved by
at most 0.000003 °C, and its results were left as they were.

Run it with `gh workflow run analysis.yml -f step=model -f years=2013-2026`, then
`gh run download --name results-model --dir results`. The first run fetches the
Flächenmehrzweckkarte (about 2 million polygons, 2–3 GB) and keeps only rasters; it took
13 minutes, later runs about 3. With `-f trial=true` the fitted model is kept apart
(artifact `model-bundle-trial`, cache not saved) and `-f step=what-if -f trial=true` runs
with that one: a new fit can be compared before it replaces the stored model. Outputs in
`results/model/`:

| File | Content |
|---|---|
| `stats.json` | scores, the three checks, hot days, the housing recipe, the example scenarios |
| `cv_scores.csv` | both models, with and without the 500 m buffer |
| `importance.csv`, `partial_dependence.csv` | per feature |
| `parks_check.csv`, `conversion_check.csv` | observed and predicted per park and per built-over cell |
| `scenes.csv` | every overpass: clear share, hot day, used |
| `scenarios/` | maps of the four examples and `examples.geojson` |
| `*.png` | the plots above |

## Air temperature at night: a model trained on Zurich's street sensors

`python -m uhi.air_model` predicts how much warmer or cooler the **air** is at a place than
the city around it on hot, calm, clear nights, from what is built and planted there. Vienna
has no open air measurements inside its neighbourhoods, so the model is trained and checked
in **Zurich**, where the city runs about 90 street sensors, and tested in Winterthur. Applying
it to Vienna is a **bonus**, checked against Vienna's seven weather stations.

### Result

**In Zurich the model predicts the night-time air temperature of places it has not seen to
within about 0.6 °C, far better than elevation alone. It carries over to another city in its
ranking of places, not in the size of the contrasts. In Vienna it puts six weather stations
in nearly the right order: a check, not a validation.**

What is predicted: per street station, its air temperature minus the mean of its network,
as the median over hot (Tmax ≥ 30 °C), calm and clear nights, for the evening (20–22 h) and
the night (02–04 h). In Zurich (91 stations, 2019–2026, 62–64 such nights) this spans
−3.1 to +2.7 °C at night (standard deviation 1.3 °C) and −5.6 to +3.0 °C in the evening.
In Winterthur (23 stations, 2023–2026) the spread is about half as large.

**Check a: places the model has not seen, in Zurich.** Stations are grouped into 1.5 km
blocks, five folds of whole blocks, and every training station within 500 m of a test
station is left out (the widest feature reaches 500 m). Mean over 20 random block layouts;
the spread between layouts is ±0.02 in R² and MAE.

| Model | Night R² | Night MAE | Evening R² | Evening MAE |
|---|---:|---:|---:|---:|
| Predict zero (the network mean) | 0.00 | 1.07 °C | −0.01 | 1.30 °C |
| Elevation only (linear) | 0.12 | 1.00 °C | 0.29 | 1.11 °C |
| **Ridge regression, 9 features** | **0.65** | **0.63 °C** | **0.67** | **0.76 °C** |
| Random forest, same features | 0.57 | 0.69 °C | 0.63 | 0.79 °C |

The ridge model is the one used: it is simpler and scores better. Elevation explains little
by itself. The coldest Zurich station in the evening (P16, −5.6 °C, 16 nights) lies about 60 m
above the network's mean height, in a wooded hollow: 83 % tree cover within 150 m and
23 m below its surroundings. Elevation alone predicts −1.1 °C there, the model −3.2 °C. The
high stations are cool mainly because they stand in forest.

**Check b: another city.** Trained on all of Zurich, tested on Winterthur; predictions are
centred on their own network mean, as the observations are.

| Zurich → Winterthur | r | Slope (predicted per observed) | MAE | MAE of "predict zero" |
|---|---:|---:|---:|---:|
| Ridge, evening | 0.82 | 0.96 | 0.47 °C | 0.67 °C |
| Ridge, night | 0.47 | 0.90 | 0.75 °C | 0.46 °C |
| Random forest, night | 0.48 | 0.67 | 0.57 °C | 0.46 °C |

- **In the evening it transfers:** the ranking is good and the size is right.
- **At night it ranks moderately and exaggerates.** Its predicted contrasts in Winterthur are
  twice the observed ones (standard deviation 1.13 against 0.59 °C), so its error is larger
  than that of predicting no difference at all. Winterthur is smaller and less dense, and its
  sensors and their siting differ; the Zurich model does not know that a smaller city has
  weaker night contrasts.
- **The other way round does not work.** Trained on Winterthur's 23 stations, ridge
  extrapolates wildly in Zurich, and the forest flattens everything (r 0.71 at night, slope
  0.11, MAE 0.95 °C against 1.07 °C for "predict zero").

The night error in Winterthur, 0.75 °C, is the error the scenario tool adds to every band.

![Zurich held-out, Winterthur, Vienna](results/air_model/checks_night.png)

**Check c (bonus): Vienna's weather stations.** The model, trained on Zurich, is asked for
Vienna's seven GeoSphere stations; predictions are turned into the deviation from the mean of
the six stations below 300 m, as in the night station analysis, and compared with what those
stations measured on hot, calm, clear nights.

| Six low stations | r | Rank correlation | MAE | MAE of "predict zero" |
|---|---:|---:|---:|---:|
| Ridge, evening | 0.95 | 1.00 | 0.56 °C | 1.49 °C |
| Ridge, night | 0.72 | 0.71 | 1.00 °C | 1.44 °C |
| Random forest, night | 0.86 | 0.94 | 0.83 °C | 1.44 °C |
| Elevation only, night | 0.72 | 0.77 | 1.33 °C | 1.44 °C |

| Station | Observed, night | Predicted (ridge) |
|---|---:|---:|
| Innere Stadt | +2.95 °C | +2.84 °C |
| Donaufeld | +0.53 °C | +1.00 °C |
| Hohe Warte | +0.23 °C | +0.05 °C |
| Unterlaa | +0.45 °C | −1.01 °C |
| Stammersdorf | −1.18 °C | −2.25 °C |
| Mariabrunn | −3.29 °C | −0.61 °C |
| Jubiläumswarte (450 m, not in the reference) | +1.05 °C | −0.81 °C |

- The city centre is right in sign and size: about 3 °C warmer than the other low stations.
- **Mariabrunn is the big miss.** It is 3.3 °C cooler at night, the model says 0.6 °C. Cold air
  flowing out of the Wienerwald along the Wien valley is not something its layout features see.
- The Jubiläumswarte sits on a hill above the night-time inversion and is warmer than the
  valley stations; the model, which has never seen a station 250 m above its city, gets it
  wrong (8 of its 9 features lie outside the Zurich range).
- Six stations on open, grassed ground are no validation. The evening ranking is perfect and
  the night ranking is good, but with n = 6 a rank correlation of 0.71 is not
  distinguishable from chance at the usual 5 % level.

**Maps.** The predicted night anomaly for every 30 m cell of Zurich (main) and Vienna (bonus).
Zurich's box includes much forest, so most cells come out below the network mean, which is
set by stations that stand mostly in streets: 5th to 95th percentile −2.9 to +1.3 °C. In
Vienna the dense districts inside the Gürtel come out 2–3 °C warmer than the six low
stations, the Wienerwald and the fields 2–3 °C cooler.

![Zurich, night](results/air_model/map_zurich_night.png)

![Vienna, night (bonus)](results/air_model/map_vienna_night.png)

**What the model relies on at night:** sealed surface within 500 m, greenness (NDVI) within
150 m and 500 m, then forest within 500 m and sealed surface within 150 m, then height above
the network mean (higher places are slightly warmer at night: the inversion). In the evening
sealing and greenness near the station weigh most.

![Importance](results/air_model/importance.png)

**Feature-source check for Vienna.** The model is trained on OpenStreetMap buildings, roads
and car parks; in Vienna these come from the city's own map (the Flächenmehrzweckkarte),
because fetching all of Vienna from Overpass would be about eight times the Zurich download.
On two 5 km tiles the features were built both ways (`vienna_source_check.csv`), comparing
the cells at least 1 km inside each tile and fully mapped by the city:

| Within 150 m (median) | Centre, OSM | Centre, city map | Suburban north, OSM | Suburban north, city map |
|---|---:|---:|---:|---:|
| Building share | 0.27 | 0.46 | 0.18 | 0.19 |
| Sealed share (all built surfaces) | 0.96 | 0.97 | 0.59 | 0.62 |
| Building height (GHSL, mean over all ground) | 4.7 m | 7.9 m | 1.3 m | 1.3 m |

- In the dense centre the city map has far more building area than OSM (per-cell r 0.68):
  most likely because the block-edge buildings around courtyards are mapped in OSM as
  multipolygon relations, and the Overpass query fetches closed ways only. Where OSM has no building, WorldCover's
  built-up class fills in, so the **sealed share agrees** (r 0.99, +0.01).
- A first version of the model used building share and height. With the city map it put
  Vienna's centre **0.85 °C warmer** than with OSM (cell by cell 0.27 to 1.43 °C). Without
  those three features the Zurich cross-validation scores the same (night MAE 0.63 against
  0.62 °C, evening 0.76 against 0.77 °C), so the model now uses the sealed share instead.
  The two versions of the map now differ by **+0.03 °C on average** (spread 0.03 °C) in the
  centre and +0.04 °C in the suburban tile.

### Example scenarios

Chosen by rule in Zurich: the largest car park mapped in OSM inside the city box (1.7 ha,
west of Altstetten, 8.481° E 47.399° N) and the largest connected patch of cropland
(WorldCover, 68 ha, south-west edge of the box, 8.463° E 47.327° N). Change of the night-time
air temperature (02–04 h, hot, calm, clear nights), mean over the 30 m cells inside the
polygon, with the band:

| Scenario | Area | Change inside | Cells within 500 m around |
|---|---:|---:|---:|
| Car park → park with trees | 1.7 ha | **−0.7 °C** (−1.5 to +0.1) | −0.1 °C |
| Car park → lawn | 1.7 ha | **−0.7 °C** (−1.4 to +0.1) | −0.1 °C |
| 1 ha of that car park → pocket park with trees | 1.0 ha | **−0.4 °C** (−1.2 to +0.3) | −0.0 °C |
| Field → housing (rows of 20 m building, 10 m paving, 20 m lawn; 15 m high) | 68 ha | **+1.2 °C** (+0.4 to +2.0) | +0.2 °C |

- All bands except the field include zero or come close to it: a 2 ha change of cover moves
  the air at night by less than the model's error in another city.
- **Trees and lawn come out the same.** At night, tree cover near a station carries almost no
  weight once greenness is known. A likely reason: under a canopy the ground loses less heat
  by radiation at night, which offsets the shade of the day. This model cannot tell the two apart; the surface
  model, by day, can.
- Building 68 ha of fields warms the night air there by about 1.2 °C. That is a large polygon
  in open land, and the band excludes zero.

![Car park to tree park](results/air_model/scenarios/car_park_to_tree_park.png)

### The air scenario tool

The same GeoJSON as the surface scenario tool: polygons with a `cover` of `lawn`, `trees`,
`car_park`, `paved`, `building`, `housing` or `water`; `building` and `housing` take
`height_m` (default 15 m). `results/air_model/scenarios/examples.geojson` holds the four
examples above as a template.

```bash
# on GitHub Actions (needs an air-model run on the same branch, for the cache)
gh workflow run analysis.yml --ref my-branch -f step=air-scenario -f scenarios="scenarios/my_idea.geojson" -f city=zurich
gh run download --name results-air-scenario --dir results

# or locally, with the model and layers of the last air-model run
gh run download --name air-model-bundle --dir data/cache
.venv/bin/python -m uhi.air_scenario scenarios/my_idea.geojson --city zurich
```

Per scenario it writes the change per 30 m cell with its band (`*_cells.csv`, first line a
comment with the label), a summary (`*.json`) and a map (`*.png`). Every output carries the
label **"air, night, transferred from other cities"**. `--city vienna` works and is marked as
the bonus in the JSON. A city whose layers have not been built stops with a message saying how
to build them.

The band combines how much the five cross-validation models disagree about the change
(1.96 standard deviations) with the larger of the in-city and the cross-city error, 0.75 °C
at night. It is deliberately wide.

### Data and licences

All open, no account or key.

| Data | Used for | Licence |
|---|---|---|
| Zurich street-sensor network (Stadt Zürich UGZ, meteoblue sensors, 15 min, 2019–2026) | target, Zurich | CC0 1.0 (Open Data Stadt Zürich) |
| Winterthur city network (Stadt Winterthur, Fachstelle Umwelt, 10 min, 2023–2026) | target, Winterthur | opendata.swiss "open use" (commercial use allowed, no reference required) |
| MeteoSwiss Zürich/Fluntern and Aadorf/Tänikon, daily and hourly | choosing hot, calm, clear nights | CC BY 4.0, © MeteoSwiss |
| GeoSphere Austria, Vienna stations (via the night station analysis) | Vienna check | CC BY 4.0, © GeoSphere Austria |
| ESA WorldCover 2021, 10 m | trees, grass, crops, water, other built-up | CC BY 4.0, © ESA WorldCover project / contains modified Copernicus Sentinel data (2021) |
| OpenStreetMap (Overpass API) | buildings, roads, rail, car parks, squares in Zurich, Winterthur and the two Vienna check tiles | ODbL, © OpenStreetMap contributors |
| Flächenmehrzweckkarte (Stadt Wien) | buildings, roads, rail, paving in Vienna | CC BY 4.0, Datenquelle: Stadt Wien – data.wien.gv.at |
| GHSL GHS-BUILT-H R2023A, 100 m (EU JRC) | building height (in the source check) | CC BY 4.0, © European Union |
| Sentinel-2 L2A (Planetary Computer), summers 2022–2024 | NDVI | free and open, Copernicus Sentinel data terms (attribution) |
| Copernicus DEM GLO-30 (Planetary Computer) | elevation | free of charge for any use, with attribution: © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA |

The Zurich network is also part of **FAIRUrbTemp** (Amini et al. 2026, *Scientific Data*,
CC BY per the paper), a harmonised collection of urban street-sensor networks. We took the
original city release instead, because the Bern repository that hosts FAIRUrbTemp blocks
scripted downloads.

### Limits

- **Trained in one Swiss city.** About 90 sensors, mounted at about 3 m on lamp posts in
  streets, in a city of about 440,000 people between a lake and wooded hills. What it learned is how
  Zurich's streets differ from each other.
- **Vienna differs** in climate (drier, more continental), size (about 2 million people
  against 440,000),
  terrain (flat except the Wienerwald) and sensor siting (weather stations at 2 m on open
  grass, not lamp posts in streets). The Vienna check rests on six such stations; it shows the
  model is not absurd there, not that it is right.
- **The size of contrasts does not transfer reliably.** In Winterthur the night contrasts were
  overestimated twofold. Read the Vienna map for where it is warmer or cooler, less for by how
  much.
- **Only hot, calm, clear nights,** evening and the hours after 2 am. No daytime, and no felt
  temperature: humidity, wind and radiation (UTCI, mean radiant temperature) are not modelled.
- **Air mixes.** The same change of cover moves the air less, and over a wider area, than the
  surface: −0.7 °C for a 1.7 ha tree park at night, against −2.8 °C at the surface by day
  for a 5.9 ha car park in Vienna.
- **Differences between places, not changes over time.** The model has learned that green
  places are cooler at night than sealed ones; it assumes that a place made green becomes like
  them.
- **NDVI is a result of a layout, not an input.** A new cover gets the typical NDVI of that
  cover in the city today. A newly planted park is not that green for years.
- **Feature source.** Vienna's buildings, roads and paving come from the city map, the training
  data from OSM. The check above shows the features the model uses agree within 0.02; the
  building share does not, which is why it is not used.
- **The band is not a confidence interval.** It is the spread of five models plus the error in
  another city. It does not cover the assumptions above.

### Method

1. **Target** (`uhi.air_obs`): per station and night, the window mean of air temperature
   minus the network mean of the stations valid that night; nights with Tmax ≥ 30 °C at the
   MeteoSwiss station, wind ≤ 3 m/s in the window and at least 75 % of possible sunshine; the
   median over at least 10 such nights per station.
2. **Layout at 10 m** (`uhi.eu_layout`): WorldCover as the base; buildings, roads (buffered
   by class), rail, car parks and squares from OSM drawn over it in Zurich and Winterthur; in
   Vienna the built classes of the Flächenmehrzweckkarte (`vector_source="fmzk"`, from the
   surface model's rasters); Sentinel-2 summer NDVI; Copernicus DEM at 30 m.
3. **Features, 9,** read at the station's 30 m cell: NDVI, sealed share (building, road,
   rail, parking, paving, other built-up) and tree share within 150 m and 500 m; water within
   500 m; height relative to the terrain within 1 km; height above the mean of the network's
   stations. No coordinates and no absolute elevation.
4. **Models:** ridge regression (penalty chosen inside each fit) and a random forest
   (300 trees, at least 5 stations per leaf), one model per window. The random forest would
   have been used only if it beat ridge by more than 0.05 °C. The final model is fitted on all
   Zurich stations; the five fold models of the first block layout give the band's spread.
5. **Vienna:** predictions at the stations minus their mean over the six stations below
   300 m; the map is shifted the same way.

Run it with `gh workflow run analysis.yml -f step=air-model`, then
`gh run download --name results-air-model --dir results`. The first run downloaded about
0.7 GB of whole files (street sensors 0.28 GB, OSM about 0.25 GB, GHSL 68 MB, the surface
model's FMZK rasters 36 MB) plus windowed reads of WorldCover, Sentinel-2 and the DEM, and
took about an hour, most of it waiting for Overpass. With the cache a run takes about 12
minutes. Outputs in `results/air_model/`:

| File | Content |
|---|---|
| `stats.json` | target, CV, cross-city and Vienna scores per window, maps, source check, scenarios |
| `cv_scores.csv` | every model and test: R², MAE, r, slope |
| `station_predictions.csv` | per station: observed, held-out (Zurich) or transferred (Winterthur) predictions |
| `station_features.csv` | the model's features at every station, Vienna included |
| `vienna_check.csv` | the seven Vienna stations: observed and predicted deviation |
| `vienna_source_check.csv` | per tile and feature: OSM against the city map (quantiles, r, mean difference), and the predicted anomaly both ways |
| `importance.csv` | held-out permutation importance and ridge coefficients |
| `scenarios/` | maps of the four examples, their cells and summaries from the air-scenario step (`*_zurich_night_cells.csv`, `*.json`), and `examples.geojson` (one scenario per `name`) |
| `*.png` | the plots above |

### Adding data later

A new set of air measurements is a new source in `uhi.air_obs` (one loader and a
`register_source` call; the module docstring shows how). ECOSTRESS night-time pixels would
enter as pseudo-stations (one per pixel and overpass); a Vienna crowd-sourced dataset, such as
Netatmo stations, as another network. Everything after the loader is shared, and the model
retrains on the new stations without other changes.

## Other cities: the park comparison and the surface model in 19 cities

`python -m uhi.cities` repeats the two satellite parts for the nine Austrian state capitals
and ten cities elsewhere: Warsaw, Paris, Stockholm, Madrid, Hong Kong, Lagos, Cape Town,
Melbourne, New York and Buenos Aires. Each city is a square of 16 km around its centre.
Every model is then tested against what the satellite measured.

**Not repeated:** the three station parts (day, night, warming split) and the night air
model. They need several weather stations inside the city, a long homogenised record and
land-use maps of many years. Here only Vienna has those.

### Result

**Parks are cooler than sealed sites in every city where the comparison can be made.** In
the 15 cities with at least 13 parks away from water, the median park is 1.0 °C (Hong Kong,
Cape Town) to 6.3 °C (Paris) cooler. Innsbruck and Bregenz also come out cooler, but on two
and six parks. Eisenstadt and Lagos have too few parks in OpenStreetMap for an answer.

**A model fitted on a city predicts the parts of that city it has not seen to within 0.6 to
1.5 °C.** Its difference between parks and sealed sites is within 1 °C of the measured one in
15 of 17 cities.

**The Vienna model, used unchanged elsewhere, works in cities like Vienna and not in the
others.** It is within 0.9 to 1.5 °C in the Austrian lowland capitals, Warsaw, Stockholm and
Lagos. In Madrid, Cape Town, New York, Innsbruck and Buenos Aires it finds only a third to
a half of the contrast.

#### Parks against sealed sites

Surface temperature of each park minus the mean of the sealed sites in the same scene, as in
the multi-scene analysis. The median is over the parks away from water.

| City | Season | Scenes | Parks (away from water) | Sealed sites | Median difference | Small | Medium | Large |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vienna | Jun–Aug | 38 | 160 (131) | 11 | −3.5 °C | −3.3 | −4.6 | −6.8 |
| Graz | Jun–Aug | 18 | 31 (21) | 12 | −5.1 °C | −4.0 | −7.2 | |
| Linz | Jun–Aug | 26 | 32 (30) | 12 | −6.2 °C | −5.8 | −8.7 | |
| Salzburg | Jun–Aug | 16 | 25 (17) | 12 | −4.3 °C | −4.2 | −5.2 | −7.3 |
| Innsbruck | Jun–Aug | 37 | 11 (2) | 9 | −8.1 °C | −6.1 | −10.0 | |
| Klagenfurt | Jun–Aug | 50 | 19 (16) | 10 | −4.0 °C | −4.0 | −2.5 | |
| St. Pölten | Jun–Aug | 29 | 17 (13) | 10 | −4.4 °C | −3.4 | −4.8 | |
| Bregenz | Jun–Aug | 33 | 25 (6) | 8 | −6.9 °C | −6.9 | | |
| Eisenstadt | Jun–Aug | 48 | 2 (0) | 6 | no answer | | | |
| Warsaw | Jun–Aug | 13 | 122 (98) | 12 | −4.1 °C | −3.7 | −4.6 | |
| Paris | Jun–Aug | 16 | 169 (143) | 12 | −6.3 °C | −6.1 | −6.9 | |
| Stockholm | Jun–Aug | 29 | 51 (40) | 7 | −4.5 °C | −4.4 | −5.1 | |
| Madrid | Jun–Aug | 49 | 318 (303) | 10 | −4.2 °C | −4.3 | −4.2 | −3.8 |
| Hong Kong | Sep–Nov | 17 | 102 (69) | 9 | −1.0 °C | −1.0 | −1.1 | |
| Lagos | Dec–Feb | 10 | 1 (1) | 10 | no answer | | | |
| Cape Town | Dec–Feb | 35 | 39 (32) | 10 | −1.0 °C | −0.5 | −5.4 | |
| Melbourne | Dec–Feb | 22 | 273 (211) | 12 | −2.3 °C | −1.9 | −2.4 | −4.4 |
| New York | Jun–Aug | 35 | 111 (67) | 11 | −4.6 °C | −3.9 | −6.4 | |
| Buenos Aires | Dec–Feb | 23 | 127 (92) | 9 | −2.0 °C | −1.8 | −2.3 | |

Size classes as for Vienna: small 1–3 ha, medium 3–30 ha, large from 30 ha. An empty cell
means no park of that size away from water.

- **Greener parks are cooler everywhere.** In all 15 cities with at least 13 parks away
  from water, the difference follows NDVI: r from −0.49 (Linz) to −0.90 (Cape Town), 0.7 to
  1.9 °C per 0.1 NDVI. Bregenz, with six parks, shows no relation.
- **Larger parks are cooler in most cities, not in all.** In Madrid, Hong Kong and Buenos
  Aires size makes no difference (r between −0.03 and +0.08). In Madrid the large parks are
  slightly warmer than the small ones.
- **Lagos** has one mapped park of at least 1 ha in the box. It was 1.2 °C warmer than the
  sealed sites. One park is not a result.
- **Eisenstadt** has two parks, both within 100 m of water.

The numbers of one city: `results/cities/<city>/class_summary.csv` and `cooling_by_size.png`.

#### The surface model, tested against the measurement

One model per city, built like the Vienna model: surface temperature minus the city mean of
the same scene, median over the clear scenes, on 90 m cells.

| City | Scenes | Spread | Held-out R² | Held-out error | Parks | Parks r | Parks error | Parks − sealed, measured | Parks − sealed, predicted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vienna | 51 | 3.8 °C | 0.95 | 0.71 °C | 89 | 0.92 | 0.53 °C | −4.1 °C | −3.5 °C |
| Graz | 24 | 4.6 °C | 0.96 | 0.64 °C | 16 | 0.95 | 0.56 °C | −6.8 °C | −5.8 °C |
| Linz | 29 | 4.5 °C | 0.94 | 0.67 °C | 19 | 0.90 | 0.85 °C | −6.4 °C | −5.7 °C |
| Salzburg | 25 | 4.3 °C | 0.95 | 0.68 °C | 13 | 0.93 | 0.68 °C | −5.1 °C | −5.5 °C |
| Innsbruck | 37 | 4.9 °C | 0.89 | 1.17 °C | 8 | 0.91 | 0.56 °C | −8.2 °C | −7.7 °C |
| Klagenfurt | 59 | 4.1 °C | 0.96 | 0.59 °C | 9 | 0.96 | 0.63 °C | −2.6 °C | −3.2 °C |
| St. Pölten | 34 | 2.7 °C | 0.90 | 0.66 °C | 9 | 0.93 | 0.77 °C | −4.9 °C | −5.5 °C |
| Bregenz | 36 | 4.1 °C | 0.94 | 0.76 °C | 6 | 0.71 | 0.69 °C | −9.5 °C | −8.3 °C |
| Eisenstadt | 62 | 4.3 °C | 0.95 | 0.71 °C | 1 | | | | |
| Warsaw | 16 | 3.1 °C | 0.85 | 0.83 °C | 83 | 0.90 | 0.55 °C | −4.6 °C | −4.3 °C |
| Paris | 20 | 2.9 °C | 0.67 | 1.25 °C | 75 | 0.80 | 1.08 °C | −6.9 °C | −4.0 °C |
| Stockholm | 34 | 3.2 °C | 0.86 | 0.95 °C | 33 | 0.83 | 0.96 °C | −4.5 °C | −4.7 °C |
| Madrid | 55 | 3.0 °C | 0.81 | 0.93 °C | 200 | 0.91 | 0.74 °C | −3.9 °C | −3.5 °C |
| Hong Kong | 26 | 3.3 °C | 0.83 | 1.06 °C | 60 | 0.82 | 0.91 °C | −1.1 °C | −0.5 °C |
| Lagos | 17 | 2.8 °C | 0.91 | 0.66 °C | 0 | | | | |
| Cape Town | 39 | 4.6 °C | 0.76 | 1.51 °C | 22 | 0.90 | 0.93 °C | −1.1 °C | −0.9 °C |
| Melbourne | 38 | 1.8 °C | 0.63 | 0.82 °C | 176 | 0.89 | 0.55 °C | −2.5 °C | −1.9 °C |
| New York | 46 | 3.5 °C | 0.70 | 1.42 °C | 61 | 0.92 | 0.95 °C | −4.5 °C | −4.5 °C |
| Buenos Aires | 23 | 2.4 °C | 0.64 | 1.14 °C | 68 | 0.89 | 0.65 °C | −1.2 °C | −1.9 °C |

- **Scenes:** clear scenes in the composite. The park comparison above uses fewer, because
  it also needs every sealed site clear in the same scene.
- **Spread:** standard deviation of the measured map. An error has to be read against it:
  Melbourne's R² is low because the box holds little contrast, not because the error is large.
- **Held-out:** gradient boosting, cells in 2 km blocks the model was not trained on and at
  least 500 m from any training block.
- **Parks:** parks with at least three cells. Predicted by models that did not see them,
  against the measured value. The last two columns are the mean of the parks away from
  water minus the mean of the sealed sites, on the same composite.

The models are best in the Austrian cities (R² 0.89 to 0.96) and weaker in the large cities
elsewhere (0.63 to 0.86). Which parks are cooler than others is predicted well in every
city (r from 0.80, except Bregenz with six parks). **Paris is the miss:** parks measure
6.9 °C cooler than the sealed sites, the model says 4.0 °C. The likely reason is that the
land-cover map has one class for everything built: a rail yard and a street of old houses
look the same to the model. This was not tested.

![New York: measured, predicted for blocks not trained on, and the difference](results/cities/new_york/maps.png)

Every city has such a map: `results/cities/<city>/maps.png`.

#### The Vienna model in the other cities

The model fitted on Vienna's cells predicts the map of each other city. Both maps are
centred on their own mean. "City mean" is the error of predicting no contrast at all.

| City | r | Slope | Error, Vienna model | Error, city mean | Error, the city's own model |
|---|---:|---:|---:|---:|---:|
| Graz | 0.96 | 0.69 | 1.29 °C | 3.85 °C | 0.64 °C |
| Linz | 0.88 | 0.63 | 1.53 °C | 3.44 °C | 0.67 °C |
| Salzburg | 0.94 | 0.74 | 1.19 °C | 3.42 °C | 0.68 °C |
| Innsbruck | 0.64 | 0.46 | 2.83 °C | 3.84 °C | 1.17 °C |
| Klagenfurt | 0.95 | 0.69 | 1.21 °C | 3.21 °C | 0.59 °C |
| St. Pölten | 0.89 | 0.94 | 1.03 °C | 2.03 °C | 0.66 °C |
| Bregenz | 0.95 | 0.75 | 1.13 °C | 3.41 °C | 0.76 °C |
| Eisenstadt | 0.96 | 0.90 | 0.95 °C | 3.82 °C | 0.71 °C |
| Warsaw | 0.91 | 0.82 | 0.89 °C | 2.37 °C | 0.83 °C |
| Paris | 0.79 | 0.64 | 1.33 °C | 1.97 °C | 1.25 °C |
| Stockholm | 0.89 | 0.76 | 1.09 °C | 2.53 °C | 0.95 °C |
| Madrid | 0.60 | 0.33 | 1.89 °C | 2.28 °C | 0.93 °C |
| Hong Kong | 0.88 | 1.15 | 1.73 °C | 2.83 °C | 1.06 °C |
| Lagos | 0.86 | 0.65 | 1.13 °C | 2.10 °C | 0.66 °C |
| Cape Town | 0.69 | 0.38 | 2.60 °C | 3.88 °C | 1.51 °C |
| Melbourne | 0.68 | 0.67 | 1.11 °C | 1.31 °C | 0.82 °C |
| New York | 0.68 | 0.48 | 2.06 °C | 2.59 °C | 1.42 °C |
| Buenos Aires | 0.59 | 0.60 | 1.77 °C | 1.73 °C | 1.14 °C |

Slope is measured per predicted: below 1 means the Vienna model predicts larger contrasts
than the city has. That is the case everywhere except Hong Kong. The Vienna model beats
"city mean" in 17 of 18 cities and the city's own model in none. In Buenos Aires it is no
better than predicting no contrast.

**What this means for the scenario tool:** a model trained on Vienna can be used in a
Central European city of similar build with about twice the error. For a city in another
climate it has to be trained on that city.

#### Vienna, with this method and with the dedicated analysis

Vienna was run with the world-wide layers as well, to see what the simpler method costs.

| | Dedicated Vienna analysis | This method |
|---|---:|---:|
| Small parks | −3.1 °C | −3.3 °C |
| Medium parks | −3.9 °C | −4.6 °C |
| Large parks | −5.7 °C | −6.8 °C |
| r of the difference with NDVI | −0.66 | −0.66 |
| Cooler per 0.1 NDVI | 1.2 °C | 1.1 °C |
| Model, held-out R² | 0.96 | 0.95 |
| Model, held-out error | 0.67 °C | 0.71 °C |
| Parks, predicted against measured: r | 0.97 | 0.92 |

The two agree to within about 1 °C. They differ in the area (the whole city against a 16 km
box), the parks (95 chosen from the city's map against 160 from OpenStreetMap), the sealed
sites and the summers (2013–2026 against 2019–2026).

### Limits

- **A box is not a city.** 16 km covers a small capital with its fields and forest, but
  only the core of New York, Paris, Lagos or Buenos Aires. The "city mean" is the mean of
  the land in the box.
- **Parks and sealed sites come from OpenStreetMap** and are as complete as its mappers
  made them. `leisure=park` means different things in different countries. Lagos and
  Eisenstadt show the limit.
- **Stockholm: 60 % of the land in the box has no temperature** in the Landsat product
  (gaps of the emissivity map it is built on). 151 of 202 parks fall into them. The numbers
  are for the remaining 40 %.
- **Height is not corrected in the park comparison.** In Innsbruck and Bregenz the box
  holds mountain slopes; a park higher up is cooler for that reason alone.
- **No buildings.** The model knows the built-up share of a cell, not building footprints
  or heights, which were among the stronger features in Vienna.
- **Seasons differ.** Hong Kong is measured in autumn, Lagos in the dry season, because
  their hot season is too cloudy. Differences between cities are not differences of climate
  alone.
- **Surface temperature at about 10:30 local time**, as everywhere in this project: not
  air temperature, not the night.
- **Scenes:** between 16 (Warsaw) and 62 (Eisenstadt) clear scenes per city. Three files
  on the server could not be read and were left out (one each in Klagenfurt, Madrid, Lagos).

### Run it

```bash
.venv/bin/python -m uhi.cities --city graz          # one city
.venv/bin/python -m uhi.cities --city all --compare # all, and the table over them
gh workflow run analysis.yml -f step=cities         # the same on GitHub Actions
```

No account or key is needed. The first run of all cities downloads about 3 GB into
`data/cache/cities/` and takes a few hours; later runs read the cache and take about a
minute per city. A new city is one line in `CITIES` in `uhi/cities.py`: name, longitude,
latitude and the three months to use.

Data: Landsat 8/9 Collection 2 Level 2 (USGS, public domain), ESA WorldCover 2021 (CC BY
4.0), Copernicus DEM GLO-30 (free, with attribution), all read from the Microsoft Planetary
Computer; parks and sealed sites from OpenStreetMap (ODbL) through the Overpass API.

Outputs in `results/cities/`:

| File | Content |
|---|---|
| `summary.csv` | one row per city: the numbers of the tables above |
| `<city>/stats.json` | counts, the park comparison, the model scores and the park check |
| `<city>/scenes.csv` | every scene read and whether it was used |
| `<city>/scene_site.csv`, `site_summary.csv`, `class_summary.csv` | as in the multi-scene analysis |
| `<city>/parks_check.csv` | per park and sealed site: measured and predicted |
| `<city>/cooling_by_size.png`, `maps.png` | the park plot and the three maps |

## Prototype: one Landsat scene

`prototype/lst_parks_vs_sealed.py` is a proof of concept for the first part of the plan. It

1. finds a Landsat 8/9 scene for one day on the Microsoft Planetary Computer and reads surface
   temperature, red and near-infrared for Vienna,
2. loads park outlines and the 2022 land-use map from the Stadt Wien open data WFS,
3. computes mean surface temperature and NDVI for six parks and three sealed control areas,
4. writes a table and a map to `prototype/output/`.

No account or API key is needed. It needs Python 3.10+ and an internet connection, and takes
about a minute.

```bash
python3 -m venv .venv
.venv/bin/pip install -r prototype/requirements.txt
.venv/bin/python prototype/lst_parks_vs_sealed.py              # default scene: 2026-08-09
.venv/bin/python prototype/lst_parks_vs_sealed.py --date 2025-08-14
```

`--date` must be a day with a Landsat overpass that covers the whole city; the script stops
with a message otherwise.

### Result for 9 August 2026, 09:44 UTC (Landsat 8, cloud cover 0.01 %)

![Surface temperature and NDVI with the study sites](prototype/output/vienna_lst_ndvi.png)

| Site | Type | Area (ha) | Pixels | Mean LST (°C) | Mean NDVI | vs sealed mean (°C) |
|---|---|---:|---:|---:|---:|---:|
| Esterhazypark | park, small | 1.0 | 12 | 38.6 | 0.57 | −1.1 |
| Alois-Drasche-Park | park, small | 1.6 | 17 | 37.0 | 0.71 | −2.7 |
| Stadtpark | park, medium | 10.8 | 122 | 35.2 | 0.60 | −4.5 |
| Türkenschanzpark | park, medium | 15.3 | 173 | 33.0 | 0.73 | −6.7 |
| Augarten | park, medium | 32.0 | 333 | 35.5 | 0.63 | −4.2 |
| Prater | park, large | 373.5 | 3964 | 33.1 | 0.74 | −6.6 |
| Westbahn rail corridor | sealed, railway | 14.0 | 150 | 41.0 | 0.18 | +1.3 |
| Westgürtel (road) | sealed, road | 17.4 | 194 | 39.0 | 0.29 | −0.7 |
| Neubau dense housing | sealed, housing | 91.8 | 965 | 39.2 | 0.23 | −0.5 |

The three sealed areas average 39.7 °C. Parks are 1 to 7 °C cooler, and the two pocket parks
show the smallest difference. Across all pixels inside the city boundary, surface temperature
and NDVI correlate at r = −0.52.

Read this as a working pipeline, not as a finding:

- It is one scene on one morning. Surface temperature is not air temperature.
- Landsat's thermal sensor measures at 100 m and is resampled to 30 m, so a 1 ha park is about
  one real measurement mixed with its surroundings. The small difference for pocket parks may
  be the sensor, not the park.
- About 9 % of the Vienna window has no surface temperature in the Landsat product (white
  patches on the map), including part of the Prater.
- Park size is not the only thing that differs between these sites: tree cover, water and
  what surrounds them differ too.
- The Gürtel area is a 40 m buffer around a hand-drawn line, clipped to mapped street space;
  the other areas come straight from the city's layers.
