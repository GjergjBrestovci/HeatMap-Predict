# Heat in Vienna: parks, sealed ground and the growth of the city

*Project report · HeatMap-Predict · November 2026<br>Interactive map of the results: <https://gjergjbrestovci.github.io/HeatMap-Predict/>*

## 1. The question

A city is warmer than the land around it. Buildings, asphalt and paving take up the sun's
heat by day and give it back in the evening; plants and water cool by shade and by
evaporation. This is the urban heat island. It matters most in summer: during a heat wave,
a city that stays warm at night gives the people in it less relief. Vienna's summers are
now about 3 °C warmer than in the early 1980s, and the city decides every year where to
plant and where to build.

This project asks three things about Vienna, using open data only:

1. **Parks.** How much cooler are parks than sealed areas such as rail yards, main roads
   and dense housing, and does the size of a park matter?
2. **Warming.** How much of the warming since the 1980s is the regional climate, and how
   much comes from the city's own growth?
3. **Prediction.** Can a model say how the temperature of a place changes when its layout
   changes, for example when a car park becomes a park?

A fourth question came up on the way and shaped the rest: **which temperature?** A
satellite measures the temperature of the surface: roofs, asphalt, tree crowns. People feel
the air. Parts 2 and 3 below test how far one can be read as the other.

**The answers in short.** In late morning in summer, parks are 3 to 6 °C cooler at the
surface than sealed areas, more so when they are greener, larger or next to water. These
surface differences do not show up in the air at the weather stations by day. At night the
air does differ between stations, by up to 6 °C, in line with how built-up their
surroundings are. Almost all of the warming since 1981 is regional. A model reproduces the
surface temperature map to within about 0.7 °C. A second model, for the air at night, had
to be trained in Zurich: Vienna has no open air measurements inside its neighbourhoods.

## 2. The data

| Data | Source | Years used | Resolution | Licence |
|---|---|---|---|---|
| Surface temperature | Landsat 4/5, 7, 8/9, U.S. Geological Survey | summers 1984–2026 | 100 m (60–120 m before 2013) | public domain |
| Greenness (NDVI) | Sentinel-2 L2A, Copernicus | summers 2022–2026 | 10 m | open, with attribution |
| Air temperature at stations | GeoSphere Austria | 2013–2026 (10-minute); 1981–2026 (monthly) | 7 stations in Vienna, 5 rural | CC BY 4.0 |
| Air temperature, homogenised | HISTALP (Auer et al. 2007) | summers 1981–2025 | 4 stations | non-commercial research |
| Air temperature, grid | GeoSphere Austria, SPARTACUS | 1981–2026 | 1 km | CC BY 4.0 |
| Parks, land use, buildings, surfaces, trees | Stadt Wien, data.wien.gv.at | land use: 17 maps 1981–2024; the others current | vector maps | CC BY 4.0 |
| Built-up surface | GHSL, EU Joint Research Centre | 1975–2020 | 100 m | CC BY 4.0 |
| Air temperature in the streets of Zurich and Winterthur | Stadt Zürich; Stadt Winterthur | 2019–2026; 2023–2026 | 91 and 23 sensors | CC0 1.0; open use |
| Land cover, buildings and roads outside Vienna | ESA WorldCover; OpenStreetMap | 2021; current | 10 m; vector maps | CC BY 4.0; ODbL |

All of these are open and need no account or key. Two smaller sources are also used:
elevation from the Copernicus DEM (30 m, free with attribution) and MeteoSwiss weather data
for choosing the nights in Zurich (CC BY 4.0). The Landsat satellites pass over Vienna at about 09:40 UTC, late morning local time, and
only cloud-free summer scenes (June to August) are used. So every surface temperature in
this report is a late-morning value on a clear summer day.

## 3. Part 1: parks against sealed areas

**What was done.** The comparison uses every usable summer scene of Landsat 8 and 9 from
2013 to 2026: 59 overpasses. It covers 95 parks of at least 1 ha from the city's list of
public green spaces, and eleven sealed reference sites across the city: dense housing, rail
yards, industry, logistics, retail and a main road. Three of the sealed sites were picked
by hand, eight by a fixed rule from the city's land-use map. For each scene, the mean
surface temperature of each park is compared with the mean of the eleven sealed sites in
the same scene, so the weather of the day cancels out. A park's result is its median over
the scenes.

**Key number.** Parks away from water are cooler than the sealed sites by:

| Park size | Parks | Median difference | Middle half of the parks |
|---|---:|---:|---:|
| small (1–3 ha) | 43 | −3.1 °C | −3.7 to −2.2 °C |
| medium (3–30 ha) | 20 | −3.9 °C | −5.2 to −2.9 °C |
| large (≥ 30 ha) | 1 | −5.7 °C | Augarten only |

Every size class was cooler than the sealed sites in all 59 scenes. The 31 parks within
100 m of water (Danube, Alte Donau, Donaukanal, Wienfluss) are reported separately: their
median is −7.0 °C and hardly depends on size, because a thermal pixel at the bank is
partly water. Among the 64 parks away from water, greener parks are cooler: about 1.2 °C
per 0.1 NDVI (r = −0.66). Size and greenness together explain 55 % of the variation
between these parks.

![Surface temperature of parks against the sealed sites, by size class and by area](../results/multi_scene/cooling_by_size.png)

*Figure 1. Each mark is one park: its median difference to the sealed sites. Diamonds are parks within 100 m of water. The bars are the medians of the parks away from water. (The plot labels the small parks −3.0; the value is −3.05, given as −3.1 in the table.)*

**Limits.**

- **Surface, not air; late morning, not night.** What this means for the air is the subject
  of parts 2 and 3.
- **Small parks are blurred.** The satellite measures temperature in 100 m pixels. A 1 ha
  park is one measurement that also sees the streets around it, so −3.1 °C is a lower
  bound for small parks, and part of "larger is cooler" is the sensor. Parks under 1 ha
  were left out.
- **The reference is eleven sites.** With only the three hand-picked sites, the parks come
  out 0.3 °C cooler. About 9 % of the city never has a surface temperature in the Landsat
  product; 12 parks fall in these gaps and were dropped.

## 4. Part 2: surface against air, by day

**What was done.** Vienna has seven weather stations of GeoSphere Austria that record air
temperature at 2 m every ten minutes. For the 76 summer overpasses with a mostly clear
city, the air temperature at the minute of the overpass was set against the Landsat
surface temperature within 300 m of each station: 485 station–overpass pairs.

**Key number.** Between the six stations below 300 m altitude, a hotter surface does not
come with warmer air: **0.00 °C of air per °C of surface** (r = 0.01).

- The surface is much hotter than the air: by 9.8 °C in the median, from +3.0 °C at the
  forested Jubiläumswarte to +14.4 °C at Innere Stadt.
- The six low stations differ by 6.1 °C in their median surface temperature and by only
  about 1 °C in their median air temperature. Innere Stadt, the hottest surface, has the
  coolest air of the six.
- From day to day the two do move together at every station (r = 0.68 to 0.92). That is
  the weather: a hot day is hot at the surface and in the air. It is not a difference
  between places.

![Differences between stations: air against surface](../results/stations/between_places.png)

*Figure 2. Each dot is one station on one overpass, for the six stations below 300 m. Across: how much hotter its surface is than the group's. Up: how much warmer its air is. The fitted line is flat.*

**Limits.**

- **This does not show that parks fail to cool the air.** Weather stations stand on open,
  mostly grassed ground away from buildings, by design. None is in a street, on a rail yard
  or inside a small park, so the stations do not sample the contrast of part 1.
- **One time of day.** In late morning the air is well mixed. Differences in air temperature
  between city and green areas are largest in the evening and at night, which Landsat does
  not see.
- **The consequence** for the rest of the report: the park results and the surface model
  are statements about the ground, not about what a person feels.

## 5. Part 3: the air at night

**What was done.** The same stations, at the hours when air differences are expected to be
largest: the evening (20–22 h) and the night (02–04 h), in the summers 2013–2026. Only hot,
calm and clear nights count: a daily maximum of at least 30 °C, wind of at most 3 m/s and
at least 75 % of the possible sunshine, all at Hohe Warte. That leaves 141 evenings and
189 nights. A station's value is its air temperature minus the mean of the six stations
below 300 m, as the median over those nights. It is then compared with the share of green
land use and of built-up surface within 300 m of the station.

**Key number.** At night the six stations spread out to **6.2 °C** (5.4 °C in the evening).
Measured the same way at the daytime overpass, the spread was 0.6 °C.

- Innere Stadt is the warmest: +2.7 °C in the evening and +3.0 °C at night. By day it was
  the coolest (−0.3 °C).
- Mariabrunn, at the western edge of the city, is the coolest: −2.7 °C and −3.3 °C.
- Ten percentage points more green within 300 m go with about 0.7 to 0.8 °C cooler air
  (r = −0.83 in the evening, −0.72 at night); ten points more built-up surface go with
  about 0.5 °C warmer air (r = 0.73 and 0.68).

![Air deviation per station on hot, calm, clear nights](../results/night_stations/deviation_per_station.png)

*Figure 3. Air temperature of each station minus the mean of the six low stations: median (dot) and middle half of the nights (line), in the evening and at night. Grey diamonds: the same at the daytime overpass.*

**Limits.**

- **Six stations.** The link with green and built-up share is suggestive, not proven. Green
  share, built-up share, distance from the centre and the position relative to the hills
  move together, so the data cannot say which of them matters. Without Innere Stadt the
  night correlations fall to −0.53 (green) and 0.19 (built-up).
- **Mariabrunn is not explained by its surroundings** (41 % green, 35 % built-up). The likely
  cause, cold air flowing down from the Wienerwald, was not checked.
- **Only hot, calm, clear nights, and only open ground.** Over all summer nights the spread
  is smaller (3.2 and 4.2 °C). No station stands in a street or a courtyard.

## 6. Part 4: regional warming against city growth

**What was done.** For the air, the summer mean temperature of each year from 1981 to 2025
at Wien-Hohe Warte was compared with the mean of three towns 40–65 km away (Eisenstadt,
Retz, St. Pölten), in the homogenised HISTALP series. The trend of the towns is the
regional part; the trend of the difference is the extra warming of the city. Series that
are not homogenised (two stations in the city, five rural ones) and a 1 km temperature
grid serve as cross-checks. For the ground, the 17 editions of the city's land-use map
show which land changed from green to sealed, and 211 Landsat overpasses from 1984 to 2026
show how the surface temperature of that land changed against land that stayed as it was.

**Key number.** Of about 3.1 °C of summer warming, about 2.9 °C is regional.

| Summer air temperature, trend 1981–2025 | Change | 95 % interval |
|---|---:|---:|
| Wien-Hohe Warte | +3.1 °C | ± 0.9 °C |
| Regional: mean of Eisenstadt, Retz, St. Pölten | +2.9 °C | ± 0.9 °C |
| Urban extra: Hohe Warte minus the three towns | +0.18 °C | ± 0.11 °C |

- The cross-checks give an urban extra between −0.08 and +0.19 °C. The city is warmer than
  its surroundings, but it already was in the 1980s: Innere Stadt is about 1.4 °C above the
  rural stations in the daily mean, then as now.
- 1,569 ha, 3.8 % of the city, changed from green to sealed between 1981 and 2024. At the
  surface this land became 0.5 °C warmer than land that stayed farmland, and 1.9 °C warmer
  than all land that stayed green. The farmland figure is the fairer one: most of the
  converted land was farmland, and in July, when much of the grain is ripe or cut, fields
  are almost as hot in late morning as sealed land.
- The surface contrast between land that stayed sealed and land that stayed green has not
  measurably grown: +0.03 °C per decade once the changing overpass time is accounted for.

![Summer air temperature at Wien-Hohe Warte and in three towns, and the difference](../results/warming_split/air_trends.png)

*Figure 4. Top: summer mean air temperature at Wien-Hohe Warte and in the three towns, with trend lines. Bottom: the difference between them (black) hardly changes; the thin lines are the cross-checks that are not homogenised.*

**Limits.**

- **The references are small towns, not open country,** so the urban extra is "Vienna
  against small towns" and probably a lower bound. It also depends on the town: −0.02 °C
  per decade against Eisenstadt, +0.07 against Retz and St. Pölten.
- **Two stations in the city,** neither in a newly built quarter. They say that the existing
  city did not warm faster than its surroundings. They cannot say what happened to the air
  inside the 1,569 ha that were built over.
- **Old maps and old satellites.** The land-use codes before 2007 had to be translated, the
  three generations of Landsat measure at 120 m, 60 m and 100 m, and a quarter of the
  converted land has no surface temperature in the Landsat product.

## 7. Part 5: two models and their scenarios

**The surface model.** For every 90 m cell of the city it predicts the late-morning
summer surface temperature relative to the city mean (the median of 55 clear scenes,
2019–2026). It sees only what is built and planted in the cell and within 150 m and 500 m
of it: the shares of building, road, paving, rail, grass, forest, field and water, building
height, greenness, tree crowns, elevation and distance to water. It is not told where a
cell lies. To test it, the city was cut into 2 km blocks and each block was predicted by a
model trained on other blocks.

- **Key number: places the model has not seen are predicted to within 0.67 °C** (mean
  error; R² 0.96). Most of the map lies between −7.5 °C (forest, water) and +5.6 °C
  (dense city, industry).
- For 60 parks of part 1, prediction and measurement agree closely (r = 0.97, mean error
  0.43 °C).
- On the 148 cells really built over between 2014 and 2022 the average is right (observed
  +0.59 °C, predicted +0.46 to +0.90 °C), but cell by cell the link is weak (r = 0.13 to 0.36).
- It relies on greenness by far the most, then on forest and water nearby, then on
  buildings and their height.

![Observed and predicted surface temperature, and the difference](../results/model/maps.png)

*Figure 5. Left: measured surface temperature relative to the city mean. Middle: the prediction, each block by a model that was not trained on it. Right: prediction minus measurement. White: no temperature in the Landsat product.*

**The air model.** Vienna has no open air measurements inside its neighbourhoods, so this
model is trained in Zurich, where the city runs 91 street sensors. It predicts how much
warmer or cooler the air at a place is than the network mean on hot, calm, clear nights,
from nine numbers: greenness, sealed share and tree share within 150 m and 500 m, water
within 500 m, and height relative to the surroundings and to the network.

- **Key number: in Zurich, sensors the model has not seen are predicted to within 0.63 °C
  at night** (R² 0.65). Predicting no difference gives 1.07 °C, elevation alone 1.00 °C.
- In a second city, Winterthur (23 sensors), it ranks the places well in the evening
  (r = 0.82) but only moderately at night (r = 0.47), with contrasts twice as large as measured.
- In Vienna it puts the six low weather stations in nearly the right order at night
  (r = 0.72): Innere Stadt +2.8 °C predicted against +3.0 °C measured, but Mariabrunn
  −0.6 °C against −3.3 °C. With six stations this is a check, not a validation.

**Scenarios.** Both models can be asked what happens when the layout of a place changes.
The examples were chosen by rule: the largest car park and the largest field. The table
gives the mean change inside the changed area, with the band in brackets.

| Scenario | Surface by day (Vienna) | Air at night (Zurich) |
|---|---:|---:|
| Car park → park with trees | −2.8 °C (−3.8 to −1.9) | −0.7 °C (−1.5 to +0.1) |
| Car park → lawn | −1.6 °C (−2.4 to −0.8) | −0.7 °C (−1.4 to +0.1) |
| 1 ha of the car park → pocket park with trees | −0.7 °C (−1.5 to +0.1) | −0.4 °C (−1.2 to +0.3) |
| Field → built over | −0.4 °C (−1.3 to +0.4) | +1.2 °C (+0.4 to +2.0) |

The car park is 5.9 ha in Vienna and 1.7 ha in Zurich, the field 205 ha and 68 ha. The tree
park at the surface agrees with part 1 (medium parks: −3.9 °C). The pocket park shows the
blur of the 100 m sensor: the same change on 1 ha moves the measurement by a quarter as
much. In the night air, every band except the field's includes zero, and trees and lawn
come out the same. "Built over" is the mix found on land that Vienna built over since 2014
for the surface, and rows of housing 15 m high for the air.

**Limits.**

- **Differences between places, not changes over time.** Both models have learned that
  green places are cooler than sealed ones, and assume that a place made green becomes like
  them. A newly planted park is not that green for years.
- **Building on fields.** The surface model predicts no clear change; the land that was
  really built over warmed by +0.6 °C, just outside the band. Here the tool is right that
  the change is small and cannot be trusted on its sign.
- **The air model comes from one Swiss city.** The size of its contrasts did not carry over
  to Winterthur at night. Its map of Vienna shows where the night air is likely warmer or
  cooler, less by how much.
- **The bands are not confidence intervals.** They combine the spread of five models with
  the error on places not seen (0.67 °C at the surface, 0.75 °C for the air). They do not
  cover the assumptions above.

## 8. What it adds up to

**What holds.**

- At the surface, in late morning in summer, Vienna's parks are 3 to 6 °C cooler than its
  sealed areas, in every one of 59 scenes. Greener parks are cooler, and water cools most.
- The surface temperature of a place follows from what is built and planted there: a model
  predicts it for parts of the city it has not seen to within about 0.7 °C.
- At night the air differs between Vienna's weather stations by up to 6 °C, and the centre
  is about 3 °C warmer than the mean of the six.
- Vienna's summer warming since 1981 is almost all regional: 2.9 of 3.1 °C.

**What does not hold, or is not shown.**

- A surface difference is not an air difference. By day the stations show no link at all.
  "This car park becomes 2.8 °C cooler as a park" is a statement about the ground.
- That built-up surroundings make the night air warmer fits the data, but rests on six
  stations on open ground.
- That the city's growth left the air unchanged is not shown: neither of the two city
  stations stands in a newly built quarter, and the references are small towns.
- The night-air scenarios come from a model trained in Zurich. For most of them the band
  includes zero.
- Parks under 1 ha are too small for the satellite; nothing is said about them.

**What would come next.**

- **Night data for Vienna.** Air measurements inside the neighbourhoods, from street sensors
  as in Zurich or from private weather stations, and night-time thermal images from
  ECOSTRESS, which need a free NASA account. The air model is built so that it can be
  retrained when such data are added.
- **Felt heat.** What a person feels depends on humidity, wind and radiation as well as air
  temperature. None of these is modelled here.

## 9. Map, code and references

- **Interactive map** of all results, with the parks, stations, both models and the
  scenarios: <https://gjergjbrestovci.github.io/HeatMap-Predict/>
- **Code, result tables, methods in full and every number in this report:**
  <https://github.com/GjergjBrestovci/HeatMap-Predict>. The list of data sources with
  download routes is in `docs/datasets.md` there.

**References and data sources.**

- Auer I. et al. (2007): HISTALP – historical instrumental climatological surface time
  series of the Greater Alpine Region. *International Journal of Climatology* 27, 17–46.
  Data: <https://www.zamg.ac.at/histalp/>.
- Landsat Collection 2 Level-2, courtesy of the U.S. Geological Survey, read through the
  Microsoft Planetary Computer. Contains modified Copernicus Sentinel data 2022–2026.
- GeoSphere Austria, Data Hub (station data klima-v2, SPARTACUS), CC BY 4.0:
  <https://data.hub.geosphere.at/>.
- Datenquelle: Stadt Wien – <https://data.wien.gv.at> (Öffentlich zugängliche Grünflächen,
  Realnutzungskartierung, Flächenmehrzweckkarte, Baumkataster), CC BY 4.0.
- GHSL built-up surface, © European Union (Joint Research Centre), CC BY 4.0. Copernicus
  DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided
  under COPERNICUS by the European Union and ESA.
- Stadt Zürich, Umwelt- und Gesundheitsschutz: street-sensor network, CC0 1.0. Stadt
  Winterthur, Fachstelle Umwelt: city network, open use. © MeteoSwiss, CC BY 4.0.
- © ESA WorldCover project 2021 / contains modified Copernicus Sentinel data (2021),
  CC BY 4.0. © OpenStreetMap contributors, ODbL.

**Changed on 2 December 2026.** The surface model was fitted again after a fault in its
input was found: where a share within 150 m or 500 m was zero, a Fourier transform left
numerical dust instead of zero, and a fifth of the model's splits rested on that dust. The
means are now exact sums. The earlier numbers were the fitted model's own; they moved a
little: error on places not seen 0.67 → 0.67 °C, car park to tree park −2.7 → −2.8 °C, to
lawn −1.6 → −1.6 °C, field built over −0.3 → −0.4 °C, conversions predicted +0.51 to +0.96 →
+0.46 to +0.90 °C. The air model changed by less than 0.00001 °C and was left as it was.
