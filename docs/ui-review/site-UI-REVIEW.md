# Results map (site/) — UI Review

**Audited:** 2026-11-30
**Baseline:** abstract 6-pillar standards (no UI-SPEC.md), plus the five focus points of the rework
**Screenshots:** captured with headless Chromium against `http://127.0.0.1:8765/index.html` — desktop 1280x800 and phone 375x667, light and dark; landscape 667x375; Chromium's deuteranopia and protanopia simulation. They are in the session scratchpad (`...\scratchpad\ui-audit\`), not in the repository.

Classification: **BLOCKER** breaks a task for some readers; **WARNING** degrades quality.

---

## Pillar Scores

| Pillar | Score | Key Finding |
|--------|-------|-------------|
| 1. Copywriting | 3/4 | Plain and honest, but the scale title is wrong in Zurich and one sentence about colour outside the cities is not true |
| 2. Visuals | 3/4 | Strong map-first hierarchy; the picked-range edge turns into heavy black stairs when zoomed in, tick labels collide on narrow cards |
| 3. Color | 3/4 | Blue-to-red scale holds under red-green simulation; parks and sealed sites both turn grey, focus ring disappears on the dark ends of the bar |
| 4. Typography | 3/4 | Readable at 16 px, but 8 font sizes and 3 weights with steps of 1 px |
| 5. Spacing | 2/4 | The parks table is wider than the panel (value column cut off on desktop, whole page widens on a phone); no spacing scale |
| 6. Experience Design | 2/4 | 233 tab stops before the colour scale, a 57 px popup in landscape, range picking that does nothing to station dots |

**Overall: 16/24**

---

## Top Priority Fixes

1. **BLOCKER — the tables overflow** (`site/style.css:134`, `:48`). Measured: the parks table is 439 px wide in a 399 px panel at 1280x800, so the `ha` and `°C` columns are cut off; on a 375 px phone the grid column grows to 471 px and the map, the scale card and the sheet all become wider than the screen. Fix: add `min-width: 0` to `.panel` (`style.css:48`), `overflow-x: hidden` to `.panel-scroll`, and let the second column wrap: `.panel td:nth-child(2) { white-space: normal; }`. On a phone, drop the "Kind" column or put it under the name.
2. **BLOCKER (keyboard) — 233 tab stops lie between the panel and the colour scale** (`site/index.html:249-262`). Leaflet makes every one of the 235 interactive shapes focusable; `#map-legend` comes after `#map` in the document. Fix: move the `<section id="map-legend">` before `<div id="map">` inside `<main>` (it is absolutely positioned, the look does not change), and add two skip links at the top of `<body>`: "Skip to the map" and "Skip to the colour scale".
3. **BLOCKER (landscape phone) — popups are 57 px high** (`site/style.css:223`). The phone rule `max-height: calc(58dvh - 160px)` still applies at 667x375 and gives 57.5 px for 320 px of content. Fix: in the landscape block (`style.css:228-235`) add `.leaflet-popup-content, .app.sheet-open .leaflet-popup-content { max-height: calc(100dvh - 150px); }` and `.app.sheet-open .map-legend .readout { display: block; }`.
4. **WARNING — "Only +1 to +2 °C is in colour." is false for the dots** (`site/app.js:214-219`, `:559-566`). With "No layer" the scale is that of the stations; picking a range changes nothing on the map, and on the air layer all sensor and station dots outside the range stay coloured. Fix: in `setWindow` set `fillColor` to `PAPER` (or `fillOpacity: 0.15`) for a marker whose value is outside `state.band`, and call `setWindow(state.window)` from `pickBand`.
5. **WARNING — parks and sealed sites are told apart mainly by hue** (`site/app.js:430-436`, `site/style.css:97`). Under deuteranopia a mid-green park and a sealed site are the same grey; only the thin casing differs. Fix: give sealed sites a dashed outline (`dashArray: '3 3'`, `weight: 1.2`) or a hatch pattern, and draw the same in `.swatch-sealed`.
6. **WARNING — the scale title names the wrong reference in Zurich** (`site/app.js:26`). It reads "Night air, model: °C against the station mean" while the readout correctly says "against the sensor network mean". Fix: title per file, chosen by the city in view, or neutral: "Night air, model: °C against the local mean". The map's `aria-label` (`index.html:249`) also stays "Map of Vienna" in Zurich.
7. **WARNING — focus ring on the range buttons** (`site/style.css:165`). A 2 px `#1c5cab` ring on the dark blue end (`#0d366b`) is about 2:1; in dark mode `#86b6ef` on the pale middle is weaker still. Same on a pressed segment (`style.css:109`): 2.9:1 light, 1.9:1 dark. Fix: use the two-tone ring already used for the pressed range: `box-shadow: inset 0 0 0 2px var(--ink), inset 0 0 0 4px var(--surface)` on `:focus-visible::after`; for `.segmented button[aria-pressed="true"]:focus-visible` use `outline-color: var(--surface)`.

---

## The five focus points, plainly

**1. Colour-blind readers.** Mostly met. Verified in simulation: the blue-to-red scale stays two-sided (blue against olive), "cooler"/"warmer" name the ends, parks keep their light casing on red, station dots carry their number, the picked range has a dark edge and the rest turns pale, scenario outlines are dashed. Where it falls short: parks against sealed sites (fix 5); the 116 street-sensor dots carry their value by colour only on the map (tooltip, popup and table are the way out — acceptable, but say so in the key at `index.html:92-94`); a white dot means both "surface layer, no colour here" and "no value" (`app.js:488`, `:564`); the pale colours near zero look like the paled land outside the city (only the 1.4 px city line separates them).

**2. The scale card.** Simple and readable: one title, one bar, five numbers, two words. The mark under the pointer works and is easy to see. Short-falls: (a) nothing shows that the bar can be picked — the eight buttons are invisible until hovered, and a finger has no hover; the only hint is a sentence in the panel (`index.html:41-42`), which on a phone sits in the sheet. Add 1 px dividers between the ranges and a line in the card: "Tap a range to show only that." (b) The card grows from 80 to 102 px whenever a value is read and shrinks again (`style.css:176-177`); it flickers over the map. Reserve the line: `min-height: 1.35em` instead of `:empty { display: none }`. (c) Tick labels: at 301 px "warmer" touches "+8" (0 px gap), at 280 px (landscape) "−8cooler" and "warmer+8" overlap; gaps are uneven on desktop too (6 px left, 2 px right) (`app.js:200-203`, `style.css:171-175`). (d) "Show all" is 48x24 px. (e) After "Show all" the readout is emptied and hidden, so a screen reader hears nothing (`app.js:183`).

**3. Phone.** Layout holds at 375x667: map 387 px, sheet 280 px, the first view shows title, city switch and layer choice. 44 px holds for zoom buttons, segments, layer buttons, checkboxes, summaries, sheet toggle. It does not hold for: range buttons 35x36 px (28 px wide on the ten-range scale), "Show all" 48x24, table name buttons 24 px high in 35 px rows, popup close 24x24, inline links 19 px (`style.css:43`, `:159`). The sticky layer block is 114 px of a 235 px sheet (49 %), and it only sticks inside the "Map layer" section — at "Example scenarios" it has scrolled away, so the comment at `style.css:216` is only half true. Popups: 251 px high between the card (bottom 115 px) and the sheet — fits, but the two-line credits (z-index above popups) cover the last 16 px and the tip. With the sheet open the map is 200 px high and a popup is 120 px starting at 155: 45 px visible. Landscape: fix 3. Tables: fix 1.

**4. Only the two cities coloured.** Met for the layers: both air overlays end at the limits, the land outside is paled, the city line is drawn. Two exceptions: the Zurich field scenario (stated on the page) and the 23 Winterthur sensor dots, which are coloured on the air layer outside any city. So "Its cells are the only colour the map shows outside a city" (`index.html:106-107`) is not true. Either draw Winterthur's dots white with a ring, or change the sentence.

**5. Keyboard and screen reader.** Good base: real radios, `aria-pressed` groups, labelled landmarks, `th scope`, buttons in the tables, focus returned after "Show all", shapes on the map take focus, show their tooltip and open on Enter. Short-falls: fix 2 (order and skip links); fix 7 (focus visibility); tables have no `<caption>` or `aria-labelledby` (`app.js:408`), headers "ha" and "°C" are bare; activating a table name moves the map but neither focus nor a live region says so (`app.js:420-426`) — the popup has no role; `role="application"` on `#map` (`index.html:249`) takes a screen reader out of browse mode for a region whose 233 children have no accessible name (only `aria-describedby`) — use `role="region"`; the live readout is rewritten on every pointer move (`app.js:855`) and is hidden with `display: none` when the sheet is open (`style.css:219`); the sheet toggle changes its text and `aria-expanded` together ("Show the map, expanded") and has no `aria-controls` (`index.html:15`, `app.js:747`); on a phone the map is first on screen but last in focus order; a layer value itself cannot be read without a pointer (tables cover parks, stations and sensors only).

---

## Detailed Findings

### Pillar 1: Copywriting (3/4)

- WARNING `app.js:26` — scale title says "station mean" in Zurich (fix 6).
- WARNING `index.html:106-107` — "the only colour the map shows outside a city" is false (Winterthur dots).
- WARNING `app.js:18-22` against `:30-31` and `index.html:45` — "city average" in the title, "city mean" in the readout and text. One term.
- WARNING `app.js:283` — "+2.7 °C against the city mean". "Against" for a comparison is unusual English and leaves the meaning to the sign. Write "2.7 °C warmer than the city average" / "cooler than": words instead of sign and colour.
- WARNING `index.html:16`, `app.js:747` — "Show more" does not say more of what. Use "Layers and results" / "Back to the map".
- WARNING `index.html:47`, `:90`, `app.js:42` — "09:40 UTC" for readers in Vienna; say "about 11:40 local time".
- WARNING jargon without a gloss for students and city readers: "fold models" (`index.html:117`), "held-out", "R²", "r = 0.72", "NDVI", "overpass", "band" (cards: "5.9 ha · band −3.4 to −2.0 · around it −0.1 °C", `app.js:598`).
- WARNING "Limits" means city limits (`index.html:41`) and limitations (`:48`, `:199`). Use "city boundary" or "Caveats".
- WARNING three words for a missing value: "no value" (`app.js:71`), "n/a" (`:576`), "not in the group" (`:494`).
- WARNING `app.js:873` — the error tells a reader to run `python -m http.server`. Say first: "The map could not be loaded. Reload the page."; keep the hint for developers after it.
- Good: "What it is / Limits" per layer, the limits section, no generic button labels.

### Pillar 2: Visuals (3/4)

- WARNING `app.js:302-307` — the dark edge is one raster cell wide. Fine in the overview; from zoom 13 it becomes 90 m thick black stairs and single cells turn fully black, so they lose the colour they were picked for. Draw the edge as a vector outline, or only on the outer half of the cell (scale the canvas x3 before drawing).
- WARNING `style.css:171-175` — tick collisions (see point 2c).
- WARNING `style.css:176-177` — card height jumps 80/102 px.
- WARNING `style.css:159-162` — pickable ranges have no visible affordance.
- WARNING `style.css:220` — on a phone the credits wrap to two lines (34 px) and lie over popups; in landscape they collide with the scale bar ("10 km").
- WARNING `style.css:163` — in dark mode the unpicked part of the bar is dimmed to dark while the map dims to pale grey: two opposite meanings of "not picked".
- Good: map is the clear focal point, panel hierarchy reads, station labels shrink to the value when zoomed out.

### Pillar 3: Color (3/4)

- WARNING `app.js:430-436`, `style.css:97` — parks against sealed sites (fix 5).
- WARNING `style.css:165`, `:109`, `:45` — focus ring contrast (fix 7). Hover ring (`:162`) is ink only and vanishes on the dark ends in light mode.
- WARNING `app.js:488`, `:564` — white dot has two meanings.
- WARNING `app.js:8-10`, `style.css:188-196` — `INK`, `PAPER`, `SCENARIO` and the popup colours are hard-coded copies of the CSS variables; they will drift. Read them once with `getComputedStyle`, or note in both places that the map is always light.
- WARNING `style.css:7`, `:26` — `--muted` is defined and never used.
- Verified: text contrast passes in both schemes (`--ink-2` on `--plane` about 7:1); accent is used for links, focus and form controls only.

### Pillar 4: Typography (3/4)

- WARNING eight sizes: 12, 13, 14, 15, 16, 17, 19, 20 px (`style.css:57-62`, `:82-85`, `:126-127`, `:152`, `:187`, `:212`). Collapse to four: 12, 14, 16, 20.
- WARNING three weights: 400, 600, and 700 from the browser default on `h1`-`h3` and `strong`. Set headings to 600.
- WARNING `style.css:59`, `:62` — `h3` (15 px bold) looks heavier than `h2` (13 px capitals).
- Good: 16 px body, tabular numbers, a real minus sign everywhere.

### Pillar 5: Spacing (2/4)

- BLOCKER `style.css:134`, `:48` — table overflow (fix 1).
- WARNING no scale: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 24, 28 px all occur (`8px 10px 9px` at `:149`, `9px 0` at `:132`, `11px 14px` at `:184`, `7px` at `:140`). Use 4, 8, 12, 16, 24.
- WARNING `style.css:217` — sticky block takes 49 % of the sheet. Make the sticky form one row of four (label only, hide `small`), about 50 px.
- WARNING touch targets below 44 px (see point 3): `style.css:43`, `:154`, `:159`.
- WARNING `app.js:767` — popups are kept clear of the card by a fixed 118 px; the card is 115 px with a readout on a phone. 3 px of margin; compute it from `offsetHeight` as `underLegend()` already does.

### Pillar 6: Experience Design (2/4)

- BLOCKER `index.html:249-262` — tab order (fix 2).
- BLOCKER `style.css:223` — landscape popup (fix 3). Also `.sheet-open` survives a rotation with no toggle to undo it.
- WARNING `app.js:214-219` — range picking and the dots (fix 4).
- WARNING `style.css:224`, `:203` — popup with the sheet open is 45 px visible. Close the popup when the sheet opens, or keep the sheet at 42 % while a popup is open.
- WARNING no loading state: until `meta.json` and four GeoJSON files arrive the map is a grey box and the cards and tables are empty (`app.js:868-870`). Put "Loading the map …" in `#load-error`'s place; add `role="alert"` to `#load-error` (`index.html:263`) and a `<noscript>` line.
- WARNING `app.js:706` — a scenario that fails to load offers no retry.
- WARNING `app.js:848-858` — over a park or a sensor the readout and the mark keep the last layer value (those shapes stop the event), so the card can show a number for another place.
- WARNING `app.js:831` — "Zurich" switches the layer to night air without saying so, and "Vienna" does not switch back.
- WARNING `app.js:420-426` — table to map gives no feedback to a screen reader, and on a phone the focused button ends up outside the visible sheet.
- Good: state in the address, reduced-motion respected, scenario "Loading the cells …", one scale on the map at a time, no console errors.

Registry audit: not applicable (no `components.json`).

---

## Not verified

- No real screen reader was run (NVDA, VoiceOver, TalkBack); the announcements above are read from the markup.
- No real phone: touch was emulated in Chromium only. Safari on iOS (`dvh`, safe areas, sticky inside a scrolling sheet) and Firefox were not tested.
- Colour-blind views are Chromium's simulation, judged by eye; the ΔE numbers in the session log were not recomputed. The focus-ring ratios are computed from the hex values.
- The ten-range scale (scenario "Change" for night air) was derived from the code, not captured.
- 200 % zoom and text-only enlargement were not tested.

## Files Audited

- `site/index.html`, `site/style.css`, `site/app.js`
- `site/data/meta.json`, `stations.geojson`, `sensors.geojson`, raster PNG sizes
- `docs/sessions/e6c3efc9-7778-429a-9eec-414da7731ff2.md`

---

## After the audit

Added by the session that ordered this audit. The scores above describe the page as it was audited; they were not
taken again. Each line below was checked in a browser at 1280x800 and 375x667 unless it says otherwise.

**Changed**

| Finding | What was done |
|---|---|
| Fix 1, tables overflow | `.panel` has `min-width: 0`, the grid columns are `minmax(0, 1fr)`, cells wrap. Tables measure 352 px in a 352 px panel and 328 px on the phone; no horizontal scroll. |
| Fix 2, tab order | The colour scale stands before the map in the document; two skip links lead to the scale and to the tables. |
| Fix 3, landscape popup | The landscape block sets its own `max-height`: 185 px at 667x375 (was 57 px). The sheet-open rules are undone there. |
| Fix 4, range and dots | A picked range also takes the colour off station and sensor dots outside it. |
| Fix 5, parks against sealed sites | Sealed sites have a dashed outline, on the map and in the key. |
| Fix 6, wording in Zurich | The title reads "sensor mean" in Zurich and "station mean" in Vienna; the map's label names the city shown. |
| Fix 7, focus rings | The ring of a range button runs around the whole button, on the card; on a pressed segment it is drawn in the surface colour. |
| Scale card | Fine lines cut the bar into its ranges; one line of text is always there ("Pick a place or a range."), so the card keeps its height; three numbers instead of five, the words between them. |
| Readout | Words instead of a sign: "2.8 °C warmer than the city average". One term, "city average". Read out to screen readers on a click, not while the pointer moves. |
| Phone targets | Range buttons 35x44, table names 44 high, popup close 44x44. |
| Sticky layer block | Removed: it stuck only inside its own section and took half the sheet. |
| Popup with the sheet open | Opening a popup takes the sheet back down. Popups keep clear of the scale card (from its measured height) and of the credits. |
| "Only the cities are coloured" | The text now names the two exceptions: the cells of the field scenario and the sensor dots of Winterthur. |
| Edge of a picked range | Lies on the cells around the range, so a single cell keeps its colour. In the navy of everything picked (`#0d366b`, the coolest colour of the scale), on request. |
| Smaller points | "More layers and results" / "Back to the map"; local time beside UTC; "no value" as the one word for a missing value, with a dashed rim on the dot; "Loading the map …", a `noscript` line, a plainer error text; a note that Zurich switches the layer; the unused `--muted` is gone; text sizes are 12, 13, 14, 16 and 20 px. |

**Not changed**

- Terms such as "held-out", "R²", "NDVI", "band" have no gloss.
- Spacing is closer to a 4 px scale, not on it everywhere.
- The edge of a picked range is still a raster edge: stairs from zoom 13.
- The width of a range button on a phone is 35 px (eight ranges in 281 px).
- Not tested here either: a real screen reader, a real phone, Safari and Firefox, 200 % zoom.

---

## Second pass, 2 December 2026

With the place search and the German page. Every finding above was checked again on `main` after #13, in headless
Chromium at 1280x800, 800x700, 375x667 (touch) and 667x375 (touch), in both languages. Measured means measured in
that browser, not on a phone.

**Already fixed by #13, measured again**

| Finding | Measured on `main` |
|---|---|
| Fix 1, tables overflow | tables 367 px in a 367 px panel (desktop), 343 in 343 (phone), 247 in 247 (landscape); no horizontal scroll of the page |
| Fix 2, tab order | the scale stands before the map in the document; 32 Tab stops from the top to the first range without a skip link, 2 with it (was 233) |
| Fix 3, landscape popup | 185 px high at 667x375 (was 57) |
| Fix 4 range and dots, fix 5 sealed sites dashed, fix 6 wording in Zurich | as described above; read in the code and seen on the page |
| Scale card, readout in words, loading text, sticky block gone, text sizes | as described above; sizes found: 12, 13, 14, 16, 20 px, weights 400 and 600 |

**Fixed in this pass**

| Finding | What was done |
|---|---|
| Overflow, phone held sideways (not in the list above: found while measuring fix 1) | The three headline tiles were 13 px wider than the 279 px panel. They now wrap (`auto-fit`, 96 px each at least). |
| Fix 7, focus ring on the dark ends of the bar | The ring was navy on navy at the cool end. It now has the card's colour on both sides (`box-shadow` under the outline); seen in both colour schemes. |
| A layer value cannot be read without a pointer | With the map in focus, Enter reads the value at its middle, where a cross stands; the search reads the value at an address. |
| `role="application"` on the map | Now `role="region"`; its label says what the arrow keys and Enter do. |
| Tables without a name, bare heads "ha" and "°C" | Each table is named by the line that opens it (`aria-labelledby`); "ha" and "°C" are read as "Area in hectares" and "Difference in °C". |
| Sheet handle read as "Back to the map, expanded" | The handle no longer carries `aria-expanded`: its words say what a press does. It names what it controls. |
| Popup with the sheet open | Opening the sheet closes an open popup (opening a popup already closed the sheet). |
| Popup under the scale card when the card's line wraps | The room kept for the card is measured when the popup opens, after the line is written. |
| Targets under 44 px on a phone | Skip links 44 px high (were 40), opacity slider 44 (was 24), "Show all" takes a 44 px touch, short table names are 44 px wide. |
| Jargon without a gloss | A section "Words used here" (sealed, median, scene, NDVI, cell, held out, r and R², band); "fold models" and "held-out" are written out where they stood. |
| "Limits" meant two things | The readout says "outside the city boundary"; "Limits" is only the section of caveats. |
| Sensor dots tell their value by colour only | The key now says where a sensor's number is: in its popup and in the table. |
| "with its band in brackets" on the cards | The cards have no brackets; the sentence now says where the band stands. |

**Still open**

- The edge of a picked range is a raster edge: stairs one cell wide from zoom 13. A fine line needs a vector layer drawn per view.
- A range button is 35 px wide on a phone (32 px sideways, 28 px on the ten-range scale); 44 px each does not fit the card beside the zoom buttons.
- On a phone the map is first on the screen and last in the Tab order; the three skip links are the way around.
- The pale colours near zero look like the paled land outside the city; only the city line separates them.
- Spacing is not on one scale everywhere.
- Not tested: a real screen reader, a real phone, Safari and Firefox, 200 % zoom.
