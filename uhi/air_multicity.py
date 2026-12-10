"""Does training on more cities make the night-air model transfer better? Zurich alone against Zurich + Bern + Freiburg (+ Biel).

Usage (from the repository root, after `python -m uhi.air_obs` and
`python -m uhi.eu_layout --city zurich|winterthur|bern|freiburg|biel|vienna`):
    python -m uhi.air_multicity [--out results/air_multicity]

The model in use (`uhi.air_model`, trained on Zurich only) is not changed here. This module
fits the same model kinds, on the same features and target, for every combination of the
training cities Zurich, Bern, Freiburg and Biel (the last three from the FAIRUrbTemp
compilation), and scores each fit in every city it was not trained in:

* Winterthur (r, slope of predicted on observed, spread ratio, MAE against "predict zero"),
* Vienna's six low GeoSphere stations (as in `air_model`'s check c),
* the training city left out (Zurich, Bern or Freiburg).

Each city's target is relative to its own network mean and each city's elevation feature
relative to the mean terrain height of its own stations, so the cities can be pooled as
they are. Predictions in a test city are re-centred on their own mean (`transfer_scores`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import air_model as am
from . import air_model_stats as ams

TRAINING_CITIES = ("zurich", "bern", "freiburg", "biel")
TEST_CITIES = ("winterthur", "zurich", "bern", "freiburg", "biel", "vienna")
CITY_NAMES = {**am.CITY_NAMES, "bern": "Bern", "freiburg": "Freiburg", "biel": "Biel"}
KINDS = ams.MODEL_KINDS  # zero, elevation, ridge, forest
BASELINE = ("zurich",)
POOLED = TRAINING_CITIES


def training_sets(cities=TRAINING_CITIES) -> list[tuple[str, ...]]:
    """Every non-empty combination of the training cities, smallest first."""
    return [c for n in range(1, len(cities) + 1) for c in itertools.combinations(cities, n)]


def city_data(city: str, obs: pd.DataFrame, root: Path) -> dict | None:
    """Stations, feature rows, elevation reference and per-window matrices of one sensor-network city."""
    sub = obs[obs["city"] == CITY_NAMES[city]]
    if sub.empty:
        print(f"{city}: no stations in the observations, skipped")
        return None
    feats = am.city_features(city, root)
    stations = sub.drop_duplicates("station_id").reset_index(drop=True)
    rows = am.sample(city, feats, stations["lon"], stations["lat"])
    ref = float(np.nanmean(am.elevation_of(rows)))
    entry = {"stations": stations, "rows": rows, "elevation_ref": ref, "X": {}, "y": {}}
    for window in am.WINDOWS:
        w = sub[sub["window"] == window].set_index("station_id").reindex(stations["station_id"])
        keep = w["anomaly_c"].notna().to_numpy()
        entry["X"][window] = ams.model_matrix(rows, ref)[keep]
        entry["y"][window] = w["anomaly_c"].to_numpy()[keep]
    print(f"{city}: {len(stations)} stations, elevation reference {ref:.0f} m, "
          + ", ".join(f"{w} {len(entry['y'][w])}" for w in am.WINDOWS))
    return entry


def vienna_data(path: Path, root: Path) -> dict | None:
    vienna = am.vienna_stations(path)
    if vienna is None:
        return None
    feats = am.city_features("vienna", root)
    st = vienna.drop_duplicates("station_id").reset_index(drop=True)
    rows = am.sample("vienna", feats, st["lon"], st["lat"])
    low = ams.low_station_reference(st["altitude_m"])
    ref = float(np.nanmean(am.elevation_of(rows)[low]))
    obs = {w: vienna[vienna["window"] == w].set_index("station_id").reindex(st["station_id"])["median_dev_c"].to_numpy()
           for w in am.WINDOWS}
    return {"stations": st, "X": ams.model_matrix(rows, ref), "obs": obs, "altitude": st["altitude_m"].to_numpy()}


def spread_ratio(s: dict) -> float:
    obs, pred = s.get("spread_obs_c"), s.get("spread_pred_c")
    return float(pred / obs) if obs else float("nan")


def evaluate(data: dict, vienna: dict | None, sets=None) -> pd.DataFrame:
    """One row per window, training set, test city and model kind."""
    rows = []
    for window in am.WINDOWS:
        # a city with no station in this window (Biel's one summer has too few hot evenings) is left out of it
        have = [c for c in TRAINING_CITIES if c in data and len(data[c]["y"][window])]
        window_sets = training_sets(have) if sets is None else [s for s in sets if all(c in have for c in s)]
        for train in window_sets:
            X = np.vstack([data[c]["X"][window] for c in train])
            y = np.concatenate([data[c]["y"][window] for c in train])
            models = {k: ams.make_model(k).fit(X, y) for k in KINDS}
            for test in TEST_CITIES:
                if test in train:
                    continue
                for kind, model in models.items():
                    if test == "vienna":
                        if vienna is None:
                            continue
                        s = ams.vienna_check_scores(vienna["obs"][window], model.predict(vienna["X"]), vienna["altitude"])
                    elif test in data and len(data[test]["y"][window]):
                        s = ams.transfer_scores(data[test]["y"][window], model.predict(data[test]["X"][window]))
                    else:
                        continue
                    rows.append({"window": window, "train": "+".join(train), "n_train_cities": len(train),
                                 "n_train_stations": len(y), "test": test, "model": kind,
                                 **{k: s.get(k, np.nan) for k in ("n", "r", "slope_pred_per_obs", "mae", "rmse", "r2",
                                                                  "spread_obs_c", "spread_pred_c", "spearman")},
                                 "spread_ratio": spread_ratio(s)})
    return pd.DataFrame(rows)


def headline(scores: pd.DataFrame, kind: str) -> dict:
    """Before (Zurich only) and after (all training cities) on Winterthur and Vienna, plus leave-one-city-out."""
    def pick(window, train, test, model=kind):
        r = scores[(scores["window"] == window) & (scores["train"] == "+".join(train))
                   & (scores["test"] == test) & (scores["model"] == model)]
        return None if r.empty else r.iloc[0][["n", "r", "slope_pred_per_obs", "spread_ratio", "mae"]].to_dict()

    out = {}
    pooled = tuple(c for c in POOLED if c in set("+".join(scores["train"]).split("+")))
    for window in am.WINDOWS:
        w = {}
        for test in ("winterthur", "vienna"):
            w[test] = {"before_zurich_only": pick(window, BASELINE, test),
                       "after_" + "_".join(pooled): pick(window, pooled, test),
                       "predict_zero_mae": (pick(window, BASELINE, test, "zero") or {}).get("mae")}
        loco = {}
        for left in pooled:
            others = tuple(c for c in pooled if c != left)
            loco[left] = {"trained_on": "+".join(others), "scores": pick(window, others, left),
                          "predict_zero_mae": (pick(window, others, left, "zero") or {}).get("mae")}
            if left != "zurich":
                loco[left]["zurich_only"] = pick(window, BASELINE, left)
        w["leave_one_city_out"] = loco
        out[window] = w
    return out


def plot(scores: pd.DataFrame, kind: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = scores[(scores["window"] == "night") & (scores["model"] == kind)
                 & scores["test"].isin(["winterthur", "vienna"])]
    zero = scores[(scores["window"] == "night") & (scores["model"] == "zero")]
    trains = [t for t in ("+".join(s) for s in training_sets()) if t in set(sub["train"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, (col, label) in zip(axes, (("spread_ratio", "spread predicted / observed (1 = right size)"),
                                       ("r", "correlation r"), ("mae", "MAE (°C)"))):
        for j, test in enumerate(("winterthur", "vienna")):
            t = sub[sub["test"] == test].set_index("train").reindex(trains)
            ax.barh(np.arange(len(trains)) + (j - 0.5) * 0.38, t[col], height=0.36, label=test.capitalize())
            if col == "mae":
                z = zero[zero["test"] == test]["mae"]
                if len(z):
                    ax.axvline(z.iloc[0], ls="--", lw=1, color=f"C{j}", label=f"{test.capitalize()}: predict zero")
        if col == "spread_ratio":
            ax.axvline(1.0, color="k", lw=0.8)
        ax.set_yticks(np.arange(len(trains)), trains)
        ax.set_xlabel(label)
        ax.invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower right")
    axes[2].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Night (02-04) air model, {kind}: trained on these cities, tested on Winterthur and Vienna")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _json(obj):
    return am._json(obj)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obs", default=Path("results/air_obs/station_anomalies.csv"), type=Path)
    parser.add_argument("--vienna-stations", default=am.VIENNA_STATIONS, type=Path)
    parser.add_argument("--root", default=am.eu.CACHE_ROOT, type=Path, help="eu_layout cache")
    parser.add_argument("--out", default=Path("results/air_multicity"), type=Path)
    parser.add_argument("--model", default="ridge", choices=("ridge", "forest"),
                        help="model kind of the headline numbers (the model in use is ridge)")
    args = parser.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    obs = pd.read_csv(args.obs)
    data = {c: d for c in ("zurich", "winterthur", "bern", "freiburg", "biel") if (d := city_data(c, obs, args.root))}
    vienna = vienna_data(args.vienna_stations, args.root)
    scores = evaluate(data, vienna)
    scores.round(3).to_csv(args.out / "scores.csv", index=False)
    plot(scores, args.model, args.out / "night_transfer.png")

    stats = {
        "headline_model": args.model,
        "stations": {c: {w: int(len(d["y"][w])) for w in am.WINDOWS} for c, d in data.items()},
        "elevation_ref_m": {c: d["elevation_ref"] for c, d in data.items()},
        "spread_c": {c: {w: float(np.std(d["y"][w])) for w in am.WINDOWS} for c, d in data.items()},
        "headline": {k: headline(scores, k) for k in ("ridge", "forest")},
        "runtime_s": round(time.time() - t0),
    }
    (args.out / "stats.json").write_text(json.dumps(_json(stats), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    show = scores[scores["model"].isin(["zero", args.model])]
    for w in am.WINDOWS:
        print(f"\n== {w} ==")
        print(show[show["window"] == w][["train", "test", "model", "n", "r", "slope_pred_per_obs", "spread_ratio", "mae"]]
              .round(3).to_string(index=False))
    print(f"\nWrote {args.out}/ in {stats['runtime_s']} s")


if __name__ == "__main__":
    main()
