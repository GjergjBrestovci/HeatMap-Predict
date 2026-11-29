"""Plots for the night-time air-temperature model and its scenarios. Small PNGs, meant to be committed."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.warp import transform

from .plots import INK, MUTED, SURFACE, _save

COOL_WARM = "RdBu_r"
COLORS = {"zero": "#b9b8b3", "elevation": "#52514e", "ridge": "#2a78d6", "forest": "#eb6834"}
MODEL_LABEL = {"zero": "predict zero", "elevation": "elevation only", "ridge": "ridge", "forest": "random forest"}


def city_map(values: np.ndarray, points: dict, grid, title: str, path: Path, crs: str | None = None) -> None:
    """A predicted anomaly map with the stations as dots."""
    limit = float(np.nanpercentile(np.abs(values), 98)) if np.isfinite(values).any() else 1.0
    h, w = values.shape
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * h / w + 0.6), constrained_layout=True)
    image = ax.imshow(values, cmap=COOL_WARM, vmin=-limit, vmax=limit, interpolation="nearest")
    st = points["stations"]
    if crs is None:
        from . import eu_layout as eu
        crs = eu.utm_crs(float(st["lon"].mean()), float(st["lat"].mean()))
    x, y = transform("EPSG:4326", crs, st["lon"].astype(float).tolist(), st["lat"].astype(float).tolist())
    t = grid.transform
    ax.scatter((np.asarray(x) - t.c) / t.a - 0.5, (np.asarray(y) - t.f) / t.e - 0.5, s=9, facecolor="none",
               edgecolor=INK, linewidth=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.7, label="°C")
    _save(fig, path)


def _scatter(ax, obs, pred, title):
    ax.scatter(obs, pred, s=16, color="#2a78d6", alpha=0.75, edgecolor=SURFACE, linewidth=0.4)
    if len(obs):
        lo = float(min(np.min(obs), np.min(pred))) - 0.3
        hi = float(max(np.max(obs), np.max(pred))) + 0.3
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Observed (°C)")
    ax.set_ylabel("Predicted (°C)")


def checks(fit: dict, data: dict, vienna: pd.DataFrame | None, window: str, path: Path) -> None:
    """Zurich held-out, Winterthur transferred, Vienna bonus: observed against predicted."""
    k = fit["chosen"]
    z, o = data["zurich"], data["winterthur"]
    panels = 3 if vienna is not None else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.0 * panels, 4.1), constrained_layout=True)
    s = fit["cv"][k]
    _scatter(axes[0], z["y"][window], fit["oof"][k],
             f"Zurich, blocks not trained on\nR² {s['r2']:.2f}, MAE {s['mae']:.2f} °C")
    p = fit["full"][k].predict(o["X"][window])
    c = fit["cross_city"][k]
    _scatter(axes[1], o["y"][window], p - p.mean(),
             f"Winterthur, trained on Zurich\nr {c['r']:.2f}, MAE {c['mae']:.2f} °C")
    if vienna is not None:
        v = vienna[(vienna["window"] == window)]
        low = v[v["in_reference"]]
        _scatter(axes[2], low["observed_dev_c"], low[f"predicted_dev_{k}_c"], "Vienna (bonus check), 6 stations")
        for row in low.itertuples():
            axes[2].annotate(str(row.name).replace("Wien ", ""), (row.observed_dev_c, getattr(row, f"predicted_dev_{k}_c")),
                             fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
    fig.suptitle(f"Air temperature anomaly, {window} ({MODEL_LABEL[k]})", fontsize=11, fontweight="bold",
                 x=0.01, ha="left")
    _save(fig, path)


def cv_bars(table: pd.DataFrame, path: Path) -> None:
    """Held-out MAE per model: Zurich block CV and Zurich -> Winterthur."""
    tests = [("zurich_block_cv", "Zurich, spatial blocks"), ("train_zurich_test_winterthur", "Zurich → Winterthur")]
    windows = list(dict.fromkeys(table["window"]))
    fig, axes = plt.subplots(len(windows), 2, figsize=(9, 2.3 * len(windows) + 0.6), constrained_layout=True,
                             squeeze=False)
    for i, w in enumerate(windows):
        for j, (test, title) in enumerate(tests):
            d = table[(table["window"] == w) & (table["test"] == test)]
            ax = axes[i, j]
            ax.barh([MODEL_LABEL[m] for m in d["model"]], d["mae"], color=[COLORS[m] for m in d["model"]],
                    xerr=d["mae_sd"] if "mae_sd" in d and d["mae_sd"].notna().any() else None)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{title}, {w}", fontsize=9)
            ax.set_xlabel("Mean absolute error (°C)")
    _save(fig, path)


def importance(table: pd.DataFrame, path: Path) -> None:
    d = table.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(d) + 1.3), constrained_layout=True)
    ax.barh(d["feature"], d["mae_increase_c"], color="#2a78d6")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rise of the held-out error when the feature is shuffled (°C)")
    ax.set_title(f"What the night model relies on ({MODEL_LABEL.get(d['model'].iloc[0], '')})")
    _save(fig, path)


def scenario_map(cells: pd.DataFrame, edits, name: str, label: str, path: Path) -> None:
    """Predicted change per 30 m cell around the edited polygons; the label is in the title."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    if len(cells):
        limit = max(float(cells["change_c"].abs().max()), 0.05)
        r0, c0 = int(cells["row"].min()), int(cells["col"].min())
        img = np.full((int(cells["row"].max()) - r0 + 1, int(cells["col"].max()) - c0 + 1), np.nan)
        img[cells["row"] - r0, cells["col"] - c0] = cells["change_c"]
        res = 30.0
        x0 = float(cells["x"].min()) - res / 2 - (cells.loc[cells["x"].idxmin(), "col"] - c0) * res
        y1 = float(cells["y"].max()) + res / 2 + (cells.loc[cells["y"].idxmax(), "row"] - r0) * res
        image = ax.imshow(img, cmap=COOL_WARM, vmin=-limit, vmax=limit, interpolation="nearest",
                          extent=(x0, x0 + img.shape[1] * res, y1 - img.shape[0] * res, y1))
        fig.colorbar(image, ax=ax, shrink=0.8, label="Predicted change (°C)")
    edits.boundary.plot(ax=ax, color=INK, linewidth=1.0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"{name.replace('_', ' ')}\n{label}", fontsize=9)
    _save(fig, path)
