"""Plots for the night-time station comparison. Small PNGs, meant to be committed."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import INK, MUTED, SURFACE, _save

WINDOW_COLOR = {"evening": "#eb6834", "night": "#2a78d6"}
WINDOW_LABEL = {"evening": "evening 20–22 h", "night": "night 02–04 h"}
DAY_COLOR = "#52514e"
LAYOUT_LABEL = {
    "green_300m": "Green share within 300 m",
    "built_300m": "Built-up share within 300 m",
    "built_500m": "Built-up share within 500 m",
}


def _short(name: str) -> str:
    return name.removeprefix("Wien ")


def deviation_per_station(summary: pd.DataFrame, low: list[str], path: Path) -> None:
    """Median deviation from the low-station mean per station: evening, night and 09:40 day."""
    order = (
        summary.drop_duplicates("name").sort_values("green_300m")[["name", "green_300m"]].reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(order) + 1.9), constrained_layout=True)
    offsets = {"evening": -0.22, "night": 0.0, "day": 0.22}
    for window in ("evening", "night"):
        d = summary[summary["window"] == window].set_index("name")
        for i, name in enumerate(order["name"]):
            if name not in d.index:
                continue
            r = d.loc[name]
            y = i + offsets[window]
            ax.hlines(y, r["q25_c"], r["q75_c"], color=WINDOW_COLOR[window], linewidth=2)
            ax.scatter(r["median_dev_c"], y, s=40, color=WINDOW_COLOR[window], edgecolor=SURFACE,
                       linewidth=0.8, zorder=3, label=WINDOW_LABEL[window] if i == 0 else None)
    if "day_median_dev_c" in summary:
        day = summary.drop_duplicates("name").set_index("name")["day_median_dev_c"]
        ys = [i + offsets["day"] for i, n in enumerate(order["name"]) if np.isfinite(day.get(n, np.nan))]
        xs = [day[n] for n in order["name"] if np.isfinite(day.get(n, np.nan))]
        ax.scatter(xs, ys, s=44, marker="D", color=DAY_COLOR, edgecolor=SURFACE, linewidth=0.8,
                   zorder=3, label="09:40 UTC, day (#6)")
    ax.axvline(0, color=MUTED, linewidth=1)
    labels = [
        f"{_short(r.name)} ({r.green_300m:.0%} green)" + ("" if r.name in low else ", 450 m") for r in order.itertuples()
    ]
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Air temperature minus mean of the six stations below 300 m (°C)")
    ax.set_title("Air deviation on hot, calm, clear nights (dot = median, line = quartiles)", fontsize=10)
    ax.legend(loc="lower right")
    _save(fig, path)


def deviation_vs_layout(summary: pd.DataFrame, low: list[str], path: Path) -> None:
    """Median deviation of the six low stations against green and built-up share, per window.

    The Jubiläumswarte is drawn hollow and left out of the line: its air is cooler by altitude.
    """
    cols = list(LAYOUT_LABEL)
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.4), constrained_layout=True, sharey=True)
    for row, window in enumerate(("evening", "night")):
        d = summary[summary["window"] == window]
        d_low, d_high = d[d["name"].isin(low)], d[~d["name"].isin(low)]
        for ax, col in zip(axes[row], cols):
            ax.scatter(d_low[col], d_low["median_dev_c"], s=44, color=WINDOW_COLOR[window],
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            ax.scatter(d_high[col], d_high["median_dev_c"], s=44, facecolor="none",
                       edgecolor=WINDOW_COLOR[window], linewidth=1.2, zorder=3)
            for r in d.itertuples():
                ax.annotate(_short(r.name), (getattr(r, col), r.median_dev_c), xytext=(4, 4),
                            textcoords="offset points", fontsize=7, color=MUTED)
            if len(d_low) >= 3 and d_low[col].var() > 0:
                slope, icpt = np.polyfit(d_low[col], d_low["median_dev_c"], 1)
                r_val = np.corrcoef(d_low[col], d_low["median_dev_c"])[0, 1]
                xs = np.array([d_low[col].min(), d_low[col].max()])
                ax.plot(xs, slope * xs + icpt, color=INK, linewidth=1.3, linestyle="--")
                ax.set_title(f"{window}: {slope:+.1f} °C per unit share, r = {r_val:.2f}",
                             fontsize=8)
            ax.axhline(0, color=MUTED, linewidth=1)
            ax.set_xlabel(LAYOUT_LABEL[col])
        axes[row][0].set_ylabel("Median air deviation (°C)")
    _save(fig, path)
