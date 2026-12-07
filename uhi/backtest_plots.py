"""Plot for the backtest: predicted against observed change per site, with the noise band. A small PNG to commit."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import INK, MUTED, _save

ACCENT = "#eb6834"


def scatter(table: pd.DataFrame, stats: dict, path: Path) -> None:
    """Each site: observed change (with the band that land that did not change shows) against the change predicted by
    the fold model that never saw it. The diagonal is a perfect prediction."""
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    obs, pred = table["observed_change_c"], table["predicted_change_c"]
    half = (table["noise_high_c"] - table["noise_low_c"]) / 2
    ax.errorbar(obs, pred, xerr=half, fmt="none", ecolor="#c9c8c2", elinewidth=1, zorder=1)
    ax.scatter(obs, pred, s=14 + 10 * table["cells"], color=ACCENT, edgecolor=INK, linewidth=0.5, zorder=2)
    lo = float(np.nanmin([obs.min() - half.max(), pred.min()])) - 0.2
    hi = float(np.nanmax([obs.max() + half.max(), pred.max()])) + 0.2
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1, label="predicted = observed")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed change (°C), with the noise band of land that did not change")
    ax.set_ylabel("Predicted change (°C), model that never saw the site")
    s, b = stats["all"]["model_out_of_fold"], stats["all"]["baselines"]
    ax.set_title(f"{s['sites']} sites built over: observed {s['observed_mean_c']:+.2f}, predicted {s['predicted_mean_c']:+.2f} °C on average\n"
                 f"per site: mean error {s['mae_c']:.2f} °C, r = {s['r']:.2f}\n"
                 f"same average everywhere {b['same_average_everywhere_mae_c']:.2f} °C, no change {b['no_change_mae_c']:.2f} °C",
                 fontsize=9)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    _save(fig, path)
