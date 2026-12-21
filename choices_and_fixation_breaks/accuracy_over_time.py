"""
Accuracy of each mouse of every cohort over time, and what "a line with bends" means. Figures go to exports/.

    python accuracy_over_time.py
"""

from common import COHORTS, INK, STYLE, cached_load, for_kernels, model  # first: it sets one thread, before numpy

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from choice_regressors import bends
from model_zoo import GAD2 as PROJECT

BENDS = (5, 12, 25, 40)
OUT = Path(__file__).parent / "exports"
SHADES = {"easy": "#0d366b", "medium": "#2a78d6", "hard": "#86b6ef"}
WINDOW = 9  # sessions in the running mean


def over_time(trials, cohort, file):
    per = trials.groupby(["subject", "session_key"]).agg(date=("date", "min"), correct=("correct", "mean"),
                                                         trials=("row", "size")).reset_index()
    by = trials.groupby(["subject", "session_key", "difficulty"])["correct"].mean().unstack()
    per = per.join(by, on=["subject", "session_key"]).sort_values("date")
    mice = per["subject"].nunique()
    rows = int(np.ceil(mice / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(11, 0.6 + 2.5 * rows), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    for ax in axes.flat[mice:]:
        ax.set_visible(False)
    for ax, (mouse, g) in zip(axes.flat, per.groupby("subject")):
        ax.axhline(0.5, color="#c9c8c4", lw=1, ls=":")
        ax.scatter(g["date"], g["correct"], s=8, color="#c9c8c4", lw=0)
        for name, color in SHADES.items():
            ax.plot(g["date"], g[name].rolling(WINDOW, center=True, min_periods=4).mean(), color=color, lw=2, label=name)
        ax.set_title(f"{mouse} ({len(g)} sessions)")
        ax.set_ylim(0.4, 1.0)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[rows // 2, 0].set_ylabel("Accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=3, title=None)
    fig.suptitle(f"{cohort}: accuracy by difficulty (mean of 9 sessions; dots: each session)", x=0.01, ha="left",
                 fontsize=11)
    fig.savefig(OUT / file, dpi=150)
    return per


def bending_line(trials, low, mouse="NUO060"):
    i = np.flatnonzero(trials["subject"].eq(mouse).to_numpy())
    these = trials.iloc[i]
    y, count = these["first_choice"].eq("left").to_numpy(), low[i].sum(1).astype(float)
    grid = np.arange(0, 86.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    # the choices, and the two models with only the low tones
    edges = np.r_[np.arange(0, 12), np.arange(12, 48, 4), np.arange(48, 90, 8)]
    bins = np.digitize(count, edges)
    ok = [b for b in np.unique(bins) if (bins == b).sum() > 100]
    axes[0].scatter([count[bins == b].mean() for b in ok], [y[bins == b].mean() for b in ok], color=INK, s=22, zorder=3,
                    label="choices of the mouse")
    straight, bent = model(count[:, None], y), model(bends(count, BENDS), y)
    logs = model(np.log1p(count)[:, None], y)
    for found, x, color, name in ((straight, grid[:, None], "#eb6834", "straight line"),
                                  (logs, np.log1p(grid)[:, None], "#1baf7a", "log of the number"),
                                  (bent, bends(grid, BENDS), "#2a78d6", "line with bends")):
        axes[0].plot(grid, found.predict_proba(x)[:, 1], color=color, lw=2, label=name)
        axes[1].plot(grid, found.decision_function(x), color=color, lw=2, label=name)
    axes[0].set(xlabel="Low tones in the trial", ylabel="P(left)", title=f"{mouse}: what each model predicts")
    axes[1].set(xlabel="Low tones in the trial", ylabel="Push to the left (log-odds)", title="The line inside each model")
    for at in BENDS:
        axes[1].axvline(at, color="#c9c8c4", lw=1, ls=":", zorder=0)
    axes[1].axhline(0, color="#c9c8c4", lw=1, zorder=0)
    axes[0].legend()
    fig.savefig(OUT / "line_with_bends.png", dpi=150)
    knots = np.r_[0, BENDS, 80]
    z = bent.decision_function(bends(knots.astype(float), BENDS))
    print("slope per tone in each piece:", dict(zip([f"{a}-{b}" for a, b in zip(knots, knots[1:])],
                                                    (np.diff(z) / np.diff(knots)).round(3))), "straight", straight.coef_.round(3))


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for project, cohort in COHORTS.items():
        trials, low, _, _ = for_kernels(*cached_load(project))
        trials["date"] = pd.to_datetime(trials["date"])
        name = "" if project == PROJECT else "_" + cohort.split()[0].lower()
        per = over_time(trials, cohort, f"accuracy_over_time{name}.png")
        half = per["date"].dt.strftime("%m") + np.where(per["date"].dt.day < 16, "a", "b")
        print(f"\n{cohort}: accuracy by half month, and sessions")
        print(per.groupby(["subject", half])["correct"].agg(["mean", "size"]).unstack().round(2).to_string())
        if project == PROJECT:
            bending_line(trials, low)
