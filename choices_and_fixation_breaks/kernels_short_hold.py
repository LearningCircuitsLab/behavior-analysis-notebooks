"""
Temporal kernels of the mice that hold 0.1 s (the unilateral-sound cohort, from 29 July), as in `choices.py` section 4.

    python kernels_short_hold.py

P(left) = logistic(side and difficulty + weights x tones (residuals) + last choice rewarded + last choice not rewarded),
one weight per tone position and band; the low tones with the sign turned, so that up is always "toward the correct
side". Residuals: each tone minus its mean in the trials of the same mouse, side and difficulty. For reference, the mean
kernel of the GAD2 mice (0.3 s hold) is drawn in grey.
"""

from pathlib import Path

from common import (BLUE, GREY, INK, ORANGE, POSITIONS, SOUND_START, STYLE, TONE_STEP, cached_load, for_kernels,
                    mice_of, residuals, weights_by_mouse)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model_zoo as zoo

plt.rcParams.update(STYLE)
MS = (np.arange(POSITIONS) * TONE_STEP + 0.015) * 1000  # middle of each tone, from the start of the sound


def kernels(project):
    trials, low, high, holds = for_kernels(*cached_load(project))
    condition = trials["difficulty"].astype(str) + trials["correct_side"].astype(str)
    conditions = pd.get_dummies(condition).to_numpy(float)
    groups = (trials["subject"].astype(str) + condition).to_numpy()
    previous, rewarded = trials["choice_1"].to_numpy(), trials["reward_1"].to_numpy(bool)
    x = np.c_[-residuals(low, groups), residuals(high, groups), conditions, previous * rewarded, previous * ~rewarded]
    mice = mice_of(trials)
    w = weights_by_mouse(x, trials["first_choice"].eq("left").to_numpy(), mice, 2 * POSITIONS)
    hold = trials["holding_time"].round(3).mode()[0]
    leave = trials.assign(at=(holds[:, 0] - SOUND_START) * 1000)[~trials["fixation_break"].astype(bool)]
    summary = trials.groupby("subject", observed=True).agg(first=("date", "min"), last=("date", "max"),
                                                            sessions=("session_key", "nunique"), trials=("date", "size"))
    summary["median leave (ms)"] = leave.groupby("subject", observed=True)["at"].median().round()
    return list(mice), w, hold, summary


if __name__ == "__main__":
    mice, w, hold, summary = kernels(zoo.UNILATERAL)
    _, w_ref, hold_ref, _ = kernels(zoo.GAD2)
    print(f"hold {hold} s\n", summary.to_string())

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True, sharey=True)
    must_hold = (hold - SOUND_START) * 1000
    panels = [(ax, m, w[k]) for k, (ax, m) in enumerate(zip(axes.flat, mice))]
    for ax, mouse, kernel in panels:
        ax.axhline(0, color=GREY, lw=0.8)
        if must_hold > 0:
            ax.axvspan(0, must_hold, color="#f1f0ec", zorder=0)
        ax.axvline(summary.loc[mouse, "median leave (ms)"], color=INK, lw=0.8, ls=":")
        ax.plot(MS, kernel[:POSITIONS], color=BLUE, lw=1.8, marker="o", ms=3, label="low tones (sign turned)")
        ax.plot(MS, kernel[POSITIONS:], color=ORANGE, lw=1.8, marker="o", ms=3, label="high tones")
        s = summary.loc[mouse]
        ax.set_title(f"{mouse}: {s['first']:%d %b} - {s['last']:%d %b}, {s['trials']:,} trials")
    ax = axes.flat[-1]
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot(MS, np.nanmean(w[:, :POSITIONS], 0), color=BLUE, lw=2.5, label="low tones (sign turned)")
    ax.plot(MS, np.nanmean(w[:, POSITIONS:], 0), color=ORANGE, lw=2.5, label="high tones")
    ax.plot(MS, np.nanmean(w_ref[:, :POSITIONS], 0), color=BLUE, lw=1.2, ls="--", alpha=0.6,
            label=f"GAD2 mice, {hold_ref} s hold: low")
    ax.plot(MS, np.nanmean(w_ref[:, POSITIONS:], 0), color=ORANGE, lw=1.2, ls="--", alpha=0.6, label="GAD2: high")
    ax.set_title(f"Mean of the {len(mice)} mice")
    ax.legend(fontsize=7, loc="upper right")
    for ax in axes[:, 0]:
        ax.set_ylabel("Weight on the choice")
    for ax in axes[-1]:
        ax.set_xlabel("Time from the start of the sound (ms)")
    fig.suptitle(f"Temporal kernels, {hold} s hold (unilateral-sound mice); dotted line: median moment of leaving the "
                 "center", x=0.01, ha="left")
    fig.tight_layout()
    out = Path(__file__).parent / "exports" / "kernels_short_hold.png"
    fig.savefig(out, dpi=130)
    print("->", out)
