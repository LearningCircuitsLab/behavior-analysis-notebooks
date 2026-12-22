"""
The psychometric curve split by the last trial, as in Gupta et al. 2024 (Nat Commun 15:662, Fig. 2).

    python history_psychometric.py

For each mouse of the main dataset (18 mice, all sessions), P(left) against the tone evidence, after each of the four
last trials: left or right, rewarded or not. A curve with four numbers is fitted to each (their Eq. 10):

    P(left) = floor + (1 - floor - top) x logistic(slope x (evidence - threshold))

- floor: P(left) when the tones say right as strongly as they can (a "left lapse");
- top: P(right) when they say left as strongly as they can (a "right lapse");
- threshold: the evidence at which the mouse is at the middle; slope: how steep it is.

If history only adds to the evidence (as in the GLM), the last trial moves the threshold. If it also moves the floor and
the top, there are lapses that depend on the last trial. The held-out predictions of the GLM and of the GLM + history
lapse (`model_zoo.py run ... --all`) are drawn over the data in the same bins.

Evidence: log(1 + high tones) - log(1 + low tones), the two regressors of the models; above 0, to the left.
"""

from common import BLUE, FOLDER, GREY, INK, ORANGE  # first: it sets one thread, before numpy

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import wilcoxon

import lapse_penalty as penalty
import model_zoo as zoo

EXPORTS = Path(__file__).parent / "exports"
BINS = 8
# the last trial, as the regressors code it: column 2 = last choice if rewarded, column 3 = if not (+1 left, -1 right)
AFTER = {"left, rewarded": (2, 1), "right, rewarded": (2, -1), "left, not rewarded": (3, 1),
         "right, not rewarded": (3, -1)}
STYLE = {"left, rewarded": (BLUE, "-"), "right, rewarded": (ORANGE, "-"), "left, not rewarded": (BLUE, "--"),
         "right, not rewarded": (ORANGE, "--")}
MODELS = ("glm", "lapse_history")


def four_numbers(x, y):
    """floor, top, threshold, slope of P(left) = floor + (1 - floor - top) logistic(slope (x - threshold))."""
    def minus_log_likelihood(p):
        floor, top, slope = 0.5 * expit(p[0]), 0.5 * expit(p[1]), np.exp(p[3])
        q = np.clip(floor + (1 - floor - top) * expit(slope * (x - p[2])), 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum()

    best = min((minimize(minus_log_likelihood, [-3, -3, t, np.log(s)], method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
                for t in (-0.5, 0, 0.5) for s in (1, 3)), key=lambda r: r.fun)
    p = best.x
    return 0.5 * expit(p[0]), 0.5 * expit(p[1]), p[2], np.exp(p[3])


def held_out_left(bits, y):
    """P(left) of each trial from the held-out bits of the choice made."""
    p_choice = 2.0 ** bits
    return np.where(y == 1, p_choice, 1 - p_choice)


if __name__ == "__main__":
    data = zoo.mice_data("all")
    saved = pd.read_parquet(FOLDER / "model_all_bits.parquet")
    saved = saved[saved["model"].eq("glm")]  # the GLM is unchanged by the penalty
    base = pd.read_parquet(penalty.BITS).assign(model="lapse_history")  # the base model, with its penalty
    saved = pd.concat([saved[["model", "subject", "row", "bits"]], base[["model", "subject", "row", "bits"]]])
    fresh = pd.read_csv(zoo.SESSIONS).query("role == 'confirmation'")["subject"].unique()

    curves, numbers = [], []
    for mouse, (y, X, sessions, row) in data.items():
        x = X[:, 1] - X[:, 0]
        edges = np.quantile(x, np.linspace(0, 1, BINS + 1))
        where = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, BINS - 1)
        predicted = {m: held_out_left(saved[saved["model"].eq(m) & saved["subject"].eq(mouse)]
                                      .set_index("row")["bits"].reindex(row).to_numpy(), y) for m in MODELS}
        for after, (column, side) in AFTER.items():
            these = X[:, column] == side
            floor, top, threshold, slope = four_numbers(x[these], y[these])
            numbers.append({"subject": mouse, "after": after, "floor": floor, "top": top, "threshold": threshold,
                            "slope": slope, "trials": these.sum()})
            for b in range(BINS):
                cell = these & (where == b)
                curves.append({"subject": mouse, "after": after, "bin": b, "x": x[cell].mean(), "data": y[cell].mean(),
                               **{m: predicted[m][cell].mean() for m in MODELS}, "trials": cell.sum()})
    curves, numbers = pd.DataFrame(curves), pd.DataFrame(numbers)
    numbers.to_csv(FOLDER / "history_psychometric.csv", index=False)

    # what the last rewarded side changes, per mouse: after a rewarded left minus after a rewarded right
    print("After a rewarded LEFT minus after a rewarded RIGHT (and the same after an unrewarded one), per mouse")
    wide = numbers.pivot(index="subject", columns="after")
    for kind in ("rewarded", "not rewarded"):
        print(f"\n--- last trial {kind}")
        for what in ("floor", "top", "threshold", "slope"):
            d = wide[(what, f"left, {kind}")] - wide[(what, f"right, {kind}")]
            if what == "slope":
                d = np.log(wide[(what, f"left, {kind}")] / wide[(what, f"right, {kind}")])
            print(f"{what:>9}: mean {d.mean():+.3f}, median {d.median():+.3f}, above 0 in {(d > 0).sum()} of 18, "
                  f"p = {wilcoxon(d).pvalue:.4f};  confirmation mice {(d[d.index.isin(fresh)] > 0).sum()} of 13"
                  + ("   (log ratio)" if what == "slope" else ""))
    print("\nThe four numbers per mouse and last trial")
    print(numbers.round(3).to_string(index=False))

    # the figure: the data, what each model misses, and the lapse rates per mouse
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    mean = curves.groupby(["after", "bin"])[["x", "data", *MODELS]].mean()
    ax = axes[0]
    for after, (color, dash) in STYLE.items():
        m = mean.loc[after]
        ax.plot(m["x"], m["data"], color=color, ls=dash, lw=2, marker="o", ms=4, label=f"after {after}")
    ax.set(xlabel="tone evidence for left: log(1 + high) - log(1 + low)", ylabel="P(left)",
           title="Psychometric by the last trial (mean of 18 mice)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    ax = axes[1]
    for after in ("left, rewarded", "right, rewarded"):
        color = STYLE[after][0]
        m = mean.loc[after]
        for model, dash, name in (("glm", "--", "GLM"), ("lapse_history", "-", "GLM + history lapse")):
            ax.plot(m["x"], 100 * (m["data"] - m[model]), color=color, ls=dash, lw=2, marker="o", ms=3,
                    label=f"after {after}: {name}")
    ax.axhline(0, color=GREY, lw=1)
    ax.set(xlabel="tone evidence for left", ylabel="data - held-out prediction (% left)",
           title="What each model misses, after a rewarded trial")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    for k, what in enumerate(("floor", "top")):
        left, right = wide[(what, "left, rewarded")], wide[(what, "right, rewarded")]
        for j in range(len(left)):
            ax.plot([k * 2.6, k * 2.6 + 1], [right.iloc[j], left.iloc[j]], color=GREY, lw=0.8, marker="o", ms=3)
        ax.plot([k * 2.6, k * 2.6 + 1], [right.median(), left.median()], color=INK, lw=2.5)
    ax.set_xticks([0, 1, 2.6, 3.6], ["after right", "after left", "after right", "after left"], fontsize=8)
    ax.set(ylabel="lapse rate (fitted)", title="After a rewarded trial, each mouse:\nleft lapse (floor) | right lapse (top)")
    ax.set_ylim(0, None)
    fig.tight_layout()
    out = EXPORTS / "history_psychometric.png"
    fig.savefig(out, dpi=150)
    print(f"\n-> {out}")
