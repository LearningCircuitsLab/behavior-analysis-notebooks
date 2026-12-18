"""
Read the comparison of `model_zoo.py run`: the comparisons fixed in PLAN.md (section 7) before looking.

    python model_compare.py              # the development mice
    python model_compare.py --all        # the 18 mice; the averages are also given for the 13 confirmation mice alone

The gains are in thousandths of a bit per trial on held-out sessions, with the standard error over sessions.
"""

import sys

from common import FOLDER  # first: it sets one thread, before numpy

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import model_zoo as zoo

# fixed on 17 December, before the run with the 18 mice (PLAN.md, section 7)
MAIN_COMPARISONS = [("hmm2", "lapse_side"), ("hmm2", "lapse_history"), ("hmm2", "mix2"), ("lapse_side", "lapse"),
                    ("lapse_history", "lapse_side")]


def gains(bits, sessions, a, b):
    """Gain of model a over b per mouse: mean per trial, and standard error over sessions."""
    both = bits[bits["model"].eq(a)].merge(bits[bits["model"].eq(b)], on=["subject", "row"], validate="1:1")
    both["gain"] = 1000 * (both["bits_x"] - both["bits_y"])
    both["session_key"] = both["row"].map(sessions)
    out = {}
    for mouse, g in both.groupby("subject"):
        s = g.groupby("session_key")["gain"].agg(["sum", "size"])
        mean = s["sum"].sum() / s["size"].sum()
        error = np.sqrt(((s["sum"] - mean * s["size"]) ** 2).sum() * len(s) / (len(s) - 1)) / s["size"].sum()
        out[mouse] = (mean, error)
    return pd.DataFrame(out, index=["gain", "error"]).T


def summary(g):
    p = f", p = {wilcoxon(g['gain']).pvalue:.4f}" if len(g) > 5 else ""
    return f"{g['gain'].mean():+6.2f} (median {g['gain'].median():+.2f}), {(g['gain'] > 0).sum()} of {len(g)}{p}"


def show(bits, sessions, a, b, fresh):
    g = gains(bits, sessions, a, b)
    print(f"\n{a} over {b}: {summary(g)}")
    if 0 < len(fresh) < len(g):
        print(f"    confirmation mice: {summary(g[g.index.isin(fresh)])}")
    print("    " + "  ".join(f"{m} {r.gain:+.1f}±{r.error:.1f}" for m, r in g.iterrows()))


if __name__ == "__main__":
    which = "all" if "--all" in sys.argv else "development"
    bits, fits = (pd.read_parquet(FOLDER / f"model_{which}_{what}.parquet") for what in ("bits", "fits"))
    sessions = pd.concat([t for t, _, _ in zoo.mouse_trials(which).values()]).set_index("row")["session_key"]
    fixed = pd.read_csv(zoo.SESSIONS)
    fresh = fixed.loc[fixed["role"].eq("confirmation"), "subject"].unique()
    models = list(dict.fromkeys(bits["model"]))
    assert bits.groupby("model").size().nunique() == 1 and np.isfinite(bits["bits"]).all()

    sizes = [(f"hmm{k}", f"mix{k}") for k in (3, 4)]
    larger = [(f"{kind}{k}", f"{kind}{k - 1}") for kind in ("mix", "hmm") for k in (3, 4)]
    for title, pairs in (("MAIN COMPARISONS", MAIN_COMPARISONS), ("OVER THE GLM", [(m, "glm") for m in models[1:]]),
                         ("HMM OVER THE MIXTURE OF THE SAME SIZE", sizes), ("ONE COMPONENT MORE", larger)):
        print(f"\n=== {title}")
        for a, b in pairs:
            if {a, b} <= set(models):
                show(bits, sessions, a, b, fresh)

    # were there enough starts? how many of them reached the best fit, in the worst fold
    reached = fits.assign(n=[np.sum(np.max(s) - np.asarray(s) < 1e-6) for s in fits["starts"]],
                          of=fits["starts"].map(len))
    print("\nStarts that reached the best fit (fewest of any fold, and of how many)")
    print(reached.groupby(["model", "subject"], sort=False)["n"].min().unstack("model").to_string())
    print(reached.groupby("model", sort=False).agg({"of": "max", "converged": "min", "seconds": "max"}).round(2).T.to_string())

    print("\nWeights, how often each component is used, and P(stay) (mean of the folds)")
    for model in [m for m in ("glm", *zoo.LAPSES, "mix2", "hmm2") if m in models]:
        for mouse, f in fits[fits["model"].eq(model)].groupby("subject"):
            w, t = (np.array([np.array([np.asarray(r) for r in x]) for x in f[c]]) for c in ("weights", "transitions"))
            line = f"{model:>5} {mouse}"
            for k in range(w.shape[1]):
                weights = " ".join(f"{v:+.2f}" for v in w[:, k].mean(0))
                line += f" | {weights}  stay {t[:, k, k].mean():.3f}"
            print(line)
    print("order of the weights:", ", ".join(zoo.NAMES))
