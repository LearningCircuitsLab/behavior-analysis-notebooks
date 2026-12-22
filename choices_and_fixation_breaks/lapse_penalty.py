"""
How strong should the penalty on the weights of the history lapse be? (PLAN.md, section 7: the rule was fixed first.)

    python lapse_penalty.py check      # the same fits as model_zoo.py with its penalty, and the gradient
    python lapse_penalty.py run        # every penalty, 18 mice, 5 folds
    python lapse_penalty.py show       # the choice, the confirmation, the weights and the figure

The model is `lapse_history` of `model_zoo.py`, with the same data, folds and score:

    P(left) = (1 - rate) x logistic(w . regressors) + rate x logistic(v . [last choice rewarded, not rewarded, 1])

Only the penalty on v changes: a Gaussian centred on 0, with standard deviation SD.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import model_zoo as zoo  # first: it sets one thread per process, before numpy
from common import FOLDER

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import check_grad, minimize
from scipy.special import expit, log_expit
from sklearn.model_selection import GroupKFold

NOW = zoo.RIDGE ** -0.5  # the penalty used until now, as an SD (about 71)
SDS = [NOW, 5, 3, 2, 1.5, 1]
CHOSEN = 2.0  # the penalty chosen on 21 December by the rule in PLAN.md, section 7: the base model uses it
BITS = FOLDER / "lapse_penalty_bits.parquet"  # held-out bits of every trial under CHOSEN, for the other scripts
STARTS = 20  # with 10, the fit of the first fold is already the one of the 100 starts of model_zoo.py, in the 18 mice
LAPSE = list(zoo.LAPSES["lapse_history"])
LAPSE_NAMES = ["last choice rewarded", "last choice not rewarded", "bias"]
OUT = FOLDER / "lapse_penalty.parquet"
FAILS = 1e-6  # a start reached the best fit if it is closer than this (log-likelihood per trial)


@njit(cache=True)
def pass_over(Z, sign, V, w, v, a):
    """Log-likelihood, its slopes for w and v, and the expected number of lapses, in one pass over the trials."""
    total, lapses, dw, dv = 0.0, 0.0, np.zeros(len(w)), np.zeros(len(v))
    rate = 1 / (1 + np.exp(-a))
    log_rate, log_rest = -np.log1p(np.exp(-a)), -np.log1p(np.exp(a))
    for t in range(len(sign)):
        zw = zv = 0.0
        for j in range(len(w)):
            zw += Z[t, j] * w[j]
        for j in range(len(v)):
            zv += V[t, j] * v[j]
        zw, zv = zw * sign[t], zv * sign[t]
        ew, ev = np.exp(-abs(zw)), np.exp(-abs(zv))
        main = log_rest + min(zw, 0.0) - np.log1p(ew)
        lapse = log_rate + min(zv, 0.0) - np.log1p(ev)
        top = max(main, lapse)
        ll = top + np.log1p(np.exp(min(main, lapse) - top))
        share = np.exp(lapse - ll)  # P(lapse | the choice)
        total += ll
        lapses += share
        # P(the other choice) of each part
        gw = (1 - share) * sign[t] * (ew if zw > 0 else 1.0) / (1 + ew)
        gv = share * sign[t] * (ev if zv > 0 else 1.0) / (1 + ev)
        for j in range(len(w)):
            dw[j] += gw * Z[t, j]
        for j in range(len(v)):
            dv[j] += gv * V[t, j]
    return total, dw, dv, lapses - len(sign) * rate


def cost(p, Z, sign, V, scale, sd):
    """Minus the log-likelihood and the penalties, per trial, and its gradient. p: w (in units), v, logit(rate)."""
    d, n = Z.shape[1], len(sign)
    w, v, a = p[:d], p[d:-1], p[-1]
    total, dw, dv, da = pass_over(Z, sign, V, w, v, a)
    raw = w @ scale
    value = (total - 0.5 * zoo.RIDGE * raw @ raw - 0.5 * v @ v / sd**2
             + zoo.PSEUDO * (log_expit(a) + log_expit(-a)))
    slopes = np.r_[dw - zoo.RIDGE * scale @ raw, dv - v / sd**2, da + zoo.PSEUDO * (1 - 2 * expit(a))]
    return -value / n, -slopes / n


def fit(y, X, sd, starts=STARTS, seed=0):
    """(w, v, rate, value of each start), the best of `starts`."""
    scale, sign, V = zoo.units(X), 2.0 * y - 1, X[:, LAPSE]
    Z, V = np.ascontiguousarray(X @ scale.T), np.ascontiguousarray(V)  # the regressors in the units of the optimiser
    runs = []
    for start in range(starts):
        rng = np.random.default_rng([seed, start])
        begin = np.r_[rng.normal(0, 2 / np.sqrt(X.shape[1]), X.shape[1]), rng.normal(0, min(sd, 3), len(LAPSE)),
                      rng.uniform(-4, 0)]
        runs.append(minimize(cost, begin, jac=True, method="L-BFGS-B", args=(Z, sign, V, scale, sd),
                             options={"maxiter": 2000, "maxfun": 4000, "maxcor": 20, "ftol": 1e-13, "gtol": 1e-7}))
    best = min(runs, key=lambda r: r.fun).x
    w, v, rate = best[: X.shape[1]] @ scale, best[X.shape[1]:-1], expit(best[-1])
    return w, v, rate, np.array([-r.fun for r in runs])


def probability(w, v, rate, X):
    return (1 - rate) * expit(X @ w) + rate * expit(X[:, LAPSE] @ v)


def parts_of(mouse, fold):
    folder = FOLDER / "lapse_penalty_parts"
    folder.mkdir(exist_ok=True)
    return folder / f"{mouse}_{fold}.parquet"


def one(job):
    mouse, fold, sd, (y, X, sessions, row), starts = job
    train, test = list(GroupKFold(zoo.FOLDS).split(X, groups=sessions))[fold]
    began = time.time()
    w, v, rate, values = fit(y[train], X[train], sd, starts)
    p = probability(w, v, rate, X[test])
    bits = zoo.score(np.c_[1 - p, p], y[test])
    per_session = pd.Series(bits).groupby(sessions[test]).agg(["sum", "size"])
    if sd == CHOSEN:  # the base model: keep every trial, for the scripts that need the posterior
        pd.DataFrame({"subject": mouse, "fold": fold, "row": row[test], "bits": bits}).to_parquet(
            parts_of(mouse, fold), index=False)
    return {"subject": mouse, "fold": fold, "sd": sd, "w": w.tolist(), "v": v.tolist(), "rate": rate,
            "best": values.max(), "reached": int((values.max() - values < FAILS).sum()), "starts": starts,
            "sums": per_session["sum"].tolist(), "sizes": per_session["size"].tolist(), "seconds": time.time() - began}


def bits():
    """Only the chosen penalty, to write the held-out bits of every trial (the full `run` also writes them)."""
    data = zoo.mice_data("all")
    jobs = [(m, f, CHOSEN, data[m], STARTS) for m in sorted(data, key=lambda m: -len(data[m][0]))
            for f in range(zoo.FOLDS)]
    began = time.time()
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(one, jobs))
    parts = sorted((FOLDER / "lapse_penalty_parts").glob("*.parquet"))
    table = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    table.to_parquet(BITS, index=False)
    print(f"{len(jobs)} fits, {time.time() - began:.0f}s; {len(table)} held-out trials -> {BITS}")


def base_model(sd=CHOSEN):
    """The fits of the base model (GLM + history lapse with the chosen penalty): one row per mouse and fold."""
    fits = pd.read_parquet(OUT)
    return fits[fits["sd"].eq(sd)].set_index(["subject", "fold"]).sort_index()


def check():
    data = zoo.mice_data("all")
    old = pd.read_parquet(FOLDER / "model_all_fits.parquet")
    old = old[old["model"].eq("lapse_history")].set_index(["subject", "fold"])["best"]
    y, X = data["NUO070"][:2]
    Z, scale = X @ zoo.units(X).T, zoo.units(X)
    p = np.random.default_rng(1).normal(0, 1, X.shape[1] + 4)
    args = (Z, 2.0 * y - 1, X[:, LAPSE], scale, 2.0)
    print("gradient error:", check_grad(lambda q: cost(q, *args)[0], lambda q: cost(q, *args)[1], p))
    with ProcessPoolExecutor(10) as pool:
        for r in pool.map(one, [(m, 0, NOW, data[m], 10) for m in data]):
            print(f"{r['subject']}: value minus model_zoo's {r['best'] - old[r['subject'], 0]:+.1e}, "
                  f"{r['reached']} of 10 starts, {r['seconds']:.0f}s")


def run():
    data = zoo.mice_data("all")
    jobs = [(m, f, sd, data[m], STARTS) for m in sorted(data, key=lambda m: -len(data[m][0]))
            for f in range(zoo.FOLDS) for sd in SDS]
    began = time.time()
    done = []
    with ProcessPoolExecutor(10) as pool:
        for k, r in enumerate(pool.map(one, jobs), 1):
            done.append(r)
            if k % 60 == 0:
                print(f"{k}/{len(jobs)}, {time.time() - began:.0f}s", flush=True)
    pd.DataFrame(done).to_parquet(OUT, index=False)
    parts = sorted((FOLDER / "lapse_penalty_parts").glob("*.parquet"))
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(BITS, index=False)
    print(f"{len(parts)} folds of held-out trials -> {BITS}")


def loss_table(fits):
    """Bits lost per trial against the penalty used until now (thousandths), and their standard error over sessions."""
    rows = []
    for mouse, g in fits.groupby("subject"):
        g = g.set_index(["sd", "fold"]).sort_index()
        whole = {sd: np.concatenate(g.loc[sd, "sums"].tolist()) for sd in SDS}
        size = np.concatenate(g.loc[NOW, "sizes"].tolist())
        for sd in SDS[1:]:
            lost = 1000 * (whole[NOW] - whole[sd])
            mean = lost.sum() / size.sum()
            error = np.sqrt(((lost - mean * size) ** 2).sum() * len(size) / (len(size) - 1)) / size.sum()
            rows.append({"subject": mouse, "sd": sd, "lost": mean, "error": error})
    return pd.DataFrame(rows)


def clear(v):
    """Same sign in every fold and at least 1 in all of them. v: folds x weights."""
    return (np.abs(v) >= 1).all(0) & (np.abs(np.sign(v).sum(0)) == len(v))


def show():
    import matplotlib.pyplot as plt

    fits = pd.read_parquet(OUT)
    fixed = pd.read_csv(zoo.SESSIONS)
    fresh = set(fixed.loc[fixed["role"].eq("confirmation"), "subject"])
    lost = loss_table(fits)
    table = lost.pivot(index="subject", columns="sd", values="lost")[SDS[1:]]
    is_fresh = table.index.isin(fresh)
    print("Lost by each penalty (thousandths of a bit per trial)\n" + table.assign(confirm=is_fresh).round(2).to_string())
    print("development mean", table[~is_fresh].mean().round(3).to_dict())
    print("confirmation mean", table[is_fresh].mean().round(3).to_dict())
    print("confirmation worst", table[is_fresh].max().round(3).to_dict())
    good = [sd for sd in SDS[1:] if table.loc[~is_fresh, sd].mean() <= 0.1]
    if not good:
        raise SystemExit("no penalty passes in the development mice")
    chosen = next((sd for sd in sorted(good) if table.loc[is_fresh, sd].mean() <= 0.2
                   and table.loc[is_fresh, sd].max() <= 0.5), None)
    print(f"first choice: SD {min(good)}; confirmed: SD {chosen}")
    print("\nStarts that reached the best fit, fewest of the folds, of", fits["starts"].max())
    print(fits.groupby(["subject", "sd"])["reached"].min().unstack().round(2).to_string())
    use = chosen or min(good)

    _fig, axes = plt.subplots(1, 5, figsize=(19, 6), width_ratios=[1.1, 1, 1, 1, 0.8], layout="constrained")
    ax = axes[0]
    for confirm, color, label in ((False, "#eb6834", "development (5)"), (True, "#2a78d6", "confirmation (13)")):
        part = table[is_fresh == confirm]
        ax.plot(range(5), part.T, color=color, lw=0.7, alpha=0.35)
        ax.plot(range(5), part.mean(), color=color, lw=2.5, marker="o", label=label)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xticks=range(5), xticklabels=SDS[1:], xlabel="SD of the penalty (stronger to the right)",
           ylabel="Lost on held-out sessions\n(thousandths of a bit per trial)", title="What the penalty costs")
    ax.legend(frameon=False)
    mice = sorted(table.index)
    print(f"\nWeights: mean of the folds [lowest, highest], * clear. Old penalty, then SD {use}")
    lines, count = {m: [m] for m in mice}, {}
    for sd, color, shift in ((NOW, "0.6", -0.17), (use, "#2a78d6", 0.17)):
        for i, m in enumerate(mice):
            g = fits[fits["subject"].eq(m) & fits["sd"].eq(sd)]
            v, rate = np.array(g["v"].tolist()), 100 * g["rate"].to_numpy()
            ok = clear(v)
            count[sd] = count.get(sd, 0) + ok.astype(int)
            lines[m].append(f"{rate.mean():5.1f}%  " + "  ".join(
                f"{v[:, j].mean():+6.2f} [{v[:, j].min():+6.1f},{v[:, j].max():+6.1f}]{'*' if ok[j] else ' '}" for j in range(3)))
            for j, values in enumerate([*v.T, rate]):
                axes[j + 1].plot([values.min(), values.max()], [i + shift] * 2, color=color, lw=2)
                axes[j + 1].plot(values.mean(), i + shift, "o", color=color, ms=6,
                                 mfc=color if j == 3 or ok[j] else "white")
    print("\n".join("  |  ".join(lines[m]) for m in mice))
    print("clear mice per weight:", {round(k, 1): dict(zip(LAPSE_NAMES, v.tolist())) for k, v in count.items()})
    for j, title in enumerate([*(f"Lapse weight:\n{n}" for n in LAPSE_NAMES), "Lapse rate"]):
        ax = axes[j + 1]
        ax.axvline(0, color="0.8", lw=0.8, zorder=0)
        ax.set(yticks=range(len(mice)), yticklabels=mice if j == 0 else [], ylim=(len(mice) - 0.5, -0.5), title=title,
               xlabel="% of trials" if j == 3 else "right  <  weight  >  left" if j == 2 else "switch  <  weight  >  repeat")
    axes[1].plot([], [], "o-", color="0.6", label="old penalty")
    axes[1].plot([], [], "o-", color="#2a78d6", label=f"SD {use}")
    axes[1].plot([], [], "o", color="0.3", mfc="white", label="not clear")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    _fig.suptitle("History lapse with a penalty on its weights (line: range over the 5 folds)")
    _fig.savefig("exports/lapse_penalty.png", dpi=130)


if __name__ == "__main__":
    {"check": check, "run": run, "show": show, "bits": bits}[sys.argv[1]]()
