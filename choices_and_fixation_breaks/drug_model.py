"""
Can one model of the saline and MK-801 sessions together find a drug effect? First on simulated data.

    python drug_model.py check     # the gradient, and the fits of the 9 GAD2 mice
    python drug_model.py power     # known effects put into simulated mice, and recovered

The base model is `lapse_history` of `model_zoo.py` with the penalty of `lapse_penalty.py` (SD 2). On MK-801 trials
five numbers are added, each 0 if the drug does nothing:

    main component:  (w_low + d_low), (w_high + d_high), (w_rewarded + d_rewarded), (bias + d_bias)
    lapse:           logit(rate) + d_rate

The lapse weights are shared: there are too few lapse trials to fit them per drug. The mice were injected on
alternate days (user, 21 December), so saline and MK-801 come from the same weeks and the two preparations of
0.01 and 0.02 mg/ml can share one baseline; the dose is checked afterwards.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import lapse_penalty as penalty
import model_zoo as zoo
from common import FOLDER, cached_load, mix_of  # noqa: F401

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from scipy.special import expit, log_expit
from scipy.stats import wilcoxon  # for the secondary, per-mouse view of the result

PROJECT = "COT_cannula_GAD2_data"
MIXES = ("mix2", "mix3")
LEFT_OUT = ("NUO059", "NUO062")  # out of the main dataset too: still learning, and getting worse (user, 21 December)  # the two preparations with saline in every mouse; mix1 has 1-2 sessions per mouse
DRUG_ON = [0, 1, 2, -1]  # the regressors that the drug is allowed to change: log low, log high, last rewarded, bias
DRUG_NAMES = ["low tones", "high tones", "last choice rewarded", "bias", "lapse rate"]
SD_V, SD_D = 2.0, 2.0  # the penalty on the lapse weights, and on the five drug numbers
STARTS = 10


def data():
    """{mouse: (y, X, drug, sessions, mix)} of the saline and MK-801 sessions of the two preparations."""
    trials, low, high, _ = cached_load(PROJECT, drugs=True)
    hold = trials["holding_time"].round(3)
    keep = (trials["drug"].isin(["saline", "mk801"]) & trials["mix"].isin(MIXES) & hold.eq(hold.mode()[0])
            & trials["choice_1"].isin([1, -1])).to_numpy()
    trials, low, high = trials[keep].reset_index(drop=True), low[keep], high[keep]
    order = trials.sort_values(["subject", "date", "trial"]).index.to_numpy()
    order = order[~trials["subject"].to_numpy()[order].astype(str).__eq__(LEFT_OUT[0])
                  & ~trials["subject"].to_numpy()[order].astype(str).__eq__(LEFT_OUT[1])]
    trials, low, high = trials.iloc[order].reset_index(drop=True), low[order], high[order]
    out = {}
    for mouse, i in trials.groupby("subject", observed=True).indices.items():
        these = trials.iloc[i]
        sessions = pd.factorize(these["session_key"])[0]
        out[mouse] = (these["first_choice"].eq("left").to_numpy().astype(int),
                      zoo.regressors(these, low[i], high[i], sessions),
                      these["drug"].eq("mk801").to_numpy().astype(float), sessions,
                      these["mix"].to_numpy().astype(str))
    return out


def design(X, drug):
    """The main component's design: the regressors, then the ones the drug can change on its trials."""
    return np.ascontiguousarray(np.c_[X, drug[:, None] * X[:, DRUG_ON]])


def cost(p, Z, sign, V, drug, scale, free):
    """Minus the log-likelihood and the penalties, per trial, and its gradient. p: main weights (in units), v, a, d_rate."""
    d, n = Z.shape[1], len(sign)
    w, v, a, rate_drug = p[:d], p[d : d + 3], p[-2], p[-1]
    logit = a + rate_drug * drug
    zw, zv = sign * (Z @ w), sign * (V @ v)
    main, lapse = log_expit(-logit) + log_expit(zw), log_expit(logit) + log_expit(zv)
    ll = np.logaddexp(main, lapse)
    share = np.exp(lapse - ll)  # P(lapse | the choice)
    raw = w @ scale
    value = (ll.sum() - 0.5 * zoo.RIDGE * raw[:free] @ raw[:free] - 0.5 * raw[free:] @ raw[free:] / SD_D**2
             - 0.5 * v @ v / SD_V**2 - 0.5 * (rate_drug / SD_D) ** 2
             + zoo.PSEUDO * (log_expit(a) + log_expit(-a)))
    penalties = np.r_[zoo.RIDGE * raw[:free], raw[free:] / SD_D**2]
    to_logit = share - expit(logit)
    slopes = np.r_[((1 - share) * sign * expit(-zw)) @ Z - scale @ penalties,
                   (share * sign * expit(-zv)) @ V - v / SD_V**2,
                   to_logit.sum() + zoo.PSEUDO * (1 - 2 * expit(a)),
                   to_logit @ drug - rate_drug / SD_D**2]
    return -value / n, -slopes / n


def fit(y, X, drug, starts=STARTS, seed=0):
    """(main weights, lapse weights, logit rate, the five drug numbers, the value of each start)."""
    Z0 = design(X, drug)
    scale, sign, V = zoo.units(Z0), 2.0 * y - 1, np.ascontiguousarray(X[:, list(zoo.LAPSES["lapse_history"])])
    Z, free = np.ascontiguousarray(Z0 @ scale.T), X.shape[1]
    runs = []
    for start in range(starts):
        rng = np.random.default_rng([seed, start])
        begin = np.r_[rng.normal(0, 2 / np.sqrt(Z.shape[1]), Z.shape[1]), rng.normal(0, 2, 3),
                      rng.uniform(-4, 0), rng.normal(0, 0.5)]
        runs.append(minimize(cost, begin, jac=True, method="L-BFGS-B", args=(Z, sign, V, drug, scale, free),
                             options={"maxiter": 2000, "maxfun": 4000, "maxcor": 20, "ftol": 1e-13, "gtol": 1e-7}))
    best = min(runs, key=lambda r: r.fun).x
    weights = best[: Z.shape[1]] @ scale
    return (weights[:free], best[free : free + 3], best[-2], np.r_[weights[free:], best[-1]],
            np.array([-r.fun for r in runs]))


def simulate(w, v, logit_rate, effects, X, drug, rng):
    """Choices from the model with these parameters and these drug effects (the five numbers of DRUG_NAMES)."""
    main = X @ w + drug * (X[:, DRUG_ON] @ effects[:4])
    rate = expit(logit_rate + drug * effects[4])
    lapse = X[:, list(zoo.LAPSES["lapse_history"])] @ v
    p = np.where(rng.random(len(X)) < rate, expit(lapse), expit(main))
    return (rng.random(len(X)) < p).astype(int)


def baseline():
    """Each mouse's parameters from its SALINE trials only: the truth of the simulations, with no drug effect in it."""
    out = {}
    for mouse, (y, X, drug, _) in data().items():
        keep = drug == 0
        w, v, rate, _ = penalty.fit(y[keep], X[keep], SD_V, starts=STARTS)
        out[mouse] = (w, v, float(np.log(rate / (1 - rate))))
    return out


REPS, NULL_REPS = 40, 200  # repetitions of each effect, and of the condition with no effect (the null distribution)
WORKERS = 10


def conditions(base):
    """{name: {mouse: the five drug numbers}}. Each is one thing the drug could do, of a plausible size."""
    out = {"nothing": {m: np.zeros(5) for m in base}}
    for name, size in (("lapses x 2", 2.0), ("lapses x 1.5", 1.5)):
        out[name] = {}
        for m, (w, v, a) in base.items():
            rate = expit(a)
            out[name][m] = np.r_[np.zeros(4), np.log(size * rate / (1 - size * rate)) - a]
    for name, drop in (("sound -12%", 0.12), ("sound -25%", 0.25)):
        out[name] = {m: np.r_[-drop * w[0], -drop * w[1], 0, 0, 0] for m, (w, v, a) in base.items()}
    out["repeat +0.3"] = {m: np.r_[0, 0, 0.3, 0, 0] for m in base}
    out["bias +0.3"] = {m: np.r_[0, 0, 0, 0.3, 0] for m in base}
    return out


def _one_sim(job):
    name, rep, mouse, params, effects, y_X_drug = job
    y, X, drug = y_X_drug
    fake = simulate(*params, effects, X, drug, np.random.default_rng([abs(hash(name)) % 2**31, rep, len(y)]))
    return {"condition": name, "rep": rep, "subject": mouse, **dict(zip(DRUG_NAMES, fit(fake, X, drug)[3]))}


def power():
    """Put a known effect into simulated mice and see whether the joint fit and the Wilcoxon test find it."""
    d, base = data(), baseline()
    every = conditions(base)
    jobs = [(name, rep, m, base[m], every[name][m], (d[m][0], d[m][1], d[m][2]))
            for name in every for rep in range(NULL_REPS if name == "nothing" else REPS) for m in base]
    began = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        got = pd.DataFrame(list(pool.map(_one_sim, jobs, chunksize=4)))
    got.to_parquet(FOLDER / "drug_power.parquet", index=False)
    print(f"{len(jobs)} fits, {time.time() - began:.0f}s")
    truth = pd.DataFrame({name: dict(zip(DRUG_NAMES, np.mean([every[name][m] for m in base], axis=0)))
                          for name in every}).T
    print(f"\nWhat was put in (mean of the {len(base)} mice)\n" + truth.round(3).to_string())
    means = got.groupby(["condition", "rep"])[DRUG_NAMES].mean()
    null = means.loc["nothing"]
    print(f"\nThe null distribution ({len(null)} repetitions with nothing put in): "
          "mean of the 7 mice, 1st and 99th percentile")
    print(pd.DataFrame({"mean": null.mean(), "1%": null.quantile(0.01), "99%": null.quantile(0.99)}).round(3).to_string())
    found = {name: {} for name in every}
    for (name, rep), row in means.iterrows():
        for which in DRUG_NAMES:  # two-sided, against the simulated null: this is the test
            p = (1 + (np.abs(null[which]) >= abs(row[which])).sum()) / (1 + len(null))
            found[name].setdefault(which, []).append(p < 0.01)
    estimate = means.groupby("condition").mean()
    power_table = pd.DataFrame({n: {w: np.mean(v) for w, v in d.items()} for n, d in found.items()}).T
    for title, table in (("Estimated (mean over the repetitions; compare with what was put in)", estimate),
                         ("How often the test finds it (p < 0.01 against the null above)", power_table)):
        print(f"\n{title}\n" + table[DRUG_NAMES].reindex(every).round(3).to_string())
    print("\nFalse positives: the 'nothing' row of the last table; it should be near 0.01 in each number.")


def _one_mouse(job):
    """One mouse's joint fit: its lapse rate with saline, and the five drug numbers."""
    mouse, y, X, drug = job
    w, v, a, effects, values = fit(y, X, drug)
    return {"subject": mouse, "lapse rate %": 100 * expit(a),
            "reached": int((values.max() - values < 1e-6).sum()), **dict(zip(DRUG_NAMES, effects))}


def against_null(observed, null):
    """Two-sided p of each number against the simulated null (the means of the repetitions with nothing put in)."""
    return {w: (1 + (np.abs(null[w]) >= abs(observed[w])).sum()) / (1 + len(null)) for w in DRUG_NAMES}


def run():
    """The real sessions, judged by the rules fixed in PLAN.md (section 3)."""
    d = data()
    null = pd.read_parquet(FOLDER / "drug_power.parquet")
    null = null[null["condition"].eq("nothing")].groupby("rep")[DRUG_NAMES].mean()
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = pd.DataFrame(list(pool.map(_one_mouse, [(m, *d[m][:3]) for m in d]))).set_index("subject")
    print("Each mouse's five drug numbers (0 = MK-801 does nothing)\n" + rows.round(3).to_string())
    p = against_null(rows[DRUG_NAMES].mean(), null)
    table = pd.DataFrame({"mean": rows[DRUG_NAMES].mean(), "up": (rows[DRUG_NAMES] > 0).sum(),
                          "p against the null": pd.Series(p),
                          "Wilcoxon p": {w: wilcoxon(rows[w]).pvalue for w in DRUG_NAMES},
                          "null 1%": null.quantile(0.01), "null 99%": null.quantile(0.99)})
    print(f"\nThe test ({len(rows)} mice, {len(null)} null repetitions; p < 0.01 is the rule)\n"
          + table.round(3).to_string())
    parts = {}
    for mix in MIXES:  # the dose, as a check: each preparation against the saline of its own weeks
        got = pd.DataFrame(list(map(_one_mouse, [(m, *_only(d[m], mix)) for m in d]))).set_index("subject")
        parts[mix] = got[DRUG_NAMES].mean()
    print("\nBy preparation (mix3 is twice the dose), mean of the mice\n"
          + pd.DataFrame(parts).T.round(3).to_string())
    rows.to_csv(FOLDER / "drug_model_fits.csv")
    picture(rows, null, parts)


def picture(rows, null, parts):
    """Each mouse's drug numbers against the simulated null, and what the simulations could find."""
    import matplotlib.pyplot as plt

    power_rows = pd.read_parquet(FOLDER / "drug_power.parquet")
    means = power_rows.groupby(["condition", "rep"])[DRUG_NAMES].mean()
    found = {}
    for name in means.index.get_level_values(0).unique():
        if name == "nothing":
            continue
        g = means.loc[name]
        found[name] = {w: np.mean([(1 + (np.abs(null[w]) >= abs(v)).sum()) / (1 + len(null)) < 0.01 for v in g[w]])
                       for w in DRUG_NAMES}
    fig, axes = plt.subplots(1, 6, figsize=(20, 4.2), width_ratios=[1, 1, 1, 1, 1, 1.5], layout="constrained")
    for j, which in enumerate(DRUG_NAMES):
        ax = axes[j]
        ax.axhspan(null[which].quantile(0.01), null[which].quantile(0.99), color="0.88",
                   label="null, 1 to 99%" if j == 0 else None)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.plot(np.zeros(len(rows)) + 0.08 * np.arange(len(rows)) - 0.24, rows[which], "o", color="#2a78d6", ms=6,
                label="one mouse" if j == 0 else None)
        ax.plot([-0.45, 0.45], [rows[which].mean()] * 2, color="#eb6834", lw=3,
                label="mean of the 7" if j == 0 else None)
        ax.set(xticks=[], xlim=(-0.6, 0.6), title=f"{which}\np = {against_null(rows[DRUG_NAMES].mean(), null)[which]:.3f}")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("MK-801 minus saline (0 = no effect)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[5]
    table = pd.DataFrame(found).T[DRUG_NAMES]
    im = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.to_numpy()[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "0.3")
    ax.set(xticks=range(5), xticklabels=[n.replace(" ", "\n") for n in DRUG_NAMES], yticks=range(len(table)),
           yticklabels=table.index, title="Simulations: how often\nan effect of this size is found")
    ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("MK-801 and saline in one model per mouse (7 GAD2 mice, two preparations)")
    fig.savefig("exports/drug_model.png", dpi=130)


def _only(entry, mix):
    """One preparation and the saline sessions of the same weeks (`mix_of` labels saline sessions by date too)."""
    y, X, drug, _, mixes = entry
    keep = mixes == mix
    return y[keep], X[keep], drug[keep]


def check():
    """The gradient, the sessions, and the saline parameters that the simulations will use."""
    d = data()
    y, X, drug, _ = d["NUO061"]
    Z0 = design(X, drug)
    scale = zoo.units(Z0)
    args = (np.ascontiguousarray(Z0 @ scale.T), 2.0 * y - 1,
            np.ascontiguousarray(X[:, list(zoo.LAPSES["lapse_history"])]), drug, scale, X.shape[1])
    p = np.random.default_rng(0).normal(0, 1, Z0.shape[1] + 5)
    print("gradient error:", check_grad(lambda q: cost(q, *args)[0], lambda q: cost(q, *args)[1], p))
    print(pd.DataFrame({m: {"trials": len(v[0]), "MK-801 trials": int(v[2].sum()), "sessions": v[3].max() + 1}
                        for m, v in d.items()}).T.to_string())
    began = time.time()
    base = baseline()
    print(f"\nSaline parameters, the truth of the simulations ({time.time() - began:.0f}s):")
    print(pd.DataFrame({m: {"lapse rate %": 100 * expit(a), **dict(zip(zoo.NAMES, w)),
                           **{f"lapse: {n}": x for n, x in zip(penalty.LAPSE_NAMES, v)}}
                        for m, (w, v, a) in base.items()}).T.round(2).to_string())
    # the drug numbers of a fit with no effect in the data: they must sit around 0
    y, X, drug, _ = d["NUO061"]
    fake = simulate(*base["NUO061"], np.zeros(5), X, drug, np.random.default_rng(0))
    print("\nNUO061 simulated with no drug effect ->",
          dict(zip(DRUG_NAMES, fit(fake, X, drug)[3].round(3))))


if __name__ == "__main__":
    {"check": check, "power": power, "run": run}[sys.argv[1]]()
