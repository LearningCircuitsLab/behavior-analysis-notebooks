"""
Fits the GLM-HMMs that `states.py` reads: the heavy part, run once as a script.

    python glmhmm_fits.py recover      # simulate and recover (always run this first)
    python glmhmm_fits.py states       # 1 to 4 states per mouse, cross-validated by session
    python glmhmm_fits.py drugs        # the same states with MK-801 and saline, drug in the transitions

Needs the `glmhmm_claude` environment (the lab's `glmhmmt` and a current marimo), not `dev`:

    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_fits.py states

Everything is written to FOLDER (common.py):

- `glmhmm_recovery.csv`: the simulated and the recovered weights.
- `glmhmm_scores.csv`: one row per mouse, number of states and fold, with the held-out log-likelihood.
- `glmhmm_weights.csv`: the weights of the full fit, one row per mouse, number of states and state.
- `glmhmm_states.parquet`: one row per trial (`row` of trials.parquet) with the state probabilities.
- `glmhmm_drugs.csv`, `glmhmm_drug_states.parquet`: the same for the injection sessions.


SUPERSEDED (21 December). The model comparison is now `model_zoo.py`, which fits every model with the same
code and scores them the same way; the base model is GLM + `lapse_history`. This file is the earlier route
through the lab's `glmhmmt` package. It is kept because PLAN.md cites its recovery and stability checks,
and because it is the only code here that fits a GLM-HMM-T (a drug or another input on the transitions).
Do not start anything new from it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # this file now lives in superseded/

import subprocess
import time

import numpy as np
import pandas as pd

from common import FOLDER, cached_load, for_kernels

# The simplest good model of the choices (choices.py, section 8), plus the bias
NAMES = ["low tones", "high tones", "last choice rewarded", "last choice not rewarded", "bias"]
STATES = (2, 3, 4)  # 1 state is a plain GLM: glmhmmt needs at least 2, so one_state() fits it with sklearn
RESTARTS, ITERS, FOLDS = 3, 30, 5
PROJECT = "COT_cannula_GAD2_data"


def design(trials, low, high):
    """(y, X, session numbers): the choice and the regressors of NAMES."""
    y = trials["first_choice"].eq("left").to_numpy().astype(int)
    choice = trials["choice_1"].fillna(0).to_numpy()
    rewarded = trials["reward_1"].fillna(False).to_numpy(bool)
    counts = [c.sum(1) - c.sum(1).mean() for c in (low, high)]  # centred, so the bias is the bias
    X = np.c_[counts[0], counts[1], np.where(rewarded, choice, 0), np.where(rewarded, 0, choice), np.ones(len(trials))]
    return y, X, pd.factorize(trials["session_key"])[0]


def weights_of(fit):
    """Emission weights as (states, regressors): the log-odds of choosing left."""
    return np.asarray(fit.fitted_params.emissions.weights)[:, 0, :]


def dwell_and_occupancy(fit, sessions):
    """Occupancy of each state and its median dwell (trials), from the most likely state of each trial."""
    state = np.argmax(fit.smoothed_state_probs, axis=1)
    occupancy = np.bincount(state, minlength=fit.num_states) / len(state)
    runs = {k: [] for k in range(fit.num_states)}
    start = 0
    for i in range(1, len(state) + 1):
        if i == len(state) or state[i] != state[i - 1] or sessions[i] != sessions[i - 1]:
            runs[state[start]].append(i - start)
            start = i
    return occupancy, np.array([np.median(runs[k]) if runs[k] else np.nan for k in range(fit.num_states)])


def recover(seed=0):
    """Simulate a 2-state and a 3-state model of this size, fit them, and write what comes back."""
    from glmhmmt import fit_glmhmm

    rng = np.random.default_rng(seed)
    rows = []
    for true_weights, stay in [
        (np.array([[-0.15, 0.02, 0.9, -0.3, -0.4], [-0.02, 0.07, 1.9, 0.15, 1.8]]), 0.98),
        (np.array([[-0.20, 0.03, 0.5, -0.2, 0.0], [-0.02, 0.01, 1.8, 0.2, 1.5],
                   [-0.02, 0.01, 1.8, 0.2, -1.5]]), 0.98),
    ]:
        k = len(true_weights)
        n, per_session = 45_000, 280
        sessions = np.arange(n) // per_session
        # regressors with the same scale as the real ones
        x = np.c_[rng.normal(0, 3.2, n), rng.normal(0, 3.2, n), rng.choice([-1, 0, 1], n), np.zeros(n), np.ones(n)]
        x[:, 3] = np.where(rng.random(n) < 0.3, x[:, 2], 0)
        x[:, 2] -= x[:, 3]
        state, now = np.empty(n, int), 0
        for t in range(n):
            if t and sessions[t] != sessions[t - 1]:
                now = rng.integers(k)
            elif rng.random() > stay:
                now = (now + rng.integers(1, k)) % k if k > 1 else 0
            state[t] = now
        p = 1 / (1 + np.exp(-(x * true_weights[state]).sum(1)))
        y = (rng.random(n) < p).astype(int)
        fit = fit_glmhmm(y=y, X=x, session_ids=sessions, num_states=k, num_classes=2, emission_names=NAMES,
                         n_restarts=RESTARTS, num_iters=ITERS, seed=seed, verbose=False)
        got = weights_of(fit)
        # match the fitted states to the true ones by the closest weights
        order, left = [], list(range(k))
        for true_row in true_weights:
            best = min(left, key=lambda j: np.square(got[j] - true_row).sum())
            order.append(best)
            left.remove(best)
        got, agreement = got[order], (np.argmax(fit.smoothed_state_probs, 1) == np.argsort(order)[state]).mean()
        for s in range(k):
            for name, true_value, fitted in zip(NAMES, true_weights[s], got[s]):
                rows.append({"states": k, "state": s, "regressor": name, "simulated": true_value,
                             "recovered": fitted, "state_agreement": agreement})
        print(f"{k} states: trials {n}, state agreement {agreement:.3f}")
        print(pd.DataFrame(got, columns=NAMES).round(2).to_string())
    pd.DataFrame(rows).to_csv(FOLDER / "glmhmm_recovery.csv", index=False)
    print("->", FOLDER / "glmhmm_recovery.csv")


def one_state(y, X, sessions, folds=FOLDS):
    """
    The 1-state baseline: the same GLM without states, on the same session folds.

    `glmhmmt` cannot fit one state (its Dirichlet prior over the transitions needs two), and one state is just a
    logistic regression. Returns one row per fold, with the held-out log-likelihood per trial in nats, as glmhmmt
    reports it.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    rows = []
    for fold, (train, test) in enumerate(GroupKFold(folds).split(X, groups=sessions)):
        # no intercept: X already has the bias column, as in the GLM-HMM
        fitted = LogisticRegression(solver="newton-cholesky", max_iter=200, fit_intercept=False).fit(X[train], y[train])
        logs = {}
        for name, part in (("training", train), ("test", test)):
            p = np.clip(fitted.predict_proba(X[part])[:, 1], 1e-9, 1 - 1e-9)
            logs[name] = np.where(y[part] == 1, np.log(p), np.log(1 - p)).mean()
            logs[name + "_accuracy"] = ((p > 0.5) == (y[part] == 1)).mean()
        rows.append({"states": 1, "fold": fold, "held_out": logs["test"], "held_out_accuracy": logs["test_accuracy"],
                     "training": logs["training"], "trials": len(test)})
    return rows


PARTS = FOLDER / "glmhmm_parts"  # one set of files per mouse, so a run can be resumed


def states(mouse=None):
    """
    1 to 4 states for one mouse, scored on held-out sessions, written to PARTS.

    Without a mouse it runs each one in **its own process**: jax keeps every compiled program it makes, and the
    shapes change from mouse to mouse, so one process for all of them runs out of memory half way through.
    """
    if mouse is None:
        trials = for_kernels(*cached_load(PROJECT))[0]
        PARTS.mkdir(exist_ok=True)
        for name in sorted(trials["subject"].unique()):
            if (PARTS / f"scores_{name}.csv").exists():
                print(f"{name}: already done", flush=True)
                continue
            print(f"=== {name}", flush=True)
            subprocess.run([sys.executable, __file__, "states", name], check=True)
        return merge()

    from glmhmmt import fit_glmhmm

    trials, low, high, holds = for_kernels(*cached_load(PROJECT))
    rows = np.flatnonzero(trials["subject"].eq(mouse).to_numpy())
    trials, low, high = trials.iloc[rows], low[rows], high[rows]
    del holds
    y, X, sessions = design(trials, low, high)
    scores = [{"subject": mouse} | row for row in one_state(y, X, sessions)]
    weights, assignments = [], []
    for k in STATES:
        started = time.time()
        fit = fit_glmhmm(y=y, X=X, session_ids=sessions, num_states=k, num_classes=2, emission_names=NAMES,
                         n_restarts=RESTARTS, num_iters=ITERS, cv_folds=FOLDS, seed=0, verbose=False)
        for fold in fit.cv_metrics:
            scores.append({"subject": mouse, "states": k, "fold": fold.fold_index,
                           "held_out": fold.test_log_likelihood_per_trial,
                           "held_out_accuracy": fold.test_accuracy,
                           "training": fold.training_log_likelihood_per_trial, "trials": fold.test_trial_count})
        occupancy, dwell = dwell_and_occupancy(fit, sessions)
        for s, row in enumerate(weights_of(fit)):
            weights.append({"subject": mouse, "states": k, "state": s, "occupancy": occupancy[s],
                            "dwell": dwell[s]} | dict(zip(NAMES, row)))
        assignments.append(pd.DataFrame(
            {"row": trials["row"].to_numpy(), "subject": mouse, "states": k,
             "state": np.argmax(fit.smoothed_state_probs, 1),
             "certainty": fit.smoothed_state_probs.max(1)}))
        print(f"{mouse} {k} states: {time.time() - started:.0f}s, held out "
              f"{np.mean([f.test_log_likelihood_per_trial for f in fit.cv_metrics]):.4f}", flush=True)
        import jax
        jax.clear_caches()
    PARTS.mkdir(exist_ok=True)
    pd.DataFrame(weights).to_csv(PARTS / f"weights_{mouse}.csv", index=False)
    pd.concat(assignments).to_parquet(PARTS / f"states_{mouse}.parquet", index=False)
    pd.DataFrame(scores).to_csv(PARTS / f"scores_{mouse}.csv", index=False)  # last: it marks the mouse as done


def merge():
    """Put the per-mouse files of PARTS together into the three files that `states.py` reads."""
    for name, pattern, reader, writer in [
        ("glmhmm_scores.csv", "scores_*.csv", pd.read_csv, "csv"),
        ("glmhmm_weights.csv", "weights_*.csv", pd.read_csv, "csv"),
        ("glmhmm_states.parquet", "states_*.parquet", pd.read_parquet, "parquet"),
    ]:
        parts = sorted(PARTS.glob(pattern))
        if not parts:
            continue
        table = pd.concat([reader(p) for p in parts], ignore_index=True)
        (table.to_csv(FOLDER / name, index=False) if writer == "csv" else table.to_parquet(FOLDER / name, index=False))
        print(f"{len(parts)} mice -> {FOLDER / name}")


def drugs(mouse=None, k=3):
    """
    The same model on the injection sessions, with MK-801 driving the transitions (a GLM-HMM-T).

    The drug enters as TWO inputs, the low dose (mix1 and mix2, 0.01 mg/ml) and the high dose (mix3, 0.02),
    so a dose-dependent change of the transitions can show itself. One process per mouse, as in `states`.
    """
    k = int(k)
    if mouse in (None, "", "all"):  # "all" so that the number of states can be given on the command line
        trials = cached_load(PROJECT, drugs=True)[0]
        PARTS.mkdir(exist_ok=True)
        for name in sorted(trials["subject"].unique()):
            if (PARTS / f"drugs{k}_{name}.csv").exists():
                print(f"{name}: already done", flush=True)
                continue
            print(f"=== {name}", flush=True)
            subprocess.run([sys.executable, __file__, "drugs", name, str(k)], check=True)
        for out, pattern, how in [("glmhmm_drugs.csv", f"drugs{k}_*.csv", "csv"),
                                  ("glmhmm_drug_states.parquet", f"drug_states{k}_*.parquet", "parquet")]:
            parts = sorted(PARTS.glob(pattern))
            if not parts:
                continue
            table = pd.concat([(pd.read_csv if how == "csv" else pd.read_parquet)(p) for p in parts],
                              ignore_index=True)
            (table.to_csv(FOLDER / out, index=False) if how == "csv" else table.to_parquet(FOLDER / out, index=False))
            print(f"{len(parts)} mice -> {FOLDER / out}")
        return

    from glmhmmt import fit_glmhmm

    trials, low, high, holds = cached_load(PROJECT, drugs=True)
    del holds
    keep = (trials["drug"].isin(["saline", "mk801"]) & trials["subject"].eq(mouse)).to_numpy()
    trials, low, high = trials[keep].reset_index(drop=True), low[keep], high[keep]
    hold = trials["holding_time"].round(3)
    keep = (hold.eq(hold.mode()[0]) & trials["choice_1"].isin([1, -1])).to_numpy()
    trials, low, high = trials[keep].reset_index(drop=True), low[keep], high[keep]
    y, X, sessions = design(trials, low, high)
    on_mk = trials["drug"].eq("mk801").to_numpy()
    high_dose = trials["mix"].eq("mix3").to_numpy()
    U = np.c_[on_mk & ~high_dose, on_mk & high_dose].astype(float)  # 0.01 mg/ml, then 0.02
    started = time.time()
    fit = fit_glmhmm(y=y, X=X, session_ids=sessions, U=U, num_states=k, num_classes=2, emission_names=NAMES,
                     transition_names=["MK-801 0.01", "MK-801 0.02"], n_restarts=RESTARTS, num_iters=ITERS,
                     seed=0, verbose=False)
    state = np.argmax(fit.smoothed_state_probs, 1)
    rows_out = []
    for drug in ("saline", "mk801"):
        for mix in ("mix1", "mix2", "mix3", "all"):
            is_it = trials["drug"].eq(drug).to_numpy() & (True if mix == "all" else trials["mix"].eq(mix).to_numpy())
            if is_it.sum() < 200:
                continue
            for s in range(k):
                rows_out.append({"subject": mouse, "drug": drug, "mix": mix, "state": s,
                                 "occupancy": (state[is_it] == s).mean(), "trials": int(is_it.sum())}
                                | dict(zip(NAMES, weights_of(fit)[s])))
    print(f"{mouse}: {time.time() - started:.0f}s", flush=True)
    PARTS.mkdir(exist_ok=True)
    pd.DataFrame({"row": trials["row"].to_numpy(), "subject": mouse, "drug": trials["drug"].to_numpy(),
                  "mix": trials["mix"].to_numpy(), "state": state,
                  "certainty": fit.smoothed_state_probs.max(1)}).to_parquet(
                      PARTS / f"drug_states{k}_{mouse}.parquet", index=False)
    pd.DataFrame(rows_out).to_csv(PARTS / f"drugs{k}_{mouse}.csv", index=False)  # last: marks the mouse as done

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "recover"
    extra = sys.argv[2:]
    {"recover": recover, "states": states, "drugs": drugs, "merge": merge}[what](*extra)
