"""
Is the 2-state model stable, and is the second state a state at all or only a lapse term?

Four questions, four tests (run them in this order; each writes its own file to FOLDER):

    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_stability.py mixture   # state or lapse?
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_stability.py seeds     # same answer from any seed?
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_stability.py halves    # same answer from half the data?
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_stability.py recover   # recovered at these values?
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_stability.py restarts  # how many restarts are needed

1. `mixture` (**the test that decides whether it is a state**): the same two GLMs with the sequential structure
   taken away, i.e. a plain mixture in which every trial draws its component independently. It has the same
   emission parameters and one transition parameter instead of two. If the HMM does not beat it on held-out
   trials, the second component is a lapse term that happens to be fitted as a state. Also reports the stay
   probabilities against what an independent mixture would give.
2. `seeds`: the same fit from several seeds, compared by weights **and** by how often the two runs put the same
   trial in the same state. A state that moves with the seed is not a result.
3. `halves`: fitted on the odd and on the even sessions of each mouse. Weights that do not survive half the data
   will not survive the next cohort.
4. `recover`: simulate from each mouse's own fitted parameters and fit that back, which says what the error bars
   of this fit are at *these* values and this amount of data (section 1 of `states.py` only does it at values
   chosen by hand).

Everything is per mouse, and per mouse the folds are whole sessions, as everywhere else in this folder.


SUPERSEDED (21 December). The model comparison is now `model_zoo.py`, which fits every model with the same
code and scores them the same way; the base model is GLM + `lapse_history`. This file is the earlier route
through the lab's `glmhmmt` package. It is kept because PLAN.md cites its recovery and stability checks,
and because it is the only code here that fits a GLM-HMM-T (a drug or another input on the transitions).
Do not start anything new from it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # this file now lives in superseded/

import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from common import FOLDER, cached_load, for_kernels
from glmhmm_fits import NAMES, PARTS, PROJECT, design, weights_of

# 30 restarts, not the 3 of glmhmm_fits.py: with 3 the answer depends on the seed (15 December), and 30 still
# finds better optima than 15 (16 December), so this is a floor rather than a settled number.
FOLDS, RESTARTS, ITERS = 5, 30, 50
SEEDS = (0, 1, 2, 3, 4)
TOLERANCE = 1e-4  # log-likelihood per trial: closer than this counts as the same optimum


# ----------------------------------------------------------------------------- the lapse mixture (no sequence)


def weighted_logistic(y, X, weight, start, steps=12, tol=1e-8, ridge=1e-6):
    """
    Weighted logistic regression by Newton steps, warm-started from `start`.

    `sklearn` does this too, but it revalidates and copies the whole design on every call, and the M step calls it
    hundreds of times: with five regressors the Newton step itself is a 5x5 solve, so this is far faster and is
    the same estimate.
    """
    def objective(v):  # the weighted log-likelihood this step must not make worse
        z = X @ v
        return float(np.sum(weight * (y * z - np.logaddexp(0.0, z))) - 0.5 * ridge * v @ v)

    w = np.asarray(start, float).copy()
    value = objective(w)
    for _ in range(steps):
        p = expit(X @ w)
        gradient = X.T @ (weight * (y - p)) - ridge * w
        scale = weight * p * (1 - p)
        hessian = (X * scale[:, None]).T @ X + ridge * np.eye(len(w))
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        length = 1.0
        while length > 1e-4:  # Newton can overshoot badly on weighted, nearly separable data: halve the step
            candidate = w + length * step
            got = objective(candidate)
            if got >= value:
                w, improvement, value = candidate, got - value, got
                break
            length /= 2
        else:
            break
        if np.abs(length * step).max() < tol or improvement < 1e-10:
            break
    return w


def one_mixture(y, X, states, seed, iters=300, tol=1e-9):
    """One EM run of a mixture of `states` logistic GLMs with no dependence between trials."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.3, (states, X.shape[1]))
    w[:, -1] += rng.normal(0, 1.5, states)  # spread the biases, or the components start identical
    pi = np.full(states, 1 / states)
    last = -np.inf
    for _ in range(iters):
        logits = X @ w.T
        p = expit(np.where(y[:, None] == 1, logits, -logits))
        weighted = np.clip(p, 1e-12, None) * pi
        total = weighted.sum(1)
        gamma = weighted / total[:, None]
        value = float(np.log(total).mean())
        if value - last < tol:
            break
        last = value
        pi = gamma.mean(0)
        for k in range(states):  # weighted logistic regression: the M step of each component
            if gamma[:, k].sum() > 1e-6:
                # two Newton steps, not a full solve: generalised EM only needs the M step to improve the
                # objective, and solving it exactly every iteration costs several times as much for the same
                # optimum. The line search inside keeps each step safe.
                w[k] = weighted_logistic(y, X, gamma[:, k], w[k], steps=2)
    return w, pi, last


def fit_mixture(y, X, states=2, seed=0, starts=8):
    """
    The best of `starts` EM runs of the mixture: the GLM-HMM with the transitions removed.

    Every trial draws its component from the same fixed probabilities, so nothing is carried from one trial to
    the next. Returns (weights (states, regressors), mixing probabilities).

    Multi-start for the same reason the HMM needs it: one EM run finds a local optimum, and with one run the
    comparison would be between a well-started model and a badly started one.
    """
    best = None
    for start in range(starts):
        w, pi, value = one_mixture(y, X, states, seed * 1000 + start)
        if best is None or value > best[2]:
            best = (w, pi, value)
    return best[0], best[1]


def fit_lapse(y, X, seed=0, starts=4):
    """
    One GLM plus a lapse: with probability `lapse` the mouse answers at random, ignoring everything.

    The simplest thing that is *not* two modes. If it explains as much as the 2-component mixture, then the
    second component is a lapse rate and not a second way of doing the task.
    """
    best = None
    for start in range(starts):
        rng = np.random.default_rng(seed * 1000 + start)
        w, lapse = rng.normal(0, 0.3, X.shape[1]), float(rng.uniform(0.02, 0.3))
        last = -np.inf
        for _ in range(300):
            p = expit(np.where(y == 1, X @ w, -(X @ w)))
            attentive, lapsing = (1 - lapse) * np.clip(p, 1e-12, None), lapse * 0.5
            total = attentive + lapsing
            value = float(np.log(total).mean())
            if value - last < 1e-9:
                break
            last = value
            gamma = attentive / total  # P(this trial is not a lapse)
            lapse = float(1 - gamma.mean())
            w = weighted_logistic(y, X, gamma, w, steps=2)
        if best is None or last > best[2]:
            best = (w, lapse, last)
    return best


def lapse_log_likelihood(y, X, w, lapse):
    p = expit(np.where(y == 1, X @ w, -(X @ w)))
    return np.log(np.clip((1 - lapse) * p + lapse * 0.5, 1e-300, None))


def mixture_log_likelihood(y, X, w, pi):
    """Per-trial log-likelihood of the mixture: the same quantity the HMM reports, with no sequence information."""
    logits = X @ w.T
    p = expit(np.where(y[:, None] == 1, logits, -logits))
    return np.log(np.clip((np.clip(p, 1e-12, None) * pi).sum(1), 1e-300, None))


def responsibilities(y, X, w, pi):
    """P(component | this trial alone) for the mixture: it uses nothing from the trials around it."""
    logits = X @ w.T
    p = expit(np.where(y[:, None] == 1, logits, -logits))
    weighted = np.clip(p, 1e-12, None) * pi
    return weighted / weighted.sum(1, keepdims=True)


def mixture(mice=None):
    """
    The 2-state HMM against the same two GLMs with no sequence, on the same held-out sessions.

    The HMM side is read from `glmhmm_gain.parquet` (`glmhmm_gain.py`, the same folds and the same trials), so
    only the mixture is fitted here. Two things come out:

    - **Held out**, does the sequence buy anything over an independent mixture of the same two GLMs?
    - **Is the second component sticky in the data itself?** The mixture labels a trial from that trial alone, so
      the run lengths of its labels carry no smoothing from a transition matrix. If consecutive trials still land
      in the second component more often than its own share, the stickiness is in the behaviour, not in the model.
    """
    gain = pd.read_parquet(FOLDER / "glmhmm_gain.parquet").set_index("row")
    rows = []
    for mouse, y, X, sessions, trials in each_mouse(mice):
        row_ids = trials["row"].to_numpy()
        for fold, (train, test) in enumerate(GroupKFold(FOLDS).split(X, groups=sessions)):
            started = time.time()
            w, pi = fit_mixture(y[train], X[train], states=2, seed=0)
            order = np.argsort(w[:, 0])  # rank 1 = largest sound weight, as in states.py
            w, pi = w[order], pi[order]
            state = np.argmax(responsibilities(y[test], X[test], w, pi), axis=1)
            rows.append(pd.DataFrame({"subject": mouse, "fold": fold, "row": row_ids[test],
                                      "mixture_ll": mixture_log_likelihood(y[test], X[test], w, pi),
                                      "mixture_state": state + 1,
                                      "has_next": np.r_[sessions[test][1:] == sessions[test][:-1], False],
                                      "next_state": np.r_[state[1:], -1] + 1}))
            print(f"{mouse} fold {fold}: {time.time() - started:.0f}s", flush=True)
        print(f"{mouse}: done", flush=True)
    table = pd.concat(rows).set_index("row")
    table = table.join(gain[["ll1", "ll2", "ll3", "rank2", "certainty2"]], how="left")
    table.to_parquet(FOLDER / "glmhmm_mixture.parquet")
    per = table.groupby("subject")[["ll2", "mixture_ll", "ll1"]].mean()
    print("\nHeld-out log-likelihood per trial (nats): 2-state HMM, the independent mixture, and 1 state")
    print(per.assign(**{"HMM - mixture": per["ll2"] - per["mixture_ll"],
                        "mixture - 1 state": per["mixture_ll"] - per["ll1"]}).round(5).to_string())
    print(f"\nThe HMM beats the mixture in {(per['ll2'] > per['mixture_ll']).sum()} of {len(per)} mice, by "
          f"{(per['ll2'] - per['mixture_ll']).mean() / np.log(2):+.4f} bits per trial.")
    print(f"The mixture beats 1 state in {(per['mixture_ll'] > per['ll1']).sum()} of {len(per)} mice, by "
          f"{(per['mixture_ll'] - per['ll1']).mean() / np.log(2):+.4f} bits per trial.")
    print("\nStickiness measured from labels that cannot smooth (each trial labelled on its own).")
    print("Only trials with a next trial in the same session count, on both sides:")
    _with_next = table[table["has_next"]]
    for mouse, g in _with_next.groupby("subject"):
        share = (g["next_state"] == 2).mean()  # the baseline: how often any next trial is in component 2
        after2 = g.loc[g["mixture_state"].eq(2), "next_state"].eq(2).mean()
        after1 = g.loc[g["mixture_state"].eq(1), "next_state"].eq(2).mean()
        print(f"  {mouse}: after a component-2 trial the next one is in it {after2:.3f} of the time, after a "
              f"component-1 trial {after1:.3f}; overall {share:.3f} (independent: the three are equal)")


# ----------------------------------------------------------------------------- the other three tests


def each_mouse(mice=None):
    trials_all, low, high, _holds = for_kernels(*cached_load(PROJECT))
    names = sorted(trials_all["subject"].unique()) if mice is None else mice
    for mouse in names:
        which = np.flatnonzero(trials_all["subject"].eq(mouse).to_numpy())
        y, X, sessions = design(trials_all.iloc[which], low[which], high[which])
        yield mouse, y, X, sessions, trials_all.iloc[which]


def stay_probabilities(state, sessions, num_states):
    """P(the next trial is in the same state) for each state, within a session.

    An independent mixture gives the occupancy of the state itself; a sticky state gives much more.
    """
    same_session = sessions[1:] == sessions[:-1]
    out = np.full(num_states, np.nan)
    for k in range(num_states):
        here = (state[:-1] == k) & same_session
        if here.sum():
            out[k] = (state[1:][here] == k).mean()
    return out


def ordered(fit):
    """(weights, occupancy, state of each trial) with the states ordered by sound weight, as in states.py."""
    order = np.argsort(weights_of(fit)[:, 0])
    state = np.argmax(fit.smoothed_state_probs, 1)
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    return weights_of(fit)[order], np.bincount(rank[state], minlength=len(order)) / len(state), rank[state]


def seeds(mice=None):
    """The same 2-state fit from several seeds: do the weights and the labels agree?"""
    from glmhmmt import fit_glmhmm

    rows, agreements = [], []
    for mouse, y, X, sessions, _ in each_mouse(mice):
        labels = {}
        for seed in SEEDS:
            started = time.time()
            fit = fit_glmhmm(y=y, X=X, session_ids=sessions, num_states=2, num_classes=2, emission_names=NAMES,
                             n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=seed, verbose=False)
            w, occupancy, state = ordered(fit)
            labels[seed] = state
            for k in range(2):
                rows.append({"subject": mouse, "seed": seed, "state": k + 1, "occupancy": occupancy[k],
                             "log lik per trial": fit.log_likelihood_per_trial}
                            | dict(zip(NAMES, w[k])))
            print(f"{mouse} seed {seed}: {time.time() - started:.0f}s, ll {fit.log_likelihood_per_trial:.6f}",
                  flush=True)
            import jax
            jax.clear_caches()
        for a in SEEDS:
            for b in SEEDS:
                if a < b:
                    agreements.append({"subject": mouse, "a": a, "b": b,
                                       "same state": float((labels[a] == labels[b]).mean())})
    pd.DataFrame(rows).to_csv(FOLDER / "glmhmm_seeds.csv", index=False)
    pd.DataFrame(agreements).to_csv(FOLDER / "glmhmm_seed_agreement.csv", index=False)
    print("\nAgreement of the trial labels between seeds:")
    print(pd.DataFrame(agreements).groupby("subject")["same state"].agg(["min", "mean"]).round(4).to_string())


def halves(mice=None):
    """Fitted on the odd and on the even sessions: do the weights survive half the data?"""
    from glmhmmt import fit_glmhmm

    rows = []
    for mouse, y, X, sessions, _ in each_mouse(mice):
        for name, which in (("odd", sessions % 2 == 1), ("even", sessions % 2 == 0)):
            fit = fit_glmhmm(y=y[which], X=X[which], session_ids=sessions[which], num_states=2, num_classes=2,
                             emission_names=NAMES, n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=0,
                             verbose=False)
            w, occupancy, _ = ordered(fit)
            for k in range(2):
                rows.append({"subject": mouse, "half": name, "state": k + 1, "occupancy": occupancy[k]}
                            | dict(zip(NAMES, w[k])))
            import jax
            jax.clear_caches()
        print(f"{mouse}: done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(FOLDER / "glmhmm_halves.csv", index=False)
    wide = table.pivot_table(index=["subject", "state"], columns="half", values=NAMES + ["occupancy"])
    print("\nOdd against even sessions, correlation over the 9 mice x 2 states:")
    for name in NAMES + ["occupancy"]:
        print(f"  {name:26s} r = {wide[name]['odd'].corr(wide[name]['even']):+.3f}")


def recover(mice=None, seed=0):
    """Simulate from each mouse's own fitted 2-state parameters and fit it back."""
    from glmhmmt import fit_glmhmm

    rng = np.random.default_rng(seed)
    rows = []
    for mouse, y, X, sessions, _ in each_mouse(mice):
        fit = fit_glmhmm(y=y, X=X, session_ids=sessions, num_states=2, num_classes=2, emission_names=NAMES,
                         n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=0, verbose=False)
        true_w, occupancy, fitted_state = ordered(fit)
        stay = stay_probabilities(fitted_state, sessions, 2)
        # simulate the same number of trials, the same sessions and the same regressors as the real mouse
        state = np.empty(len(y), int)
        now = int(rng.random() < occupancy[1])
        for t in range(len(y)):
            if t and sessions[t] != sessions[t - 1]:
                now = int(rng.random() < occupancy[1])       # a new session starts from the occupancy
            elif t and rng.random() > stay[now]:
                now = 1 - now                                 # two states, so leaving means the other one
            state[t] = now
        p = expit((X * true_w[state]).sum(1))
        fake = (rng.random(len(y)) < p).astype(int)
        back = fit_glmhmm(y=fake, X=X, session_ids=sessions, num_states=2, num_classes=2, emission_names=NAMES,
                         n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=0, verbose=False)
        got_w, got_occupancy, got_state = ordered(back)
        for k in range(2):
            rows.append({"subject": mouse, "state": k + 1, "agreement": float((got_state == state).mean())}
                        | {f"true {n}": v for n, v in zip(NAMES, true_w[k])}
                        | {f"fitted {n}": v for n, v in zip(NAMES, got_w[k])})
        print(f"{mouse}: agreement {(got_state == state).mean():.3f}", flush=True)
        import jax
        jax.clear_caches()
    pd.DataFrame(rows).to_csv(FOLDER / "glmhmm_recover2.csv", index=False)


def fair(mice=None):
    """
    The HMM against the mixture again, with **both** sides properly multi-started.

    The first comparison (`mixture`) read the HMM from `glmhmm_gain.parquet`, which was fitted with 3 restarts,
    and gave the mixture a single EM run. The restart diagnostic then showed that 3 restarts leave about
    0.002 nats per trial on the table, which is more than the whole HMM-minus-mixture difference, so that
    comparison decided nothing. This one gives both sides `RESTARTS` starts on exactly the same folds.

    One file per mouse in `glmhmm_parts` (`fair_<mouse>.parquet`), so it can be resumed.
    """
    from glmhmmt import fit_glmhmm

    for mouse, y, X, sessions, trials in each_mouse(mice):
        out = PARTS / f"fair_{mouse}.parquet"
        if out.exists():
            print(f"{mouse}: already done", flush=True)
            continue
        row_ids = trials["row"].to_numpy()
        parts = []
        for fold, (train, test) in enumerate(GroupKFold(FOLDS).split(X, groups=sessions)):
            started = time.time()
            fit = fit_glmhmm(y=y[train], X=X[train], session_ids=sessions[train], num_states=2, num_classes=2,
                             emission_names=NAMES, n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=0,
                             verbose=False)
            probs = np.asarray(fit.model.predict_choice_probs_multisession(
                fit.fitted_params, y[test], X[test], sessions[test]))
            w, pi = fit_mixture(y[train], X[train], states=2, seed=0, starts=RESTARTS)
            parts.append(pd.DataFrame({
                "subject": mouse, "fold": fold, "row": row_ids[test],
                "hmm": np.log(np.clip(probs[np.arange(len(test)), y[test]], 1e-12, None)),
                "mixture": mixture_log_likelihood(y[test], X[test], w, pi)}))
            print(f"{mouse} fold {fold}: {time.time() - started:.0f}s", flush=True)
            import jax
            jax.clear_caches()
        PARTS.mkdir(exist_ok=True)
        pd.concat(parts).to_parquet(out, index=False)
    files = sorted(PARTS.glob("fair_*.parquet"))
    table = pd.concat([pd.read_parquet(f) for f in files])
    table.to_parquet(FOLDER / "glmhmm_fair.parquet", index=False)
    per = table.groupby("subject")[["hmm", "mixture"]].mean()
    per["difference"] = per["hmm"] - per["mixture"]
    print("\nHeld-out log-likelihood per trial (nats), both with the same number of starts:")
    print(per.round(5).to_string())
    from scipy.stats import wilcoxon
    print(f"\nThe HMM wins in {(per['difference'] > 0).sum()} of {len(per)} mice, by "
          f"{per['difference'].mean() / np.log(2):+.4f} bits per trial, p = "
          f"{wilcoxon(per['difference']).pvalue:.4f}")


def components(mice=None, upto=5):
    """
    Held out: 1 to `upto` mixture components, and one GLM with a lapse rate.

    The question this answers (the user, 16 December): if a mixture may pick whichever component suits a trial,
    does adding components keep improving? It may not, because the mixture **never picks**: it predicts with the
    weighted average of its components, `sum_k pi_k p_k(choice)`, which is one probability distribution over the
    two choices and must sum to 1. Extra components can only move that average, and out of sample they
    eventually move it the wrong way. The curve below is where that happens.

    The lapse model is the control in the other direction: one GLM plus "with probability lapse, answer at
    random". If it matches the 2-component mixture, there are not two ways of doing the task, there is one way
    plus inattention.
    """
    rows = []
    for mouse, y, X, sessions, trials in each_mouse(mice):
        for fold, (train, test) in enumerate(GroupKFold(FOLDS).split(X, groups=sessions)):
            started = time.time()
            for k in range(1, upto + 1):
                w, pi = fit_mixture(y[train], X[train], states=k, seed=0)
                rows.append({"subject": mouse, "fold": fold, "model": f"{k} components",
                             "held_out": float(mixture_log_likelihood(y[test], X[test], w, pi).mean()),
                             "parameters": k * X.shape[1] + (k - 1)})
            w, lapse, _ = fit_lapse(y[train], X[train], seed=0)
            rows.append({"subject": mouse, "fold": fold, "model": "1 GLM + lapse",
                         "held_out": float(lapse_log_likelihood(y[test], X[test], w, lapse).mean()),
                         "parameters": X.shape[1] + 1, "lapse": lapse})
            print(f"{mouse} fold {fold}: {time.time() - started:.0f}s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(FOLDER / "glmhmm_components.csv", index=False)
    per = table.pivot_table(index="subject", columns="model", values="held_out")
    base = per["1 components"]
    print("\nHeld-out log-likelihood per trial, over 1 component (nats):")
    print(per.sub(base, axis=0).round(5).to_string())
    print("\nmean over the mice:")
    print(per.sub(base, axis=0).mean().round(5).to_string())
    return table


def restarts(mice=None, many=30):
    """
    How many restarts this fit actually needs, and whether EM has converged.

    `fit_glmhmm` reports the final objective of **every** restart through its `progress_callback`, so one fit with
    many restarts says how often each optimum is reached. From the share of restarts that reach the best one,
    `restarts for 99%` is how many are needed to find it at least once with probability 0.99. The EM trace of the
    best restart (`log_probability`) says whether `num_iters` is enough: if the last steps are still climbing, it
    is not.
    """
    from glmhmmt import fit_glmhmm

    rows = []
    for mouse, y, X, sessions, _ in each_mouse(mice):
        for states in (2, 3):
            found = []
            fit = fit_glmhmm(
                y=y, X=X, session_ids=sessions, num_states=states, num_classes=2, emission_names=NAMES,
                n_restarts=many, num_iters=ITERS, cv_folds=0, seed=0, verbose=False,
                progress_callback=lambda event: (found.append(event["log_prob"])
                                                 if event.get("event") == "restart_complete" else None))
            found = np.array(found) / len(y)  # per trial, so the numbers are comparable to everything else
            best = found.max()
            # "the same optimum" within 1e-4 nats per trial: well under the differences this project argues about
            # (the step from 2 to 3 states is 0.003), so restarts counted as equal here are equal for our purposes
            share = float(np.mean(found > best - TOLERANCE))
            trace = np.asarray(fit.log_probability) / len(y)
            rows.append({"subject": mouse, "states": states, "restarts": many, "best": best,
                         "worst": found.min(), "spread": best - found.min(), "reached the best": share,
                         "restarts for 99%": int(np.ceil(np.log(0.01) / np.log(1 - share))) if share < 1 else 1,
                         "last EM step": float(trace[-1] - trace[-2]) if len(trace) > 1 else np.nan,
                         "EM iterations": len(trace)}
                        | {f"restart {i + 1}": v for i, v in enumerate(found)})  # keep them all
            print(f"{mouse} {states} states: best {best:.6f}, spread to the worst {best - found.min():.2e}, "
                  f"{share:.0%} of {many} restarts within {TOLERANCE:g}, last EM step "
                  f"{rows[-1]['last EM step']:.2e}", flush=True)
            import jax
            jax.clear_caches()
    table = pd.DataFrame(rows)
    table.to_csv(FOLDER / "glmhmm_restarts.csv", index=False)
    print("\n" + table.round(6).to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "mixture"
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    {"mixture": mixture, "seeds": seeds, "halves": halves, "recover": recover,
     "restarts": restarts, "components": components, "fair": fair}[which](names)
