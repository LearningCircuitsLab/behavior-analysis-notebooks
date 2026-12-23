"""
Which model explains the choices best? Every candidate, fitted and scored by the same code.

    python model_zoo.py sessions               # draw the development mice and fix the sessions (once)
    python model_zoo.py run glm mix2 hmm2      # fit and score models on the development set
    python model_zoo.py run hmm2 --confirm     # the confirmation mice: only once the protocol is frozen
    python model_zoo.py run hmm2 --all         # the 18 mice of the main dataset, all their sessions

Every fit is saved when it ends: the same command again goes on from there (delete the folder of parts to start anew).

Use the `glmhmm_claude` environment. Run `model_checks.py` after every change to this file. The protocol (what counts
as better, and which mice are for what) is in PLAN.md, section 7.

All the models are the same model with pieces taken away, so they share one fit and one score:

    P(left on trial t) = sum over components k of  P(component k on trial t) x logistic(weights_k . regressors_t)

- `glm`: one component.
- `lapse`: two components, and the second one has all its weights fixed at 0 (a coin flip).
- `lapse_side`: the same, but the second component has a free bias: it can prefer a side.
- `lapse_history`: its weights of the last choice (rewarded or not) are free as well. None of the three hears the tones.
- `mixK`: K components. P(component) is the same on every trial.
- `hmmK`: K components. P(component) depends on the component of the trial before, inferred from the past choices.

A mixture is an HMM whose transition matrix has all its rows equal, and that is how it is computed here. The two
therefore get the same starting weights, the same number of starts, the same penalty and the same stopping rule.
"""

import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import NamedTuple

from common import FOLDER, cached_load, for_kernels  # first: it sets one thread per process, before numpy

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

# The main dataset: the hard version of the task (sessions with medium and hard trials), in the mice of the three cohorts
# that do it well and stably. The mice that changed for months are used from SINCE on; the others only had a few weeks of
# it, and all of them are used. NUO059 (still learning) and NUO062 (getting worse) are left out for now.
SINCE = "2026-09-16"
GAD2, UNILATERAL, FREQUENCY = "COT_cannula_GAD2_data", "COT_unilateral_sound_data", "frequency_vs_locationPureTone_data"
MAIN = {  # mouse: (project, first day)
    **{m: (GAD2, SINCE) for m in ("NUO057", "NUO058", "NUO060", "NUO061", "NUO063", "NUO064", "NUO065")},
    **{m: (UNILATERAL, SINCE) for m in ("ACV023", "ACV029", "ACV031")},
    **{m: (UNILATERAL, "2026-07-29") for m in ("ACV024", "ACV028", "ACV030", "ACV033")},
    **{m: (FREQUENCY, "2026-11-01") for m in ("NUO066", "NUO068", "NUO069", "NUO070")},
}
# The development mice are drawn at random, once, with this seed; the others are for confirmation. In a development
# mouse with many trials, one session in two, from the first to the last, so that the sample covers the whole period.
DRAWN, DRAW_SEED, MANY = 5, 20261217, 20_000
SESSIONS = FOLDER / "model_sessions.csv"

TRACES = (2, 100)  # time constants of the traces of the previous choices, in trials
NAMES = ["log low tones", "log high tones", "last choice rewarded", "last choice not rewarded",
         *(f"trace, {tau} trials" for tau in TRACES), "bias"]

FOLDS = 5
STARTS = 100  # equal for all the models: with 30, the best fit of 4 components was sometimes found only once
# EM alone needs about 1000 iterations here (16 December): it gets close fast, and then creeps. So a few iterations
# of EM, and then L-BFGS on the same objective until it is flat.
EM_ITERS, MAX_ITERS = 20, 2000
RIDGE = 2e-4  # the penalty on the weights of glmhmmt (1e-4 x the sum of squares)
PSEUDO = 1.0  # one extra count in each probability, so that none is exactly 0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def main_dataset():
    """(trials, low, high) of the sessions of MAIN with medium and hard trials, with the trials that the kernels use."""
    parts = []
    for project in dict.fromkeys(p for p, _ in MAIN.values()):
        trials, low, high, _ = for_kernels(*cached_load(project))
        first = trials["subject"].astype(str).map({m: d for m, (p, d) in MAIN.items() if p == project})
        keep = first.notna() & (pd.to_datetime(trials["date"]) >= pd.to_datetime(first))
        for difficulty in ("medium", "hard"):
            keep &= trials["difficulty"].eq(difficulty).groupby(trials["session_key"]).transform("any")
        keep = keep.to_numpy()
        parts.append((trials[keep], low[keep], high[keep]))
    return (pd.concat([p[0] for p in parts], ignore_index=True), *(np.concatenate([p[k] for p in parts]) for k in (1, 2)))


def write_sessions():
    """
    Draw the development mice and fix the role of every session of the main dataset in a file, so that they stay the
    same if the dataset is rebuilt. Roles: development, confirmation, or spare (the other half of a development mouse).
    """
    if SESSIONS.exists():
        raise SystemExit(f"{SESSIONS} exists already: the sessions are fixed. Delete it by hand to change them.")
    trials, _, _ = main_dataset()
    drawn = set(np.random.default_rng(DRAW_SEED).choice(sorted(MAIN), DRAWN, replace=False))
    table = (trials.groupby(["subject", "session_key"], observed=True)
             .agg(project=("project", "first"), date=("date", "min"), trials=("row", "size"))
             .reset_index().sort_values(["subject", "date"]))
    table["role"] = np.where(table["subject"].isin(drawn), "development", "confirmation")
    by_mouse = table.groupby("subject", observed=True)
    odd = by_mouse.cumcount() % 2 == 1
    table.loc[table["subject"].isin(drawn) & odd & (by_mouse["trials"].transform("sum") > MANY), "role"] = "spare"
    table.to_csv(SESSIONS, index=False)
    print(table.groupby(["role", "project", "subject"], observed=True)["trials"].agg(["size", "sum"]).to_string())
    print(table.groupby("role")["trials"].agg(["size", "sum"]), f"-> {SESSIONS}")


def trace(now, new, trials_back):
    """
    Running sum of `now` over the trials before the last one, fading with a time constant of `trials_back` trials.

    `now` is the value of the last trial (lag 1); the trace starts at lag 2, and from zero in each session.
    """
    out, fade = np.zeros(len(now)), np.exp(-1 / trials_back)
    for t in range(1, len(now)):
        out[t] = 0 if new[t] else fade * out[t - 1] + now[t - 1]
    return out


def regressors(trials, low, high, sessions):
    """
    What every model gets, as chosen with the plain GLM in `choice_regressors.py` (trials x NAMES).

    The response to the tones is curved (the first tones count more), and the log of their number follows it with one
    weight per band. With straight lines, a second component only repairs the curve. The history is the last trial, and
    a fast and a slow trace of the choices before it.
    """
    choice = trials["choice_1"].fillna(0).to_numpy(float)
    rewarded = trials["reward_1"].fillna(False).to_numpy(bool)
    new = session_starts(sessions)
    return np.c_[np.log1p(low.sum(1)), np.log1p(high.sum(1)),
                 np.where(rewarded, choice, 0), np.where(rewarded, 0, choice),
                 *(trace(choice, new, tau)[:, None] for tau in TRACES), np.ones(len(trials))]


def mouse_trials(which="development"):
    """{mouse: (trials, low, high)} of the development sessions, of the "confirmation" ones, or of "all" of them."""
    trials, low, high = main_dataset()
    fixed = pd.read_csv(SESSIONS, dtype=str)
    if which != "all":
        fixed = fixed[fixed["role"].eq(which)]
    keep = pd.MultiIndex.from_frame(trials[["subject", "session_key"]].astype(str)).isin(
        pd.MultiIndex.from_frame(fixed[["subject", "session_key"]]))
    groups = {mouse: np.flatnonzero(keep & trials["subject"].eq(mouse).to_numpy())
              for mouse in sorted(fixed["subject"].unique())}
    return {mouse: (trials.iloc[i], low[i], high[i]) for mouse, i in groups.items()}


def mice_data(which="development"):
    """{mouse: (y, X, sessions, row)} of the same trials."""
    out = {}
    for mouse, (these, low, high) in mouse_trials(which).items():
        sessions = pd.factorize(these["session_key"])[0]
        out[mouse] = (these["first_choice"].eq("left").to_numpy().astype(int),
                      regressors(these, low, high, sessions), sessions, these["row"].to_numpy())
    return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class Spec(NamedTuple):
    states: int
    sequence: bool  # does the component depend on the component of the trial before?
    lapse: tuple | None  # the columns that the last component can use, if it is a lapse: () is a coin flip
    lapse_sd: float | None = None  # SD of the penalty on the lapse weights; None: RIDGE, as on every other weight


# the last choice and the bias: the same positions in `regressors` and in the smaller model of the checks
LAPSES = {"lapse": (), "lapse_side": (-1,), "lapse_history": (2, 3, -1)}


class Fitted(NamedTuple):
    weights: np.ndarray  # components x regressors, the steepest for the first low tones first
    first: np.ndarray  # P(component) in the first trial of a session
    transitions: np.ndarray  # P(component now | component before); equal rows in a mixture
    value: float  # log-likelihood plus the penalties, per trial: what the fit maximises
    starts: np.ndarray  # the same for every start, to see whether there were enough
    iterations: np.ndarray  # of L-BFGS
    converged: np.ndarray


def spec_of(name):
    """
    The model behind a name. A lapse may carry its own penalty: `lapse_history@2` is the base model, whose lapse
    weights are penalised with SD 2 (PLAN.md, section 7) instead of the RIDGE that every other weight gets.
    """
    name, _, sd = name.partition("@")
    sd = float(sd) if sd else None
    if name == "glm":
        return Spec(1, False, None)
    if name in LAPSES:
        return Spec(2, False, LAPSES[name], sd)
    if sd is not None:
        raise ValueError("only a lapse can have its own penalty")
    found = re.fullmatch(r"(mix|hmm)([2-9])", name)
    if not found:
        raise ValueError(f"unknown model: {name}")
    return Spec(int(found[2]), found[1] == "hmm", None)


def penalty_of(spec, d):
    """
    How hard each weight is pulled towards 0 (components x regressors): the precision of a Gaussian prior on it.

    Every weight gets RIDGE, which is what glmhmmt uses and is so weak that it only keeps the fit from running away.
    The weights of a lapse may get their own, stronger penalty: a lapse is a few trials, so without one its weights
    are decided by a handful of them and the fit has many near-equal optima.
    """
    pen = np.full((spec.states, d), RIDGE)
    if spec.lapse is not None and spec.lapse_sd is not None:
        pen[-1, np.arange(d)[list(spec.lapse)]] = spec.lapse_sd ** -2
    return pen


def columns_of(spec, d):
    """The columns that each component can use; its other weights are 0."""
    columns = [np.arange(d)] * spec.states
    if spec.lapse is not None:
        columns[-1] = np.arange(d)[list(spec.lapse)]
    return columns


def session_starts(sessions):
    """True in the first trial of each session (the trials of a session must be together)."""
    new = np.r_[True, sessions[1:] != sessions[:-1]]
    if new.sum() != len(np.unique(sessions)):
        raise ValueError("the trials of a session are not together")
    return new


@njit(cache=True)
def _log_choice(y, X, w):
    """log P(the choice made | component), trials x components."""
    out = np.empty((len(y), len(w)))
    for t in range(len(y)):
        for k in range(len(w)):
            z = 0.0
            for j in range(X.shape[1]):
                z += X[t, j] * w[k, j]
            if y[t] == 0:
                z = -z
            out[t, k] = -np.log1p(np.exp(-z)) if z > 0 else z - np.log1p(np.exp(z))
    return out


@njit(cache=True)
def _forward(log_choice, new, first, transitions):
    """P(component | the trials before), P(component | and this one), and the log-likelihood of each trial."""
    n, K = log_choice.shape
    before, after, ll = np.empty((n, K)), np.empty((n, K)), np.empty(n)
    for t in range(n):
        top, total = -np.inf, 0.0
        for k in range(K):
            if new[t]:
                before[t, k] = first[k]
            else:
                before[t, k] = 0.0
                for i in range(K):
                    before[t, k] += after[t - 1, i] * transitions[i, k]
            # in logs, relative to the largest of both together: with extreme weights the component that explains the
            # choice can be one that is almost impossible, and the others would all round to 0
            after[t, k] = np.log(before[t, k]) + log_choice[t, k] if before[t, k] > 0 else -np.inf
            top = max(top, after[t, k])
        for k in range(K):
            after[t, k] = np.exp(after[t, k] - top)
            total += after[t, k]
        for k in range(K):
            after[t, k] /= total
        ll[t] = np.log(total) + top
    return before, after, ll


@njit(cache=True)
def _backward(before, after, new, transitions):
    """P(component | the whole session), and the expected number of each transition."""
    n, K = after.shape
    smooth, counts = after.copy(), np.zeros((K, K))
    for t in range(n - 2, -1, -1):
        if new[t + 1]:
            continue
        for i in range(K):
            total = 0.0
            for j in range(K):
                if before[t + 1, j] > 0:
                    both = after[t, i] * transitions[i, j] * smooth[t + 1, j] / before[t + 1, j]
                    counts[i, j] += both
                    total += both
            smooth[t, i] = total
    return smooth, counts


@njit(cache=True)
def _objective(y, X, share, w, pen):
    total = 0.0
    for t in range(len(y)):
        z = 0.0
        for j in range(len(w)):
            z += X[t, j] * w[j]
        if y[t] == 0:
            z = -z
        total += share[t] * (-np.log1p(np.exp(-z)) if z > 0 else z - np.log1p(np.exp(z)))
    return total - 0.5 * np.sum(pen * w * w)


@njit(cache=True)
def _newton(y, X, share, w, pen, steps):
    """Weighted logistic regression: Newton steps from w, halved until they do not make the objective worse."""
    d = len(w)
    value = _objective(y, X, share, w, pen)
    for _ in range(steps):
        gradient, hessian = -pen * w, np.diag(pen)
        for t in range(len(y)):
            z = 0.0
            for j in range(d):
                z += X[t, j] * w[j]
            p = 1 / (1 + np.exp(-z))
            a, b = share[t] * (y[t] - p), share[t] * p * (1 - p)
            for j in range(d):
                gradient[j] += a * X[t, j]
                for m in range(d):
                    hessian[j, m] += b * X[t, j] * X[t, m]
        step, length, better = np.linalg.solve(hessian, gradient), 1.0, False
        while length > 1e-6:
            candidate = w + length * step
            got = _objective(y, X, share, candidate, pen)
            if got >= value:
                better = got - value > 1e-10
                w, value = candidate, got
                break
            length /= 2
        if not better:
            break
    return w


@njit(cache=True)
def _em(y, X, new, w, first, transitions, sequence, last, pen, max_iters, tolerance):
    """One run of EM. `last`: the columns that the last component can use. Returns the parameters and the value after each iteration, which must never go down."""
    n, K = len(y), len(w)
    X_last = np.empty((n, len(last)))
    for j in range(len(last)):
        X_last[:, j] = X[:, last[j]]
    values = np.empty(max_iters)
    for iteration in range(max_iters):
        before, after, ll = _forward(_log_choice(y, X, w), new, first, transitions)
        values[iteration] = ll.sum() - 0.5 * np.sum(pen * w * w) + PSEUDO * np.sum(np.log(first))
        if sequence:
            values[iteration] += PSEUDO * np.sum(np.log(transitions))
        values[iteration] /= n
        if iteration and values[iteration] - values[iteration - 1] < tolerance:
            break
        if iteration == max_iters - 1:
            break
        if sequence:
            share, counts = _backward(before, after, new, transitions)
            first = np.full(K, PSEUDO)
            for t in range(n):
                if new[t]:
                    first += share[t]
            first /= first.sum()
            transitions = counts + PSEUDO
            for i in range(K):
                transitions[i] /= transitions[i].sum()
        else:
            share = after
            first = np.full(K, PSEUDO)
            for t in range(n):
                first += share[t]
            first /= first.sum()
            transitions = np.empty((K, K))
            for i in range(K):
                transitions[i] = first
        w = w.copy()
        for k in range(K if len(last) == X.shape[1] else K - 1):
            # with one component there is nothing to alternate with: solve it in one go
            w[k] = _newton(y, X, share[:, k].copy(), w[k].copy(), pen[k].copy(), 2 if K > 1 else 50)
        if 0 < len(last) < X.shape[1]:
            w[K - 1][last] = _newton(y, X_last, share[:, K - 1].copy(), w[K - 1][last].copy(),
                                     pen[K - 1][last].copy(), 2)
    return w, first, transitions, values[: iteration + 1]


def weights_from(parameters, spec, scales, d):
    """The weights (components x regressors) from the vector of the optimiser, and how many of its numbers they take."""
    w, at = np.zeros((spec.states, d)), 0
    for k, (columns, scale) in enumerate(zip(columns_of(spec, d), scales)):
        w[k, columns] = parameters[at : at + len(columns)] @ scale
        at += len(columns)
    return w, at


def objective(parameters, y, X, new, spec, scales, pen):
    """
    Minus what EM maximises, per trial, and its gradient (from the expected counts of one forward-backward pass).

    The parameters in one vector: the weights in the units of `units`, then the log of the
    probabilities (each row up to a constant). It starts from any point, so EM can hand over to it.
    """
    n, K, d = len(y), spec.states, X.shape[1]
    w, used = weights_from(parameters, spec, scales, d)
    logs = parameters[used:].reshape(-1, K)
    logs = logs - np.logaddexp.reduce(logs, axis=1, keepdims=True)
    rows = np.exp(logs)  # the first trial, and then one row per component if there is a sequence
    first, transitions = rows[0], rows[1:] if spec.sequence else np.repeat(rows, K, axis=0)
    log_choice = _log_choice(y, X, w)
    before, after, ll = _forward(log_choice, new, first, transitions)
    if spec.sequence:
        share, counts = _backward(before, after, new, transitions)
        counts = np.vstack([share[new].sum(0), counts]) + PSEUDO
    else:
        share = after
        counts = share.sum(0, keepdims=True) + PSEUDO
    value = ll.sum() - 0.5 * np.sum(pen * w**2) + PSEUDO * logs.sum()
    error = y[:, None] - 1 / (1 + np.exp(-np.clip(X @ w.T, -500, 500)))
    slopes = (share * error).T @ X - pen * w
    to_weights = np.concatenate([slopes[k, columns] @ scale.T
                                 for k, (columns, scale) in enumerate(zip(columns_of(spec, d), scales))])
    to_logs = counts - counts.sum(1, keepdims=True) * rows
    return -value / n, -np.r_[to_weights, to_logs.ravel()] / n


def one_start(y, X, new, spec, seed, start, pen, max_iters=MAX_ITERS):
    """EM and then L-BFGS from one starting point. Returns (weights, first, transitions, value, iterations, flat?)."""
    w, first, transitions, _ = _em(y, X, new, *starting_point(X, spec, seed, start), spec.sequence,
                                   columns_of(spec, X.shape[1])[-1], pen, EM_ITERS, 0.0)
    columns, scales = columns_of(spec, X.shape[1]), units_of(spec, X)
    begin = np.concatenate([np.linalg.solve(scale.T, w[k, c]) for k, (c, scale) in enumerate(zip(columns, scales))])
    rows = np.vstack([first, transitions]) if spec.sequence else first[None]
    found = minimize(objective, np.r_[begin, np.log(rows).ravel()], jac=True, method="L-BFGS-B",
                     args=(y, X, new, spec, scales, pen), options={"maxiter": max_iters, "maxfun": 2 * max_iters,
                                                              "maxcor": 20, "ftol": 1e-13, "gtol": 1e-7})
    w, used = weights_from(found.x, spec, scales, X.shape[1])
    logs = found.x[used:].reshape(-1, spec.states)
    rows = np.exp(logs - np.logaddexp.reduce(logs, axis=1, keepdims=True))
    transitions = rows[1:] if spec.sequence else np.repeat(rows, spec.states, axis=0)
    return w, rows[0], transitions, -found.fun, found.nit, np.abs(found.jac).max() < 1e-5


def units(X):
    """
    Units of the weights in which the regressors have size 1 and do not overlap: weights = in these units @ units.

    The pieces of the tone response overlap a lot, and in their own units the optimiser would creep.
    """
    return np.linalg.inv(np.linalg.cholesky(X.T @ X / len(X)))


def units_of(spec, X):
    """The units of each component, for the regressors that it can use."""
    full = units(X)
    return [full if len(c) == X.shape[1] else units(X[:, c]) for c in columns_of(spec, X.shape[1])]


def starting_point(X, spec, seed, start):
    """Starting values. The same weights for `mixK` and `hmmK`: only the transitions differ."""
    rng = np.random.default_rng([seed, start, spec.states])
    w = rng.normal(0, 2 / np.sqrt(X.shape[1]), (spec.states, X.shape[1])) @ units(X)
    if spec.lapse is not None:
        last = columns_of(spec, X.shape[1])[-1]
        w[-1] = 0
        w[-1, last] = rng.normal(0, 1, len(last)) @ units(X[:, last])
    first = np.full(spec.states, 1 / spec.states)
    stay = rng.uniform(0, 0.98) if spec.sequence else 0.0  # from independent trials to long states
    return w, first, stay * np.eye(spec.states) + (1 - stay) * first


def fit(name, y, X, sessions, seed=0, starts=STARTS, max_iters=MAX_ITERS):
    """The best of `starts` starting points, for any model."""
    spec, new = spec_of(name), session_starts(sessions)
    y, X = np.asarray(y, np.int64), np.ascontiguousarray(X, float)
    pen = penalty_of(spec, X.shape[1])
    runs = [one_start(y, X, new, spec, seed, s, pen, max_iters)
            for s in range(1 if spec.states == 1 else starts)]  # one component has a single optimum
    final = np.array([run[3] for run in runs])
    w, first, transitions = runs[int(np.argmax(final))][:3]
    order = np.argsort(w[:, 0])  # low tones push to the right: the most negative weight is the steepest
    if spec.lapse is not None:  # the lapse always last
        order = np.arange(spec.states)
    return Fitted(w[order], first[order], transitions[np.ix_(order, order)], float(final.max()), final,
                  np.array([run[4] for run in runs]), np.array([run[5] for run in runs]))


def predict(fitted, y, X, sessions):
    """
    P(right), P(left) of each trial (trials x 2) from its regressors and the trials before it, for any model.

    The choice of the trial itself is only used for the trials after it.
    """
    y, X = np.asarray(y, np.int64), np.ascontiguousarray(X, float)
    before, _, _ = _forward(_log_choice(y, X, fitted.weights), session_starts(sessions), fitted.first,
                            fitted.transitions)
    # each side on its own, and not one as 1 minus the other, so that the sum is a real check
    return np.stack([(before * np.exp(_log_choice(np.full(len(y), side), X, fitted.weights))).sum(1)
                     for side in (0, 1)], axis=1)


def score(probabilities, y):
    """log P(the choice made) of each trial, in bits. It refuses anything that is not a probability."""
    if not np.allclose(probabilities.sum(1), 1, atol=1e-9) or (probabilities < 0).any():
        raise ValueError("the predictions do not add up to 1 over the two choices")
    return np.log2(probabilities[np.arange(len(y)), y])


# ---------------------------------------------------------------------------
# Running the models
# ---------------------------------------------------------------------------
def one_fold(job):
    """Fit one model on the training sessions of one fold, score the others, and save both."""
    name, mouse, fold, (y, X, sessions, row), starts, part = job
    train, test = list(GroupKFold(FOLDS).split(X, groups=sessions))[fold]
    began = time.time()
    fitted = fit(name, y[train], X[train], sessions[train], starts=starts)
    bits = score(predict(fitted, y[test], X[test], sessions[test]), y[test])
    what = {"model": name, "subject": mouse, "fold": fold}
    done = (pd.DataFrame({**what, "row": row[test], "bits": bits}),
            {**what, "seconds": time.time() - began, "best": fitted.value, "most iterations": fitted.iterations.max(),
             "converged": fitted.converged.mean(), "starts": fitted.starts.tolist(), "weights": fitted.weights.tolist(),
             "first": fitted.first.tolist(), "transitions": fitted.transitions.tolist()})
    unfinished = part.with_suffix(".tmp")  # renamed only when it is complete, in case the computer stops
    pd.to_pickle(done, unfinished)
    unfinished.replace(part)
    return done


def run(names, which="development", starts=STARTS, workers=4, only=None):
    """
    Held-out bits of every trial for each model, and what each fit did. `only`: folds to run (None: all).

    Each fit is saved in a folder of parts, and the ones that are there already are not done again.
    """
    data, parts = mice_data(which), FOLDER / f"model_{which}_parts"
    parts.mkdir(exist_ok=True)
    jobs = [(name, mouse, fold, data[mouse], starts, parts / f"{name}_{mouse}_{fold}_{starts}.pkl")
            for name in names for mouse in data for fold in (range(FOLDS) if only is None else only)]
    left = [job for job in jobs if not job[-1].exists()]
    print(f"{len(jobs)} fits, {len(jobs) - len(left)} of them done before", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(one_fold, job) for job in left]), 1):
            fitted = future.result()[1]
            print(f"{time.strftime('%H:%M')} {k}/{len(left)} {fitted['model']} {fitted['subject']} "
                  f"fold {fitted['fold']}: {fitted['seconds']:.0f}s", flush=True)
    done = [pd.read_pickle(job[-1]) for job in jobs]
    return pd.concat([d[0] for d in done], ignore_index=True), pd.DataFrame([d[1] for d in done])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["sessions", "run"])
    parser.add_argument("models", nargs="*")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--confirm", action="store_true", help="the confirmation mice: only with a frozen protocol")
    group.add_argument("--all", action="store_true", help="the 18 mice, all their sessions")
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--folds", type=int, nargs="*", help="only these folds (to time the models)")
    args = parser.parse_args()
    if args.what == "sessions":
        write_sessions()
    else:
        which = "all" if args.all else "confirmation" if args.confirm else "development"
        bits, fits = run(args.models, which, args.starts, args.workers, args.folds)
        if args.folds is None:  # a partial run must not replace a complete one
            bits.to_parquet(FOLDER / f"model_{which}_bits.parquet", index=False)
            fits.to_parquet(FOLDER / f"model_{which}_fits.parquet", index=False)
        print(fits.groupby("model", sort=False).agg({"seconds": "max", "most iterations": "max", "converged": "min"})
              .round(2).to_string())
        print(bits.groupby(["model", "subject"], sort=False)["bits"].mean().unstack("model").round(5).to_string())
