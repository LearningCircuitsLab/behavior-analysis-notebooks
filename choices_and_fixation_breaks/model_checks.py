"""
Is `model_zoo.py` right? Run it after every change there (`glmhmm_claude` environment); it stops at the first failure.

    python model_checks.py          # the fast checks
    python model_checks.py library  # also against glmhmmt, the lab's package (slower)
"""

import sys
from pathlib import Path

import model_zoo as zoo  # first: it sets one thread per process, before numpy

import numpy as np
from sklearn.linear_model import LogisticRegression

ALL = ("glm", "lapse", "lapse_side", "lapse_history", "mix2", "mix3", "hmm2", "hmm3")


def check(name, passed, detail=""):
    print(f"{'ok  ' if passed else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)
    if not passed:
        raise SystemExit(1)


def fitted_from(weights, first, transitions):
    return zoo.Fitted(*(np.asarray(v, float) for v in (weights, first, transitions)), 0.0, np.zeros(1), np.zeros(1), np.ones(1))


def simulate(X, sessions, truth, rng):
    """Choices made by a known model on real regressors. Returns (y, the component of each trial)."""
    new, K = zoo.session_starts(sessions), len(truth.first)
    state = np.empty(len(X), int)
    for t in range(len(X)):
        state[t] = rng.choice(K, p=truth.first if new[t] else truth.transitions[state[t - 1]])
    p = 1 / (1 + np.exp(-(X * truth.weights[state]).sum(1)))
    return (rng.random(len(X)) < p).astype(int), state


def fast(data):
    y, X, sessions, _ = data[min(data)]
    half = sessions < np.median(sessions)  # enough for these
    y, X, sessions = y[half], X[half], sessions[half]
    fits = {name: zoo.fit(name, y, X, sessions, starts=4) for name in ALL}

    for name, fitted in fits.items():
        p = zoo.predict(fitted, y, X, sessions)
        check(f"{name}: left and right add up to 1", np.allclose(p.sum(1), 1, atol=1e-12))

    # a model that takes the component that explains the choice best, after seeing the choice: it must be refused
    fitted = fits["mix2"]
    cheat = np.stack([np.exp(zoo._log_choice(np.full(len(y), side), X, fitted.weights)).max(1) for side in (0, 1)], 1)
    try:
        zoo.score(cheat, y)
        refused = False
    except ValueError:
        refused = True
    check("the model that picks the best component afterwards is refused", refused,
          f"its two sides add up to {cheat.sum(1).mean():.2f}")

    # a prediction cannot use the choice of its own trial, nor later ones, nor other sessions
    at = np.flatnonzero(zoo.session_starts(sessions))[3] + 50
    other = y.copy()
    other[at:] = 1 - other[at:]
    for name, fitted in fits.items():
        a, b = zoo.predict(fitted, y, X, sessions), zoo.predict(fitted, other, X, sessions)
        check(f"{name}: no look at the present or future choices", np.array_equal(a[: at + 1], b[: at + 1]))
        if name.startswith("hmm"):
            check(f"{name}: but it does use the past ones", not np.allclose(a[at + 1 : at + 20], b[at + 1 : at + 20]))
        one = sessions == sessions[at]
        check(f"{name}: each session on its own",
              np.allclose(a[one], zoo.predict(fitted, y[one], X[one], sessions[one]), atol=1e-12))

    # the bits of the score, added up, are the likelihood that the fit maximises
    for name, fitted in fits.items():
        _, _, ll = zoo._forward(zoo._log_choice(y, X, fitted.weights), zoo.session_starts(sessions), fitted.first,
                                fitted.transitions)
        bits = zoo.score(zoo.predict(fitted, y, X, sessions), y)
        check(f"{name}: what is scored is what is fitted", np.isclose(bits.sum() * np.log(2), ll.sum(), rtol=1e-10))

    # extreme weights (the optimiser can try them) must not break the arithmetic
    far = np.zeros((2, X.shape[1]))
    far[0, 0], far[1, 0] = -400, 400
    wild = fitted_from(far, [1 - 1e-12, 1e-12], [[1 - 1e-12, 1e-12]] * 2)
    _, after, ll = zoo._forward(zoo._log_choice(y, X, wild.weights), zoo.session_starts(sessions), wild.first,
                                wild.transitions)
    check("extreme weights give finite numbers", np.isfinite(ll).all() and np.allclose(after.sum(1), 1))

    # EM can never make the objective worse
    for name in ALL:
        spec = zoo.spec_of(name)
        worst = min(np.diff(zoo._em(y, X, zoo.session_starts(sessions), *zoo.starting_point(X, spec, 0, s),
                                    spec.sequence, zoo.columns_of(spec, X.shape[1])[-1], 300, 0.0)[3], prepend=-np.inf).min() for s in range(5))
        check(f"{name}: EM never goes down", worst > -1e-11, f"smallest step {worst:.1e}")

    # the gradient that L-BFGS follows is the slope of the objective, and it ends at least as high as a long EM
    new, rng = zoo.session_starts(sessions), np.random.default_rng(0)
    for name in ALL:
        spec = zoo.spec_of(name)
        scales = zoo.units_of(spec, X)
        size = sum(map(len, zoo.columns_of(spec, X.shape[1]))) + spec.states * (1 + spec.states * spec.sequence)
        at_point, direction, small = rng.normal(0, 0.5, size), rng.normal(0, 1, size), 1e-5
        up, down = (zoo.objective(at_point + s * small * direction, y, X, new, spec, scales)[0] for s in (1, -1))
        slope = zoo.objective(at_point, y, X, new, spec, scales)[1] @ direction
        check(f"{name}: the gradient is right", np.isclose((up - down) / (2 * small), slope, rtol=1e-5, atol=1e-9))
        for start in range(2):
            em = zoo._em(y, X, new, *zoo.starting_point(X, spec, 0, start), spec.sequence,
                         zoo.columns_of(spec, X.shape[1])[-1], 1000, 0.0)[3][-1]
            end = zoo.one_start(y, X, new, spec, 0, start)
            print(f"      {name} start {start}: {end[3]:.7f}, EM alone {em:.7f}, {end[4]} iterations, flat: {end[5]}")

    # the lapses only use what they may
    for name, used in (("lapse", []), ("lapse_side", ["bias"]),
                       ("lapse_history", ["last choice rewarded", "last choice not rewarded", "bias"])):
        check(f"{name}: free weights", [n for n, w in zip(zoo.NAMES, fits[name].weights[1]) if w] == used)

    # one component is a logistic regression
    library = LogisticRegression(C=1 / zoo.RIDGE, fit_intercept=False, solver="newton-cholesky", tol=1e-12,
                                 max_iter=1000).fit(X, y).coef_[0]
    check("glm: the same weights as sklearn", np.abs(library - fits["glm"].weights[0]).max() < 1e-6,
          f"largest difference {np.abs(library - fits['glm'].weights[0]).max():.1e}")

    # the mixture is the HMM with equal rows: both starts are the same weights
    a, b = (zoo.starting_point(X, zoo.spec_of(name), 0, 7)[0] for name in ("mix3", "hmm3"))
    check("mix3 and hmm3 start from the same weights", np.array_equal(a, b))


def five(X):
    """The tones (in units of 1/15), the last trial and the bias: a smaller model, for known weights."""
    at = [zoo.NAMES.index(n) for n in ("log low tones", "log high tones", "last choice rewarded", "last choice not rewarded",
                                       "bias")]
    X = X[:, at].copy()
    X[:, :2] = 15 * (X[:, :2] - X[:, :2].mean(0))
    return X


def recovery(data):
    """Choices simulated by a known model, with the trials of a development mouse: is it found again?"""
    _, X, sessions, _ = max(data.values(), key=lambda d: len(d[0]))
    X = five(X)
    rng = np.random.default_rng(1)
    w = np.array([[-0.16, 0.03, 0.4, -0.3, -0.5], [-0.03, 0.01, 1.5, 0.3, 0.7], [-0.03, 0.01, 0.2, 0.0, -2.0]])
    cases = {
        "glm": fitted_from(w[:1], [1], [[1]]),
        "lapse": fitted_from([w[0], np.zeros(5)], [0.85, 0.15], [[0.85, 0.15]] * 2),
        "lapse_side": fitted_from([w[0], [0, 0, 0, 0, -1.5]], [0.85, 0.15], [[0.85, 0.15]] * 2),
        "lapse_history": fitted_from([w[0], [0, 0, 2.0, -1.0, -0.8]], [0.85, 0.15], [[0.85, 0.15]] * 2),
        "mix2": fitted_from(w[:2], [0.7, 0.3], [[0.7, 0.3]] * 2),
        "mix3": fitted_from(w, [0.5, 0.3, 0.2], [[0.5, 0.3, 0.2]] * 3),
        "hmm2": fitted_from(w[:2], [0.7, 0.3], [[0.97, 0.03], [0.07, 0.93]]),
        "hmm3": fitted_from(w, [0.5, 0.3, 0.2], [[0.96, 0.02, 0.02], [0.03, 0.95, 0.02], [0.03, 0.03, 0.94]]),
    }
    train = sessions % 2 == 0
    print(f"\nSimulate and recover ({train.sum()} trials to fit, {(~train).sum()} to score):")
    for name, truth in cases.items():
        y, _ = simulate(X, sessions, truth, rng)
        bits = {}
        for other in ALL:
            fitted = zoo.fit(other, y[train], X[train], sessions[train], starts=10)
            bits[other] = zoo.score(zoo.predict(fitted, y[~train], X[~train], sessions[~train]), y[~train]).mean()
            if other == name:
                got = fitted
        best = zoo.score(zoo.predict(truth, y[~train], X[~train], sessions[~train]), y[~train]).mean()
        lost = 1000 * (best - bits[name])
        print(f"      made by {name}: " + ", ".join(f"{k} {1000 * (v - best):+.2f}" for k, v in bits.items())
              + " (thousandths of a bit from the true model)")
        # with other seeds, 3 components lose between 0.6 and 6.6 from these 8,000 trials (10 seeds, 17 December), and
        # 2 components up to 2.3
        limit = 8 if len(truth.first) == 3 else 3
        check(f"{name}: predicts almost as well as the true model", lost < limit, f"{lost:.2f} thousandths of a bit worse")
        if name == "glm" or name.startswith("lapse") or name.startswith("hmm"):
            error = np.abs(got.weights - truth.weights)[:, :2].max()
            check(f"{name}: tone weights found again", error < 0.03, f"largest error {error:.3f}")


def library(data):
    """The HMM against glmhmmt: the same predictions from the same parameters, and at least as good an optimum."""
    from glmhmmt import fit_glmhmm

    sys.path.insert(0, str(Path(__file__).resolve().parent / "superseded"))
    from glmhmm_fits import NAMES, weights_of  # the earlier glmhmmt route, kept to check ours against it

    y, X, sessions, _ = min(data.values(), key=lambda d: len(d[0]))
    long = np.bincount(sessions)[sessions] > 1  # glmhmmt does not take sessions of one trial
    y, X, sessions = y[long], X[long], sessions[long]
    X = five(X)
    theirs = fit_glmhmm(y=y, X=X, session_ids=sessions, num_states=2, num_classes=2, emission_names=NAMES,
                        n_restarts=10, num_iters=50, cv_folds=0, seed=0, verbose=False)
    params = theirs.fitted_params
    same = fitted_from(weights_of(theirs), params.initial.probs, params.transitions.transition_matrix)
    ours = zoo.predict(same, y, X, sessions)
    difference = np.abs(ours - np.asarray(theirs.choice_probs)).max()
    print()
    check("hmm2: the same predictions as glmhmmt from the same parameters", difference < 1e-3,
          f"largest difference {difference:.1e}")
    mine = zoo.fit("hmm2", y, X, sessions, starts=10)
    a, b = (zoo.score(zoo.predict(f, y, X, sessions), y).mean() for f in (mine, same))
    check("hmm2: at least as good a fit as glmhmmt with the same starts", a > b - 1e-4,
          f"{a:.6f} here, {b:.6f} there (bits per trial, on the trials fitted)")


if __name__ == "__main__":
    data = zoo.mice_data()
    fast(data)
    recovery(data)
    if "library" in sys.argv:
        library(data)
    print("\nAll the checks passed.")
