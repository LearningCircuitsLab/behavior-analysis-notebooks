"""
The model of Gupta et al. 2024 (Nat Commun 15:662), fitted and scored as the models of `model_zoo.py`.

    python history_start.py run [--workers 10] [--starts 20]
    python history_start.py compare

In their model the last trials do not add to the evidence: they set where an accumulator starts. The tones push it
(drift), and the choice is the bound that it reaches first. Our evidence is the number of tones, not the clicks in
time, so we use the closed form of their drift diffusion (their Eq. 7), with noise 1:

    drift      mu_t = a_low log(1 + low tones) + a_high log(1 + high tones) + a_0
    start      x_t = B tanh(I_t / B)                       (kept inside the bounds -B and +B)
    P(left_t)  = (1 - exp(-2 mu_t (B + x_t))) / (1 - exp(-4 mu_t B))

The start I_t comes from their history filter (Eqs. 8-9): four channels, one for each kind of last trial (left or right,
rewarded or not), each a sum of the past trials of that kind that fades from trial to trial:

    i_h(t) = eta_h [last trial of kind h] + beta_h i_h(t - 1),   I_t = sum of the four i_h(t)

with one fading beta for the two rewarded kinds and one for the two unrewarded kinds (as they did without reaction times),
and from zero in each session. Their lapses (Eq. 18): P = (1 - kappa) P_drift + kappa P_lapse, with

- `ddm`: no lapse (their claim: a start far from the middle is enough to look like a lapse);
- `ddm_lapse`: P_lapse = rho, a fixed side preference (their motor error, Eq. 15);
- `ddm_hybrid`: P_lapse = logistic(m (I_t - rho)), a lapse that follows the same history (their Eq. 17).

The folds, trials and score (held-out bits per trial) are those of `model_zoo.py`, so the bits can be set side by side.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import FOLDER  # first: it sets one thread per process, before numpy

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

import model_zoo as zoo

MODELS = ("ddm", "ddm_lapse", "ddm_hybrid")
SIZES = {"ddm": 10, "ddm_lapse": 12, "ddm_hybrid": 13}  # numbers fitted
STARTS = 20
PARTS = FOLDER / "history_start_parts"
BITS = FOLDER / "history_start_bits.parquet"


def kinds(X):
    """Kind of the last trial (0 left rewarded, 1 right rewarded, 2 left not rewarded, 3 right not rewarded)."""
    out = np.full(len(X), -1)
    out[X[:, 2] == 1], out[X[:, 2] == -1], out[X[:, 3] == 1], out[X[:, 3] == -1] = 0, 1, 2, 3
    if (out < 0).any():
        raise ValueError("a trial without a side choice before it")
    return out


@njit(cache=True)
def _log_minus_expm1(z):
    """log(1 - exp(-z)) for z > 0, accurate for small and large z."""
    return np.log(-np.expm1(-z)) if z < 0.6931 else np.log1p(-np.exp(-z))


@njit(cache=True)
def _log_sides(mu, B, x):
    """log P(left), log P(right) of the diffusion from x between -B (right) and +B (left), with drift mu."""
    flip = mu < 0
    if flip:
        mu, x = -mu, -x
    u = max(2 * mu, 1e-10)
    a, b, c = u * (B + x), 2 * u * B, u * (B - x)
    log_left = _log_minus_expm1(a) - _log_minus_expm1(b)
    log_right = -a + _log_minus_expm1(c) - _log_minus_expm1(b)
    return (log_right, log_left) if flip else (log_left, log_right)


@njit(cache=True)
def _sides(p, kind, low, high, new, lapse):
    """P(right), P(left) of every trial. lapse: 0 none, 1 fixed (rho), 2 hybrid (m, rho)."""
    a_low, a_high, a0, B = p[0], p[1], p[2], np.exp(p[3])
    eta = p[4:8]
    fade = np.empty(4)
    fade[0] = fade[1] = 1 / (1 + np.exp(-p[8]))
    fade[2] = fade[3] = 1 / (1 + np.exp(-p[9]))
    n = len(kind)
    out = np.empty((n, 2))
    channels = np.zeros(4)
    for t in range(n):
        for h in range(4):
            channels[h] = (0.0 if new[t] else fade[h] * channels[h]) + (eta[h] if kind[t] == h else 0.0)
        start = channels.sum()
        x = B * np.tanh(start / B) * (1 - 1e-9)
        log_left, log_right = _log_sides(a_low * low[t] + a_high * high[t] + a0, B, x)
        left, right = np.exp(log_left), np.exp(log_right)
        if lapse > 0:
            kappa = 1 / (1 + np.exp(-p[10]))
            if lapse == 1:
                q = 1 / (1 + np.exp(-p[11]))
            else:
                q = 1 / (1 + np.exp(-p[11] * (start - p[12])))
            left, right = (1 - kappa) * left + kappa * q, (1 - kappa) * right + kappa * (1 - q)
        out[t, 0], out[t, 1] = right, left
    return out


@njit(cache=True)
def _minus_log_likelihood(p, y, kind, low, high, new, lapse):
    sides = _sides(p, kind, low, high, new, lapse)
    total = 0.0
    for t in range(len(y)):
        total += np.log(max(sides[t, y[t]], 1e-300))
    return -total / len(y)


def fit(name, y, X, sessions, starts=STARTS, seed=0):
    """The best of `starts` fits; the starting drift is that of the GLM, so that every start sees the tones."""
    lapse = MODELS.index(name)
    new, kind = zoo.session_starts(sessions), kinds(X)
    low, high = X[:, 0].copy(), X[:, 1].copy()
    glm = zoo.fit("glm", y, X, sessions).weights[0]
    rng = np.random.default_rng(seed)
    runs = []
    for s in range(starts):
        B = np.exp(rng.normal(0, 0.5))
        scale = 1 + 0.3 * rng.normal(size=3)
        p = [glm[0] / (2 * B) * scale[0], glm[1] / (2 * B) * scale[1], glm[6] / (2 * B) * scale[2], np.log(B),
             *rng.normal(0, 0.3 * B, 4), *rng.normal(0, 1.5, 2)]
        p += [] if lapse == 0 else [rng.normal(-3, 1), rng.normal(0, 1)] + ([rng.normal(0, 0.3 * B)] if lapse == 2 else [])
        r = minimize(_minus_log_likelihood, np.array(p), args=(y, kind, low, high, new, lapse), method="L-BFGS-B",
                     options={"maxiter": 3000, "maxfun": 200_000})
        runs.append((r.fun, r.x, r.success))
    values = np.array([r[0] for r in runs])
    best = runs[int(np.argmin(values))]
    return best[1], -values, np.mean([r[2] for r in runs])


def predict(p, name, X, sessions):
    return _sides(np.asarray(p, float), kinds(X), X[:, 0].copy(), X[:, 1].copy(), zoo.session_starts(sessions),
                  MODELS.index(name))


def one_fold(job):
    name, mouse, fold, (y, X, sessions, row), starts, part = job
    train, test = list(GroupKFold(zoo.FOLDS).split(X, groups=sessions))[fold]
    began = time.time()
    p, values, converged = fit(name, y[train], X[train], sessions[train], starts)
    bits = zoo.score(predict(p, name, X[test], sessions[test]), y[test])
    done = (pd.DataFrame({"model": name, "subject": mouse, "fold": fold, "row": row[test], "bits": bits}),
            {"model": name, "subject": mouse, "fold": fold, "seconds": time.time() - began, "parameters": p.tolist(),
             "starts": values.tolist(), "converged": converged})
    unfinished = part.with_suffix(".tmp")
    pd.to_pickle(done, unfinished)
    unfinished.replace(part)
    return done


def run(starts, workers):
    data = zoo.mice_data("all")
    PARTS.mkdir(exist_ok=True)
    jobs = [(name, mouse, fold, data[mouse], starts, PARTS / f"{name}_{mouse}_{fold}_{starts}.pkl")
            for name in MODELS for mouse in data for fold in range(zoo.FOLDS)]
    left = [job for job in jobs if not job[-1].exists()]
    print(f"{len(jobs)} fits, {len(jobs) - len(left)} done before", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(one_fold, job) for job in left]), 1):
            _, fitted = future.result()
            print(f"{time.strftime('%H:%M')} {k}/{len(left)} {fitted['model']} {fitted['subject']} {fitted['fold']} "
                  f"{fitted['seconds']:.0f} s", flush=True)
    done = [pd.read_pickle(job[-1]) for job in jobs]
    pd.concat([d[0] for d in done]).to_parquet(BITS, index=False)
    pd.DataFrame([d[1] for d in done]).to_parquet(FOLDER / "history_start_fits.parquet", index=False)


def compare():
    import model_compare as mc

    ours = pd.read_parquet(FOLDER / "model_all_bits.parquet")
    bits = pd.concat([ours[ours["model"].isin(["glm", "lapse", "lapse_history", "hmm2"])], pd.read_parquet(BITS)])
    sessions = pd.concat([t for t, _, _ in zoo.mouse_trials("all").values()]).set_index("row")["session_key"]
    fresh = pd.read_csv(zoo.SESSIONS).query("role == 'confirmation'")["subject"].unique()
    print("Gains in thousandths of a bit per trial on held-out sessions; numbers fitted: glm 7, lapse 8, "
          "lapse_history 11, hmm2 16, " + ", ".join(f"{m} {k}" for m, k in SIZES.items()))
    for a, b in [("lapse_history", m) for m in MODELS] + [(m, "glm") for m in MODELS] + [("ddm_hybrid", "ddm"),
                                                                                          ("ddm_lapse", "ddm")]:
        mc.show(bits, sessions, a, b, fresh)

    fits = pd.read_parquet(FOLDER / "history_start_fits.parquet")
    reached = fits.assign(n=[np.sum(np.max(s) - np.asarray(s) < 1e-6) for s in fits["starts"]])
    print("\nStarts that reached the best fit (fewest of any fold, of", len(fits["starts"].iloc[0]), ")")
    print(reached.groupby(["model", "subject"])["n"].min().unstack("model").to_string())
    names = ["a_low", "a_high", "a_0", "log B", "eta L+", "eta R+", "eta L-", "eta R-", "beta+", "beta-",
             "kappa", "rho / m", "rho"]
    print("\nParameters (mean of the folds; beta and kappa as logits)")
    for model, f in fits.groupby("model"):
        p = f.groupby("subject")["parameters"].apply(lambda s: np.mean(np.stack(s.to_list()), 0))
        print(f"--- {model}")
        print(pd.DataFrame(p.to_list(), index=p.index, columns=names[:SIZES[model]]).round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["run", "compare"])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--starts", type=int, default=STARTS)
    args = parser.parse_args()
    run(args.starts, args.workers) if args.what == "run" else compare()
