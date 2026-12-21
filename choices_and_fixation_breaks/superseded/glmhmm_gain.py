"""
Where the held-out gain of the third state comes from.

`glmhmm_fits.py` scores whole folds, which says *that* 3 states beat 2 but not *which trials* pay for it. This
refits 1, 2 and 3 states on the same session folds and keeps the **one-step-ahead predictive log-likelihood of
every held-out trial**, p(choice_t | the past of the session, the sound), together with the state the 3-state
model predicts for it. The gain can then be split over the states.

    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_gain.py          # every mouse, one process each
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python glmhmm_gain.py NUO057   # one mouse

Writes one file per mouse to FOLDER/glmhmm_parts (`gain_<mouse>.parquet`), then FOLDER/glmhmm_gain.parquet.
One row per held-out trial: the log-likelihood under 1, 2 and 3 states (`ll1`, `ll2`, `ll3`), the state the 2-state
and the 3-state model predict for it (`rank2`, `rank3`; rank 1 = the largest sound weight, as in states.py) and how
sure they are of it (`certainty2`, `certainty3`), all of it *before* the choice of that trial is seen.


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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from common import FOLDER, cached_load, for_kernels
from glmhmm_fits import NAMES, PARTS, PROJECT, design, weights_of

FOLDS, RESTARTS, ITERS = 5, 3, 30
KS = (2, 3)


def ranks_of(fit):
    """State index -> rank by sound weight (1 = uses the sound most), as states.py orders them."""
    sound = -weights_of(fit)[:, 0]  # minus the weight of a low tone
    order = np.argsort(-sound)
    rank = np.empty(len(sound), int)
    rank[order] = np.arange(1, len(sound) + 1)
    return rank


def one_mouse(mouse):
    from glmhmmt import fit_glmhmm

    trials, low, high, holds = for_kernels(*cached_load(PROJECT))
    rows = np.flatnonzero(trials["subject"].eq(mouse).to_numpy())
    trials, low, high = trials.iloc[rows], low[rows], high[rows]
    del holds
    y, X, sessions = design(trials, low, high)
    row_ids = trials["row"].to_numpy()
    out = []
    for fold, (train, test) in enumerate(GroupKFold(FOLDS).split(X, groups=sessions)):
        started = time.time()
        part = {"subject": mouse, "fold": fold, "row": row_ids[test]}
        # 1 state: the same GLM without states (glmhmmt needs at least 2)
        glm = LogisticRegression(solver="newton-cholesky", max_iter=200, fit_intercept=False).fit(X[train], y[train])
        p = np.clip(glm.predict_proba(X[test])[:, 1], 1e-9, 1 - 1e-9)
        part["ll1"] = np.where(y[test] == 1, np.log(p), np.log(1 - p))
        for k in KS:
            fit = fit_glmhmm(y=y[train], X=X[train], session_ids=sessions[train], num_states=k, num_classes=2,
                             emission_names=NAMES, n_restarts=RESTARTS, num_iters=ITERS, cv_folds=0, seed=0,
                             verbose=False)
            # p(choice_t | choices before it in the session, the sound of t): the honest per-trial prediction
            probs = fit.model.predict_choice_probs_multisession(fit.fitted_params, y[test], X[test], sessions[test])
            probs = np.clip(np.asarray(probs), 1e-9, 1 - 1e-9)
            part[f"ll{k}"] = np.log(probs[np.arange(len(test)), y[test]])
            state = np.asarray(fit.model.predict_state_probs_multisession(
                fit.fitted_params, y[test], X[test], sessions[test]))
            part[f"rank{k}"] = ranks_of(fit)[np.argmax(state, axis=1)]
            part[f"certainty{k}"] = state.max(axis=1)  # how sure it is of the state before it sees the choice
            import jax
            jax.clear_caches()
        out.append(pd.DataFrame(part))
        print(f"{mouse} fold {fold}: {time.time() - started:.0f}s, {len(test)} held-out trials", flush=True)
    PARTS.mkdir(exist_ok=True)
    pd.concat(out).to_parquet(PARTS / f"gain_{mouse}.parquet", index=False)


def merge():
    files = sorted(PARTS.glob("gain_*.parquet"))
    table = pd.concat([pd.read_parquet(f) for f in files])
    table.to_parquet(FOLDER / "glmhmm_gain.parquet", index=False)
    print(f"{table['subject'].nunique()} mice, {len(table)} trials -> glmhmm_gain.parquet")
    return table


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one_mouse(sys.argv[1])
    else:
        names = sorted(for_kernels(*cached_load(PROJECT))[0]["subject"].unique())
        PARTS.mkdir(exist_ok=True)
        for name in names:
            if (PARTS / f"gain_{name}.parquet").exists():
                print(f"{name}: already done", flush=True)
                continue
            print(f"=== {name}", flush=True)
            subprocess.run([sys.executable, __file__, name], check=True)
        merge()
