"""
Which simple GLM explains the choices best? Every cohort in common.COHORTS, each mouse apart.

Each model is a logistic regression of the choice (left or right), scored on held-out sessions (5 folds by session)
in thousandths of a bit per trial, as the gain over a model with only the bias. Run:

    python choice_models.py

It prints the mean of the mice of each cohort and saves every mouse to choice_models.csv (in FOLDER).
"""

import numpy as np
import pandas as pd

from common import COHORTS, FOLDER, LAGS, heard, load, score


def regressors(trials, low, high, holds):
    """The candidate regressors, by family."""
    n = len(trials)
    side_difficulty = pd.get_dummies(trials["difficulty"].astype(str) + trials["correct_side"].astype(str)).to_numpy(float)
    windows = lambda a, b: np.c_[low[:, a:b].sum(1), high[:, a:b].sum(1)]  # noqa: E731
    final_hold = holds[np.arange(n), np.minimum(trials["breaks"].fillna(0).astype(int), holds.shape[1] - 1)]
    before_leaving = heard(final_hold)  # tones that started before they left the center
    stimulus = {
        "high minus low": (high.sum(1) - low.sum(1))[:, None],
        "low, high": windows(0, 25),
        "low, high in 3 windows (0-100, 100-200, 200-500 ms)": np.c_[windows(0, 5), windows(5, 10), windows(10, 25)],
        "low, high by time (50)": np.c_[low, high],
    }
    choice = trials[[f"choice_{k}" for k in range(1, LAGS + 1)]].fillna(0).to_numpy()
    reward = trials[[f"reward_{k}" for k in range(1, LAGS + 1)]].to_numpy(bool)
    rewarded, unrewarded = choice[:, :1] * reward[:, :1], choice[:, :1] * ~reward[:, :1]
    trace = (choice[:, 1:10] @ np.exp(-np.arange(9) / 5))[:, None]  # choices 2 to 10 back, the older the weaker
    history = {
        "none": np.zeros((n, 1)),
        "previous choice": choice[:, :1],
        "previous rewarded choice": rewarded,
        "previous choice, rewarded and not": np.c_[rewarded, unrewarded],
        "previous rewarded choice + trace": np.c_[rewarded, trace],
        "previous choice, rewarded and not + trace": np.c_[rewarded, unrewarded, trace],
    }
    # the tones as fluctuations around the sound of the trial's side and difficulty (needs the mouse: see below)
    fluctuations = {
        "low, high": windows(0, 25),
        "low, high before leaving the center": np.c_[(low * before_leaving).sum(1), (high * before_leaving).sum(1)],
        "low, high after leaving the center": np.c_[(low * ~before_leaving).sum(1), (high * ~before_leaving).sum(1)],
    }
    return side_difficulty, stimulus, history, fluctuations


def compare(project):
    """compare_loaded for a cohort of COHORTS."""
    return compare_loaded(*load(project), COHORTS[project])


def compare_loaded(trials, low, high, holds, cohort):
    """The gain of every model for each mouse with at least 3000 trials (a table: mouse, family, model, gain)."""
    side_difficulty, stimulus, history, fluctuations = regressors(trials, low, high, holds)
    condition = (trials["difficulty"].astype(str) + trials["correct_side"].astype(str)).to_numpy()
    left = trials["first_choice"].eq("left").to_numpy()
    sessions = (trials["date"].astype(str) + trials["session"].astype(str)).to_numpy()
    best_stimulus, best_history = "low, high in 3 windows (0-100, 100-200, 200-500 ms)", "previous choice, rewarded and not"
    rows = []
    for mouse, i in trials.groupby("subject", observed=True).groups.items():
        i = np.asarray(i)
        if len(i) < 3000:
            continue
        bias = score(np.zeros((len(i), 1)), left[i], sessions[i])

        def gain(family, name, *x):
            rows.append((mouse, family, name, score(np.column_stack(x)[i], left[i], sessions[i]) - bias))

        for name, x in stimulus.items():
            gain("stimulus (with the last trial)", name, x, history[best_history])
        for name, x in history.items():
            gain("history (with the tones in 3 windows)", name, stimulus[best_stimulus], x)
        gain("side x difficulty (with the last trial)", "alone", side_difficulty, history[best_history])
        for name, x in fluctuations.items():
            centred = np.zeros(x.shape)
            centred[i] = pd.DataFrame(x[i]).groupby(condition[i]).transform(lambda v: v - v.mean()).to_numpy()
            gain("side x difficulty (with the last trial)", f"+ {name}", side_difficulty, history[best_history], centred)
    return pd.DataFrame(rows, columns=["mouse", "family", "model", "gain"]).assign(cohort=cohort)


if __name__ == "__main__":
    table = pd.concat([compare(project) for project in COHORTS])
    table.to_csv(FOLDER / "choice_models.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.groupby(["family", "model", "cohort"], sort=False)["gain"].mean().unstack().round(1).to_string())
