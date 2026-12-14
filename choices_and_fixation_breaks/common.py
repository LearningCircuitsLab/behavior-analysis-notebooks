"""
Code shared by the notebooks of this folder.

To add a cohort to every notebook, add its project to COHORTS: it only has to be
in trials.parquet (see fixation_breaks_dataset.ipynb, sections 3 to 7).
"""

import os

# one thread: these fits are small, and with many threads they are 20 times slower (it must be set before numpy)
os.environ.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

FOLDER = Path.home() / "asta_test" / "fixation_breaks_post_fix"
COHORTS = {  # project: name in the figures
    "COT_cannula_GAD2_data": "GAD2",
    "COT_unilateral_sound_data": "Unilateral sound (ACV)",
    "frequency_vs_locationPureTone_data": "Frequency project",
}
LAGS = 10  # previous trials kept by load()

# How the task makes the sound. Not choices of the analysis: do not change them
TONE_STEP, SOUND_START, POSITIONS = 0.02, 0.05, 25

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c4", "#5f5e5a"
COHORT_COLORS = dict(zip(COHORTS, [BLUE, ORANGE, GREEN, "#8a5cd1", "#c43c7a"]))
STYLE = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 110,
         "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False}


def model(x, y):
    return LogisticRegression(solver="newton-cholesky", max_iter=200).fit(np.asarray(x, float), y)


def fit(x, y):
    """Weights of a logistic regression (without the intercept)."""
    return model(x, y).coef_[0]


def score(x, y, sessions, folds=5):
    """How well new sessions are predicted, in thousandths of a bit per trial (higher is better)."""
    x, p = np.asarray(x, float), np.zeros(len(y))
    for train, test in GroupKFold(folds).split(x, groups=sessions):
        p[test] = model(x[train], y[train]).predict_proba(x[test])[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1000 * np.where(y, np.log2(p), np.log2(1 - p)).mean()


def heard(seconds):
    """Which tone positions had started after `seconds` in the center (trials x positions)."""
    return SOUND_START + TONE_STEP * np.arange(POSITIONS)[None, :] < np.asarray(seconds)[:, None]


def history(table, lags=LAGS):
    """
    Choice (1 left, -1 right, 0 none) and reward of each of the previous trials of the same session
    (trials x lags; choice NaN if there are not that many trials before).
    """
    choice = table["first_choice"].astype(object).map({"left": 1.0, "right": -1.0}).fillna(0).to_numpy(float)
    reward = table["correct"].fillna(False).astype(bool).to_numpy()
    key = table["subject"].astype(str) + table["date"].astype(str) + table["session"].astype(str)
    session, number = pd.factorize(key)[0], table["trial"].to_numpy(float)
    choices, rewards = np.full((len(table), lags), np.nan), np.zeros((len(table), lags), bool)
    for lag in range(1, lags + 1):
        now = np.arange(lag, len(table))
        now = now[(session[now] == session[now - lag]) & (number[now] == number[now - lag] + lag)]
        choices[now, lag - 1], rewards[now, lag - 1] = choice[now - lag], reward[now - lag]
    return choices, rewards


def load(project):
    """
    The cloud-of-tones trials of a cohort with a side choice and a complete sound.

    Returns (trials, low, high, holds): low and high are the number of low and high tones at each position
    (trials x positions), holds the duration of each attempt (the last one is the completed hold). trials also has:

    - w_low, w_high: each mouse's weight of the low and high tones on its choices. The evidence "as the mouse weighs
      it" is w_low x low tones + w_high x high tones (above 0: to the left).
    - mean_low, mean_high: each mouse's average number of low and high tones per position. The evidence is measured
      from there, so that 0 is an average sound, with no evidence for either side.
    - choice_1 ... and reward_1 ...: the choice (1 left, -1 right, 0 none, NaN no trial) and the reward of the
      previous trials of the session (from all the trials of the project, not only these).
    """
    trials = pd.read_parquet(FOLDER / "trials.parquet")
    trials["row"] = np.arange(len(trials))
    trials = trials[trials["project"].eq(project)].reset_index(drop=True)
    choices, rewards = history(trials)
    for lag in range(LAGS):
        trials[f"choice_{lag + 1}"], trials[f"reward_{lag + 1}"] = choices[:, lag], rewards[:, lag]
    keep = (trials["use"] & trials["stimulus_modality"].eq("auditory-cot")
            & trials["first_choice"].isin(["left", "right"])).to_numpy()
    trials = trials[keep].reset_index(drop=True)
    tones = np.load(FOLDER / "tones.npy", mmap_mode="r")
    low, high = np.zeros((2, len(trials), POSITIONS), np.int8)
    complete = np.zeros(len(trials), bool)
    for start in range(0, len(trials), 50_000):  # in parts, to use little memory
        part = slice(start, start + 50_000)
        levels = np.asarray(tones[trials["row"].to_numpy()[part]], np.float32)
        complete[part] = ~np.isnan(levels).any(axis=(1, 2))
        on = np.nan_to_num(levels) > 0
        low[part], high[part] = on[:, :6].sum(1), on[:, 6:].sum(1)
    trials, low, high = trials[complete].reset_index(drop=True), low[complete], high[complete]
    holds = np.load(FOLDER / "holds.npy")[trials["row"].to_numpy()]
    # each mouse's weights: tones minus their mean in the trials of the same side and difficulty
    group = trials["subject"].astype(str) + trials["difficulty"].astype(str) + trials["correct_side"].astype(str)
    counts = pd.DataFrame({"low": low.sum(1), "high": high.sum(1)}, dtype=float)
    counts -= counts.groupby(group.to_numpy()).transform("mean")
    conditions = pd.get_dummies(trials["difficulty"].astype(str) + trials["correct_side"].astype(str)).to_numpy(float)
    left = trials["first_choice"].eq("left").to_numpy()
    for _, i in trials.groupby("subject", observed=True).groups.items():
        trials.loc[i, ["w_low", "w_high"]] = fit(np.c_[counts.to_numpy()[i], conditions[i]], left[i])[:2]
        trials.loc[i, ["mean_low", "mean_high"]] = low[i].mean(), high[i].mean()  # tones per position, on average
    return trials, low, high, holds


def evidence(trials, low, high, positions):
    """
    Evidence of the positions (True / False, trials x positions) as each mouse weighs it; above 0: to the left, 0: as
    many tones as in an average sound of the mouse.
    """
    w_low, w_high = trials["w_low"].to_numpy()[:, None], trials["w_high"].to_numpy()[:, None]
    m_low, m_high = trials["mean_low"].to_numpy()[:, None], trials["mean_high"].to_numpy()[:, None]
    return ((w_low * (low - m_low) + w_high * (high - m_high)) * positions).sum(1)
