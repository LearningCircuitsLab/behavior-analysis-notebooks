"""
Code shared by the notebooks of this folder.

To add a cohort to every notebook, add its project to COHORTS: it only has to be in trials.parquet (see
fixation_breaks_dataset.ipynb, sections 3 to 7).
"""

import functools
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
DEFAULT = "COT_cannula_GAD2_data"
LAGS = 15  # previous trials kept by load()

# How the task makes the sound. Not choices of the analysis: do not change them
TONE_STEP, SOUND_START, POSITIONS, FREQUENCIES = 0.02, 0.05, 25, 12
EARLY_POSITIONS = 8  # the tones of the first 160 ms, used for the breaks

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c4", "#5f5e5a"
COHORT_COLORS = dict(zip(COHORTS, [BLUE, ORANGE, GREEN, "#8a5cd1", "#c43c7a"]))
STYLE = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 110,
         "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False}


def cohort_from_arguments(mo):
    """The cohort given as `-- --cohort PROJECT` when the notebook is run as a script or exported; else DEFAULT."""
    project = mo.cli_args().get("cohort") or DEFAULT
    if project not in COHORTS:
        raise ValueError(f"{project} is not in COHORTS (common.py)")
    return project


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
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


def mice_of(trials, min_trials=0):
    """{mouse: positions of its trials}."""
    groups = trials.groupby("subject", observed=True).indices
    return {m: i for m, i in sorted(groups.items()) if len(i) >= min_trials}


def weights_by_mouse(x, y, mice, n, use=None, min_trials=50):
    """
    Weights of the first n columns of x for each mouse (rows), in the trials `use`. NaN for a mouse with fewer than
    min_trials of them, or with only one outcome.
    """
    use = np.ones(len(y), bool) if use is None else use
    rows = []
    for i in mice.values():
        j = i[use[i]]
        enough = len(j) >= min_trials and 0 < np.sum(y[j]) < len(j)
        rows.append(fit(x[j], y[j])[:n] if enough else np.full(n, np.nan))
    return np.array(rows)


def score_by_mouse(x, y, mice, sessions, use=None):
    """score() of each mouse."""
    use = np.ones(len(y), bool) if use is None else use
    return np.array([score(x[i[use[i]]], y[i[use[i]]], sessions[i[use[i]]]) for i in mice.values()])


def residuals(x, groups):
    """x minus its mean in each group (e.g. the trials of the same mouse, side and difficulty)."""
    x = np.asarray(x, float)
    flat = pd.DataFrame(x.reshape(len(x), -1))
    return (flat - flat.groupby(np.asarray(groups)).transform("mean")).to_numpy().reshape(x.shape)


def heard(seconds):
    """Which tone positions had started after `seconds` in the center (trials x positions)."""
    return SOUND_START + TONE_STEP * np.arange(POSITIONS)[None, :] < np.asarray(seconds)[:, None]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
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


#
# The MK-801 preparations. They are NOT in the session notes (every MK-801 note reads "mk801, IP, 0.01mg/ml,
# 0.01ml/g"), so they can only be told apart by the date (user, 15 December). mix3 is DOUBLE the dose of the
# other two, so the three must never be pooled without saying so.
#
MK_MIXES = {  # name: (first day, last day, what it was)
    "mix1": ("2026-07-18", "2026-07-31", "0.01 mg/ml, from Alexis"),
    "mix2": ("2026-08-18", "2026-09-02", "0.01 mg/ml, from Nuo"),
    "mix3": ("2026-09-03", "2099-01-01", "0.02 mg/ml, from Nuo"),
}


def mix_of(dates):
    """Which MK-801 preparation was in use on each date ('' outside every window). Saline sessions get one too,
    so that each mix is compared with the saline of the same weeks."""
    day = pd.to_datetime(dates).dt.normalize()
    out = pd.Series("", index=day.index, dtype=object)
    for name, (first, last) in ((n, w[:2]) for n, w in MK_MIXES.items()):
        out[day.between(pd.Timestamp(first), pd.Timestamp(last) + pd.Timedelta(days=1))] = name
    return out


def load(project, drugs=False):
    """
    The cloud-of-tones trials of a cohort with a side choice and a complete sound.

    With drugs=True it returns instead the trials of the **injection** sessions (MK-801, muscimol, saline), which
    `use` leaves out, with a column `drug` (the first word of the note, lowercase) and the weights w_low and w_high
    fitted per mouse **and drug**. For `drugs.py`.

    Returns (trials, low, high, holds): low and high are the number of low and high tones at each position
    (trials x positions), holds the duration of each attempt (the last one is the completed hold). trials also has:

    - w_low, w_high: each mouse's weight of the low and high tones on its choices. The evidence "as the mouse weighs
      it" is w_low x low tones + w_high x high tones (above 0: to the left).
    - mean_low, mean_high: each mouse's average number of low and high tones per position. The evidence is measured
      from there, so that 0 is an average sound, with no evidence for either side.
    - choice_1 ... and reward_1 ...: the choice (1 left, -1 right, 0 none, NaN no trial) and the reward of the
      previous trials of the session (from all the trials of the project, not only these).
    - n_0 ... n_11: tones of each frequency in the whole sound; early_0 ... early_11: in its first 160 ms.
    - loudness: mean level of the tones of the trial (dB); low_louder: dB above that mean, added over the low tones.
    - session_key: one value per session; completed_hold: the duration of the completed hold.
    """
    trials = pd.read_parquet(FOLDER / "trials.parquet")
    trials["row"] = np.arange(len(trials))
    trials = trials[trials["project"].eq(project)].reset_index(drop=True)
    choices, rewards = history(trials)
    past = {f"choice_{lag + 1}": choices[:, lag] for lag in range(LAGS)} | {f"reward_{lag + 1}": rewards[:, lag] for lag in range(LAGS)}
    trials = pd.concat([trials, pd.DataFrame(past)], axis=1)
    if drugs:  # the injection sessions, which `use` leaves out: everything else must be in order
        usable = (trials["problem_drug"] & ~trials["problem_stage"] & ~trials["problem_faulty_ports"]
                  & ~trials["problem_no_choice"] & ~trials["problem_early_poke_punished"] & ~trials["problem_no_notes"])
        trials["drug"] = trials["note"].str.strip().str.lower().str.split(",").str[0]
        trials["mix"] = mix_of(trials["date"])
    else:
        usable = trials["use"]
    keep = (usable & trials["stimulus_modality"].eq("auditory-cot")
            & trials["first_choice"].isin(["left", "right"])).to_numpy()
    trials = trials[keep].reset_index(drop=True)
    tones = np.load(FOLDER / "tones.npy", mmap_mode="r")
    n = len(trials)
    low, high = np.zeros((2, n, POSITIONS), np.int8)
    counts, early = np.zeros((2, n, FREQUENCIES), np.int8)
    loudness, low_louder = np.zeros((2, n), np.float32)
    complete = np.zeros(n, bool)
    for start in range(0, n, 50_000):  # in parts, to use little memory
        part = slice(start, start + 50_000)
        levels = np.asarray(tones[trials["row"].to_numpy()[part]], np.float32)
        complete[part] = ~np.isnan(levels).any(axis=(1, 2))
        on = np.nan_to_num(levels) > 0
        low[part], high[part] = on[:, :6].sum(1), on[:, 6:].sum(1)
        counts[part], early[part] = on.sum(2), on[:, :, :EARLY_POSITIONS].sum(2)
        with np.errstate(invalid="ignore"):
            loudness[part] = np.nanmean(np.where(on, levels, np.nan), axis=(1, 2))
        low_louder[part] = np.where(on, levels - loudness[part][:, None, None], 0)[:, :6].sum((1, 2))
    trials = pd.concat([trials, pd.DataFrame(counts, columns=[f"n_{k}" for k in range(FREQUENCIES)]),
                        pd.DataFrame(early, columns=[f"early_{k}" for k in range(FREQUENCIES)])], axis=1)
    trials["loudness"], trials["low_louder"] = loudness, low_louder
    trials, low, high = trials[complete].reset_index(drop=True), low[complete], high[complete]
    holds = np.load(FOLDER / "holds.npy")[trials["row"].to_numpy()]
    trials["session_key"] = trials["date"].astype(str) + trials["session"].astype(str)
    trials["completed_hold"] = holds[np.arange(len(trials)), np.minimum(trials["breaks"].fillna(0).astype(int), holds.shape[1] - 1)]
    # each mouse's weights: tones minus their mean in the trials of the same side and difficulty
    group = trials["subject"].astype(str) + trials["difficulty"].astype(str) + trials["correct_side"].astype(str)
    tone_counts = pd.DataFrame({"low": low.sum(1), "high": high.sum(1)}, dtype=float)
    tone_counts -= tone_counts.groupby(group.to_numpy()).transform("mean")
    conditions = pd.get_dummies(trials["difficulty"].astype(str) + trials["correct_side"].astype(str)).to_numpy(float)
    left = trials["first_choice"].eq("left").to_numpy()
    by = ["subject", "drug"] if drugs else "subject"  # with drugs, each mouse weighs the tones differently per drug
    for _, i in trials.groupby(by, observed=True).indices.items():
        trials.loc[i, ["w_low", "w_high"]] = fit(np.c_[tone_counts.to_numpy()[i], conditions[i]], left[i])[:2]
        trials.loc[i, ["mean_low", "mean_high"]] = low[i].mean(), high[i].mean()  # tones per position, on average
    return trials, low, high, holds


def tones_of(trials):
    """Every tone of these trials: True / False, trials x frequencies x positions (only for the analyses that need it)."""
    return np.nan_to_num(np.load(FOLDER / "tones.npy", mmap_mode="r")[trials["row"].to_numpy()]) > 0


def frequencies():
    """The 12 frequencies, in kHz (low to high)."""
    return np.loadtxt(FOLDER / "frequencies.csv") / 1000


def for_kernels(trials, low, high, holds, min_trials=3000, min_sessions=5):
    """
    The trials for the kernels and the choice models: only the hold that the cohort asks for most often (a
    different hold changes the kernel), a side choice in the trial before, and mice with enough trials and sessions.
    """
    hold = trials["holding_time"].round(3)
    keep = hold.eq(hold.mode()[0]) & trials["choice_1"].isin([1, -1])
    per_mouse = trials[keep].groupby("subject", observed=True)
    keep &= per_mouse["date"].transform("nunique").ge(min_sessions) & per_mouse["date"].transform("size").ge(min_trials)
    keep = keep.to_numpy()
    return trials[keep].reset_index(drop=True), low[keep], high[keep], holds[keep]


def evidence(trials, low, high, positions):
    """
    Evidence of the positions (True / False, trials x positions) as each mouse weighs it; above 0: to the left, 0: as
    many tones as in an average sound of the mouse.
    """
    w_low, w_high = trials["w_low"].to_numpy()[:, None], trials["w_high"].to_numpy()[:, None]
    m_low, m_high = trials["mean_low"].to_numpy()[:, None], trials["mean_high"].to_numpy()[:, None]
    return ((w_low * (low - m_low) + w_high * (high - m_high)) * positions).sum(1)


def lines(ax, x, w, color=BLUE, label=None, each=True):
    """Each mouse as a thin line, and the mean."""
    if each:
        ax.plot(x, np.asarray(w).T, color=GREY, lw=0.8, zorder=1)
    ax.plot(x, np.nanmean(np.asarray(w), 0), color=color, lw=2.5, label=label, zorder=3)


@functools.lru_cache(maxsize=None)
def cached_load(project, drugs=False):
    """load(), kept in memory: for the sections that go through every cohort. Do not change what it returns."""
    return load(project, drugs=drugs)


def markdown_table(table, index_name="", fmt="{:.3g}"):
    """A DataFrame as markdown, without needing `tabulate` (it is not in the env)."""
    cell = lambda v: fmt.format(v) if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v) else str(v)
    head = f"| {index_name} | " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "|---" * (len(table.columns) + 1) + "|"
    body = [f"| {i} | " + " | ".join(cell(v) for v in row) + " |" for i, row in table.iterrows()]
    return "\n".join([head, rule] + body)
