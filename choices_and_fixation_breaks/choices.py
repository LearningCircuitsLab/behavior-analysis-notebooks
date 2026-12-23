import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Why do the mice choose what they choose?

    Kernels, history and the simplest good model of the choices, for one cohort at a time. The steps are those of `PLAN.md`; the data comes from `fixation_breaks_dataset.ipynb`; the fixation breaks and the changes of mind are in `breaks.py`.

    1. The data: how the sound is made, and when the mice leave
    2. How the kernels are computed
    3. Which tones matter? The frequency kernel
    4. Which moment matters? The temporal kernel, and the tones after leaving
    5. Frequency and time together
    6. Loudness
    7. How far back does the history go?
    8. The simplest good model of the choices
    9. Why most GAD2 mice ignore the high tones (settled)

    **How to use it.** Choose the cohort below: everything runs again for it. Every model is fitted to each mouse separately; the figures show each mouse as a thin line and the mean of the mice as a thick one. To add a cohort, add it to `COHORTS` in `common.py`. To run it without opening it, for another cohort:

    ```
    marimo export html choices.py -o choices.html -- --cohort COT_unilateral_sound_data
    ```
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap

    from lecilab_behavior_analysis.plots import tone_map_plot

    from choice_models import compare_loaded
    from common import (BLUE, COHORTS, FREQUENCIES, GREEN, GREY, INK, LAGS, ORANGE,
                        POSITIONS, SOUND_START, STYLE, TONE_STEP, cached_load, cohort_from_arguments, fit, for_kernels,
                        frequencies, heard, lines, mice_of, residuals, score, score_by_mouse, tones_of, weights_by_mouse)

    plt.rcParams.update(STYLE)
    DIVERGING = LinearSegmentedColormap.from_list("diverging", [ORANGE, "#f1f0ec", BLUE])
    cohort = mo.ui.dropdown(options={name: project for project, name in COHORTS.items()},
                            value=COHORTS[cohort_from_arguments(mo)], label="Cohort")
    cohort
    return (
        BLUE,
        COHORTS,
        DIVERGING,
        FREQUENCIES,
        GREEN,
        GREY,
        INK,
        LAGS,
        ORANGE,
        POSITIONS,
        SOUND_START,
        TONE_STEP,
        cached_load,
        cohort,
        compare_loaded,
        fit,
        for_kernels,
        frequencies,
        heard,
        tone_map_plot,
        lines,
        mice_of,
        mo,
        np,
        pd,
        plt,
        residuals,
        score,
        score_by_mouse,
        tones_of,
        weights_by_mouse,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The data

    ### How the sound is made

    This is what the task code does (`twoAFC.py`, `sound_functions.py`, `training_protocol.py`), checked in the saved trials:

    - Each tone lasts **30 ms** and overlaps **10 ms** with the next one, so a new tone starts every **20 ms**. The sound has **25 tone positions** in 0.5 s. The "time bins" of this notebook are those positions: nothing is binned or averaged.
    - In each position, each of the 12 frequencies is played or not, **independently** of the others and of the other positions.
    - **There is no ambiguous beginning.** `ambiguous_beginning_time = 0.05` is in the settings since May 2025, but `twoAFC.py` never passed it to the function that makes the sound (fixed on 14 December, not deployed yet; see lecilab `data_format_changes`). The first tones are as informative as the others, and that is why they can have a weight.
    - All the tones of a trial share one mean loudness (60 to 70 dB, random), and each tone varies around it (2 dB).
    - The sound stops if the mouse breaks fixation. After a **completed** hold it keeps playing until the end, also when the mouse is on its way to the side port.

    ### Which trials

    - Only the hold that the cohort is asked for most often (`holding_time`; 0.3 s in the GAD2 mice, 0.1 s in the unilateral mice): with a different hold the mouse can leave after a different amount of sound, and the kernel means something else. How long the mouse **stays** is not filtered.
    - A side choice in the trial before (for the history), and mice with at least 5 sessions and 3000 trials.
    - All trials, with or without a break, so that the trials are not chosen by what the mouse did.
    """)
    return


@app.cell
def _(
    BLUE,
    INK,
    POSITIONS,
    SOUND_START,
    TONE_STEP,
    cached_load,
    cohort,
    for_kernels,
    frequencies,
    mice_of,
    mo,
    np,
    pd,
    plt,
):
    data = cached_load(cohort.value)
    trials, low, high, holds = for_kernels(*data)
    mice = mice_of(trials)
    left = trials["first_choice"].eq("left").to_numpy()
    broke = trials["fixation_break"].astype(bool).to_numpy()  # in the first attempt
    sessions = trials["session_key"].to_numpy()
    hold_asked = trials["holding_time"].round(3).mode()[0]
    kHz = frequencies()
    ms = (np.arange(POSITIONS) * TONE_STEP + 0.015) * 1000  # middle of each tone, from the start of the sound

    _left_at = (holds[~broke, 0] - SOUND_START) * 1000  # trials without a break: when they leave, from the start of the sound
    _fig, _ax = plt.subplots(figsize=(6, 2.6))
    _ax.hist(_left_at, np.arange(0, 620, 10), color=BLUE, edgecolor="white", linewidth=1)
    _ax.axvline((hold_asked - SOUND_START) * 1000, color=INK, lw=1)
    _ax.set(xlim=(max(0, (hold_asked - SOUND_START) * 1000 - 60), 620), xlabel="Leaving the center, from the start of the sound (ms)",
            ylabel="Trials", title=f"Trials without a break: when they leave the center (hold asked: {hold_asked} s)")
    _fig.tight_layout()
    _quantiles = pd.Series(_left_at).quantile([0.1, 0.5, 0.9]).round().astype(int).to_dict()
    mo.vstack([mo.md(f"Leaving time, from the start of the sound (ms), 10%, 50% and 90%: {list(_quantiles.values())}"), _fig,
               trials.groupby("subject", observed=True).agg(trials=("trial", "size"), sessions=("date", "nunique"),
                                                             breaks=("fixation_break", "mean"), accuracy=("correct", "mean")).round(2)])
    return (
        broke,
        data,
        high,
        hold_asked,
        holds,
        kHz,
        left,
        low,
        mice,
        ms,
        sessions,
        trials,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How the kernels are computed

    There are two usual ways, and they answer almost the same question:

    - **Reverse correlation:** the average sound before left choices minus the average before right choices. Simple, but it depends on the mix of trials ([Okazawa 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6113286/) shows how it can mislead).
    - **Logistic regression (a GLM):** the choice is predicted from all the tones at once, and each one gets a weight ([Hyafil 2023](https://elifesciences.org/articles/84045)). Other predictors, like the last trial, can be in the same model. This is what we use.

    **Residuals.** In an easy left trial there are many high tones *and* the mouse goes left, at every moment of the sound. What tells us about a single tone is the random variation: two trials with the same side and difficulty, but by chance one more tone here. So from each tone we subtract its average in the trials of the same mouse, side and difficulty, and the model also has one term for each side and difficulty.

    **The model:**

    > P(left) = logistic( side and difficulty of the trial + weights x tones (residuals) + last choice if it was rewarded + last choice if it was not )

    A weight of 0.1 means that one more tone multiplies the odds of going left by about 1.1.

    ### The last trial, and its four possibilities

    The history has two columns: `previous * rewarded` and `previous * ~rewarded`. Each one is -1, 0 or 1, and together they tell the four cases apart:

    | Last trial | First column | Second column |
    |---|---|---|
    | Left, rewarded | 1 | 0 |
    | Right, rewarded | -1 | 0 |
    | Left, not rewarded | 0 | 1 |
    | Right, not rewarded | 0 | -1 |

    What it assumes is that left and right are mirror images: a rewarded left pushes to the left as much as a rewarded right pushes to the right. With one more column (`rewarded`) the four cases are completely free. The table tests if that predicts new sessions better (thousandths of a bit per trial, see section 5).
    """)
    return


@app.cell
def _(
    FREQUENCIES,
    high,
    left,
    low,
    mice,
    np,
    pd,
    residuals,
    score_by_mouse,
    sessions,
    trials,
):
    _condition = trials["difficulty"].astype(str) + trials["correct_side"].astype(str)
    conditions = pd.get_dummies(_condition).to_numpy(float)  # one column per side and difficulty
    groups = (trials["subject"].astype(str) + _condition).to_numpy()  # residuals: within mouse, side and difficulty
    previous, rewarded = trials["choice_1"].to_numpy(), trials["reward_1"].to_numpy(bool)
    last_trial = np.c_[previous * rewarded, previous * ~rewarded]
    res_low, res_high = residuals(low, groups), residuals(high, groups)  # trials x positions
    by_frequency = residuals(trials[[f"n_{k}" for k in range(FREQUENCIES)]], groups)  # trials x frequencies

    _base = np.c_[res_low.sum(1), res_high.sum(1), conditions]
    _none = score_by_mouse(_base, left, mice, sessions)
    pd.DataFrame({"last trial, mirror (2 columns)": score_by_mouse(np.c_[_base, last_trial], left, mice, sessions) - _none,
                  "last trial, four free cases": score_by_mouse(np.c_[_base, last_trial, rewarded], left, mice, sessions) - _none},
                 index=list(mice)).round(1).rename_axis("better than without history")
    return by_frequency, conditions, groups, last_trial, res_high, res_low


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): both are about the same, so left and right are close to mirror images and two columns are enough.

    ## 3. Which tones matter? The frequency kernel

    One weight per frequency: how much one more tone of that frequency, at any moment, moves the choice. High tones mean left, so a mouse that uses all the tones should have **positive weights for the high ones and negative for the low ones**. The mouse that uses the high tones the most is shown apart, in orange.
    """)
    return


@app.cell
def _(
    BLUE,
    FREQUENCIES,
    GREY,
    INK,
    ORANGE,
    by_frequency,
    conditions,
    kHz,
    last_trial,
    left,
    mice,
    mo,
    np,
    pd,
    plt,
    weights_by_mouse,
):
    frequency_weights = weights_by_mouse(np.c_[by_frequency, conditions, last_trial], left, mice, FREQUENCIES)
    different = int(np.argmax(frequency_weights[:, 6:].mean(1)))  # the mouse that uses the high tones the most
    others = np.delete(np.arange(len(mice)), different)

    _fig, _ax = plt.subplots(figsize=(7, 3.4))
    for _part in (slice(0, 6), slice(6, 12)):
        _x = np.arange(FREQUENCIES)[_part]
        _ax.plot(_x, frequency_weights[others][:, _part].T, color=GREY, lw=1, marker="o", ms=3)
        _ax.plot(_x, frequency_weights[others][:, _part].mean(0), color=BLUE, lw=2.5, marker="o", ms=7)
        _ax.plot(_x, frequency_weights[different, _part], color=ORANGE, lw=2, marker="o", ms=6)
    _ax.axhline(0, color="#8a8984", lw=0.8)
    _ax.text(11.2, frequency_weights[different, 11], list(mice)[different], va="center", color=INK)
    _ax.text(11.2, frequency_weights[others][:, 11].mean(), "mean of\nthe others", va="center", color=INK)
    _ax.set(xticks=range(FREQUENCIES), xticklabels=[f"{f:.1f}" for f in kHz], xlabel="Frequency (kHz)",
            ylabel="Weight on the choice\n(below 0: to the right)", xlim=(-0.4, 12.8), title="Weight of each frequency")
    _fig.tight_layout()
    mo.vstack([_fig, pd.DataFrame({"low tones": frequency_weights[:, :6].mean(1), "high tones": frequency_weights[:, 6:].mean(1)},
                                  index=list(mice)).round(3)])
    return different, others


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): **most mice only use the low tones.** "Many low tones: right. Few low tones: left." The number of high tones does not change their choice. Only NUO058 uses the high ones too. In the other cohorts both octaves count (section 9).

    The same without a model (the plot that is now in the reports and the explorer). In hard trials, where both numbers vary a lot: how often they go left, by the number of low tones and by the number of high tones, separately for the trials where left and where right was correct, and then the mean of the two (if not, trials with more high tones would also be the ones with fewer low tones).
    """)
    return


@app.cell
def _(
    BLUE,
    GREY,
    ORANGE,
    different,
    high,
    left,
    low,
    mice,
    np,
    others,
    pd,
    plt,
    trials,
):
    _hard = trials["difficulty"].eq("hard").to_numpy()
    _correct_left = trials["correct_side"].eq("left").to_numpy()


    def goes_left(i, n):
        """% of left choices with fewer tones than usual to more tones than usual (5 groups), mean of the two rewarded sides."""
        result = []
        for side in (True, False):
            j = i[_hard[i] & (_correct_left[i] == side)]
            if len(j) < 100:  # a mouse without enough hard trials
                return np.full(5, np.nan)
            group = pd.qcut(pd.Series(n[j]).rank(method="first"), 5, labels=False).to_numpy()
            result.append([100 * left[j[group == g]].mean() for g in range(5)])
        return np.mean(result, axis=0)


    _fig, _axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for _ax, _n, _name in [(_axes[0], low.sum(1), "Low tones"), (_axes[1], high.sum(1), "High tones")]:
        _p = np.array([goes_left(i, _n) for i in mice.values()])
        _ax.plot(np.arange(5), _p[others].T, color=GREY, lw=1, marker="o", ms=3)
        _ax.plot(np.arange(5), np.nanmean(_p[others], 0), color=BLUE, lw=2.5, marker="o", ms=7, label="Mean of the others")
        _ax.plot(np.arange(5), _p[different], color=ORANGE, lw=2, marker="o", ms=6, label=list(mice)[different])
        _ax.set(xlabel=f"Number of {_name.lower()}", title=_name, xticks=[0, 2, 4], xticklabels=["Fewest", "Usual", "Most"])
    _axes[0].set_ylabel("Goes left (%)")
    _axes[1].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): more low tones, fewer choices to the left. More high tones: flat in all the mice but one. So from here on the kernels use the **low tones** and the high tones separately ("high minus low" would mix tones they use with tones they do not).

    ## 4. Which moment matters? The temporal kernel

    One weight per tone position. The sign of the low tones is turned around, so that higher always means "moves the choice more in the correct direction".
    """)
    return


@app.cell
def _(
    BLUE,
    INK,
    ORANGE,
    POSITIONS,
    SOUND_START,
    conditions,
    hold_asked,
    last_trial,
    left,
    lines,
    mice,
    ms,
    np,
    plt,
    res_high,
    res_low,
    weights_by_mouse,
):
    time_low, time_high = -res_low, res_high
    time_kernel = weights_by_mouse(np.c_[time_low, time_high, conditions, last_trial], left, mice, 2 * POSITIONS)

    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for _ax, _w, _color, _name in [(_axes[0], time_kernel[:, :POSITIONS], BLUE, "Low tones"), (_axes[1], time_kernel[:, POSITIONS:], ORANGE, "High tones")]:
        _ax.axvspan(0, (hold_asked - SOUND_START) * 1000, color="#f1f0ec", zorder=0)
        _ax.axhline(0, color="#8a8984", lw=0.8)
        lines(_ax, ms, _w, _color)
        _ax.set(title=f"{_name}, all the trials", xlabel="Time from the start of the sound (ms)")
    _axes[0].set_ylabel("Weight on the choice")
    _axes[0].text(5, _axes[0].get_ylim()[1], "must hold", va="top", color=INK, fontsize=9)
    _fig.tight_layout()
    _fig
    return time_high, time_low


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): the mice use the sound from the first tone. The weight grows until about 200 ms, and then falls. It is a low hill, not a sharp peak.

    ### Why do tones after 250 ms have any weight?

    The mice leave later than they could (section 1), and the sound keeps playing on the way to the side port. If that is right, the kernel should **move with the moment they leave**. Trials without a break, in four groups by leaving time (the vertical lines: the median of each group).
    """)
    return


@app.cell
def _(
    POSITIONS,
    SOUND_START,
    broke,
    conditions,
    holds,
    last_trial,
    left,
    mice,
    ms,
    np,
    plt,
    time_low,
    weights_by_mouse,
):
    _leaving = (holds[:, 0] - SOUND_START) * 1000
    _bounds = np.nanpercentile(_leaving[~broke], [10, 35, 60, 85, 98])
    _ramp = ["#9cc3ee", "#5f9fe2", "#2a78d6", "#164a8a"]
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.axhline(0, color="#8a8984", lw=0.8)
    for _a, _b, _color in zip(_bounds[:-1], _bounds[1:], _ramp):
        _use = ~broke & (_leaving >= _a) & (_leaving < _b)
        _w = weights_by_mouse(np.c_[time_low, conditions, last_trial], left, mice, POSITIONS, _use)
        _w = np.nanmean(_w, 0)
        _smooth = np.convolve(np.pad(_w, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")  # only to read the figure better
        _ax.plot(ms, _smooth, color=_color, lw=2.5, label=f"{_a:.0f} to {_b:.0f} ms")
        _ax.axvline(np.median(_leaving[_use]), color=_color, lw=1, ymax=0.12)
    _ax.legend(title="They leave at")
    _ax.set(xlabel="Time from the start of the sound (ms)", ylabel="Weight of the low tones", title="The kernel follows the moment of leaving (mean of the mice)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): the later they leave, the later the kernel. The highest weight is always about 70 to 80 ms **before** leaving. When they stay longer they do not just add more sound: the first tones lose their weight.

    ### Do the tones after leaving count?

    The same kernel, but each trial lined up with **the moment it leaves the center** (the completed hold): position 0 is the first tone that starts after leaving. All the trials where the 8 positions before and after leaving are inside the sound.
    """)
    return


@app.cell
def _(
    BLUE,
    INK,
    ORANGE,
    POSITIONS,
    TONE_STEP,
    conditions,
    heard,
    left,
    lines,
    mice,
    np,
    plt,
    res_high,
    res_low,
    trials,
    weights_by_mouse,
):
    RELATIVE = np.arange(-8, 9)  # tone positions, from the first one that starts after leaving


    def aligned_kernel(trials, res_low, res_high, conditions, left, mice):
        """Weights of the low (sign turned) and high tones, by position from the moment of leaving the center."""
        first_after = heard(trials["completed_hold"].to_numpy()).sum(1)
        position = first_after[:, None] + RELATIVE[None, :]
        inside = ((position >= 0) & (position < POSITIONS)).all(1)
        position = np.clip(position, 0, POSITIONS - 1)
        x = np.c_[np.take_along_axis(-res_low, position, 1), np.take_along_axis(res_high, position, 1), conditions]
        return weights_by_mouse(x, left, mice, 2 * len(RELATIVE), inside)


    lined_up = aligned_kernel(trials, res_low, res_high, conditions, left, mice)
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for _ax, _w, _color, _name in [(_axes[0], lined_up[:, :len(RELATIVE)], BLUE, "Low tones"), (_axes[1], lined_up[:, len(RELATIVE):], ORANGE, "High tones")]:
        _ax.axvspan(0, RELATIVE[-1] * TONE_STEP * 1000 + 10, color="#f1f0ec", zorder=0)
        _ax.axhline(0, color="#8a8984", lw=0.8)
        lines(_ax, RELATIVE * TONE_STEP * 1000, _w, _color)
        _ax.set(title=_name, xlabel="Start of the tone, from leaving the center (ms)")
    _axes[0].set_ylabel("Weight on the choice")
    _axes[1].text(5, _axes[1].get_ylim()[1], "after leaving", va="top", color=INK, fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2, and the same shape in the other cohorts): the weight peaks about **100 ms before leaving** and falls fast. The tones that start in the first 80 ms after leaving keep about a fifth of the peak, and after 100 ms nearly nothing. So the sound on the way to the port counts a little, mostly right after leaving. Whether that is real use of the sound during the run, or the time it takes for a decision to turn into a movement, is a question for the videos (see `PLAN.md`, section 2).

    ## 5. Frequency and time together

    Each frequency and position is drawn independently, so we can give a weight to each one of the 300 combinations. With 300 weights the model would fit the noise, so they are pulled to 0 more than the rest (their columns are made 10 times smaller).

    Then: do we need them? How much better each model predicts **new sessions** (5 folds by session), compared with a model that only knows the side, the difficulty and the last trial, in **thousandths of a bit per trial**. A model that knows nothing gives 1000 thousandths of a bit of surprise per choice; each thousandth of a bit less is a better prediction. The numbers are small because the side and the difficulty already explain most of the choices.

    - **High minus low**: one weight, the difference of the counts.
    - **Low, high**: two weights, one for all the low tones and one for all the high tones.
    - **Low, high by time**: the two temporal kernels of section 4 (25 + 25 weights).
    - **By frequency**: the frequency kernel of section 3 (12 weights).
    - **By time + by frequency**: the 50 time weights **plus** the 12 frequency weights, added: the weight of a tone is the weight of its position plus the weight of its frequency. It can say "low tones count more early", but not "this frequency counts more at this moment".
    - **The 300 combinations**: a weight for every frequency at every position.
    """)
    return


@app.cell
def _(
    BLUE,
    DIVERGING,
    FREQUENCIES,
    GREY,
    INK,
    POSITIONS,
    by_frequency,
    conditions,
    different,
    fit,
    groups,
    kHz,
    last_trial,
    left,
    mice,
    mo,
    np,
    others,
    pd,
    plt,
    res_high,
    res_low,
    residuals,
    score,
    sessions,
    time_high,
    time_low,
    tones_of,
    trials,
):
    SHRINK = 0.1  # the 300 columns are made this much smaller: their weights are pulled to 0 more than the rest
    _rest = np.c_[conditions, last_trial]
    _time_low_all, _time_high_all = time_low.sum(1), time_high.sum(1)
    _comparison = {
        "High minus low": (res_high.sum(1) - res_low.sum(1))[:, None],
        "Low, high": np.c_[res_low.sum(1), res_high.sum(1)],
        "Low, high\nby time": np.c_[time_low, time_high],
        "By frequency": by_frequency,
        "By time +\nby frequency": np.c_[time_low, time_high, by_frequency],
    }
    _gains, _maps = {}, []
    for _mouse, _i in mice.items():
        _every = tones_of(trials.iloc[_i]).reshape(len(_i), -1)
        _every = residuals(_every, groups[_i]).astype(np.float32) * SHRINK
        _start = score(_rest[_i], left[_i], sessions[_i])
        _gains[_mouse] = {_name: score(np.c_[_x[_i], _rest[_i]], left[_i], sessions[_i]) - _start for _name, _x in _comparison.items()}
        _gains[_mouse]["The 300\ncombinations"] = score(np.c_[_every, _rest[_i]], left[_i], sessions[_i]) - _start
        _maps.append(fit(np.c_[_every, _rest[_i]], left[_i])[:FREQUENCIES * POSITIONS].reshape(FREQUENCIES, POSITIONS) * SHRINK)
    combinations = np.array(_maps)
    model_gains = pd.DataFrame(_gains).T

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    _mean_map = combinations[others].mean(0)
    _limit = np.abs(_mean_map).max()
    for _ax, _w, _name in [(_axes[0], _mean_map, "Mean of the other mice"), (_axes[1], combinations[different], list(mice)[different])]:
        _image = _ax.imshow(_w, aspect="auto", origin="lower", cmap=DIVERGING, vmin=-_limit, vmax=_limit, extent=(0, 500, -0.5, 11.5))
        _ax.axhline(5.5, color=INK, lw=0.8)
        _ax.set(title=_name, xlabel="Time from the start of the sound (ms)", yticks=range(FREQUENCIES), yticklabels=[f"{f:.1f}" for f in kHz])
    _axes[0].set_ylabel("Frequency (kHz)")
    _fig.colorbar(_image, ax=_axes, label="Weight (below 0: to the right)", pad=0.02)

    _fig2, _ax = plt.subplots(figsize=(8, 3.3))
    _ax.plot(range(model_gains.shape[1]), model_gains.T, color=GREY, lw=0, marker="o", ms=5)
    _ax.plot(range(model_gains.shape[1]), model_gains.mean(), color=BLUE, lw=0, marker="_", ms=28, mew=3)
    _ax.set(xticks=range(model_gains.shape[1]), xticklabels=model_gains.columns, ylabel="Better prediction\n(thousandths of a bit per trial)",
            title="Choices in new sessions: each mouse, and the mean", ylim=(0, None))
    _fig2.tight_layout()
    mo.vstack([_fig, _fig2, model_gains.rename(columns=lambda n: n.replace("\n", " ")).round(1)])
    return (SHRINK,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The same map, lined up on the leave, and in the trials without a break

    The map above puts every trial on the same clock, the start of the sound, and takes every trial. Two things can
    hide a real pattern in it:

    - The mice leave at different moments (section 4), so the same column is "early sound" in one trial and "on the
      way out" in another. The first map below lines every trial up on **the moment it leaves the center**: column 0
      is the first tone that starts after the leave, and the map runs 350 ms either side of it. All the trials are in
      it, those with a break included, each one on the leave that ends its fixation. A trial only has the columns its
      sound reaches, so a trial that leaves early has no late columns and one that leaves late has no early ones:
      **the bars above the map say how many trials each column is made of**, and the columns at the edges are made of
      few.
    - A trial with a fixation break is cut short and restarted, so its sound is not the sound of a clean trial. The
      second map takes **only the trials without a break**, lined up on the start of the sound as before. There every
      column has every trial, so the bars above show something else: **when the mice leave the center**. The vertical
      line is the hold they are asked for.

    The first panel of each map is **one regression over the trials of all the mice at once**, not the mean of their
    maps: the tones are already residuals within mouse, side and difficulty, and the nuisance columns are per mouse,
    so pooling the trials uses all of them without mixing the mice up.
    """)
    return


@app.cell
def _(
    DIVERGING,
    FREQUENCIES,
    POSITIONS,
    SOUND_START,
    SHRINK,
    TONE_STEP,
    broke,
    conditions,
    different,
    fit,
    groups,
    heard,
    hold_asked,
    holds,
    kHz,
    last_trial,
    left,
    mice,
    mo,
    np,
    pd,
    plt,
    tone_map_plot,
    tones_of,
    trials,
):
    AROUND_LEAVE = np.arange(-17, 18)  # the tone positions within 350 ms of the leave (one position is 20 ms)


    def frequency_time_maps(relative=None, use=None):
        """
        A weight for every frequency and tone position.

        Returns (maps, trials, together): the weights of each mouse (mice x frequencies x positions), how many
        trials each position is made of (mice x positions), and the weights of ONE regression over the trials of
        all the mice at once (frequencies x positions).

        The tones are already residuals within mouse, side and difficulty, and the nuisance columns of the pooled
        regression are per mouse (one for every mouse, side and difficulty, and the last trial of each mouse on
        its own), so pooling does not let the bias of one mouse stand for another's.

        `relative` is None: the positions of the sound itself, lined up on its start, and every trial has them
        all. Otherwise those positions around the moment the mouse leaves the center, and a trial only has the
        ones that fall inside its sound; the ones it does not have count as "as usual" (the mean of its group), so
        they pull the weight neither way. `use`: which trials to take (all of them by default).
        """
        keep = np.ones(len(trials), bool) if use is None else use
        maps, counted, blocks, rows = [], [], [], []
        for _i in mice.values():
            taken = _i[keep[_i]]
            these = trials.iloc[taken]
            tones = tones_of(these)  # trials x frequencies x positions
            has = np.ones((len(these), tones.shape[2]), bool)
            if relative is not None:
                at = heard(these["completed_hold"].to_numpy()).sum(1)[:, None] + relative[None, :]
                has = (at >= 0) & (at < POSITIONS)
                at = np.clip(at, 0, POSITIONS - 1)[:, None, :].repeat(FREQUENCIES, 1)
                tones = np.take_along_axis(tones, at, 2)
            columns = tones.shape[2]
            # the mean of the mouse, side and difficulty, over the trials that have the position; what a trial
            # does not have becomes that mean, and so 0 after subtracting it
            flat = pd.DataFrame(np.where(has[:, None, :].repeat(FREQUENCIES, 1), tones, np.nan)
                                .reshape(len(these), -1))
            x = (flat - flat.groupby(groups[taken]).transform("mean")).fillna(0).to_numpy(np.float32) * SHRINK
            w = fit(np.c_[x, conditions[taken], last_trial[taken]], left[taken])
            maps.append(w[: FREQUENCIES * columns].reshape(FREQUENCIES, columns) * SHRINK)
            counted.append(has.sum(0))
            blocks.append(x)
            rows.append(taken)

        order = np.concatenate(rows)
        subject = trials["subject"].to_numpy()[order]
        nuisance = [pd.get_dummies(pd.Series(groups[order])).to_numpy(np.float32)]
        nuisance += [last_trial[order].astype(np.float32) * (subject == _m)[:, None] for _m in mice]
        pooled = fit(np.hstack([np.vstack(blocks), *nuisance]), left[order])
        return (np.array(maps), np.array(counted),
                pooled[: FREQUENCIES * columns].reshape(FREQUENCIES, columns) * SHRINK)


    def draw_maps(maps, counts, together, edges, title, mark, xlabel, counts_label):
        """All the mice in one regression, and the one mouse that uses the high tones, on the same colour scale."""
        _fig, _axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
        for _ax, _w, _n, _name in [(_axes[0], together, counts.sum(0), "All the mice together"),
                                   (_axes[1], maps[different], counts[different], list(mice)[different])]:
            tone_map_plot(_w, edges, counts=_n, frequencies=kHz, split=FREQUENCIES / 2 - 0.5, mark=mark, ax=_ax,
                          vmax=np.abs(together).max(), colormap=DIVERGING, xlabel=xlabel,
                          counts_label=counts_label, ylabel="Frequency (kHz)" if _ax is _axes[0] else "")
            _ax.child_axes[0].set_title(_name, fontsize=10)
            _ax.set_xlabel("")
        _fig.supxlabel(xlabel, fontsize=10)
        _fig.colorbar(_axes[0].images[0], ax=_axes, label="Weight (below 0: to the right)", pad=0.02)
        _fig.suptitle(title, fontsize=11)
        return _fig


    on_leave, on_leave_trials, on_leave_all = frequency_time_maps(AROUND_LEAVE)
    clean, _, clean_all = frequency_time_maps(use=~broke)

    # the second map has every trial in every column, so its bars show when the mice leave instead
    _edges = (np.arange(POSITIONS + 1)) * TONE_STEP * 1000
    _leaving = (holds[:, 0] - SOUND_START) * 1000
    _when = np.array([np.histogram(_leaving[_i[~broke[_i]]], _edges)[0] for _i in mice.values()])

    _fig = draw_maps(on_leave, on_leave_trials, on_leave_all,
                     (AROUND_LEAVE[0] - 0.5 + np.arange(len(AROUND_LEAVE) + 1))
                     * TONE_STEP * 1000, "Every trial, lined up on the leave", 0,
                     "Start of the tone, from leaving the center (ms)", "Trials")
    _fig2 = draw_maps(clean, _when, clean_all, _edges, f"Only the trials without a break (hold asked: {hold_asked} s)",
                      (hold_asked - SOUND_START) * 1000, "Time from the start of the sound (ms)", "Leaves")
    mo.vstack([_fig, _fig2])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): separating low from high helps a lot, and time helps more. "By time + by frequency" is only slightly better than time alone (0.5 to 3 thousandths of a bit), and the 300 combinations do **not** predict better: no sign that some frequencies matter at special moments. So **the best simple model of the sound is the low and high tones by time**, and almost as good with fewer weights: low and high in three windows (section 8).

    ## 6. Loudness

    Two different things:

    - **Loudness of the trial** (60 to 70 dB, the same for high and low tones): a pure nuisance, it says nothing about the side.
    - **Loudness of each tone** compared with the mean of its trial: does a louder tone weigh more?
    """)
    return


@app.cell
def _(
    broke,
    conditions,
    last_trial,
    left,
    lines,
    mice,
    mo,
    np,
    pd,
    plt,
    res_low,
    trials,
    weights_by_mouse,
):
    trial_loudness = trials["loudness"].to_numpy()
    _x = np.c_[-res_low.sum(1), -trials["low_louder"].to_numpy(), trial_loudness - 65, conditions, last_trial]
    _w = weights_by_mouse(_x, left, mice, 3)
    _bins = np.arange(60, 70.1, 2)
    _group = np.digitize(trial_loudness, _bins[1:-1])
    _correct = trials["correct"].fillna(False).astype(bool).to_numpy()
    _by_loudness = lambda y: np.array([[100 * y[i][_group[i] == g].mean() for g in range(len(_bins) - 1)] for i in mice.values()])  # noqa: E731

    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for _ax, _y, _name in [(_axes[0], _correct, "Correct (%)"), (_axes[1], left, "Goes left (%)"), (_axes[2], broke, "Trials with a break (%)")]:
        lines(_ax, _bins[:-1] + 1, _by_loudness(_y))
        _ax.set(xlabel="Loudness of the trial (dB)", ylabel=_name)
    _fig.tight_layout()
    mo.vstack([_fig, pd.DataFrame(_w, columns=["one more low tone", "a low tone 1 dB louder", "the whole trial 1 dB louder (below 0: to the right)"],
                                  index=list(mice)).round(3)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - A louder tone weighs more: each dB adds about a tenth of a tone.
    - In louder trials most mice go more to the **right**, the side of the low tones. This fits with a mouse that asks "how much low sound is there?". The mouse that uses both kinds of tones does not do it.
    - In louder trials they are a bit more accurate, and they also **break fixation more**.

    ## 7. How far back does the history go?

    Each of the last 15 trials gets two weights: one if it was rewarded and one if it was not. Above 0: they repeat that side. Below 0: they go to the other one.
    """)
    return


@app.cell
def _(
    BLUE,
    LAGS,
    ORANGE,
    conditions,
    left,
    lines,
    mice,
    np,
    plt,
    time_high,
    time_low,
    trials,
    weights_by_mouse,
):
    _choices = trials[[f"choice_{k}" for k in range(1, LAGS + 1)]].to_numpy()
    has_past = ~np.isnan(_choices).any(axis=1)
    chosen = np.nan_to_num(_choices)
    _past_reward = trials[[f"reward_{k}" for k in range(1, LAGS + 1)]].to_numpy(bool)
    after_reward, after_error = chosen * _past_reward, chosen * ~_past_reward
    sound = np.c_[time_low, time_high.sum(1), conditions]
    _lag_weights = weights_by_mouse(np.c_[after_reward, after_error, sound], left, mice, 2 * LAGS, has_past)

    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for _ax, _w, _color, _name in [(_axes[0], _lag_weights[:, :LAGS], BLUE, "Rewarded choices"), (_axes[1], _lag_weights[:, LAGS:], ORANGE, "Choices without reward")]:
        _ax.axhline(0, color="#8a8984", lw=0.8)
        lines(_ax, np.arange(1, LAGS + 1), _w, _color)
        _ax.set(title=_name, xlabel="Trials back", xticks=[1, 5, 10, 15])
    _axes[0].set_ylabel("Weight on this choice\n(above 0: repeat the side)")
    _fig.tight_layout()
    _fig
    return after_error, after_reward, chosen, has_past, sound


@app.cell
def _(
    LAGS,
    after_error,
    after_reward,
    chosen,
    has_past,
    left,
    mice,
    np,
    pd,
    score_by_mouse,
    sessions,
    sound,
):
    def trace(x, tau):
        """Action trace: one sum of all the past choices, the older the weaker (tau: in how many trials it falls to a third)."""
        return x @ np.exp(-np.arange(LAGS) / tau)


    _models = {
        "last 2 trials": np.c_[after_reward[:, :2], after_error[:, :2]],
        "last 5 trials": np.c_[after_reward[:, :5], after_error[:, :5]],
        "last 15 trials": np.c_[after_reward, after_error],
        "only traces, tau 1": np.c_[trace(after_reward, 1), trace(after_error, 1)],
        "only traces, tau 4": np.c_[trace(after_reward, 4), trace(after_error, 4)],
        "last trial + trace, tau 10": np.c_[after_reward[:, :1], after_error[:, :1], trace(chosen, 10)],
    }
    _no_past = score_by_mouse(sound, left, mice, sessions, has_past)
    _one = score_by_mouse(np.c_[after_reward[:, :1], after_error[:, :1], sound], left, mice, sessions, has_past)
    _table = pd.DataFrame({"last trial, better than no history": _one - _no_past}, index=list(mice))
    for _name, _x in _models.items():
        _table[f"{_name}, better than the last trial"] = score_by_mouse(np.c_[_x, sound], left, mice, sessions, has_past) - _one
    _table.T.assign(mean=_table.mean()).round(1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - **The last rewarded choice** is almost everything. The one before it adds a little, and from the third on there is nearly nothing.
    - **Choices without reward** have, on average, no effect right after, and each mouse is different. The older ones have small positive weights that do **not** fade with the distance: a **side preference** (a mouse that prefers a side makes its errors there).
    - **Action trace:** a trace alone is worse if it is long, because the drop after the last trial is too fast for it. The last trial plus a long trace works about as well as the 15 trials, with only three weights.

    ## 8. The simplest good model of the choices

    Which regressors explain the choices best, with the fewest weights? Each model is scored on new sessions as in section 5, here as the gain over a model with only the bias (all the trials of each mouse, any hold). Three families:

    - **The sound**, with the last trial (rewarded and not): high minus low; low and high; low and high in 3 windows (0-100, 100-200 and 200-500 ms); low and high by time.
    - **The history**, with the tones in 3 windows: none; the previous choice; the previous rewarded choice; the previous choice, rewarded and not; and each of those with a slow trace of the older choices.
    - **The side and difficulty of the trial** (6 columns: it is the psychometric curve, with no assumption on its shape) with the last trial, alone and with the tones as **fluctuations** around the mean sound of that side and difficulty, in total, or only those before or after leaving the center.

    This is the same as `python choice_models.py`, which runs every cohort.
    """)
    return


@app.cell
def _(COHORTS, cohort, compare_loaded, data, pd):
    glm_table = compare_loaded(*data, COHORTS[cohort.value])
    _mean = glm_table.groupby(["family", "model"], sort=False)["gain"].mean().rename("mean of the mice")
    _spread = glm_table.groupby(["family", "model"], sort=False)["gain"].agg(["min", "max"])
    pd.concat([_mean, _spread], axis=1).round(1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (the three cohorts, 14 December):

    - **History** is worth the most after the sound (GAD2: +50). The **last rewarded choice** gives almost all of it. "Previous choice" without splitting by reward is worse (GAD2: -7): an unrewarded choice is not repeated, so mixing it with the rewarded ones dilutes them. But the **unrewarded column on its own** adds only 0.5, and a slow trace 1 to 2.
    - **Sound:** low and high (2 weights) is nearly as good as anything; the 3 windows add 0 to 4; the 50 time weights add nothing on new sessions.
    - **Side x difficulty + fluctuations** is clearly the best (GAD2 +10, frequency project +12 over the raw counts). The raw counts use the tones twice: as the side and difficulty of the trial (the psychometric curve, which is not a straight line in the counts) and as their random fluctuations; giving each its own terms fits both.

    **The simplest good model:** bias + the side and difficulty of the trial + the low and high tones as fluctuations (2 weights) + the last rewarded choice (one weight). That is what we will use in the GLM-HMM. If fewer columns are needed, bias + low and high tones + the last rewarded choice (4 weights) loses little.

    ## 9. Why most GAD2 mice ignore the high tones (settled)

    **Settled on 14 December** (the user): the age and genetic background of the GAD2 mice; the younger mice of the frequency project use both octaves. The speakers will be calibrated soon; no more work on it here. What the data says, in every cohort of `COHORTS` (all the trials with a side choice before, mice with at least 3000 trials).

    ### Each frequency, in every cohort
    """)
    return


@app.cell
def _(
    BLUE,
    COHORTS,
    FREQUENCIES,
    GREY,
    cached_load,
    fit,
    kHz,
    mice_of,
    np,
    pd,
    plt,
    residuals,
):
    def high_tone_data(project):
        """The trials of a cohort for this section, with their residual tones (by frequency, and in the first 160 ms)."""
        t, lo, hi, ho = cached_load(project)
        keep = t["choice_1"].isin([1, -1]).to_numpy()
        t, ho = t[keep].reset_index(drop=True), ho[keep]
        g = (t["subject"].astype(str) + t["difficulty"].astype(str) + t["correct_side"].astype(str)).to_numpy()
        x = {
            "by_frequency": residuals(t[[f"n_{k}" for k in range(FREQUENCIES)]], g),
            "early_low": residuals(t[[f"early_{k}" for k in range(6)]].sum(1), g),
            "early_high": residuals(t[[f"early_{k}" for k in range(6, FREQUENCIES)]].sum(1), g),
            "conditions": pd.get_dummies(t["difficulty"].astype(str) + t["correct_side"].astype(str)).to_numpy(float),
            "last_trial": np.c_[t["choice_1"] * t["reward_1"], t["choice_1"] * ~t["reward_1"].astype(bool)],
            "left": t["first_choice"].eq("left").to_numpy(),
        }
        return t, ho, x, mice_of(t, 3000)


    high_tones = {project: high_tone_data(project) for project in COHORTS}
    _rows = {}
    for _project, (_t, _ho, _x, _mice) in high_tones.items():
        for _m, _i in _mice.items():
            _rows[_m] = fit(np.c_[_x["by_frequency"], _x["conditions"], _x["last_trial"]][_i], _x["left"][_i])[:FREQUENCIES]
    frequency_by_cohort = pd.DataFrame(_rows, index=kHz).T
    mouse_cohort = pd.Series({m: p for p, (_, _, _, mi) in high_tones.items() for m in mi})

    _fig, _axes = plt.subplots(1, len(COHORTS), figsize=(4 * len(COHORTS), 3.4), sharey=True)
    for _ax, (_project, _title) in zip(np.atleast_1d(_axes), COHORTS.items()):
        _w = frequency_by_cohort[mouse_cohort[frequency_by_cohort.index] == _project]
        for _part in (slice(0, 6), slice(6, 12)):
            _ax.plot(np.arange(FREQUENCIES)[_part], _w.iloc[:, _part].T, color=GREY, lw=1)
            _ax.plot(np.arange(FREQUENCIES)[_part], _w.iloc[:, _part].mean(), color=BLUE, lw=2.5, marker="o", ms=6)
        _ax.axhline(0, color="#8a8984", lw=0.8)
        _ax.set(title=f"{_title}, {len(_w)} mice", xticks=range(0, FREQUENCIES, 2), xticklabels=[f"{f:.0f}" for f in kHz[::2]], xlabel="Frequency (kHz)")
    np.atleast_1d(_axes)[0].set_ylabel("Weight on the choice\n(above 0: to the left)")
    _fig.tight_layout()
    _fig
    return high_tones, mouse_cohort


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see:**

    - **GAD2:** the high tones have no weight, except in NUO058.
    - **Unilateral sound:** they use the high tones up to about 31 kHz, and less and less at 35 and 40 kHz.
    - **Frequency project:** they use both octaves about the same, also 35 and 40 kHz (a bit less).

    So high tones that the mice use *can* come out of the speakers. The cohorts trained mostly in different boxes, but NUO058 uses the high tones in village01, and the other GAD2 mice ignore them also in village04 and village05.

    ### Loud and quiet trials

    If the high tones were near the threshold of hearing, they should count more in the louder trials (the mean loudness of a trial is random, 60 to 70 dB).
    """)
    return


@app.cell
def _(BLUE, COHORTS, ORANGE, fit, high_tones, mouse_cohort, np, pd, plt):
    _rows = []
    for _project, (_t, _ho, _x, _mice) in high_tones.items():
        for _m, _i in _mice.items():
            _loud = _t["loudness"].to_numpy()[_i] >= np.median(_t["loudness"].to_numpy()[_i])
            _lo, _hi = _x["by_frequency"][_i, :6].sum(1), _x["by_frequency"][_i, 6:].sum(1)
            for _half, _name in [(~_loud, "quiet"), (_loud, "loud")]:
                _w = fit(np.c_[_lo, _hi, _x["conditions"][_i], _x["last_trial"][_i]][_half], _x["left"][_i][_half])[:2]
                _rows.append({"mouse": _m, "trials": _name, "low tones": -_w[0], "high tones": _w[1]})
    _halves = pd.DataFrame(_rows).pivot(index="mouse", columns="trials")
    _fig, _axes = plt.subplots(1, len(COHORTS), figsize=(4 * len(COHORTS), 3.3), sharey=True)
    for _ax, (_project, _title) in zip(np.atleast_1d(_axes), COHORTS.items()):
        _h = _halves[mouse_cohort[_halves.index] == _project]
        for _tone, _color in [("low tones", BLUE), ("high tones", ORANGE)]:
            _ax.plot([0, 1], _h[_tone][["quiet", "loud"]].T, color=_color, lw=1, alpha=0.5)
            _ax.plot([0, 1], _h[_tone][["quiet", "loud"]].mean(), color=_color, lw=2.5, marker="o", ms=7, label=_tone.capitalize())
        _ax.axhline(0, color="#8a8984", lw=0.8)
        _ax.set(title=_title, xticks=[0, 1], xticklabels=["Quieter half", "Louder half"], xlim=(-0.3, 1.3))
    np.atleast_1d(_axes)[0].set_ylabel("Weight, toward the\ncorrect side")
    np.atleast_1d(_axes)[0].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see:** in the GAD2 mice the low tones count more in the louder trials, and the high tones stay at zero even in the loudest ones.

    ### Do the high tones change anything else?

    A tone that the mouse hears but does not use for the choice could still make it leave sooner. For each mouse, the effect of one more tone (residual) on the **reaction time** and on **how long it stays** (trials without a break; % change), and on **late breaks** (first attempt, after 200 ms; tones of the first 160 ms; log odds).
    """)
    return


@app.cell
def _(COHORTS, fit, high_tones, np, pd):
    from sklearn.linear_model import LinearRegression

    _rows = []
    for _project, (_t, _ho, _x, _mice) in high_tones.items():
        _broke = _t["fixation_break"].astype(bool).to_numpy()
        _first, _stay, _reaction = _ho[:, 0], _t["completed_hold"].to_numpy(), _t["reaction_time"].to_numpy()
        _at_risk, _late = ~_broke | (_first >= 0.2), _broke & (_first >= 0.2)
        _lo, _hi = _x["by_frequency"][:, :6].sum(1), _x["by_frequency"][:, 6:].sum(1)
        for _m, _i in _mice.items():
            _j = _i[~_broke[_i] & (_reaction[_i] > 0) & (_reaction[_i] < 2)]
            _rt = LinearRegression().fit(np.c_[_lo[_j], _hi[_j], _x["conditions"][_j]], np.log(_reaction[_j])).coef_[:2] * 100
            _k = _i[~_broke[_i] & (_stay[_i] < 1)]
            _hold = LinearRegression().fit(np.c_[_lo[_k], _hi[_k], _x["conditions"][_k]], np.log(_stay[_k])).coef_[:2] * 100
            _q = _i[_at_risk[_i]]
            _leave = fit(np.c_[_x["early_low"], _x["early_high"], _x["conditions"]][_q], _late[_q])[:2]
            _rows.append({"mouse": _m, "cohort": COHORTS[_project], "reaction time, low": _rt[0], "reaction time, high": _rt[1],
                          "stay, low": _hold[0], "stay, high": _hold[1], "late break, low": _leave[0], "late break, high": _leave[1]})
    pd.DataFrame(_rows).set_index("mouse").round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see:** in the GAD2 mice the low tones make them break more in every mouse; the high tones do **nothing**: not on the breaks, the reaction time or the time they stay. In the frequency project both kinds of tones make them leave sooner.

    ### Month by month, from the start of the training (GAD2)

    The GAD2 mice did the cloud of tones from April 2026, so most of their training was **before the sound fix** of 25 July. From those months we only use trials with no break, after a trial with no break (the same rule after the fix). This reads the files of the mice once (about 5 minutes, needs the cluster) and keeps the result in `gad2_history.parquet`.
    """)
    return


@app.cell
def _(BLUE, GREEN, GREY, INK, ORANGE, fit, np, pd, plt):
    import ast

    from common import FOLDER

    SOUND_FIX = pd.Timestamp("2026-07-25")
    HISTORY = FOLDER / "gad2_history.parquet"


    def attempts(text):
        """Number of attempts to hold, from the start times of hold_center_port."""
        try:
            values = ast.literal_eval(str(text).replace("nan", "None"))
        except (ValueError, SyntaxError):
            return np.nan
        return len(values) if isinstance(values, (list, tuple)) else 1


    def read_gad2_history():
        from lecilab_behavior_analysis.io.server import get_outpath
        from lecilab_behavior_analysis.metrics.sound import cloud_of_tones_levels
        from lecilab_behavior_analysis.preprocessing import prepare

        parts = []
        for mouse in [f"NUO0{n}" for n in range(57, 66)]:
            raw = pd.read_csv(get_outpath() + f"/COT_cannula_GAD2_data/sessions/{mouse}/{mouse}.csv", sep=";", low_memory=False)
            raw["date"] = pd.to_datetime(raw["date"])
            stimuli = raw.pop("auditory_stimulus")
            raw["position"] = np.arange(len(raw))
            df = prepare(raw.drop(columns=["Tup"], errors="ignore")).reset_index(drop=True)
            df["attempts"] = df["STATE_hold_center_port_START"].map(attempts)
            same = (df["date"] == df["date"].shift()) & (df["trial"] == df["trial"].shift() + 1)
            for name in ["attempts", "first_choice", "correct"]:
                df[f"previous_{name}"] = df[name].shift().where(same)
            clean = (df["stimulus_modality"].astype(str).str.contains("cot") & df["first_choice"].isin(["left", "right"])
                     & df["previous_first_choice"].isin(["left", "right"]) & df["attempts"].eq(1) & df["previous_attempts"].eq(1))
            df = df[clean].reset_index(drop=True)
            levels, _ = cloud_of_tones_levels(stimuli.iloc[df["position"].to_numpy()])
            played = ~np.isnan(levels).all(axis=(1, 2))
            df, on = df[played].reset_index(drop=True), np.nan_to_num(levels[played]) > 0
            df["low"], df["high"], df["subject"] = on[:, :6].sum((1, 2)), on[:, 6:].sum((1, 2)), mouse
            parts.append(df[["subject", "date", "trial", "difficulty", "correct_side", "first_choice", "correct",
                             "previous_first_choice", "previous_correct", "system_name", "low", "high"]])
        pd.concat(parts).to_parquet(HISTORY)


    if not HISTORY.exists():
        read_gad2_history()
    _history = pd.read_parquet(HISTORY)
    _history["month"] = _history["date"].dt.to_period("M").dt.to_timestamp() + pd.Timedelta(days=14)
    _by_group = _history.groupby(["subject", "month", "difficulty", "correct_side"], observed=True)
    for _tone in ("low", "high"):
        _history[f"{_tone}_residual"] = _history[_tone] - _by_group[_tone].transform("mean")
    _rows = []
    for (_mouse, _month), _x in _history.groupby(["subject", "month"]):
        if len(_x) < 800:
            continue
        _side = pd.get_dummies(_x["difficulty"].astype(str) + _x["correct_side"].astype(str)).to_numpy(float)
        _before = np.where(_x["previous_first_choice"] == "left", 1, -1)
        _was_rewarded = _x["previous_correct"].fillna(False).astype(bool).to_numpy()
        _w = fit(np.c_[_x["low_residual"], _x["high_residual"], _side, _before * _was_rewarded, _before * ~_was_rewarded], _x["first_choice"].eq("left"))[:2]
        _rows.append({"mouse": _mouse, "month": _month, "trials": len(_x), "low tones": -_w[0], "high tones": _w[1]})
    _months = pd.DataFrame(_rows)

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for _ax, _tone, _color in [(_axes[0], "low tones", BLUE), (_axes[1], "high tones", ORANGE)]:
        _ax.axvspan(_months["month"].min() - pd.Timedelta(days=20), SOUND_FIX, color="#f1f0ec", zorder=0)
        _ax.axhline(0, color="#8a8984", lw=0.8)
        for _mouse, _x in _months.groupby("mouse"):
            _special = _mouse == "NUO058"
            _ax.plot(_x["month"], _x[_tone], color=GREEN if _special else GREY, lw=2 if _special else 1, marker="o" if _special else None, ms=4)
        _mean = _months[_months["mouse"] != "NUO058"].groupby("month")[_tone].mean()
        _ax.plot(_mean.index, _mean.values, color=_color, lw=2.5, marker="o", ms=6)
        _ax.set(title=_tone.capitalize(), xlabel="Month")
        _ax.tick_params(axis="x", labelsize=8)
    _axes[0].set_ylabel("Weight, toward the\ncorrect side")
    _axes[0].text(_months["month"].min(), _axes[0].get_ylim()[1], "sound bug", va="top", color=INK, fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see:** before the fix (grey area) the weights are small; after it the weight of the low tones jumps and keeps growing (August to October). The high tones stay at zero in 8 mice; in NUO058 (green) they grow together with the low ones. So the GAD2 mice learned the tones after July, when they were already older, and most of them only the low ones. C57BL/6 mice lose the hearing of high frequencies with age (the *Cdh23* ahl allele), which fits.
    """)
    return


if __name__ == "__main__":
    app.run()
