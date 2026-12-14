import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Why do the mice break fixation, and what do they do after a break?

    For one cohort at a time. The choices and the kernels are in `choices.py`; the data comes from `fixation_breaks_dataset.ipynb` (sections 3 to 7, also `after_breaks.parquet`: what the mouse did after each break).

    1. When do they leave, and after what?
    2. Which tones make them leave?
    3. Only the first break, or all of them?
    4. How far back does the history go, for the breaks?
    5. Does strong evidence make them leave?
    6. Do they choose with what they heard before leaving?
    7. After a break, where do they go?
    8. Changes of mind
    9. What distinguishes the trials where they change their mind?
    10. What makes them change to the wrong side?
    11. Every cohort
    12. What it means, and next steps

    **How to use it.** Choose the cohort below: everything runs again for it (section 11 goes through every cohort of `COHORTS`, in `common.py`, where new cohorts are added). To run it without opening it, for another cohort:

    ```
    marimo export html breaks.py -o breaks.html -- --cohort COT_unilateral_sound_data
    ```

    **What the sound does after a break** (checked in `twoAFC.py`): leaving the center stops the sound, and the next poke loads **the same sound** and plays it again **from the start**. So in the next attempt the mouse hears again what it heard before the break, and then more. Only breaks after 200 ms are analysed in detail (decided on 11 December).
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from common import (BLUE, COHORT_COLORS, COHORTS, FOLDER, FREQUENCIES, GREEN, GREY, INK, ORANGE, POSITIONS, SOUND_START,
                        STYLE, TONE_STEP, cached_load, cohort_from_arguments, evidence, fit, for_kernels, frequencies, heard,
                        lines, mice_of, residuals, weights_by_mouse)

    plt.rcParams.update(STYLE)
    cohort = mo.ui.dropdown(options={name: project for project, name in COHORTS.items()},
                            value=COHORTS[cohort_from_arguments(mo)], label="Cohort")
    cohort
    return (
        BLUE,
        COHORTS,
        COHORT_COLORS,
        FOLDER,
        FREQUENCIES,
        GREEN,
        GREY,
        INK,
        ORANGE,
        POSITIONS,
        SOUND_START,
        TONE_STEP,
        cached_load,
        cohort,
        evidence,
        fit,
        for_kernels,
        frequencies,
        heard,
        lines,
        mice_of,
        mo,
        np,
        pd,
        plt,
        residuals,
        weights_by_mouse,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. When do they leave, and after what?

    Sections 1 to 4 and 6 use the same trials as the kernels of `choices.py`: the hold the cohort is asked for most often, a side choice in the trial before, mice with enough trials.

    For each 20 ms, the **risk of leaving**: of the trials where the mouse is still in the center, how many leave now. **Only the first attempt**. The trials are split by the tones heard until 60 ms before (`DELAY`): do they point **toward** the side of the last choice, or **away** from it? (Here the tones are simply high minus low; `choices.py` shows that most GAD2 mice only use the low ones.)
    """)
    return


@app.cell
def _(
    BLUE,
    ORANGE,
    SOUND_START,
    TONE_STEP,
    cached_load,
    cohort,
    for_kernels,
    frequencies,
    mice_of,
    np,
    pd,
    plt,
):
    data = cached_load(cohort.value)
    held, held_low, held_high, held_holds = for_kernels(*data)
    mice = mice_of(held)
    hold_asked = held["holding_time"].round(3).mode()[0]
    broke = held["fixation_break"].astype(bool).to_numpy()  # in the first attempt
    first_hold = held_holds[:, 0]  # duration of the first attempt
    previous, rewarded = held["choice_1"].to_numpy(), held["reward_1"].to_numpy(bool)
    _condition = held["difficulty"].astype(str) + held["correct_side"].astype(str)
    conditions = pd.get_dummies(_condition).to_numpy(float)
    groups = (held["subject"].astype(str) + _condition).to_numpy()
    loudness = held["loudness"].to_numpy() - 65
    high_minus_low = held_high.astype(float) - held_low  # in each position
    kHz = frequencies()

    DELAY = 3  # tone positions (60 ms) between the last tone that can count and leaving
    _steps = np.arange(DELAY, 12)
    _step_start = SOUND_START + _steps * TONE_STEP
    _so_far = np.cumsum(high_minus_low, axis=1)[:, _steps - DELAY]
    _inside = ~broke[:, None] | (first_hold[:, None] >= _step_start)
    _leaves = broke[:, None] & (first_hold[:, None] >= _step_start) & (first_hold[:, None] < _step_start + TONE_STEP)
    _toward = np.sign(_so_far * previous[:, None])  # 1 toward the last choice, -1 away, 0 tied


    def _risk(i, use, direction):
        at_risk = _inside[i] & use[i][:, None] & (_toward[i] == direction)
        return 100 * (_leaves[i] & at_risk).sum(0) / at_risk.sum(0)


    _fig, _axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for _ax, _use, _title in [(_axes[0], rewarded, "After a reward"), (_axes[1], ~rewarded, "After an error")]:
        for _direction, _color, _name in [(1, BLUE, "Toward the last choice"), (-1, ORANGE, "Away from it")]:
            _ax.plot((_step_start + TONE_STEP / 2) * 1000, np.mean([_risk(i, _use, _direction) for i in mice.values()], 0),
                     color=_color, lw=2.5, marker="o", ms=5, label=_name)
        _ax.set(title=_title, xlabel="Time from the center poke (ms)")
    _axes[0].legend(loc="upper left")
    _axes[0].set_ylabel("Risk of leaving\nin 20 ms (%)")
    _fig.tight_layout()
    _fig
    return (
        broke,
        conditions,
        data,
        first_hold,
        groups,
        held,
        held_holds,
        held_low,
        high_minus_low,
        hold_asked,
        kHz,
        loudness,
        mice,
        previous,
        rewarded,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): after a reward, when the tones so far point **toward** the last choice, they leave more, from about 200 ms. After an error the direction hardly matters. Before 200 ms it goes the other way (to sort out: `PLAN.md`). From here on we only look at **late breaks: after 200 ms**.

    ## 2. Which tones make them leave?

    The frequency kernel again, but now for leaving: how much one more tone of each frequency (in the first 160 ms, residual) raises the probability of a late break. Separately by the last trial.
    """)
    return


@app.cell
def _(
    BLUE,
    FREQUENCIES,
    ORANGE,
    broke,
    conditions,
    first_hold,
    groups,
    held,
    kHz,
    loudness,
    mice,
    np,
    plt,
    previous,
    residuals,
    rewarded,
    weights_by_mouse,
):
    LATE = 0.2
    at_risk = ~broke | (first_hold >= LATE)  # still in the center at 200 ms
    late = broke & (first_hold >= LATE)
    _first_tones = residuals(held[[f"early_{k}" for k in range(FREQUENCIES)]], groups)
    _model = np.c_[_first_tones, conditions, loudness]

    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for _ax, _use, _title in [(_axes[0], rewarded, "After a reward"), (_axes[1], ~rewarded, "After an error")]:
        _ax.axhline(0, color="#8a8984", lw=0.8)
        for _side, _color, _name in [(1, BLUE, "Last choice: left"), (-1, ORANGE, "Last choice: right")]:
            _w = weights_by_mouse(_model, late, mice, FREQUENCIES, at_risk & _use & (previous == _side))
            for _part in (slice(0, 6), slice(6, 12)):
                _ax.plot(np.arange(FREQUENCIES)[_part], _w[:, _part].T, color=_color, lw=0.5, alpha=0.35)
                _ax.plot(np.arange(FREQUENCIES)[_part], np.nanmean(_w, 0)[_part], color=_color, lw=2.5, marker="o", ms=5, label=_name if _part.start == 0 else None)
        _ax.set(title=_title, xticks=range(0, FREQUENCIES, 2), xticklabels=[f"{f:.0f}" for f in kHz[::2]], xlabel="Frequency (kHz)")
    _axes[0].set_ylabel("Weight on leaving too early")
    _axes[1].legend()
    _fig.tight_layout()
    _fig
    return at_risk, late


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): the **low tones** make them leave, and the high ones do almost nothing, like for the choices. After a rewarded **right** choice, one more low tone makes them leave more; after a rewarded **left** choice that effect is almost gone; after an error the last side does not matter. So a break looks like the start of a choice: the tones they use, and the last reward, act on both.

    ## 3. Only the first break, or all of them?

    The probability of breaking in each attempt, for the trials that get to it. The first attempt is the cleanest one: in the next ones the mouse has already heard the start of the sound.
    """)
    return


@app.cell
def _(
    BLUE,
    ORANGE,
    held,
    held_holds,
    hold_asked,
    mice,
    np,
    plt,
    previous,
    rewarded,
):
    _same_side = held["correct_side"].eq("left").to_numpy() == (previous > 0)  # the rewarded side is the side of the last choice
    ATTEMPTS = 5


    def _breaks_by_attempt(use):
        """% of breaks in each attempt, for each mouse, in the trials `use` that get to it."""
        result = np.full((len(mice), ATTEMPTS), np.nan)
        for m, i in enumerate(mice.values()):
            for n in range(ATTEMPTS):
                durations = held_holds[i[use[i]], n]
                durations = durations[~np.isnan(durations)]
                result[m, n] = 100 * np.mean(durations < hold_asked - 0.0005) if len(durations) else np.nan
        return result


    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    _x = np.arange(1, ATTEMPTS + 1)
    for _use, _color, _name in [(rewarded & _same_side, BLUE, "Same side as the last reward"), (rewarded & ~_same_side, ORANGE, "Other side")]:
        _axes[0].plot(_x, np.nanmean(_breaks_by_attempt(_use), 0), color=_color, lw=2.5, marker="o", ms=6, label=_name)
    for _level, _color in [("easy", "#164a8a"), ("medium", "#2a78d6"), ("hard", "#9cc3ee")]:
        _axes[1].plot(_x, np.nanmean(_breaks_by_attempt(held["difficulty"].eq(_level).to_numpy()), 0), color=_color, lw=2.5, marker="o", ms=6, label=_level)
    _axes[0].set(title="After a reward", xlabel="Attempt", xticks=_x, ylabel="Attempts that end in a break (%)")
    _axes[1].set(title="By difficulty (easy: the strongest evidence)", xlabel="Attempt", xticks=_x)
    _axes[0].legend()
    _axes[1].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - **The expectation only acts in the first attempt.** From the second on, they break the same on both sides: the mouse uses the last reward only until it has heard the sound once.
    - **The strength of the evidence acts in every attempt**: easy trials have more breaks, always.
    - After one break, another one is more likely, whatever the trial. Careful: only the trials that already had a break get to the second attempt, and those may be moments when the mouse is impatient.

    ## 4. How far back does the history go, for the breaks?

    Do the first tones make them leave more if they point to the side chosen 1, 2, 3... trials ago?
    """)
    return


@app.cell
def _(
    BLUE,
    ORANGE,
    at_risk,
    conditions,
    held,
    high_minus_low,
    late,
    lines,
    loudness,
    mice,
    np,
    plt,
    weights_by_mouse,
):
    BACK = 10
    _choices = held[[f"choice_{k}" for k in range(1, BACK + 1)]].to_numpy()
    _has_past = ~np.isnan(_choices).any(axis=1)
    _chosen = np.nan_to_num(_choices)
    _past_reward = held[[f"reward_{k}" for k in range(1, BACK + 1)]].to_numpy(bool)
    _after_reward, _after_error = _chosen * _past_reward, _chosen * ~_past_reward
    _e = high_minus_low[:, :8].sum(1)[:, None] / 5  # high minus low tones in the first 160 ms, in units of 5 tones
    _x = np.c_[_after_reward * _e, _after_error * _e, _after_reward, _after_error, _past_reward, _e, np.abs(_e), conditions, loudness]
    _w = weights_by_mouse(_x, late, mice, 2 * BACK, at_risk & _has_past)
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for _ax, _part, _color, _name in [(_axes[0], _w[:, :BACK], BLUE, "Rewarded choices"), (_axes[1], _w[:, BACK:], ORANGE, "Choices without reward")]:
        _ax.axhline(0, color="#8a8984", lw=0.8)
        lines(_ax, np.arange(1, BACK + 1), _part, _color)
        _ax.set(title=_name, xlabel="Trials back", xticks=[1, 4, 7, 10])
    _axes[0].set_ylabel("Effect on leaving of 5 tones\ntoward that choice")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): for the breaks too, only the last rewarded choice matters, and the one before it very little.

    ## 5. Does strong evidence make them leave?

    For each trial, the evidence of the **beginning of the sound** (the tones that start in the first 190 ms after the poke, 7 positions), as the mouse weighs it. Then, the first attempt of each trial: how long it lasted, and whether it was a break. Only the attempts that lasted at least 200 ms (the mouse heard all those tones), and only the hold that the cohort usually had to do. The trials are split in 7 groups of the same size, from the strongest evidence to the right to the strongest to the left.

    From here on, all the trials of the cohort (any hold), and the evidence **as each mouse weighs it**: w_low x (low tones - their average) + w_high x (high tones - their average), with each mouse's weights of the low and high tones on its choices. 0 is an average sound; above 0, evidence to the left.
    """)
    return


@app.cell
def _(BLUE, GREY, data, evidence, heard, np, pd, plt):
    trials, low, high, holds = data
    EARLY = 0.19  # s from the poke: the tones that start before this are "the beginning of the sound" (the first 7)


    def leaving_by_early_evidence(trials, low, high, holds, hard_only=False, n_groups=7):
        """Median duration of the first attempt (ms) and % of breaks, by the evidence of the beginning of the sound."""
        hold = trials["holding_time"].round(3)
        use = (holds[:, 0] >= 0.2) & hold.eq(hold.mode()[0]).to_numpy()
        if hard_only:
            use &= trials["difficulty"].eq("hard").to_numpy()
        early = evidence(trials, low, high, heard(np.full(len(trials), EARLY)))
        rows = []
        for mouse, i in trials[use].groupby("subject", observed=True).indices.items():
            i = np.flatnonzero(use)[i]
            group = pd.qcut(pd.Series(early[i]).rank(method="first"), n_groups, labels=False).to_numpy()
            for g in range(n_groups):
                j = i[group == g]
                rows.append({"mouse": mouse, "group": g, "stay (ms)": 1000 * np.median(holds[j, 0]),
                             "breaks (%)": 100 * (holds[j, 0] < trials["holding_time"].to_numpy()[j] - 1e-3).mean()})
        return pd.DataFrame(rows)


    def evidence_axis(ax, n_groups=7, what="Evidence at the beginning of the sound"):
        ax.set(xticks=[0, n_groups // 2, n_groups - 1], xlabel=what)
        ax.set_xticklabels(["Strong\nto the right", "Ambiguous", "Strong\nto the left"])


    _fig, _axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for _row, (_hard_only, _name) in enumerate([(False, "All trials"), (True, "Hard trials only")]):
        _table = leaving_by_early_evidence(trials, low, high, holds, _hard_only)
        for _ax, _measure in zip(_axes[_row], ["stay (ms)", "breaks (%)"]):
            _wide = _table.pivot(index="group", columns="mouse", values=_measure)
            _ax.plot(_wide.index, _wide, color=GREY, lw=1)
            _ax.plot(_wide.index, _wide.mean(1), color=BLUE, lw=2.5, marker="o", ms=6)
            _ax.set(title=f"{_name}: {'first attempt, median duration' if 'stay' in _measure else 'first attempt is a break'}", ylabel=_measure.capitalize())
    for _ax in _axes[1]:
        evidence_axis(_ax)
    _fig.tight_layout()
    _fig
    return evidence_axis, high, holds, leaving_by_early_evidence, low, trials


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - **All trials: yes, mostly on one side.** When the beginning of the sound is ambiguous they stay longest and break least. When it clearly points to one side they leave sooner and break more, much more when it points to the right (many low tones, the tones these mice use).
    - **But most of it is the difficulty.** The two ends are the easy trials. Within the hard trials the effect is much flatter, and in most GAD2 mice what is left is "more low tones, sooner out", which may be loudness as much as confidence (`choices.py`, section 6).

    ## 6. Do they choose with what they heard before leaving?

    **The question, with an example.** In a trial with one break, the mouse hears the first 10 tones and leaves too early. It comes back, the **same sound** starts again, and now it stays and hears the 10 tones again and then some new ones. Then it chooses.

    - **The break was a decision.** It had already decided with the first 10 tones. The new ones should count **little**.
    - **The break was only impatience.** It listens again as if nothing had happened. The new tones should count **as much as in any trial**.

    So we line up the tones with the moment of the break, and compare with trials without a break where we put a **pretend break** at the same times (the same kernel trials as in sections 1 to 4).
    """)
    return


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    POSITIONS,
    SOUND_START,
    TONE_STEP,
    broke,
    conditions,
    first_hold,
    fit,
    groups,
    held,
    held_low,
    mice,
    mo,
    np,
    pd,
    plt,
    previous,
    residuals,
    rewarded,
):
    AROUND = np.arange(-6, 7)  # tone positions before and after the break
    _time_low = -residuals(held_low, groups)
    _left = held["first_choice"].eq("left").to_numpy()
    _last_trial = np.c_[previous * rewarded, previous * ~rewarded]
    _one_break = held["breaks"].eq(1).to_numpy() & (first_hold >= 0.15)


    def _around_break(i, moment):
        """Weights of the low tones, lined up with the moment of the break (s from the center poke). NaN if too few trials."""
        if len(i) < 200:
            return np.full(len(AROUND), np.nan)
        last = np.floor((moment - SOUND_START) / TONE_STEP).astype(int)[:, None] + AROUND
        inside_sound = (last >= 0) & (last < POSITIONS)
        x = _time_low[i][np.arange(len(i))[:, None], np.clip(last, 0, POSITIONS - 1)] * inside_sound
        return fit(np.c_[x, _time_low[i].sum(1) - x.sum(1), conditions[i], _last_trial[i]], _left[i])[: len(AROUND)]


    _random = np.random.default_rng(0)
    _real, _pretend = [], []
    for _i in mice.values():
        _with_break, _without = _i[_one_break[_i]], _i[~broke[_i]]
        if len(_with_break) == 0:  # e.g. a hold of 0.1 s: no break after 150 ms
            _real.append(np.full(len(AROUND), np.nan))
            _pretend.append(np.full(len(AROUND), np.nan))
            continue
        _real.append(_around_break(_with_break, first_hold[_with_break]))
        _pretend.append(_around_break(_without, _random.choice(first_hold[_with_break], len(_without))))
    _real, _pretend = np.array(_real), np.array(_pretend)

    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.axhline(0, color="#8a8984", lw=0.8)
    _ax.axvline(10, color=INK, lw=1)
    _ax.plot(AROUND * TONE_STEP * 1000, np.nanmean(_pretend, 0), color=GREY, lw=2.5, marker="o", ms=5, label="No break (pretend break)")
    _ax.plot(AROUND * TONE_STEP * 1000, np.nanmean(_real, 0), color=BLUE, lw=2.5, marker="o", ms=5, label="One break")
    _ax.set(xlabel="Start of the tone, from the break (ms)", ylabel="Weight of the low tones\non the final choice",
            title="Tones heard before the break, and tones that were not")
    _ax.legend()
    _fig.tight_layout()
    _before, _after = AROUND < -1, AROUND > 1
    mo.vstack([_fig, pd.DataFrame({"before, one break": _real[:, _before].mean(1), "before, pretend": _pretend[:, _before].mean(1),
                                   "after, one break": _real[:, _after].mean(1), "after, pretend": _pretend[:, _after].mean(1)},
                                  index=list(mice)).round(3)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): after a break, the final choice depends **more** on the tones heard before it, and **less** on the tones that came later, even though the mouse stays the second time and can hear them. This supports "the break was a decision". Cautions: the tones before the break were heard twice, which can raise their weight (but does not explain why the later ones count less); and trials with and without a break may be different kinds of trials.

    ## 7. After a break, where do they go?

    For the **last break** of each trial (the one right before the completed hold), whatever its number in the trial: the first side port they poke before coming back to the center, if any. Section 8 compares the breaks by their number.
    """)
    return


@app.cell
def _(FOLDER, GREEN, GREY, ORANGE, holds, mo, np, pd, plt, trials):
    after = pd.read_parquet(FOLDER / "after_breaks.parquet")


    def with_last_break(trials, holds):
        """Trials with at least one break, with what the mouse did after the last one."""
        has = trials["breaks"].gt(0).to_numpy() & (trials["breaks"] < holds.shape[1]).to_numpy()
        t = trials[has].copy()
        t["position"] = np.flatnonzero(has)
        t["attempt"] = t["breaks"].astype(int) - 1
        t = t.merge(after, on=["row", "attempt"], how="inner")
        t["hold_before_break"] = holds[t["position"], t["attempt"]]
        t["final_hold"] = holds[t["position"], t["attempt"] + 1]
        side = t["side_poke"].astype(str)
        t["poked"] = side.isin(["left", "right"])
        t["change_of_mind"] = t["poked"] & (side != t["first_choice"].astype(str))
        t["poke_correct"] = side == t["correct_side"].astype(str)
        return t


    broken = with_last_break(trials, holds)
    _side = broken["side_poke"].astype(str)
    _what = pd.DataFrame({
        "back to the center": _side.eq("none"),
        "side port, the correct one": broken["poked"] & broken["poke_correct"],
        "side port, the wrong one": broken["poked"] & ~broken["poke_correct"],
    }).groupby(broken["subject"].to_numpy()).mean() * 100

    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _bottom = np.zeros(len(_what))
    for (_name, _values), _color in zip(_what.items(), [GREY, GREEN, ORANGE]):
        _ax.bar(_what.index, _values, bottom=_bottom, color=_color, label=_name, edgecolor="white", width=0.7)
        _bottom += _values
    _ax.set(ylabel="Last breaks (%)", title="After the last break, the first thing they do")
    _ax.tick_params(axis="x", rotation=45)
    _ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Time from leaving the center to the side poke, median: {broken['to_side'].median():.2f} s. "
                           f"Back in the center, median: {broken.loc[broken['poked'], 'back_to_center'].median():.2f} s.")])
    return after, broken, with_last_break


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Do they poke the side that the tones heard **before the break** point to (as the mouse weighs them)?
    """)
    return


@app.cell
def _(BLUE, GREY, broken, evidence, evidence_axis, heard, high, low, pd, plt):
    _poked = broken[broken["poked"]].reset_index(drop=True)
    _poked["evidence_before"] = evidence(_poked, low[_poked["position"]], high[_poked["position"]], heard(_poked["hold_before_break"]))
    _poked["group"] = _poked.groupby("subject", observed=True)["evidence_before"].transform(lambda e: pd.qcut(e.rank(method="first"), 7, labels=False))
    _goes = (_poked.assign(left=_poked["side_poke"].astype(str).eq("left")).groupby(["subject", "group"], observed=True)["left"].mean() * 100).unstack(0)
    _fig, _ax = plt.subplots(figsize=(5.5, 3.4))
    _ax.plot(_goes.index, _goes, color=GREY, lw=1)
    _ax.plot(_goes.index, _goes.mean(1), color=BLUE, lw=2.5, marker="o", ms=6)
    _ax.axhline(50, color="#8a8984", lw=0.8)
    evidence_axis(_ax, what="Evidence heard before the break")
    _ax.set(ylabel="Side poke to the left (%)", title="The side poke after the break follows the tones")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): after about half of the breaks they go straight back to the center, and after the other half they first poke a side port, most of the times the correct one, and the one the tones heard before the break point to. So these pokes are choices, made with the sound they heard.

    ## 8. Changes of mind

    A **change of mind**: after the last break the mouse pokes one side ("the poke"), and after the completed hold it chooses the other one. Also: how often they poked **both** side ports before coming back to the center.
    """)
    return


@app.cell
def _(broken, pd):
    def changes_table(broken):
        """For each mouse: how often they change their mind, and whether the changes fix mistakes."""
        poked = broken[broken["poked"]]
        change = poked["change_of_mind"]
        by_mouse = lambda x: x.groupby(poked["subject"][x.index], observed=True).mean() * 100  # noqa: E731
        return pd.DataFrame({
            "trials with a side poke after the last break": poked.groupby("subject", observed=True).size(),
            "changes of mind (%)": by_mouse(change),
            "final choice correct after a change: it fixed a wrong poke (%)": by_mouse(poked["correct"][change].astype(float)),
            "final choice correct, without a change (%)": by_mouse(poked["correct"][~change].astype(float)),
            "poked both side ports, in the changes (%)": by_mouse(poked["both_sides"][change].astype(float)),
            "poked both side ports, without a change (%)": by_mouse(poked["both_sides"][~change].astype(float)),
        })


    changes_table(broken).round(1)
    return (changes_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): 6 to 13% of the side pokes are followed by the other choice. About three quarters of those changes **fix a mistake** (the poke was on the wrong side, and the final choice is correct). Still, the trials with a change end correct less often than those without: changing is a sign of a hard trial. Poking **both** side ports before coming back is rare (about 1% of the changes, 0.2% without a change): the mouse does not try the other port on its way back.

    ### Is it different after the first break or the seventh?

    Until here, only the **last break** of each trial. Now **every break**: after break number 1, 2, 3... of a trial, how often they poke a side port, and how often that poke is **not the final choice**. The percentages are the mean of the mice (only groups with at least 50 breaks in a mouse).
    """)
    return


@app.cell
def _(BLUE, ORANGE, after, mo, np, plt, trials):
    def every_break(trials):
        """Every break of the trials with a break: what the mouse did after it, and whether its side poke was the final choice."""
        b = after.merge(trials.loc[trials["breaks"].gt(0), ["row", "subject", "breaks", "first_choice"]], on="row")
        b = b[b["attempt"] < b["breaks"]].copy()
        b["break"] = (b["attempt"] + 1).clip(upper=6)  # 6: the sixth or later
        b["last"] = b["attempt"] + 1 == b["breaks"]
        side = b["side_poke"].astype(str)
        b["poked"] = side.isin(["left", "right"])
        b["change"] = np.where(b["poked"], side != b["first_choice"].astype(str), np.nan)
        return b


    def by_break(b, min_breaks=50):
        """% of breaks followed by a side poke, and % of those pokes that are not the final choice (mean of the mice)."""
        per_mouse = b.groupby(["subject", "last", "break"], observed=True).agg(side_poke=("poked", "mean"), change=("change", "mean"), n=("poked", "size"))
        return 100 * per_mouse[per_mouse["n"] >= min_breaks][["side_poke", "change"]].groupby(["last", "break"]).mean()


    def break_axis(ax):
        ax.set(xticks=range(1, 7), xticklabels=["1", "2", "3", "4", "5", "6+"], xlabel="Break number in the trial")


    _breaks = every_break(trials)
    _summary = by_break(_breaks)
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for _ax, _measure, _title in zip(_axes, ["side_poke", "change"], ["Breaks followed by a side poke (%)", "Side pokes that are not the final choice (%)"]):
        for _last, _color, _label in [(True, BLUE, "the last break of the trial"), (False, ORANGE, "an earlier break")]:
            _s = _summary.loc[_last, _measure]
            _ax.plot(_s.index, _s, color=_color, lw=2.5, marker="o", ms=6, label=_label)
        break_axis(_ax)
        _ax.set(title=_title, ylim=(0, None))
    _axes[0].legend()
    _fig.tight_layout()
    mo.vstack([_fig, _breaks.groupby(["break", "last"]).size().unstack().rename(columns={True: "last breaks", False: "earlier breaks"})])
    return break_axis, by_break, every_break


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - **After the first break or a later one, about the same.** About half of the last breaks are followed by a side poke, and a bit fewer of the earlier ones (40 to 45%).
    - **Changes become a bit rarer as the breaks pile up:** after the last break, from about 9% when it is the first break of the trial to 5% when it is the sixth or later. A mouse that has broken many times has heard the start of the sound many times, so its poke is better informed.

    So the proportions above, made with the last break of each trial, are not driven by trials with many breaks: most last breaks are the first or the second one of the trial.

    ## 9. What distinguishes the trials where they change their mind?

    Only the trials with a side poke after the last break. **"The poke"** is that side poke, and a change of mind is a final choice on the other side. For each mouse, a logistic regression:

    > log odds of changing = bias + w1 x predictor 1 + w2 x predictor 2 + ...

    The predictors, all of them measured **for the poked side** (positive: more reason to keep the poke):

    - **evidence before the break:** the tones heard in the attempt that ended in the break (the sound stops when they leave), as the mouse weighs them. High: the tones pointed to the side they then poked. Near 0: the poke was a guess. Negative: the poke went against the tones.
    - **new evidence in the final hold:** the tones of the final hold that were **not** heard before the break (the sound starts again from the beginning, so the first ones are heard twice and do not count here). Negative: the new tones point to the other side.
    - **last reward, for the poked side:** +1 if the last trial was rewarded on the poked side, -1 if it was rewarded on the other side, 0 if it was not rewarded.
    - **hold before the break:** how long the mouse held in the center in the attempt that ended in the break. The longer it held, the more tones it heard before leaving.
    - **final hold duration:** how long the completed hold lasted. They can stay longer than they have to; the longer they stay, the more new tones they hear.
    - **time away from the center:** from leaving the center at the break to the next center poke (log): going to the side port, maybe waiting there, and coming back.
    - **breaks in the trial.**

    Each predictor is standardized within the mouse (mean 0, SD 1).

    **How to read a weight.** One SD more of the predictor multiplies the odds of changing by e^weight. A weight of -1: one SD more makes changes 2.7 times less likely (e^-1 = 0.37); one SD **less** makes them 2.7 times more likely. For the evidence predictors, "one SD less" means "one SD more **against** the poke". So:

    - **evidence before the break, weight about -1:** a trial whose tones before the break pointed to the poke 1 SD more than the average trial has about a third of the odds of a change. A poke that went 1 SD against the tones has about 2.7 times the odds.
    - **new evidence in the final hold, weight about -0.4:** new tones 1 SD for the poke, 0.67 times the odds; 1 SD against the poke, 1.5 times the odds.

    Negative weights here are what we expect from a mouse that listens: the more the tones support the poke, the fewer changes. It is not because changes are rare (that only changes the bias).
    """)
    return


@app.cell
def _(
    BLUE,
    COHORTS,
    broken,
    cohort,
    evidence,
    fit,
    heard,
    high,
    low,
    mo,
    np,
    pd,
    plt,
):
    PREDICTORS = ["evidence before the break", "new evidence in the final hold", "last reward, for the poked side",
                  "hold before the break", "final hold duration", "time away from the center", "breaks in the trial"]


    def change_predictors(broken, low, high):
        """The predictors of a change of mind, for the poked side, for the trials with a side poke after the last break."""
        poked = broken[broken["poked"]].reset_index(drop=True)
        lo, hi, p = low[poked["position"]], high[poked["position"]], poked
        toward = np.where(p["side_poke"].astype(str) == "left", 1, -1)
        before, final = heard(p["hold_before_break"]), heard(p["final_hold"])
        was_rewarded = p["previous_correct"].fillna(False).astype(bool).to_numpy()
        last_reward = np.where(p["previous_first_choice"].astype(str) == p["side_poke"].astype(str), 1, -1) * was_rewarded
        x = pd.DataFrame({
            PREDICTORS[0]: toward * evidence(p, lo, hi, before),
            PREDICTORS[1]: toward * evidence(p, lo, hi, final & ~before),
            PREDICTORS[2]: last_reward.astype(float),
            PREDICTORS[3]: p["hold_before_break"],
            PREDICTORS[4]: p["final_hold"],
            PREDICTORS[5]: np.log(p["back_to_center"].clip(lower=0.05)),
            PREDICTORS[6]: p["breaks"].astype(float),
        })
        return poked, x


    def change_weights(broken, low, high, poke_correct=None, min_changes=30):
        """
        Each mouse's weights on changing its mind. poke_correct True or False: only the trials whose poke was on the
        correct (or the wrong) side. Only the mice with at least min_changes changes and as many trials without a change.
        """
        poked, x = change_predictors(broken, low, high)
        if poke_correct is not None:
            keep = poked["poke_correct"] == poke_correct
            poked, x = poked[keep], x[keep]
        rows = {}
        for mouse, i in poked.groupby("subject", observed=True).groups.items():
            change = poked.loc[i, "change_of_mind"]
            if min(change.sum(), (~change).sum()) >= min_changes:
                z = (x.loc[i] - x.loc[i].mean()) / x.loc[i].std()
                rows[mouse] = fit(z, change)
        return pd.DataFrame(rows, index=PREDICTORS).T


    def weights_plot(ax, w, color=BLUE, offset=0.0, label=None):
        y = np.arange(len(PREDICTORS))[::-1] + offset
        for _, row in w.iterrows():
            ax.plot(row.to_numpy(), y, ls="", marker="o", ms=4, color=color, alpha=0.35)
        ax.plot(w.mean().to_numpy(), y, ls="", marker="|", ms=14, mew=3, color=color, label=label)
        ax.axvline(0, color="#8a8984", lw=0.8)
        ax.set(yticks=np.arange(len(PREDICTORS))[::-1], yticklabels=PREDICTORS, xlabel="Weight on changing its mind (per SD)")


    change_weights_shown = change_weights(broken, low, high)
    _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
    weights_plot(_ax, change_weights_shown)
    _ax.set_title(f"{COHORTS[cohort.value]}: each mouse (dots) and the mean (line)")
    _fig.tight_layout()
    _odds = np.exp(change_weights_shown.mean()).rename("odds of changing, x per SD (mean weight)")
    mo.vstack([_fig, change_weights_shown.round(2), _odds.round(2).to_frame().T])
    return PREDICTORS, change_predictors, change_weights, weights_plot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2; the same in every mouse):

    1. **Evidence before the break** is the strongest sign (about -1.1: x0.33 per SD for the poke). When the poke was a guess or went against the tones, they change.
    2. **New evidence in the final hold** also counts (about -0.4: x0.67 per SD for the poke, x1.5 per SD against it): when the new tones point to **the other side**, they change; when they confirm the poke, they keep it. It counts less than the evidence before the break, as in section 6 (after a break, the final choice relies more on what they heard before it). But the new tones are not ignored.
    3. **Last reward:** they change less when the last reward was on the poked side, and more when it was on the other side.
    4. **Two durations, two different things.** *Hold before the break*: a longer hold means more tones heard before leaving, a better informed poke, **fewer** changes (beyond the evidence itself). *Time away*: the longer they are out of the center after the break, the **more** they change (x1.3 per SD; median 0.98 s in the changes against 0.87 s without). It is not that they try the other port (rare, section 8): they may wait longer at the poked port for a reward that does not come, or come back more slowly. The videos can tell which. And a longer **final hold**, more changes: the mice that change their mind take their time in the center too.
    5. Breaks in the trial: little.

    The same thing without a model. For each mouse, the two evidences in the trials where they kept the poke and where they changed (in SD of the mouse), and how often the tones point **against** the poke.
    """)
    return


@app.cell
def _(
    BLUE,
    GREY,
    PREDICTORS,
    broken,
    change_predictors,
    high,
    low,
    mo,
    pd,
    plt,
):
    _poked, _x = change_predictors(broken, low, high)
    _z = _x[PREDICTORS[:2]].groupby(_poked["subject"]).transform(lambda v: (v - v.mean()) / v.std())  # SD of each mouse
    _means = _z.groupby([_poked["subject"], _poked["change_of_mind"]]).mean()
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for _ax, _name in zip(_axes, PREDICTORS[:2]):
        _wide = _means[_name].unstack()  # mice x (kept, changed)
        _ax.axhline(0, color="#8a8984", lw=0.8)
        _ax.plot([0, 1], _wide.T, color=GREY, lw=1, marker="o", ms=4)
        _ax.plot([0, 1], _wide.mean(), color=BLUE, lw=2.5, marker="o", ms=7)
        _ax.set(xticks=[0, 1], xticklabels=["Kept the poke", "Changed"], xlim=(-0.4, 1.4), title=_name.capitalize(), ylabel="For the poked side\n(SD of the mouse)")
    _against = pd.DataFrame({"before the break": _x[PREDICTORS[0]] < 0, "in the final hold (new)": _x[PREDICTORS[1]] < 0})
    _against["both"] = _against.all(axis=1)
    _share = (100 * _against).groupby([_poked["subject"], _poked["change_of_mind"]]).mean().groupby(level=1).mean().T
    _share.columns = ["Kept the poke", "Changed"]
    _share.plot.barh(ax=_axes[2], color=[GREY, BLUE], width=0.7)
    _axes[2].invert_yaxis()
    _axes[2].set(xlabel="Trials (%), mean of the mice", ylabel="", title="The tones point against the poke...", xlim=(0, 100))
    _axes[2].legend(loc="lower right")
    _fig.tight_layout()
    mo.vstack([_fig, _share.round(1)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2): when they keep the poke, the tones before the break point against it in 13% of the trials, and the new tones in 18%. When they change, 60% and 64%, and both against it in half of them. So a change of mind usually starts from a poke that went **against** the tones heard before the break (a guess, or the history), and the new tones also point the other way.

    Why do the tones before and after the break usually agree? Not because of where the sound comes from (it is not lateralized): every position of a trial's sound is drawn with the same proportion of low and high tones, set by the trial's correct side and difficulty. So the tones before and after a break are two samples of the same sound, and they mostly point the same way; a mismatch between them is not what drives most changes.

    ## 10. What makes them change to the wrong side?

    About a quarter of the changes go the wrong way: the poke was on the correct side and the final choice is wrong. The same regression, fitted apart in the trials whose poke was **correct** (a change is a mistake) and in those whose poke was **wrong** (a change fixes it).
    """)
    return


@app.cell
def _(
    COHORTS,
    GREEN,
    ORANGE,
    broken,
    change_predictors,
    change_weights,
    cohort,
    high,
    low,
    mo,
    plt,
    weights_plot,
):
    _poked = change_predictors(broken, low, high)[0]
    _rates = 100 * _poked.groupby(["subject", "poke_correct"], observed=True)["change_of_mind"].mean().unstack()
    _rates.columns = ["changes after a wrong poke: fixes (%)", "changes after a correct poke: mistakes (%)"]
    _rates["changes that are mistakes (%)"] = 100 * (1 - _poked[_poked["change_of_mind"]].groupby("subject", observed=True)["correct"].mean())
    _to_wrong, _to_correct = (change_weights(broken, low, high, poke_correct=c) for c in (True, False))
    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    weights_plot(_ax, _to_correct, GREEN, offset=0.15, label=f"Wrong poke: changes fix it ({len(_to_correct)} mice)")
    weights_plot(_ax, _to_wrong, ORANGE, offset=-0.15, label=f"Correct poke: changes are mistakes ({len(_to_wrong)} mice)")
    _ax.legend(loc="lower left", fontsize=8)
    _ax.set_title(f"{COHORTS[cohort.value]}: what makes them change, by the side of the poke")
    _fig.tight_layout()
    mo.vstack([_fig, _rates.round(1)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see** (GAD2):

    - About **2% of the correct pokes** are followed by a change (NUO058: 6%), against 20 to 50% of the wrong pokes. A quarter of the changes are mistakes only because correct pokes are much more common.
    - **Changes to the wrong side follow the same rules as the good ones:** weak evidence before the break (the correct poke was a lucky guess), new tones against the poke (in a hard trial part of the sound can point the wrong way), and the last reward on the other side.
    - **What is different: the final hold.** Wrong changes come with **long final holds** (weight +0.4, against about 0 for the good changes) and long times away. The good changes follow the tones; the wrong ones look like hesitation.

    ## 11. Every cohort

    The same, for each cohort in `COHORTS`.
    """)
    return


@app.cell
def _(
    COHORTS,
    COHORT_COLORS,
    break_axis,
    by_break,
    cached_load,
    change_weights,
    changes_table,
    every_break,
    evidence_axis,
    leaving_by_early_evidence,
    mo,
    pd,
    plt,
    weights_plot,
    with_last_break,
):
    _summaries, _all_weights, _leaving, _cohort_breaks, _wrong_weights = {}, {}, {}, {}, {}
    for _project, _name in COHORTS.items():
        _data = cached_load(_project)
        _broken = with_last_break(_data[0], _data[3])
        _summaries[_name] = changes_table(_broken).mean()
        _all_weights[_project] = change_weights(_broken, _data[1], _data[2])
        _leaving[_project] = leaving_by_early_evidence(*_data, hard_only=True)
        _cohort_breaks[_project] = by_break(every_break(_data[0]))
        _wrong_weights[_project] = change_weights(_broken, _data[1], _data[2], poke_correct=True, min_changes=20)

    _fig, _axes = plt.subplots(2, 2, figsize=(13, 7.4), gridspec_kw={"width_ratios": [1.5, 1]})
    for _k, (_project, _w) in enumerate(_all_weights.items()):
        weights_plot(_axes[0, 0], _w, COHORT_COLORS[_project], offset=0.25 - 0.25 * _k, label=f"{COHORTS[_project]} ({len(_w)})")
    _axes[0, 0].legend(loc="lower left", fontsize=8)
    _axes[0, 0].set_title("What makes them change their mind")
    for _k, (_project, _w) in enumerate(_wrong_weights.items()):
        weights_plot(_axes[1, 0], _w, COHORT_COLORS[_project], offset=0.25 - 0.25 * _k, label=f"{COHORTS[_project]} ({len(_w)})")
    _axes[1, 0].set_title("Correct poke: what makes them change to the wrong side")
    for _project, _table in _leaving.items():
        _wide = _table.pivot(index="group", columns="mouse", values="stay (ms)")
        _axes[0, 1].plot(_wide.index, _wide - _wide.mean(), color=COHORT_COLORS[_project], lw=0.6, alpha=0.4)
        _axes[0, 1].plot(_wide.index, (_wide - _wide.mean()).mean(1), color=COHORT_COLORS[_project], lw=2.5, marker="o", ms=5, label=COHORTS[_project])
    evidence_axis(_axes[0, 1])
    _axes[0, 1].set(ylabel="First attempt, median duration\n(ms, minus the mean of the mouse)", title="Hard trials: stay longer when ambiguous?")
    for _project, _s in _cohort_breaks.items():
        for _last, _ls in [(True, "-"), (False, ":")]:
            _axes[1, 1].plot(_s.loc[_last, "change"].index, _s.loc[_last, "change"], color=COHORT_COLORS[_project], ls=_ls, lw=2, marker="o", ms=4,
                             label=COHORTS[_project] if _last else None)
    break_axis(_axes[1, 1])
    _axes[1, 1].set(ylabel="Side pokes that are not\nthe final choice (%)", ylim=(0, None), title="By break number (solid: last break; dotted: earlier)")
    _axes[1, 1].legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, pd.DataFrame(_summaries).round(1)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to see:**

    - **The changes of mind follow the same rules in the three cohorts:** weak evidence before the break and new evidence against the poke make them change; more time away, more changes.
    - **Differences:** in the unilateral mice (hold of 0.1 s) the new evidence of the final hold counts **more** than the evidence before the break (their breaks are shorter, so they heard less before them), and neither the last reward nor the final hold duration counts.
    - The unilateral mice change their mind more often (about 20% against 6 to 13%), and in every cohort a bit less as the breaks pile up.
    - **Changes to the wrong side:** in the three cohorts they come with **long final holds** and with weak evidence before the break.
    - **Leaving and the beginning of the sound, in the hard trials:** in the three cohorts a small inverted V (5 to 15 ms): they stay a bit longer when the beginning is ambiguous, and the shortest stays come with strong evidence to the right.

    ## 12. What it means, and next steps

    - A break looks like the start of a choice: the tones they use and the last reward act on it, the final choice relies on the tones heard before it, and after half of the breaks they poke a side port, following those tones.
    - The final hold is a second chance, and the mice use it mostly to fix guesses: they change their mind when the poke went against the tones heard before the break, and the new tones also point the other way. The changes to the wrong side look different: long hesitations.
    - **Next** (`PLAN.md`): does a change of mind help in the next trial? Do the drugs change how often they change their mind, or its rules? In the GLM-HMM: are changes of mind, and the wrong ones, more common in some states? Is the mouse impatient in some moments of the session (after one break another one is more likely)?
    """)
    return


if __name__ == "__main__":
    app.run()
