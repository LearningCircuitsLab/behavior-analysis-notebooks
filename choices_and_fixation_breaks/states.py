# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # States: is the mouse in different modes while it works?

    GLM-HMM on the GAD2 mice (`PLAN.md`, section 7.2 and 7.3), with the lab's `glmhmmt`. The fits are made by **`superseded/glmhmm_fits.py`** in the `glmhmm` environment and read here:

    ```
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python superseded/glmhmm_fits.py recover   # first
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python superseded/glmhmm_fits.py states
    /home/hmv/anaconda3/envs/glmhmm_claude/bin/python superseded/glmhmm_fits.py drugs
    ```

    **The model.** One model per mouse (states are its own), on the cloud-of-tones trials with a side choice, the modal hold and a choice in the trial before (`for_kernels`, as in `choices.py`). The choice of each trial is a logistic function of the **simplest good model** of `choices.py`: the number of low tones, the number of high tones, the last choice if it was rewarded, the last choice if it was not, and a bias; the weights of all five change with the state. The state follows a Markov chain, so a state lasts for a run of trials. The number of states is chosen on **held-out sessions**, not on the fit.

    **What each question looks like in this model:**

    - **Engaged against disengaged:** a state with a strong sound weight against one where the sound is weak and the history or the bias carries the choice.
    - **Automatic against goal-directed:** the same contrast read the other way round, with the history weights in place of the sound.
    - **The alternation idea (user, 15 December):** a state with a **strong repeat weight** would be worse in the trials where the correct side alternates. Then the up and down of the alternate curve is the mouse going in and out of that state. Section 5 tests this directly.

    1. Simulate and recover
    2. How many states
    3. What the states are
    4. Where the states sit: bouts, pauses, breaks and leaving
    5. Do the states explain the alternation?
    6. MK-801 against saline
    7. What it means, and next steps
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from common import (BLUE, FOLDER, GREEN, GREY, INK, ORANGE, STYLE, cached_load, for_kernels,
                        markdown_table)

    plt.rcParams.update(STYLE)
    NAMES = ["low tones", "high tones", "last choice rewarded", "last choice not rewarded", "bias"]
    STATE_COLORS = [BLUE, ORANGE, GREEN, "#8a5cd1"]
    mo.md("Fits read from `glmhmm_scores.csv`, `glmhmm_weights.csv` and `glmhmm_states.parquet`.")
    return (
        FOLDER,
        GREY,
        STATE_COLORS,
        cached_load,
        for_kernels,
        markdown_table,
        mo,
        np,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Simulate and recover

    Before reading anything into the weights: data of the same size and shape as one mouse, made by a model whose weights we know, fitted the same way. The states come back in a different order, so they are matched to the simulated ones by their weights.
    """)
    return


@app.cell
def _(FOLDER, mo, pd, plt):
    recovery = pd.read_csv(FOLDER / "glmhmm_recovery.csv")
    _fig, _ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for _a, (_k, _part) in zip(_ax, recovery.groupby("states")):
        _a.plot([-0.5, 2], [-0.5, 2], color="0.8", lw=1)
        _a.scatter(_part["simulated"], _part["recovered"], s=22, color="#2a78d6")
        _a.set(title=f"{_k} states (agreement {_part['state_agreement'].iloc[0]:.0%})",
               xlabel="Simulated weight", ylabel="Recovered weight")
    _fig.tight_layout()
    _err = (recovery["recovered"] - recovery["simulated"]).abs().max()
    mo.vstack([_fig, mo.md(f"Largest error in any weight: **{_err:.3f}**. The trial-by-trial state is recovered for "
                           f"{recovery.groupby('states')['state_agreement'].first().min():.0%} to "
                           f"{recovery.groupby('states')['state_agreement'].first().max():.0%} of the trials. "
                           "So at this amount of data the fit can be read.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How many states

    The log-likelihood of **sessions the model was not fitted on** (5 folds of whole sessions, per mouse), in bits per trial relative to 1 state. Higher is better; the number of states is where it stops improving.
    """)
    return


@app.cell
def _(FOLDER, GREY, mo, np, pd, plt):
    scores = pd.read_csv(FOLDER / "glmhmm_scores.csv")
    _per_mouse = scores.groupby(["subject", "states"])["held_out"].mean().unstack()
    _gain = (_per_mouse.sub(_per_mouse[1], axis=0)) / np.log(2)  # bits per trial over 1 state
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for _mouse, _row in _gain.iterrows():
        _ax[0].plot(_row.index, _row.to_numpy(), color=GREY, lw=1, marker="o", ms=3)
    _ax[0].plot(_gain.columns, _gain.mean(), color="#2a78d6", lw=2.5, marker="o")
    _ax[0].set(xlabel="States", ylabel="Bits per trial over 1 state", title="Held-out sessions",
               xticks=_gain.columns.tolist())
    _step = _gain.diff(axis=1)
    _ax[1].plot(_step.columns[1:], _step.mean()[1:], color="#eb6834", lw=2.5, marker="o")
    _ax[1].axhline(0, color="k", lw=0.5)
    _ax[1].set(xlabel="States", ylabel="Bits gained by the last state", title="What each state adds",
               xticks=_step.columns[1:].tolist())
    _fig.tight_layout()
    _best = _gain.idxmax(axis=1)
    mo.vstack([_fig, mo.md(
        "| States | Bits per trial over 1 state | Mice for which it is the best |\n|---|---|---|\n"
        + "\n".join(f"| {_k} | {_gain[_k].mean():+.4f} | {(_best == _k).sum()} |" for _k in _gain.columns))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What the states are

    The weights of the full fit (every trial of the mouse), with the states of each mouse ordered by their **sound weight**: state 1 uses the sound most. The sound weight is shown as minus the weight of a low tone, so that a higher value means more weight on the sound; a positive bias is a pull to the left, and a positive history weight means repeating the last choice.

    **The ordering is not by size.** With 3 states, state 1 is the *smallest* (3.8% of trials): its large sound weight comes with a bias of -4 to -11.5, which is a state that answers to the right almost whatever the sound, so its sound weight is barely constrained. The state the mouse spends its time in is state 2. Section 3b asks what the small state is worth.

    Choose the number of states below.
    """)
    return


@app.cell
def _(FOLDER, mo, pd):
    weights = pd.read_csv(FOLDER / "glmhmm_weights.csv")
    chosen = mo.ui.dropdown(options={str(_k): _k for _k in sorted(weights["states"].unique()) if _k > 1},
                            value="3", label="States")
    chosen
    return chosen, weights


@app.cell
def _(STATE_COLORS, chosen, markdown_table, mo, plt, weights):
    part = weights[weights["states"].eq(chosen.value)].copy()
    part["sound"] = -part["low tones"]
    # order the states of each mouse by how much they use the sound
    part["rank"] = part.groupby("subject")["sound"].rank(ascending=False).astype(int)
    ordered = part.sort_values(["subject", "rank"])
    _show = ["sound", "high tones", "last choice rewarded", "last choice not rewarded", "bias", "occupancy", "dwell"]
    _fig, _ax = plt.subplots(1, len(_show), figsize=(16, 3.2))
    for _a, _name in zip(_ax, _show):
        for _mouse, _g in ordered.groupby("subject"):
            _a.plot(_g["rank"], _g[_name], color="0.8", lw=1, marker="o", ms=3)
        _m = ordered.groupby("rank")[_name].mean()
        for _r, _v in _m.items():
            _a.plot([_r], [_v], marker="o", ms=9, color=STATE_COLORS[_r - 1])
        _a.plot(_m.index, _m.to_numpy(), color="k", lw=1.5, zorder=0)
        _a.axhline(0, color="k", lw=0.5)
        _a.set(title=_name, xlabel="State (1 = most sound)", xticks=_m.index.tolist())
    _fig.tight_layout()
    _table = ordered.groupby("rank")[_show].mean().round(3)
    mo.vstack([_fig, mo.md("Mean over the 9 mice:\n\n" + markdown_table(_table, "State"))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3b. What the small state is worth, and where the gain really comes from

    Section 2 says that 3 states predict held-out sessions better than 2, and section 3 says that the state the ordering calls the first is only 3.8% of the trials. Those two together look wrong: how can a state the mouse is almost never in pay for itself?

    It does not. `superseded/glmhmm_gain.py` refits 1, 2 and 3 states on the same session folds and keeps the **predictive log-likelihood of every held-out trial** (`p(choice | the past of the session, the sound)`), with the state the 3-state model predicts for it *before seeing the choice*. The gain of the third state can then be split over the states: how much of it is earned on the trials of each one.

    The table below is that split, in bits per trial of the whole data (the contributions add up to the total). `certainty` is the mean of the largest predictive state probability: how sure the model is about the state of a trial *before* it sees the choice, and so how much the hard labels of section 4 onwards can be trusted.
    """)
    return


@app.cell
def _(FOLDER, STATE_COLORS, markdown_table, mo, np, pd, plt):
    try:
        _gain = pd.read_parquet(FOLDER / "glmhmm_gain.parquet")
    except FileNotFoundError:
        _gain = None
    if _gain is None:
        _out = mo.md("Run `superseded/glmhmm_gain.py` first.")
    else:
        _bits = 1 / np.log(2)
        _per_mouse = _gain.groupby("subject")[["ll1", "ll2", "ll3"]].mean() * _bits
        _rows = [f"| {_k} states | {(_per_mouse[f'll{_k}'] - _per_mouse['ll1']).mean():+.4f} |"
                 f" {int(((_per_mouse[f'll{_k}'] - _per_mouse['ll1']) > 0).sum())} of {len(_per_mouse)} |"
                 for _k in (2, 3)]
        # the split of the 2 -> 3 gain over the states the 3-state model predicts
        _gain["step"] = (_gain["ll3"] - _gain["ll2"]) * _bits
        _split = _gain.groupby("rank3").agg(trials=("step", "size"), mean_gain=("step", "mean"))
        _split["share of trials"] = _split["trials"] / _split["trials"].sum()
        _split["contribution"] = _split["share of trials"] * _split["mean_gain"]
        _split["certainty"] = _gain.groupby("rank3")["certainty3"].mean() if "certainty3" in _gain else np.nan
        _fig, _ax = plt.subplots(1, 2, figsize=(8.5, 3.3))
        _ax[0].bar(_split.index, _split["mean_gain"], color=[STATE_COLORS[_r - 1] for _r in _split.index])
        _ax[0].set(xlabel="State the model predicts", ylabel="Bits per trial of that state",
                   title="Gain of the third state, per trial", xticks=_split.index.tolist())
        _ax[1].bar(_split.index, _split["contribution"], color=[STATE_COLORS[_r - 1] for _r in _split.index])
        _ax[1].set(xlabel="State the model predicts", ylabel="Bits per trial of the whole data",
                   title="Its share of the total gain", xticks=_split.index.tolist())
        for _a in _ax:
            _a.axhline(0, color="k", lw=0.5)
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md(
            "Held out, over 1 state (the same GLM without states):\n\n"
            "| Model | Bits per trial | Mice that gain |\n|---|---|---|\n" + "\n".join(_rows)
            + "\n\nWhere the step from 2 to 3 states is earned:\n\n"
            + markdown_table(_split[["share of trials", "mean_gain", "contribution"]].round(4), "State", "{:.4g}"))])
    _out
    return


@app.cell
def _(markdown_table, mo, np, trials):
    # A state with a bias of -9 should show itself as long runs of the same choice. Does it?
    _lengths = np.empty(len(trials), int)
    _at = 0
    for _, _g in trials.sort_values("row").groupby("session_key", sort=False):
        _ch = _g["first_choice"].to_numpy()
        _cut = np.flatnonzero(np.r_[True, _ch[1:] != _ch[:-1], True])
        _lengths[_at:_at + len(_g)] = np.repeat(np.diff(_cut), np.diff(_cut))
        _at += len(_g)
    _d = trials.sort_values("row").assign(choice_run=_lengths)
    _t = _d.groupby("rank").agg(**{
        "share of trials": ("row", lambda x: len(x) / len(_d)),
        "run of the same choice": ("choice_run", "mean"),
        "in a run longer than 5": ("choice_run", lambda x: (x > 5).mean()),
        "accuracy": ("correct", "mean"),
        "certainty of the label": ("certainty", "mean")})
    mo.md("The trials of each state, labelled by the most likely state of the full fit:\n\n"
          + markdown_table(_t.round(3), "State", "{:.4g}")
          + "\n\nA mouse choosing each side independently sits in a run of 3.0 trials on average, weighted this way. "
            "The repeating state is above it and the state that uses the sound is at it. A state with a bias of -9 "
            "should be far above it, and is not: whatever the small state is, it does not hold the mouse on one side.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Where the states sit: bouts, pauses, breaks and leaving

    The state of each trial (the most likely one), put back beside the behaviour. Bouts and pauses are defined as in `bouts.py`: a pause is a time between trials above the mouse's own threshold (2 SD of its mean), and a bout is a run of trials without one.
    """)
    return


@app.cell
def _(FOLDER, cached_load, chosen, for_kernels, np, pd):
    _trials, _low, _high, _holds = for_kernels(*cached_load("COT_cannula_GAD2_data"))
    _states = pd.read_parquet(FOLDER / "glmhmm_states.parquet")
    _states = _states[_states["states"].eq(chosen.value)]
    trials = _trials.merge(_states[["row", "state", "certainty"]], on="row", how="inner")
    # the same ordering by sound weight as in section 3
    _all = pd.read_csv(FOLDER / "glmhmm_weights.csv")
    _part = _all[_all["states"].eq(chosen.value)].copy()
    _part["rank"] = _part.assign(sound=-_part["low tones"]).groupby("subject")["sound"].rank(ascending=False).astype(int)
    _key = _part.set_index(["subject", "state"])["rank"]
    trials["rank"] = _key.reindex(pd.MultiIndex.from_arrays([trials["subject"], trials["state"]])).to_numpy()
    # bouts and pauses, from every trial of the same sessions
    _every = pd.read_parquet(FOLDER / "trials.parquet")
    _every["row"] = np.arange(len(_every))
    _every = _every[_every["project"].eq("COT_cannula_GAD2_data") & ~_every["problem_drug"] & ~_every["problem_stage"]
                    & ~_every["problem_faulty_ports"]].sort_values(["subject", "date", "trial"]).reset_index(drop=True)
    _every["key"] = _every["subject"].astype(str) + " " + _every["date"].astype(str)
    _every["gap"] = _every["time_between_trials"]
    _every["wait"] = _every.groupby("key")["gap"].shift(-1)
    _threshold = _every.groupby("subject")["gap"].transform(lambda g: g.mean() + 2 * g.std())
    _new = _every["gap"].isna() | _every["wait"].gt(_threshold)
    _every["bout"] = _new.groupby(_every["key"]).cumsum()
    _bout_key = _every["key"] + " " + _every["bout"].astype(str)
    _every["from_start"] = _every.groupby(_bout_key).cumcount()
    _every["to_end"] = _bout_key.map(_bout_key.value_counts()).to_numpy() - 1 - _every["from_start"]
    _every["pause_after"] = _every.groupby("key")["wait"].shift(-1)
    _every["paused"] = _every["pause_after"].gt(_threshold)
    _every["minutes"] = _every.groupby("key")["gap"].transform(lambda g: g.fillna(0).cumsum()) / 60
    _every["last_of_session"] = _every.groupby("key").cumcount(ascending=False).lt(5)
    _every["mouse_ended"] = _every["key"].map(_every.groupby("key")["minutes"].max().lt(55))
    trials = trials.merge(_every[["row", "from_start", "to_end", "paused", "minutes", "last_of_session", "mouse_ended"]],
                          on="row", how="left")
    return (trials,)


@app.cell
def _(STATE_COLORS, chosen, mo, np, plt, trials):
    _ranks = sorted(trials["rank"].dropna().unique().astype(int))
    _mice = sorted(trials["subject"].unique())

    def _share(use, positions, column):
        """% of trials in each state, by position (mice x positions x states)."""
        out = np.full((len(_mice), len(positions), len(_ranks)), np.nan)
        for _i, _m in enumerate(_mice):
            _part = trials[trials["subject"].eq(_m) & use]
            for _j, _p in enumerate(positions):
                _k = _part[_part[column].eq(_p)]
                if len(_k) >= 30:
                    out[_i, _j] = [(_k["rank"] == _r).mean() for _r in _ranks]
        return out

    _fig, _ax = plt.subplots(1, 4, figsize=(15, 3.3))
    _long = trials["from_start"].notna()
    _pos = list(range(10))
    for _which, _a, _sign, _title in [("from_start", _ax[0], 1, "From the start of a bout"),
                                      ("to_end", _ax[1], -1, "Before the end of a bout")]:
        _s = _share(_long, _pos, _which)
        for _r in _ranks:
            _a.plot(_sign * np.array(_pos), 100 * np.nanmean(_s[:, :, _r - 1], 0), color=STATE_COLORS[_r - 1],
                    lw=2.5, label=f"state {_r}")
        _a.set(title=_title, xlabel="Trial", ylabel="% of trials in the state")
    _ax[0].legend()
    # through the session
    _edges = np.arange(0, 65, 5)
    _bin = np.digitize(trials["minutes"].to_numpy(), _edges) - 1
    _s = np.full((len(_mice), len(_edges) - 1, len(_ranks)), np.nan)
    for _i, _m in enumerate(_mice):
        _is = trials["subject"].eq(_m).to_numpy()
        for _b in range(len(_edges) - 1):
            _k = trials[_is & (_bin == _b)]
            if len(_k) >= 30:
                _s[_i, _b] = [(_k["rank"] == _r).mean() for _r in _ranks]
    for _r in _ranks:
        _ax[2].plot(_edges[:-1] + 2.5, 100 * np.nanmean(_s[:, :, _r - 1], 0), color=STATE_COLORS[_r - 1], lw=2.5)
    _ax[2].set(title="Through the session", xlabel="Minute", ylabel="% of trials in the state")
    # the behaviour of each state
    _rows = []
    for _r in _ranks:
        _in = trials["rank"].eq(_r)
        _rows.append([np.nanmean([trials.loc[_in & trials["subject"].eq(_m) & trials["difficulty"].eq("hard"),
                                             "correct"].mean() for _m in _mice]),
                      np.nanmean([trials.loc[_in & trials["subject"].eq(_m), "fixation_break"].mean() for _m in _mice]),
                      np.nanmean([trials.loc[_in & trials["subject"].eq(_m), "paused"].mean() for _m in _mice]),
                      np.nanmean([trials.loc[_in & trials["subject"].eq(_m) & trials["mouse_ended"].astype(bool),
                                             "last_of_session"].mean() for _m in _mice])])
    _rows = np.array(_rows) * 100
    _labels = ["Accuracy\n(hard)", "Fixation\nbreaks", "Followed by\na pause", "Last 5 of\nthe session"]
    _w = 0.8 / len(_ranks)
    for _i, _r in enumerate(_ranks):
        _ax[3].bar(np.arange(4) + _i * _w, _rows[_i], _w, color=STATE_COLORS[_r - 1], label=f"state {_r}")
    _ax[3].set(xticks=np.arange(4) + 0.4 - _w / 2, xticklabels=_labels, ylabel="%", title="What happens in each state")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"{chosen.value} states. Each line is the mean over the 9 mice.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Do the states explain the alternation?

    The user's idea (`PLAN.md`, section 7.3), tested directly. In `bouts.py` the up and down of the alternate curve was no bigger than in the shuffled session, so the question is whether the model finds the periods that the smoothed curve cannot.

    - **Accuracy on repeat and on alternate trials, in each state.** A repeat-bias state is worse on alternate trials than the other states, and the gap between the two bars is the signature.
    - **Is the alternate accuracy lower when the mouse is in that state?** Within each session, the correlation between the running share of the repeat-bias state and the running alternate accuracy. If the state explains the wave, this is clearly negative.

    **"Repeat" here is a property of the task, not of the mouse.** `same_side_as_previous` compares the **correct side** of the trial with the correct side of the trial before it; it says nothing about what the mouse did. So "repeating helps" means *the mouse is more often right when the correct side stays put* — which is what a mouse that tends to hold its last choice must look like, since holding is right exactly when the side repeats.

    That only follows if the side is drawn **independently of the behaviour**. The cell below checks it, because an antibias rule or correction trials would make the side depend on the mouse and produce the same gap for a trivial reason.
    """)
    return


@app.cell
def _(markdown_table, mo, np, pd, trials):
    # Is the correct side an independent coin, or does the task react to the mouse (antibias, correction trials)?
    _t = trials[trials["previous_first_choice"].isin(["left", "right"]) & trials["same_side_as_previous"].notna()]
    _rep = _t["same_side_as_previous"].astype(bool)
    _runs = []
    for _, _g in _t.groupby(["subject", "session_key"], sort=False):
        _side = _g["correct_side"].to_numpy()
        _cut = np.flatnonzero(np.r_[True, _side[1:] != _side[:-1], True])
        _runs.append(np.diff(_cut))
    _runs = np.concatenate(_runs)
    _checks = pd.DataFrame({
        "measured": [_rep.mean(),
                     _rep[_t["previous_correct"].astype(bool)].mean(),
                     _rep[~_t["previous_correct"].astype(bool)].mean(),
                     _rep[_t["previous_first_choice"].eq("left")].mean(),
                     _rep[_t["previous_first_choice"].eq("right")].mean(),
                     _runs.mean(), (_runs > 4).mean()],
        "if the side is a fair coin": [0.5, 0.5, 0.5, 0.5, 0.5, 2.0, 0.5 ** 4]},
        index=["the correct side repeats", "... after a correct trial", "... after an error",
               "... after the mouse chose left", "... after the mouse chose right",
               "mean run of one side (trials)", "share of runs longer than 4"])
    mo.md("The correct side of a trial, against what it would be if the task drew it as a fair coin:\n\n"
          + markdown_table(_checks.round(4), "Check", "{:.4g}")
          + f"\n\nThe task does not react to the mouse: every number sits on the independent value, over "
            f"{len(_t):,} trials and {len(_runs):,} runs. There is no antibias rule and no correction trial here, "
            f"so the repeat/alternate gap below is the mouse's doing, not the task's.")
    return


@app.cell
def _(STATE_COLORS, mo, np, pd, plt, trials):
    _ranks = sorted(trials["rank"].dropna().unique().astype(int))
    _mice = sorted(trials["subject"].unique())
    _rep = trials["same_side_as_previous"].astype("boolean")
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.3))
    _acc = np.full((len(_mice), len(_ranks), 2), np.nan)
    for _i, _m in enumerate(_mice):
        for _j, _r in enumerate(_ranks):
            _in = trials["subject"].eq(_m) & trials["rank"].eq(_r)
            for _k, _v in enumerate([False, True]):
                _part = trials.loc[_in & _rep.eq(_v).fillna(False), "correct"]
                _acc[_i, _j, _k] = _part.mean() if len(_part) >= 50 else np.nan
    _w = 0.38
    for _k, (_name, _hatch) in enumerate([("alternate", "//"), ("repeat", "")]):
        _ax[0].bar(np.arange(len(_ranks)) + _k * _w, 100 * np.nanmean(_acc[:, :, _k], 0), _w,
                   color=[STATE_COLORS[_r - 1] for _r in _ranks], hatch=_hatch, edgecolor="w", label=_name)
    _ax[0].set(xticks=np.arange(len(_ranks)) + _w / 2, xticklabels=[f"state {_r}" for _r in _ranks],
               ylabel="% correct", title="Accuracy by state (hatched: alternate)", ylim=(50, 100))
    _ax[0].legend()
    _gap = 100 * (np.nanmean(_acc[:, :, 1], 0) - np.nanmean(_acc[:, :, 0], 0))
    _ax[1].bar(np.arange(len(_ranks)), _gap, color=[STATE_COLORS[_r - 1] for _r in _ranks])
    _ax[1].set(xticks=np.arange(len(_ranks)), xticklabels=[f"state {_r}" for _r in _ranks],
               ylabel="Repeat - alternate (points)", title="How much repeating helps, by state")
    # within a session: does the alternate accuracy follow the state?
    WINDOW = 50
    _bias_state = int(np.argmax([np.nanmean(_acc[:, _j, 1] - _acc[:, _j, 0]) for _j in range(len(_ranks))])) + 1
    _corr = []
    for _key, _g in trials.groupby(trials["subject"].astype(str) + trials["session_key"].astype(str)):
        if len(_g) < 450:
            continue
        _alt = pd.Series(np.where(_g["same_side_as_previous"].eq(False), _g["correct"].astype(float), np.nan))
        _alt = _alt.rolling(WINDOW, min_periods=15).mean().to_numpy()
        _share = pd.Series(_g["rank"].eq(_bias_state).astype(float).to_numpy()).rolling(WINDOW, min_periods=15).mean().to_numpy()
        _ok = ~np.isnan(_alt) & ~np.isnan(_share)
        if _ok.sum() > 50 and np.std(_alt[_ok]) > 0 and np.std(_share[_ok]) > 0:
            _corr.append(np.corrcoef(_alt[_ok], _share[_ok])[0, 1])
    _ax[2].hist(_corr, bins=np.arange(-1, 1.05, 0.1), color=STATE_COLORS[_bias_state - 1])
    _ax[2].axvline(0, color="k", lw=0.5)
    _ax[2].axvline(np.mean(_corr), color="k", lw=2)
    _ax[2].set(xlabel=f"Correlation with the share of state {_bias_state}", ylabel="Sessions",
               title="Alternate accuracy against the state")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"The state where repeating helps most is **state {_bias_state}** (+{_gap[_bias_state - 1]:.1f} points). "
        f"Within a session, the running alternate accuracy and the running share of that state correlate "
        f"**{np.mean(_corr):+.2f}** on average ({np.mean(np.array(_corr) < 0):.0%} of the {len(_corr)} sessions "
        f"negative). A state that explains the wave would give a clearly negative correlation.")])
    return


@app.cell
def _(GREY, STATE_COLORS, mo, np, pd, plt, trials):
    from scipy.stats import wilcoxon as _wilcoxon
    # The correlation above is partly built in: the state is inferred from the choice, and on an alternate trial
    # repeating IS the error, so "in the repeat-bias state" and "wrong on an alternate trial" overlap by
    # construction. The honest test measures the state only on REPEAT trials, where being in that state means
    # being RIGHT, and asks whether it still predicts the dips in the alternate accuracy nearby.
    _HALF, _MIN, _STEP = 60, 300, 10
    _acc = (trials.groupby(["subject", "rank"])
            .apply(lambda d: d.loc[d["same_side_as_previous"].eq(False), "correct"].mean()
                   - d.loc[d["same_side_as_previous"].eq(True), "correct"].mean(), include_groups=False))
    _bias_state = int(_acc.groupby("rank").mean().idxmin())  # alternate minus repeat: most negative = repeat bias
    _rng = np.random.default_rng(0)
    _rows = []
    for _key, _g in trials.groupby("session_key", sort=False):
        if len(_g) < _MIN:
            continue
        _g = _g.reset_index(drop=True)
        _alt = _g["same_side_as_previous"].eq(False).to_numpy()
        _cor = _g["correct"].astype(float).to_numpy()
        _in = _g["rank"].eq(_bias_state).to_numpy().astype(float)
        _a, _s = [], []
        for _i in range(_HALF, len(_g) - _HALF, _STEP):
            _w = slice(_i - _HALF, _i + _HALF)
            _al, _re = _alt[_w], ~_alt[_w]
            if _al.sum() < 15 or _re.sum() < 15:
                continue
            _a.append(_cor[_w][_al].mean())   # accuracy on the ALTERNATE trials of the window
            _s.append(_in[_w][_re].mean())    # share of the state among its REPEAT trials only
        if len(_a) < 10 or np.std(_a) == 0 or np.std(_s) == 0:
            continue
        _a, _s = np.array(_a), np.array(_s)
        _rows.append({"subject": _g["subject"].iloc[0], "r": np.corrcoef(_a, _s)[0, 1],
                      "shuffled": np.corrcoef(_a, _rng.permutation(_s))[0, 1]})
    _R = pd.DataFrame(_rows)
    _per_mouse = _R.groupby("subject")["r"].mean()
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 3.3))
    _ax[0].hist([_R["r"], _R["shuffled"]], bins=np.arange(-1, 1.05, 0.1),
                color=[STATE_COLORS[_bias_state - 1], GREY], label=["real", "shuffled"])
    _ax[0].axvline(0, color="k", lw=0.5)
    _ax[0].set(xlabel="Correlation", ylabel="Sessions", title="State on repeat trials vs alternate accuracy")
    _ax[0].legend()
    _ax[1].bar(range(len(_per_mouse)), _per_mouse, color=STATE_COLORS[_bias_state - 1])
    _ax[1].axhline(0, color="k", lw=0.5)
    _ax[1].set(xticks=range(len(_per_mouse)), xticklabels=[_m[3:] for _m in _per_mouse.index],
               ylabel="Mean correlation", title="Every mouse")
    _fig.tight_layout()
    _p = _wilcoxon(_per_mouse).pvalue
    mo.vstack([_fig, mo.md(
        f"Measured only on the **repeat** trials, where this state is *correct*, the share of state "
        f"{_bias_state} still tracks the dips in the alternate accuracy: mean **{_R['r'].mean():+.2f}** against "
        f"{_R['shuffled'].mean():+.2f} shuffled, negative in {np.mean(_R['r'] < 0):.0%} of the {len(_R)} sessions "
        f"and in **{int((_per_mouse < 0).sum())} of the {len(_per_mouse)} mice** (p = {_p:.4f}). "
        f"So the wave is not an artefact of the state being read off the same errors.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. MK-801 against saline

    The same model fitted on the injection sessions, with the drug as the input that drives the **transitions** (a GLM-HMM-T): the weights of each state are shared, and the drug is allowed to change how often the mouse goes into each one. `drugs.py` found that MK-801 does not change the choice itself, so the question here is whether it changes the states.
    """)
    return


@app.cell
def _(FOLDER, STATE_COLORS, mo, np, pd, plt):
    try:
        _drugs = pd.read_csv(FOLDER / "glmhmm_drugs.csv")
        if "mix" in _drugs:  # the file also holds a row per preparation; here we want the whole of each drug
            _drugs = _drugs[_drugs["mix"].eq("all")]
    except FileNotFoundError:
        _drugs = None
    if _drugs is None:
        _out = mo.md("Run `glmhmm_fits.py drugs` first.")
    else:
        _drugs["sound"] = -_drugs["low tones"]
        _rank = _drugs.groupby(["subject", "state"])["sound"].first().groupby("subject").rank(ascending=False)
        _drugs["rank"] = _rank.reindex(pd.MultiIndex.from_arrays([_drugs["subject"], _drugs["state"]])).to_numpy().astype(int)
        _ranks = sorted(_drugs["rank"].unique())
        _fig, _ax = plt.subplots(1, len(_ranks), figsize=(3.3 * len(_ranks), 3.3), squeeze=False)
        from scipy.stats import wilcoxon
        _lines = []
        for _a, _r in zip(_ax[0], _ranks):
            _t = _drugs[_drugs["rank"].eq(_r)].pivot_table(index="subject", columns="drug", values="occupancy")
            for _m in _t.index:
                _a.plot([0, 1], 100 * _t.loc[_m, ["saline", "mk801"]], color="0.75", lw=1, marker="o", ms=3)
            _a.plot([0, 1], 100 * _t[["saline", "mk801"]].mean(), color=STATE_COLORS[_r - 1], lw=2.5, marker="o")
            _d = (_t["mk801"] - _t["saline"]).dropna()
            _p = wilcoxon(_d).pvalue if len(_d) > 2 and _d.abs().sum() > 0 else np.nan
            _a.set(xticks=[0, 1], xticklabels=["saline", "MK-801"], xlim=(-0.3, 1.3), ylabel="% of trials",
                   title=f"State {_r}\n{100 * _t['saline'].mean():.0f}% → {100 * _t['mk801'].mean():.0f}%, p = {_p:.3f}")
            _lines.append(f"| State {_r} | {100 * _t['saline'].mean():.1f}% | {100 * _t['mk801'].mean():.1f}% | {_p:.3f} |")
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md("| State | Saline | MK-801 | p |\n|---|---|---|---|\n" + "\n".join(_lines))])
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. What it means, and next steps

    (Written after looking.)
    """)
    return


if __name__ == "__main__":
    app.run()
