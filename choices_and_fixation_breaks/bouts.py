import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Working bouts: when do the mice work, and how do they work through a bout?

    For one cohort at a time (`PLAN.md`, section 7.1). In the village a mouse goes into the training box when it wants, does trials, and goes back to the home cage. So there are two kinds of rest:

    - **Between sessions.** The task decides much of it: after a session the mouse cannot start another one until a refractory period has passed (up to 8 h in `training_protocol.py`). A session ends when it reaches its maximum duration (up to 60 min) or when the mouse leaves.
    - **Within a session: pauses.** The mouse stays in the box but stops starting trials for a while. These are its own choice: a **working bout** is a run of trials without a long pause.

    1. Sessions: how long, how many, when, and how they end
    2. Pauses within a session
    3. Bouts
    4. Through a bout: the first and the last trials
    5. Through a session
    6. Before leaving
    7. Time of day
    8. Alternating against repeating, through the session
    9. What it means, and next steps

    **Data.** Only sessions **without injection**: the MK-801, muscimol and saline sessions are not looked at here (the predictions for MK-801 are written in `PLAN.md`, section 3, before looking). The sessions in which the mouse was put in the box by hand (`Manual`, a few with "no injection") are left out of sections 1 and 6, which are about the mouse's own timing. `time_between_trials` is the time from the start of a trial to the start of the next one, so it includes the trial itself (hold, run to the port, drinking) and the inter-trial interval.

    ```
    marimo export html bouts.py -o bouts.html -- --cohort COT_cannula_GAD2_data
    ```
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from common import (BLUE, COHORTS, FOLDER, GREEN, GREY, INK, ORANGE, STYLE, cached_load, cohort_from_arguments,
                        lines, mice_of, weights_by_mouse)

    plt.rcParams.update(STYLE)
    cohort = mo.ui.dropdown(options={name: project for project, name in COHORTS.items()},
                            value=COHORTS[cohort_from_arguments(mo)], label="Cohort")
    cohort
    return (BLUE, COHORTS, FOLDER, GREEN, GREY, INK, ORANGE, cached_load, cohort, lines, mice_of, mo, np, pd, plt,
            weights_by_mouse)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Sessions: how long, how many, when, and how they end

    Every trial of the sessions without injection (all the stimuli, also the trials without a choice). The time of each trial in its session is the sum of the times between trials.
    """)
    return


@app.cell
def _(FOLDER, cohort, np, pd):
    _all = pd.read_parquet(FOLDER / "trials.parquet")
    _all["row"] = np.arange(len(_all))
    every = _all[_all["project"].eq(cohort.value) & ~_all["problem_drug"] & ~_all["problem_stage"]
                 & ~_all["problem_faulty_ports"]].sort_values(["subject", "date", "trial"]).reset_index(drop=True)
    every["session_key"] = every["subject"].astype(str) + " " + every["date"].astype(str)
    every["gap"] = every["time_between_trials"]
    # the time a trial takes, from its start to the start of the next one (NaN for the last trial of the session).
    # A trial starts before the mouse pokes the center: a long one is mostly waiting for that poke (a pause before it)
    every["wait"] = every.groupby("session_key")["gap"].shift(-1)
    every["minute"] = every.groupby("session_key")["gap"].transform(lambda g: g.fillna(0).cumsum()) / 60
    every["clock"] = every["date"] + pd.to_timedelta(every["minute"], "min")
    sessions = every.groupby("session_key").agg(
        subject=("subject", "first"), start=("date", "first"), run_mode=("run_mode", "first"), trials=("trial", "size"),
        minutes=("minute", "last")).reset_index().sort_values(["subject", "start"])
    sessions["end"] = sessions["start"] + pd.to_timedelta(sessions["minutes"], "min")
    sessions["rest_hours"] = (sessions.groupby("subject")["start"].shift(-1) - sessions["end"]).dt.total_seconds() / 3600
    auto = sessions[sessions["run_mode"].eq("Auto")]
    return auto, every, sessions


@app.cell
def _(BLUE, GREY, auto, mo, np, plt):
    _fig, _ax = plt.subplots(1, 4, figsize=(13, 3))
    _ax[0].hist(auto["minutes"], bins=np.arange(0, 70, 2.5), color=BLUE)
    _ax[0].set(xlabel="Session length (min)", ylabel="Sessions", title="How long")
    _ax[1].hist(auto["trials"], bins=40, color=BLUE)
    _ax[1].set(xlabel="Trials in the session", title="How many trials")
    _ax[2].hist(auto["rest_hours"].dropna(), bins=np.arange(0, 30, 1), color=GREY)
    _ax[2].set(xlabel="Rest until the next session (h)", title="Rest between sessions")
    _ax[3].hist(auto["start"].dt.hour, bins=np.arange(25) - 0.5, color=GREY)
    _ax[3].set(xlabel="Hour of the start", title="When")
    _fig.tight_layout()
    at_cap = auto["minutes"].ge(55)
    _per_day = auto.groupby(["subject", auto["start"].dt.date]).size()
    mo.vstack([_fig, mo.md(
        f"{len(auto)} sessions of {auto['subject'].nunique()} mice in Auto mode. Median length {auto['minutes'].median():.0f} min, "
        f"{auto['trials'].median():.0f} trials; **{at_cap.mean():.0%} of the sessions last 55 min or more** (they reach the maximum "
        f"duration, about 60 min), the rest end earlier, when the mouse leaves. Rest until the next session: median "
        f"{auto['rest_hours'].median():.1f} h (the refractory period sets most of it). Sessions per mouse and day: median "
        f"{_per_day.median():.0f}.")])
    return (at_cap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Pauses within a session

    The time between trials, on a log scale. Most trials follow each other within 3 to 7 s; a long tail of pauses goes up to many minutes. Where the tail starts gives the pause that ends a bout: the dotted lines are the three thresholds tried (15, 30 and 60 s).

    **Where a pause sits.** A trial starts (in the task) before the mouse pokes the center, so a long time between the start of trial k and of trial k+1 is mostly time **inside trial k, before its first center poke** (checked in the raw data of NUO061: 87% of it, median; the punishment after an error lasts 3 s). So a pause is put **before** the trial that takes long: the mouse stopped after trial k-1 and came back to do trial k.
    """)
    return


@app.cell
def _(BLUE, GREY, INK, every, mo, np, plt):
    _gap = every["gap"].dropna()
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.2))
    _bins = np.logspace(np.log10(0.5), np.log10(3600), 60)
    _ax[0].hist(_gap, bins=_bins, color=BLUE)
    _ax[0].set(xscale="log", yscale="log", xlabel="Time between trials (s)", ylabel="Trials", title="All the mice")
    for _mouse, _g in every.groupby("subject"):
        _h, _ = np.histogram(_g["gap"].dropna(), bins=_bins, density=True)
        _ax[1].plot(np.sqrt(_bins[1:] * _bins[:-1]), _h, color=GREY, lw=1)
    _ax[1].set(xscale="log", yscale="log", xlabel="Time between trials (s)", ylabel="Density", title="Each mouse")
    for _a in _ax[:2]:
        for _x in (15, 30, 60):
            _a.axvline(_x, color=INK, ls=":", lw=1)
    # where in the session the pauses come
    _long = every[every["wait"].gt(30)]
    _ax[2].hist(_long["minute"], bins=np.arange(0, 62, 2), color=BLUE)
    _ax[2].set(xlabel="Minute of the session", ylabel="Pauses > 30 s", title="When the pauses come")
    _fig.tight_layout()
    _rows = [f"| {_x} s | {(_gap > _x).mean():.1%} | {every.groupby('session_key')['gap'].apply(lambda g: (g > _x).sum()).median():.0f} |"
             for _x in (10, 15, 30, 60, 120)]
    mo.vstack([_fig, mo.md("| Pause longer than | Of the times between trials | Pauses per session (median) |\n|---|---|---|\n" + "\n".join(_rows))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Bouts

    A bout starts with the first trial of the session or after a pause longer than the threshold. The threshold changes how many bouts there are, but the results below are shown with 30 s and checked with 15 and 60 s (the table).
    """)
    return


@app.cell
def _(every, np):
    THRESHOLD = 30

    def bouts_of(table, threshold):
        """
        Bout number in the session, position in the bout from its start (0 = first) and from its end (0 = last).
        A trial starts a bout when the session starts with it or when it begins with a pause: its own duration (`wait`)
        is longer than the threshold.
        """
        new = table["gap"].isna() | table["wait"].gt(threshold)
        bout = new.groupby(table["session_key"]).cumsum()
        key = table["session_key"] + " " + bout.astype(str)
        start = table.groupby(key).cumcount()
        size = key.map(key.value_counts())
        return bout, start.to_numpy(), (size - 1 - start).to_numpy(), size.to_numpy(), key

    every["bout"], every["from_start"], every["to_end"], every["bout_size"], every["bout_key"] = bouts_of(every, THRESHOLD)
    every["pause_after"] = every.groupby("session_key")["wait"].shift(-1)  # how long the next trial took to start and do
    np.seterr(all="ignore")
    return THRESHOLD, bouts_of


@app.cell
def _(BLUE, GREY, THRESHOLD, bouts_of, every, mo, np, pd, plt):
    _b = every.groupby("bout_key").agg(size=("trial", "size"), session=("session_key", "first"))
    _pauses = every.loc[every["wait"].gt(THRESHOLD), "wait"]
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.2))
    _ax[0].hist(_b["size"], bins=np.logspace(0, 3, 40), color=BLUE)
    _ax[0].set(xscale="log", xlabel="Trials in the bout", ylabel="Bouts", title=f"Bout length (pause > {THRESHOLD} s)")
    _ax[1].hist(_pauses, bins=np.logspace(np.log10(THRESHOLD), np.log10(3600), 40), color=GREY)
    _ax[1].set(xscale="log", xlabel="Pause (s)", title="Pause length")
    _ax[2].hist(_b["size"], bins=np.logspace(0, 3, 40), weights=_b["size"], color=BLUE)
    _ax[2].set(xscale="log", xlabel="Trials in the bout", ylabel="Trials", title="Where the trials are")
    _fig.tight_layout()
    _rows = []
    for _x in (15, 30, 60):
        _bout, _s, _e, _size, _key = bouts_of(every, _x)
        _sizes = pd.Series(_key).value_counts()
        _per_session = every.assign(b=_bout).groupby("session_key")["b"].max().median()
        _rows.append(f"| {_x} s | {_per_session:.0f} | {_sizes.median():.0f} | {np.mean(_size >= 50):.0%} |")
    mo.vstack([_fig, mo.md(
        f"Median pause between bouts: {_pauses.median():.0f} s.\n\n"
        "| Threshold | Bouts per session (median) | Trials per bout (median) | Trials in bouts of 50 or more |\n|---|---|---|---|\n"
        + "\n".join(_rows))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Through a bout: the first and the last trials

    The choice trials of the cloud of tones (as in `choices.py`), by their position in the bout: counted **from its start** (left of each panel) and **to its end** (right: 0 is the last trial before the pause or the end of the session). Only bouts of 20 trials or more, so that the first and the last 10 trials are different trials. Each grey line is a mouse; the thick line is the mean.

    - **Accuracy** (hard trials, and all), **fixation breaks** (the first attempt was shorter than the hold) and the **time to the next trial**.
    - **Weights** of a logistic regression of the choice, fitted for each mouse and position: the **sound** (minus the weight of a low tone: each low tone pushes to the right) and the **last choice**, rewarded or not (positive: repeat it).
    """)
    return


@app.cell
def _(THRESHOLD, cached_load, cohort, every, np):
    assert "from_start" in every, THRESHOLD  # the bouts are added to `every` in section 3
    _trials, _low, _high, _holds = cached_load(cohort.value)
    _keep = _trials["row"].isin(every["row"]).to_numpy()  # sessions without injection
    _info = every.set_index("row")[["from_start", "to_end", "bout_size", "minute", "clock", "session_key", "pause_after"]]
    trials = _trials[_keep].drop(columns="session_key").join(_info, on="row").reset_index(drop=True)
    low, high = _low[_keep], _high[_keep]
    y = trials["first_choice"].eq("left").to_numpy()
    _c1 = trials["choice_1"].fillna(0).to_numpy()
    _r1 = trials["reward_1"].fillna(False).to_numpy(bool)
    X = np.c_[low.sum(1), high.sum(1), np.where(_r1, _c1, 0), np.where(_r1, 0, _c1)]
    hard = trials["difficulty"].eq("hard").to_numpy()
    return X, hard, trials, y


@app.cell
def _(BLUE, GREEN, ORANGE, X, hard, lines, mice_of, mo, np, plt, trials, weights_by_mouse, y):
    N = 10
    mice = mice_of(trials)
    long_bout = trials["bout_size"].ge(2 * N).to_numpy()

    def by_position(values, column, positions=N):
        """Mean of values per mouse (rows) and position (columns)."""
        out = np.full((len(mice), positions), np.nan)
        for _i, _rows in enumerate(mice.values()):
            _j = _rows[long_bout[_rows]]
            for _p in range(positions):
                _k = _j[trials[column].to_numpy()[_j] == _p]
                out[_i, _p] = np.nanmean(values[_k]) if len(_k) else np.nan
        return out

    def weights_by_position(column, positions=N, step=2):
        """Weights (mice x positions x 4) in groups of `step` positions."""
        out = np.full((len(mice), positions // step, 4), np.nan)
        for _p in range(0, positions, step):
            _use = long_bout & (trials[column].to_numpy() >= _p) & (trials[column].to_numpy() < _p + step)
            out[:, _p // step] = weights_by_mouse(X, y, mice, 4, use=_use, min_trials=200)
        return out

    _correct = trials["correct"].astype(float).to_numpy()
    _measures = {"Accuracy, hard trials": np.where(hard, _correct, np.nan), "Accuracy, all": _correct,
                 "Fixation breaks": trials["fixation_break"].astype(float).to_numpy(),
                 "Time to the next trial (s)": trials["pause_after"].clip(upper=30).to_numpy()}
    _fig, _ax = plt.subplots(2, 4, figsize=(14, 6), sharey="col")
    _x = np.arange(N)
    for _c, (_name, _v) in enumerate(_measures.items()):
        lines(_ax[0, _c], _x, by_position(_v, "from_start"))
        lines(_ax[1, _c], -_x, by_position(_v, "to_end"))
        _ax[0, _c].set(title=_name, xlabel="Trials from the start of the bout")
        _ax[1, _c].set(xlabel="Trials before the end of the bout")
    _fig.tight_layout()
    _ws, _we = weights_by_position("from_start"), weights_by_position("to_end")
    _fig2, _ax2 = plt.subplots(1, 3, figsize=(12, 3.2), sharey="col")
    _xx = np.arange(0, N, 2) + 0.5
    for _k, (_name, _sign, _col) in enumerate([("Sound (-low tone)", -1, BLUE), ("Last choice, rewarded", 1, GREEN),
                                               ("Last choice, not rewarded", 1, ORANGE)]):
        _j = [0, 2, 3][_k]
        lines(_ax2[_k], _xx, _sign * _ws[:, :, _j], color=_col, label="from the start")
        lines(_ax2[_k], -_xx, _sign * _we[:, :, _j], color=_col, label="before the end")
        _ax2[_k].axvline(0, color="k", lw=0.5)
        _ax2[_k].set(title=_name, xlabel="← before the end | from the start →")
    _fig2.tight_layout()
    mo.vstack([_fig, mo.md("Weights of the choice by position in the bout (in pairs of trials; left of 0: before the end, right: from the start):"), _fig2])
    return N, by_position, long_bout, mice, weights_by_position


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Do they pause after an error?** How often the next trial starts with a pause (longer than the threshold), after each kind of trial: correct or wrong, by difficulty, and with or without a fixation break. Each grey line is a mouse.
    """)
    return


@app.cell
def _(BLUE, THRESHOLD, lines, mice, mo, np, plt, trials):
    _paused = trials["pause_after"].gt(THRESHOLD).astype(float).where(trials["pause_after"].notna()).to_numpy()
    _correct = trials["correct"].astype(bool).to_numpy()
    _brk = trials["fixation_break"].astype(bool).to_numpy()
    _kinds = {}
    for _d in ("easy", "medium", "hard"):
        _is = trials["difficulty"].eq(_d).to_numpy()
        _kinds[f"{_d}\ncorrect"] = _is & _correct
        _kinds[f"{_d}\nwrong"] = _is & ~_correct
    _kinds["no break\nwrong"], _kinds["break\nwrong"] = ~_brk & ~_correct, _brk & ~_correct
    _kinds["no break\ncorrect"], _kinds["break\ncorrect"] = ~_brk & _correct, _brk & _correct
    _p = np.array([[np.nanmean(_paused[_r[_k[_r]]]) for _k in _kinds.values()] for _r in mice.values()]) * 100
    _fig, _ax = plt.subplots(figsize=(10, 3.2))
    lines(_ax, np.arange(len(_kinds)), _p, color=BLUE)
    _ax.set(xticks=range(len(_kinds)), xticklabels=list(_kinds), ylabel=f"% followed by a pause > {THRESHOLD} s")
    _fig.tight_layout()
    _all_c, _all_w = np.nanmean(_paused[_correct]) * 100, np.nanmean(_paused[~_correct]) * 100
    mo.vstack([_fig, mo.md(f"All the mice together: a pause follows **{_all_w:.1f}%** of the wrong trials and **{_all_c:.1f}%** of the correct ones.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Through a session

    The same measures by minute of the session (5-minute bins), all the bouts together. Also the **rate**: trials per minute, from the time between trials.
    """)
    return


@app.cell
def _(BLUE, GREEN, ORANGE, X, every, hard, lines, mice, mo, np, plt, trials, weights_by_mouse, y):
    _edges = np.arange(0, 65, 5)
    _bin = np.digitize(trials["minute"].to_numpy(), _edges) - 1
    _nb = len(_edges) - 1

    def by_bin(values, bins=_bin):
        out = np.full((len(mice), _nb), np.nan)
        for _i, _rows in enumerate(mice.values()):
            for _b in range(_nb):
                _k = _rows[bins[_rows] == _b]
                out[_i, _b] = np.nanmean(values[_k]) if len(_k) >= 30 else np.nan
        return out

    _correct = trials["correct"].astype(float).to_numpy()
    _x = _edges[:-1] + 2.5
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    lines(_ax[0], _x, by_bin(np.where(hard, _correct, np.nan)))
    _ax[0].set(title="Accuracy, hard trials")
    lines(_ax[1], _x, by_bin(trials["fixation_break"].astype(float).to_numpy()))
    _ax[1].set(title="Fixation breaks")
    # rate from all the trials of the session (every stimulus)
    _ebin = np.digitize(every["minute"].to_numpy(), _edges) - 1
    _rate = []
    for _mouse, _g in every.groupby("subject"):
        _per = _g.groupby([_ebin[_g.index], "session_key"]).size().unstack().reindex(range(_nb)) / 5
        _rate.append(_per.mean(axis=1).to_numpy())
    lines(_ax[2], _x, np.array(_rate))
    _ax[2].set(title="Trials per minute (sessions still running)")
    _sessions_running = every.groupby("session_key")["minute"].max()
    _ax[3].plot(_x, [(_sessions_running >= _e).mean() for _e in _edges[:-1]], color=BLUE, lw=2.5)
    _ax[3].set(title="Sessions still running", ylim=(0, 1.05))
    for _a in _ax:
        _a.set_xlabel("Minute of the session")
    _fig.tight_layout()
    _w = np.full((len(mice), _nb, 4), np.nan)
    for _b in range(_nb):
        _w[:, _b] = weights_by_mouse(X, y, mice, 4, use=_bin == _b, min_trials=200)
    _fig2, _ax2 = plt.subplots(1, 3, figsize=(12, 3.2))
    for _k, (_name, _sign, _j, _col) in enumerate([("Sound (-low tone)", -1, 0, BLUE), ("Last choice, rewarded", 1, 2, GREEN),
                                                   ("Last choice, not rewarded", 1, 3, ORANGE)]):
        lines(_ax2[_k], _x, _sign * _w[:, :, _j], color=_col)
        _ax2[_k].set(title=_name, xlabel="Minute of the session")
    _fig2.tight_layout()
    mo.vstack([_fig, _fig2])
    return (by_bin,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Before leaving

    Sessions in Auto mode that **end before 55 min** were ended by the mouse (it left the box); the rest reached the maximum duration. If the mouse leaves because it disengages, the last trials before leaving should look worse than the last trials of the sessions that reached the maximum. Last 30 trials of each session, in groups of 5.
    """)
    return


@app.cell
def _(BLUE, GREY, auto, hard, mice, np, plt, trials):
    _left = set(auto.loc[auto["minutes"].lt(55), "session_key"])
    _cap = set(auto.loc[auto["minutes"].ge(55), "session_key"])
    _from_end = trials.groupby("session_key").cumcount(ascending=False).to_numpy()
    _group = np.digitize(_from_end, [5, 10, 15, 20, 25, 30])  # 0: last 5 trials ... 6: earlier
    _correct = trials["correct"].astype(float).to_numpy()
    _brk = trials["fixation_break"].astype(float).to_numpy()
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for _keys, _col, _name in [(_left, BLUE, "the mouse left"), (_cap, GREY, "reached the maximum")]:
        _in = trials["session_key"].isin(_keys).to_numpy()
        for _a, _v in zip(_ax, [np.where(hard, _correct, np.nan), _brk]):
            _m = [np.nanmean([np.nanmean(_v[_r[_in[_r] & (_group[_r] == _g)]]) for _r in mice.values()]) for _g in range(7)]
            _a.plot(-np.arange(7) * 5 - 2.5, _m, "o-", color=_col, label=f"{_name} ({len(_keys)} sessions)")
    _ax[0].set(title="Accuracy, hard trials", xlabel="Trials before the end of the session (≤ -32: earlier)")
    _ax[1].set(title="Fixation breaks", xlabel="Trials before the end of the session")
    _ax[0].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Time of day

    By the hour at which each trial was done. The village light cycle is not in this data; read the hours with the light schedule of the room.
    """)
    return


@app.cell
def _(GREY, by_bin, every, hard, lines, np, plt, trials):
    _hour = trials["clock"].dt.hour.to_numpy()

    def _hourly(values):
        return by_bin(values, bins=_hour // 2)

    _correct = trials["correct"].astype(float).to_numpy()
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.2))
    # by_bin uses 12 bins: 2-hour bins
    lines(_ax[0], np.arange(12) * 2 + 1, _hourly(np.where(hard, _correct, np.nan)))
    _ax[0].set(title="Accuracy, hard trials")
    lines(_ax[1], np.arange(12) * 2 + 1, _hourly(trials["fixation_break"].astype(float).to_numpy()))
    _ax[1].set(title="Fixation breaks")
    _ax[2].hist(every["clock"].dt.hour, bins=np.arange(25) - 0.5, color=GREY)
    _ax[2].set(title="Trials done")
    for _a in _ax:
        _a.set(xlabel="Hour of the day", xticks=range(0, 25, 4))
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Alternating against repeating, through the session

    A first, descriptive look at the user's idea for the GLM-HMM (`PLAN.md`, section 7.3): in some periods of the session the mice may get worse when the correct side is **not** the previous one, and these periods may come back. Here:

    - Accuracy in the **repeat** trials (correct side as in the previous trial) and the **alternate** trials, by minute of the session.
    - Within each session, the running difference (repeat minus alternate accuracy, over 40 trials) and its **autocorrelation**: a periodic return would give a bump at some lag. The grey band is the same after shuffling the trials of each session (no periods).

    The anti-bias of the task changes how often the side repeats, so the number of repeat and alternate trials is not fixed.
    """)
    return


@app.cell
def _(BLUE, GREY, ORANGE, by_bin, lines, mo, np, pd, plt, trials):
    _rep = trials["same_side_as_previous"].astype("boolean")
    _correct = trials["correct"].astype(float).to_numpy()
    _edges = np.arange(0, 65, 5)
    _x = _edges[:-1] + 2.5
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.2))
    lines(_ax[0], _x, by_bin(np.where(_rep.fillna(False).to_numpy(bool), _correct, np.nan)), color=BLUE, label="repeat", each=False)
    lines(_ax[0], _x, by_bin(np.where((~_rep).fillna(False).to_numpy(bool), _correct, np.nan)), color=ORANGE, label="alternate", each=False)
    _ax[0].set(title="Accuracy", xlabel="Minute of the session")
    _ax[0].legend()
    WINDOW, LAGS_ALT = 40, 300

    def _autocorrelation(table, shuffle=False, rng=np.random.default_rng(0)):
        acs = []
        for _, _g in table.groupby("session_key"):
            if len(_g) < 3 * WINDOW + LAGS_ALT:
                continue
            _g = _g.sample(frac=1, random_state=int(rng.integers(1 << 31))) if shuffle else _g
            _r = _g["same_side_as_previous"].astype(float).to_numpy()
            _c = _g["correct"].astype(float).to_numpy()
            _d = (pd.Series(np.where(_r == 1, _c, np.nan)).rolling(WINDOW, min_periods=10).mean()
                  - pd.Series(np.where(_r == 0, _c, np.nan)).rolling(WINDOW, min_periods=10).mean()).dropna().to_numpy()
            _d = _d - _d.mean()
            if len(_d) <= LAGS_ALT or _d.var() == 0:
                continue
            acs.append([np.corrcoef(_d[:-_l], _d[_l:])[0, 1] if _l else 1.0 for _l in range(0, LAGS_ALT, 5)])
        return np.array(acs)

    _real = _autocorrelation(trials)
    _shuffled = np.array([_autocorrelation(trials, shuffle=True).mean(0) for _ in range(5)])
    _lags = np.arange(0, LAGS_ALT, 5)
    _ax[1].fill_between(_lags, _shuffled.min(0), _shuffled.max(0), color=GREY, alpha=0.6, label="shuffled")
    _ax[1].plot(_lags, _real.mean(0), color=BLUE, lw=2.5, label=f"{len(_real)} sessions")
    _ax[1].axhline(0, color="k", lw=0.5)
    _ax[1].set(title="Autocorrelation of repeat - alternate accuracy", xlabel="Lag (trials)")
    _ax[1].legend()
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Running window of {WINDOW} trials: neighbouring lags share trials, so the autocorrelation falls from 1 to about 0 over the first {WINDOW} trials in any case. A periodic return would show as a bump above the grey band later on.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. What it means, and next steps

    Written after looking at the GAD2 cohort (15 December; sessions without injection, 9 mice).

    **The sessions are the big bouts.** A session lasts 42 min (median, about 400 trials), and 3 sessions in 4 end before the maximum duration because the mouse leaves. Between sessions they rest 7.6 h (median), mostly set by the refractory period of the task, so these rests say little about the mouse. Sessions are spread evenly over the 24 hours, and accuracy and breaks hardly change with the hour.

    **Within a session they work almost without stopping.** Pauses longer than 30 s are 1% of the trials, about 4 per session; 91% of the trials are in bouts of 50 trials or more. Many pauses come in the first 2 minutes: the mouse does a trial or two, then stops for a while.

    **They stop after an error.** This is the clearest result:

    - A pause follows **3.6% of the wrong trials and 0.3% of the correct ones** (12 times more), in every mouse, and the same after easy, medium and hard errors: it is the missing reward, not the difficulty. A bit more after an error with a fixation break.
    - The last trial before a pause is wrong in 70 to 85% of the cases. Accuracy also falls in the 2 or 3 trials before (hard trials: from 0.70 to 0.55).
    - **They also leave the session after errors:** in the sessions they end, the last 5 trials are much worse (hard trials 0.44) than the last trials of the sessions that reach the maximum (0.63, against 0.68 earlier in those sessions).

    **At the start of a bout:** more fixation breaks (75% in the first trial, down to 53% by the 9th) and a weaker effect of the last rewarded choice (0.53 against 0.8): after the pause the last trial counts less. The weight of the sound does not change.

    **Through the session:** the trial rate falls (11 to 6 trials per minute), fixation breaks go up a little (0.51 to 0.58) and so does the weight of the sound, while accuracy stays about the same. Careful: the late minutes are only the sessions that last that long (a quarter of them reach 60 min), so part of this is which sessions are left.

    **Alternating is harder than repeating:** 90% correct when the correct side repeats, 72 to 75% when it alternates (the last rewarded choice pulls them to repeat). The difference does not come back periodically that we can see with a 40-trial running window: its autocorrelation is the same as with the trials shuffled. This is a coarse test; the GLM-HMM can still find states (`PLAN.md`, section 7).

    **Cautions.** The weights in the last positions of a bout are low partly because those trials were chosen for being followed by a pause, which is mostly after errors: low weights there are partly selection. The time of a pause is measured from the starts of the trials, so it includes the trial itself (about 4 s).

    **Next:**

    - The prediction for MK-801 was that **working bouts get shorter**. Here the clear "bouts" are the sessions, and the pauses within sessions are few and follow errors. So test both, against saline: session length and leaving early, and pauses within sessions; and whether MK-801 changes the pause after an error. (The drug sessions are `Manual`: compare with the saline sessions, not with these Auto sessions.)
    - GLM-HMM: add "trials since the last pause" and "time in the session" as inputs to the transitions (GLM-HMM-T), and check whether a state comes before the pauses and the leaving. Look for the alternation state there.
    - Repeat in the other cohorts (the dropdown above).
    """)
    return


if __name__ == "__main__":
    app.run()
