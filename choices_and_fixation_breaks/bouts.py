import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Working bouts: when do the mice work, and how do they work through a bout?

    For one cohort at a time (`PLAN.md`, section 7.1). **Bouts are defined within a session:** a **working bout** is a run of trials without a long pause, and a **pause** is a time between trials far longer than the mouse's usual one. What happens between sessions (the refractory period of the task, the mouse's visits to the box) is not the subject here; section 1 only describes the sessions we are working inside.

    1. The sessions
    2. Pauses within a session
    3. Bouts
    4. Through a bout: the first and the last trials
    5. Through a session
    6. Before leaving
    7. Time of day
    8. Alternating against repeating
    9. What it means, and next steps

    **Data.** Only sessions **without injection**: the MK-801, muscimol and saline sessions are compared in `drugs.py` (the predictions for MK-801 are written in `PLAN.md`, section 3, before looking). `time_between_trials` is the time from the start of a trial to the start of the next one, so it includes the trial itself (hold, run to the port, drinking) and the inter-trial interval.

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
    ## 1. The sessions

    Every trial of the sessions without injection (all the stimuli, also the trials without a choice). The time of each trial in its session is the sum of the times between trials.

    A session ends in one of two ways, and they are not the same thing: the mouse **leaves the box**, or the session **reaches its maximum duration** (about 60 min) and the task ends it. Only the first is the mouse's decision, so everything about stopping (section 6) uses only those.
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
    sessions["at_cap"] = sessions["minutes"].ge(55)  # the task ended it; the rest were ended by the mouse
    auto = sessions[sessions["run_mode"].eq("Auto")]
    every["at_cap"] = every["session_key"].map(sessions.set_index("session_key")["at_cap"])
    # each mouse's own threshold for a pause: 2 SD above its mean time between trials (the lab's definition)
    two_sd = every.groupby("subject")["gap"].transform(lambda g: g.mean() + 2 * g.std())
    every["own_threshold"] = two_sd
    return auto, every, sessions


@app.cell
def _(BLUE, GREY, auto, mo, np, plt):
    _fig, _ax = plt.subplots(1, 4, figsize=(13, 3))
    _ax[0].hist(auto["minutes"], bins=np.arange(0, 70, 2.5), color=BLUE)
    _ax[0].set(xlabel="Session length (min)", ylabel="Sessions", title="How long")
    _ax[1].hist(auto["trials"], bins=40, color=BLUE)
    _ax[1].set(xlabel="Trials in the session", title="How many trials")
    _ax[2].hist(auto.loc[~auto["at_cap"], "minutes"], bins=np.arange(0, 70, 2.5), color=BLUE, label="the mouse left")
    _ax[2].hist(auto.loc[auto["at_cap"], "minutes"], bins=np.arange(0, 70, 2.5), color=GREY, label="reached the maximum")
    _ax[2].set(xlabel="Session length (min)", title="How the session ended")
    _ax[2].legend()
    _ax[3].hist(auto["start"].dt.hour, bins=np.arange(25) - 0.5, color=GREY)
    _ax[3].set(xlabel="Hour of the start", title="When")
    _fig.tight_layout()
    _per_day = auto.groupby(["subject", auto["start"].dt.date]).size()
    mo.vstack([_fig, mo.md(
        f"{len(auto)} sessions of {auto['subject'].nunique()} mice. Median length {auto['minutes'].median():.0f} min, "
        f"{auto['trials'].median():.0f} trials; **{auto['at_cap'].mean():.0%} reach the maximum duration** and the other "
        f"{1 - auto['at_cap'].mean():.0%} end when the mouse leaves. Sessions per mouse and day: median {_per_day.median():.0f}.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Pauses within a session

    The time between trials, on a log scale. Most trials follow each other within 3 to 7 s; a long tail of pauses goes up to many minutes. Where the tail starts gives the pause that ends a bout.

    **The threshold.** The lab's definition is used: a pause is a time between trials **2 SD above the mean of that mouse** (its own threshold, the orange line in the middle panel; the dotted lines are the fixed 15, 30 and 60 s, kept as a check). The times between trials have a long tail, which pulls the SD up, so the 2 SD threshold lands in the tail: 24 to 88 s depending on the mouse.

    **Where a pause sits.** A trial starts (in the task) before the mouse pokes the center, so a long time between the start of trial k and of trial k+1 is mostly time **inside trial k, before its first center poke** (checked in the raw data of NUO061: 87% of it, median; the punishment after an error lasts 3 s). So a pause is put **before** the trial that takes long: the mouse stopped after trial k-1 and came back to do trial k.
    """)
    return


@app.cell
def _(BLUE, GREY, INK, ORANGE, every, mo, np, plt):
    _gap = every["gap"].dropna()
    _own = every.groupby("subject")["own_threshold"].first()
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.2))
    _bins = np.logspace(np.log10(0.5), np.log10(3600), 60)
    _ax[0].hist(_gap, bins=_bins, color=BLUE)
    _ax[0].set(xscale="log", yscale="log", xlabel="Time between trials (s)", ylabel="Trials", title="All the mice")
    for _mouse, _g in every.groupby("subject"):
        _h, _ = np.histogram(_g["gap"].dropna(), bins=_bins, density=True)
        _ax[1].plot(np.sqrt(_bins[1:] * _bins[:-1]), _h, color=GREY, lw=1)
        _ax[1].axvline(_own[_mouse], color=ORANGE, lw=1)
    _ax[1].set(xscale="log", yscale="log", xlabel="Time between trials (s)", ylabel="Density",
               title="Each mouse (orange: its 2 SD)")
    for _a in _ax[:2]:
        for _x in (15, 30, 60):
            _a.axvline(_x, color=INK, ls=":", lw=1)
    # where in the session the pauses come
    _long = every[every["wait"].gt(every["own_threshold"])]
    _ax[2].hist(_long["minute"], bins=np.arange(0, 62, 2), color=BLUE)
    _ax[2].set(xlabel="Minute of the session", ylabel="Pauses", title="When the pauses come (2 SD)")
    _fig.tight_layout()
    _per_session = lambda w: every.assign(_p=w).groupby("session_key")["_p"].sum().median()
    _rows = [f"| {_n} | {_w.mean():.1%} | {_per_session(_w):.0f} |" for _n, _w in [
        ("**2 SD of the mouse** (24 to 88 s)", every["gap"].gt(every["own_threshold"])),
        *((f"{_x} s", every["gap"].gt(_x)) for _x in (15, 30, 60))]]
    mo.vstack([_fig, mo.md("| Pause longer than | Of the times between trials | Pauses per session (median) |\n|---|---|---|\n"
                           + "\n".join(_rows))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Bouts

    A bout starts with the first trial of the session or after a pause. The results below use each mouse's **2 SD** threshold; the table checks the fixed 15, 30 and 60 s.
    """)
    return


@app.cell
def _(every, np):
    THRESHOLD = "2 SD"  # each mouse's own; the fixed thresholds are only a check

    def bouts_of(table, threshold):
        """
        Bout number in the session, position in the bout from its start (0 = first) and from its end (0 = last).
        A trial starts a bout when the session starts with it or when it begins with a pause: its own duration (`wait`)
        is longer than the threshold (seconds, or "2 SD" for each mouse's own).
        """
        limit = table["own_threshold"] if threshold == "2 SD" else threshold
        new = table["gap"].isna() | table["wait"].gt(limit)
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
    _pauses = every.loc[every["wait"].gt(every["own_threshold"]), "wait"]
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.2))
    _ax[0].hist(_b["size"], bins=np.logspace(0, 3, 40), color=BLUE)
    _ax[0].set(xscale="log", xlabel="Trials in the bout", ylabel="Bouts", title=f"Bout length (pause: {THRESHOLD})")
    _ax[1].hist(_pauses, bins=np.logspace(np.log10(10), np.log10(3600), 40), color=GREY)
    _ax[1].set(xscale="log", xlabel="Pause (s)", title="Pause length")
    _ax[2].hist(_b["size"], bins=np.logspace(0, 3, 40), weights=_b["size"], color=BLUE)
    _ax[2].set(xscale="log", xlabel="Trials in the bout", ylabel="Trials", title="Where the trials are")
    _fig.tight_layout()
    _rows = []
    for _x in ("2 SD", 15, 30, 60):
        _bout, _s, _e, _size, _key = bouts_of(every, _x)
        _sizes = pd.Series(_key).value_counts()
        _per_session = every.assign(b=_bout).groupby("session_key")["b"].max().median()
        _name = "**2 SD of the mouse**" if _x == "2 SD" else f"{_x} s"
        _rows.append(f"| {_name} | {_per_session + 1:.0f} | {_sizes.median():.0f} | {np.mean(_size >= 50):.0%} |")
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
    _info = every.set_index("row")[["from_start", "to_end", "bout_size", "minute", "clock", "session_key", "pause_after",
                                    "own_threshold", "at_cap"]]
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
    **Do they pause after an error?** How often the next trial starts with a pause (the mouse's 2 SD), after each kind of trial: correct or wrong, by difficulty, and with or without a fixation break. Each grey line is a mouse.
    """)
    return


@app.cell
def _(BLUE, THRESHOLD, lines, mice, mo, np, plt, trials):
    _paused = trials["pause_after"].gt(trials["own_threshold"]).astype(float).where(trials["pause_after"].notna()).to_numpy()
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
    _ax.set(xticks=range(len(_kinds)), xticklabels=list(_kinds), ylabel=f"% followed by a pause ({THRESHOLD})")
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

    **Only the sessions the mouse ended** (shorter than 55 min): in the rest the task stopped the session, so their last trials say nothing about the mouse. Last 30 trials of those sessions, in groups of 5, against the trials before them. Each grey line is a mouse.
    """)
    return


@app.cell
def _(BLUE, hard, lines, mice, mo, np, plt, trials):
    _own = (~trials["at_cap"].astype(bool)).to_numpy()  # the mouse ended the session
    _from_end = trials.groupby("session_key").cumcount(ascending=False).to_numpy()
    _group = np.digitize(_from_end, [5, 10, 15, 20, 25, 30])  # 0: last 5 trials ... 6: earlier
    _correct = trials["correct"].astype(float).to_numpy()
    _measures = {"Accuracy, hard trials": np.where(hard, _correct, np.nan),
                 "Fixation breaks": trials["fixation_break"].astype(float).to_numpy()}
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.2))
    _x = -np.arange(7) * 5 - 2.5
    for _a, (_name, _v) in zip(_ax, _measures.items()):
        _m = np.array([[np.nanmean(_v[_r[_own[_r] & (_group[_r] == _g)]]) for _g in range(7)] for _r in mice.values()])
        lines(_a, _x, _m, color=BLUE)
        _a.set(title=_name, xlabel="Trials before the end of the session (-32: earlier)")
    _fig.tight_layout()
    _n = trials.loc[_own, "session_key"].nunique()
    mo.vstack([_fig, mo.md(f"{_n} sessions ended by the mouse.")])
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
    ## 8. Alternating against repeating

    The user's observation (15 December), to be explained by the GLM-HMM (`PLAN.md`, section 7.3): in the reports the **alternate** curve (accuracy when the correct side is not the previous one) goes clearly **up and down within a session**, much more than the repeat curve. This does not happen at a fixed minute of the session: it happens at **different moments in different sessions**, so an average over sessions hides it. Here, without aligning anything:

    - **Examples:** the running accuracy (50 trials, as in the reports) of repeat and alternate trials, in the longest sessions.
    - **Is the swing more than chance?** For each session, the SD of its running alternate accuracy, against the same after shuffling the trials of that session (which keeps its mean accuracy and its number of alternate trials, and destroys any order).
    - **Does it come back periodically?** The autocorrelation of the running alternate accuracy within a session, against the shuffled one. A period would be a bump at some lag.
    - **Is it a repeat-bias state?** If in some periods the mouse repeats more, its alternate accuracy must go **down** while its repeat accuracy goes **up**: the two running curves would be **anticorrelated** within the session. Against the shuffled session, which has no periods.

    A caution for reading the first panel: a running accuracy of alternate trials is noisier than one of repeat trials (fewer trials in the window, and a proportion further from 1), so the orange curve swings more than the blue one even if nothing changes. That is what the shuffled control measures.

    The anti-bias of the task changes how often the side repeats, so the number of repeat and alternate trials is not fixed.
    """)
    return


@app.cell
def _(BLUE, GREY, ORANGE, mo, np, pd, plt, trials):
    WINDOW, LAGS_ALT, MIN_TRIALS = 50, 300, 450

    def _running(group, column="correct", shuffle=None):
        """Running accuracy of the alternate and the repeat trials of a session (NaN where there are too few)."""
        _g = group.sample(frac=1, random_state=shuffle) if shuffle is not None else group
        _rep = _g["same_side_as_previous"].astype(float).to_numpy()
        _c = _g[column].astype(float).to_numpy()
        _out = [pd.Series(np.where(_rep == _v, _c, np.nan)).rolling(WINDOW, min_periods=15).mean().to_numpy() for _v in (0, 1)]
        return _out  # alternate, repeat

    _long = [(_k, _g) for _k, _g in trials.groupby("session_key") if len(_g) >= MIN_TRIALS]
    _fig, _ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for _k, _g in _long[:4]:
        _alt, _rep = _running(_g)
        _ax[0].plot(np.arange(len(_alt)), 100 * _alt, color=ORANGE, lw=1)
        _ax[0].plot(np.arange(len(_rep)), 100 * _rep, color=BLUE, lw=1)
    _ax[0].set(title="4 sessions: repeat (blue), alternate (orange)", xlabel="Trial of the session", ylabel="Accuracy (%)")
    # how big the swing is, against the shuffled session
    _real, _fake = [], []
    for _i, (_k, _g) in enumerate(_long):
        _real.append(np.nanstd(_running(_g)[0]))
        _fake.append(np.nanstd(_running(_g, shuffle=_i)[0]))
    _bins = np.arange(0, 0.21, 0.01)
    _ax[1].hist(_fake, bins=_bins, color=GREY, label="shuffled")
    _ax[1].hist(_real, bins=_bins, color=ORANGE, alpha=0.7, label="real")
    _ax[1].set(title="Swing of the alternate accuracy", xlabel=f"SD of the running accuracy ({WINDOW} trials)", ylabel="Sessions")
    _ax[1].legend()

    def _autocorrelation(shuffle=False):
        acs = []
        for _i, (_k, _g) in enumerate(_long):
            _a = _running(_g, shuffle=_i if shuffle else None)[0]
            _a = _a[~np.isnan(_a)]
            _a = _a - _a.mean()
            if len(_a) <= LAGS_ALT or _a.var() == 0:
                continue
            acs.append([np.corrcoef(_a[:-_l], _a[_l:])[0, 1] if _l else 1.0 for _l in range(0, LAGS_ALT, 5)])
        return np.array(acs)

    _ac, _ac_fake = _autocorrelation(), _autocorrelation(shuffle=True)
    _lags = np.arange(0, LAGS_ALT, 5)
    _ax[2].plot(_lags, _ac_fake.mean(0), color=GREY, lw=2, label="shuffled")
    _ax[2].plot(_lags, _ac.mean(0), color=ORANGE, lw=2.5, label=f"{len(_ac)} sessions")
    _ax[2].axhline(0, color="k", lw=0.5)
    _ax[2].set(title="Autocorrelation of the alternate accuracy", xlabel="Lag (trials)")
    _ax[2].legend()
    # a repeat-bias state: the two curves move in opposite directions
    def _together(shuffle=None):
        out = []
        for _i, (_k, _g) in enumerate(_long):
            _a, _r = _running(_g, shuffle=_i if shuffle else None)
            _ok = ~np.isnan(_a) & ~np.isnan(_r)
            if _ok.sum() > 50 and np.std(_a[_ok]) > 0 and np.std(_r[_ok]) > 0:
                out.append(np.corrcoef(_a[_ok], _r[_ok])[0, 1])
        return np.array(out)

    _corr, _corr_fake = _together(), _together(shuffle=True)
    _cb = np.arange(-1, 1.05, 0.1)
    _ax[3].hist(_corr_fake, bins=_cb, color=GREY, label="shuffled")
    _ax[3].hist(_corr, bins=_cb, color=ORANGE, alpha=0.7, label="real")
    _ax[3].axvline(0, color="k", lw=0.5)
    _ax[3].set(title="Repeat against alternate, within a session", xlabel="Correlation of the two running curves")
    _ax[3].legend()
    _fig.tight_layout()
    _bigger = np.mean(np.array(_real) > np.array(_fake))
    mo.vstack([_fig, mo.md(
        f"{len(_long)} sessions of {MIN_TRIALS} trials or more. The swing of the alternate accuracy is bigger than in the "
        f"shuffled session in **{_bigger:.0%}** of them (median SD {np.median(_real):.3f} against {np.median(_fake):.3f}). "
        f"A running window of {WINDOW} trials makes neighbouring lags share trials, so both autocorrelations fall over the "
        f"first {WINDOW} lags; what matters is whether the real one stays above the shuffled one (slow changes) and whether "
        f"it comes back up later (a period). Correlation of the repeat and the alternate running curves: median "
        f"**{np.median(_corr):+.2f}** against {np.median(_corr_fake):+.2f} shuffled; negative in {np.mean(_corr < 0):.0%} of "
        f"the sessions ({np.mean(_corr_fake < 0):.0%} shuffled).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Does each mouse have its own period?** (user, 15 December) A period that differs between mice washes out when the sessions are pooled, so the autocorrelation is run again **per mouse**.

    The trivial fall over the first 50 lags is the running window itself, so what is shown is the **real minus the shuffled** autocorrelation of the same sessions: a period is a bump above 0 at a lag longer than the window.

    **The size of a bump means nothing on its own**, because it is the largest of many lags and the sessions are few. So six independent shuffles of the same sessions are made: three are averaged into the baseline that is subtracted, and the other three go through exactly the same statistic. They are a mouse with no period at all, measured with its amount of data, and the p is how often one of them reaches the real peak (0.25 is the smallest it can be with three). Lags past 300 are left out: there the two pieces of the session barely overlap and the estimate is wild.
    """)
    return


@app.cell
def _(GREY, mo, np, pd, plt, trials):
    _WINDOW, _LAGS, _MIN, _STEP, _NULLS = 50, 400, 450, 5, 6

    def _alternate_curve(group, shuffle=None):
        _g = group.sample(frac=1, random_state=shuffle) if shuffle is not None else group
        _rep = _g["same_side_as_previous"].astype(float).to_numpy()
        _c = _g["correct"].astype(float).to_numpy()
        return pd.Series(np.where(_rep == 0, _c, np.nan)).rolling(_WINDOW, min_periods=15).mean().to_numpy()

    def _session_autocorrelation(curve):
        _a = curve[~np.isnan(curve)]
        if len(_a) <= _LAGS or _a.var() == 0:
            return None
        _a = _a - _a.mean()
        return np.array([np.corrcoef(_a[:-_l], _a[_l:])[0, 1] if _l else 1.0 for _l in range(0, _LAGS, _STEP)])

    _lags = np.arange(0, _LAGS, _STEP)
    _use = (_lags >= _WINDOW) & (_lags <= 300)  # past the window, not at the edge
    _excess, _nulls, _counts = {}, {}, {}
    for _mouse in sorted(trials["subject"].unique()):
        _rows = [[] for _ in range(_NULLS + 1)]
        for _i, (_key, _g) in enumerate(trials[trials["subject"].eq(_mouse)].groupby("session_key")):
            if len(_g) < _MIN:
                continue
            _ac = _session_autocorrelation(_alternate_curve(_g))
            if _ac is None:
                continue
            _rows[0].append(_ac)
            for _j in range(_NULLS):
                _rows[_j + 1].append(_session_autocorrelation(_alternate_curve(_g, shuffle=1000 * (_j + 1) + _i)))
        if len(_rows[0]) < 5:
            continue
        _shuffles = [np.mean([_x for _x in _r if _x is not None], 0) for _r in _rows[1:]]
        _base = np.mean(_shuffles[: _NULLS // 2], 0)  # half the shuffles: the baseline to subtract
        _excess[_mouse] = np.mean(_rows[0], 0) - _base
        _nulls[_mouse] = [_s - _base for _s in _shuffles[_NULLS // 2:]]  # the other half: noise alone
        _counts[_mouse] = len(_rows[0])

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.6))
    _rows_md = []
    for _mouse in _excess:
        _ax[0].plot(_lags[_use], _excess[_mouse][_use], lw=1.5, label=f"{_mouse} ({_counts[_mouse]})")
        for _n in _nulls[_mouse]:
            _ax[1].plot(_lags[_use], _n[_use], color=GREY, lw=1)
        _peak = _excess[_mouse][_use].max()
        _null_peaks = [_n[_use].max() for _n in _nulls[_mouse]]
        _p = (1 + sum(_x >= _peak for _x in _null_peaks)) / (1 + len(_null_peaks))
        _rows_md.append(f"| {_mouse} | {_counts[_mouse]} | {_peak:+.3f} | {_lags[_use][_excess[_mouse][_use].argmax()]} | "
                        f"{', '.join(f'{_x:+.3f}' for _x in _null_peaks)} | {_p:.2f} |")
    for _a, _title in zip(_ax, ["Each mouse: real minus shuffled", "Shuffles only: what no period looks like"]):
        _a.axhline(0, color="k", lw=0.5)
        _a.set(title=_title, xlabel="Lag (trials)", ylabel="Excess autocorrelation")
    _ax[1].set_ylim(_ax[0].get_ylim())
    _ax[0].legend(fontsize=7, ncol=2)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "| Mouse | Sessions | Biggest excess | At lag | The same statistic in three shuffles | p |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(_rows_md)
        + "\n\nOnly the mice with at least 5 sessions of 450 trials or more are shown.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. What it means, and next steps

    Written after looking at the GAD2 cohort (15 December; sessions without injection, 9 mice).

    **Within a session they work almost without stopping.** With each mouse's own threshold (2 SD above its mean time between trials, 24 to 88 s) there are about 5 pauses per session: **6 bouts of 41 trials** (median), and 90% of the trials are in bouts of 50 or more. The fixed thresholds agree: 30 s gives the same picture, 15 s cuts the sessions into many short bouts, 60 s into 2 or 3 long ones. Many pauses come in the first 2 minutes: the mouse does a trial or two, then stops for a while. Sessions last 42 min (median, about 400 trials); a quarter reach the maximum duration and the rest end when the mouse leaves.

    **They stop after an error.** This is the clearest result:

    - A pause follows **3.6% of the wrong trials and 0.3% of the correct ones** (12 times more), in every mouse, and the same after easy, medium and hard errors: it is the missing reward, not the difficulty. A bit more after an error with a fixation break.
    - The last trial before a pause is wrong in 70 to 85% of the cases. Accuracy also falls in the 2 or 3 trials before (hard trials: from 0.70 to 0.55).
    - **They also leave the session after errors:** in the sessions the mouse ends (the only ones that say anything about its decision), the last 5 trials are much worse than the rest of the same sessions (hard trials 0.44 against about 0.70).

    **At the start of a bout:** more fixation breaks (75% in the first trial, down to 53% by the 9th) and a weaker effect of the last rewarded choice (0.53 against 0.8): after the pause the last trial counts less. The weight of the sound does not change.

    **Through the session:** the trial rate falls (11 to 6 trials per minute), fixation breaks go up a little (0.51 to 0.58) and so does the weight of the sound, while accuracy stays about the same. Careful: the late minutes are only the sessions that last that long, so part of this is which sessions are left.

    **Alternating is harder than repeating:** 90% correct when the correct side repeats, 72 to 75% when it alternates (the last rewarded choice pulls them to repeat).

    **The up and down of the alternate curve** (section 8) is real to look at, and the example sessions reproduce it, but these tests do not find structure behind it:

    - Its swing is **the same as in the shuffled session** (median SD 0.076 against 0.078; bigger than the shuffled one in 49% of the sessions, which is chance). A running accuracy over alternate trials is noisy: there are few of them in a 50-trial window and the proportion is far from 1, so it waves more than the repeat curve even when nothing changes.
    - No period, pooled or **per mouse** (asked 15 December, in case each mouse has its own): in the 7 mice with enough long sessions the biggest bump beyond the window is never clearly above what three shuffles of the same sessions reach (p = 0.25 at best, which is the floor of this test), and it lands at a different lag in each mouse (65 to 300 trials).
    - **No repeat-bias state:** if the mouse repeated more in some periods, the repeat and alternate curves would move in opposite directions. They are slightly **positively** correlated instead (median +0.06 against 0.00 shuffled; negative in 41% of the sessions against 50% shuffled): when one goes up the other tends to go up too, which is the signature of good and bad periods, not of alternating against repeating.

    This does not rule out states: these are smoothed-curve tests, and a GLM-HMM works trial by trial and can separate a bias change from an accuracy change. It does say that the visible wave is not by itself evidence of them (`PLAN.md`, section 7.3).

    **Cautions.** The weights in the last positions of a bout are low partly because those trials were chosen for being followed by a pause, which is mostly after errors: low weights there are partly selection. The time of a pause is measured from the starts of the trials, so it includes the trial itself (about 4 s).

    **Next:** MK-801 against saline (`drugs.py`), then the GLM-HMM, and the same in the other cohorts (the dropdown above).
    """)
    return


if __name__ == "__main__":
    app.run()
