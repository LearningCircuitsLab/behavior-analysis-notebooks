import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MK-801 against saline

    The GAD2 mice (`COT_cannula_GAD2_data`) received MK-801 (0.01 mg/ml, 0.01 ml/g, IP) or saline before some sessions: **9 mice, 6 to 12 sessions of each**, all with the same hold (0.3 s), all cloud-of-tones, all started by hand around midday. Saline is the baseline, never the sessions without injection.

    **The predictions were written before looking** (`PLAN.md`, section 3, 15 December):

    1. Working bouts get shorter, so fewer trials per session.
    2. Accuracy within bouts does not change.
    3. The weight of the sound and its timing do not change.
    4. The effect of the last reward does not change.
    5. Fixation breaks: no direction predicted.

    Sections:

    1. The sessions
    2. Speed: how fast they work
    3. Working bouts and pauses
    4. Accuracy
    5. Fixation breaks and what they do after one
    6. The choice: weights and the GLM
    7. The sound through the trial (temporal kernel)
    8. Everything together, against the predictions

    **How everything is compared.** Each mouse gives one value per drug, from all its sessions of that drug. The paired difference (MK-801 minus saline) is tested over the 9 mice with a **Wilcoxon signed-rank test**; with 9 mice the smallest possible p is 0.004, and 9 of 9 mice moving the same way gives p = 0.004. The plots show each mouse as a thin line between its two values.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    from common import (BLUE, FOLDER, GREY, INK, ORANGE, POSITIONS, SOUND_START, STYLE, TONE_STEP, cached_load, fit,
                        heard, mice_of, model, residuals, score)

    plt.rcParams.update(STYLE)
    PROJECT = "COT_cannula_GAD2_data"
    DRUGS = ["saline", "mk801"]  # the baseline first
    COLORS = {"saline": GREY, "mk801": ORANGE}
    mo.md(f"Cohort: `{PROJECT}`.")
    return (BLUE, COLORS, DRUGS, FOLDER, GREY, INK, ORANGE, POSITIONS, PROJECT, SOUND_START, TONE_STEP, cached_load,
            fit, heard, mice_of, mo, model, np, pd, plt, residuals, score, wilcoxon)


@app.cell
def _(COLORS, DRUGS, PROJECT, cached_load, np, pd, plt, wilcoxon):
    trials, low, high, holds = cached_load(PROJECT, drugs=True)
    trials = trials[trials["drug"].isin(DRUGS)].reset_index(drop=True)
    _keep = trials.index.to_numpy()
    low, high, holds = low[_keep], high[_keep], holds[_keep]
    MICE = sorted(trials["subject"].unique())

    def per_mouse(values, use=None, table=None, how="mean"):
        """One value per mouse and drug: (saline, mk801) columns, mice as rows."""
        table = trials if table is None else table
        v = pd.Series(np.asarray(values, float), index=table.index)
        use = pd.Series(True, index=table.index) if use is None else pd.Series(np.asarray(use), index=table.index)
        out = v[use].groupby([table.loc[use, "subject"], table.loc[use, "drug"]]).agg(how).unstack()
        return out.reindex(index=MICE, columns=DRUGS)

    def compare(ax, table, title="", ylabel="", percent=False, fmt="{:.3g}"):
        """Paired plot of a per_mouse table, with the Wilcoxon p over the mice."""
        t = table * (100 if percent else 1)
        for _m in t.index:
            ax.plot([0, 1], t.loc[_m], color="0.75", lw=1, marker="o", ms=3, zorder=1)
        ax.plot([0, 1], t.mean(), color=COLORS["mk801"], lw=2.5, marker="o", zorder=3)
        _d = (t[DRUGS[1]] - t[DRUGS[0]]).dropna()
        p = wilcoxon(_d).pvalue if len(_d) > 2 and _d.abs().sum() > 0 else np.nan
        ax.set(xticks=[0, 1], xticklabels=["saline", "MK-801"], xlim=(-0.3, 1.3), ylabel=ylabel,
               title=f"{title}\n{fmt.format(t[DRUGS[0]].mean())} → {fmt.format(t[DRUGS[1]].mean())}, p = {p:.3f}")
        return p

    def table_row(name, table, percent=False, fmt="{:.3g}"):
        t = table * (100 if percent else 1)
        _d = (t[DRUGS[1]] - t[DRUGS[0]]).dropna()
        p = wilcoxon(_d).pvalue if len(_d) > 2 and _d.abs().sum() > 0 else np.nan
        _up = int((_d > 0).sum())
        return (f"| {name} | {fmt.format(t[DRUGS[0]].mean())} | {fmt.format(t[DRUGS[1]].mean())} | "
                f"{_d.mean():+.3g} | {_up}/{len(_d)} | {p:.3f} |")

    plt.close("all")
    return MICE, compare, holds, high, low, per_mouse, table_row, trials


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The sessions

    All the trials of the injection sessions (every stimulus, also the trials without a choice), to describe the sessions themselves. A session ends when the mouse leaves or when it reaches the maximum duration; these were started by hand, so the end is the part that belongs to the mouse.
    """)
    return


@app.cell
def _(DRUGS, FOLDER, PROJECT, np, pd):
    _all = pd.read_parquet(FOLDER / "trials.parquet")
    _all["row"] = np.arange(len(_all))
    every = _all[_all["project"].eq(PROJECT) & _all["problem_drug"] & ~_all["problem_stage"]
                 & ~_all["problem_faulty_ports"]].sort_values(["subject", "date", "trial"]).reset_index(drop=True)
    every["drug"] = every["note"].str.strip().str.lower().str.split(",").str[0]
    every = every[every["drug"].isin(DRUGS)].reset_index(drop=True)
    every["session_key"] = every["subject"].astype(str) + " " + every["date"].astype(str)
    every["gap"] = every["time_between_trials"]
    every["wait"] = every.groupby("session_key")["gap"].shift(-1)  # a long trial is a pause before it
    every["minute"] = every.groupby("session_key")["gap"].transform(lambda g: g.fillna(0).cumsum()) / 60
    # each mouse's own threshold for a pause, from its SALINE sessions (so the drug cannot move the threshold)
    _base = every[every["drug"].eq("saline")].groupby("subject")["gap"]
    own = (_base.mean() + 2 * _base.std()).rename("own_threshold")
    every = every.join(own, on="subject")
    sessions = every.groupby("session_key").agg(
        subject=("subject", "first"), drug=("drug", "first"), start=("date", "first"), trials=("trial", "size"),
        minutes=("minute", "last")).reset_index()
    sessions["at_cap"] = sessions["minutes"].ge(55)
    return every, own, sessions


@app.cell
def _(compare, mo, own, plt, sessions):
    _fig, _ax = plt.subplots(1, 4, figsize=(13, 3.2))
    _by = lambda col, how="mean": sessions.groupby(["subject", "drug"])[col].agg(how).unstack()[["saline", "mk801"]]
    compare(_ax[0], _by("trials"), "Trials per session", "Trials")
    compare(_ax[1], _by("minutes"), "Session length", "Minutes")
    compare(_ax[2], _by("at_cap"), "Reached the maximum duration", "% of sessions", percent=True, fmt="{:.0f}%")
    compare(_ax[3], _by("session_key", "size"), "Sessions", "Sessions per mouse", fmt="{:.1f}")
    _fig.tight_layout()
    _n = sessions.groupby("drug").agg(sessions=("session_key", "size"), trials=("trials", "sum"))
    mo.vstack([_fig, mo.md(
        f"{_n.loc['mk801', 'sessions']} MK-801 and {_n.loc['saline', 'sessions']} saline sessions "
        f"({_n.loc['mk801', 'trials']} and {_n.loc['saline', 'trials']} trials). Each mouse's pause threshold "
        f"(2 SD of the time between trials) is taken from its **saline** sessions, so that the drug cannot move it: "
        f"{own.min():.0f} to {own.max():.0f} s.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Speed: how fast they work

    The time between trials (from the start of a trial to the start of the next one), the reaction time (from the end of the hold to the side poke) and the trials per minute through the session.
    """)
    return


@app.cell
def _(COLORS, compare, every, mo, np, plt, sessions):
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    _by = lambda col, how: every.groupby(["subject", "drug"])[col].agg(how).unstack()[["saline", "mk801"]]
    compare(_ax[0], _by("gap", "median"), "Time between trials", "Median (s)")
    compare(_ax[1], _by("reaction_time", "median"), "Reaction time", "Median (s)")
    compare(_ax[2], _by("first_hold", "median"), "First center poke", "Median (s)")
    # trials per minute through the session
    _edges = np.arange(0, 65, 5)
    _bin = np.digitize(every["minute"].to_numpy(), _edges) - 1
    for _drug in ("saline", "mk801"):
        _rows = []
        for _mouse, _g in every[every["drug"].eq(_drug)].groupby("subject"):
            _per = _g.groupby([_bin[_g.index], "session_key"]).size().unstack().reindex(range(len(_edges) - 1)) / 5
            _rows.append(_per.mean(axis=1).to_numpy())
        _ax[3].plot(_edges[:-1] + 2.5, np.nanmean(_rows, 0), color=COLORS[_drug], lw=2.5, label=_drug)
    _ax[3].set(title="Trials per minute", xlabel="Minute of the session", ylabel="Trials per minute")
    _ax[3].legend()
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("The reaction time and the first center poke are medians over the trials of the mouse.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Working bouts and pauses

    The same definitions as in `bouts.py`: a **pause** is a time between trials above the mouse's threshold (2 SD of its saline sessions), and a **bout** is a run of trials without a pause. Prediction 1 was that MK-801 makes the bouts shorter.
    """)
    return


@app.cell
def _(compare, every, mo, np, pd, plt):
    _new = every["gap"].isna() | every["wait"].gt(every["own_threshold"])
    every["bout"] = _new.groupby(every["session_key"]).cumsum()
    every["bout_key"] = every["session_key"] + " " + every["bout"].astype(str)
    every["bout_size"] = every["bout_key"].map(every["bout_key"].value_counts())
    every["from_start"] = every.groupby("bout_key").cumcount()
    every["to_end"] = every["bout_size"] - 1 - every["from_start"]
    _bouts = every.groupby("bout_key").agg(subject=("subject", "first"), drug=("drug", "first"),
                                           size=("trial", "size"), session=("session_key", "first"))
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    _per_mouse = lambda df, col, how: df.groupby(["subject", "drug"])[col].agg(how).unstack()[["saline", "mk801"]]
    compare(_ax[0], _per_mouse(_bouts, "size", "median"), "Trials per bout", "Median trials")
    compare(_ax[1], _per_mouse(_bouts, "size", "mean"), "Trials per bout (mean)", "Trials")
    _per_session = _bouts.groupby(["session", "subject", "drug"]).size().reset_index(name="bouts")
    compare(_ax[2], _per_mouse(_per_session, "bouts", "mean"), "Bouts per session", "Bouts")
    _pause = every.assign(p=every["wait"].gt(every["own_threshold"]).astype(float))
    compare(_ax[3], _per_mouse(_pause, "p", "mean"), "Trials followed by a pause", "% of trials", percent=True,
            fmt="{:.2f}%")
    _fig.tight_layout()
    _med = _bouts.groupby("drug")["size"].median()
    mo.vstack([_fig, mo.md(f"Median bout: {_med['saline']:.0f} trials with saline, {_med['mk801']:.0f} with MK-801.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Do they still pause after an error?** The pause after a wrong trial and after a correct one, with each drug. And the length of the pauses themselves.
    """)
    return


@app.cell
def _(COLORS, compare, every, mo, np, plt):
    _ok = every["correct"].notna() & every["wait"].notna()
    _p = every.assign(p=every["wait"].gt(every["own_threshold"]).astype(float))[_ok]
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    _by = lambda use, col="p", how="mean": _p[use].groupby(["subject", "drug"])[col].agg(how).unstack()[["saline", "mk801"]]
    compare(_ax[0], _by(~_p["correct"].astype(bool)), "Pause after a wrong trial", "% of wrong trials", percent=True,
            fmt="{:.1f}%")
    compare(_ax[1], _by(_p["correct"].astype(bool)), "Pause after a correct trial", "% of correct trials", percent=True,
            fmt="{:.2f}%")
    _pauses = every[every["wait"].gt(every["own_threshold"])]
    compare(_ax[2], _pauses.groupby(["subject", "drug"])["wait"].median().unstack()[["saline", "mk801"]],
            "Pause length", "Median (s)")
    for _drug in ("saline", "mk801"):
        _ax[3].hist(_pauses.loc[_pauses["drug"].eq(_drug), "wait"], bins=np.logspace(np.log10(10), np.log10(3600), 30),
                    histtype="step", color=COLORS[_drug], lw=2, density=True, label=_drug)
    _ax[3].set(xscale="log", xlabel="Pause (s)", ylabel="Density", title="Pause length")
    _ax[3].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Accuracy

    Prediction 2 was that accuracy does not change. Overall, by difficulty, and through the bout (the first and the last trials of bouts of 20 trials or more).
    """)
    return


@app.cell
def _(COLORS, compare, mo, np, per_mouse, plt, trials):
    _correct = trials["correct"].astype(float).to_numpy()
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    compare(_ax[0], per_mouse(_correct), "Accuracy, all trials", "% correct", percent=True, fmt="{:.1f}%")
    for _i, _d in enumerate(("easy", "medium", "hard")):
        compare(_ax[_i + 1], per_mouse(_correct, use=trials["difficulty"].eq(_d)), f"Accuracy, {_d}", "% correct",
                percent=True, fmt="{:.1f}%")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(COLORS, every, mo, np, plt):
    _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.2))
    _long = every["bout_size"].ge(20)
    _correct = every["correct"].astype(float)
    for _drug in ("saline", "mk801"):
        _use = _long & every["drug"].eq(_drug)
        for _col, _a, _sign in [("from_start", _ax[0], 1), ("to_end", _ax[1], -1)]:
            _m = [[np.nanmean(_correct[_use & every["subject"].eq(_s) & every[_col].eq(_p)]) for _p in range(10)]
                  for _s in sorted(every["subject"].unique())]
            _a.plot(_sign * np.arange(10), 100 * np.nanmean(_m, 0), color=COLORS[_drug], lw=2.5, label=_drug)
        # through the session
        _edges = np.arange(0, 65, 5)
        _bin = np.digitize(every["minute"].to_numpy(), _edges) - 1
        _m = [[np.nanmean(_correct[every["drug"].eq(_drug) & every["subject"].eq(_s) & (_bin == _b)])
               for _b in range(len(_edges) - 1)] for _s in sorted(every["subject"].unique())]
        _ax[2].plot(_edges[:-1] + 2.5, 100 * np.nanmean(_m, 0), color=COLORS[_drug], lw=2.5, label=_drug)
    _ax[0].set(title="Through the bout", xlabel="Trials from the start of the bout", ylabel="% correct")
    _ax[1].set(title="End of the bout", xlabel="Trials before the end of the bout")
    _ax[2].set(title="Through the session", xlabel="Minute of the session", ylabel="% correct")
    _ax[0].legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Fixation breaks and what they do after one

    Prediction 5 made no claim here. How often the first attempt is too short, how many breaks a trial has, how long they hold before leaving, and whether they poke a side port while away.
    """)
    return


@app.cell
def _(FOLDER, compare, every, mo, np, pd, per_mouse, plt, trials):
    _fig, _ax = plt.subplots(1, 4, figsize=(14, 3.2))
    _by = lambda col, how="mean": every.groupby(["subject", "drug"])[col].agg(how).unstack()[["saline", "mk801"]]
    compare(_ax[0], _by("fixation_break"), "Trials with a fixation break", "% of trials", percent=True, fmt="{:.1f}%")
    compare(_ax[1], _by("breaks", "mean"), "Breaks per trial", "Breaks")
    compare(_ax[2], _by("first_hold", "median"), "Hold before the first break", "Median (s)")
    _after = pd.read_parquet(FOLDER / "after_breaks.parquet")
    _info = trials.set_index("row")[["subject", "drug"]]
    _after = _after[_after["row"].isin(_info.index)].join(_info, on="row")
    _poked = _after.assign(p=_after["side_poke"].ne("none").astype(float))
    compare(_ax[3], _poked.groupby(["subject", "drug"])["p"].mean().unstack()[["saline", "mk801"]],
            "Side poke after a break", "% of breaks", percent=True, fmt="{:.0f}%")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("`first_hold` is the first center poke of the trial: with a break it is how long they held "
                           "before leaving, and without one it is the completed hold.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The choice: weights and the GLM

    A logistic regression of the choice (left against right), fitted for each mouse **and drug**, on the simplest good model of `choices.py`: the number of low tones, the number of high tones, the last choice if it was rewarded, the last choice if it was not, and a bias. Predictions 3 and 4 were that the sound weight and the last-reward weight do not change.

    - **Sound**: the weight of a low tone, with the sign turned round (a low tone pushes to the right), so a higher value means more weight on the sound.
    - The **bias** is the intercept: positive means a pull to the left.
    - **Held out**: how much better the model predicts sessions it was not fitted on than a model with the bias alone (thousandths of a bit per trial, higher is better), fitted and scored within each drug.
    """)
    return


@app.cell
def _(DRUGS, MICE, compare, high, low, mo, model, np, pd, plt, score, trials):
    _y = trials["first_choice"].eq("left").to_numpy()
    _c1 = trials["choice_1"].fillna(0).to_numpy()
    _r1 = trials["reward_1"].fillna(False).to_numpy(bool)
    X = np.c_[low.sum(1), high.sum(1), np.where(_r1, _c1, 0), np.where(_r1, 0, _c1)]
    NAMES = ["Sound (-low tone)", "High tones", "Last choice, rewarded", "Last choice, not rewarded", "Bias"]
    _w = {}
    _s = {}
    for _mouse in MICE:
        for _drug in DRUGS:
            _i = np.flatnonzero(trials["subject"].eq(_mouse).to_numpy() & trials["drug"].eq(_drug).to_numpy())
            _m = model(X[_i], _y[_i])
            _w[(_mouse, _drug)] = np.r_[_m.coef_[0], _m.intercept_]
            _zero = np.zeros((len(_i), 1))  # the bias alone, as the baseline
            _s[(_mouse, _drug)] = (score(X[_i], _y[_i], trials["session_key"].to_numpy()[_i])
                                   - score(_zero, _y[_i], trials["session_key"].to_numpy()[_i]))
    weights = pd.DataFrame(_w, index=NAMES).T.rename_axis(["subject", "drug"])
    weights["Sound (-low tone)"] *= -1
    held_out = pd.Series(_s).rename_axis(["subject", "drug"]).unstack()[DRUGS]
    _fig, _ax = plt.subplots(1, 5, figsize=(16, 3.2))
    for _a, _name in zip(_ax, NAMES):
        compare(_a, weights[_name].unstack()[DRUGS], _name, "Weight")
    _fig.tight_layout()
    _fig2, _ax2 = plt.subplots(figsize=(3.4, 3.2))
    compare(_ax2, held_out, "Held-out sessions", "Thousandths of a bit", fmt="{:.0f}")
    _fig2.tight_layout()
    mo.vstack([_fig, _fig2])
    return NAMES, X, held_out, weights


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. The sound through the trial (temporal kernel)

    The weight of a low tone at each position of the sound, fitted for each mouse and drug (tones minus their mean in the trials of the same side and difficulty, as in `choices.py`), using only the positions the mouse heard. Prediction 3 was that this does not change, in size or in timing.
    """)
    return


@app.cell
def _(COLORS, DRUGS, MICE, POSITIONS, SOUND_START, TONE_STEP, fit, mo, np, plt, residuals, trials, low, high):
    _group = (trials["subject"].astype(str) + trials["difficulty"].astype(str) + trials["correct_side"].astype(str)
              + trials["drug"].astype(str)).to_numpy()
    _rl, _rh = residuals(low, _group), residuals(high, _group)
    _y = trials["first_choice"].eq("left").to_numpy()
    _hold = trials["completed_hold"].to_numpy()
    _kernels = {}
    for _drug in DRUGS:
        _k = []
        for _mouse in MICE:
            _i = np.flatnonzero(trials["subject"].eq(_mouse).to_numpy() & trials["drug"].eq(_drug).to_numpy())
            _k.append(-fit(np.c_[_rl[_i], _rh[_i]], _y[_i])[:POSITIONS])
        _kernels[_drug] = np.array(_k)
    _x = (SOUND_START + TONE_STEP * np.arange(POSITIONS)) * 1000
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for _drug in DRUGS:
        _m = _kernels[_drug]
        _ax[0].plot(_x, _m.mean(0), color=COLORS[_drug], lw=2.5, label=_drug)
        _ax[0].fill_between(_x, _m.mean(0) - _m.std(0) / np.sqrt(len(_m)), _m.mean(0) + _m.std(0) / np.sqrt(len(_m)),
                            color=COLORS[_drug], alpha=0.25)
    _ax[0].axhline(0, color="k", lw=0.5)
    _ax[0].set(title="Weight of a low tone by position", xlabel="Time from the center poke (ms)", ylabel="Weight")
    _ax[0].legend()
    _d = _kernels["mk801"] - _kernels["saline"]
    for _row in _d:
        _ax[1].plot(_x, _row, color="0.8", lw=1)
    _ax[1].plot(_x, _d.mean(0), color=COLORS["mk801"], lw=2.5)
    _ax[1].axhline(0, color="k", lw=0.5)
    _ax[1].set(title="MK-801 minus saline, per mouse", xlabel="Time from the center poke (ms)", ylabel="Difference")
    _fig.tight_layout()
    # center of mass of the kernel (its timing), per mouse and drug
    _centre = {_drug: (_kernels[_drug].clip(min=0) * _x).sum(1) / _kernels[_drug].clip(min=0).sum(1) for _drug in DRUGS}
    mo.vstack([_fig, mo.md(
        f"Centre of mass of the positive part of the kernel (its timing): saline {_centre['saline'].mean():.0f} ms, "
        f"MK-801 {_centre['mk801'].mean():.0f} ms. Hold: {np.nanmedian(_hold) * 1000:.0f} ms (median).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Everything together, against the predictions

    Every measure as the mean over the 9 mice, with the paired difference, how many mice moved up, and the Wilcoxon p over the mice. With 9 mice, p = 0.004 is the smallest possible value (all 9 in the same direction).
    """)
    return


@app.cell
def _(DRUGS, NAMES, every, held_out, mo, np, pd, per_mouse, sessions, table_row, trials, weights):
    _rows = []
    _by_session = lambda col, how="mean": sessions.groupby(["subject", "drug"])[col].agg(how).unstack()[DRUGS]
    _by_trial = lambda col, how="mean": every.groupby(["subject", "drug"])[col].agg(how).unstack()[DRUGS]
    _rows.append(table_row("Trials per session", _by_session("trials")))
    _rows.append(table_row("Session length (min)", _by_session("minutes")))
    _rows.append(table_row("Time between trials, median (s)", _by_trial("gap", "median")))
    _rows.append(table_row("Reaction time, median (s)", _by_trial("reaction_time", "median")))
    _bouts = every.groupby("bout_key").agg(subject=("subject", "first"), drug=("drug", "first"), size=("trial", "size"))
    _rows.append(table_row("Trials per bout (median)", _bouts.groupby(["subject", "drug"])["size"].median().unstack()[DRUGS]))
    _rows.append(table_row("Trials per bout (mean)", _bouts.groupby(["subject", "drug"])["size"].mean().unstack()[DRUGS]))
    _pause = every.assign(p=every["wait"].gt(every["own_threshold"]).astype(float))
    _rows.append(table_row("Trials followed by a pause (%)", _pause.groupby(["subject", "drug"])["p"].mean().unstack()[DRUGS],
                           percent=True, fmt="{:.2f}"))
    _ok = every["correct"].notna() & every["wait"].notna()
    _wrong = _pause[_ok & ~every["correct"].astype(bool)]
    _rows.append(table_row("Pause after a wrong trial (%)", _wrong.groupby(["subject", "drug"])["p"].mean().unstack()[DRUGS],
                           percent=True, fmt="{:.1f}"))
    _correct = trials["correct"].astype(float).to_numpy()
    _rows.append(table_row("Accuracy, all (%)", per_mouse(_correct), percent=True, fmt="{:.1f}"))
    for _d in ("easy", "medium", "hard"):
        _rows.append(table_row(f"Accuracy, {_d} (%)", per_mouse(_correct, use=trials["difficulty"].eq(_d)),
                               percent=True, fmt="{:.1f}"))
    _rows.append(table_row("Fixation breaks (%)", _by_trial("fixation_break"), percent=True, fmt="{:.1f}"))
    _rows.append(table_row("Breaks per trial", _by_trial("breaks", "mean")))
    _rows.append(table_row("Hold before the first break (s)", _by_trial("first_hold", "median")))
    for _name in NAMES:
        _rows.append(table_row(f"Weight: {_name.lower()}", weights[_name].unstack()[DRUGS]))
    _rows.append(table_row("Held out (thousandths of a bit)", held_out, fmt="{:.0f}"))
    mo.md("| Measure | Saline | MK-801 | Difference | Mice up | p |\n|---|---|---|---|---|---|\n" + "\n".join(_rows))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What the predictions said

    Written 15 December, after looking, against the predictions of `PLAN.md` section 3 (written before).

    | Prediction | Result |
    |---|---|
    | 1. Working bouts get shorter, so fewer trials per session | **No.** Bouts are **not** shorter (mean 85 → 106 trials, 7 of 9 mice **up**, p = 0.10; the median is noisy), there are no more pauses (1.29% → 1.09% of the trials, p = 0.13), and the number of trials per session does not fall (388 → 399, p = 0.30). What does change is the **session**: every one of the 9 mice runs a **shorter session** (51.5 → 49.3 min, p = 0.004) |
    | 2. Accuracy within bouts does not change | **Yes.** 80.9% → 81.2% overall (p = 0.50), and the same at every difficulty (hard 68.0% → 68.3%). The accuracy through the bout and through the session lies on top of the saline curve |
    | 3. The weight of the sound and its timing do not change | **Yes.** Weight of a low tone 0.055 → 0.051 (p = 0.16); the temporal kernel of the two drugs overlaps, with the same centre of mass (239 against 240 ms). The held-out prediction is the same (400 → 393 thousandths of a bit, p = 1.0) |
    | 4. The effect of the last reward does not change | **Yes.** 0.65 → 0.61 (p = 0.36), and the unrewarded last choice 0.28 → 0.22 (p = 0.36) |
    | 5. Fixation breaks: no direction predicted | They break **more times per trial** (1.53 → 1.71, 7 of 9 mice up, p = 0.055) without breaking in more trials (53.9% → 55.0%, p = 0.57) and without holding for a different time (0.295 → 0.294 s). After a break they **poke a side port more often** (59% → 63%, 8 of 9 mice, p = 0.020) |

    **What MK-801 does here, in one line:** at this dose it does not touch the decision at all (same accuracy, same use of the sound, same timing, same effect of the last reward), and it speeds the mouse up and makes it more restless: **faster reaction times** (0.297 → 0.272 s, all 9 mice, p = 0.004), a shorter time between trials (5.41 → 5.19 s, p = 0.039), **more trials in a shorter session**, more breaks within a trial and more side pokes while away.

    **So the earlier result is not reproduced in the form it was written.** The bouts within a session do not get shorter; the mouse leaves the box earlier instead. Two things to keep in mind before reading more into it:

    - These sessions were started by hand around midday, so leaving is the mouse's only way to end them, and the time awake and the handling are the same for both drugs.
    - A quarter to a half of the sessions reach the maximum duration, which censors the length: fewer MK-801 sessions reach it (45% → 39%), in the same direction.

    **Next:** the same comparison in the muscimol mice (3 mice, tail of the striatum and superior colliculus), and the GLM-HMM with the drug as an input to the transitions (`PLAN.md`, section 7.3): the restlessness (more breaks, more side pokes, faster) is the kind of thing a state model should pick up even when the choice model does not move.
    """)
    return


if __name__ == "__main__":
    app.run()
