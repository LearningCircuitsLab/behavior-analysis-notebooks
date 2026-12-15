import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MK-801 against saline

    The GAD2 mice (`COT_cannula_GAD2_data`) received MK-801 or saline before some sessions: **9 mice, 6 to 12 sessions of each**, all with the same hold (0.3 s), all cloud-of-tones, all started by hand around midday. Saline is the baseline, never the sessions without injection.

    **Three different MK-801 preparations were used, and the session notes do not say which** (every MK-801 note reads `mk801, IP, 0.01mg/ml, 0.01ml/g`). They are told apart by the date (user, 15 December), in `common.MK_MIXES`:

    | | Dose | Prepared by | Days | MK-801 sessions here |
    |---|---|---|---|---|
    | **mix1** | 0.01 mg/ml | Alexis | 18 to 31 July | 9 (the data starts on 25 July) |
    | **mix2** | 0.01 mg/ml | Nuo | 18 August to 2 September | 39 |
    | **mix3** | **0.02 mg/ml** | Nuo | 3 September on | 45 |

    **mix3 is twice the dose**, so the three are never pooled without saying so. Each mix is compared with the **saline sessions of the same weeks**, which also controls for the mice changing over the months. mix1 has only 9 sessions (1 or 2 per mouse, none in NUO058) and no saline at all in 6 of the 9 mice, so it is described but not tested.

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
    9. **The three preparations, one at a time**
    10. **The sessions with no injection**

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

    from common import (BLUE, FOLDER, GREY, INK, MK_MIXES, ORANGE, POSITIONS, SOUND_START, STYLE, TONE_STEP,
                        cached_load, fit, heard, mice_of, mix_of, model, residuals, score)

    plt.rcParams.update(STYLE)
    PROJECT = "COT_cannula_GAD2_data"
    DRUGS = ["saline", "mk801"]  # the baseline first
    COLORS = {"saline": GREY, "mk801": ORANGE}
    mo.md(f"Cohort: `{PROJECT}`.")
    return (BLUE, COLORS, DRUGS, FOLDER, GREY, INK, MK_MIXES, ORANGE, POSITIONS, PROJECT, SOUND_START, TONE_STEP,
            cached_load, fit, heard, mice_of, mix_of, mo, model, np, pd, plt, residuals, score, wilcoxon)


@app.cell
def _(COLORS, DRUGS, MK_MIXES, PROJECT, cached_load, np, pd, plt, wilcoxon):
    trials, low, high, holds = cached_load(PROJECT, drugs=True)
    MIXES = {_k: _v[2] for _k, _v in MK_MIXES.items()}  # name -> what it was, for the labels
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
    return MICE, MIXES, compare, holds, high, low, per_mouse, table_row, trials


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The sessions

    All the trials of the injection sessions (every stimulus, also the trials without a choice), to describe the sessions themselves. A session ends when the mouse leaves or when it reaches the maximum duration; these were started by hand, so the end is the part that belongs to the mouse.
    """)
    return


@app.cell
def _(DRUGS, FOLDER, PROJECT, mix_of, np, pd):
    _all = pd.read_parquet(FOLDER / "trials.parquet")
    _all["row"] = np.arange(len(_all))
    every = _all[_all["project"].eq(PROJECT) & _all["problem_drug"] & ~_all["problem_stage"]
                 & ~_all["problem_faulty_ports"]].sort_values(["subject", "date", "trial"]).reset_index(drop=True)
    every["drug"] = every["note"].str.strip().str.lower().str.split(",").str[0]
    every["mix"] = mix_of(every["date"])  # which MK-801 preparation was in use that week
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
        subject=("subject", "first"), drug=("drug", "first"), mix=("mix", "first"), start=("date", "first"),
        trials=("trial", "size"),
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

    > **Read section 9 before taking this table as the result.** Everything here pools the three MK-801 preparations, including the one at twice the dose. Split by preparation, the shorter session does not hold and the sound weight does fall at the higher dose.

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



@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. The three preparations, one at a time

    Everything above pools the three MK-801 preparations, which is wrong: **mix3 is twice the dose** (0.02 mg/ml against 0.01), and mix1 and mix2 are the same dose from different people and months apart. Here each one is compared with the **saline sessions of the same weeks**, so the comparison is not carrying the mice's own changes over the months.

    mix1 has 9 MK-801 sessions (1 or 2 per mouse, none in NUO058) and saline in only 3 of the 9 mice, so it gets no test here: its column is there to be looked at, not read as a result. **Section 10 tests it against the `no injection` sessions of the same week instead, where it has 8 mice.**
    """)
    return


@app.cell
def _(DRUGS, MICE, MIXES, NAMES, X, every, model, mo, np, pd, score, sessions,
      trials, wilcoxon):
    def _cell(table, percent, fmt):
        """saline -> MK-801 and the paired p, for one measure in one window."""
        t = table.reindex(index=MICE, columns=DRUGS) * (100 if percent else 1)
        d = (t[DRUGS[1]] - t[DRUGS[0]]).dropna()
        if len(d) == 0:
            return "—"  # no mouse has both drugs in this window
        if len(d) < 3 or d.abs().sum() == 0:
            return f"{fmt.format(t[DRUGS[0]].mean())} → {fmt.format(t[DRUGS[1]].mean())} ({len(d)} mice)"
        p = wilcoxon(d).pvalue
        star = "**" if p < 0.05 else ""
        return (f"{fmt.format(t[DRUGS[0]].mean())} → {fmt.format(t[DRUGS[1]].mean())}, "
                f"{star}p = {p:.3f}{star} ({int((d > 0).sum())}/{len(d)})")

    def _measures(mix):
        """Every measure for one window, as {name: (table, percent, fmt)}."""
        s, e = sessions[sessions["mix"].eq(mix)], every[every["mix"].eq(mix)]
        t = trials[trials["mix"].eq(mix)]
        by_s = lambda c, how="mean": s.groupby(["subject", "drug"])[c].agg(how).unstack()
        by_e = lambda c, how="mean": e.groupby(["subject", "drug"])[c].agg(how).unstack()
        by_t = lambda v, use=None: (pd.Series(np.asarray(v, float), index=t.index)[use if use is not None else slice(None)]
                                    .groupby([t["subject"], t["drug"]]).mean().unstack())
        out = {
            "Trials per session": (by_s("trials"), False, "{:.0f}"),
            "Session length (min)": (by_s("minutes"), False, "{:.1f}"),
            "Time between trials, median (s)": (by_e("gap", "median"), False, "{:.2f}"),
            "Reaction time, median (s)": (by_e("reaction_time", "median"), False, "{:.3f}"),
        }
        b = e.groupby("bout_key").agg(subject=("subject", "first"), drug=("drug", "first"), size=("trial", "size"))
        out["Trials per bout (mean)"] = (b.groupby(["subject", "drug"])["size"].mean().unstack(), False, "{:.0f}")
        pause = e.assign(p=e["wait"].gt(e["own_threshold"]).astype(float))
        out["Trials followed by a pause (%)"] = (pause.groupby(["subject", "drug"])["p"].mean().unstack(), True, "{:.2f}")
        correct = t["correct"].astype(float).to_numpy()
        out["Accuracy, all (%)"] = (by_t(correct), True, "{:.1f}")
        for d in ("easy", "medium", "hard"):
            out[f"Accuracy, {d} (%)"] = (by_t(correct, use=t["difficulty"].eq(d).to_numpy()), True, "{:.1f}")
        out["Fixation breaks (%)"] = (by_e("fixation_break"), True, "{:.1f}")
        out["Breaks per trial"] = (by_e("breaks", "mean"), False, "{:.2f}")
        out["Hold before the first break (s)"] = (by_e("first_hold", "median"), False, "{:.3f}")
        # the choice GLM, refitted inside this window only
        y = trials["first_choice"].eq("left").to_numpy()
        w, held = {}, {}
        for mouse in MICE:
            for drug in DRUGS:
                i = np.flatnonzero(trials["subject"].eq(mouse).to_numpy() & trials["drug"].eq(drug).to_numpy()
                                   & trials["mix"].eq(mix).to_numpy())
                keys = trials["session_key"].to_numpy()[i]
                folds = min(5, len(np.unique(keys)))  # a window can hold as few as 3 sessions of a mouse
                if len(i) < 300 or len(np.unique(y[i])) < 2 or folds < 3:
                    continue
                m = model(X[i], y[i])
                w[(mouse, drug)] = np.r_[m.coef_[0], m.intercept_]
                held[(mouse, drug)] = (score(X[i], y[i], keys, folds=folds)
                                       - score(np.zeros((len(i), 1)), y[i], keys, folds=folds))
        if w:
            W = pd.DataFrame(w, index=NAMES).T.rename_axis(["subject", "drug"])
            W["Sound (-low tone)"] *= -1
            for name in NAMES:
                out[f"Weight: {name.lower()}"] = (W[name].unstack(), False, "{:.3g}")
            out["Held out (thousandths of a bit)"] = (pd.Series(held).rename_axis(["subject", "drug"]).unstack(),
                                                     False, "{:.0f}")
        return out

    _per_mix = {mix: _measures(mix) for mix in MIXES}
    _names = list(_per_mix[list(MIXES)[-1]])  # the last window has every measure
    _head = ("| Measure | " + " | ".join(f"**{m}**<br>{d}" for m, d in MIXES.items()) + " |\n|---"
             + "|---" * len(MIXES) + "|\n")
    _body = []
    for _name in _names:
        _cells = []
        for _mix in MIXES:
            _got = _per_mix[_mix].get(_name)
            _cells.append(_cell(*_got) if _got is not None else "—")
        _body.append(f"| {_name} | " + " | ".join(_cells) + " |")
    mo.md(_head + "\n".join(_body))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What splitting the preparations changes

    Written 15 December, after the user said that three preparations were used. **Splitting changes the headline results of section 8**, so that section should be read as the pooled version and this one as the result.

    **What survives, and is the real effect of MK-801 here: the mice get faster.**

    - **Reaction time** falls in *every* mouse of *both* testable windows: 0.295 → 0.270 s in mix2 (8 of 8 mice, p = 0.008) and 0.301 → 0.273 s in mix3 (9 of 9, p = 0.004), and in the 3 mice of mix1 as well. Two preparations, two doses, 17 of 17 mice in the same direction.
    - **The time between trials** falls the same way (mix2 5.35 → 4.89 s, 6 of 8, p = 0.078; mix3 5.35 → 5.06 s, 7 of 9, p = 0.027).

    **What does not survive: the shorter session.** Section 8 reported that all 9 mice ran a shorter session (51.5 → 49.3 min, p = 0.004), and called it the one clear effect. Split by window it is not there:

    | | mix2 (0.01) | mix3 (0.02) |
    |---|---|---|
    | Session length | 51.1 → 45.0 min, p = 0.109 | 52.7 → 53.0 min, p = 0.910 |
    | Reached the maximum duration | 38 → 11%, p = 0.028 | 55 → 60%, p = 0.524 |
    | Length of the sessions that did **not** reach it | 46.1 → 43.8 min, p = 0.195 | 47.1 → 45.1 min, p = 0.312 |

    The pooled p = 0.004 came from pooling windows whose saline baselines differ, not from an effect that either window shows on its own. With the ceiling taken away both windows shorten by about 2 minutes and neither reaches significance. **A real but small effect is still possible; what is not supported is "every mouse runs a clearly shorter session".** The same applies to the breaks per trial (pooled p = 0.055; mix2 6 of 8 up, p = 0.25; mix3 p = 0.65).

    **What only the double dose shows: the sound counts for less.** In mix3 the weight of a low tone falls in 7 of 9 mice, 0.0624 → 0.0547 (−12%, p = 0.027), while in mix2, the same dose as mix1, it does not move at all (0.0536 → 0.0531, p = 1.000). That is the one measure here that behaves like a dose effect, and it is why section 8, which pools them, found only a hint (0.0553 → 0.0509, p = 0.164).

    Three reasons to hold it loosely until it is repeated:

    - **Accuracy does not follow it** (81.5 → 81.4% in mix3, and the same at every difficulty), and neither does the **held-out prediction** (415 → 400 thousandths of a bit, p = 1.000). A weight that falls 12% without costing any accuracy may be a change in the noise or the bias rather than in how much the sound is worth.
    - It is **one test among about thirty** here (fifteen measures in each of two windows), uncorrected, at p = 0.027. One such result is what thirty tests produce by chance.
    - Dose is not the only thing separating mix2 from mix3: they are different weeks, and mix3 is also a different bottle from the same person.

    **mix1 is not tested.** 9 sessions, 1 or 2 per mouse, and saline in only 3 of the 9 mice. Its numbers are in the table to be looked at, not to be read: the breaks per trial there (1.78 → 3.69 in 3 mice) is the kind of number that invites a story and cannot carry one.

    **What to do next:** the GLM-HMM with the drug on the transitions is now more interesting, not less. The effect that survives is about *speed and restlessness* rather than about the decision, which is exactly what a state model can show and a choice model cannot. If the double dose really does weaken the sound, it should appear as more time in a low-sound-weight state rather than as a uniform drop.
    """)
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. The sessions with no injection, and what they rescue

    The user asked (15 December) whether the manual sessions of the mix1 window might be saline sessions whose note the experimenter forgot to write. **They are not.** Every manual session of this cohort carries a note, and there is a third, explicit category:

    | Note on a manual session | Sessions |
    |---|---|
    | `saline, IP, 0.9%, 0.01ml/g` | 102 |
    | `mk801, IP, 0.01mg/ml, 0.01ml/g` | 93 |
    | **`no injection`** | **71** |
    | nothing at all | 3, of 1, 3 and 6 trials: sessions that were started and abandoned |

    `problem_drug` marks exactly the 195 injected sessions and none of the others, so nothing has been mislabelled. What makes mix1 thin is the **schedule**, not the notes: on 25 July seven mice were given MK-801 and the following day those same seven were run **with no injection** rather than with saline. Only NUO057, NUO059 and NUO065 ever received saline in that window.

    So the `no injection` sessions are a real, labelled, same-week, same-time-of-day baseline, handled exactly like the others but not injected. Two things come from them.
    """)
    return


@app.cell
def _(FOLDER, MIXES, PROJECT, mix_of, mo, np, pd, wilcoxon):
    _g = pd.read_parquet(FOLDER / "trials.parquet")
    _g = _g[_g["project"].eq(PROJECT) & ~_g["problem_stage"] & ~_g["problem_faulty_ports"]].copy()
    _n = _g["note"].fillna("").astype(str).str.strip().str.lower()
    _g["kind"] = np.select([_n.str.startswith("mk"), _n.str.startswith("saline"), _n.str.contains("no injection")],
                           ["mk801", "saline", "none"], default="")
    _g = _g[_g["kind"].ne("") & _g["run_mode"].eq("Manual")].copy()
    _g["mix"] = mix_of(_g["date"])
    _g["session_key"] = _g["subject"].astype(str) + " " + _g["date"].astype(str)
    _g["minute"] = _g.groupby("session_key")["time_between_trials"].transform(lambda s: s.fillna(0).cumsum()) / 60
    _ses = _g.groupby("session_key").agg(subject=("subject", "first"), kind=("kind", "first"), mix=("mix", "first"),
                                         trials=("trial", "size"), minutes=("minute", "last")).reset_index()
    _ses = _ses[_ses["trials"].ge(50)]  # the three abandoned sessions drop out here

    def _row(mix, drug, base, name, src, col, how, percent=False, fmt="{:.3g}"):
        table = (_ses if src == "session" else _g)
        table = table[table["mix"].eq(mix) & table["kind"].isin([drug, base])]
        t = table.groupby(["subject", "kind"])[col].agg(how).unstack().reindex(columns=[base, drug]).dropna()
        t = t * (100 if percent else 1)
        if len(t) < 3:
            return f"{len(t)} mice"
        d = t[drug] - t[base]
        p = wilcoxon(d).pvalue if d.abs().sum() > 0 else np.nan
        star = "**" if p < 0.05 else ""
        return (f"{fmt.format(t[base].mean())} → {fmt.format(t[drug].mean())}, {star}p = {p:.3f}{star} "
                f"({int((d > 0).sum())}/{len(t)})")

    _measures = [("Session length (min)", "session", "minutes", "mean", False, "{:.1f}"),
                 ("Trials per session", "session", "trials", "mean", False, "{:.0f}"),
                 ("Reaction time, median (s)", "trial", "reaction_time", "median", False, "{:.3f}"),
                 ("Time between trials, median (s)", "trial", "time_between_trials", "median", False, "{:.2f}"),
                 ("Accuracy (%)", "trial", "correct", "mean", True, "{:.1f}"),
                 ("Fixation breaks (%)", "trial", "fixation_break", "mean", True, "{:.1f}")]
    _out = []
    for _drug, _title in (("mk801", "MK-801 against no injection"), ("saline", "Saline against no injection")):
        _head = f"**{_title}**\n\n| Measure | " + " | ".join(MIXES) + " |\n|---" + "|---" * len(MIXES) + "|\n"
        _body = "\n".join("| " + _name + " | " + " | ".join(
            _row(_mix, _drug, "none", _name, _src, _col, _how, _pct, _fmt) for _mix in MIXES) + " |"
            for _name, _src, _col, _how, _pct, _fmt in _measures)
        _out.append(_head + _body)
    _c = pd.crosstab(_ses["mix"], _ses["kind"]).reindex(index=list(MIXES))
    _counts = ("| Window | " + " | ".join(_c.columns) + " |\n|---" + "|---" * len(_c.columns) + "|\n"
               + "\n".join("| " + _i + " | " + " | ".join(str(_v) for _v in _r) + " |" for _i, _r in _c.iterrows()))
    mo.md("Manual sessions of at least 50 trials, in each window:\n\n" + _counts + "\n\n" + "\n\n".join(_out))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **1. mix1 can be tested after all, and it agrees.** Against its own `no injection` sessions the first preparation has 8 mice instead of 3, and the reaction time falls in **every one of them**: 0.269 → 0.238 s, p = 0.008. With mix2 (8 of 8, p = 0.008) and mix3 (9 of 9, p = 0.004) that is **25 of 25 mouse-windows in the same direction, across three preparations and two doses**. Nothing else is consistent: the session does not shorten in any window against this baseline (p = 0.31, 0.64, 0.43), and accuracy and breaks do not move.

    **2. The injection itself does almost nothing.** Saline against no injection is flat on every measure in every window, with one exception (session length in mix2, 46.6 → 51.1 min, p = 0.039) which is the measure already known to be unstable here. So the handling and the needle are not what the MK-801 sessions are showing, and saline is a fair baseline.

    **One caveat on this baseline.** In this schedule a `no injection` day is almost always the **day after** an MK-801 day (26 July follows 25 July, 20 August follows 19 August, 3 September follows 2 September, and so on). If MK-801 left anything behind a day later, it would make this baseline resemble the drug and work *against* finding a difference. The reaction-time effect appears anyway, so it survives a conservative control; but these sessions should not be used as a clean "untreated" baseline for anything subtle.
    """)
    return

if __name__ == "__main__":
    app.run()
