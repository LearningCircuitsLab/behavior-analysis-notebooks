"""
Do the mice lapse just before they stop? (PLAN.md, section 3; the test was fixed there before looking.)

    python lapses_and_bouts.py

GLM + `lapse_history` has a constant lapse share: P(lapse) is the same on every trial before seeing the choice. After
seeing it, the posterior of each held-out trial is

    P(lapse | choice) = pi P_lapse(choice) / (pi P_lapse(choice) + (1 - pi) P_listen(choice))

with the weights of the fold where that session was held out. If lapses gather before the mouse stops, the posterior
rises toward the end of working bouts. To tell that apart from a plain drop in accuracy, among the errors: do more of
them look like lapses (errors against strong evidence that repeat a rewarded choice)?

Working bouts as in `bouts.py`: a new bout starts after a pause longer than 2 SD above the mouse's mean time between
trials; the positions in the bout count all the trials of the session (also those the model does not use). Sessions that
reached the time limit (55 min) are left out: there, the task stopped, not the mouse.
"""

from pathlib import Path

from common import BLUE, FOLDER, GREY, INK, ORANGE, STYLE  # first: it sets one thread, before numpy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

import model_zoo as zoo

plt.rcParams.update(STYLE)
LAST, MIDDLE_START, MIDDLE_END, LAGS = 5, 10, 30, 30


def bouts():
    """Every trial of the cohorts (as in bouts.py): position in its bout from the start and from the end."""
    every = pd.read_parquet(FOLDER / "trials.parquet", columns=["project", "subject", "date", "trial",
                                                                 "time_between_trials", "problem_drug", "problem_stage",
                                                                 "problem_faulty_ports"])
    every["row"] = np.arange(len(every))
    every = every[every["subject"].astype(str).isin(zoo.MAIN) & ~every["problem_drug"] & ~every["problem_stage"]
                  & ~every["problem_faulty_ports"]].sort_values(["subject", "date", "trial"]).reset_index(drop=True)
    every["session_key"] = every["subject"].astype(str) + " " + every["date"].astype(str)
    every["gap"] = every["time_between_trials"]
    every["wait"] = every.groupby("session_key")["gap"].shift(-1)
    minutes = every.groupby("session_key")["gap"].transform(lambda g: g.fillna(0).sum()) / 60
    every["at_cap"] = minutes.ge(55)
    threshold = every.groupby("subject", observed=True)["gap"].transform(lambda g: g.mean() + 2 * g.std())
    new = every["gap"].isna() | every["wait"].gt(threshold)
    key = every["session_key"] + " " + new.groupby(every["session_key"]).cumsum().astype(str)
    every["from_start"] = every.groupby(key).cumcount()
    every["to_end"] = key.map(key.value_counts()) - 1 - every["from_start"]
    every["bout_key"] = key
    return every.set_index("row")[["from_start", "to_end", "at_cap", "bout_key"]]


def posteriors():
    """Held-out P(lapse | choice), P(correct) expected by the model, and the trial's facts, for the 18 mice."""
    fits = pd.read_parquet(FOLDER / "model_all_fits.parquet").query("model == 'lapse_history'")
    saved = pd.read_parquet(FOLDER / "model_all_bits.parquet").query("model == 'lapse_history'").set_index("row")["bits"]
    data, frames = zoo.mice_data("all"), zoo.mouse_trials("all")
    out = []
    for mouse, (y, X, sessions, row) in data.items():
        trials = frames[mouse][0]
        for fold, (_, test) in enumerate(GroupKFold(zoo.FOLDS).split(X, groups=sessions)):
            f = fits[fits["subject"].eq(mouse) & fits["fold"].eq(fold)].iloc[0]
            w = np.stack(f["weights"])
            share = np.asarray(f["first"])[1]
            left_listen, left_lapse = expit(X[test] @ w[0]), expit(X[test] @ w[1])
            yt = y[test]
            p_listen = np.where(yt == 1, left_listen, 1 - left_listen)
            p_lapse = np.where(yt == 1, left_lapse, 1 - left_lapse)
            mixed = (1 - share) * p_listen + share * p_lapse
            if not np.allclose(np.log2(mixed), saved.reindex(row[test]).to_numpy(), atol=1e-8):
                raise ValueError(f"{mouse} fold {fold}: the weights do not give the saved bits")
            left = (1 - share) * left_listen + share * left_lapse
            correct_left = trials["correct_side"].astype(str).eq("left").to_numpy()[test]
            out.append(pd.DataFrame({
                "subject": mouse, "row": row[test], "posterior": share * p_lapse / mixed,
                "correct": trials["correct"].fillna(False).astype(bool).to_numpy()[test],
                "expected": np.where(correct_left, left, 1 - left),
                "difficulty": trials["difficulty"].astype(str).to_numpy()[test]}))
    return pd.concat(out, ignore_index=True)


def by_position(table, column, lags=LAGS):
    """Per mouse, the mean of the measures at each position 0..lags-1 of `column`."""
    t = table[table[column].lt(lags)]
    errors = t[~t["correct"]]
    return pd.concat({
        "P(lapse | choice)": t.groupby(["subject", column])["posterior"].mean(),
        "P(lapse) among errors": errors.groupby(["subject", column])["posterior"].mean(),
        "error, easy trials": 1 - t[t["difficulty"].eq("easy")].groupby(["subject", column])["correct"].mean(),
        "error, hard trials": 1 - t[t["difficulty"].eq("hard")].groupby(["subject", column])["correct"].mean(),
        "accuracy - expected": (t["correct"] - t["expected"]).groupby([t["subject"], t[column]]).mean(),
    }, axis=1)


def measures_of(m):
    """The measures per mouse, over the trials of table m."""
    errors = m[~m["correct"]]
    return pd.DataFrame({
        "P(lapse | choice)": m.groupby("subject")["posterior"].mean(),
        "P(lapse) among errors": errors.groupby("subject")["posterior"].mean(),
        "error, easy trials": 1 - m[m["difficulty"].eq("easy")].groupby("subject")["correct"].mean(),
        "error, hard trials": 1 - m[m["difficulty"].eq("hard")].groupby("subject")["correct"].mean(),
        "accuracy - expected": (m["correct"] - m["expected"]).groupby(m["subject"]).mean()})


if __name__ == "__main__":
    table = posteriors().join(bouts(), on="row", how="inner")
    table = table[~table["at_cap"]]
    fresh = pd.read_csv(zoo.SESSIONS).query("role == 'confirmation'")["subject"].unique()
    print(f"{len(table):,} held-out trials in sessions the mouse ended; bouts per mouse:")
    print(table.groupby("subject")["bout_key"].nunique().to_string())

    middle = measures_of(table[table["from_start"].ge(MIDDLE_START) & table["to_end"].ge(MIDDLE_END)])
    last = measures_of(table[table["to_end"].lt(LAST)])
    first = measures_of(table[table["from_start"].lt(LAST)])

    for name, edge in (("LAST 5 TRIALS BEFORE THE BOUT ENDS", last), ("FIRST 5 TRIALS OF THE BOUT", first)):
        print(f"\n=== {name}, minus the middle of the bouts (per mouse)")
        for measure in middle:
            d = (edge[measure] - middle[measure]).dropna()
            print(f"{measure:>22}: middle {middle[measure].mean():.4f}, change {d.mean():+.4f} (median {d.median():+.4f}),"
                  f" up in {(d > 0).sum()} of {len(d)}, p = {wilcoxon(d).pvalue:.4f}; confirmation mice "
                  f"{(d[d.index.isin(fresh)] > 0).sum()} of {d.index.isin(fresh).sum()}")
    per_mouse = pd.concat({"middle": middle, "last 5": last}, axis=1)
    print("\nPer mouse")
    print(per_mouse.round(4).to_string())

    # the figure: each measure against the position, from the end and from the start of the bout
    ends, starts = by_position(table, "to_end"), by_position(table, "from_start")
    measures = list(middle)
    fig, axes = plt.subplots(2, len(measures), figsize=(19, 6.6), sharey="col")
    for r, (positions, label, color) in enumerate(((ends, "Trials before the bout ends", ORANGE),
                                                   (starts, "Trials from the start of the bout", BLUE))):
        for c, measure in enumerate(measures):
            ax = axes[r, c]
            per = positions[measure].unstack("subject")
            per = per.sub(middle[measure], axis=1)  # each mouse from its own middle of the bouts
            x = per.index.to_numpy()
            ax.plot(x, per.to_numpy(), color=GREY, lw=0.6, alpha=0.7)
            mean, sem = per.mean(axis=1), per.std(axis=1) / np.sqrt(per.notna().sum(axis=1))
            ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
            ax.plot(x, mean, color=color, lw=2.2)
            ax.axhline(0, color=INK, lw=0.8)
            if r == 0:
                ax.invert_xaxis()
                ax.set_title(measure)
            ax.set_xlabel(label)
            spread = np.nanpercentile(np.abs(per.to_numpy()), 90)
            ax.set_ylim(-1.3 * spread, 1.3 * spread)
        axes[r, 0].set_ylabel("minus the middle of the bouts")
    fig.suptitle("Lapses and working bouts, 18 mice (grey: each mouse; colour: mean and standard error). "
                 "Right of the top row: the last trial before the pause", x=0.01, ha="left")
    fig.tight_layout()
    out = Path(__file__).parent / "exports" / "lapses_and_bouts.png"
    fig.savefig(out, dpi=130)
    print("->", out)
