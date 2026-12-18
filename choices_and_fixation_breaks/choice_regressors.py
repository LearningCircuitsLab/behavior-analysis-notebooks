"""
Which regressors should every model of `model_zoo.py` get? Chosen with the plain GLM, on the development set only.

    python choice_regressors.py          # tones, and then history (about a minute)

Each number is the gain on held-out sessions over the straight-line GLM used until 17 December, in thousandths of a bit
per trial, with the folds and the score of `model_zoo.py`.
"""

import model_zoo as zoo  # first: it sets one thread per process, before numpy

import numpy as np
import pandas as pd


def bends(count, at):
    """A line that can bend at the given counts: the count, and how far it is above each bend."""
    return np.c_[count, np.maximum(count[:, None] - np.asarray(at, float), 0)]


def ingredients():
    """{mouse: (y, sessions, row, trials, number of low tones, number of high tones)} of the development set."""
    out = {}
    for mouse, (trials, low, high) in zoo.mouse_trials().items():
        out[mouse] = (trials["first_choice"].eq("left").to_numpy().astype(int), pd.factorize(trials["session_key"])[0],
                      trials["row"].to_numpy(), trials, low.sum(1).astype(float), high.sum(1).astype(float))
    return out


def tone_shapes(low, high):
    four, share = [5, 12, 25, 40], high / np.maximum(low + high, 1)
    return {
        "straight low and high (until now)": np.c_[low, high],
        "low: straight": low[:, None],
        "low: 1 bend (12)": bends(low, [12]),
        "low: 2 bends (7, 20)": bends(low, [7, 20]),
        "low: 4 bends": bends(low, four),
        "high: 4 bends": bends(high, four),
        "low: 4 bends, high: straight": np.c_[bends(low, four), high],
        "low: 4 bends, high: 4 bends": np.c_[bends(low, four), bends(high, four)],
        "one number: log of low": np.log1p(low)[:, None],
        "one number: square root of low": np.sqrt(low)[:, None],
        "one number: cube root of low": np.cbrt(low)[:, None],
        "one number: log of high": np.log1p(high)[:, None],
        "one number: log(high / low)": np.log((high + 1) / (low + 1))[:, None],
        "one number: share of high": share[:, None],
        "two numbers: log of low, log of high": np.c_[np.log1p(low), np.log1p(high)],
        "two numbers: cube root of low, of high": np.c_[np.cbrt(low), np.cbrt(high)],
    }


def histories(trials, sessions):
    """Previous choices (1 left, -1 right) by outcome. All of them include the last trial."""
    new = zoo.session_starts(sessions)
    choice = trials["choice_1"].fillna(0).to_numpy(float)
    rewarded = trials["reward_1"].fillna(False).to_numpy(bool)
    yes, no = np.where(rewarded, choice, 0), np.where(rewarded, 0, choice)
    last = np.c_[yes, no]
    lags = lambda n: np.column_stack(  # noqa: E731
        [np.where(trials[f"reward_{k}"].fillna(False).to_numpy(bool) == r, trials[f"choice_{k}"].fillna(0), 0)
         for k in range(2, n + 1) for r in (True, False)])
    hard = np.r_[False, trials["difficulty"].eq("hard").to_numpy()[:-1]] & ~new
    out = {"no history": np.empty((len(choice), 0)), "last trial (until now)": last}
    out |= {f"last {n} trials, one by one": np.c_[last, lags(n)] for n in (2, 3, 5, 10, 15)}
    for tau in (1, 2, 3, 5, 10, 20, 50, 100, 200, 1000):
        out[f"last + trace of choices, {tau} trials"] = np.c_[last, zoo.trace(choice, new, tau)]
    for tau in (2, 5, 10, 20):
        out[f"last + traces by outcome, {tau} trials"] = np.c_[last, zoo.trace(yes, new, tau), zoo.trace(no, new, tau)]
    out["last + fast and slow traces (2, 20)"] = np.c_[last, zoo.trace(choice, new, 2), zoo.trace(choice, new, 20)]
    for slow in (50, 100, 200):
        out[f"last + fast and slow traces (2, {slow})"] = np.c_[last, zoo.trace(choice, new, 2), zoo.trace(choice, new, slow)]
    out["last + last one by its difficulty"] = np.c_[last, yes * hard, no * hard]
    return out


def held_out(designs, model="glm", starts=1, workers=8):
    """{name: {mouse: (y, X, sessions, row)}} -> thousandths of a bit per trial, names x mice."""
    from concurrent.futures import ProcessPoolExecutor

    keys = [(name, mouse, fold) for name in designs for mouse in designs[name] for fold in range(zoo.FOLDS)]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(zoo.one_fold, [(model, m, f, designs[n][m], starts) for n, m, f in keys]))
    bits = pd.concat([d[0].assign(name=k[0]) for d, k in zip(done, keys)])
    return 1000 * bits.groupby(["name", "subject"], sort=False)["bits"].mean().unstack("subject")


def design_of(tones, history):
    """The tones (low first), the history and the bias, which must be the last one."""
    return np.c_[tones, history, np.ones(len(tones))]


def show(title, table, base):
    gain = table - base
    print(f"\n{title}\n" + gain.assign(mean=gain.mean(axis=1)).round(1).to_string(), flush=True)


if __name__ == "__main__":
    data = ingredients()
    shapes = {m: tone_shapes(d[4], d[5]) for m, d in data.items()}
    pasts = {m: histories(d[3], d[1]) for m, d in data.items()}
    first = next(iter(data))
    build = lambda shape, past: {m: (d[0], design_of(shapes[m][shape], pasts[m][past]), d[1], d[2])  # noqa: E731
                                 for m, d in data.items()}
    now = "last + fast and slow traces (2, 100)"
    by_shape = held_out({shape: build(shape, now) for shape in shapes[first]})
    base = by_shape.loc["straight low and high (until now)"]
    show("Tones (with the last trial and two traces)", by_shape, base)
    shape = "low: 4 bends, high: 4 bends"
    show(f"History (with {shape})", held_out({past: build(shape, past) for past in pasts[first]}), base)
