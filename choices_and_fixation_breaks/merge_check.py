"""
Does the merged fitter give back exactly what the four separate ones gave? (PLAN.md, section 9.)

    python merge_check.py run        # refit everything with the merged engine, overnight
    python merge_check.py compare    # compare what is already refitted with the stored tables

`model_zoo.py` used to carry one penalty, the constant RIDGE, baked into its objective, so every other model needed
its own copy of the fitting code. The penalty is now a matrix (one number per weight) that travels with the model,
and the only thing that may change is what that matrix says. Nothing else about the fit was meant to move.

So: refit the whole frozen comparison with the old penalty, and the base model with the penalty chosen on
21 December, and compare the held-out bits of every trial with the tables that are already published.

    model_all_bits.parquet       the ten models of section 7
    lapse_penalty_bits.parquet   the base model, lapse weights penalised with SD 2

The fits go to their own folder of parts, so the published ones are never touched. If anything is off by more than
TOLERANCE, the merge is reverted: see PLAN.md, section 9.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import model_zoo as zoo  # first: it sets one thread per process, before numpy
import lapse_penalty as penalty
from common import FOLDER

import numpy as np
import pandas as pd

PARTS = FOLDER / "merge_check_parts"
# Cheapest first, so that a mistake shows up in minutes instead of after the four-component models. The run stops
# after the first group if anything there does not match.
QUICK = ["glm", "lapse", "lapse_side", "lapse_history", penalty.model_name(penalty.CHOSEN), "mix2", "hmm2"]
SLOW = ["mix3", "hmm3", "mix4", "hmm4"]
WORKERS = 10  # of the 12 cores: the computer must stay usable
TOLERANCE = 1e-5  # bits per trial: 0.01 thousandths, the unit in which the models are compared


def jobs_for(names, data):
    """One job per model, mouse and fold, in the shape `model_zoo.one_fold` takes."""
    return [(name, mouse, fold, data[mouse], zoo.STARTS, PARTS / f"{name}_{mouse}_{fold}.pkl")
            for name in names for mouse in data for fold in range(zoo.FOLDS)]


def refit(names, data):
    """Fit everything that is not in the parts folder already, so that the run can be stopped and taken up again."""
    left = [job for job in jobs_for(names, data) if not job[-1].exists()]
    print(f"{time.strftime('%H:%M')} {len(left)} fits to do for {' '.join(names)}", flush=True)
    began = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, future in enumerate(as_completed([pool.submit(zoo.one_fold, job) for job in left]), 1):
            done = future.result()[1]
            print(f"{time.strftime('%H:%M')} {k}/{len(left)} {done['model']} {done['subject']} "
                  f"fold {done['fold']}: {done['seconds']:.0f}s", flush=True)
    print(f"{time.strftime('%H:%M')} done in {(time.time() - began) / 60:.0f} min", flush=True)


def refitted(names):
    """The held-out bits of every trial of the refits that are on disk: model, subject, row, bits."""
    parts = [job[-1] for job in jobs_for(names, {m: None for m in sorted(zoo.MAIN)})]
    found = [pd.read_pickle(p)[0] for p in parts if p.exists()]
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["model", "subject", "row", "bits"])


def published():
    """The same, from the tables that the rest of the project uses."""
    old = pd.read_parquet(FOLDER / "model_all_bits.parquet")[["model", "subject", "row", "bits"]]
    base = pd.read_parquet(penalty.BITS).assign(model=penalty.model_name(penalty.CHOSEN))
    return pd.concat([old, base[["model", "subject", "row", "bits"]]], ignore_index=True)


def compare(names=None):
    """
    Largest difference in bits per trial, per model and mouse. True if everything that was refitted matches.

    Compared trial by trial, not as a mean: two fits that differ in opposite directions on different trials would
    average away, and we want to know that the fit itself is the same one.
    """
    new = refitted(names or QUICK + SLOW)
    if new.empty:
        print("nothing refitted yet")
        return False
    keys = ["model", "subject", "row"]
    both = new.merge(published(), on=keys, suffixes=("_new", "_old"), how="left")
    missing = both["bits_old"].isna().sum()
    both["gap"] = (both["bits_new"] - both["bits_old"]).abs()
    table = both.groupby(["model", "subject"])["gap"].max().unstack("subject")
    print(f"{len(new)} trials refitted, {missing} of them not in the published tables")
    print("\nLargest difference in bits per trial (x 1000)")
    print((1000 * table).round(4).to_string())
    worst = both.groupby("model")["gap"].max()
    print("\nWorst per model (x 1000):", (1000 * worst).round(4).to_dict())
    ok = bool(worst.max() <= TOLERANCE) and missing == 0
    print(f"\n{'MATCHES' if ok else 'DOES NOT MATCH'}: worst {1000 * worst.max():.4f} thousandths, "
          f"tolerance {1000 * TOLERANCE:.2f}")
    return ok


def run():
    PARTS.mkdir(exist_ok=True)
    data = zoo.mice_data("all")
    refit(QUICK, data)
    if not compare(QUICK):
        raise SystemExit("the quick models do not match: stopping before the slow ones")
    refit(SLOW, data)
    compare()


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
