# Choices and fixation breaks

Why do the mice choose what they choose, and why do they break fixation? 2AFC with a cloud of tones and a hold in
the centre port. **`PLAN.md` is the notebook of the project**: the questions, what was fixed before looking, and
every result with its date. This file says only where things are and how to run them.

## How to run anything here

Use the **`glmhmm_claude`** environment; it is the only one that both fits the models and opens the notebooks:

```
/home/hmv/anaconda3/envs/glmhmm_claude/bin/python <script>.py
/home/hmv/anaconda3/envs/glmhmm_claude/bin/marimo edit <notebook>.py
```

The data are not in the repo. They are built once by `fixation_breaks_dataset.ipynb` into the folder that
`common.FOLDER` points at (sessions from 25 July 2026 on, when the sound bug was fixed), and every script reads
them from there and writes its results back there. Figures go to `exports/`.

## Where things are

**The shared code**

| File | What it is |
|---|---|
| `common.py` | Loading a cohort, the cohorts themselves, the tone counts, the MK-801 preparations, the colours. Everything imports it, and it sets one thread per process before numpy, so it must be imported first. |
| `fixation_breaks_dataset.ipynb` | Builds the dataset. Run once. |

**The models of the choices** (the current route; `model_zoo.py` is the engine)

| File | What it is |
|---|---|
| `model_zoo.py` | Every model of the choices — GLM, lapses, mixtures, HMMs — fitted by the same code and scored the same way on held-out sessions. The penalty on the weights is a matrix carried by the name of the model (`lapse_history@2`: the base model). Also the main dataset and which mice are for development and which for confirmation. |
| `model_compare.py` | Reads a run of `model_zoo.py` and prints the comparisons fixed in `PLAN.md` section 7. |
| `model_checks.py` | Checks `model_zoo.py` against known answers, and against `glmhmmt`. **Run it after every change to `model_zoo.py`.** |
| `choice_regressors.py` | Which regressors every model gets (chosen on the development mice only). |
| `lapse_penalty.py` | The penalty on the lapse weights, and how its size was chosen (SD 2). It fits through `model_zoo.fit`, so there is one fitter. **It also fits the base model**: `lapse_penalty.py bits` writes the held-out bits of every trial, and `base_model()` gives the weights, which the scripts below read. |
| `drug_model.py` | MK-801 and saline in one model per mouse, with the simulations that say what size of effect the data can find. |
| `history_start.py` | The model of Gupta et al. 2024 (history sets the start of an accumulator), in our folds. |
| `merge_check.py` | Refits the whole frozen comparison with the merged fitter and compares it trial by trial with the published tables (`PLAN.md`, section 9). |
| `choice_models.py` | The first, simple GLM comparison, per cohort. Older and much smaller than `model_zoo.py`; kept because `PLAN.md` cites it. |

**Figures that stand on their own** (each writes one file into `exports/`)

| File | What it draws |
|---|---|
| `accuracy_over_time.py` | Accuracy through the training of each cohort. |
| `history_psychometric.py` | The psychometric curve by what happened in the last trial, and what each model misses (base model from `lapse_penalty.py`). |
| `kernels_short_hold.py` | Temporal kernels of the mice that hold 0.1 s. |
| `lapses_and_bouts.py` | Whether lapses gather before a working bout ends (reads the base model from `lapse_penalty.py`). |

**The notebooks** (marimo; each runs for any cohort of `common.COHORTS`)

| File | What it is |
|---|---|
| `choices.py` | Kernels, history, the high tones. The frequency-by-time maps come three ways: every trial on the start of the sound, every trial on the moment of leaving, and the trials without a break. Its model-comparison section is older than `model_zoo.py`. |
| `bouts.py` | Working bouts, pauses, and the course of a session. |
| `breaks.py` | The fixation breaks, leaving early, changes of mind. |
| `drugs.py` | MK-801 against saline: speed, bouts, kernels, and the three preparations apart. |
| `states.py` | The GLM-HMM story. Its three-state result did not survive a change of seed, and its MK-801 section is replaced by `drug_model.py`; a rewrite is in `PLAN.md`. |

**`superseded/`** — the earlier route through the lab's `glmhmmt` package: `glmhmm_fits.py`, `glmhmm_gain.py`,
`glmhmm_stability.py`. The model comparison is now `model_zoo.py`. These are kept because `PLAN.md` cites their
recovery and stability checks, and because they hold the only GLM-HMM-T here (an input on the transitions).
**Do not start anything new from them.** They run from where they are.

## The HTML in `exports/`

`exports/<notebook>_GAD2.html` is a rendered copy of a notebook, so it can be read without the environment.
**It goes stale silently: after changing a notebook, export it again** in the same commit.

```
/home/hmv/anaconda3/envs/glmhmm_claude/bin/marimo export html states.py -o exports/states_GAD2.html -- --cohort COT_cannula_GAD2_data
```

## Where the project stands (21 December 2026)

- **The base model of the choices is GLM + `lapse_history`**: the tones as `log(1 + low)` and `log(1 + high)`, the
  last choice by whether it was rewarded, a fast and a slow trace of the choices, a bias — plus a second component
  used on a few per cent of trials that ignores the tones and goes by the last choice and a side. Its weights carry
  a penalty of SD 2 (`lapse_penalty.py`).
- **Hidden states are not needed across the cohort.** An HMM of 2 ties with the history lapse and costs 5 more
  numbers. It is still ahead in NUO057, NUO058, NUO060, ACV029 and ACV031, which is open.
- **MK-801 does not change the decision** in the 7 good GAD2 mice, with a 25% drop in the sound weight and a
  doubled lapse rate both excluded. It does make the mice faster.
- Everything else, including what is still open, is in `PLAN.md`.
