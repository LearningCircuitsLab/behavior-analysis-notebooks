# Why do the mice choose what they choose, and why do they break fixation?

Working plan, started 2026-12-11. Everything of this project is in this folder (`choices_and_fixation_breaks/`):

- `fixation_breaks_dataset.ipynb`: the data (only sessions from 25 July 2026, when the sound bug was fixed), saved in `~/asta_test/fixation_breaks_post_fix/`.
- `choices.py` (marimo): kernels, history, the simplest good model of the choices, and the high tones (merged from `choices_and_fixation_breaks.ipynb` and `high_tones.ipynb`, 14 December).
- `bouts.py` (marimo): working bouts, pauses and sessions, through the bout and the session, the alternation (section 7.1).
- `drugs.py` (marimo): MK-801 against saline in the GAD2 mice (section 3).
- `breaks.py` (marimo): the fixation breaks, leaving early and the changes of mind (merged from the breaks sections of `choices_and_fixation_breaks.ipynb` and `changes_of_mind.ipynb`).
- Both run for any cohort of `COHORTS`: choose it in the notebook (`marimo edit choices.py`), or `marimo export html choices.py -o out.html -- --cohort PROJECT`. `exports/` has the HTML of the GAD2 cohort, with the figures.
- `choice_models.py`: which simple GLM explains the choices (run it as a script).
- `common.py`: the code shared by the notebooks (`COHORTS`, loading a cohort, fits). To add a cohort, add it there.
- `screenshots/`: how the new plots look in the reports and the explorer.

**Environment: use `glmhmm_claude` for everything here** (`/home/hmv/anaconda3/envs/glmhmm_claude/bin/python`, made on 15 December as a clone of `glmhmm`). It is the only one that both runs the fits and opens the notebooks:

- `glmhmm` holds `glmhmmt` but pins marimo to 0.23.0 (`nmdar-paper` requires it), so opening a notebook in it downgrades the file; `dev` has a newer marimo but not `glmhmmt` and not `tabulate`.
- `glmhmm_claude` has `glmhmmt` (from `~/Github/glmhmmt`), marimo 0.26.1 and `tabulate`. `nmdar-paper` is left unsatisfied there on purpose: run that one in `glmhmm`.
- In VS Code, point the Python interpreter at `~/anaconda3/envs/glmhmm_claude/bin/python`. `marimo edit states.py` and `marimo export html states.py -o out.html` both work from it.
- marimo rewrites a notebook it opens (the script header and `__generated_with`), so a notebook opened in a different marimo shows up as a diff. Keep to one environment.

Update the status of each step as we go.

## Where we are

Dataset: 1.4 million trials, 21 mice, with every tone of every trial.

Results so far, in the 9 GAD2 mice (now in `choices.py` and `breaks.py`; 11 December 2026):

- **8 of 9 mice only use the low tones** ("many low tones: right, few: left"). High tones have no weight, except in NUO058. Same in two boxes. Use low and high tones separately in every model.
- **The kernel follows the moment of leaving.** The weight is highest 70-80 ms before they leave. The first tones also count.
- **Time and frequency are enough.** A weight for each of the 300 combinations does not predict better.
- **Louder:** a louder tone weighs more; in louder trials they go more to the right (the low side), break more, and are a bit more accurate.
- **History:** almost only the last rewarded choice. The second one back adds a little. Choices without reward: no common effect, and the older ones show a side preference.
- **Breaks:** low tones make them leave, and the last rewarded side changes it. The expectation only acts in the first attempt; the strength of the evidence acts in all of them.
- **A break looks like a decision:** the final choice depends more on the tones heard before the break than on the new ones.

- **High tones: settled** (14 December): the age and genetic background of the GAD2 mice; the younger mice use both octaves. The speakers will be calibrated soon; no more work on it here.
- **Leaving early:** a clear beginning of the sound makes them leave sooner (mostly in easy trials); within the hard trials only a small inverted V (5 to 15 ms longer when ambiguous) in the three cohorts.
- **Changes of mind:** after half of the breaks they poke a side port, following the tones heard before the break. 6 to 20% of those pokes are followed by the other choice, three quarters of them fixing a wrong poke; about the same after the first break or a later one. They change when the poke went against the tones heard before the break and the new tones also point the other way, after more time away, and less when the last reward was on the poked side. Changes to the wrong side come with long final holds (hesitation). The same in the three cohorts.

How the sound is made: a 30 ms tone starts every 20 ms, 25 positions. `ambiguous_beginning_time` is in the settings since 2025-05-05 but was never passed to `cloud_of_tones_matrices`: no mouse ever heard an ambiguous beginning. Fixed on 14 December (auditory-task-python 78ce494, `hmv_claude`, not deployed yet); recorded in lecilab `data_format_changes` (section 5, `AMBIGUOUS_BEGINNING_SINCE`: set it when the fix is deployed).

## 1. Fixation breaks (first analysis)

Mice: 9 from COT_cannula_GAD2 (0.3 s hold, trained). Confirm in NUO066-070 and in the sessions of COT_unilateral_sound with a 0.3 s hold.

- [x] Model the moment of the break, every 20 ms, first version: time in the hold, last outcome, tones so far, and whether they match the last choice. The match improves the prediction of new sessions in 8 of 9 mice.
- [x] More trials back, all the attempts, loudness, each frequency. The 60 ms delay is fine (checked by the user). Only breaks after 200 ms (decided 11 December).
- [ ] Add the time in the session. Then repeat in NUO066-070 (not run yet, to keep it a fair test).
- [x] Do they hear the high tones? Settled: see "Why the high tones are ignored" below.
- [x] Changes of mind after a break, in every cohort (`breaks.py`).
- [x] Changes of mind by break number, the mismatch between the evidence before the break and the new evidence, and the changes to the wrong side (`breaks.py`, 14 December).
- Changes of mind, to test next:
  - [ ] Do they learn from the unrewarded side poke? In the next trial, does a change of mind (or a poke without reward) change the weight of the last choice?
  - [ ] Do the drugs (MK-801, muscimol) change how often they change their mind, or its rules (the weights of the evidence before and after the break)?
  - [ ] In the GLM-HMM: are changes of mind more common in some states?
- [ ] Leaving early: separate confidence from loudness, with the evidence of the high tones only, in NUO058 and the frequency project.
- [x] Is a break a decision already made? First answer: it looks like it.
- [ ] Are they more accurate after a break because they were sure, or because they hear the sound again? Compare trials with the same total sound heard. Each attempt plays the same sound from the start.
- [ ] Sort out the 150-200 ms breaks, which go the other way (fewer when the side repeats).
- [ ] Asta: ask `analyze-data` the main question without giving the answer.
- [x] Asta AutoDiscovery on GAD2 (25 July on), run `751e7d0e-0d60-4753-8045-ffdf5bd0bd87`, 50 experiments, 15 December (2 h). Files, metadata and `results.json` in `~/asta_test/autodiscovery_gad2/`. It was given the task description and no answers.
  - **It found on its own, matching us:** the temporal kernel peaks **late in the hold** (0.056 at 50-150 ms to 0.091 at 230 ms) and decays to ~0 during the run to the port (position 21: 0.007) - the same shape as our kernel, and an independent confirmation of the late-tone correction; the **side poke after a break follows the tones heard** before leaving (AUC 0.91); **pauses follow errors** (+2.4 s on the trial after an error) while the reaction time does not slow; through the session the **sound weight goes up** and perseveration does not; **longer gaps between trials give more breaks** (49.8% to 55.5%), as we see at the start of a bout; breaks are **more** likely when the evidence is clear, not when it is ambiguous.
  - **New to us, worth following:** perseveration **decays with the time between trials** (OR 0.90 per log second, 8 of 9 mice); within the low band the **boundary frequency 9.22 kHz carries twice the weight of 5.0 kHz**, and the high band is flat (for the frequency kernel); after a break, a side poke **congruent** with the previous rewarded side gives 93% perseveration against 10% when incongruent.
  - **Our open question, measured but not settled:** trials with breaks are more accurate (hard 64.8% to 72.3%), and it did not separate "heard the sound again" from "was sure" either.
  - **Its frequency kernel looks like it contradicts us, and does not** (checked 15 December, after the user asked). Its experiment 46 regresses the choice on the 12 raw frequency counts with subject fixed effects and **no control for the condition**, and finds the high tones as strong as the low ones. But the low and the high counts are anticorrelated by the design (r = -0.76 overall, 0.00 within mouse x difficulty x correct side), so both simply carry the category. Adding `difficulty x correct_side` to **its own model** moves the high tones from as strong as the low ones (0.047 against 0.047 per tone, ratio 1.00) to nothing (0.006 against 0.075, ratio 0.08), which is our kernel. Its y axis is also per **standard deviation** of each count (it z-scores them), not per tone, which is where the 0.2 comes from; per tone its own numbers are 0.03 to 0.07.
  - The method is not killing the high tones: the same residual kernel gives a high/low ratio of **0.44 in the frequency project and 0.40 in the unilateral mice**, against 0.08 in GAD2. It finds high tones where they are used.
  - Verdict as a tool test: the analyses are sound and well powered, it reproduced our main results without being told them, and the hypotheses it rejects are mostly its own strawmen. It does not design the control that settles a confound.

## Why the high tones are ignored: settled 14 December

The user's conclusion: it is the age and background of the mice (younger mice use both bands). The speakers will be calibrated soon, so the 1 kHz calibration is left aside. Kept below for the record.

Three explanations: (A) the high tones are much quieter at the mouse than we think, (B) the mice hear them badly, (C) they hear them but use another strategy.

Known (14 December): every tone, 5 to 40 kHz, gets its gain from the **1 kHz calibration**. The calibration files only have that sound (the `low_cloud_50` / `high_cloud_50` sounds exist in the task code but were never measured), and both speakers have the same values. Sample rate 96 kHz, so 40 kHz can be played.

1. **Measure (needs the user, in the boxes):** the real level of each of the 12 frequencies at the center port, with a microphone that reaches 40 kHz (a normal sound meter stops near 20 kHz). This alone can answer A.
2. **In the data we have (no new experiments):**
   - Weight of each high frequency, in every mouse and project. A fall from 22 to 40 kHz points to A or B; flat zero points to C.
   - High tones x loudness of the trial: if they are near the threshold, they should count more in loud trials.
   - Do the high tones change something else: reaction time, breaks, the time of leaving? Then they are heard.
   - Over training (NUO066-070, iDisco mice): were the high tones used early and dropped later (C), or never used? Age: do the weights fall over months? (C57BL/6 mice lose high-frequency hearing with age.)
3. **Task changes (mice are training now):** a few probe trials with only high tones and no low ones, or only low ones; the calibration of the cloud sounds per octave.
4. If needed: hearing tests (ABR) in a few mice.

Done 14 December (`choices.py`, section 9):
- The frequency project mice (young, village02) use both octaves up to 40 kHz; the unilateral mice (village06) use high tones up to ~31 kHz, less at 35-40 kHz. So high tones can be heard and used.
- In the GAD2 mice the high tones change nothing: not the choice, the breaks, the reaction time or the time they stay, and not even in the louder trials.
- GAD2 mice learned the tones mostly after the sound fix (weights small before, the low ones grow from July to October); the high ones never come in, except in NUO058.
- Fits better with "too quiet / not heard" than with "a strategy". Age (Cdh23 ahl) is a candidate.
- ~~Next: dates of birth and background; measure the 12 frequencies.~~ Not needed (user, 14 December).

## 2. Choices (the basis for everything after)

Step by step, each model must predict held-out sessions better than the one before, in each mouse.

- [x] **The simplest good GLM** (`choices.py` section 8 and `choice_models.py`, 14 December, three cohorts, held-out sessions): a bias, the sound, and the **last rewarded choice**.
  - History is worth the most after the sound (GAD2: +50 thousandths of a bit per trial). The last rewarded choice gives almost all of it; the last unrewarded choice adds 0.5, a slow trace 1 to 2. "Previous choice" without splitting by reward is worse (GAD2: -7), so keep the reward split, but the unrewarded column itself can go.
  - Sound: low and high counts (2 weights) are almost as good as anything else; 3 time windows (0-100, 100-200, 200-500 ms) add 0 to 4; 50 time weights add nothing on new sessions.
  - Better still: the side x difficulty of the trial (6 columns, the psychometric curve) plus the low and high tones as fluctuations around it (GAD2 +10 over the raw counts, frequency project +12).
  - Tones after leaving the center: the kernel lined up with the moment of leaving peaks about 100 ms before leaving, is about a fifth of the peak in the first 80 ms after leaving, and near 0 after 100 ms. A small tail, not "as much as before" (that first claim came from summing all the positions with one weight). The sound keeps playing on the way to the port, so it is possible, but the user rarely sees them change direction: check it.
- [ ] **Do they use the sound on the way to the port? Trials, then videos.**
  1. Check the tail is real: the same kernel with the leaving time measured from the video, and in trials where the mouse leaves fast (no time to hear more) vs slow.
  2. Score each trial by how much the late tones could have mattered: the log odds from the tones after leaving (kernel weights x tones), and whether they point against the tones before leaving. "Conflict" trials: the late tones point to the other side.
  3. In conflict trials, split by the choice: followed the late tones or the early ones. With the model, each trial gets the probability that its choice was set by the late tones (likelihood with and without them).
  4. Compare their video trajectories (DeepLabCut, tracking-analysis): path curvature, a turn in the middle of the run, speed, time to the port. If the late tones are used, trials that followed them should show more mid-run turns than those that followed the early tones.
- [ ] GLM, to add: loudness, break in this trial; and the same with the GLM-HMM (section 7).
- [x] Temporal, frequency and loudness kernels, the 300 combinations, and the kernel by leaving time.
- [ ] GLM-HMM: are there engaged, biased and disengaged states? Do the breaks change with the state? See section 7 for the full plan.
  - Use the lab's package `glmhmmt` (`~/Github/glmhmmt`): `fit_glmhmm(y, X, session_ids, U=..., num_states=..., cv_folds=...)`. It takes arrays and leaves out whole sessions. With `U` (the GLM-HMM-T) we can ask what moves a mouse from one state to another: last reward, a break, the drug.
  - It needs its own environment (numpy 2, jax), not `dev`. Use the `glmhmm` environment: since 11 December it has the version of `~/Github/glmhmmt` (0.4.2), and it recovers simulated states.
- [ ] Simulate each model and recover its parameters before interpreting it.

## 3. MK-801 and muscimol

- MK-801: 9 GAD2 mice, 6 to 12 sessions each, with a similar number of saline sessions.
- Muscimol: 3 mice (ACV023, 029, 031), 13 to 15 sessions each, in the tail of the striatum and/or the superior colliculus, with saline. Few mice: describe each one.
- Optogenetics: in `postdoc_data`, a different version of the task.

- [x] Predictions, written 15 December **before** looking at the MK-801 sessions (agreed with the user; nobody has looked at them in this project). MK-801 against saline, per mouse:
  1. **Working bouts get shorter** (fewer trials per bout), so fewer trials per session. This is the user's earlier result in freely moving mice.
  2. **Accuracy within bouts does not change.**
  3. The weight of the sound and its timing (the kernel) do not change, within bouts.
  4. The effect of the last reward does not change.
  5. Fixation breaks: no direction predicted (we will report what we find as exploratory).
  - Saline sessions are also flagged `problem_drug` (the note mentions an injection), so all the analyses before this one use only sessions without injection.
- [x] 15 December, `drugs.py` (9 mice, 93 MK-801 and 102 saline sessions, paired Wilcoxon over the mice). **MK-801 at this dose does not touch the decision and speeds the mouse up:**
  - Unchanged: accuracy (80.9 to 81.2%, every difficulty), the weight of the sound (0.055 to 0.051) and its timing (kernel centre 239 against 240 ms), the effect of the last reward (0.65 to 0.61), the held-out prediction (400 to 393). **Predictions 2, 3 and 4 hold.**
  - Changed: **shorter sessions in all 9 mice** (51.5 to 49.3 min, p = 0.004), **faster reaction times in all 9** (0.297 to 0.272 s, p = 0.004), shorter time between trials (5.41 to 5.19 s, p = 0.039), more breaks per trial (1.53 to 1.71, p = 0.055) and more side pokes after a break (59 to 63%, p = 0.020).
  - **Prediction 1 does not hold as written:** bouts within a session are not shorter (mean 85 to 106 trials, 7 of 9 up) and trials per session do not fall (388 to 399). The mouse leaves the box earlier instead. Note that the maximum duration censors the session length (45 to 39% of sessions reach it).
- [x] 15 December, **the three preparations one at a time** (`drugs.py` section 9). The user said that three MK-801 preparations were used and that the notes do not record which: mix1 (0.01 mg/ml, Alexis, 18-31 July, 9 sessions here), mix2 (0.01 mg/ml, Nuo, 18 August - 2 September, 39) and mix3 (**0.02 mg/ml**, Nuo, from 3 September, 45). They are in `common.MK_MIXES`, by date. Each is compared with the saline of the same weeks. **This changes the result above:**
  - **Survives, and is the effect:** the mice get **faster**. Reaction time falls in every mouse of both testable windows (mix2 0.295 to 0.270 s, 8 of 8, p = 0.008; mix3 0.301 to 0.273 s, 9 of 9, p = 0.004), and the time between trials with it (p = 0.078 and 0.027).
  - **Does not survive: the shorter session.** mix2 51.1 to 45.0 min (p = 0.109), mix3 52.7 to 53.0 (p = 0.910). Taking away the ceiling (the sessions that did not reach the maximum) both shorten by about 2 min and neither is significant (p = 0.195 and 0.312). The pooled p = 0.004 came from pooling windows with different saline baselines and different rates of reaching the cap (mix2 38 to 11%, mix3 55 to 60%). Same for the breaks per trial (pooled p = 0.055; neither window on its own).
  - **Only at the double dose:** the weight of a low tone falls in 7 of 9 mice, 0.0624 to 0.0547 (-12%, p = 0.027), while mix2 does not move (p = 1.000). Hold it loosely: accuracy does not follow (81.5 to 81.4%), the held-out prediction does not either (415 to 400, p = 1.000), it is one test among about thirty uncorrected, and mix3 differs from mix2 in weeks and bottle as well as dose.
  - **mix1 is not tested** (1 or 2 sessions per mouse, saline in 3 of 9 mice).
  - **Lesson for the rest of the project:** the injection sessions must never be pooled across these windows again, and the saline of the same weeks is the only fair baseline.
- [x] 15 December, **the `no injection` sessions** (`drugs.py` section 10). The user asked whether the manual sessions of the July window are saline sessions whose note was forgotten. **They are not:** every manual session carries a note, and there is a third labelled category, `no injection` (71 sessions), besides saline (102) and mk801 (93). `problem_drug` marks exactly the 195 injected sessions. Only 3 manual sessions have no note at all and they hold 1, 3 and 6 trials (started and abandoned). mix1 is thin because of the **schedule**: on 25 July seven mice got MK-801 and the next day those same seven were run with **no injection** instead of saline.
  - Using `no injection` as the baseline, **mix1 becomes testable with 8 mice** and agrees: reaction time 0.269 to 0.238 s, 8 of 8, p = 0.008. With mix2 (8 of 8, p = 0.008) and mix3 (9 of 9, p = 0.004) that is **25 of 25 mouse-windows in the same direction**, three preparations, two doses. Nothing else is consistent against this baseline (the session does not shorten in any window: p = 0.31, 0.64, 0.43).
  - **The injection itself does almost nothing:** saline against no injection is flat everywhere except session length in mix2 (p = 0.039), the measure already known to be unstable. Saline is a fair baseline.
  - **Caveat:** a `no injection` day is almost always the day after an MK-801 day, so it is a conservative baseline (any carry-over works against finding a difference), not a clean untreated one.
- [x] **MK-801 with the base model, saline and drug fitted together (21 December; `drug_model.py`).** The earlier MK-801 numbers above come from the straight-line tone regressors and from measures fitted per drug; this redoes the decision part with GLM + `lapse_history` and the penalty of SD 2. One model per mouse over all its injection trials, with **five numbers that are 0 if the drug does nothing**: added to the weight of the low tones, of the high tones, of the last rewarded choice and to the bias, and added to logit(lapse rate). The lapse weights are shared between drugs (too few lapse trials to fit them twice).
  - **The two preparations share one baseline.** The mice were injected on alternate days (user, 21 December), so saline and MK-801 come from the same weeks and slow changes cannot cause a difference. mix1 is left out (1 to 2 sessions per mouse); the dose is checked afterwards by fitting mix2 and mix3 apart.
  - **NUO059 and NUO062 are left out** (user, 21 December): they are out of the main dataset for the same reason (one still learning, one getting worse), and on these sessions their fitted lapse rate is 31% and 24% against 1 to 7% elsewhere, so what the model would call a lapse is mostly poor performance. **7 mice, 3,014 to 4,697 MK-801 trials each.**
  - **Rules fixed before looking at the real drug numbers.** The test of each number is its **mean over the 7 mice against the simulated null** (the same mice and trials, with no drug effect put in, 200 repetitions): two-sided, **p < 0.01**. With 7 mice a Wilcoxon cannot reach 0.01 (its smallest possible value is 0.016), and the null distribution also absorbs any bias of the fit itself. The per-mouse directions and a Wilcoxon are reported next to it, as a description.
  - **What it can find is measured first on simulated mice** (`drug_model.py power`): each mouse's saline parameters, a known effect put in (the lapse rate x 1.5 and x 2, the sound weight -12% and -25%, the last rewarded choice +0.3, the bias +0.3), and the same test run 40 times. An effect that the simulation finds in fewer than 8 of 10 runs is one this data cannot test, and a null result for it will be reported as "not testable", not as "no effect". The false positives of the five numbers must come out near 0.01.
  - [x] **What the data can find** (3,080 fits; the table in `exports/drug_model.png`). Testable: the sound weight **-25%** (found in 100% of the runs), **-12%** (80%), the last rewarded choice **+0.3** (100%), the **lapse rate doubled** (82%). **Not testable:** the lapse rate x 1.5 (0%) and a bias of +0.3 (5%, it is confounded with the lapse). False positives come out at the floor of the test (1 of 201) in all five numbers. The fitted lapse-rate number is a little low (0.61 for a true 0.75), so a lapse effect would be slightly underestimated.
  - [x] **Result: no effect of MK-801 on the decision.** Nothing reaches p < 0.01: low tones -0.106 (p = 0.16, 3 of 7 up), high tones -0.109 (p = 0.055, 2 of 7), last rewarded choice -0.059 (p = 0.10), bias +0.61 (p = 0.08), lapse rate +0.05 (p = 0.75). With the base model and 7 mice, **a 25% drop in the sound weight and a doubling of the lapse rate are both excluded**; a 12% drop is excluded with 80% power, a 1.5x lapse rate is not.
    - **The -12% low-tone drop of the double dose (15 December, straight-line tones) is not confirmed.** Here the low-tone number is **-0.106**, that is a sound weight slightly *stronger* with the drug, and in mix3 alone (the double dose) it is +0.031, about 1% of the weight. The two preparations disagree on the bias (mix2 +0.97, mix3 -0.19), which is the number the simulations say we cannot measure, so the split is not informative.
    - The high-tone number is the closest to the threshold (p = 0.055) and is negative in 5 of 7 mice. That would be a *stronger* use of the high tones on the drug. One number out of five at p = 0.055 is what noise gives; worth a look if more sessions arrive, not a result.
    - This does not touch the earlier **speed** result: MK-801 makes the mice faster in 25 of 25 mouse-windows. The claim is only that the decision itself (sound, history, lapses) does not move.
- [ ] Repeat the double-dose sound-weight drop, the only new candidate effect, when there are more mix3 sessions.
- [ ] Muscimol against saline (3 mice, tail of striatum and superior colliculus), the same way. Its 18 notes encode site and volume, so the first word of the note is not enough there.

- [x] 15 December, **GLM-HMM** (`glmhmm_fits.py`, `states.py`; the lab's `glmhmmt`, 9 GAD2 mice, 5-fold cross-validation over whole sessions).
  - **Recovery passes:** simulated weights come back within 0.03, state agreement 0.94 (2 states) and 0.89 (3).
  - **Three states.** Held-out gain over one state: 0.0115 bits/trial with 2, 0.0167 with 3, 0.0182 with 4. Every mouse gains from 2 to 3 (+0.0052 mean); 3 to 4 adds almost nothing (+0.0015, negative in 2 mice). Small next to the choice GLM itself (~0.4 bits/trial), so the states are a real but modest addition.
  - **What they are:** an **engaged** state (70% of trials, runs of ~10-26 trials) with 2 to 4 times the sound weight of the pooled GLM; a **disengaged** state (26%, runs of 4-10) with almost no sound weight and a strong last-rewarded-choice weight; and a small third state (4%, runs of 1-4) whose fitted bias is -4 to -11.5 in all 9 mice. **Do not call that third one a "stuck" state** (corrected 15 December): its trials sit in runs of 3.03 identical choices, the same as choosing independently (engaged 3.65, disengaged 5.28), so it does not hold the mouse on one side, and the model is only 0.479 sure of its labels against ~0.70 for the other two.
  - **The 3-state solution is not stable across seeds** (checked 15 December, `seeds.py` in the scratchpad; 3 mice, 3 seeds, the same 3 restarts as the fits). Seed 0 finds the solution above; seeds 1 and 2 land on a different optimum with **no** large-bias state at all (instead a 1% state with a last-rewarded weight of 2.1 to 2.8), in all 3 mice. Seed 0 is the better optimum in all 3 (log-likelihood per trial -0.3595 against -0.3610, -0.3512 against -0.3542, -0.3243 against -0.3273), so the fits in `states.py` are the good one, **but the spread between optima (0.0015 to 0.003 nats/trial) is the same size as the whole held-out gain of the third state (0.0052 bits = 0.0036 nats)**. 3 restarts is too few. Rerunning with 15 to decide whether the large-bias state survives; until then treat the third state as not established.
  - **The user's alternation idea is confirmed.** Repeat minus alternate accuracy is +10.7 points in the engaged state and **+30.6 in the disengaged one**, in all 9 mice; in the disengaged state alternate trials are at 52%, chance. Within a session the running share of that state tracks the dips of the alternate accuracy, r = **-0.49** (shuffled +0.01), negative in 89% of 854 sessions.
  - **Checked for circularity:** the state is read off the choices, and repeating on an alternate trial IS the error, so part of that is built in. Measuring the state only on the **repeat** trials (where it means being *correct*) still gives r = **-0.44** against +0.01 shuffled, negative in 84% of sessions and in **9 of 9 mice** (p = 0.0039). The wave is real.
  - **This also settles why `bouts.py` found no period:** the switching is aperiodic (runs of a few to tens of trials), so the swings are genuine but have no fixed period, exactly as the autocorrelation said.
  - **No antibias and no correction trials in this data** (asked 15 December, `states.py` section 5): over 499,295 trials the correct side repeats on 0.4994 of them, and that does not change after a correct trial (0.4995) or an error (0.4990), nor with the side the mouse last chose (0.4987 left, 0.5002 right); runs of one side average 1.99 trials and 6.1% are longer than 4, against 2.00 and 6.25% for a fair coin. The side is drawn independently of the behaviour, so the 10 to 24 point repeat-minus-alternate gap in every mouse is the mouse's own stay bias, not the task reacting to it.
  - **`same_side_as_previous` is about the correct side, not the choice** (it compares `correct_side` with `previous_correct_side`). "Repeating helps" therefore means the mouse is more often right when the rewarded side stays put, which is what holding the last choice must look like.
  - **The states are numbered by sound weight, not by size**, which makes the table confusing: with 3 states, state 1 is the *smallest* (3.8%).
- [x] 15 December, **GLM-HMM-T with MK-801 on the transitions**, the two doses as separate inputs (`glmhmm_fits.py drugs`, `states.py` section 6). **MK-801 does not push the mice into the disengaged state.** Occupancy of the sound-using state, saline to MK-801: 62.7 to 67.1% over all the sessions (5 of 9 mice up, p = 0.57), 62.9 to 65.3 in mix2 (p = 0.74) and 65.5 to 72.7 in mix3, the double dose (6 of 9, p = 0.30). The per-mouse changes are large and in both directions (12 to 7, 32 to 60, 93 to 79), so this is "no evidence of a shift" with 9 mice, not proof that there is none.
  - **Fitted with 2 states, not 3.** On the injection sessions alone (~9000 trials a mouse) the 3-state fit is over-parameterised: 8 of the 9 mice end with a state below 3% occupancy carrying absurd weights (one at 0.0% with a low-tone weight of +1.7), and the suggestive shift it gave (p = 0.074) does not survive the well-determined 2-state fit (minimum occupancy 7 to 40%). Trust the 2-state numbers.
  - Together with `drugs.py`: MK-801 at these doses changes **neither the decision nor the states**, only the speed.

## 4. Learning

- NUO066-070: whole training from August 2026, all after the fix.
- dual2AFC_iDisco: 12 mice from the first day; NUO078-083 started with light and NUO084-089 with sound.
- Older cohorts: their sound trials have the bug.

- [ ] Weights that change over trials (PsyTrack) and the kernel by training phase.
- [ ] What comes first: using the sound, using the last reward, or breaking fixation?

## 5. Changes in the task (mice are training now)

**Remind the user after looking better at the data** (asked 11 December). Then read `auditory-task-python` and the village code, and suggest what to change and how.

| Change | Question | Effort |
|---|---|---|
| Use the ambiguous beginning: **committed 14 December (`hmv_claude`), not deployed yet**. Record the date it starts in lecilab, and leave out the first 2 positions in the kernels from then on | Do they wait for informative tones? | Done |
| Trials with only high tones or only low tones, or with balanced loudness | Do they hear the high tones, or ignore them? | Small |
| Vary the hold between trials, or between sessions | Does the peak of the kernel move with the moment they may leave? | Small |
| Blocks where the side repeats or alternates more often | Do breaks follow an expectation that we control? | Medium. The anti-bias must be off |
| Trials where the evidence changes halfway | When is the choice made? Can it still change? | Medium |
| A few trials with the sound only early or only late | Direct test of the kernel | Medium |
| Blocks with more reward in one port | Automatic against goal-directed choices, and how it fluctuates in a session (section 7) | Medium |
| Stop the sound when the mouse leaves the center | Today the tones after leaving may still count | Check first what the task does |

## 6. Into the reports

Asked 11 December: choose the most informative plots, and add them to lecilab. One mouse in its report, the cohort in the overview.

- [x] 14 December (committed): **choices by number of low and high tones** (the user's favourite), with all the hard trials of a mouse.
  - lecilab: `metrics.sound.tone_counts`, `metrics.sound.choices_by_tone_counts`, `plots.choices_by_tone_counts_plot`; a panel in the training history (`figures.panels.choices_by_tones`); `reports.overview.tone_choices_figure` (a plot per mouse); `models.kernels` (`frequency_kernel`, `temporal_kernel`); gallery, tutorial, docs, tests.
  - village-report-generator: a cell in the overview of the template.
  - behavior-data-visualizer: `figures.tones_figure`, next to the psychometric curve (all the hard trials until the chosen day).
- [ ] Other candidates: frequency kernel, weight of the last rewarded choice, breaks in the first attempt, kernel by leaving time, changes of mind.

## 7. States, impatience and working bouts (GLM-HMM, deep analysis with the user)

The idea (user, 14 December): Pillow's work (Ashwood 2022, Bolkan 2022) finds that mice switch between an **engaged** state (driven by the stimulus) and **disengaged** states (driven by history, or biased). This is clearest in head-fixed mice, which are forced to respond. A freely moving mouse that disengages can simply stop starting trials, so the states may look different: an **automatic** versus a **goal-directed** way of doing trials, and **working bouts** with rests between them.

1. **Working bouts (no model needed, first):**
   - [x] 15 December, `bouts.py` (GAD2), bouts defined **within a session**, pause = 2 SD above each mouse's mean time between trials (the lab's definition, 24 to 88 s): about **6 bouts of 41 trials** per session, 90% of the trials in bouts of 50 or more (30 s gives the same, 15 s and 60 s are the checks). Pauses **follow errors**: 3.6% of the wrong trials against 0.3% of the correct ones, the same at every difficulty (the missing reward, not its difficulty). In the sessions **the mouse ends** (the only ones that say anything about its decision) the last 5 trials are much worse than the rest of the same sessions (hard 0.44 against about 0.70). Start of a bout: more fixation breaks (75% to 53%), weaker effect of the last reward (0.53 against 0.8). Through the session: fewer trials per minute, a few more breaks, a slightly stronger sound weight, accuracy flat.
   - Note: a trial starts before the center poke, so a pause sits inside the trial after it (checked in the raw data).
   - [ ] The same in the other cohorts.
   - [ ] **MK-801 against saline:** the user's result is that in freely moving mice MK-801 does not change accuracy but shortens the working bouts (head-fixed mice go more to the disengaged state). Reproduce it with the GAD2 MK-801 sessions: bout length, rest length, accuracy within bouts. Write the prediction before looking (section 3).
2. **GLM-HMM on the choices** (`glmhmmt`, `glmhmm` environment):
   - [ ] Inputs: low tones, high tones, loudness, last choice rewarded and not rewarded, slow trace, bias. 1 to 4 states, held-out sessions; simulate and recover first.
   - [ ] Is there an engaged and a history/bias state? How long do they last? Do they line up with the working bouts (state at the start and end of a bout)?
   - **Protocol to choose the model (rules agreed with the user on 17 December; frozen, with the two logs as tone regressors).** Code: `model_zoo.py` (every model, one fit and one score), `model_checks.py` (run it after every change) and `model_compare.py` (reads the result).
     - **Main dataset** (user, 17 December): the hard version of the task (sessions with medium and hard trials) in the mice of the three cohorts that do it well and stably. **18 mice, 387,540 trials** (`model_zoo.MAIN`): 7 GAD2 and ACV023, ACV029, ACV031 from 16 September; ACV024, ACV028, ACV030, ACV033 (29 July to 12 August) and NUO066, NUO068, NUO069, NUO070 (November), all their sessions. Out for now: NUO059 and NUO062; NUO067 never had medium or hard trials. The sounds are the same in the three cohorts, but **the unilateral mice only had to hold 0.1 s** (0.3 s the others).
     - **Development:** 5 mice drawn at random, once (seed 20261217): **NUO057, NUO063, NUO065, ACV024, ACV031**; one session in two if the mouse has more than 20,000 trials (230 sessions, 68,874 trials; `model_sessions.csv`). Change the code and the models only here. ACV024 still improved during its two weeks (medium trials 0.76 to 0.89): look at it apart. No frequency mouse was drawn.
     - **Confirmation:** the other 13 mice, all their sessions (820 sessions, 261,113 trials; `--confirm`), once, with the protocol frozen. NUO066 to NUO070 are the only mice that no earlier model had seen; NUO058, NUO060, NUO061, ACV023 also to choose the regressors.
     - **Models:** GLM, GLM + lapse, mixtures of 2 to 5, HMMs of 2 to 5. Later, with the same code: more regressors (a longer history could explain what looks like a state).
     - **Score:** bits per trial on held-out sessions, predicting each trial from its regressors and the trials before it. The same folds for every model.
     - **Better means** (user, 17 December): in development, **4 of 5** mice (3 of 4 with the first split) and by more than the differences between starts. By luck it happens 6 times in 32, so it is only a filter: what passes goes to the confirmation mice, and then to all 18.
     - **Starts and size:** 100 starts for every model, 1 to 4 components. With 30, the rarest best fit of 4 components was found once; 5 components cannot be trusted and add about 0.001 bits. The HMM of 2 states reached the same fit from all 30 starts in the 4 mice.
     - **Comparisons fixed in advance:** HMM against the mixture of the same size, and each model against the one with one component fewer.
     - **Limit:** the number of components that the data support grows with the data, so the development set can compare families of models, but not fix the final number.
     - **Found while building it:** EM creeps here (up to 1000 iterations), so the 50 iterations of `glmhmm_fits.py` and `glmhmm_stability.py` stop the HMM early. On the NUO059 development trials `glmhmmt` ended 0.004 bits per trial below this code, from 10 starts each, on the trials fitted. The new code goes on with L-BFGS until it is flat.
   - **HMM against mixture, 2 components, all 9 mice** (`glmhmm_stability.py fair`, finished 17 December; 30 starts each, but the HMM stopped at 50 iterations, so provisional): over the GLM, the mixture gains 14.9 thousandths of a bit per trial and the HMM 18.4. The HMM is better by 3.6 (median 2.0), in 7 of 9 mice, p = 0.027. NUO058 alone gives more than half of it (18.6); without it 1.7, p = 0.055. This replaces the first comparison (6 of 9, p = 0.25).
   - **Curved response to the tones (17 December, development set, 5 folds, 5 starts, exploratory).** The regressors of `design()` are straight lines in the number of low and high tones. That is wrong for these mice: it gives the high tones a clear weight in mice that ignore them (weight within side and difficulty: about 0 in all but NUO058), because low and high counts go together (r = -0.76) and the response to the low ones is curved. Gain over the GLM of now, thousandths of a bit, mean of the 4 mice: GLM with a curved low-tone response 15.8, against 14.3 for the mixture of 2 with straight lines. With the curve, the lapse adds 0.0, the mixture 2.5 (4 of 4) and the HMM 8.4 (4 of 4; better than the mixture in 3 of 4, by 5.9). So **most of the "second mode" of the mixture was the curve, and the sequence matters more than it seemed**. All the GLM-HMM results so far (also MK-801) used straight lines.
     - [x] **Regressors chosen with the GLM** (17 December, `choice_regressors.py`, development set; now in `model_zoo.regressors`): low and high tones with 4 bends (5, 12, 25, 40 tones), the last trial by outcome, and a fast and a slow trace of the choices before it (2 and 100 trials). Over the old GLM: +15.5 for the bends, +19.8 with the traces as well (thousandths of a bit). More bends, more single trials back, or the difficulty of the last trial add nothing.
   - **With those regressors (17 December, development set, 10 starts, exploratory):** the lapse (0.0) and the mixture of 2 (+0.7, better in 1 of 4) add nothing to the GLM. The HMM adds 7.7 (4 of 4: 12.8, 4.1, 2.6, 11.2), and in NUO059, NUO060 and NUO063 its two states now last hundreds of trials (stay above 0.99): a strong and a weak response to the tones. In NUO061 they change every couple of trials: not states.
   - **But they look like learning and warming up, not like engagement.** The strong state becomes more common over the sessions (r = 0.72, 0.49, 0.59 in those three mice) and through each session. A GLM without states, whose low tones, last trial and bias can change with the session number, gains 6.8, and 7.5 with the position in the session as well: as much as the HMM. With those, 2 states add nothing (-2.4; it has twice the weights, so this is not yet a fair test).
     - [ ] Give every model a compact change with training (few columns) before the full run.
     - **Accuracy over time** (17 December, `accuracy_over_time.py`, `exports/accuracy_over_time.png`): there is learning in this dataset, mostly until mid-August. From 25 July to 16 October: NUO058 +15 and NUO059 +17 points, NUO062 -15 (it gets worse, so "learning" is not the word for all of them), the others within 6. **From 16 September it is mostly stable**: 6 of 9 mice change less than 3.5 points (p > 0.05); NUO058 +4.7, NUO059 +7.1 and NUO065 -4.0 still drift.
     - [x] **The models are chosen in the stable period first** (user, 17 December): from 16 September, GAD2 and unilateral sound together, without NUO059 and NUO062 for now. The earlier period comes after.
       - **Development** (one session in two, 204 sessions, 84,673 trials; `model_dev_sessions_v2.csv`): NUO058, NUO060, NUO061, NUO063, ACV023. **Confirmation** (all the sessions, 141,485 trials): NUO057, NUO064, NUO065, ACV029, ACV031. Used for the two findings below; replaced the same day by the main dataset above.
     - **Tone regressors: two numbers, log(1 + low tones) and log(1 + high tones)** (17 December, development set, gain over the straight lines, thousandths of a bit). Only the low tones is not enough: it loses 17 in NUO058 and 2.4 in ACV023. Mean gains: log of low 7.6, log of low and of high 11.5, lines with 4 bends (10 numbers) 14.7, log(high / low) 2.3, share of high tones -1.5. Low and high logs go together (r = -0.91), but the GLM still tells them apart: the weight of the high tones is 1.35 in NUO058, 0.42 in ACV023 and 0.02 to 0.18 in the other three.
     - **In the stable period the states almost disappear** (exploratory, 10 starts). Over the GLM with the two logs: lapse +2.8 (5 of 5), mixture of 2 +2.1, HMM of 2 +3.3 (better than the lapse in 3 of 5). With the bends instead of the logs, the HMM adds 0.0 to the GLM. So the best simple model so far is **GLM with two logs + lapse**.
     - [x] **Full comparison on the 5 development mice (17 December; 5 folds, 100 starts; `model_compare.py`).** Gain over the GLM, thousandths of a bit per trial, and mice in which it is better:

       | Model | Gain | Better in | Without ACV024 |
       |---|---|---|---|
       | lapse | 2.6 | 4 of 5 | 1.7 |
       | mixture of 2 | 3.4 | 5 of 5 | 3.0 |
       | **HMM of 2** | **4.9** | **5 of 5** | **4.0** |
       | mixture of 3 | 3.1 | 3 of 5 | 2.0 |
       | HMM of 3 | 4.5 | 5 of 5 | 2.6 |
       | mixture of 4 | 1.6 | 3 of 5 | 0.4 |
       | HMM of 4 | 3.8 | 3 of 5 | 1.9 |

       - **Fixed comparisons:** the HMM beats the mixture of the same size by 1.5 (2 components, 5 of 5), 1.3 (3, 4 of 5) and 2.2 (4, 4 of 5). A third component does not help (better in 1 of 5 in the HMM, only ACV024, and 2 of 5 in the mixture); a fourth neither. **The HMM of 2 passes the filter**, and also the lapse and the mixture of 2. Not fixed in advance: the HMM of 2 over the lapse, 2.4, 4 of 5.
       - Differences between starts (best minus fifth best, worst fold): up to 1.3 in the HMM of 2. In NUO063 that is more than its gain (1.0), so by the strict rule the HMM of 2 is better in 4 of 5, over the GLM and over the mixture: it still passes.
       - **But the second component is not the same thing in every mouse**, and mostly not a state. Held-out sessions: it lasts 1 to 3 trials in NUO057, NUO065 and ACV031 (5 to 17% of the trials, mostly errors, with extreme weights, and to the right in all three); about 13 trials in ACV024, where its use follows the sessions (learning); about 70 trials in NUO063 (4 of 5 folds), with a weaker response to the tones, more at the start of the session: the only one like a state of engagement, and there the gain is 1.0 +- 1.0. (The accuracy inside a component is circular when it lasts one trial: it is inferred from the choice itself.)
     - **Run with the 18 mice and all their sessions (user, 17 December; started that night, `model_zoo.py run ... --all`).** Two models added: `lapse_side` (the second component has only a bias: errors to one side) and `lapse_history` (also the last choice, rewarded or not). Written before the run:
       - **Question:** does the HMM of 2 still predict better than the one-sided lapses? If not, it was only describing errors to one side.
       - **Main comparisons:** HMM of 2 over `lapse_side`, over `lapse_history` and over the mixture of 2; `lapse_side` over `lapse`; `lapse_history` over `lapse_side`. **The result is the one of the 13 confirmation mice** (better in at least 10 of 13, and Wilcoxon p < 0.05 / 5 = 0.01); then all 18. The rest (3 and 4 components, everything over the GLM) is described, not tested.
       - **My prediction:** `lapse_side` beats `lapse`; the HMM of 2 stays ahead by about 1 to 2, mostly thanks to a few mice with long states (as NUO063) or that still change (the four short unilateral mice).
       - Adding the two models changed the frozen list, after seeing only the 5 development mice.
       - Still open: a stronger penalty for the second component, whose weights explode (it is the same for every model now). (Done for the history lapse on 21 December, below.)
     - [x] **Result of the 18-mouse run (18 December; 900 fits, 100 starts, all converged; `model_all_bits.parquet`).** Confirmation mice (13), then all 18; thousandths of a bit per trial, mean:

       | Comparison | 13 confirmation mice | All 18 | Passes? |
       |---|---|---|---|
       | HMM of 2 over `lapse_side` | +1.1, 9 of 13, p = 0.048 | +1.4, 14 of 18, p = 0.003 | no |
       | HMM of 2 over `lapse_history` | -0.2, 7 of 13, p = 0.74 | +0.3, 12 of 18, p = 0.44 | no: a tie |
       | HMM of 2 over mixture of 2 | +1.1, 10 of 13, p = 0.017 | +1.1, 14 of 18, p = 0.003 | no (p) |
       | `lapse_side` over `lapse` | +0.3, 8 of 13, p = 0.11 | +0.4, 11 of 18, p = 0.07 | no |
       | **`lapse_history` over `lapse_side`** | **+1.3, 12 of 13, p = 0.0007** | **+1.1, 16 of 18, p = 0.0001** | **yes** |

       - Over the GLM: `lapse_history` +4.0 (13 of 13), HMM of 2 +3.9 (13 of 13), mixture of 3 +3.6, HMM of 3 +4.2 (11 of 13), mixture of 2 +2.8, `lapse_side` +2.8, `lapse` +2.5. A third component adds nothing on average (HMM 3 over 2: +0.3, 8 of 13), but a lot in ACV024, ACV030 and ACV033 (+3 to +7); a fourth makes it worse.
       - **My prediction was wrong on both counts:** the side alone barely helps, and the HMM of 2 is not ahead of `lapse_history`. **Most of what the HMM of 2 adds is a short lapse that depends on the last trial.**
       - **What `lapse_history` finds:** in 1 to 7% of the trials (16% in ACV024) the mouse ignores the tones. In 7 of 18 mice (ACV033, NUO057, NUO060, NUO064, NUO065, NUO068, NUO069) it clearly repeats the side of the last choice if it was rewarded (weight +7 to +12), and otherwise goes to the right (bias -3 to -9); in the others the weights are weaker or different (corrected 21 December: it said 12 mice). There it is a win-stay lapse with a default side, the same right side as the short HMM component of the development mice. It is cheaper (3 numbers more than the lapse, against 8 more for the HMM) and every one of the 100 starts reaches the same fit in 14 of 18 mice (corrected 21 December; the fewest: 19, in ACV031) (HMM of 2: as few as 1 of 100).
       - Mice still better with the HMM of 2 than with `lapse_history` (more than 2 standard errors): NUO058, NUO060, ACV029, ACV031, NUO057 (the last two are development mice). ACV024 (+2.9 +- 1.9) is the learning one. The newest cohort (NUO066 to NUO070) goes the other way.
       - [x] **Decided (user, 18 December): GLM + `lapse_history` is the base model of the choices.** States are tested on top of it (an HMM whose components each have a history lapse, or an HMM of 2 plus the lapse) only in the mice where the HMM still wins.
     - [x] **A stronger penalty on the lapse weights (21 December; `lapse_penalty.py`).** Some lapse weights are huge and change a lot between folds (NUO057, last choice rewarded: +3.7 to +14.9). A weight of 4 already means 98%, so the size beyond that says nothing. The three lapse weights get a Gaussian penalty centred on 0; the main component stays as it was. **Fixed before looking:**
       - Candidates: SD 5, 3, 2, 1.5 and 1, against the penalty used until now (almost none). Same folds, same trials, 20 starts (100 would take hours; with the old penalty, 10 starts already reach the best of the 100 in the 18 mice).
       - **Choice, in the 5 development mice:** the strongest penalty that loses at most 0.1 thousandths of a bit per trial on average in held-out sessions.
       - **Confirmation, in the other 13:** it loses at most 0.2 on average, and at most 0.5 in any mouse. If it fails, the next weaker one is tried, and we say so.
       - A lapse weight counts as **clear** in a mouse if it has the same sign in the 5 folds and is at least 1 in all of them. (The folds share trials, so this measures stability, not significance.)
       - **Result (21 December; `exports/lapse_penalty.png`): SD 2.** SD 1 was the choice of the development mice (loses 0.03) but failed the confirmation (0.34 on average, 1.9 in NUO066), and so did SD 1.5 (0.24 and 2.0). **SD 2 passes**: 0.08 on average in the 13 mice, at most 0.46 (NUO066). It was the third one tried in those mice, so they are not a fully fresh test of it.
       - **The lapse rates do not change** (at most 0.5 points in any mouse). At least 10 of the 20 starts reach the best fit in every mouse and fold (old penalty: as few as 3).
       - **Everything downstream now reads these fits** (22 December): `lapse_penalty.py bits` writes the held-out bits of every trial under SD 2 to `lapse_penalty_bits.parquet`, and `lapses_and_bouts.py` and `history_psychometric.py` take the base model from there instead of from the unpenalised run. Both results above were redone and hold.
       - **Clear weights:** the last rewarded choice is repeated in 11 of 18 mice (ACV033, NUO057, NUO058, NUO060, NUO061, NUO063, NUO064, NUO065, NUO066, NUO068, NUO069). The bias is clear in 9: to the right in 8, to the left in ACV029. Both together (repeat, and right side) in 7: ACV033, NUO060, NUO061, NUO065, NUO066, NUO068, NUO069. The last unrewarded choice in only 3, and not in the same direction (repeat in ACV029 and NUO066, switch in NUO061).
       - **Not clear in any weight:** ACV023, ACV024, ACV028, ACV030, NUO070. ACV031 only has the bias to the right.
     - [x] **Comparison with Gupta et al. 2024** ([Nat Commun 15:662](https://doi.org/10.1038/s41467-024-44880-5); rats, Poisson clicks; asked 18 December). They argue that a history that sets the start of an accumulator makes "apparent lapses" that still depend on the evidence.
       - **Psychometric by the last trial** (`history_psychometric.py`, `exports/history_psychometric.png`; 18 mice, 4-number curve per mouse and last trial). After a rewarded left instead of a rewarded right: threshold moves to the left in 18 of 18, the **left lapse (floor) rises from about 1% to 5%** (17 of 18, p < 0.0001), the slope is lower (17 of 18), and the **right lapse does not rise** after a rewarded right (it goes the other way in 15 of 18). After an unrewarded trial nothing changes (no lose-switch). They found both lapses moved by the last win; ours move on the left side only. Held out, the GLM misses up to 3 to 4.5% of left choices after a rewarded trial; GLM + `lapse_history` halves that, but still misses about 2% on moderate left evidence after a rewarded right. (Redone on 22 December with the penalised base model: unchanged, the GLM misses up to 4.5% and the base model up to 1.9%. The curves themselves come from the data, so they do not depend on any model.)
       - **Their model in our folds** (`history_start.py`; closed-form diffusion with their four-channel history filter as the start, 30 starts; thousandths of a bit, 13 confirmation mice): the start alone is little better than the GLM (+1.2, 8 of 13) and worse than `lapse_history` by 2.8 (11 of 13). With their lapses it **ties with ours**: `lapse_history` over the start + fixed lapse -0.4 (7 of 13, p = 0.74), over the start + history lapse (their hybrid) -0.7 (5 of 13, p = 0.41). Two routes fit equally well: history in the lapse (ours), or history in the start plus a lapse that ignores it. Their history: a rewarded choice is repeated and fades within 1 to 2 trials; unrewarded trials do almost nothing.
       - Caveat: the diffusion fits found their best value with only 1 of 30 starts in most mice (ours: 100 of 100), so they may be slightly underestimated.
     - [ ] **Later: `psytrack`** (user, 17 December; [Roy 2021](https://www.ncbi.nlm.nih.gov/pubmed/33412101), [code](https://github.com/pillowlab/psytrack)): a GLM whose weights drift from trial to trial. The right tool for the period of learning, and a rival of the HMM (slow drift against jumps between states). Also for section 4 (NUO066 to NUO070).
     - [ ] NUO058: it already used the high tones in July (weight 0.05, and 0.09 in October), while its accuracy went from 0.74 to 0.90. Is its large HMM gain this slow change?
   - [ ] **The same comparisons in the other datasets** (user, 17 December): unilateral sound (7 mice) and frequency project (5). NUO058 has by far the largest gain of the HMM over the mixture (+18.6) and is the only GAD2 mouse that uses the high tones: coincidence? Test whether the gain of the HMM grows with the weight of the high tones within side and difficulty; the unilateral mice are the good test, because most of them use both bands. Repeat it first in NUO058 with the curved response.
3. **Impatience as a state:**
   - [ ] **Do lapses come just before the mouse stops? (user, 18 December)** Maybe we see no long states because a mouse that disengages makes one or two lapses and then stops starting trials, unlike the forced trials of Ashwood et al. 2022. Per mouse: P(lapse) of each trial from GLM + `lapse_history` (held out), against the number of trials left before the end of the working bout (pause threshold: 2 SD above the mouse's mean time between trials; without auto-terminated sessions). To tell it apart from a plain drop in accuracy: the same for the errors of the GLM alone, and for the accuracy on easy trials; and the lapse probability given the trial (posterior) against the one before seeing the choice. Control: the same lags from a random trial of the bout.
     - **Fixed before looking (user: go ahead, 18 December; working bouts only, not fixation breaks).** 18 mice of the main dataset, held-out GLM + `lapse_history` of the overnight run. Sessions that reached the time limit are left out. The last 5 trials before a bout ends against the middle of bouts (at least 10 trials from the start and 30 from the end). **A lapse effect** needs both: (1) the posterior P(lapse) is higher before the end in at least 13 of 18 mice, Wilcoxon p < 0.01; and (2) it is not only more errors: among the errors, the share that look like lapses (mean posterior of the errors) is also higher, in at least 13 of 18. Also shown: accuracy on easy and on hard trials, and accuracy minus what the model expects, by trials before the end, and the same after the start of bouts.
     - [x] **Result (18 December; `lapses_and_bouts.py`, `exports/lapses_and_bouts.png`; 305,153 held-out trials, 66 to 536 bouts per mouse).** By the fixed rule, **no lapse effect**: (1) the posterior P(lapse) is higher in the last 5 trials (0.043 to 0.060, 18 of 18, p < 0.0001), but (2) among the errors the share that look like lapses does not change (0.136 to 0.140, 12 of 18, p = 0.26). The mice make **more errors of every kind** just before they stop, not more lapses. (**Redone on 22 December with the penalised base model**, SD 2; before the penalty it was 0.042 to 0.059 and 0.135 to 0.138, 10 of 18, p = 0.30. The conclusion is the same: rule (2) needs 13 of 18 and p < 0.01.)
       - **It is only the last one or two trials.** Hard-trial errors: 28.5% in the middle of bouts, 25 to 30% two to five trials before the end, 42% on the second-to-last trial and **85% on the last one**; easy-trial errors 3.4%, 2 to 5%, 7.3% and 35%. No slow decline over the 30 trials before. 85% is above chance, so the last trial is selected: **an error makes a pause much more likely** (after an error 5.5%, after two errors in a row 9.0%, after a correct trial 0.4%, and 0.7% if the trial before was an error).
       - The second-to-last trial is as bad (42 to 45% hard errors) whether the last trial was correct or not, so it is not only the selection of the last trial: errors in the last two trials both lead to stopping. Whether the errors cause the stop or both come from a short disengagement cannot be told apart here; either way it lasts one or two trials, too short to be a state of the HMM. **This fits the idea that a mouse that disengages stops instead of staying in a bad state, but what comes before the stop is errors, not lapses.**
       - Bout starts: the first trial is also worse (easy errors +6 points, hard +9), and back to normal within about 3 trials (warming up).
   - [ ] **Does holding 0.3 s keep the mice engaged? (user, 18 December)** If holding costs effort, a mouse allowed to poke fast might drift in and out of engagement, and states would appear with short holds. What the data allow (checked 18 December): the unilateral mice hold 0.1 s from 29 July (0.3 s only in their first 5 days); GAD2 and the frequency mice 0.3 s; the frequency mice 0.15 s from 1 December, but only easy trials and about 3,600 trials each. Free first look, from the 18-mouse run, HMM of 2 over `lapse_history`: 0.1 s cohort +1.1 on average (7 mice, from -1.2 to +2.9), GAD2 at 0.3 s +0.9 (7 mice), frequency mice at 0.3 s -2.1 (4 mice): no sign that short holds give more states, but the cohorts differ in much more than the hold. The clean test is a task tweak: the hold changing between sessions (or blocks) in the same mice, with the same difficulty.
   - [ ] Breaks as part of the model: a state with more breaks (an "impatient" state), or the break as a second output. After one break another one is more likely: is it a state?
   - [ ] GLM-HMM-T (`U`): what moves the mouse between states: the last reward, a break, time in the session, the time since the last trial, the drug.
   - [ ] Changes of mind and leaving early, by state.
   - Descriptive test of the alternation idea (15 December, `bouts.py` section 8): repeat 90% against alternate 72-75%. The **up and down of the alternate curve is not bigger than in the shuffled session** (median SD 0.076 against 0.078), has no period, and the repeat and alternate running curves are slightly **positively** correlated (+0.06 against 0.00), not negatively as a repeat-bias state would give. The visible wave is what a running accuracy over few alternate trials looks like. Also **per mouse** (asked 15 December, in case the period is idiosyncratic): in the 7 mice with enough long sessions the biggest bump beyond the window never clearly beats three shuffles of the same sessions (p = 0.25 at best, the floor of the test) and falls at a different lag in each one (65 to 300 trials). This does not rule out states, it only says the curve is not evidence of them: the GLM-HMM works trial by trial.
   - [ ] **Alternation state (user, 15 December):** in some periods of a session the mice may get worse in the trials where they have to alternate (the correct side is not the previous one), and these periods may come back periodically. A GLM-HMM with the "same side as the last choice" input can find it: a state with a strong repeat bias. Check its accuracy on repeat against alternate trials, how long it lasts and whether it comes back at a regular interval (autocorrelation of the state).
4. **Automatic against goal-directed (an experiment, mice are training now):**
   - [ ] Give more reward in one port (blocks), and follow through the session how much the choice follows the reward value. Goal-directed: it follows the value; automatic: it does not. Does this fluctuate within a session, and with the states or bouts?
   - [ ] Remind the user when we discuss the task changes (section 5).

## 8. The older notebooks of this repo

The other notebooks of `behavior-analysis-notebooks` were left as they were (14 December).

- [ ] Look through them (`fixation_breaks_analysis`, `engagement_analysis`, `escape_analysis`, `unilateral_sound_analysis`, `Nuo_cannulas`, `2AFC_multisensory_blocks`, ...): what each one does, what is duplicated, what is now in lecilab, what still runs.
- [ ] Organize them in folders by project, as this one; move the reusable code to lecilab; remove the dead code; a README with what is where.

## 9. One fitter (written 22 December, to run the night of 22 December)

Four files each contain their own code for fitting a choice model: `model_zoo.py`
(the engine: GLM, lapses, mixtures, HMMs), `lapse_penalty.py` (the history lapse
with a tunable penalty), `drug_model.py` (the history lapse plus five drug terms)
and `history_start.py` (Gupta's accumulator, a different model family). Each was
written because the previous one could not express the next model, and each
re-implements the same surrounding machinery: split by session, fit from many
starts, score in bits, save the parts, aggregate. The base model therefore has
four definitions that can drift apart, which is what we spent 22 December fixing
by hand.

**What changes.** The model becomes a description rather than a file:

- The penalty stops being the module constant `RIDGE` baked into the objective
  and becomes a vector, one entry per weight, passed in. `RIDGE` everywhere is
  the old behaviour; SD 2 on the three lapse weights is the base model.
- A spec may name columns that interact with a per-trial condition (the drug),
  which is just extra columns in the design.
- One `one_fold` / `run` / `score` path, which always writes the held-out bits of
  every trial, so no analysis has to refit anything to get them.

`lapse_penalty.py` and `drug_model.py` keep only what is theirs: the choice of
penalty and the null-distribution test. `history_start.py` keeps its own
likelihood but uses the shared folds and scoring.

**The test, fixed before running.** Refit the 18 mice, 5 folds, every model of
the frozen comparison with the merged fitter and the old penalty, and the base
model at SD 2.

- Every bits-per-trial must match the stored table (`model_all_bits.parquet`,
  `lapse_penalty_bits.parquet`) to within **0.01 thousandths**.
- `model_checks.py` must pass unchanged, the `glmhmmt` comparison included.
- Any mismatch beyond that: revert the merge and keep the four files. Nothing in
  this plan is rewritten on the basis of a merged fit until it has matched.

**How it runs.** Overnight, the same way as the first comparison (about 900 fits,
10 workers). Nothing downstream is repointed until the match is confirmed in the
morning.

**What was written on the evening of 22 December.** The penalty of `model_zoo.py`
is now a matrix, one number per weight, built by `penalty_of()` and carried by the
model's name: `lapse_history` is the old penalty everywhere, `lapse_history@2` is
the base model. `lapse_penalty.py` lost its own optimiser (51 lines) and fits
through `model_zoo.fit`. `merge_check.py` refits the ten models of section 7 and
the base model into their own folder of parts and compares them trial by trial
with the published tables; it was started at 19:48.

**The result, 23 December.** The seven cheap models, 630 fits, 2.7 million
held-out trials, 92 minutes.

- The six models that `model_zoo.py` fitted before (`glm`, `lapse`, `lapse_side`,
  `lapse_history`, `mix2`, `hmm2`) come back **identical**: the largest difference
  in any trial of any mouse is 0.0000 thousandths of a bit. The change to the
  engine moved nothing.
- The base model, `lapse_history@2`, does not pass the rule as written: the
  largest difference in a single trial is **0.0139 thousandths** in NUO063
  (0.001 to 0.006 in the other mice), against the 0.01 fixed beforehand. But its
  published bits came from the other optimiser, and the two find the *same* fit:
  the training objective of the merged fitter is the same to **1e-14 in all 90
  fits** (90 of 90 better or equal), and the mean difference in held-out bits is
  0 to six decimals. What is left is the last digits of the weights, which a
  near-certain prediction turns into 1e-5 of a bit on one trial.
- The rule compared the largest difference of any single trial, which is a
  harsher statistic than the mean we quote everywhere. **Whether to keep the
  merge or revert is the user's call, 23 December.** Nothing downstream has been
  repointed.
- `mix3`, `hmm3`, `mix4` and `hmm4` were not fitted: the script stops before them
  when the quick models do not match, as it was written to.

**What was not merged.** `drug_model.py` keeps its own objective. Its drug term on
the lapse *rate* is not a weight but the probability of the component, which the
engine computes in its forward pass and cannot yet take from a per-trial covariate.
Merging it would mean changing that pass, which every model shares. `history_start.py`
keeps its own likelihood (a different model family) and borrows only the folds and
the score.

**From 22 December the code is commented** so that a human can read it without
running it: what each function is for, and why anything non-obvious is done that
way.

## Literature

Based on 24 searches, not a complete review. "Open" means that we found no paper doing it.

| Question | Known | Open | Our data |
|---|---|---|---|
| Breaks and expectation | Rats: premature responses compete with the evidence ([Hernandez-Navarro 2021](https://doi.org/10.1038/s41467-021-27302-8)); rewards gate the expectation ([Hermoso-Mendizabal 2020](https://doi.org/10.1038/s41467-020-14824-w)) | Breaks as a trial-by-trial readout of expectation in mice | Strong |
| Temporal kernels | Well studied in rats ([Brunton 2013](https://doi.org/10.1126/science.1233912), [Hyafil 2022](https://www.ncbi.nlm.nih.gov/pubmed/37140191), [Luo 2025](https://doi.org/10.1038/s41586-025-09528-4)); tone clouds in mice ([Ishizu 2024](https://doi.org/10.1038/s41467-024-48338-6)) | Whether the kernel follows the time the mouse must wait | Good, better with a variable hold |
| NMDA block | Humans on ketamine commit too early ([Salvador 2022](https://doi.org/10.1038/s41467-021-27876-3)); monkeys ([Cavanagh 2020](https://pdfs.semanticscholar.org/50b3/6c4c6ade5dde6619bdb3a3d3ddcf4b412c65.pdf)); MK-801 makes mice impulsive in go/no-go ([Wang 2025](https://doi.org/10.1002/advs.202502079)) | Kernel, history and breaks together, under MK-801, in mice | **Strong, the most novel** |
| States | Established ([Ashwood 2022](https://doi.org/10.1038/s41593-021-01007-z), [Hulsey 2024](https://www.ncbi.nlm.nih.gov/pubmed/38280196)) | Whether breaks depend on the state | Good |
| Learning | Weights through training ([Roy 2021](https://www.ncbi.nlm.nih.gov/pubmed/33412101), [Cuturela 2024](https://www.ncbi.nlm.nih.gov/pubmed/39651276)) | The temporal kernel and the breaks through learning | Good, 5 mice so far |
| Tail of the striatum | Its silencing impairs or biases tone choices ([Guo 2018](https://doi.org/10.1038/s41467-018-03994-3), [Greenstreet 2025](https://doi.org/10.1038/s41586-025-09008-9)) | Which part of the choice it changes | 3 mice |

A caution for the kernels: their shape also reflects how the decision is made, not only how the sound is heard ([Okazawa 2018](https://doi.org/10.1038/s41467-018-05797-y)).

## Rules

- Analyse per mouse, and then across mice: trials of the same mouse are not independent.
- Choose the model in the GAD2 mice and confirm in the others.
- The GAD2 sessions without drug are between injection days: check that the previous day does not matter.
- Uploads to Asta need approval each time (GAD2 to AutoDiscovery approved 15 December).
- **How to check that an export is really finished** (two silent failures on 15 December): `marimo export html` **exits 0 even when cells fail**, and it hides the traceback in the HTML if `show_tracebacks` is off. The only reliable checks are (1) the exporter's own stderr, which prints `Error: Export was successful, but some cells failed to execute.` and names the exception, so never throw stderr away, and (2) grepping the HTML for a *number the new cell computes*, not for the word "traceback" and not for text that also appears in the code. A cell placed after `if __name__ == "__main__": app.run()` is never registered: it passes `marimo check`, raises nothing, and silently never runs.
