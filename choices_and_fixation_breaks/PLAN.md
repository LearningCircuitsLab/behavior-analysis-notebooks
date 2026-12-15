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
- [ ] Repeat the double-dose sound-weight drop, the only new candidate effect, when there are more mix3 sessions.
- [ ] Muscimol against saline (3 mice, tail of striatum and superior colliculus), the same way. Its 18 notes encode site and volume, so the first word of the note is not enough there.

- [x] 15 December, **GLM-HMM** (`glmhmm_fits.py`, `states.py`; the lab's `glmhmmt`, 9 GAD2 mice, 5-fold cross-validation over whole sessions).
  - **Recovery passes:** simulated weights come back within 0.03, state agreement 0.94 (2 states) and 0.89 (3).
  - **Three states.** Held-out gain over one state: 0.0115 bits/trial with 2, 0.0167 with 3, 0.0182 with 4. Every mouse gains from 2 to 3 (+0.0052 mean); 3 to 4 adds almost nothing (+0.0015, negative in 2 mice). Small next to the choice GLM itself (~0.4 bits/trial), so the states are a real but modest addition.
  - **What they are:** an **engaged** state (70% of trials, runs of ~10-26 trials) with 2 to 4 times the sound weight of the pooled GLM; a **disengaged** state (26%, runs of 4-10) with almost no sound weight and a strong last-rewarded-choice weight; and a small **stuck** state (4%, runs of 1-4) with an enormous bias, essentially always one side.
  - **The user's alternation idea is confirmed.** Repeat minus alternate accuracy is +10.7 points in the engaged state and **+30.6 in the disengaged one**, in all 9 mice; in the disengaged state alternate trials are at 52%, chance. Within a session the running share of that state tracks the dips of the alternate accuracy, r = **-0.49** (shuffled +0.01), negative in 89% of 854 sessions.
  - **Checked for circularity:** the state is read off the choices, and repeating on an alternate trial IS the error, so part of that is built in. Measuring the state only on the **repeat** trials (where it means being *correct*) still gives r = **-0.44** against +0.01 shuffled, negative in 84% of sessions and in **9 of 9 mice** (p = 0.0039). The wave is real.
  - **This also settles why `bouts.py` found no period:** the switching is aperiodic (runs of a few to tens of trials), so the swings are genuine but have no fixed period, exactly as the autocorrelation said.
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
3. **Impatience as a state:**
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
