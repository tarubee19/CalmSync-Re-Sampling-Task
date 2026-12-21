# Experiment 5 plan: rate-independent spectrum inputs

**Problem.** Experiments 3 and 4 gave models raw EEG samples. A model trained at 160 Hz gets worse at 100, 80 and 320 Hz because
sample-based filters and memory no longer match the time scale.

**Idea (supervisor suggestion).** Give the model features, not raw samples: something whose meaning does not depend on the sampling rate.

**Choice of representation.** The Focus formula uses theta, alpha and beta power (4–30 Hz) plus two entropy measures.
A log power spectrum in fixed 1 Hz bins (1–30 Hz, Welch with 1 s segments) is in Hz, so it is the same at every rate that keeps
30 Hz (all four tested rates do). A PCA of that spectrum is tried as a compact comparison.

| Step | What | Needs model? |
|---|---|---|
| 1 | Recompute the eight Focus features at 100, 80, 320 Hz and compare with 160 Hz; apply the Focus formula to them | No |
| 2 | Compare four resampling methods by that Focus change | No |
| 3 | Train spectrum / PCA-6 / PCA-12 models at 160 Hz with the participant's resting calibration (Experiment 3 training recipe, 3 seeds, validation only) | Yes |
| 4 | Test the frozen models at 160, 100, 80 and 320 Hz on the 9 test participants, once | Yes |
| 5 | Compare with Experiment 4's models (paired participant bootstrap, descriptive) | No |

**Guards.** Test windows are unreadable until step 4. Experiments 3 and 4 result files are hash-checked before and after.
No labels or Focus features are inputs. Selection uses validation only.
**Run:** `python -m focus_spec.run all` (needs PhysioNet access; use `notebooks/run_on_colab.ipynb`).
