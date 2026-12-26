# Experiment 6: formula-based Focus models at 160 Hz, frozen at other sampling rates

**Status: code and tests are done. The results were generated on Colab and are kept on Google Drive, not in this repository; the full result tables are not written up here yet.** The two-stage models reached a test MAE of 7.4 to 7.8 at 160 Hz; Experiment X uses them as its reference and diagnoses where their error comes from. This README states the question and the design.

## 1. Question

Training stays at **160 Hz only** (as in Experiments 4 and 5). Experiment 5 showed that a model which sees only EEG-derived inputs reaches about 8-9 Focus points of error,
because the Focus score is an exact formula of eight features and the model has to approximate that formula. This experiment asks:

1. If the model is given the formula's structure, can it reach near-zero error at 160 Hz?
2. How do the frozen 160 Hz models behave when the same recording is given at 100, 80 or 320 Hz?
3. Which resampling method, and which processing path, keeps the Focus score closest to the 160 Hz value?
4. Which of the eight features causes the change at other rates?

## 2. Models (all trained on the 45 training participants at 160 Hz, early stopping and selection on the 10 validation participants)

| Model | Input | What it learns | Role |
|---|---|---|---|
| `formula_exact_no_model` | the eight formula features, formula applied directly | nothing | Reference: the label itself (Part B: error 1.5e-6) |
| `formula_linear` | the eight robust z-scores of the formula | 8 weights and a bias (`100*sigmoid(w.z+b)`) | Upper bound: should re-discover the published weights |
| `formula_mlp` | the same eight z-scores | the Experiment 5 MLP | Upper bound |
| `two_stage_raw_spec30/39` | log-spectrum of the 4 s window (1-30 or 1-39 Hz), nothing else | stage 1 predicts the eight formula features; stage 2 is the fixed formula | EEG-only: "predict the features, then apply the formula" |
| `two_stage_joint_spec30/39` | same | same, plus an end-to-end Focus loss | EEG-only |

In the two-stage models the person's resting windows go through stage 1 as well, their median and MAD give the baseline, and the unchanged formula (robust z, clip at 5, weights, `100*sigmoid`) turns the predicted features into Focus. No formula weight is learned there.

The formula-input models use the formula's own inputs, so they are an upper bound and not an EEG-only result. The two-stage models are the EEG-only models of this experiment.

## 3. Cross-rate protocol

* The stored 160 Hz windows (and the person's resting windows) are resampled to the device rate with one of four methods: `exp3_default`, `polyphase_kaiser`, `fft`, `sharp_polyphase`.
* **Path `native`**: features and spectra are computed at the device rate. **Path `to160`**: the device-rate signal is first resampled back to 160 Hz with the same method, then the 160 Hz pipeline is applied unchanged.
* Models are frozen (trained at 160 Hz only). Labels stay the 160 Hz Focus labels. 60 windows per participant, validation and test participants.
* The method and path are chosen on **validation**; test MAE of that choice is reported (`best_method_by_validation.csv`). The test set is read once at 160 Hz (`final`) and in the cross-rate grid.
* `attribution_by_feature.csv`: for each rate and method, all eight features are taken at 160 Hz except one from the device rate, and the Focus change is measured. This shows which feature drives the cross-rate error.

## 4. How to run

Open `notebooks/run_on_colab.ipynb` in Google Colab and run the cells (see the notebook). Outputs: `results/tables.md`, `selection.json`, `test_160hz_metrics.csv`, `crossrate_all.csv`, `best_method_by_validation.csv`, `attribution_by_feature.csv`, `validation_all_runs.csv`.
Local tests: `cd experiments/experiment-06-focus-formula-two-stage && PYTHONPATH=src python -m pytest tests -q`.

## 5. Known limits (before results)

* The test set has already been used in Experiments 3-5; this experiment reads it again at 160 Hz and in the cross-rate grid, but no choice between models depends on it.
* Other sampling rates are simulated by resampling the 160 Hz recordings, not recorded by other hardware. Anything above 80 Hz is not real new information, and the PhysioNet signal is low-passed at 45 Hz.
* The formula-input models are an upper bound: with the formula's own inputs, Focus is a function of those inputs by construction.
* The two-stage models predict the features from a 1-30 (or 1-39) Hz spectrum; the wavelet entropy depends on higher bands and is the feature expected to be hardest.
