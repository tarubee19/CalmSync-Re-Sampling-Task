# Experiment 5: does a rate-independent input fix the sampling-rate problem?

## 1. Objective (in simple terms)

In Experiment 4 the models read raw EEG samples. A model trained at 160 Hz got worse when it was given 100, 80 or 320 Hz EEG, because filters and memory inside the network are counted in samples, and the same 4 seconds contains a different number of samples at each rate. The supervisor's suggestion was to give the model **features instead of raw samples**, something that means the same thing at any sampling rate, and to resample in a way that loses little information.

## 2. What we did

- **Input.** Each 4 s window becomes a log power spectrum in fixed 1 Hz bins from 1 to 30 Hz (Fp1 and Fp2). The bins are measured in Hz, so they look the same at 160, 100, 80 and 320 Hz. The model also sees the same spectrum minus the person's own resting (calibration) spectrum, as in Experiment 4. Two compact versions with PCA (6 and 12 components) were tried as comparisons.
- **Unchanged from Experiments 3 and 4:** data, windows, Focus labels, the 45 / 10 / 9 participant split, training recipe, calibration idea. Models are trained at 160 Hz only and run frozen at the other rates.
- **Selection** on the 10 validation participants only. Test (9 participants) was used once, afterwards.
- **No-model checks first.** We recomputed the eight Focus features after resampling and compared four resampling methods (Experiment 3's default, scipy polyphase, FFT, and a sharper filter).

Plan and protocol: [`PLAN.md`](PLAN.md).

## 3. Key findings

**Test MAE (Focus points; 9 participants). The Experiment 5 model is trained at 160 Hz and run unchanged at the others:**

| Model | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| Spectrum input (selected) | 13.92 | 13.92 | 13.92 | 13.92 |
| Spectrum + PCA 12 | 16.25 | 16.25 | 16.25 | 16.25 |
| Spectrum + PCA 6 | 16.18 | 16.18 | 16.18 | 16.18 |
| ShallowFBCSPNet (Exp. 4) | 11.28 | 14.53 | 16.27 | 18.01 |
| EEGNet (Exp. 4) | 13.19 | 14.45 | 16.03 | 19.11 |
| LSTM 1 (Exp. 4) | 12.02 | 14.96 | 16.91 | 16.86 |

A constant guess scores 24.2. The spectrum model's MAE differs between rates only in the third decimal.

**Validation (160 Hz, 3 seeds):** spectrum input MAE 9.19 (correlation 0.91); PCA-12 12.56; PCA-6 13.26. For comparison, the Experiment 4 models were 13.8 to 14.9.

1. **The spectrum model is essentially unaffected by the sampling rate.** The Experiment 4 models lost 3 to 7 points at the other rates; this one loses nothing measurable.
2. **It is not clearly more accurate at 160 Hz on test.** Test MAE is 13.9 against 11.3 to 13.4 for the Experiment 4 models, and the intervals include zero. On validation it is better. With 10 validation and 9 test participants, that gap is partly chance. Its advantage is at the other rates, where it is 0.5 to 5 points better in most comparisons, with a few clearly better (for example versus LSTM 1 at 80 Hz, interval excludes zero).
3. **PCA did not help.** Both PCA versions are worse than the full spectrum.
4. **Which resampler does not matter much.** The four methods differ by less than 0.2 Focus points at each rate.
5. **Most Focus features hardly change with the rate.** Theta, alpha, beta, EI, TBR and MWI change by 0.03 % or less. Spectral entropy changes by up to 1.4 % at 80 Hz. **Wavelet entropy changes by 16 to 28 %** at the other rates, because its four wavelet levels cover different frequencies at each rate. Recomputing the formula after resampling changes Focus by about 4 to 6 points on its own. So part of the drop seen in Experiment 4 may come from the formula's own sensitivity to the rate, not from the models. That reading is likely but was not tested directly.

## 3b. Part B: lowering the 160 Hz error (trained and tested at 160 Hz only)

Full tables and the reason for each choice are in `results/part_b_160hz/report.md`. In short, 18 input variants were compared on validation (3 seeds each):

- **Calibration matters most.** Without the resting-spectrum subtraction the validation MAE goes from 9.2 to 21.7.
- **Which information the error depends on** (validation, MAE change when removed): the 21–30 Hz range +2.1, delta (1–3 Hz) +1.3, Fp1 channel (keeping only Fp2) –0.1, so Fp2 alone is as good as both channels.
- **Compression:** PCA with 12 components is clearly worse (12.6), 40 components is about as good as the full spectrum (9.5). PLS, which picks directions that predict Focus, reaches 9.9 with only 8 inputs and 9.6 with 16, so it keeps more of what matters than PCA at small sizes. Choosing the inputs most correlated with Focus did worst (15.7–16.3), probably because it keeps many near-identical neighbouring bins.
- **Feature sets:** band powers (16 inputs) 9.9, band powers plus entropies (20 inputs) 9.9, full spectrum (120 inputs) 9.2. Nothing got below about 9 on validation without the formula's own inputs.
- **Upper bound:** giving the model the formula's own 8 inputs gives 0.27 MAE. That only shows the label is an exact function of those inputs, so it is not a result.

**Selection and test.** The validation-only rule picked the full spectrum (val 9.19, test 13.92), which did not beat the raw-EEG models of Experiment 4 on test (11.3–13.4). One non-selected variant stands out on test: band powers plus entropies had test MAE 9.89 and Pearson 0.915, but this was seen after the test run and was not chosen by validation, so it is a lead to confirm (for example with cross-validation over participants), not a result. Two test participants (S051 and S058) have much larger errors than all validation participants under the selected model, which explains part of the validation-to-test gap.

## 4. Limitations

- The spectrum contains the information the Focus formula uses, so this shows that the representation is rate-robust, not independent evidence about focus.
- Focus is formula-derived, and the calibration recording is the same kind of recording that defines it.
- Only 9 test and 10 validation participants. Training at several rates (augmentation) was not tried.
- Diagnostic features were recomputed on 4 s windows that were resampled one by one; Experiments 3 and 4 resampled whole recordings.
- PhysioNet motor-task data, not CalmSync hardware. A shorter calibration was not tested.
- The repository holds the report, selection and diagnostics. The per-model test predictions (`final/`) and training checkpoints (`runs/`) stayed in the Drive folder `exp5_results` and are not in the repo.

## 5. Reproducibility

| Content | Location |
|---|---|
| Full report with all tables | [`results/report.md`](results/report.md) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_spec/`](src/focus_spec) (`diagnostics.py` resampling checks, `spectral.py` input, model, training) |
| Tests (9) | [`tests/`](tests) |
| Validation selection | [`results/selection.json`](results/selection.json), [`results/validation_all_runs.csv`](results/validation_all_runs.csv) |
| Feature and Focus change by rate and resampler | [`results/feature_change_by_rate.csv`](results/feature_change_by_rate.csv), [`results/focus_change_from_resampling.csv`](results/focus_change_from_resampling.csv) |
| Provenance | [`results/`](results) (`data_checks.json`, `baseline_window_check.csv`, `environment.json`, `config_resolved.yaml`, `exp5_log.txt`) |
| Colab | [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb), [`launch_colab.py`](launch_colab.py) |

Run: `PYTHONPATH=src python -m focus_spec.run all --raw <raw> --work <work> --results results` (needs PhysioNet access). Experiment 3 and 4 result files are hash-checked before and after the run.
