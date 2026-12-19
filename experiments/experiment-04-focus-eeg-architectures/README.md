# Experiment 4: do published EEG models beat the LSTM, once the band has a calibration?

## 1. Objective (in simple terms)

Experiment 3 used an LSTM that had no calibration and its error was high (about 21 Focus points, against 24 for guessing). But the CalmSync band is worn by **seated people and will start with a short resting calibration**. So this experiment asks two questions:

1. If the model is shown the wearer's own calm resting EEG first, how much better does it predict Focus?
2. Do well-known EEG networks (EEGNet, ShallowFBCSPNet, Deep4Net) do better than the LSTMs from Experiment 3? And if a model is trained on 160 Hz EEG, does it still work when given 100, 80 or 320 Hz EEG, with no retraining?

Only the calibrated setting is reported here, because it matches the product. Experiments 1–3 are untouched (the code checks that every Experiment 3 result file is unchanged).

## 2. How it works

- **Data, windows, Focus labels and the 45 / 10 / 9 participant split** are exactly Experiment 3's. Models see only the raw two EEG channels (Fp1, Fp2).
- **Calibration.** For each person, their resting recording (about 10–27 clean windows) is passed through the same network as the task window. The network then looks at the *difference* between "this window" and "this person's resting state" and outputs Focus (0–100). This is the "B2" method in the code and notebook.
- **Models compared** (all use the same calibration method and the same training recipe as Experiment 3):

| Model | What it is | Parameters |
|---|---|---|
| LSTM 1 | Experiment 3's larger LSTM (2 layers × 64) | 52,009 |
| LSTM 2 | Experiment 3's smaller LSTM (1 layer × 32) | 5,417 |
| EEGNet | Small published EEG convolution network | 1,561 |
| ShallowFBCSPNet | Published EEG network that mimics band-power features | 4,937 |
| Deep4Net | Larger published network. Needs longer windows, so 160 Hz only | 266,672 |

- **Fair selection.** Models were chosen on the 10 **validation** participants only. Three learning rates were tried, then three random seeds per model. The 9 **test** participants were used once, after selection, and only to describe results. A new model counts as a "meaningful improvement" only if it is at least 1 point better, the paired bootstrap interval excludes zero, and its correlation is not lower.

## 3. Key findings

**Validation (160 Hz, average of 3 seeds; lower MAE is better):**

| Model | Validation MAE | Correlation | Better than LSTM 1? |
|---|---|---|---|
| LSTM 1 | 13.78 | 0.781 | (reference) |
| ShallowFBCSPNet | 14.11 | 0.749 | No |
| EEGNet | 14.77 | 0.755 | No |
| LSTM 2 | 14.93 | 0.729 | No |
| Deep4Net | 15.73 | 0.716 | No |

**Test (9 new participants), MAE in Focus points. Deep4Net is not shown because it cannot process 100 or 80 Hz windows (too few samples). Models trained at 160 Hz only and run unchanged at the other rates (a constant guess scores 24.22):**

| Model | 160 Hz | 100 Hz | 80 Hz | 320 Hz |
|---|---|---|---|---|
| LSTM 1 (selected on validation) | 12.0 | 15.0 | 16.9 | 16.9 |
| ShallowFBCSPNet | 11.3 | 14.5 | 16.3 | 18.0 |
| EEGNet | 13.2 | 14.4 | 16.0 | 19.1 |
| LSTM 2 | 13.4 | 15.9 | 17.6 | 18.1 |

- **Calibration helps a lot.** Error roughly halves compared with guessing (about 12–13 versus 24.2) and is far below the 21 of the uncalibrated Experiment 3 LSTM.
- **No published network clearly beats the LSTM.** On validation every other model is 1.8–2.3 points *worse* than LSTM 1, and all intervals include zero, so these are ties, not wins. LSTM 1 was selected for the sampling-rate test.
- **Sampling rate still matters.** Without retraining, error rises by about 3 points at 100 Hz, 4–5 at 80 Hz and 5–7 at 320 Hz. EEGNet changes least at 100 and 80 Hz; 320 Hz is worst for most models.

## 4. Limitations

Focus is a formula-derived score, not a medical or clinical truth, and the calibration recording is the same kind of recording that defines the label, so this measures agreement with the formula. Only 10 validation and 9 test participants: gaps of 1–2 points are within noise. The dataset includes some real movement; CalmSync users are seated, and a shorter calibration was not tested. Only the 160 Hz model was trained; 320 Hz is interpolation and 80 Hz cannot hold frequencies above 40 Hz. Only three learning rates were tried. Full list: [report, section 4](results/report.md).

## 5. Reproducibility

| Content | Location |
|---|---|
| Full report with all tables | [`results/report.md`](results/report.md) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_eeg/`](src/focus_eeg) (`b2.py` is the pipeline, `models.py` the networks) |
| Tests (13) | [`tests/`](tests) |
| Validation selection | [`results/selection_b2.json`](results/selection_b2.json), [`results/validation_all_runs.csv`](results/validation_all_runs.csv) |
| Test metrics, predictions, figures per model | [`results/final_b2/`](results/final_b2) (all models: `all_models_test_metrics.csv`; figures in each model's `figures/`) |
| Every training run (checkpoint, history, validation predictions) | [`results/runs/`](results/runs) |
| Provenance (data checks, environment, log, resolved config) | [`results/`](results) |
| Colab notebook | [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) |

The notebook was written after the run and not re-executed in this exact form. The EEG recordings are downloaded from PhysioNet and are not stored in the repository.

## 6. Running it
```bash
pip install -r ../../requirements.txt braindecode==2.1.0
cd experiments/experiment-04-focus-eeg-architectures
PYTHONPATH=src python -m focus_eeg.run all --raw /path/to/eegmmidb   # or one step at a time
cd tests && PYTHONPATH=../src python -m pytest -q .
```
`notebooks/run_on_colab.ipynb` does this on a Colab GPU and saves to Drive. Runs are idempotent: re-running resumes.

## 7. Pipeline steps

`prepare` (rebuild windows and checks) → `b2` (train every model, learning rate and seed) → `select` (validation only) → `final` (one test evaluation at 160/100/80/320 Hz) → `report` (writes `results/report.md`). `all` runs the five in order; finished runs are reused, so an interrupted job can be restarted.
