# Experiment 4 – Calibrated EEG architectures for CalmSync Focus

**Question.** The CalmSync band is worn by seated people and will have a short calibration. With that calibration
(the participant's own resting EEG), do published EEG networks (EEGNet, ShallowFBCSPNet, Deep4Net) predict Focus
better than the Experiment 3 LSTMs, and does a frozen 160 Hz model survive 100 / 80 / 320 Hz input?

Experiments 1–3 are untouched. Data, preprocessing, QC, windows, Focus labels (formula-derived, relative to each
participant's resting recording), the 45/10/9 participant split and the sampling-rate conversion are all inherited
from Experiment 3. `run.py` asserts that every Experiment 3 result file is byte-identical before and after.

## Method (calibrated, "B2")
Every model is a shared *trunk* wrapped in the same `PairedNet`:

- the trunk embeds the task window and the participant's resting calibration windows (embedding size 8);
- head input = [task embedding, task embedding − mean calibration embedding] → Linear(16,16) → ReLU → Linear(16,1) → `100·sigmoid`;
- training: 8 random resting windows per participant per step; evaluation: all clean resting windows (median 18, range 10–27);
- trunks: EEGNet, ShallowFBCSPNet and Deep4Net (Braindecode 2.1.0, length-agnostic head), plus the Experiment 3 LSTM1 (2×64) and LSTM2 (1×32) bodies;
- Deep4Net needs ≥ 441 samples, so it is a 160 Hz benchmark only.

Training recipe is identical to Experiment 3 (Adam, weight decay 1e-4, Huber δ=5, batch 128, ≤ 80 epochs, patience 12, early stopping on validation MAE).
Learning rate ∈ {1e-3, 3e-4, 1e-4} picked on seed 20261215; two more seeds (20261216/7) at the chosen rate.

## Protocol
1. `prepare` – rebuild the windows and checks from raw EEGMMIDB (identical to Experiment 3).
2. `b2` – train every architecture / learning rate / seed on the 45 training participants.
3. `select` – choose using **validation (10 participants) only**. "Meaningful improvement" = mean val MAE ≥ 1.0 lower than the best LSTM, paired participant-bootstrap 95 % CI excluding zero, and Pearson not lower. The cross-rate model is the lowest-validation-MAE model among EEGNet, ShallowFBCSPNet, LSTM1, LSTM2.
4. `final` – evaluate each primary-seed checkpoint once on the 9 test participants, at 160 / 100 / 80 / 320 Hz with the frozen 160 Hz weights. Test windows raise `PermissionError` unless explicitly unlocked.
5. `report` – write `results/report_b2.md`.

## Results (3-seed mean on validation, single evaluation on test)
| Model | Params | Val MAE | Val Pearson | Test MAE 160 | 100 | 80 | 320 Hz |
|---|---|---|---|---|---|---|---|
| B2 LSTM1 (selected) | 52,009 | 13.78 | 0.781 | 12.0 | 15.0 | 16.9 | 16.9 |
| B2 ShallowFBCSPNet | 4,937 | 14.11 | 0.749 | 11.3 | 14.5 | 16.3 | 18.0 |
| B2 EEGNet | 1,561 | 14.77 | 0.755 | 13.2 | 14.4 | 16.0 | 19.1 |
| B2 LSTM2 | 5,417 | 14.93 | 0.729 | 13.4 | 15.9 | 17.6 | 18.1 |
| B2 Deep4Net | 266,672 | 15.73 | 0.716 | 13.5 | – | – | – |

Constant (median) predictor on test: MAE 24.2.

**Conclusion.** Calibration roughly halves the error versus the constant predictor. No published architecture is
meaningfully better than the calibrated LSTM on validation (all paired MAE differences vs LSTM1 are +1.8 to +2.3 with
confidence intervals containing 0), so the validation-selected cross-rate model is **B2 LSTM1**. A frozen 160 Hz model
loses about 3–5 MAE points at 100/80 Hz and is worst at 320 Hz; EEGNet is the most stable at the lower rates.
Test numbers are descriptive only and were not used for any decision.

## Limitations
- Labels are formula-derived from the same kind of resting recording used for calibration, so this measures agreement with the formula, not clinical focus.
- 10 validation and 9 test participants: differences of 1–2 MAE points are within noise.
- EEGMMIDB tasks include real movement; CalmSync users are seated. A shorter-than-dataset calibration was not tested.
- Convolution kernel sizes are in samples, so they change meaning with the sampling rate; only three learning rates were tried.

## Run
```bash
pip install -r ../../requirements.txt braindecode==2.1.0
cd experiments/experiment-04-focus-eeg-architectures
PYTHONPATH=src python -m focus_eeg.run all --raw /path/to/eegmmidb   # or one step at a time
cd tests && PYTHONPATH=../src python -m pytest -q .
```
`notebooks/run_on_colab.ipynb` does this on a Colab GPU and saves to Drive. Runs are idempotent: re-running resumes.

## Files
| Path | Content |
|---|---|
| `config/experiment.yaml` | the only Experiment 4 settings |
| `src/focus_eeg/` | `data`, `models`, `train`, `stats`, `b2` (pipeline), `report_b2`, `run` (CLI) |
| `tests/` | unit and end-to-end tests |
| `results/report_b2.md` | final report |
| `results/selection_b2.json`, `validation_all_runs.csv` | validation selection |
| `results/final_b2/` | test metrics, predictions, figures, frozen checkpoint info |
| `results/runs/` | per-run checkpoints, histories, validation predictions |
| `results/data_checks.json`, `baseline_window_check.csv`, `environment.json`, `config_resolved.yaml`, `exp4_log.txt` | provenance |
