# Experiment 3: sampling-rate robustness of an LSTM Focus model

## 1. Objective

Can an LSTM trained on raw 160 Hz EEG keep its Focus predictions when the same EEG windows are supplied at 100, 80 and 320 Hz? One model is trained at 160 Hz only and evaluated unchanged at all four rates. A second, smaller LSTM tests whether model capacity affects predictive performance and sensitivity to the input sampling rate.

## 2. Experimental design

- **Data:** PhysioNet EEGMMIDB v1.0.0 (160 Hz), raw Fp1 and Fp2. Baseline run R01; task runs R03–R14 (EEG only).
- **Target:** CalmSync Focus score (0–100), computed from eight engineered EEG features against each participant's own resting baseline. The features generate the target only; the LSTMs receive raw EEG only. Each window's label is computed once at 160 Hz and reused at every rate.
- **Windows:** 4 s with a 2 s step; identical start times at every rate (640, 400, 320 and 1280 samples at 160, 100, 80 and 320 Hz). 100 and 80 Hz are anti-aliased downsamples; 320 Hz is polyphase interpolation.
- **Participants:** 64 of 109 met the quality criteria; the split is by participant: 45 train, 10 validation, 9 test (4,851 test windows).

## 3. Models

| | Reference LSTM | Compact LSTM |
|---|---|---|
| LSTM layers / hidden units | 2 / 64 | 1 / 32 |
| Parameters | 54,849 | 6,721 |
| Dropout, training rate | 0.2, 160 Hz | 0.2, 160 Hz |
| Best validation MAE (epoch) | 20.01 (1) | 21.39 (5) |

Identical training procedure, data, split and seed; early stopping and checkpoint selection use validation MAE only.

## 4. Key findings

Test MAE in Focus points (nine test participants; a constant guess scores 24.22) and mean absolute prediction change relative to 160 Hz:

| Rate | MAE reference | MAE compact | Prediction change reference | Prediction change compact |
|---|---|---|---|---|
| 160 Hz | 21.54 | 21.22 | – | – |
| 100 Hz | 21.92 | 21.19 | 5.0 | 3.1 |
| 80 Hz | 22.17 | 21.12 | 6.5 | 4.4 |
| 320 Hz | 23.82 | 22.60 | 8.8 | 4.7 |

- Aggregate MAE changes little between 160, 100 and 80 Hz and is highest at 320 Hz for both models; intervals are wide and mostly include zero.
- Individual predictions do move with sampling rate. The compact model's predictions move less at every altered rate.
- The compact model has fewer parameters and overfits more slowly, but its validation MAE is not better and its test MAE advantage is not statistically clear.

## 5. Interpretation

Sampling-rate changes affect individual Focus predictions even where aggregate error changes little, and a smaller model showed smaller shifts. Predictive performance is limited (pooled correlation about 0.33–0.39, R² near zero, large participant-level offsets), and only nine participants were tested. The results therefore do not establish accurate Focus prediction or sampling-rate equivalence. See [`results/report.md`](results/report.md), section F.

## 6. Limitations

Focus is a formula-derived proxy, not validated ground truth, transferred from a different headset. Evaluation is calibration-assisted (labels use each participant's own resting baseline, which the model never sees). Nine test participants, one seed and one split. 320 Hz is interpolation and adds no information; 80 Hz cannot represent frequencies above 40 Hz. Details: [report, section G](results/report.md).

## 7. Reproducibility

| Content | Location |
|---|---|
| Full methodology, results and interpretation | [`results/report.md`](results/report.md) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_lstm/`](src/focus_lstm) (`run.py` reference model; `compact.py` compact model) |
| Tests (26) | [`tests/`](tests) |
| Reference-model outputs | [`results/`](results): checkpoint, training history, predictions, metrics, labels, manifests, [`figures/`](results/figures) |
| Compact-model outputs and comparison | [`results/compact/`](results/compact), including [`figures/`](results/compact/figures) |

```bash
pip install -r ../../requirements.txt torch joblib pandas scipy
export PYTHONPATH=src
python -m focus_lstm.run all                                    # download, labels, train and evaluate the reference model
python -m focus_lstm.compact --orig results --out results/compact   # compact model; reads results/ without changing it
(cd tests && python -m pytest -q .)
```

The reported runs used a Tesla T4 on Google Colab (Python 3.13, PyTorch 2.14.1; see `results/environment.json`). `notebooks/run_on_colab.ipynb` wraps the reference-model commands; it was edited after the run and has not been re-executed in its final form. The EEG recordings are downloaded from PhysioNet and are not stored in the repository.
