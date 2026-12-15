# Experiment 3: sampling-rate robustness of LSTM Focus models

## 1. Objective

Can an LSTM trained on raw 160 Hz EEG keep its Focus predictions when the same EEG windows are supplied at 100, 80 and 320 Hz? Two LSTM configurations (LSTM 1 and LSTM 2, below) are trained at 160 Hz only and evaluated, unchanged, at all four rates. The second, smaller configuration tests whether model size affects generalisation and sensitivity to the input sampling rate.

## 2. Experimental design

- **Data:** PhysioNet EEGMMIDB v1.0.0 (native 160 Hz), raw Fp1 and Fp2. Baseline run R01; task runs R03–R14 (EEG only).
- **Target:** CalmSync Focus score (0–100), computed from eight engineered EEG features against each participant's own resting baseline. The features generate the target only; the LSTMs receive raw EEG only. Each window's target is computed once from the 160 Hz signal and reused at every rate.
- **Windows:** 4 s with a 2 s step; identical start times at every rate (640, 400, 320 and 1280 samples at 160, 100, 80 and 320 Hz). 100 and 80 Hz are anti-aliased downsamples; 320 Hz is polyphase interpolation.
- **Participants:** 64 of 109 met the quality criteria. The split is by participant: 45 train, 10 validation, 9 test (4,851 test windows).

## 3. Models

An LSTM is a recurrent neural network that reads a sequence step by step and keeps a memory of it. Here it reads the two raw EEG channels over a four-second window and outputs one Focus prediction. Hidden units set the size of its internal memory; extra layers add depth.

| Model | Architecture | Parameters | Meaning | Best validation MAE (epoch) |
|---|---|---|---|---|
| LSTM 1 | 2 layers, 64 hidden units | 54,849 | Larger, deeper | 20.01 (1) |
| LSTM 2 | 1 layer, 32 hidden units | 6,721 | Smaller, simpler | 21.39 (5) |

Same input, training procedure, data, split and seed for both; neither is presumed better. Early stopping and checkpoint selection use validation MAE only.

## 4. Key findings

Test MAE in Focus points (nine test participants; a constant guess scores 24.22), and mean absolute prediction change relative to 160 Hz:

| Input rate | MAE, LSTM 1 | MAE, LSTM 2 | Prediction change, LSTM 1 | Prediction change, LSTM 2 |
|---|---|---|---|---|
| 160 Hz | 21.54 | 21.22 | – | – |
| 100 Hz | 21.92 | 21.19 | 5.03 | 3.11 |
| 80 Hz | 22.17 | 21.12 | 6.52 | 4.37 |
| 320 Hz | 23.82 | 22.60 | 8.85 | 4.74 |

- Aggregate MAE changes little between 160, 100 and 80 Hz and is highest at 320 Hz for both models; the intervals are wide and mostly include zero.
- Individual predictions do move with sampling rate. LSTM 2's predictions move less at every altered rate.
- LSTM 2 has fewer parameters and overfits more slowly, but its validation MAE is not better and its test MAE advantage is not statistically clear.

## 5. Interpretation

Sampling-rate changes affect individual Focus predictions even where aggregate error changes little, and the smaller LSTM showed smaller shifts. Predictive performance is limited (pooled correlation about 0.33–0.39, R² near zero, large participant-level offsets) and only nine participants were tested, so the results do not establish accurate Focus prediction or sampling-rate equivalence. See [`results/report.md`](results/report.md), section 7.

## 6. Limitations

Focus is a formula-derived proxy, not validated ground truth, transferred from a different headset. Evaluation is calibration-assisted (labels use each participant's own resting baseline, which the models never see). Nine test participants, one seed and one split. 320 Hz is interpolation and adds no information; 80 Hz cannot represent frequencies above 40 Hz. Details: [report, section 8](results/report.md).

## 7. Reproducibility

| Content | Location |
|---|---|
| Full methodology, results and interpretation | [`results/report.md`](results/report.md) |
| Configuration | [`config/experiment.yaml`](config/experiment.yaml) |
| Code | [`src/focus_lstm/`](src/focus_lstm) (`run.py` trains LSTM 1; `compact.py` trains LSTM 2) |
| Tests (26) | [`tests/`](tests) |
| LSTM 1 outputs | [`results/`](results) (checkpoint, history, predictions, metrics, labels, manifests, [`figures/`](results/figures)) |
| LSTM 2 outputs and comparison | [`results/compact/`](results/compact) (including [`figures/`](results/compact/figures)) |

File names were kept unchanged: LSTM 1 files are unlabelled or called "original", LSTM 2 files are called "compact". Commands to reproduce are in [report, section 10](results/report.md). The EEG recordings are downloaded from PhysioNet and are not stored in the repository. The notebook `notebooks/run_on_colab.ipynb` wraps the LSTM 1 commands; it was edited after the run and has not been re-executed in its final form.
