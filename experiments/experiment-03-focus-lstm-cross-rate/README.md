# Experiment 3: cross-rate robustness of an LSTM Focus model

One LSTM is trained on raw 160 Hz Fp1/Fp2 (PhysioNet EEGMMIDB) to imitate the CalmSync Focus formula, then tested unchanged at 160, 100, 80 and 320 Hz.

**Result:** the model is only slightly better than a constant guess (MAE 21.5 vs 24.2), so the accuracy comparison is inconclusive. Average error rises by 0.4 to 2.3 points at other rates (intervals include zero), while individual predictions move by 5 to 9 points.

- [Full report](results/report.md)
- `config/experiment.yaml` configuration; `src/focus_lstm/` pipeline; `tests/` 23 tests; `notebooks/run_on_colab.ipynb`
- `results/` metrics, predictions, labels, paired manifest, checkpoint, figures

Reuses Experiment 1's feature definitions and resampler and Experiment 2's EDF reader and upsampler, all unchanged.

## Additional compact model

A 1-layer, 32-unit LSTM was added on the same windows, labels and split (`src/focus_lstm/compact.py`, outputs in `results/compact/`). Its validation MAE is worse (21.4 vs 20.0), test differences are not clear, and its predictions move less across rates. The conclusion stays inconclusive. See "Additional compact LSTM comparison" in the report.

```bash
PYTHONPATH=src python -m focus_lstm.compact --orig results --out results/compact
```
It reads `results/` without changing it, re-cuts windows from the existing manifest (downloading the task recordings if absent) and checks that the original checkpoint reproduces its saved predictions before training.
