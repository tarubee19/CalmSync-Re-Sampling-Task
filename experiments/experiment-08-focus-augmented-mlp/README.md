# Experiment 8: two-stage MLP trained on augmented windows

**Goal.** Lower the Focus error at 160 Hz without changing any definition. The Focus score, its eight features, the baseline step and the
weights are the CalmSync ones, exactly as in Experiments 3 to 6. Only the way the features are estimated by a model changes.

## What was done

| Step | What happens | Learned? |
|:--|:--|:--|
| 1 | A 4 s window (2 channels, 160 Hz) gives its Welch spectrum, 1 to 45 Hz | no |
| 2 | An MLP reads log power and linear (asinh) power at each 1 Hz bin and predicts the eight features | yes |
| 3 | Features of the person's resting windows give a baseline (median and MAD) | no |
| 4 | Robust z-scores, the fixed weights and the sigmoid give Focus (0 to 100) | no |

**Augmentation.** The eight features belong to one window and need no baseline, so stage 1 can be trained on any window. At every training step
new windows are made from real training windows: a blend of two windows, a channel swap, sign flips, time reversal, and an amplitude change of
0.74 to 1.35. Each new window gets its label from the exact torch feature layer (`featlayer.py`), which equals the numpy features of the earlier
experiments to about 1e-15. The formula is not touched. Validation and test windows are never augmented. The checkpoint is chosen on validation
participants only.

Two models were trained, each with 3 seeds. Both use a 512-256-128 network. `mlp_loglin_big_long` trains for 10,000 steps.
`mlp_big_weighted_long` trains for 16,000 steps with the loss weighted by each feature's weight in the formula.

Data are as in Experiment 3: 64 participants, 4 s windows with a 2 s step, split 45 / 10 / 9 by participant (train / validation / test).

## Results at 160 Hz (MAE in Focus points, lower is better)

| Model | Validation, mean of 3 seeds (sd) | Test, mean of 3 seeds (sd) | Test, best and worst seed | Test, entropies from the exact layer |
|:--|--:|--:|:--|--:|
| `mlp_loglin_big_long` | 3.43 (0.44) | 4.34 (0.77) | 3.50 and 5.01 | 3.91 |
| `mlp_big_weighted_long` | 3.25 (0.15) | 4.44 (1.27) | 3.65 and 5.91 | 3.97 |
| Experiment 6 two-stage model, no augmentation | - | about 7.4 to 7.8 | - | - |

Per seed (test, 160 Hz, deployed):

| Seed | `mlp_loglin_big_long` | `mlp_big_weighted_long` |
|--:|--:|--:|
| 0 | 3.50 | 3.76 |
| 1 | 5.01 | 5.91 |
| 2 | 4.51 | 3.65 |

The honest figure is the three-seed mean, about 4.3 to 4.4. The best single seed (3.5) should not be quoted as the result.

**Other sampling rates** (trained at 160 Hz only; test participants, 60 windows each; mean of 3 seeds). A window is resampled to the rate with an
ideal FFT filter and brought back to 160 Hz before the model sees it, so this shows the information lost by the filtering. It does not show
what happens when features are computed natively at that rate.

| Model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|:--|--:|--:|--:|--:|
| `mlp_loglin_big_long` | 7.51 | 4.39 | 4.38 | 4.38 |
| `mlp_big_weighted_long` | 6.57 | 4.21 | 4.21 | 4.21 |

## What this does and does not show

- The model gets about half the error of the earlier two-stage model (4.3 to 4.4 against 7.4 to 7.8), with the same stage 2 and no definition changed.
- Wavelet entropy is the hardest feature to predict, because it comes from the time signal and not from the spectrum. Taking both entropies
  from the exact layer lowers the test error to about 3.9 to 4.0.
- Labels of augmented windows come from the formula's own feature calculation. That is how the training labels were made in the first
  place, but it means augmented data are not independent ground truth. Some augmented windows (mixtures, time reversal) are not real EEG.
- **Not yet tested:** the same model without augmentation. This run also changed the input, the network size, the training length and the loss,
  so the gain cannot yet be credited to augmentation alone.
- Test error varies by up to 2.3 points between seeds, and the test set has 9 participants. The test participants were also used for evaluation in
  Experiments 3 to 6 and in earlier rounds of this work.
- Down to 100 Hz the error stays the same. At 80 Hz it rises to 6.6 to 7.5, because the 40 to 45 Hz part of the spectrum is lost.

## Files

| Path | Content |
|:--|:--|
| `src/focus_aug/featlayer.py` | the exact differentiable feature layer (Welch, band powers, ratios, entropies) |
| `src/focus_aug/mlp.py` | augmentation, the MLP, training, test evaluation, summary |
| `src/focus_aug/run.py` | steps `prepare`, `check`, `train`, `final`, `report` |
| `config/experiment.yaml` | the two variants, seeds and training settings |
| `results/exported_*.csv` | tables exported from the Colab run (validation per seed, test per seed, summary) |
| `tests/test_exp8.py` | the torch layer against numpy, augmentation, a small end-to-end run |

The exported tables come from the Colab run of the same code in Experiment X (round 3). Checkpoints and logs are kept on Google Drive.

## Run

```
pip install -r ../../requirements.txt   # plus torch
cd experiments/experiment-08-focus-augmented-mlp
PYTHONPATH=src python -m focus_aug.run all --raw <ds_raw> --work <work> --results results
```

About 2 hours on a CPU runtime for 6 models. The test set is evaluated once, in `final`.
