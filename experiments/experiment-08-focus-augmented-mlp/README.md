# Experiment 8: two-stage MLP on augmented windows

This experiment tries to get the Focus error at 160 Hz as low as it will go without touching any definition. The eight features, the baseline step, the weights and the sigmoid are the CalmSync ones, the same as in Experiments 3 to 6. The only thing that changes is how the eight features are estimated: a small MLP does it instead of a fixed calculation.

## How it works

1. A 4 s window (2 channels, 160 Hz) is turned into a Welch spectrum from 1 to 45 Hz. Fixed, not learned.
2. An MLP reads the log power and the asinh-compressed linear power at each 1 Hz bin (180 numbers) and predicts the eight features. This is the only learned part.
3. The person's resting windows give a baseline (median and MAD) for each feature. Fixed.
4. Robust z-scores, the formula weights and the sigmoid turn the features into Focus, 0 to 100. Fixed.

The network is 180 -> 512 -> 256 -> 128 -> 8, with ReLU and 10 % dropout, about 258k parameters. Training uses Adam, a cosine schedule and a Huber loss on the features, and the checkpoint is picked on the validation participants.

### Augmentation

The eight features belong to a single window and don't need a baseline, so stage 1 can be trained on any window we can compute them for. At every training step we build new windows from real training windows:

- a blend of two windows,
- a channel swap,
- a sign flip per channel,
- time reversal,
- an amplitude change between 0.74 and 1.35.

The label of each new window comes from the exact torch version of the feature calculation (`featlayer.py`), which matches the numpy features of the earlier experiments to about 1e-15. Validation and test windows are never augmented.

### Models

Two variants, three seeds each, both with the network above. `mlp_loglin_big_long` trains for 10,000 steps. `mlp_big_weighted_long` trains for 16,000 steps and weights the loss by each feature's weight in the formula.

Data are as in Experiment 3: 64 participants, 4 s windows with a 2 s step, split 45 / 10 / 9 by participant.

## Results at 160 Hz

MAE in Focus points, lower is better.

| Model | Validation, mean of 3 seeds (sd) | Test, mean of 3 seeds (sd) | Test, best / worst seed |
|:--|--:|--:|:--|
| `mlp_loglin_big_long` | 3.43 (0.44) | 4.34 (0.77) | 3.50 / 5.01 |
| `mlp_big_weighted_long` | 3.25 (0.15) | 4.44 (1.27) | 3.65 / 5.91 |
| Experiment 6 two-stage model, no augmentation | - | about 7.4 to 7.8 | - |

Test error per seed:

| Seed | `mlp_loglin_big_long` | `mlp_big_weighted_long` |
|--:|--:|--:|
| 0 | 3.50 | 3.76 |
| 1 | 5.01 | 5.91 |
| 2 | 4.51 | 3.65 |

The number to quote is the three-seed mean, about 4.3 to 4.4. The best seed (3.5) is just the luckiest one. The weighted loss does not beat the plain one on test, so the plain model is the simpler thing to report.

### Other sampling rates

The models were trained at 160 Hz only. For this table the test windows are resampled to the given rate with an ideal FFT filter and then brought back to 160 Hz before the model sees them (60 windows per test participant, mean of 3 seeds).

| Model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|:--|--:|--:|--:|--:|
| `mlp_loglin_big_long` | 7.51 | 4.39 | 4.38 | 4.38 |
| `mlp_big_weighted_long` | 6.57 | 4.21 | 4.21 | 4.21 |

Down to 100 Hz nothing changes, and at 80 Hz the error goes up because the 40 to 45 Hz part of the spectrum is gone. This only measures what the filtering removes. Because the signal goes back to 160 Hz before the features are computed, it says nothing about how the features themselves behave when they are computed at the lower rate (wavelet entropy in particular does change). Experiment 5 covers that.

## Limits

- The formula supplies the labels of the augmented windows. That is also how the original training labels were made, but it means the extra data are not independent ground truth, and some of them (blends, time reversal) are not real EEG.
- There is no run without augmentation yet. This run also changed the input, the network size, the training length and the loss compared with Experiment 6, so the improvement can't be credited to augmentation alone.
- Seeds differ by up to 2.3 points on test, and the test set is 9 participants. Those participants were also used for evaluation in Experiments 3 to 6 and earlier rounds of this work.
- Wavelet entropy is the feature the network predicts worst, since it comes from the time signal and not from the spectrum.

## Files

| Path | Content |
|:--|:--|
| `src/focus_aug/featlayer.py` | exact differentiable feature layer (Welch, band powers, ratios, entropies) |
| `src/focus_aug/mlp.py` | augmentation, the MLP, training, test evaluation, summary |
| `src/focus_aug/run.py` | steps `prepare`, `check`, `train`, `final`, `report` |
| `config/experiment.yaml` | variants, seeds, training settings |
| `results/exported_*.csv` | validation per seed, test per seed and summary, exported from the Colab run |
| `tests/test_exp8.py` | torch layer against numpy, augmentation, a small end-to-end run |

The exported tables come from the Colab run of the same code in Experiment X (round 3). Checkpoints and logs are on Google Drive.

## Running it

```
pip install -r ../../requirements.txt   # plus torch
cd experiments/experiment-08-focus-augmented-mlp
PYTHONPATH=src python -m focus_aug.run all --raw <ds_raw> --work <work> --results results
```

Roughly 2 hours on a CPU runtime for the 6 models. The test set is evaluated once, in `final`.
