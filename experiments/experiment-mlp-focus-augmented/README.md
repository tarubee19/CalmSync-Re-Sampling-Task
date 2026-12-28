# Two-stage MLP with augmented training windows

Predicts the CalmSync Focus score (0 to 100) at 160 Hz from two forehead channels (Fp1, Fp2). The Focus formula, its eight features, the baseline step, the weights and the sigmoid are the CalmSync definitions, unchanged. A multi-layer perceptron (MLP) estimates the eight features from the window's spectrum, and the fixed formula turns them into Focus. Training windows are augmented, and the extra windows are labelled with the exact feature calculation.

## Pipeline

1. **Window to spectrum.** A 4 s window (640 samples per channel at 160 Hz, step 2 s) is converted to a Welch spectrum (see below), keeping 1 to 45 Hz. That is 45 values per channel, 90 in total.
2. **Input.** Two views of the 90 values are stacked, giving 180 inputs: the log power and the compressed linear power. Both are standardised with training-set statistics.
3. **MLP.** Predicts the eight features: EI, TBR, MWI, alpha, beta, theta, spectral entropy and wavelet entropy.
4. **Formula.** The person's resting windows give a baseline (median and MAD) for each feature. Robust z-scores, the fixed weights and the sigmoid give Focus.

Only step 3 is learned.

### Welch spectrum

For each channel of a 4 s window:

1. Cut the window into 1 s pieces (160 samples), each starting 0.5 s after the previous one. This gives 7 overlapping pieces.
2. Multiply each piece by a Hann window to avoid edge artefacts.
3. Apply the FFT to each piece and square the magnitude. A 1 s piece gives power at every 1 Hz.
4. Average the 7 power values at each frequency.
5. Keep 1 to 45 Hz.

Example at 10 Hz. The seven pieces give powers 40, 52, 45, 38, 60, 48 and 41. The Welch value at 10 Hz is their mean, 46.3. A single piece can be off by 40 % or more, and the average is far steadier. The same procedure, with the same segment length, is used by the CalmSync definition for the band powers, so the network starts from the same kind of spectrum the formula uses.

### Log and linear inputs

Each spectrum value P enters the network twice:

| View | Formula | For P = 46.3 | Purpose |
|:--|:--|--:|:--|
| Log power | log10(P) | 1.67 | Spectral power spans several orders of magnitude. The log makes a weak 40 Hz component as visible as a strong 10 Hz one. |
| Compressed linear power | asinh(P / 10) | 2.24 | Keeps the actual size of large peaks, which the band powers depend on, without letting them dominate. |

Log alone reached a validation MAE of 5.51. Log plus linear reached 5.33 in the same setup.

## Network and training

| Item | Setting |
|:--|:--|
| Layers | 180, 512, 256, 128, 8 (Linear, ReLU, dropout 0.1) |
| Parameters | about 258,000 |
| Targets | the eight features in a standardised (asinh) space, converted back to real feature values |
| Optimiser | Adam, learning rate 0.002, weight decay 1e-5, cosine schedule |
| Batch | 512 |
| Loss | Huber (delta 1) on the transformed features, gradient clipping at 1.0 |
| Model selection | validation MAE every 500 steps, best checkpoint kept |

Two variants were trained, three seeds each. `mlp_loglin_big_long` runs 10,000 steps with an unweighted loss. `mlp_big_weighted_long` runs 16,000 steps with each feature's loss multiplied by its weight in the formula (roughly beta 2.0, EI 1.7, TBR 1.4, MWI 0.8, alpha 0.8, spectral entropy 0.7, wavelet entropy 0.6, theta 0.25).

## Augmentation

The eight features of a window depend only on that window, so stage 1 can be trained on any window the features can be computed for. At every training step new windows are made from real training windows:

| Transform | Detail |
|:--|:--|
| Blend | a x window A + sqrt(1 - a^2) x window B, with a drawn from 0.5 to 1 |
| Channel swap | Fp1 and Fp2 exchanged |
| Sign flip | each channel multiplied by -1 at random |
| Time reversal | window played backwards |
| Amplitude | scaled by a factor from 0.74 to 1.35 |

Labels come from the exact torch implementation of the feature calculation (`featlayer.py`), which matches the numpy features to about 1e-15. Validation and test windows are never augmented.

## Data

PhysioNet EEG Motor Movement/Imagery: 64 of 109 subjects pass quality control. Windows are 4 s with a 2 s step. Participants are split 45 / 10 / 9 into train, validation and test. Labels are the formula's Focus values with each person's baseline taken from their resting recording. Models are trained at 160 Hz only.

## Results (MAE in Focus points, lower is better)

At 160 Hz:

| Model | Validation, mean of 3 seeds (sd) | Test, mean of 3 seeds (sd) | Test, best / worst seed |
|:--|--:|--:|:--|
| `mlp_loglin_big_long` | 3.43 (0.44) | 4.34 (0.77) | 3.50 / 5.01 |
| `mlp_big_weighted_long` | 3.25 (0.15) | 4.44 (1.27) | 3.65 / 5.91 |
| Earlier two-stage model, no augmentation | - | about 7.4 to 7.8 | - |

Test MAE per seed:

| Seed | `mlp_loglin_big_long` | `mlp_big_weighted_long` |
|--:|--:|--:|
| 0 | 3.50 | 3.76 |
| 1 | 5.01 | 5.91 |
| 2 | 4.51 | 3.65 |

The three-seed mean, about 4.3 to 4.4, is the result. The two variants are not distinguishable on test.

At other sampling rates (models trained at 160 Hz only; test windows are resampled to the rate with an ideal FFT filter and brought back to 160 Hz before the model; 60 windows per test participant; mean of 3 seeds):

| Model | 80 Hz | 100 Hz | 160 Hz | 320 Hz |
|:--|--:|--:|--:|--:|
| `mlp_loglin_big_long` | 7.51 | 4.39 | 4.38 | 4.38 |
| `mlp_big_weighted_long` | 6.57 | 4.21 | 4.21 | 4.21 |

The error is unchanged down to 100 Hz and rises at 80 Hz, where the 40 to 45 Hz part of the spectrum is lost. This table measures the information removed by filtering. It does not measure how the features behave when computed natively at the lower rate, and wavelet entropy in particular changes with the sampling rate.

## Limitations

- Augmented labels come from the formula's own feature calculation, so the extra data are not independent ground truth. Blends and time-reversed windows are not real EEG.
- No run without augmentation exists yet. The earlier two-stage model also differs in input, size, training length and loss, so the improvement cannot be attributed to augmentation alone.
- Test MAE varies by up to 2.3 points between seeds, and the test set is 9 participants.
- Wavelet entropy is the feature predicted least accurately, since it is computed from the time signal and not from the spectrum.

## Files

| Path | Content |
|:--|:--|
| `src/focus_aug/featlayer.py` | exact differentiable feature layer (Welch, band powers, ratios, entropies) |
| `src/focus_aug/mlp.py` | augmentation, MLP, training, test evaluation, summary |
| `src/focus_aug/run.py` | steps `prepare`, `check`, `train`, `final`, `report` |
| `config/experiment.yaml` | variants, seeds, training settings |
| `results/exported_*.csv` | validation per seed, test per seed and summary |
| `tests/test_exp8.py` | torch layer against numpy, augmentation, small end-to-end run |

The code reuses the data, preprocessing and feature code of Experiments 3 to 6, which must be present in the repository.

## Running

```
pip install -r ../../requirements.txt   # plus torch
cd experiments/experiment-mlp-focus-augmented
PYTHONPATH=src python -m focus_aug.run all --raw <ds_raw> --work <work> --results results
```

About 2 hours on a CPU runtime for the 6 models. The test set is evaluated once, in `final`.
