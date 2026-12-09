# Multi-sampling-rate run report — run 20261209T064627Z

- **Run status: COMPLETE**
- Origin: colab; generated 2026-12-09T07:58:09+00:00
- Run folder: `results/runs/20261209T064627Z/`
- Plan and pre-registered criteria: `analysis_plan.md`; configs copied into this run folder.
- Resampling a 500 Hz recording is not equivalent to acquiring at a lower rate on a device.

## 1. Steps

| step        | status   |
|:------------|:---------|
| environment | ok       |
| code_tests  | ok       |
| reverify    | ok       |
| qc          | ok       |
| extract     | ok       |
| peak        | ok       |
| retest      | ok       |
| analysis    | ok       |
| figures     | ok       |

Code tests (synthetic): 52 tests, 0 failures, 0 errors.

## 2. Data

- Session 1: 50 recordings; QC re-run reproduces the QC decisions: True; excluded from primary: sub-04_eyesopen.

- Windows per recording: [144]; flagged windows (excluded from primary analysis, same at every rate): 217 of 7200.

- Test–retest (sessions 2 and 3): 100 recordings; decisions {'retain': 68, 'retain_with_window_flags': 32}.

## 3. Classification counts

**primary**

| track   |   fs |   stable |   changed |   degraded |   unavailable |
|:--------|-----:|---------:|----------:|-----------:|--------------:|
| A       |   80 |       22 |         2 |          1 |             9 |
| A       |  100 |       31 |         3 |          0 |             0 |
| A       |  128 |       31 |         3 |          0 |             0 |
| A       |  242 |       32 |         2 |          0 |             0 |
| B       |   80 |       31 |         1 |          0 |             2 |
| B       |  100 |       31 |         1 |          0 |             2 |
| B       |  128 |       31 |         1 |          0 |             2 |
| B       |  242 |       32 |         0 |          0 |             2 |

**eyes_open**

| track   |   fs |   stable |   changed |   degraded |   unavailable |
|:--------|-----:|---------:|----------:|-----------:|--------------:|
| A       |   80 |       22 |         1 |          2 |             9 |
| A       |  100 |       31 |         1 |          2 |             0 |
| A       |  128 |       31 |         1 |          2 |             0 |
| A       |  242 |       32 |         1 |          1 |             0 |
| B       |   80 |       31 |         1 |          0 |             2 |
| B       |  100 |       31 |         1 |          0 |             2 |
| B       |  128 |       32 |         0 |          0 |             2 |
| B       |  242 |       32 |         0 |          0 |             2 |

## 4. Classification matrices (S/C/D rules in the plan)

### primary, Track A

| feature               | 242 Hz   | 128 Hz   | 100 Hz   | 80 Hz       |
|:----------------------|:---------|:---------|:---------|:------------|
| delta                 | stable   | stable   | stable   | stable      |
| theta                 | stable   | stable   | stable   | stable      |
| alpha                 | stable   | stable   | stable   | stable      |
| beta                  | stable   | stable   | stable   | stable      |
| low_beta              | stable   | stable   | stable   | stable      |
| high_beta             | stable   | stable   | stable   | stable      |
| gamma                 | stable   | stable   | stable   | unavailable |
| rel_delta             | stable   | stable   | stable   | unavailable |
| rel_theta             | stable   | stable   | stable   | unavailable |
| rel_alpha_avg         | stable   | stable   | stable   | unavailable |
| EI                    | stable   | stable   | stable   | stable      |
| TBR                   | stable   | stable   | stable   | stable      |
| arousal               | stable   | stable   | stable   | stable      |
| MWI                   | stable   | stable   | stable   | unavailable |
| fatigue               | stable   | stable   | stable   | stable      |
| alpha_share           | stable   | stable   | stable   | stable      |
| theta_alpha           | stable   | stable   | stable   | stable      |
| low_high_beta         | stable   | stable   | stable   | stable      |
| high_beta_share       | stable   | stable   | stable   | unavailable |
| stress_index          | stable   | stable   | stable   | stable      |
| FAA                   | stable   | stable   | stable   | stable      |
| spectral_entropy_fp1  | stable   | stable   | stable   | unavailable |
| spectral_entropy_avg  | stable   | stable   | stable   | unavailable |
| wavelet_entropy_fp1   | changed  | changed  | changed  | changed     |
| wavelet_entropy_avg   | changed  | changed  | changed  | degraded    |
| rms_avg               | stable   | stable   | stable   | stable      |
| kurtosis_avg          | stable   | stable   | stable   | stable      |
| kurtosis_fp1          | stable   | stable   | stable   | stable      |
| hjorth_complexity_avg | stable   | changed  | changed  | changed     |
| coh_theta             | stable   | stable   | stable   | stable      |
| coh_alpha             | stable   | stable   | stable   | stable      |
| coh_beta              | stable   | stable   | stable   | stable      |
| theta_c               | stable   | stable   | stable   | stable      |
| beta_c                | stable   | stable   | stable   | unavailable |

### primary, Track B

| feature               | 242 Hz      | 128 Hz      | 100 Hz      | 80 Hz       |
|:----------------------|:------------|:------------|:------------|:------------|
| delta                 | stable      | stable      | stable      | stable      |
| theta                 | stable      | stable      | stable      | stable      |
| alpha                 | stable      | stable      | stable      | stable      |
| beta                  | stable      | stable      | stable      | stable      |
| low_beta              | stable      | stable      | stable      | stable      |
| high_beta             | stable      | stable      | stable      | stable      |
| gamma                 | unavailable | unavailable | unavailable | unavailable |
| rel_delta             | stable      | stable      | stable      | stable      |
| rel_theta             | stable      | stable      | stable      | stable      |
| rel_alpha_avg         | stable      | stable      | stable      | stable      |
| EI                    | stable      | stable      | stable      | stable      |
| TBR                   | stable      | stable      | stable      | stable      |
| arousal               | stable      | stable      | stable      | stable      |
| MWI                   | stable      | stable      | stable      | stable      |
| fatigue               | stable      | stable      | stable      | stable      |
| alpha_share           | stable      | stable      | stable      | stable      |
| theta_alpha           | stable      | stable      | stable      | stable      |
| low_high_beta         | stable      | stable      | stable      | stable      |
| high_beta_share       | stable      | stable      | stable      | stable      |
| stress_index          | stable      | stable      | stable      | stable      |
| FAA                   | stable      | stable      | stable      | stable      |
| spectral_entropy_fp1  | stable      | stable      | stable      | stable      |
| spectral_entropy_avg  | stable      | stable      | stable      | stable      |
| wavelet_entropy_fp1   | stable      | stable      | stable      | stable      |
| wavelet_entropy_avg   | stable      | stable      | stable      | stable      |
| rms_avg               | stable      | stable      | stable      | stable      |
| kurtosis_avg          | stable      | stable      | stable      | stable      |
| kurtosis_fp1          | stable      | stable      | stable      | stable      |
| hjorth_complexity_avg | stable      | changed     | changed     | changed     |
| coh_theta             | stable      | stable      | stable      | stable      |
| coh_alpha             | stable      | stable      | stable      | stable      |
| coh_beta              | stable      | stable      | stable      | stable      |
| theta_c               | stable      | stable      | stable      | stable      |
| beta_c                | unavailable | unavailable | unavailable | unavailable |

### eyes_open, Track A

| feature               | 242 Hz   | 128 Hz   | 100 Hz   | 80 Hz       |
|:----------------------|:---------|:---------|:---------|:------------|
| delta                 | stable   | stable   | stable   | stable      |
| theta                 | stable   | stable   | stable   | stable      |
| alpha                 | stable   | stable   | stable   | stable      |
| beta                  | stable   | stable   | stable   | stable      |
| low_beta              | stable   | stable   | stable   | stable      |
| high_beta             | stable   | stable   | stable   | stable      |
| gamma                 | stable   | stable   | stable   | unavailable |
| rel_delta             | stable   | stable   | stable   | unavailable |
| rel_theta             | stable   | stable   | stable   | unavailable |
| rel_alpha_avg         | stable   | stable   | stable   | unavailable |
| EI                    | stable   | stable   | stable   | stable      |
| TBR                   | stable   | stable   | stable   | stable      |
| arousal               | stable   | stable   | stable   | stable      |
| MWI                   | stable   | stable   | stable   | unavailable |
| fatigue               | stable   | stable   | stable   | stable      |
| alpha_share           | stable   | stable   | stable   | stable      |
| theta_alpha           | stable   | stable   | stable   | stable      |
| low_high_beta         | stable   | stable   | stable   | stable      |
| high_beta_share       | stable   | stable   | stable   | unavailable |
| stress_index          | stable   | stable   | stable   | stable      |
| FAA                   | stable   | stable   | stable   | stable      |
| spectral_entropy_fp1  | stable   | stable   | stable   | unavailable |
| spectral_entropy_avg  | stable   | stable   | stable   | unavailable |
| wavelet_entropy_fp1   | changed  | degraded | degraded | degraded    |
| wavelet_entropy_avg   | degraded | degraded | degraded | degraded    |
| rms_avg               | stable   | stable   | stable   | stable      |
| kurtosis_avg          | stable   | stable   | stable   | stable      |
| kurtosis_fp1          | stable   | stable   | stable   | stable      |
| hjorth_complexity_avg | stable   | changed  | changed  | changed     |
| coh_theta             | stable   | stable   | stable   | stable      |
| coh_alpha             | stable   | stable   | stable   | stable      |
| coh_beta              | stable   | stable   | stable   | stable      |
| theta_c               | stable   | stable   | stable   | stable      |
| beta_c                | stable   | stable   | stable   | unavailable |

### eyes_open, Track B

| feature               | 242 Hz      | 128 Hz      | 100 Hz      | 80 Hz       |
|:----------------------|:------------|:------------|:------------|:------------|
| delta                 | stable      | stable      | stable      | stable      |
| theta                 | stable      | stable      | stable      | stable      |
| alpha                 | stable      | stable      | stable      | stable      |
| beta                  | stable      | stable      | stable      | stable      |
| low_beta              | stable      | stable      | stable      | stable      |
| high_beta             | stable      | stable      | stable      | stable      |
| gamma                 | unavailable | unavailable | unavailable | unavailable |
| rel_delta             | stable      | stable      | stable      | stable      |
| rel_theta             | stable      | stable      | stable      | stable      |
| rel_alpha_avg         | stable      | stable      | stable      | stable      |
| EI                    | stable      | stable      | stable      | stable      |
| TBR                   | stable      | stable      | stable      | stable      |
| arousal               | stable      | stable      | stable      | stable      |
| MWI                   | stable      | stable      | stable      | stable      |
| fatigue               | stable      | stable      | stable      | stable      |
| alpha_share           | stable      | stable      | stable      | stable      |
| theta_alpha           | stable      | stable      | stable      | stable      |
| low_high_beta         | stable      | stable      | stable      | stable      |
| high_beta_share       | stable      | stable      | stable      | stable      |
| stress_index          | stable      | stable      | stable      | stable      |
| FAA                   | stable      | stable      | stable      | stable      |
| spectral_entropy_fp1  | stable      | stable      | stable      | stable      |
| spectral_entropy_avg  | stable      | stable      | stable      | stable      |
| wavelet_entropy_fp1   | stable      | stable      | stable      | stable      |
| wavelet_entropy_avg   | stable      | stable      | stable      | stable      |
| rms_avg               | stable      | stable      | stable      | stable      |
| kurtosis_avg          | stable      | stable      | stable      | stable      |
| kurtosis_fp1          | stable      | stable      | stable      | stable      |
| hjorth_complexity_avg | stable      | stable      | changed     | changed     |
| coh_theta             | stable      | stable      | stable      | stable      |
| coh_alpha             | stable      | stable      | stable      | stable      |
| coh_beta              | stable      | stable      | stable      | stable      |
| theta_c               | stable      | stable      | stable      | stable      |
| beta_c                | unavailable | unavailable | unavailable | unavailable |

## 5. Key features, eyes closed + tasks (recording level; log scale where `scale` = log)

| track   |   fs | feature               | class    | class_reason                       | scale   |   rel_change_pct |      bias |   loa_low |   loa_high |   pearson |   spearman |   r_win_median |   std_bias | near_threshold      |
|:--------|-----:|:----------------------|:---------|:-----------------------------------|:--------|-----------------:|----------:|----------:|-----------:|----------:|-----------:|---------------:|-----------:|:--------------------|
| A       |  242 | FAA                   | stable   |                                    | raw     |       nan        |  1.41e-06 | -1.23e-05 |   1.51e-05 |     1     |      1     |          1     |   1.28e-05 |                     |
| A       |  128 | FAA                   | stable   |                                    | raw     |       nan        | -1.08e-06 | -2.01e-05 |   1.8e-05  |     1     |      1     |          1     |   9.85e-06 |                     |
| A       |  100 | FAA                   | stable   |                                    | raw     |       nan        |  1.92e-06 | -8.98e-06 |   1.28e-05 |     1     |      1     |          1     |   1.75e-05 |                     |
| A       |   80 | FAA                   | stable   |                                    | raw     |       nan        | -3.77e-06 | -1.95e-05 |   1.2e-05  |     1     |      1     |          1     |   3.43e-05 |                     |
| A       |  242 | TBR                   | stable   |                                    | log     |         0.0327   |  0.000327 |  0.000236 |   0.000419 |     1     |      1     |          1     |   0.000792 |                     |
| A       |  128 | TBR                   | stable   |                                    | log     |         0.00143  |  1.43e-05 | -7.97e-05 |   0.000108 |     1     |      1     |          1     |   3.47e-05 |                     |
| A       |  100 | TBR                   | stable   |                                    | log     |        -0.00677  | -6.77e-05 | -0.000132 |  -3.18e-06 |     1     |      1     |          1     |   0.000164 |                     |
| A       |   80 | TBR                   | stable   |                                    | log     |         0.00227  |  2.27e-05 | -0.000108 |   0.000154 |     1     |      1     |          1     |   5.48e-05 |                     |
| A       |  242 | alpha                 | stable   |                                    | log     |         0.0418   |  0.000418 |  0.000331 |   0.000504 |     1     |      1     |          1     |   0.000569 |                     |
| A       |  128 | alpha                 | stable   |                                    | log     |         0.0539   |  0.000539 |  0.000425 |   0.000654 |     1     |      1     |          1     |   0.000735 |                     |
| A       |  100 | alpha                 | stable   |                                    | log     |         0.0187   |  0.000187 |  0.000106 |   0.000269 |     1     |      1     |          1     |   0.000256 |                     |
| A       |   80 | alpha                 | stable   |                                    | log     |         0.034    |  0.00034  |  0.000204 |   0.000477 |     1     |      1     |          1     |   0.000464 |                     |
| A       |  242 | beta                  | stable   |                                    | log     |         0.0355   |  0.000355 |  0.000275 |   0.000435 |     1     |      1     |          1     |   0.000706 |                     |
| A       |  128 | beta                  | stable   |                                    | log     |         0.0338   |  0.000338 |  0.000305 |   0.000371 |     1     |      1     |          1     |   0.000673 |                     |
| A       |  100 | beta                  | stable   |                                    | log     |         0.0211   |  0.000211 |  0.00015  |   0.000273 |     1     |      1     |          1     |   0.00042  |                     |
| A       |   80 | beta                  | stable   |                                    | log     |         0.0319   |  0.000319 |  0.000195 |   0.000444 |     1     |      1     |          1     |   0.000635 |                     |
| A       |  242 | beta_c                | stable   |                                    | raw     |       nan        | -3.93e-06 | -8.05e-05 |   7.27e-05 |     1     |      1     |          1     |   9.18e-06 |                     |
| A       |  128 | beta_c                | stable   |                                    | raw     |       nan        | -7.41e-06 | -5.74e-05 |   4.26e-05 |     1     |      1     |          1     |   1.73e-05 |                     |
| A       |  100 | beta_c                | stable   |                                    | raw     |       nan        |  0.0226   |  0.0128   |   0.0325   |     1     |      0.998 |          1     |   0.0527   |                     |
| A       |  242 | coh_alpha             | stable   |                                    | raw     |         3.3e-05  |  3.01e-07 | -2.65e-06 |   3.25e-06 |     1     |      1     |          1     |   3.58e-06 |                     |
| A       |  128 | coh_alpha             | stable   |                                    | raw     |         0.000444 |  3.18e-06 | -9.61e-07 |   7.32e-06 |     1     |      1     |          1     |   3.78e-05 |                     |
| A       |  100 | coh_alpha             | stable   |                                    | raw     |        -0.00026  | -1.79e-06 | -4.85e-06 |   1.28e-06 |     1     |      1     |          1     |   2.12e-05 |                     |
| A       |   80 | coh_alpha             | stable   |                                    | raw     |         0.000451 |  3.04e-06 | -3.72e-06 |   9.8e-06  |     1     |      1     |          1     |   3.62e-05 |                     |
| A       |  242 | delta                 | stable   |                                    | log     |         0.0157   |  0.000157 |  6.68e-05 |   0.000247 |     1     |      1     |          1     |   0.00026  |                     |
| A       |  128 | delta                 | stable   |                                    | log     |         0.0386   |  0.000386 |  0.000168 |   0.000604 |     1     |      1     |          1     |   0.000641 |                     |
| A       |  100 | delta                 | stable   |                                    | log     |         0.0234   |  0.000234 | -2.92e-05 |   0.000497 |     1     |      1     |          1     |   0.000389 |                     |
| A       |   80 | delta                 | stable   |                                    | log     |         0.0438   |  0.000438 |  9.87e-05 |   0.000777 |     1     |      1     |          1     |   0.000727 |                     |
| A       |  242 | gamma                 | stable   |                                    | log     |         0.049    |  0.00049  |  0.000436 |   0.000544 |     1     |      1     |          1     |   0.00124  |                     |
| A       |  128 | gamma                 | stable   |                                    | log     |         0.0458   |  0.000458 |  0.000404 |   0.000511 |     1     |      1     |          1     |   0.00116  |                     |
| A       |  100 | gamma                 | stable   |                                    | log     |        -3.11     | -0.0316   | -0.0456   |  -0.0175   |     1     |      0.998 |          0.999 |   0.08     |                     |
| A       |  242 | high_beta             | stable   |                                    | log     |         0.0356   |  0.000356 |  0.000249 |   0.000463 |     1     |      1     |          1     |   0.000661 |                     |
| A       |  128 | high_beta             | stable   |                                    | log     |         0.0286   |  0.000286 |  0.000235 |   0.000337 |     1     |      1     |          1     |   0.00053  |                     |
| A       |  100 | high_beta             | stable   |                                    | log     |         0.0184   |  0.000184 |  7.8e-05  |   0.000289 |     1     |      1     |          1     |   0.000341 |                     |
| A       |   80 | high_beta             | stable   |                                    | log     |         0.031    |  0.00031  |  0.000117 |   0.000503 |     1     |      1     |          1     |   0.000575 |                     |
| A       |  242 | hjorth_complexity_avg | stable   |                                    | log     |        -1.9      | -0.0192   | -0.0257   |  -0.0127   |     1     |      1     |          1     |   0.102    |                     |
| A       |  128 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |        -7.78     | -0.081    | -0.11     |  -0.0519   |     0.998 |      0.996 |          0.999 |   0.432    |                     |
| A       |  100 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |       -12.4      | -0.133    | -0.184    |  -0.0813   |     0.992 |      0.989 |          0.995 |   0.707    |                     |
| A       |   80 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |       -17.8      | -0.196    | -0.29     |  -0.102    |     0.97  |      0.969 |          0.984 |   1.04     | r_rec;rho_rec       |
| A       |  242 | kurtosis_avg          | stable   |                                    | raw     |       nan        |  1.06e-05 | -0.000537 |   0.000559 |     1     |      1     |          1     |   3e-05    |                     |
| A       |  128 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -0.000145 | -0.00208  |   0.00179  |     1     |      1     |          1     |   0.000409 |                     |
| A       |  100 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -0.000933 | -0.00652  |   0.00465  |     1     |      0.997 |          1     |   0.00263  |                     |
| A       |   80 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -0.00395  | -0.0168   |   0.00894  |     1     |      0.995 |          0.998 |   0.0111   |                     |
| A       |  242 | rel_alpha_avg         | stable   |                                    | log     |         0.0066   |  6.6e-05  | -3.03e-05 |   0.000162 |     1     |      1     |          1     |   0.000162 |                     |
| A       |  128 | rel_alpha_avg         | stable   |                                    | log     |         0.0122   |  0.000122 |  3.16e-05 |   0.000213 |     1     |      1     |          1     |   0.000299 |                     |
| A       |  100 | rel_alpha_avg         | stable   |                                    | log     |         0.108    |  0.00108  |  4.47e-05 |   0.00212  |     1     |      1     |          1     |   0.00265  |                     |
| A       |  242 | rms_avg               | stable   |                                    | log     |         0.0129   |  0.000129 |  5.9e-05  |   0.000199 |     1     |      1     |          1     |   0.000504 |                     |
| A       |  128 | rms_avg               | stable   |                                    | log     |         0.0119   |  0.000119 | -3.01e-06 |   0.00024  |     1     |      1     |          1     |   0.000464 |                     |
| A       |  100 | rms_avg               | stable   |                                    | log     |        -0.0716   | -0.000716 | -0.00156  |   0.000132 |     1     |      1     |          1     |   0.0028   |                     |
| A       |   80 | rms_avg               | stable   |                                    | log     |        -0.564    | -0.00566  | -0.0113   |   3.51e-05 |     1     |      0.998 |          1     |   0.0221   |                     |
| A       |  242 | spectral_entropy_avg  | stable   |                                    | raw     |         0.0064   |  4.04e-05 |  1.7e-05  |   6.39e-05 |     1     |      1     |          1     |   0.000643 |                     |
| A       |  128 | spectral_entropy_avg  | stable   |                                    | raw     |         0.00224  |  1.36e-05 | -2.14e-05 |   4.87e-05 |     1     |      1     |          1     |   0.000217 |                     |
| A       |  100 | spectral_entropy_avg  | stable   |                                    | raw     |        -0.206    | -0.00134  | -0.00231  |  -0.000371 |     1     |      1     |          1     |   0.0213   |                     |
| A       |  242 | theta                 | stable   |                                    | log     |         0.0681   |  0.000681 |  0.000647 |   0.000715 |     1     |      1     |          1     |   0.00149  |                     |
| A       |  128 | theta                 | stable   |                                    | log     |         0.0352   |  0.000352 |  0.000274 |   0.000429 |     1     |      1     |          1     |   0.000769 |                     |
| A       |  100 | theta                 | stable   |                                    | log     |         0.0144   |  0.000144 |  0.000112 |   0.000175 |     1     |      1     |          1     |   0.000314 |                     |
| A       |   80 | theta                 | stable   |                                    | log     |         0.0343   |  0.000343 |  0.000293 |   0.000393 |     1     |      1     |          1     |   0.000749 |                     |
| A       |  242 | theta_c               | stable   |                                    | raw     |       nan        |  0.000579 |  0.000539 |   0.00062  |     1     |      1     |          1     |   0.00185  |                     |
| A       |  128 | theta_c               | stable   |                                    | raw     |       nan        |  0.000108 | -3.75e-06 |   0.000219 |     1     |      1     |          1     |   0.000344 |                     |
| A       |  100 | theta_c               | stable   |                                    | raw     |       nan        | -1.42e-06 | -0.000111 |   0.000108 |     1     |      1     |          1     |   4.55e-06 |                     |
| A       |   80 | theta_c               | stable   |                                    | raw     |       nan        |  7.45e-05 | -4.99e-05 |   0.000199 |     1     |      1     |          1     |   0.000238 |                     |
| A       |  242 | wavelet_entropy_avg   | changed  | systematic_bias                    | raw     |        61.3      |  0.21     |  0.152    |   0.267    |     0.975 |      0.973 |          0.951 |   3.13     | rho_rec             |
| A       |  128 | wavelet_entropy_avg   | changed  | moderate_precision;systematic_bias | raw     |       116        |  0.395    |  0.327    |   0.463    |     0.931 |      0.945 |          0.907 |   5.91     | r_rec;rho_rec;r_win |
| A       |  100 | wavelet_entropy_avg   | changed  | moderate_precision;systematic_bias | raw     |       134        |  0.453    |  0.389    |   0.517    |     0.911 |      0.924 |          0.871 |   6.78     | r_rec;rho_rec;r_win |
| A       |   80 | wavelet_entropy_avg   | degraded | r_rec<0.9                          | raw     |       147        |  0.497    |  0.436    |   0.557    |     0.896 |      0.915 |          0.817 |   7.43     | r_rec;rho_rec       |
| B       |  242 | FAA                   | stable   |                                    | raw     |       nan        |  1.39e-06 | -1.24e-05 |   1.51e-05 |     1     |      1     |          1     |   1.27e-05 |                     |
| B       |  128 | FAA                   | stable   |                                    | raw     |       nan        | -1.09e-06 | -2.01e-05 |   1.79e-05 |     1     |      1     |          1     |   9.9e-06  |                     |
| B       |  100 | FAA                   | stable   |                                    | raw     |       nan        |  1.92e-06 | -8.99e-06 |   1.28e-05 |     1     |      1     |          1     |   1.75e-05 |                     |
| B       |   80 | FAA                   | stable   |                                    | raw     |       nan        | -3.77e-06 | -1.96e-05 |   1.2e-05  |     1     |      1     |          1     |   3.43e-05 |                     |
| B       |  242 | TBR                   | stable   |                                    | log     |         0.0328   |  0.000328 |  0.000236 |   0.00042  |     1     |      1     |          1     |   0.000793 |                     |
| B       |  128 | TBR                   | stable   |                                    | log     |         0.00156  |  1.56e-05 | -7.86e-05 |   0.00011  |     1     |      1     |          1     |   3.77e-05 |                     |
| B       |  100 | TBR                   | stable   |                                    | log     |        -0.00662  | -6.62e-05 | -0.000129 |  -3.32e-06 |     1     |      1     |          1     |   0.00016  |                     |
| B       |   80 | TBR                   | stable   |                                    | log     |         0.00224  |  2.24e-05 | -0.000107 |   0.000152 |     1     |      1     |          1     |   5.43e-05 |                     |
| B       |  242 | alpha                 | stable   |                                    | log     |         0.0418   |  0.000418 |  0.000331 |   0.000504 |     1     |      1     |          1     |   0.00057  |                     |
| B       |  128 | alpha                 | stable   |                                    | log     |         0.0539   |  0.000539 |  0.000425 |   0.000654 |     1     |      1     |          1     |   0.000735 |                     |
| B       |  100 | alpha                 | stable   |                                    | log     |         0.0187   |  0.000187 |  0.000106 |   0.000269 |     1     |      1     |          1     |   0.000256 |                     |
| B       |   80 | alpha                 | stable   |                                    | log     |         0.034    |  0.00034  |  0.000204 |   0.000477 |     1     |      1     |          1     |   0.000464 |                     |
| B       |  242 | beta                  | stable   |                                    | log     |         0.0355   |  0.000355 |  0.000274 |   0.000435 |     1     |      1     |          1     |   0.000704 |                     |
| B       |  128 | beta                  | stable   |                                    | log     |         0.0337   |  0.000337 |  0.000303 |   0.000371 |     1     |      1     |          1     |   0.000669 |                     |
| B       |  100 | beta                  | stable   |                                    | log     |         0.021    |  0.00021  |  0.00015  |   0.00027  |     1     |      1     |          1     |   0.000416 |                     |
| B       |   80 | beta                  | stable   |                                    | log     |         0.032    |  0.00032  |  0.000197 |   0.000443 |     1     |      1     |          1     |   0.000635 |                     |
| B       |  242 | coh_alpha             | stable   |                                    | raw     |         3.69e-05 |  3.25e-07 | -2.52e-06 |   3.17e-06 |     1     |      1     |          1     |   3.87e-06 |                     |
| B       |  128 | coh_alpha             | stable   |                                    | raw     |         0.000443 |  3.17e-06 | -9.48e-07 |   7.29e-06 |     1     |      1     |          1     |   3.77e-05 |                     |
| B       |  100 | coh_alpha             | stable   |                                    | raw     |        -0.00026  | -1.79e-06 | -4.85e-06 |   1.27e-06 |     1     |      1     |          1     |   2.13e-05 |                     |
| B       |   80 | coh_alpha             | stable   |                                    | raw     |         0.000452 |  3.06e-06 | -3.67e-06 |   9.78e-06 |     1     |      1     |          1     |   3.63e-05 |                     |
| B       |  242 | delta                 | stable   |                                    | log     |         0.0155   |  0.000155 |  6.65e-05 |   0.000243 |     1     |      1     |          1     |   0.000258 |                     |
| B       |  128 | delta                 | stable   |                                    | log     |         0.0381   |  0.000381 |  0.000167 |   0.000595 |     1     |      1     |          1     |   0.000634 |                     |
| B       |  100 | delta                 | stable   |                                    | log     |         0.0228   |  0.000228 | -2.89e-05 |   0.000485 |     1     |      1     |          1     |   0.000379 |                     |
| B       |   80 | delta                 | stable   |                                    | log     |         0.0436   |  0.000436 |  0.000108 |   0.000764 |     1     |      1     |          1     |   0.000725 |                     |
| B       |  242 | high_beta             | stable   |                                    | log     |         0.0355   |  0.000355 |  0.000247 |   0.000463 |     1     |      1     |          1     |   0.000658 |                     |
| B       |  128 | high_beta             | stable   |                                    | log     |         0.0283   |  0.000283 |  0.000231 |   0.000335 |     1     |      1     |          1     |   0.000524 |                     |
| B       |  100 | high_beta             | stable   |                                    | log     |         0.0181   |  0.000181 |  7.74e-05 |   0.000284 |     1     |      1     |          1     |   0.000335 |                     |
| B       |   80 | high_beta             | stable   |                                    | log     |         0.031    |  0.00031  |  0.000118 |   0.000503 |     1     |      1     |          1     |   0.000575 |                     |
| B       |  242 | hjorth_complexity_avg | stable   |                                    | log     |        -0.886    | -0.0089   | -0.0117   |  -0.00615  |     1     |      1     |          1     |   0.0505   |                     |
| B       |  128 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |        -3.78     | -0.0386   | -0.0505   |  -0.0267   |     1     |      0.999 |          1     |   0.219    | std_bias            |
| B       |  100 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |        -6.29     | -0.0649   | -0.0847   |  -0.0451   |     0.999 |      0.998 |          0.999 |   0.368    |                     |
| B       |   80 | hjorth_complexity_avg | changed  | systematic_bias                    | log     |        -9.78     | -0.103    | -0.134    |  -0.0721   |     0.997 |      0.996 |          0.997 |   0.583    |                     |
| B       |  242 | kurtosis_avg          | stable   |                                    | raw     |       nan        |  1.49e-05 | -0.000541 |   0.00057  |     1     |      1     |          1     |   4.15e-05 |                     |
| B       |  128 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -3.2e-05  | -0.00156  |   0.00149  |     1     |      0.999 |          1     |   8.92e-05 |                     |
| B       |  100 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -0.00013  | -0.00234  |   0.00208  |     1     |      0.999 |          1     |   0.000363 |                     |
| B       |   80 | kurtosis_avg          | stable   |                                    | raw     |       nan        | -0.000536 | -0.00566  |   0.00459  |     1     |      0.999 |          0.999 |   0.00149  |                     |
| B       |  242 | rel_alpha_avg         | stable   |                                    | log     |         0.00714  |  7.14e-05 | -2.48e-05 |   0.000168 |     1     |      1     |          1     |   0.000176 |                     |
| B       |  128 | rel_alpha_avg         | stable   |                                    | log     |         0.0126   |  0.000126 |  3.65e-05 |   0.000216 |     1     |      1     |          1     |   0.000312 |                     |
| B       |  100 | rel_alpha_avg         | stable   |                                    | log     |        -0.00247  | -2.47e-05 | -0.000119 |   6.94e-05 |     1     |      1     |          1     |   6.1e-05  |                     |
| B       |   80 | rel_alpha_avg         | stable   |                                    | log     |        -0.00601  | -6.01e-05 | -0.000206 |   8.58e-05 |     1     |      1     |          1     |   0.000149 |                     |
| B       |  242 | rms_avg               | stable   |                                    | log     |         0.0126   |  0.000126 |  5.58e-05 |   0.000196 |     1     |      1     |          1     |   0.000487 |                     |
| B       |  128 | rms_avg               | stable   |                                    | log     |         0.0164   |  0.000164 |  4.76e-05 |   0.00028  |     1     |      1     |          1     |   0.000633 |                     |
| B       |  100 | rms_avg               | stable   |                                    | log     |         0.00866  |  8.66e-05 | -5.59e-05 |   0.000229 |     1     |      1     |          1     |   0.000335 |                     |
| B       |   80 | rms_avg               | stable   |                                    | log     |         0.0168   |  0.000168 | -2.07e-05 |   0.000356 |     1     |      1     |          1     |   0.000649 |                     |
| B       |  242 | spectral_entropy_avg  | stable   |                                    | raw     |         0.00628  |  4.23e-05 |  1.76e-05 |   6.7e-05  |     1     |      1     |          1     |   0.000625 |                     |
| B       |  128 | spectral_entropy_avg  | stable   |                                    | raw     |         0.00225  |  1.47e-05 | -2.16e-05 |   5.09e-05 |     1     |      1     |          1     |   0.000217 |                     |
| B       |  100 | spectral_entropy_avg  | stable   |                                    | raw     |         0.000303 |  1.62e-06 | -3.95e-05 |   4.28e-05 |     1     |      1     |          1     |   2.39e-05 |                     |
| B       |   80 | spectral_entropy_avg  | stable   |                                    | raw     |        -0.00151  | -1.07e-05 | -6.46e-05 |   4.33e-05 |     1     |      1     |          1     |   0.000157 |                     |
| B       |  242 | theta                 | stable   |                                    | log     |         0.0681   |  0.000681 |  0.000647 |   0.000715 |     1     |      1     |          1     |   0.00149  |                     |
| B       |  128 | theta                 | stable   |                                    | log     |         0.0352   |  0.000352 |  0.000274 |   0.000429 |     1     |      1     |          1     |   0.000769 |                     |
| B       |  100 | theta                 | stable   |                                    | log     |         0.0144   |  0.000144 |  0.000112 |   0.000175 |     1     |      1     |          1     |   0.000314 |                     |
| B       |   80 | theta                 | stable   |                                    | log     |         0.0343   |  0.000343 |  0.000293 |   0.000393 |     1     |      1     |          1     |   0.000749 |                     |
| B       |  242 | theta_c               | stable   |                                    | raw     |       nan        |  0.00058  |  0.000541 |   0.00062  |     1     |      1     |          1     |   0.00186  |                     |
| B       |  128 | theta_c               | stable   |                                    | raw     |       nan        |  0.000111 |  2.89e-06 |   0.000219 |     1     |      1     |          1     |   0.000355 |                     |
| B       |  100 | theta_c               | stable   |                                    | raw     |       nan        |  2.99e-06 | -0.000102 |   0.000108 |     1     |      1     |          1     |   9.57e-06 |                     |
| B       |   80 | theta_c               | stable   |                                    | raw     |       nan        |  7.64e-05 | -4.29e-05 |   0.000196 |     1     |      1     |          1     |   0.000244 |                     |
| B       |  242 | wavelet_entropy_avg   | stable   |                                    | raw     |         0.00748  |  5.63e-05 |  1.88e-05 |   9.37e-05 |     1     |      1     |          1     |   0.000615 |                     |
| B       |  128 | wavelet_entropy_avg   | stable   |                                    | raw     |         0.000162 |  7.29e-07 | -2.67e-05 |   2.82e-05 |     1     |      1     |          1     |   7.97e-06 |                     |
| B       |  100 | wavelet_entropy_avg   | stable   |                                    | raw     |        -0.0011   | -8.6e-06  | -3.84e-05 |   2.12e-05 |     1     |      1     |          1     |   9.4e-05  |                     |
| B       |   80 | wavelet_entropy_avg   | stable   |                                    | raw     |        -0.00297  | -2.22e-05 | -6.63e-05 |   2.19e-05 |     1     |      1     |          1     |   0.000243 |                     |

Full tables: `analysis/feature_comparison_primary.csv`, `analysis/feature_comparison_by_condition.csv`, `analysis/participant_summary.csv`.

## 6. Sensitivity analyses: cells whose class changes

| sensitivity          | reference   | class_reference    | class_sensitivity   |
|:---------------------|:------------|:-------------------|:--------------------|
| all_windows          | primary     | 272 cells compared | 1 differ            |
| no_notch             | primary     | 272 cells compared | 0 differ            |
| without_sub10        | primary     | 272 cells compared | 1 differ            |
| eyes_open_incl_sub04 | eyes_open   | 272 cells compared | 1 differ            |
| eyes_open_no_notch   | eyes_open   | 272 cells compared | 0 differ            |

| sensitivity          | track   |   fs | feature             | class_reference   | class_sensitivity   | reason_reference   | reason_sensitivity                 |
|:---------------------|:--------|-----:|:--------------------|:------------------|:--------------------|:-------------------|:-----------------------------------|
| all_windows          | A       |   80 | wavelet_entropy_avg | degraded          | changed             | r_rec<0.9          | moderate_precision;systematic_bias |
| without_sub10        | A       |   80 | wavelet_entropy_avg | degraded          | changed             | r_rec<0.9          | moderate_precision;systematic_bias |
| eyes_open_incl_sub04 | A       |  242 | wavelet_entropy_avg | degraded          | changed             | rho_rec<0.9        | moderate_precision;systematic_bias |

## 7. Effect of the CalmSync 50 Hz notch at 500 Hz (with − without)

| track   | feature               |   rel_change_pct |      bias |   pearson |
|:--------|:----------------------|-----------------:|----------:|----------:|
| A       | delta                 |        -0.000402 | -4.02e-06 |         1 |
| A       | theta                 |        -0.00331  | -3.31e-05 |         1 |
| A       | alpha                 |        -0.0105   | -0.000105 |         1 |
| A       | beta                  |        -0.0735   | -0.000736 |         1 |
| A       | low_beta              |        -0.0333   | -0.000333 |         1 |
| A       | high_beta             |        -0.108    | -0.00108  |         1 |
| A       | gamma                 |        -0.673    | -0.00675  |         1 |
| A       | rel_delta             |         0.0311   |  0.000311 |         1 |
| A       | rel_theta             |         0.0313   |  0.000313 |         1 |
| A       | rel_alpha_avg         |         0.0253   |  0.000253 |         1 |
| A       | EI                    |        -0.0678   | -0.000678 |         1 |
| A       | TBR                   |         0.07     |  0.000699 |         1 |
| A       | arousal               |        -0.0705   | -0.000705 |         1 |
| A       | MWI                   |         0.00714  |  7.14e-05 |         1 |
| A       | fatigue               |         0.0671   |  0.000671 |         1 |
| A       | alpha_share           |         0.0135   |  0.000135 |         1 |
| A       | theta_alpha           |         0.00722  |  7.22e-05 |         1 |
| A       | low_high_beta         |         0.0751   |  0.000751 |         1 |
| A       | high_beta_share       |        -0.0695   | -0.000696 |         1 |
| A       | stress_index          |        -0.0635   | -0.000635 |         1 |
| A       | FAA                   |       nan        |  1.55e-07 |         1 |
| A       | spectral_entropy_fp1  |        -0.0379   | -0.000247 |         1 |
| A       | spectral_entropy_avg  |        -0.0388   | -0.000252 |         1 |
| A       | wavelet_entropy_fp1   |        -0.156    | -0.00053  |         1 |
| A       | wavelet_entropy_avg   |        -0.159    | -0.000541 |         1 |
| A       | rms_avg               |        -0.0172   | -0.000172 |         1 |
| A       | kurtosis_avg          |       nan        | -4.53e-05 |         1 |
| A       | kurtosis_fp1          |       nan        | -3.8e-05  |         1 |
| A       | hjorth_complexity_avg |        -0.135    | -0.00135  |         1 |
| A       | coh_theta             |         1.88e-06 |  1e-08    |         1 |
| A       | coh_alpha             |         2.23e-05 |  1.61e-07 |         1 |
| A       | coh_beta              |         5.47e-05 |  2.76e-07 |         1 |
| A       | theta_c               |       nan        | -3.07e-05 |         1 |
| A       | beta_c                |       nan        |  0.00407  |         1 |
| B       | delta                 |        -0.000404 | -4.04e-06 |         1 |
| B       | theta                 |        -0.00331  | -3.31e-05 |         1 |
| B       | alpha                 |        -0.0105   | -0.000105 |         1 |
| B       | beta                  |        -0.0731   | -0.000731 |         1 |
| B       | low_beta              |        -0.0333   | -0.000333 |         1 |
| B       | high_beta             |        -0.108    | -0.00108  |         1 |
| B       | rel_delta             |         0.0102   |  0.000102 |         1 |
| B       | rel_theta             |         0.00842  |  8.42e-05 |         1 |
| B       | rel_alpha_avg         |         0.00166  |  1.66e-05 |         1 |
| B       | EI                    |        -0.0673   | -0.000674 |         1 |
| B       | TBR                   |         0.0695   |  0.000695 |         1 |
| B       | arousal               |        -0.0701   | -0.000701 |         1 |
| B       | MWI                   |         0.00719  |  7.19e-05 |         1 |
| B       | fatigue               |         0.0666   |  0.000666 |         1 |
| B       | alpha_share           |         0.0133   |  0.000133 |         1 |
| B       | theta_alpha           |         0.00722  |  7.22e-05 |         1 |
| B       | low_high_beta         |         0.0745   |  0.000745 |         1 |
| B       | high_beta_share       |        -0.0946   | -0.000947 |         1 |
| B       | stress_index          |        -0.0631   | -0.000631 |         1 |
| B       | FAA                   |       nan        |  1.55e-07 |         1 |
| B       | spectral_entropy_fp1  |        -0.00857  | -5.96e-05 |         1 |
| B       | spectral_entropy_avg  |        -0.00872  | -6.03e-05 |         1 |
| B       | wavelet_entropy_fp1   |        -0.00884  | -6.8e-05  |         1 |
| B       | wavelet_entropy_avg   |        -0.00898  | -6.9e-05  |         1 |
| B       | rms_avg               |        -0.00438  | -4.38e-05 |         1 |
| B       | kurtosis_avg          |       nan        |  1.76e-07 |         1 |
| B       | kurtosis_fp1          |       nan        | -2.89e-07 |         1 |
| B       | hjorth_complexity_avg |         0.0104   |  0.000104 |         1 |
| B       | coh_theta             |         1.83e-06 |  9.67e-09 |         1 |
| B       | coh_alpha             |         2.23e-05 |  1.62e-07 |         1 |
| B       | coh_beta              |         4.91e-05 |  2.46e-07 |         1 |
| B       | theta_c               |       nan        | -3.07e-05 |         1 |

## 8. ~30 Hz peak

| recording         | task       | channel   |   peak_hz |   prominence_db |   excess_share_beta_pct |   excess_share_high_beta_pct |   excess_share_gamma_pct | prominent   |
|:------------------|:-----------|:----------|----------:|----------------:|------------------------:|-----------------------------:|-------------------------:|:------------|
| sub-10_eyesclosed | eyesclosed | Fp1       |      29.8 |            9.1  |                   18.6  |                        29.4  |                    21.2  | True        |
| sub-10_eyesclosed | eyesclosed | Fp2       |      30   |            9.4  |                   14.1  |                        22.9  |                    33.1  | True        |
| sub-10_eyesopen   | eyesopen   | Fp1       |      29.8 |            2.72 |                    3.51 |                         5.46 |                     2.27 | False       |
| sub-10_eyesopen   | eyesopen   | Fp2       |      29.8 |            3.98 |                    6.07 |                         9.32 |                     8.46 | False       |
| sub-10_mathematic | mathematic | Fp1       |      29.8 |           11.8  |                   28.5  |                        43.4  |                    33.7  | True        |
| sub-10_mathematic | mathematic | Fp2       |      30   |           12.7  |                   26.3  |                        41.1  |                    46    | True        |
| sub-10_memory     | memory     | Fp1       |      29.5 |            9.77 |                   24.5  |                        38    |                    16    | True        |
| sub-10_memory     | memory     | Fp2       |      29.8 |           11.1  |                   25.1  |                        38.6  |                    33.2  | True        |
| sub-10_music      | music      | Fp1       |      29.5 |           11.1  |                   28.5  |                        42.1  |                    22.7  | True        |
| sub-10_music      | music      | Fp2       |      30.2 |           12    |                   18.9  |                        29.4  |                    48.4  | True        |

Other participants: 1 of 90 recording-channels have a peak ≥ 6.0 dB; median prominence 1.39 dB (max 6.15).

## 9. Rate-induced change vs test–retest variability (recording level)

| group                  | track   |   fs |   at_or_above |   below |   well_below |
|:-----------------------|:--------|-----:|--------------:|--------:|-------------:|
| eyes_closed_and_tasks  | A       |   80 |             3 |       0 |           22 |
| eyes_closed_and_tasks  | A       |  100 |             2 |       1 |           31 |
| eyes_closed_and_tasks  | A       |  128 |             2 |       1 |           31 |
| eyes_closed_and_tasks  | A       |  242 |             2 |       0 |           32 |
| eyes_closed_and_tasks  | B       |   80 |             0 |       1 |           31 |
| eyes_closed_and_tasks  | B       |  100 |             0 |       1 |           31 |
| eyes_closed_and_tasks  | B       |  128 |             0 |       1 |           31 |
| eyes_closed_and_tasks  | B       |  242 |             0 |       0 |           32 |
| eyes_open_possible_ica | A       |   80 |             2 |       1 |           22 |
| eyes_open_possible_ica | A       |  100 |             2 |       1 |           31 |
| eyes_open_possible_ica | A       |  128 |             2 |       1 |           31 |
| eyes_open_possible_ica | A       |  242 |             2 |       0 |           32 |
| eyes_open_possible_ica | B       |   80 |             0 |       1 |           31 |
| eyes_open_possible_ica | B       |  100 |             0 |       1 |           31 |
| eyes_open_possible_ica | B       |  128 |             0 |       0 |           32 |
| eyes_open_possible_ica | B       |  242 |             0 |       0 |           32 |

Test–retest variability includes real day-to-day change in state and recording conditions; it is not a noise floor. Full table: `analysis/retest_comparison.csv`.

## 10. Figures

- `figures/fig01_feature_availability.png`
- `figures/fig02_stability_eyes_closed_tasks.png`
- `figures/fig03_stability_eyes_open.png`
- `figures/fig04_agreement_by_rate.png`
- `figures/fig05_bias_by_feature.png`
- `figures/fig06_mae_by_feature.png`
- `figures/fig07a_bland_altman_spectral_trackA.png`
- `figures/fig07b_bland_altman_spectral_trackB.png`
- `figures/fig08a_bland_altman_other_trackA.png`
- `figures/fig08b_bland_altman_other_trackB.png`
- `figures/fig09_participant_variability.png`
- `figures/fig10_track_a_vs_b.png`
- `figures/fig11_test_retest_ratio.png`
- `figures/fig12_notch_effect.png`
- `figures/fig13_sub10_peak.png`
