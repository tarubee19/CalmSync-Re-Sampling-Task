# Feature definitions used in Experiment 2

Implemented once, in `src/calmsync_sr/features.py` (Experiment 1, reused unchanged). Frequencies are physical Hz. Per-channel quantities are averaged over Fp1 and Fp2 unless stated.

| Group | Definition |
|---|---|
| Band powers | trapezoid integral of the Welch PSD (1 s Hann segments, 50 % overlap) over bins within inclusive edges: delta 0.5 to 4, theta 4 to 8, alpha 8 to 13, beta 13 to 30, low beta 13 to 20, high beta 20 to 30, gamma 30 to 45 |
| Relative powers | band power / total power over 0.5 to 45 Hz, per channel then averaged (rel_delta, rel_theta, rel_alpha_avg, high_beta_share) |
| Ratios | EI = beta/(alpha+theta); TBR = theta/beta; arousal = beta/theta; MWI = rel_theta/rel_alpha; fatigue = (theta+alpha)/beta; alpha_share = alpha/(theta+alpha+beta); theta_alpha; low_high_beta; stress_index = beta/alpha |
| FAA | ln(alpha Fp2) - ln(alpha Fp1) |
| Spectral entropy | Shannon entropy of the normalised PSD over 0.5 to 45 Hz bins, divided by log2(number of bins) |
| Wavelet entropy | Haar, 4 levels; relative energy of A4, D4, D3, D2, D1; entropy divided by log2(5). Physical range of each set scales with the sampling rate (see the report) |
| RMS, kurtosis | RMS of the detrended window; Fisher excess kurtosis |
| Hjorth complexity | mobility(dx) / mobility(x) with per-sample first differences |
| Coherence | mean magnitude-squared Fp1-Fp2 coherence over theta, alpha, beta bins |
| Corrected theta | ln(theta) - 0.595 ln(delta) |
| Corrected beta | ln(beta) - 0.120 ln(delta) - 0.713 (ln(gamma) - 0.099 ln(delta)) |
| Session level | res_theta, rTR_theta, rTR_alpha: unavailable without a post-task rest |
