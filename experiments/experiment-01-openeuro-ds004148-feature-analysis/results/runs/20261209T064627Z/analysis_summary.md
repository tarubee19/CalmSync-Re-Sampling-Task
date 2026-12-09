# Multi-rate run summary: CalmSync features at 500, 242, 128, 100 and 80 Hz

Colab run `20261209T064627Z` 2026-12-09. Status COMPLETE: all steps ok,
52/52 code tests, 315/315 session-1 files and 300/300 retest files verified. Generated tables:
`results/runs/20261209T064627Z/` (`phase3_report.md`, `analysis_summary.md`, `analysis/`, `figures/`).
Plan and criteria, fixed before results: `analysis_plan.md`.

## 1. What was done

* **Data.** 49 retained session-1 recordings of 10 participants (ds004148 v1.0.1): 40 eyes closed +
  task recordings (primary group) and 9 eyes-open recordings (separate group; sub-04 eyes open
  excluded, D24). The QC re-run reproduced the frozen QC decisions exactly.
* **Processing.** The QC pipeline is unchanged: CalmSync filters once at 500 Hz, resampling with our
  anti-alias FIR, 144 windows of 4 s every 2 s at identical times at every rate, cubic detrend.
  Primary analysis uses the 5,699 (eyes closed + tasks) and 1,217 (eyes open) windows not flagged
  by QC; flags are set at 500 Hz, so every rate uses the same windows.
* **Tracks, never combined.** Track A = CalmSync definitions (0.5–45 Hz). Track B = everything on
  0.5–30 Hz; gamma and βc are not defined there; its wavelet entropy is a fixed-band substitute (P3).
* **Comparison.** Each target rate vs the same windows at 500 Hz. Recording level (one mean per
  recording): bias, MAE, relative change, Pearson, Spearman, Bland–Altman limits, CCC, with
  participant-clustered bootstrap intervals. Window level: within-recording r, bias and MAE,
  summarised over recordings. Per condition and per participant tables are in `analysis/`.
* **Classification (pre-registered).** Stable: r and ρ of recording means ≥ 0.95, median
  within-recording r ≥ 0.90, |bias| < 0.2 between-recording SD and (ratio features) < 5 %.
  Degraded: r or ρ < 0.90 or within-recording r < 0.75. Changed: in between. Unavailable: by the
  Nyquist and definition rules, never filled.

## 2. Results

**Fig. 2 (`fig02_stability_eyes_closed_tasks.png`) is the summary.** Eyes closed + tasks:

| | 242 Hz | 128 Hz | 100 Hz | 80 Hz |
| --- | --- | --- | --- | --- |
| Track A stable / changed / degraded / unavailable | 32 / 2 / 0 / 0 | 31 / 3 / 0 / 0 | 31 / 3 / 0 / 0 | 22 / 2 / 1 / 9 |
| Track B stable / changed / degraded / unavailable | 32 / 0 / 0 / 2 | 31 / 1 / 0 / 2 | 31 / 1 / 0 / 2 | 31 / 1 / 0 / 2 |

(34 per-window features per cell. Post-task-rest features res_theta, rTR_theta and rTR_alpha are
unavailable at every rate, including 500 Hz, because ds004148 has no post-task rest.)

**Stable at every rate where they can be computed (both groups, both tracks):** delta, theta,
alpha, beta, low and high beta power; EI, TBR, arousal, fatigue ratio, alpha share, θ/α, low/high
beta, stress index; FAA; RMS; kurtosis; Fp1–Fp2 coherence (θ, α, β); θc. Across these, recording
means changed by at most 0.07 % in either group. In eyes closed + tasks the lowest Pearson r was
0.9998, the lowest Spearman ρ 0.995 and the lowest median within-recording r 0.998; in eyes open
the lowest Spearman ρ was 0.967 (kurtosis, 80 Hz, n = 9). RMS fell by 0.56 % at 80 Hz in Track A (1.7 % eyes open),
because the anti-alias filter removes 32–45 Hz content; it stays well inside the criteria.

**Stable where computable, unavailable at 80 Hz in Track A:** gamma, βc, relative powers,
MWI, high-beta share, spectral entropy. At 100 Hz these are computed but attenuated near Nyquist:
gamma power is 3.1 % lower (3.9 % eyes open), βc shifts by +0.023, spectral entropy by −0.2 %;
all remain within the stable criteria, but the gamma and βc offsets are real and systematic.
In Track B (0.5–30 Hz) the relative powers, MWI, high-beta share and spectral entropy are stable
at every rate, including 80 Hz.

**Changed: Hjorth complexity** (Fig. 8a/8b). It falls steadily as the rate falls: Track A −1.9 %
(242 Hz, stable), −7.8 % (128), −12.4 % (100), −17.8 % (80); Track B −0.9 %, −3.8 %, −6.3 %, −9.8 %.
Rank order is preserved (r ≥ 0.969), so the change is a rate-dependent offset. The cause is the
first-difference derivative, which depends on the sampling interval, plus (Track A) the narrower
bandwidth at 100 and 80 Hz. Values from different rates cannot be compared without correction.

**Changed or degraded: wavelet entropy as defined (Track A).** Values rise by 61 % (242 Hz) to
147 % (80 Hz). The 4 Haar levels cover different frequencies at each rate (at 500 Hz most EEG
energy sits in one level), so the number measures a different quantity at each rate. Eyes closed +
tasks: changed at 242–100 Hz, degraded at 80 Hz (average of Fp1/Fp2); eyes open: degraded from
242 Hz on (Spearman 0.87 at 242 Hz, n = 9). The Track B fixed-band substitute is stable at every
rate (changes < 0.01 %).

**Eyes open** (Fig. 3) gives the same picture with fewer recordings (n = 9): wavelet entropy
degraded in Track A, Hjorth complexity changed from 128 Hz, everything else stable.

**Per condition and per participant.** Among stable cells the lowest per-condition Pearson r was
0.997 (memory, kurtosis Fp1, 80 Hz) and the lowest per-participant median within-recording r was
0.980 (sub-05, kurtosis Fp1, 80 Hz). No condition or participant contradicts the group result.

## 3. Requested checks

* **Extra 50 Hz notch.** Without the CalmSync notch, every one of 272 classifications is
  unchanged (eyes closed + tasks and eyes open). At 500 Hz the notch changes recording means by
  at most 0.7 % (gamma, Track A) and ≤ 0.16 % for every other feature (Fig. 12). Primary pipeline
  kept as in D23; no change made.
* **sub-10 ~30 Hz peak.** Confirmed and quantified (Fig. 13): a narrow peak at 29.5–30.2 Hz,
  9–13 dB above its flanks in eyes closed and all three tasks (2.7–4.0 dB, below the 6 dB criterion,
  in eyes open). Power above baseline within ±1 Hz of the peak is 14–29 % of sub-10's beta power,
  23–43 % of high-beta power and 16–48 % of gamma power, so sub-10's beta, high-beta and gamma values
  (and ratios using them) are inflated in absolute terms. Other participants: 1 of 90 channel-
  recordings reached 6 dB (sub-08 mathematic Fp2, 6.1 dB at 26.5 Hz). Because the peak sits below
  the lowest anti-alias passband edge (32 Hz at 80 Hz), it is carried identically at every rate:
  without sub-10, 1 of 272 classifications changes (Track A wavelet entropy average at 80 Hz,
  degraded → changed; r 0.896 → 0.925). The peak matters for interpreting sub-10's beta/gamma
  values, not for the sampling-rate conclusions.
* **sub-04 eyes open.** Excluded from the primary analysis. Including it (its 67 unflagged
  windows) changes 1 of 272 eyes-open classifications (Track A wavelet entropy average at 242 Hz,
  degraded → changed; ρ 0.867 → 0.903). Conclusions unchanged.
* **All windows instead of unflagged.** 1 of 272 classifications changes (the same Track A
  wavelet-entropy cell at 80 Hz, degraded → changed).

Every sensitivity change is a Track A wavelet-entropy cell next to the changed/degraded border;
none moves a feature into or out of "stable".

## 4. Test–retest comparison

Sessions 2 and 3 of the same 10 participants (100 recordings, all retained by the same QC rules)
were processed at 500 Hz. Session-to-session differences in recording means are large: about
28–32 % for alpha, theta, beta power and TBR (eyes closed + tasks). Against this yardstick
(Fig. 11, `analysis/retest_comparison.csv`):

* For every feature except Hjorth complexity and Track A wavelet entropy, the rate-induced MAE is
  below 0.18 × the session-to-session MAE in every cell, and typically 0.0003–0.0006 ×.
* Hjorth complexity: 0.14 × (242 Hz), 0.59 × (128), 0.97 × (100) and 1.44 × (80) in Track A;
  0.07–0.82 × in Track B. At 80 Hz in Track A the rate effect exceeds day-to-day change.
* Track A wavelet entropy: 4.0–9.9 × the session-to-session MAE at every reduced rate (eyes
  closed + tasks; 1.9–4.1 × in eyes open).

Test–retest variability includes real changes in brain state, alertness, electrode contact and
recording conditions between days. It is not a measurement-noise floor, and a rate effect below
it is not shown to be negligible for every use.

## 5. Limitations specific to this comparison

* **Resampling is not acquisition.** All rates come from the same 500 Hz recordings with an ideal,
  identical conditioning chain and a high-quality anti-alias filter. A real device at 242 Hz or
  lower has its own analogue front end, ADC, anti-alias filter and on-device filtering at its own
  rate; none of this is reproduced. The near-identical spectral features show that the
  sampling rate itself does not distort them when anti-aliasing is done well, not that any device
  achieves this.
* **CalmSync filters ran at 500 Hz** (D17). A device filtering at 100 or 80 Hz cannot apply the
  50 Hz notch or 45 Hz low-pass as specified; its behaviour is untested here.
* **Small pilot.** 10 participants, one session for the rate comparison; eyes open n = 9.
  Bootstrap intervals are wide for some cells; cells whose interval crosses a threshold are starred
  in Figs. 2–3.
* **Formula choices** (Welch window and overlap, detrend scope, coherence averaging, Haar sets) are
  documented choices not yet confirmed; Track A wavelet entropy in particular depends on
  the energy sets used.
* **Eyes open is not raw** (likely ICA-cleaned with residual blinks); results for it are reported
  separately and not generalised.
* **Test–retest** uses window position, not time-locked brain state, for the window-level comparison.

## 6. Answer to the central question

Under ideal resampling of the same recordings:

* **Remain reliable at 242, 128, 100 and 80 Hz:** absolute band powers δ, θ, α, β, low β, high β;
  the ratios EI, TBR, arousal, fatigue, alpha share, θ/α, low/high β and stress index; FAA; RMS;
  kurtosis; Fp1–Fp2 coherence; θc. Their changes are far smaller than session-to-session variation.
* **Reliable down to 100 Hz, then cannot be calculated as defined at 80 Hz:** gamma, βc, relative
  powers, MWI, high-beta share and spectral entropy (all need frequencies up to 45 Hz). At 100 Hz
  they are attenuated near Nyquist (gamma −3 %), within tolerance but systematic. Restricted to
  0.5–30 Hz (Track B), the relative powers, MWI, high-beta share and spectral entropy stay
  reliable at 80 Hz.
* **Distorted:** Hjorth complexity (systematic, rate-dependent decrease: −8 % at 128 Hz to −18 % at
  80 Hz, exceeding day-to-day change at 80 Hz) and wavelet entropy as defined (+61 % at 242 Hz to
  +147 % at 80 Hz, degraded agreement; the definition itself changes meaning with the rate).
* **Cannot be calculated at any rate in this dataset:** res_theta, rTR_theta and rTR_alpha (no
  post-task rest), independent of sampling rate.

At the CalmSync device rate of 242 Hz, every feature is stable except Track A wavelet entropy.

End of the run summary.
