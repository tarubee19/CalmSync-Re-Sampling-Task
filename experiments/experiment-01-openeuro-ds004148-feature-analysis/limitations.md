# Limitations and assumptions

Final version, 2026-12-09. The limitations that matter most for the conclusions are:
1, 20 and 27 (resampling is not a different device; filters run at 500 Hz), 28 (10-participant pilot),
31 (unresolved CalmSync formula details), 5, 25 and 26 (pre-applied notch, eyes-open ICA), 8 (no post-task
rest) and 32 (Track B substitutes). Model-level performance and real-device acquisition were not tested (33).

## Study design

1. **Resampling is not a different device.** Downsampling a 500 Hz recording does not reproduce a device
   that samples at 242, 128, 100 or 80 Hz. A real device has its own analogue anti-alias filter, ADC
   resolution, noise floor and timing. Results describe the effect of the sampling rate on the signal
   processing, not of the hardware.
2. **Different electrodes and reference.** ds004148 uses gel-based active electrodes on a 61-channel cap
   referenced to FCz. CalmSync uses two dry forehead electrodes whose reference is not documented. Absolute
   amplitudes, eye and muscle contamination, and FAA and coherence values are not expected to match the device.
3. **Test–retest variability is not pure noise.** Session 2 is 90 minutes after session 1 and session 3 one
   month later. Differences between them mix measurement variability with real state change.

## Dataset

4. **Population.** Ages 18–28 (mean 20.0), 32 female and 28 male (`participants.tsv`); recorded at a
   university. Results may not generalise to older or clinical users.
5. **Eyes-open data may be ICA-cleaned** (data paper). If so, eyes-open files are not raw, and their
   eye-related δ and θ on Fp1/Fp2 are already reduced. Eyes-open data are analysed separately (D22).
6. **Cognitive tasks are eyes-closed.** Memory, music and subtraction were done with eyes closed. There is
   no eyes-open cognitive load, unlike typical CalmSync use.
7. **Order effects.** Rest always comes first. In session 1 the task order is music → memory → subtraction
   for 58 of 60 participants, so condition is confounded with time in the session.
8. **No post-task rest.** res_theta, rTR_theta and rTR_alpha cannot be computed.
9. **No EOG channels** in the shared files, although two were recorded. Eye artefacts cannot be regressed
   using EOG.
10. **Hardware filters not documented** in the sidecars or the paper, and absent from the one header
    inspected so far. They will be reported as unknown unless the pilot headers document them.
11. **Four recordings shorter than documented** (sub-28 session 3, three tasks; sub-60 session 2,
    mathematic). None is in the pilot.

## CalmSync definitions

12. Several definitions are incomplete (`feature_definitions.md`, open questions). Documented choices
    were used and labelled; none was filled by assumption.
13. θc and βc constants were fitted on CalmSync v6 sessions. Applied here they are a formula, not a
    calibrated correction.
14. No production model checkpoint (`model_v4`) was available, and no model was run.

## Dataset verification methods

15. **Rank diagnostics are indirect.** A candidate rank deficit can come from component removal,
    re-referencing that keeps all channels, interpolation, or duplicated or flat channels. It never
    proves ICA removal and says nothing about what removed components represented. Very large DC
    offsets stored as float32 can hide a deficit even from the gap method.
16. **Reference diagnostics are consistency checks** using template electrode positions, not the
    dataset's digitised positions. They cannot prove the declared FCz reference.
17. **Read-only protection is not enforced on Google Drive.** Integrity rests on checksums.
18. **Drive verification may read cached data.** The notebook remounts Drive before the final check,
    which reduces but may not remove this possibility.
19. **The OpenNeuro S3 bucket is unversioned.** Annex files are accepted only if they match the v1.0.1
    keys; if OpenNeuro ever replaced one, the file would fail verification rather than be used.

## Preprocessing

20. **Filters run at 500 Hz, not at each device rate** (D17). Results describe the effect of the
    sampling rate on an otherwise identical signal, not a device that filters at its own rate.
21. **The CalmSync artifact gate is not reproduced.** Its thresholds are undocumented and it uses
    device signals that ds004148 lacks. Simple window flags are used instead (D21).
22. **Several formula details are choices** (Welch window and overlap, detrend scope, coherence
    averaging, wavelet energy sets); see `methodology.md`, section 6.
23. **Track B wavelet entropy is a proxy**, not CalmSync's definition (P3).
24. **θc and βc absolute values are not comparable with the device**, because their constants were
    fitted on device data with its own scaling; within-recording comparisons across rates remain valid.
25. **The stored data were notch-filtered at 50 Hz before sharing**, contrary to the sidecars'
    "no software filters". Other undocumented processing cannot be ruled out.
26. **Blink-like transients remain in eyes-open data**, so eyes-open recordings are neither raw nor
    fully cleaned. They are analysed separately.
27. **Rates are resampled, not acquired.** Every rate comes from the same 500 Hz recording
    through an identical conditioning chain and a high-quality anti-alias filter. Near-identical
    spectral features therefore show that the rate itself does not distort them under good
    anti-aliasing; they do not show that a device recording at that rate behaves the same.
28. **The comparison is a 10-participant pilot** (one session for the rate comparison; eyes open n = 9).
    Classifications use point estimates; cells whose bootstrap interval crosses a threshold are
    flagged, not re-classified.
29. **Test–retest uses sessions 2–3 at 500 Hz only**, kept on Colab local disk (D27). Its eyes-open
    recordings may have the same preprocessing history as session 1 (not checked by rank analysis).
30. **sub-10 carries a narrow ~30 Hz peak** that inflates its absolute beta, high-beta and gamma
    values by up to about half; it does not affect the rate comparison.
31. **Unresolved CalmSync formula details** (Welch window/overlap, inclusive band edges, spectral-entropy
    bin range, whether wavelet entropy includes A4, coherence segmenting, kurtosis after filtering,
    artefact gating) remain unconfirmed. Absolute feature values, and Track A wavelet entropy
    especially, depend on them. The rate effects come from the processing and are expected to persist,
    but this has not been tested.
32. **Track B substitutes are not CalmSync features.** The 0.5–30 Hz totals and the fixed-band wavelet
    entropy (proposal P3) make features comparable across rates but change their meaning and values.
33. **Scope.** Only individual features were studied. Model predictions, model performance, CalmSync scores
    and real-device acquisition effects were not tested.

