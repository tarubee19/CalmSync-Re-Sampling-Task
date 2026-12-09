# Feature definitions

Source: "CalmSync formula reference: every metric and every building block" section 2.
Status: **implemented** in `src/calmsync_sr/features.py` (`calmsync_sr.features`), tested on
synthetic signals with known answers, and run across the pilot in the multi-rate run (20261209T064627Z).
How each feature behaves at each rate: `results/feature_comparison.csv` and
`report.md`. How each open
question below was resolved is in `methodology.md`, section 6; per-rate
availability is in section 4.1 of the same file.

## Shared conventions (formula reference, section 1)

* Channels: Fp1 and Fp2. "avg" means the mean of the two channels.
* Bands (Hz): δ 0.5–4, θ 4–8, α 8–13, β 13–30, low β 13–20, high β 20–30, γ 30–45.
* Power: Welch, 1 s segments (`nperseg = round(fs)`), trapezoid integration, inclusive band edges.
* `avg_X`: power of band X averaged over Fp1 and Fp2. `rel_X`: band X divided by total 0.5–45 Hz power,
  averaged over channels.
* Computed per 4 s window on the filtered Fp1/Fp2 signal.

## Inventory: 32 per-window building blocks

"Max freq" is the highest frequency each feature needs. It decides which rates can compute it as defined.

| # | Feature (code key) | Formula as documented | Max freq (Hz) | Notes |
| --- | --- | --- | --- | --- |
| 1 | δ power | band power 0.5–4 | 4 | On Fp1/Fp2 mostly eye movements and blinks |
| 2 | θ power | 4–8 | 8 | |
| 3 | α power | 8–13 | 13 | |
| 4 | β power | 13–30 | 30 | |
| 5 | low β | 13–20 | 20 | |
| 6 | high β | 20–30 | 30 | |
| 7 | γ power | 30–45 | 45 | Mostly forehead muscle on Fp1/Fp2 |
| 8 | EI (`EI`) | β / (α + θ), avg powers | 30 | |
| 9 | TBR (`TBR`) | θ / β | 30 | |
| 10 | Arousal (`arousal`) | β / θ = 1/TBR | 30 | Not independent of TBR |
| 11 | MWI (`MWI`, `mwi`) | rel_θ / rel_α, delta included in total | 45 (via total) | |
| 12 | Fatigue ratio (`fatigue`) | (θ + α) / β | 30 | |
| 13 | Alpha share (`alpha_share`) | α / (θ + α + β) | 30 | |
| 14 | Theta/alpha (`theta_alpha`) | θ / α, avg absolute | 13 | |
| 15 | Low/high beta (`low_high_beta`) | β 13–20 / β 20–30 | 30 | |
| 16 | High-beta share (`high_beta_share`, `hibeta_share`) | β 20–30 / total | 45 (via total) | |
| 17 | Stress index (`stress_index`) | β / α | 30 | |
| 18 | FAA (`FAA`) | ln α(Fp2) − ln α(Fp1) | 13 | Per-channel α, not averaged |
| 19 | rel_alpha_avg | α / (δ+θ+α+β_low+β_high+γ), per channel then averaged | 45 | Denominator written as band sum |
| 20 | rel_delta | δ / total | 45 | |
| 21 | rel_theta | θ / total | 45 | |
| 22 | Spectral entropy | Shannon entropy of the normalised spectrum (≤ 45 Hz), divided by log2(#bins), 0–1 | 45 | #bins changes if the spectrum stops below 45 Hz |
| 23 | Wavelet entropy | Haar wavelet, 4 levels; entropy of energy across levels, 0–1 | Level-dependent | See the wavelet table below |
| 24 | RMS (`rms_avg`) | √mean(x²) per channel, averaged | Signal bandwidth | |
| 25 | Kurtosis (`kurtosis_avg`) | 4th standardised moment (excess), averaged | Signal bandwidth | |
| 26 | Kurtosis Fp1 (`kurtosis_fp1`) | Same, Fp1 only | Signal bandwidth | |
| 27 | Hjorth complexity (`hjorth_complexity_avg`) | mobility(dx)/mobility(x), mobility = √(var(dx)/var(x)) | Signal bandwidth | Derivative emphasises high frequencies |
| 28 | Coherence θ (`coh_theta`) | magnitude-squared coherence Fp1–Fp2 in band | 8 | |
| 29 | Coherence α (`coh_alpha`) | as above | 13 | |
| 30 | Coherence β (`coh_beta`) | as above | 30 | |
| 31 | θc, corrected theta | ln θ − 0.595·ln δ | 8 | Constants fitted on 28 CalmSync v6 sessions |
| 32 | βc, corrected beta | ln β − 0.120·ln δ − 0.713·(ln γ − 0.099·ln δ) | 45 (via γ) | Same |

### Session-level features (not per window)

| Feature | Formula as documented | Requirement | Available in ds004148? |
| --- | --- | --- | --- |
| res_theta | θ power during post-session rest (log in the 4 Dec analysis) | Rest recorded after the session | No: rest comes first in every session |
| rTR_theta | θ_post / θ_baseline | Rest before and after | No |
| rTR_alpha | α_post / α_baseline | Rest before and after | No |

### Baseline conventions used by scores (out of scope; listed for completeness only)

* Robust z: z = (x − median_base) / (1.4826·MAD_base). Stress and anxiety use raw MAD without 1.4826.
* Training-label baseline: the whole clean resting recording. App baseline: first ~30 clean windows.
* ds004148 has eyes-open and eyes-closed rest in each session, which could serve as the baseline.
  Which rest recording to use is not defined here.

## Frequency support at each rate (arithmetic, not results)

| Rate (Hz) | Nyquist (Hz) | Bands fully below Nyquist | Features that cannot be computed as defined |
| --- | --- | --- | --- |
| 500 | 250 | All | None |
| 242 | 121 | All | None |
| 128 | 64 | All | None; anti-alias filter flat to 51.2 Hz, so 45 Hz is unaffected (confirmed by the multi-rate run) |
| 100 | 50 | All up to 45 Hz | None, but 40–45 Hz lies above the 40 Hz anti-alias passband edge: computed and attenuated (gamma −3.1 % in the multi-rate run) |
| 80 | 40 | δ, θ, α, β | γ (7), βc (32); every feature using 0.5–45 Hz total power changes definition (11, 16, 19, 20, 21, 22) |

Features 24–27 (RMS, kurtosis, Hjorth complexity) depend on the signal's bandwidth, which shrinks with the
rate even when no band is named.

**Hjorth complexity depends on the sampling rate (corrected after the final validation).** Being a ratio of mobilities, it
is unaffected by a constant scale factor (derivative per sample or per second). It is *not* rate-independent,
however: the first difference approximates the derivative with gain 2·sin(πf/fs) instead of 2πf/fs, so as fs
falls the same EEG frequencies are weighted differently and complexity falls. The multi-rate run measured −1.9 % (242 Hz)
to −17.8 % (80 Hz) in Track A and −0.9 % to −9.8 % in Track B (no bandwidth difference), and the same pipeline
on synthetic noise reproduces this (`results/validation/mechanism_checks_synthetic.csv`). An earlier version of this
paragraph implied rate independence.

### Wavelet entropy: Haar levels (Hz) at each rate

| Rate | D1 | D2 | D3 | D4 | A4 |
| --- | --- | --- | --- | --- | --- |
| 500 | 125–250 | 62.5–125 | 31.3–62.5 | 15.6–31.3 | 0–15.6 |
| 242 | 60.5–121 | 30.3–60.5 | 15.1–30.3 | 7.6–15.1 | 0–7.6 |
| 128 | 32–64 | 16–32 | 8–16 | 4–8 | 0–4 |
| 100 | 25–50 | 12.5–25 | 6.3–12.5 | 3.1–6.3 | 0–3.1 |
| 80 | 20–40 | 10–20 | 5–10 | 2.5–5 | 0–2.5 |

The same "4-level Haar" therefore measures different frequency ranges at each rate. As defined, wavelet
entropy is not comparable across rates. The common-frequency-support track will need a frequency-defined
version. That change is proposed explicitly (Track B), not made silently.

## Open questions about the definitions

1. Welch window type, overlap and PSD scaling. These affect absolute powers and the constants in θc and βc.
2. Whether "inclusive band edges" double-count the bin at shared edges (for example 8 Hz in θ and α).
3. Spectral entropy: frequency range of the bins (0–45 or 0.5–45 Hz), and log base before normalising.
4. Wavelet entropy: whether the approximation coefficients A4 are included, and whether energy is normalised per level.
5. Coherence: segment length and overlap. With 1 s segments in a 4 s window there are few segments, which biases magnitude-squared coherence upwards.
6. Kurtosis: whether it is computed after detrending and filtering, as the other features are.
7. Whether features use the artefact-gated windows only.

These remain unconfirmed. Until they are settled, the defensible choices in `methodology.md`
(section 6) are used and labelled as choices.
