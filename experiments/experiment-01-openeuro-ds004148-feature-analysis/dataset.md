# Dataset review: OpenNeuro ds004148 v1.0.1

Based on the dataset verification run `20261208T191004Z` (status COMPLETE) and the QC run `20261209T052134Z`.

## Summary

| Item | Value | Status |
| --- | --- | --- |
| Dataset | "A test-retest resting and cognitive state EEG dataset", DOI 10.18112/openneuro.ds004148.v1.0.1 | Verified |
| Licence | CC0 | Verified (`dataset_description.json`) |
| Data paper | Wang et al. (2022), Scientific Data 9:566, doi 10.1038/s41597-022-01607-9 | Read |
| Participants | 60 (ages 18–28, mean 20.0; 32 female, 28 male) | Verified (`participants.tsv`) |
| Design | 3 sessions (second 90 min after the first, third one month later) × 5 conditions | Verified (files); timing from paper |
| Conditions | Eyes open, eyes closed (rest, 5 min each, always first), then subtraction, memory, music (eyes closed) | Verified (files, `participants.tsv`); eyes closed for tasks from paper |
| Format | BrainVision, written by FieldTrip; 32-bit float; µV (BrainVision default, unit field empty) | Verified (50 pilot headers) |
| Sampling rate | 500 Hz | Verified (sidecars for all 900; headers and signals for 50) |
| Channels | 61 EEG, one channel list, Fp1 and Fp2 in all 900 recordings; FCz not stored | Verified |
| Reference | FCz declared; channels do not sum to zero; amplitude rises with distance from FCz | Declared + consistent; not proven |
| Acquisition filters | Not in sidecars, paper or headers | **Unknown** |
| Software filters | Sidecars declare none ("n/a"), but every stored recording has a deep 50 Hz notch (49–51 Hz density 20.6 dB below 40–60 Hz) | **A 50 Hz notch was applied before sharing** (found in QC); other undocumented steps cannot be excluded |
| Pilot | sub-01 to sub-10, session 1, 5 conditions = 50 recordings, 315 files, 1.83 GB | All checksums verified (v1.0.1) |

## Verification findings that shape the experiment

1. **Data integrity.** All 315 pilot files match the v1.0.1 references on Colab disk, on Drive, and
   after remounting Drive. Every later step re-verifies them before use.
2. **All 50 recordings are structurally valid.** Each is 500 Hz, 61 channels and approximately 300 s long, with
   correct file pointers, sample counts matching file size, and Fp1 and Fp2 present.
3. **Eyes-open recordings differ.** All 10 pilot eyes-open recordings, and none of the other 40, have
   a one-dimensional rank deficit (gap 1.4×10⁴ to 3.7×10⁵ between the last two singular values). This
   is consistent with the published statement that ICA components were removed from eyes-open data,
   but it does not prove it or show what the component was. Eyes open is analysed separately.
4. **Acquisition filters are unknown.** No header has an amplifier table or software-filter block.
   MNE's 0 Hz / 250 Hz values are software defaults, not acquisition settings.
5. **Seven recordings had flagged channels** (high SD or a long identical-value run). These were
   inspection flags; QC reviews each one (see `qc_report.md`).
6. **No post-task rest.** Rest always precedes tasks, so res_theta, rTR_theta and rTR_alpha cannot be
   computed.

## Frontal QC (run `20261209T052134Z`)

49 of 50 recordings retained (14 with flagged windows); sub-04 eyes open excluded (53 % of windows
> 200 µV p-p). Stored data carry large slow offsets and a pre-applied 50 Hz notch; blink-like
transients remain in some eyes-open recordings; sub-10 has a narrow ~30 Hz peak in every condition.
Full report: `qc_report.md`.

## Limitations

See `limitations.md`. The main ones for this experiment: lab gel cap versus dry forehead
electrodes; FCz reference versus the device's undocumented reference; unknown acquisition filters;
possibly ICA-cleaned eyes-open data; tasks performed with eyes closed; condition order fixed in
session 1; a young, single-site sample.

## Sources

* Dataset files: OpenNeuro mirror `github.com/OpenNeuroDatasets/ds004148`, tag 1.0.1, commit
  f3ce98fa8e907b2498ebd359a1ea12f911a0964c; S3 `s3.amazonaws.com/openneuro.org/ds004148`.
* Data paper: Wang Y, Duan W, Dong D, Ding L, Lei X (2022), Scientific Data 9:566 (PMC9470564).
* Verification run: `20261208T191004Z` (kept on Google Drive).
