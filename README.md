# Himawari-8 B13 cyclone center fixing: research record

Research materials for Soumyadeep Roy, *Estimating Current Tropical Cyclone Centers from Motion-Centered Himawari-8 Band 13 Imagery*. This repository accompanies the version submitted to *Annals of Geophysics* in December 2026. It documents the reported analysis and the evidence still needed for independent verification. It is **not** a claim that the declined submission has been accepted or independently reproduced.

## What the manuscript reports

The study uses Digital Typhoon V2 best-track and archive data for the Western North Pacific (WP) and Australian region (AU). An image-free Ridge estimate of current displacement is corrected by a two-seed convolutional network using motion-centered Himawari-8 10.4 µm brightness-temperature crops and numerical history features. A fitted image-free nonlinear model and Ridge are evaluated on the same frozen frames. Storms are assigned by first usable image year: training 2000–2016, validation 2017–2019; the expanded exact-time analysis selects test frames in 2020–2022. The frozen selection chooses three frames at approximately 25%, 50%, and 75% ranks for each eligible storm, excluding the earlier B13 test storms.

| Region | Comparator | Storms | Paired frames | Comparator mean km | B13 mean km | Gain km (95% paired storm bootstrap CI) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| WP | nonlinear | 59 | 177 | 44.835 | 40.594 | 4.241 [1.997, 6.498] |
| AU | nonlinear | 33 | 99 | 42.073 | 40.702 | 1.371 [−0.366, 2.998] |
| WP | Ridge | 59 | 177 | 46.413 | 40.594 | 5.819 [3.699, 7.971] |
| AU | Ridge | 33 | 99 | 43.516 | 40.702 | 2.814 [1.588, 4.051] |

Numbers above are transcribed from the supplied manuscript. The 20,000-draw paired storm bootstrap uses seed 20261206. The AU nonlinear interval crosses zero. The original notebook reports all 276 planned scans as exact-time acquisitions.

## Contents

| File | Role |
| --- | --- |
| `submitted_manuscript.pdf` | Author-supplied submitted manuscript; contains definitions, tables, citations, and limitations. |
| `research_notebook.ipynb` | Original chronological Kaggle research notebook, including historical and exploratory cells and logged outputs. Read later stages 108–117 for the expanded protocol. It is not a clean run-all notebook. |
| `01_restore_checkpoint.py` through `08_prior_exact_time_comparison.py` | Verbatim source extracted from notebook cells 108, 109, 110, 111, 112, 113, 115, and 116. They expect the original Kaggle mounts, prior artifacts, and possibly GPU; execute them in stage order only in an appropriately prepared Kaggle session. |
| `replay_paired_results.py` | Standalone verification of Table 2 from the actual frame-level prediction CSV. Validates 276 distinct exact-time frames, 59 WP/33 AU storms, and three frames per storm. |
| `DATA_STATUS.md` | Exact saved outputs needed and their current availability in this repository. |
| `data/independent_b13_60_frames/` | Original Kaggle CSV and JSON records for a **separate earlier** frozen 20-storm, 60-frame independent-source check (120 seed-level prediction rows). Includes case list, exact-time provenance, paired per-storm records, protocol, summary, and SHA-256 hashes. It is not the expanded 276-frame manuscript test. |

## Reproduce the paired analysis

1. Obtain the original Digital Typhoon V2 WP and AU archives and Himawari-8 AHI full-disk Level 1b B13 data under their own terms; stage the original trained checkpoint and input datasets as expected by the Kaggle notebook. The archived study checkpoint recorded a 23,815-row manifest, with 16,112 training and 3,473 validation crop-valid frames.
2. Run the stage scripts in numbered order in Kaggle, reading their required paths and assertions before execution. Stage 4A freezes the inference lock; Stage 4B acquires and verifies B13 scans; Stage 5 scores exactly the selected rows. Stage 5 writes `tc_b13_expansion_v1/stage5_b13_test/test_predictions.csv`, `comparison_summary.csv`, and `paired_storm_results.csv`.
3. With the actual saved predictions available, run `python replay_paired_results.py /path/to/test_predictions.csv`. Compare its four entries to Table 2. A missing prediction file is an explicit failure; no synthetic records are substituted.

The prediction CSV schema includes `manifest_index`, `basin`, `storm`, `slot`, `time`, `status`, `source_utc`, `target_lon`, `target_lat`, and longitude, latitude, and geodesic error columns for `motion_prior`, `persistence`, `ridge`, `nonlinear`, `b13_ensemble`, and the two individual B13 seeds. The acquisition ledger maps each frame to scan provenance. To audit selection, preprocessing, and inference, also supply `frozen_cases.csv`, `final_inference_lock.json`, `b13_crop_status.csv`, model hashes and checkpoints, and the validation records. See `DATA_STATUS.md`.

## Interpretation and editorial concern

The primary comparison contrasts **complete fitted methods**. Although the nonlinear comparator uses the same numerical history features, the architectures and training procedures differ; this does not isolate the causal contribution of infrared pixels. The submitted manuscript acknowledges this limitation. A controlled experiment should train matched architectures and budgets on the same split, then compare real B13 inputs with a history-only/no-image or shuffled-image arm, freezing the model-selection rules before test evaluation. Merely publishing code or these aggregate tables does not resolve this concern.

The notebook reports a separate validation crop-placement diagnostic (prior, oracle, opposite shifts) and earlier smaller B13 evaluations. Those are distinct from the expanded 276-frame test; do not merge their estimates.

### Available independent-source records

The `data/independent_b13_60_frames` files were downloaded from the author's Kaggle dataset `soumyadeep142/cyclone-independent-test-101987a7181572bb` on 12 December 2026. `frozen_sample.csv` has 60 cases (10 storms per basin, three frames per storm); `predictions.csv` has two seed rows for each case. All 60 `source_provenance.csv` offsets are recorded as zero minutes. The original Kaggle archive SHA-256 was `b279ac42039ff11e92e9c1097029cafdc91529174fca5ec343aaa2242d4f982a`; file-level hashes are in `SHA256SUMS.txt`. The crop array and large Kaggle upload manifest are omitted: they are not needed to inspect the paired tabular records, and the array contains derived source imagery. This archive has different selection, estimands, and sample size from the manuscript's 276-frame Table 2.

## Data citation and sharing

Digital Typhoon Version 2: DOI [10.20783/DIAS.664](https://doi.org/10.20783/DIAS.664). Himawari full-disk imagery was obtained from the NOAA-hosted AHI-L1b-FLDK archive. The original notebook references Kaggle datasets under `soumyadeep142`, including `cyclone-study-checkpoint-253f40ea9d4442d4`, `cyclone-independent-test-101987a7181572bb`, and `cyclone-b13-results-101987a7181572bb`. These paths are historical provenance only: public access and licensing have not been established here. No raw satellite imagery or third-party dataset is redistributed by this repository.

The manuscript currently says code is available on request; revise its availability statement only after depositing the actual paired records and verifying public download from a signed-out session. The repository is an audit trail and starting point, with its remaining gaps stated openly.
