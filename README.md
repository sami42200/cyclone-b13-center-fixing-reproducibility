# Himawari-8 B13 cyclone center fixing: reproducibility materials

Public research record for Soumyadeep Roy, *Estimating Current Tropical Cyclone Centers from Motion-Centered Himawari-8 Band 13 Imagery*. The first *Annals of Geophysics* submission was declined before peer review; this repository supplies the paired evidence and a new image ablation for a possible revised submission. It is not a statement of acceptance.

## Main paired results

The frozen analysis selects three exact-time frames per storm in 2020–2022. Model training used 2000–2016 storms and validation used 2017–2019 storms. The expanded comparison is on 276 frames from 92 storms. Positive gain means lower B13 error. Intervals resample whole storms 20,000 times.

| Region | Comparator | Storms | Frames | Comparator km | B13 km | Gain km [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| WP | nonlinear history-only | 59 | 177 | 44.835 | 40.594 | 4.241 [1.997, 6.498] |
| AU | nonlinear history-only | 33 | 99 | 42.073 | 40.702 | 1.371 [−0.366, 2.998] |
| WP | Ridge history-only | 59 | 177 | 46.413 | 40.594 | 5.819 [3.699, 7.971] |
| AU | Ridge history-only | 33 | 99 | 43.516 | 40.702 | 2.814 [1.588, 4.051] |

These are method comparisons. The nonlinear comparator has a different architecture, so we additionally trained an **architecture-matched constant-image CNN**. It keeps the spatial and numeric model, splits, optimizer, loss, seeds, validation rule and test cases, replacing every image with 170 K. This analysis was designed **after** the editorial decision. Validation selected a zero correction weight in AU and 1.00 in WP; the AU control therefore equals Ridge.

| Region | Constant-image CNN km | B13 km | B13 gain km [95% interval] |
| --- | ---: | ---: | --- |
| WP | 46.471 | 40.594 | 5.877 [3.738, 8.047] |
| AU | 43.516 | 40.702 | 2.814 [1.588, 4.051] |

The control supports a contribution from scene-specific B13 content conditional on this training and validation procedure. The reported results use retrospective track positions and do not establish operational real-time performance.

## Evidence and reproducibility

- [Complete evidence ZIP](cyclone_276_and_ablation_evidence.zip): 276 individual source-object provenance records, paired CSVs, frozen case plan and inference lock, original and control checkpoints, preprocessing objects and checksums. SHA-256: `eacb86c2c43d8fc007e7ba1a68986933ab89cd83db8ef43c24da0ac64c1d7d2b`.
- [Browsable expanded evidence](data/expanded_b13_276/): `test_predictions.csv`, paired storm results, comparison summary, 276-row acquisition ledger, case list, lock, matched control predictions and its results.
- `replay_paired_results.py`: verifies the primary four comparisons from the published frame-level CSV. Run `python replay_paired_results.py data/expanded_b13_276/test_predictions.csv` after installing `requirements.txt`.
- `01_restore_checkpoint.py` through `08_prior_exact_time_comparison.py`: ordered source extracted from the original Kaggle notebook. `09_matched_no_image_ablation.py` runs the additional control after Stages 1–5.
- `research_notebook.ipynb`: original 119-cell chronological research notebook with historical outputs, not a clean run-all notebook. `submitted_manuscript.pdf` preserves the declined submission. The proposed revised Word manuscript and editor correspondence are provided separately to the author for submission review.
- [Earlier 60-frame evidence](data/independent_b13_60_frames/): separate 20-storm experiment, not the manuscript's expanded test.

The frame CSV records IDs, region, storm, time, exact scan status, scan time, target coordinate, predictions and geodesic errors for the motion prior, persistence, Ridge, nonlinear comparator, B13 ensemble and individual seeds. Source-object JSON records identify the Himawari inputs; raw third-party imagery is not mirrored here. See [DATA_STATUS.md](DATA_STATUS.md) for the remaining limits and exact availability.

## Data sources and reuse

Digital Typhoon Version 2: [DOI 10.20783/DIAS.664](https://doi.org/10.20783/DIAS.664). Himawari-8 AHI full-disk B13 source objects came from the NOAA-hosted AHI-L1b-FLDK archive. Obtain both source datasets under their distributors' terms. The Kaggle checkpoint dataset `soumyadeep142/cyclone-study-checkpoint-253f40ea9d4442d4` supplied the training manifest and restored model artifacts for the replay; the complete external dataset is not bundled. The full source-scene crop regeneration and earlier archive-scored-case list remain limitations.
