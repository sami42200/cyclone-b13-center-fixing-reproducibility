# Availability and verification status (12 December 2026)

This repository contains the author-supplied eight-page PDF, original 119-cell Kaggle notebook, extracted expanded-study stage code, and a paired-results replay script. The notebook outputs show that Stage 5 wrote 276 predictions, but **the CSV bytes are not embedded in the notebook and have not been retrieved for this repository**. The Kaggle notebook currently has zero saved versions and its draft session is off. A separate earlier 60-frame independent-source experiment is available in `data/independent_b13_60_frames/`; its 120 seed-level prediction rows and provenance do not verify the manuscript's Table 2. The Kaggle study checkpoint and result datasets were created as private datasets; their URLs do not constitute public evidence.

| Artifact | Expected path in original Kaggle run | In this repository? | Needed for |
| --- | --- | --- | --- |
| Frame-level predictions, 276 rows | `tc_b13_expansion_v1/stage5_b13_test/test_predictions.csv` | No | Independently recompute Table 2 and inspect individual paired cases |
| Paired storm errors | `tc_b13_expansion_v1/stage5_b13_test/paired_storm_results.csv` | No | Audit bootstrap inputs |
| Comparison summary | `tc_b13_expansion_v1/stage5_b13_test/comparison_summary.csv` | No | Compare original run with replay |
| Case list | `tc_b13_expansion_v1/frozen_cases.csv` | No | Verify test selection and exclusions |
| Acquisition ledger | `tc_b13_expansion_v1/b13_acquisition/b13_crop_status.csv` | No | Verify scan time, product, and provenance |
| Inference lock and model hashes | `tc_b13_expansion_v1/final_inference_lock.json`; `validated_models/` | No | Verify frozen inference and checkpoint identity |
| Training manifest and checkpoints | `tc_full_rebuild_v1/` | No | Rerun training and scoring |
| Matched-crop diagnostic paired rows | `tc_b13_expansion_v1/matched_crop_diagnostic_v1/frame_results.csv` | No | Audit Table 3 |

**Action to complete the editorial request:** export the saved CSVs, lock, provenance records, and legally shareable model artifacts from the original Kaggle account, verify checksums and row coverage, then commit them with their hashes and rerun `replay_paired_results.py`. If raw source data cannot be redistributed, document exact acquisition identifiers and commands. A separate matched-architecture image ablation is still needed to isolate imagery's effect. Do not claim that the existing result establishes this effect.
