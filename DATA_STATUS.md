# Evidence status — 12 December 2026

The expanded 276-frame paired evaluation is now available for independent recalculation. The [complete evidence archive](cyclone_276_and_ablation_evidence.zip) contains the original frozen case list and analysis plan, final inference lock, 276 frame predictions, 92 paired storm records, comparison output, 276 acquisition records with source-object identifiers, the acquisition ledger, numerical preprocessing objects, original Ridge and B13 checkpoints, the new constant-image checkpoints, and ablation results. `SHA256SUMS.json` inside the archive covers the primary exported files. The ZIP SHA-256 is `eacb86c2c43d8fc007e7ba1a68986933ab89cd83db8ef43c24da0ac64c1d7d2b`.

The main records are also browsable in [`data/expanded_b13_276/`](data/expanded_b13_276/). The local replay command is:

```bash
python replay_paired_results.py data/expanded_b13_276/test_predictions.csv
```

It validates 276 distinct `ok_exact` frames, 59 WP and 33 AU storms, and three frames per storm. It reproduces the manuscript's nonlinear and Ridge paired gains and 20,000-draw storm bootstrap intervals exactly to the reported precision. The control's `matched_test_predictions.csv`, `matched_storm_results.csv`, `matched_summary.csv`, validation weight grid, and protocol hashes are also browsable. The new ablation uses the same CNN architecture and numeric inputs with 170 K constant images, trained after the editorial decision. AU chose weight zero on validation; WP chose weight 1.00.

The archive records name the Himawari source objects, but does not redistribute the source full-disk imagery or Digital Typhoon archives. An independent full rerun needs those original data under their terms, the Kaggle checkpoint manifest/validity/crop arrays, and sufficient GPU and disk space. The original notebook remains a historical research record rather than a clean run-all notebook.

Two earlier analyses remain separate: the [60-frame independent-source check](data/independent_b13_60_frames/) has its own case list and predictions, and the 100-frame validation crop-placement diagnostic relies partly on saved prior-arm errors. The complete original archive-scored-case list and the full 100-frame crop diagnostic records are not included here. Do not use the expanded records to reconstruct those earlier tables. The journal may still request fuller artifacts or independent review of the scientific interpretation.
