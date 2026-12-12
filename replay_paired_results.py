"""Recompute paired storm means and bootstrap intervals from Stage 5 predictions.

Usage: python replay_paired_results.py path/to/test_predictions.csv
The input must be the actual 276-frame saved Stage 5 CSV, not the manuscript table.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def evaluate(csv: Path):
    p = pd.read_csv(csv)
    columns = ["manifest_index", "basin", "storm", "status", "source_utc", "time",
               "nonlinear_error_km", "ridge_error_km", "b13_ensemble_error_km"]
    missing = set(columns) - set(p.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if p.manifest_index.duplicated().any():
        raise ValueError("Duplicate manifest indices")
    if len(p) != 276 or p.groupby('basin').size().to_dict() != {'AU': 99, 'WP': 177}:
        raise ValueError('Unexpected frame coverage; inspect the source and frozen cases')
    if not p.status.eq('ok_exact').all():
        raise ValueError('Expected all cases to have exact-time scan labels')
    offsets = (pd.to_datetime(p.source_utc, utc=True) - pd.to_datetime(p.time, utc=True)).dt.total_seconds() / 60
    if not offsets.eq(0).all():
        raise ValueError('A source timestamp differs from its nominal timestamp')
    if not np.isfinite(p[[x for x in columns if x.endswith('_error_km')]].to_numpy()).all():
        raise ValueError('Nonfinite error in paired input')
    if (p[[x for x in columns if x.endswith('_error_km')]] < 0).any().any():
        raise ValueError('Negative geodesic error')

    records = []
    for basin, frames in p.groupby('basin', sort=True):
        counts = frames.groupby('storm').size()
        expected_storms = 33 if basin == 'AU' else 59
        if len(counts) != expected_storms or not counts.eq(3).all():
            raise ValueError(f'{basin}: expected {expected_storms} storms with 3 frames each')
        storms = sorted(counts.index)
        draws = np.random.default_rng(20261206).integers(0, len(storms), size=(20_000, len(storms)))
        for comparator in ('nonlinear', 'ridge'):
            paired = frames.groupby('storm')[[f'{comparator}_error_km', 'b13_ensemble_error_km']].mean().reindex(storms)
            gain = paired[f'{comparator}_error_km'].to_numpy() - paired.b13_ensemble_error_km.to_numpy()
            lo, hi = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
            records.append(dict(basin=basin, comparator=comparator, storms=len(storms), frames=len(frames),
                                comparator_km=paired[f'{comparator}_error_km'].mean(),
                                b13_km=paired.b13_ensemble_error_km.mean(), gain_km=gain.mean(),
                                ci95_low=lo, ci95_high=hi,
                                gain_pct=100 * gain.mean() / paired[f'{comparator}_error_km'].mean()))
    return pd.DataFrame(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    args = parser.parse_args()
    print(evaluate(args.predictions).round(3).to_string(index=False))
