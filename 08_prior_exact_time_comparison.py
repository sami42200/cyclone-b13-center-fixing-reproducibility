# Extracted verbatim from research_notebook.ipynb cell 116.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyproj import Geod

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
STUDY = WORK / "tc_full_rebuild_v1"
EXP = WORK / "tc_b13_expansion_v1"
MODELS = EXP / "validated_models"
OUT = EXP / "saved_b13_nonlinear_comparison"

OWNER = "soumyadeep142"
SLUG = "cyclone-b13-results-101987a7181572bb"
SEEDS = (42, 123)
GEOD = Geod(ellps="WGS84")

OUT.mkdir(parents=True, exist_ok=True)


def save_csv(table, path):
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def run_comparison():
    summary_path = OUT / "comparison_summary.csv"
    if summary_path.is_file():
        print("USING EXISTING COMPARISON RESULTS")
        print(pd.read_csv(summary_path).round(3).to_string(index=False))
        return

    candidates = [
        INPUT / "datasets" / OWNER / SLUG,
        INPUT / OWNER / SLUG,
        INPUT / SLUG,
        WORK / SLUG,
        WORK / "tc_independent_test_2020_2022_v1",
    ]
    root = next(
        (
            path for path in candidates
            if (path / "frozen_sample.csv").is_file()
            and (path / "predictions.csv").is_file()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError(f"Mount the saved Kaggle results dataset {OWNER}/{SLUG}.")

    sample = pd.read_csv(
        root / "frozen_sample.csv",
        usecols=["manifest_index", "basin", "storm", "time"],
    )
    saved = pd.read_csv(
        root / "predictions.csv",
        usecols=[
            "manifest_index", "basin", "storm", "seed",
            "source_offset_minutes", "ridge_error_km", "independent_error_km",
        ],
    )
    assert len(sample) == 60 and sample.manifest_index.is_unique
    assert len(saved) == 120
    assert not saved.duplicated(["manifest_index", "seed"]).any()
    assert set(saved.seed) == set(SEEDS)
    assert set(saved.manifest_index) == set(sample.manifest_index)

    core_path = MODELS / "inference_core.py"
    core = {}
    exec(compile(core_path.read_text(), str(core_path), "exec"), core)
    model = joblib.load(MODELS / "nonlinear_image_free.joblib")

    feature_cols = [
        "basin", "time", "prior_lat", "prior_lon", "prev_wind",
        "vx6", "vy6", "smooth_vx6", "smooth_vy6",
    ]
    manifest_path = STUDY / "split_manifest.csv"
    ids = sample.manifest_index.to_numpy(dtype=int)
    inputs = (
        pd.read_csv(manifest_path, usecols=feature_cols)
        .iloc[ids]
        .reset_index(drop=True)
    )
    assert np.array_equal(inputs.basin.to_numpy(), sample.basin.to_numpy())
    assert np.array_equal(
        pd.to_datetime(inputs.time, utc=True).to_numpy(),
        pd.to_datetime(sample.time, utc=True).to_numpy(),
    )

    # Predict centers before loading the reference coordinates for scoring.
    features = core["original_features"](inputs)
    east = model["east"].predict(features)
    north = model["north"].predict(features)
    lon, lat, _ = GEOD.fwd(
        inputs.prior_lon.to_numpy(),
        inputs.prior_lat.to_numpy(),
        np.degrees(np.arctan2(east, north)),
        1000 * np.hypot(east, north),
    )

    targets = pd.read_csv(
        manifest_path, usecols=["target_lon", "target_lat"]
    ).iloc[ids]
    _, _, metres = GEOD.inv(
        lon, lat, targets.target_lon.to_numpy(), targets.target_lat.to_numpy()
    )

    nonlinear = sample[["manifest_index", "basin", "storm"]].assign(
        nonlinear_lon=lon, nonlinear_lat=lat, nonlinear_error_km=metres / 1000
    )
    paired = saved.merge(
        nonlinear, on=["manifest_index", "basin", "storm"],
        how="inner", validate="many_to_one",
    )
    assert len(paired) == 120

    comparisons = {
        "nonlinear_minus_B13": ("nonlinear_error_km", "independent_error_km"),
        "ridge_minus_B13": ("ridge_error_km", "independent_error_km"),
        "ridge_minus_nonlinear": ("ridge_error_km", "nonlinear_error_km"),
    }

    summaries, storm_tables = [], []
    for scope, rows in {
        "exact_only": paired.loc[paired.source_offset_minutes.eq(0)],
        "all_saved": paired,
    }.items():
        for (basin, seed), group in rows.groupby(["basin", "seed"], sort=True):
            for comparison, (left, right) in comparisons.items():
                storms = (
                    group.assign(gain_km=group[left] - group[right])
                    .groupby("storm", as_index=False)
                    .agg(gain_km=("gain_km", "mean"), frames=("manifest_index", "size"))
                    .sort_values("storm")
                )
                gains = storms.gain_km.to_numpy()
                rng = np.random.default_rng(20261206)
                draws = rng.integers(0, len(gains), size=(20_000, len(gains)))
                low, high = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975])

                summaries.append({
                    "scope": scope,
                    "basin": basin,
                    "seed": seed,
                    "comparison": comparison,
                    "storms": len(storms),
                    "frames": len(group),
                    "gain_km": gains.mean(),
                    "ci95_low": low,
                    "ci95_high": high,
                })
                storm_tables.append(storms.assign(
                    scope=scope, basin=basin, seed=seed, comparison=comparison
                ))

    summary = pd.DataFrame(summaries)
    save_csv(paired, OUT / "paired_frame_results.csv")
    save_csv(pd.concat(storm_tables, ignore_index=True), OUT / "paired_storm_results.csv")
    save_csv(summary, summary_path)

    print("EXACT-TIME RESULTS | positive means the second method has lower error")
    print(summary.loc[summary.scope.eq("exact_only")].round(3).to_string(index=False))
    print("\nSAVED B13 NONLINEAR COMPARISON COMPLETE:", OUT)


run_comparison()