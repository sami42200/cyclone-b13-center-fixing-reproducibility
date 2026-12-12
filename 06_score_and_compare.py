# Extracted verbatim from research_notebook.ipynb cell 113.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pyproj import Geod

WORK = Path("/kaggle/working")
STUDY = WORK / "tc_full_rebuild_v1"
EXP = WORK / "tc_b13_expansion_v1"
MODELS = EXP / "validated_models"
ACQ = EXP / "b13_acquisition"
OUT = EXP / "stage5_b13_test"

PREDICTIONS = OUT / "test_predictions.csv"
SUMMARY = OUT / "comparison_summary.csv"
STORMS = OUT / "paired_storm_results.csv"

SEEDS = (42, 123)
B13_WEIGHTS = {"AU": 0.50, "WP": 0.75}
SUCCESS = {"ok_exact", "ok_nearby"}
GEOD = Geod(ellps="WGS84")


def save_csv(table, path):
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def predict_and_score():
    # Use the completed acquisition ledger. Leave earlier stages as they are.
    ledger_path = ACQ / "b13_crop_status.csv"
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Acquisition ledger is missing: {ledger_path}")

    ledger = pd.read_csv(ledger_path)
    pending = int(ledger["status"].eq("pending").sum())
    if pending:
        raise RuntimeError(
            f"{pending} planned frames are still pending acquisition. "
            "Run this scoring cell after Stage 4B finishes."
        )

    cases = pd.read_csv(EXP / "frozen_cases.csv")
    cases = cases.merge(
        ledger[["manifest_index", "status", "source_utc"]],
        on="manifest_index", how="left", validate="one_to_one",
    )
    if cases["status"].isna().any():
        raise RuntimeError("The acquisition ledger does not cover every frozen case.")

    print("ACQUISITION COVERAGE")
    print(cases.groupby(["basin", "status"]).size().rename("frames").to_string())

    usable = cases.loc[cases.status.isin(SUCCESS)].reset_index(drop=True)
    if usable.empty:
        raise RuntimeError("There are no usable B13 crops to score.")
    ids = usable.manifest_index.to_numpy(dtype=int)

    # Use exactly the fitted feature pipeline from Stage 3.
    core_path = MODELS / "inference_core.py"
    core = {}
    exec(compile(core_path.read_text(), str(core_path), "exec"), core)
    original_features = core["original_features"]
    SpatialCNN = core["RestoredSpatialCNN"]

    input_columns = [
        "basin", "time", "prior_lat", "prior_lon", "prev_lat", "prev_lon",
        "prev_wind", "vx6", "vy6", "smooth_vx6", "smooth_vy6",
    ]
    manifest_path = STUDY / "split_manifest.csv"
    numeric_inputs = (
        pd.read_csv(manifest_path, usecols=input_columns)
        .iloc[ids]
        .reset_index(drop=True)
    )

    x = original_features(numeric_inputs)
    ridge = joblib.load(STUDY / "ridge_train_only.joblib")
    preprocessing = joblib.load(MODELS / "cnn_numeric_preprocessing.joblib")
    nonlinear = joblib.load(MODELS / "nonlinear_image_free.joblib")

    ridge_en = ridge.predict(x).astype(np.float32)
    nonlinear_en = np.column_stack([
        nonlinear["east"].predict(x),
        nonlinear["north"].predict(x),
    ])
    scaled = preprocessing["numeric_scaler"].transform(x).astype(np.float32)
    residual_scale = preprocessing["residual_scale"]

    if not torch.cuda.is_available():
        raise RuntimeError("Use the Kaggle T4 session for the scoring cell.")
    device = torch.device("cuda:0")
    print("SCORING DEVICE:", torch.cuda.get_device_name(0))

    # Each saved array already contains the processed 128×128 Kelvin crop.
    images = np.stack([
        np.load(ACQ / "crops" / f"{index}.npy", allow_pickle=False)
        for index in ids
    ]).astype(np.float32, copy=False)
    images = torch.from_numpy(images[:, None])
    numerics = torch.from_numpy(scaled)

    residuals = {}
    with torch.inference_mode():
        for seed in SEEDS:
            checkpoint = STUDY / f"residual_gpu_seed{seed}/best.pt"
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = SpatialCNN().to(device).eval()
            model.load_state_dict(state["model"], strict=True)

            batches = []
            for start in range(0, len(usable), 64):
                stop = min(start + 64, len(usable))
                predicted = model(
                    images[start:stop].to(device),
                    numerics[start:stop].to(device),
                )
                batches.append(predicted.cpu().numpy())
            residuals[seed] = np.concatenate(batches) * residual_scale
            del model, state

    weights = usable.basin.map(B13_WEIGHTS).to_numpy(dtype=np.float32)[:, None]
    ensemble_residual = np.mean(
        np.stack([residuals[seed] for seed in SEEDS]), axis=0
    )

    # Create all center predictions before reading the scoring targets.
    prior_lon = numeric_inputs.prior_lon.to_numpy()
    prior_lat = numeric_inputs.prior_lat.to_numpy()

    def position(en):
        east, north = np.asarray(en, dtype=float).T
        lon, lat, _ = GEOD.fwd(
            prior_lon, prior_lat,
            np.degrees(np.arctan2(east, north)),
            1000 * np.hypot(east, north),
        )
        return lon, lat

    positions = {
        "motion_prior": (prior_lon, prior_lat),
        "persistence": (
            numeric_inputs.prev_lon.to_numpy(), numeric_inputs.prev_lat.to_numpy()
        ),
        "ridge": position(ridge_en),
        "nonlinear": position(nonlinear_en),
        "b13_ensemble": position(ridge_en + weights * ensemble_residual),
        **{
            f"b13_seed_{seed}": position(ridge_en + weights * residuals[seed])
            for seed in SEEDS
        },
    }

    targets = (
        pd.read_csv(manifest_path, usecols=["target_lon", "target_lat"])
        .iloc[ids]
        .reset_index(drop=True)
    )
    out = usable[[
        "manifest_index", "basin", "storm", "slot", "time", "status", "source_utc"
    ]].copy()
    out["source_offset_minutes"] = (
        pd.to_datetime(out.source_utc, utc=True) - pd.to_datetime(out.time, utc=True)
    ).dt.total_seconds() / 60
    out["target_lon"] = targets.target_lon
    out["target_lat"] = targets.target_lat

    for name, (lon, lat) in positions.items():
        _, _, metres = GEOD.inv(
            lon, lat, targets.target_lon.to_numpy(), targets.target_lat.to_numpy()
        )
        out[f"{name}_lon"] = lon
        out[f"{name}_lat"] = lat
        out[f"{name}_error_km"] = metres / 1000.0

    save_csv(out, PREDICTIONS)
    print(f"PREDICTIONS SAVED | {len(out)} usable frames | {PREDICTIONS}")
    return out


def compare(p):
    exact = p.loc[p.status.eq("ok_exact")].copy()
    exact_counts = exact.groupby(["basin", "storm"])["manifest_index"].transform("size")
    usable_counts = p.groupby(["basin", "storm"])["manifest_index"].transform("size")

    datasets = {
        "exact_min2": exact.loc[exact_counts.ge(2)],
        "exact_all3": exact.loc[exact_counts.eq(3)],
        "exact_or_nearby_min2": p.loc[usable_counts.ge(2)],
    }
    summaries, storm_tables = [], []
    for analysis, rows in datasets.items():
        candidates = ["b13_ensemble"]
        if analysis == "exact_min2":
            candidates += [f"b13_seed_{seed}" for seed in SEEDS]

        for basin, frames in rows.groupby("basin", sort=True):
            # Draw paired samples of whole storms. Use the same draws across
            # comparisons for this analysis in this basin.
            storm_ids = sorted(frames.storm.unique())
            n_storms = len(storm_ids)
            draws = np.random.default_rng(20261206).integers(
                0, n_storms, size=(20_000, n_storms)
            )

            for candidate in candidates:
                comparators = ["nonlinear", "ridge"]
                if candidate == "b13_ensemble":
                    comparators += ["motion_prior", "persistence"]

                for comparator in comparators:
                    comparable = frames[[
                        "storm", f"{candidate}_error_km", f"{comparator}_error_km"
                    ]].rename(columns={
                        f"{candidate}_error_km": "candidate_km",
                        f"{comparator}_error_km": "comparator_km",
                    })
                    if not np.isfinite(
                        comparable[["candidate_km", "comparator_km"]]
                    ).all().all():
                        print(f"UNAVAILABLE | {analysis} {basin} {comparator}: "
                              "nonfinite error on the common frame set")
                        continue

                    paired = (
                        comparable.groupby("storm")[["candidate_km", "comparator_km"]]
                        .mean().reindex(storm_ids)
                    )
                    paired["gain_km"] = paired.comparator_km - paired.candidate_km
                    gain = paired.gain_km.to_numpy()
                    if n_storms >= 2:
                        lo, hi = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
                    else:
                        lo, hi = np.nan, np.nan

                    purpose = analysis
                    if analysis == "exact_min2" and candidate == "b13_ensemble":
                        if basin == "WP" and comparator == "nonlinear":
                            purpose = "PRIMARY"
                        elif basin == "AU" and comparator == "nonlinear":
                            purpose = "AU_SECONDARY"
                        elif comparator == "ridge":
                            purpose = "DIRECT_CNN_CORRECTION"

                    summaries.append({
                        "purpose": purpose,
                        "analysis": analysis,
                        "basin": basin,
                        "candidate": candidate,
                        "comparator": comparator,
                        "storms": n_storms,
                        "frames": len(comparable),
                        "candidate_storm_mean_km": paired.candidate_km.mean(),
                        "comparator_storm_mean_km": paired.comparator_km.mean(),
                        "gain_km": gain.mean(),
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "storms_improved_pct": 100 * (gain > 0).mean(),
                        "candidate_frame_mean_km": comparable.candidate_km.mean(),
                        "comparator_frame_mean_km": comparable.comparator_km.mean(),
                        "candidate_frame_median_km": comparable.candidate_km.median(),
                        "comparator_frame_median_km": comparable.comparator_km.median(),
                        "candidate_frame_p90_km": comparable.candidate_km.quantile(0.90),
                        "comparator_frame_p90_km": comparable.comparator_km.quantile(0.90),
                    })
                    storm_tables.append(
                        paired.reset_index().assign(
                            analysis=analysis, basin=basin,
                            candidate=candidate, comparator=comparator,
                        )
                    )

    if not summaries:
        raise RuntimeError("No storm meets the frozen minimum of two usable frames.")

    summary = pd.DataFrame(summaries)
    storms = pd.concat(storm_tables, ignore_index=True)
    save_csv(storms, STORMS)

    plot_rows = storms.loc[
        storms.analysis.eq("exact_min2")
        & storms.candidate.eq("b13_ensemble")
        & storms.comparator.eq("nonlinear")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, basin in zip(axes, ["WP", "AU"]):
        gains = plot_rows.loc[plot_rows.basin.eq(basin), "gain_km"].sort_values()
        axis.bar(np.arange(1, len(gains) + 1), gains,
                 color=np.where(gains >= 0, "#16776f", "#b75043"))
        axis.axhline(0, color="0.25", linewidth=0.8)
        axis.set_title(f"{basin} · {len(gains)} storms")
        axis.set_xlabel("Storms ordered by paired gain")
    axes[0].set_ylabel("Nonlinear baseline error − B13 error (km)")
    fig.tight_layout()
    fig.savefig(OUT / "paired_b13_vs_nonlinear.png", dpi=160)
    plt.close(fig)

    # Write the summary last. Its presence marks completion for reruns.
    save_csv(summary, SUMMARY)
    return summary


def run_stage5():
    OUT.mkdir(parents=True, exist_ok=True)
    if SUMMARY.is_file():
        print("USING EXISTING COMPLETED STAGE 5 RESULTS")
        summary = pd.read_csv(SUMMARY)
    else:
        if PREDICTIONS.is_file():
            print("USING EXISTING STAGE 5 PREDICTIONS")
            predictions = pd.read_csv(PREDICTIONS)
        else:
            predictions = predict_and_score()
        summary = compare(predictions)

    columns = [
        "purpose", "basin", "comparator", "storms", "frames",
        "candidate_storm_mean_km", "comparator_storm_mean_km",
        "gain_km", "ci95_low", "ci95_high", "storms_improved_pct",
    ]
    main = summary.loc[summary.purpose.isin([
        "PRIMARY", "AU_SECONDARY", "DIRECT_CNN_CORRECTION"
    ]), columns]
    print("\nSTAGE 5 MAIN RESULTS | positive gain favors B13")
    print(main.round(3).to_string(index=False))

    sensitivity = summary.loc[
        summary.analysis.isin(["exact_all3", "exact_or_nearby_min2"])
        & summary.candidate.eq("b13_ensemble")
        & summary.comparator.eq("nonlinear")
    ].rename(columns={"analysis": "scan_subset"})
    print("\nSTAGE 5 SCAN SENSITIVITY | B13 vs nonlinear")
    print(sensitivity[[
        "scan_subset", "basin", "storms", "frames",
        "gain_km", "ci95_low", "ci95_high"
    ]].round(3).to_string(index=False))
    print("\nSTAGE 5 COMPLETE:", OUT)


run_stage5()