# Extracted verbatim from research_notebook.ipynb cell 115.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

import gc
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from pyproj import Geod
from satpy import Scene
from tqdm.auto import tqdm

WORK = Path("/kaggle/working")
STUDY = WORK / "tc_full_rebuild_v1"
EXP = WORK / "tc_b13_expansion_v1"
MODELS = EXP / "validated_models"
GEOMETRY = STUDY / "independent_geometry_check/paired_b13_v1"
OLD = GEOMETRY / "five_frames_per_storm"
OUT = EXP / "matched_crop_diagnostic_v1"

SAMPLE = OLD / "sample_100.csv"
SAVED_SCORES = OLD / "fixed_weight_frame_results.csv"
FRAME_RESULTS = OUT / "frame_results.csv"
STATUS = OUT / "case_status.csv"
SUMMARY = OUT / "comparison_summary.csv"
STORM_RESULTS = OUT / "paired_storm_results.csv"

SEEDS = (42, 123)
WEIGHTS = {"AU": 0.50, "WP": 0.75}
GEOD = Geod(ellps="WGS84")

RAW_PATTERN = re.compile(
    r"HS_H08_(\d{8}_\d{4})_B13_FLDK_R20_S(\d{2})(\d{2})"
    r"\.DAT(?:\.bz2)?$",
    re.IGNORECASE,
)


def save_csv(table, destination):
    temporary = destination.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(destination)


def load_functions(path):
    namespace = {}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    return namespace


def index_raw_scenes():
    by_stamp = {}
    for path in sorted(STUDY.rglob("*B13*")):
        match = RAW_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            stamp, part, total = match.groups()
            by_stamp.setdefault(stamp, {}).setdefault(
                (int(part), int(total)), path
            )

    scenes = {}
    for stamp, items in by_stamp.items():
        for total in (1, 10):
            keys = [(part, total) for part in range(1, total + 1)]
            if all(key in items for key in keys):
                scenes[stamp] = [str(items[key]) for key in keys]
                break
    return scenes


def error_km(base, displacement_en):
    east, north = map(float, displacement_en)
    azimuth = np.degrees(np.arctan2(east, north))

    # All arms remain anchored to the original motion prior.
    lon, lat, _ = GEOD.fwd(
        float(base.prior_lon),
        float(base.prior_lat),
        azimuth,
        1000 * np.hypot(east, north),
    )
    _, _, metres = GEOD.inv(
        lon, lat, float(base.target_lon), float(base.target_lat)
    )
    return float(metres / 1000)


def summarize(frame_results):
    comparisons = {
        "oracle_minus_prior": ("oracle_error_km", "saved_prior_error_km"),
        "opposite_minus_prior": ("opposite_error_km", "saved_prior_error_km"),
        "oracle_minus_opposite": ("oracle_error_km", "opposite_error_km"),
    }

    rows, storm_tables = [], []
    for (basin, seed), frames in frame_results.groupby(["basin", "seed"], sort=True):
        for comparison, (left, right) in comparisons.items():
            paired = (
                frames.assign(delta_km=frames[left] - frames[right])
                .groupby("storm", as_index=False)
                .agg(
                    delta_km=("delta_km", "mean"),
                    frames=("manifest_index", "size"),
                )
                .sort_values("storm")
            )
            values = paired.delta_km.to_numpy()

            if len(values) >= 2:
                rng = np.random.default_rng(20261206)
                draws = rng.integers(0, len(values), size=(20_000, len(values)))
                lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            else:
                lo, hi = np.nan, np.nan

            rows.append({
                "basin": basin,
                "seed": seed,
                "comparison": comparison,
                "storms": len(paired),
                "frames": len(frames),
                "delta_km": float(values.mean()),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            })

            storm_tables.append(
                paired.assign(basin=basin, seed=seed, comparison=comparison)
            )

    summary = pd.DataFrame(rows)
    save_csv(pd.concat(storm_tables, ignore_index=True), STORM_RESULTS)
    save_csv(summary, SUMMARY)
    return summary


def run_matched_crop():
    OUT.mkdir(parents=True, exist_ok=True)

    if SUMMARY.is_file():
        print("USING EXISTING MATCHED-CROP RESULTS")
        print(pd.read_csv(SUMMARY).round(3).to_string(index=False))
        return

    for path in (SAMPLE, SAVED_SCORES):
        if not path.is_file():
            raise FileNotFoundError(f"Required restored validation artifact: {path}")

    if not torch.cuda.is_available():
        raise RuntimeError("Enable the T4 in Kaggle for the new crop arms.")
    device = torch.device("cuda:0")

    core = load_functions(MODELS / "inference_core.py")
    crop_b13 = load_functions(EXP / "b13_crop.py")["crop_b13"]
    original_features = core["original_features"]
    spatial_cnn = core["RestoredSpatialCNN"]

    sample = pd.read_csv(
        SAMPLE,
        usecols=["manifest_index", "basin", "storm", "time"],
    )
    sample["time"] = pd.to_datetime(sample.time, utc=True, errors="raise")
    if sample.manifest_index.duplicated().any():
        raise ValueError("Duplicate frame IDs in the saved validation sample.")

    old_scores = pd.read_csv(SAVED_SCORES)
    old_scores = old_scores.loc[old_scores.method.eq("selected_weight")].set_index(
        ["manifest_index", "seed"], verify_integrity=True
    )

    feature_cols = [
        "basin", "storm", "split", "time", "prior_lat", "prior_lon",
        "prev_wind", "vx6", "vy6", "smooth_vx6", "smooth_vy6",
        "target_lat", "target_lon",
    ]
    manifest = pd.read_csv(STUDY / "split_manifest.csv", usecols=feature_cols)
    manifest["time"] = pd.to_datetime(manifest.time, utc=True, errors="raise")

    prep = joblib.load(MODELS / "cnn_numeric_preprocessing.joblib")
    ridge = joblib.load(STUDY / "ridge_train_only.joblib")

    models = {}
    for seed in SEEDS:
        state = torch.load(
            STUDY / f"residual_gpu_seed{seed}/best.pt",
            map_location="cpu",
            weights_only=True,
        )
        model = spatial_cnn().to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        models[seed] = model

    scenes = index_raw_scenes()
    records = (
        pd.read_csv(FRAME_RESULTS).to_dict("records")
        if FRAME_RESULTS.is_file() else []
    )
    status = pd.read_csv(STATUS).to_dict("records") if STATUS.is_file() else []
    completed = {int(row["manifest_index"]) for row in status}

    # Recover cases interrupted after both seed rows were saved but before
    # their completion record was written.
    recovered = 0
    if records:
        saved_frames = pd.DataFrame(records)
        if saved_frames.duplicated(["manifest_index", "seed"]).any():
            raise RuntimeError(f"Duplicate frame/seed results found in {FRAME_RESULTS}")
        for index, group in saved_frames.groupby("manifest_index"):
            index = int(index)
            if set(group.seed.astype(int)) != set(SEEDS):
                raise RuntimeError(f"Partial saved seed pair for frame {index}")
            if index not in completed:
                status.append({
                    "manifest_index": index,
                    "status": "complete",
                    "reason": "",
                })
                completed.add(index)
                recovered += 1
        if recovered:
            save_csv(pd.DataFrame(status), STATUS)

    pending = sample.loc[~sample.manifest_index.isin(completed)]
    print(
        f"MATCHED-CROP START | {len(sample)} validation frames | "
        f"{len(scenes)} complete local scans | "
        f"{len(sample) - len(pending)} already processed | "
        f"GPU: {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    progress = tqdm(
        pending.itertuples(index=False),
        total=len(sample),
        initial=len(sample) - len(pending),
        desc="Matched B13 crops",
        unit="frame",
        dynamic_ncols=True,
    )

    def finish_case(index, outcome, reason=""):
        status.append({
            "manifest_index": index,
            "status": outcome,
            "reason": reason,
        })
        save_csv(pd.DataFrame(status), STATUS)
        progress.set_postfix_str(f"{index}: {outcome}", refresh=False)

    try:
        for frame in progress:
            index = int(frame.manifest_index)
            base = manifest.loc[index]
            assert (
                base.split == "val"
                and base.basin == frame.basin
                and base.storm == frame.storm
                and base.time == frame.time
            ), f"Manifest row does not match the saved case: {index}"

            stamp = frame.time.strftime("%Y%m%d_%H%M")
            files = scenes.get(stamp)
            if not files:
                finish_case(index, "missing_local_raw_scan", stamp)
                continue

            # Mirror the oracle shift around the original motion prior.
            azimuth, _, displacement_m = GEOD.inv(
                float(base.prior_lon), float(base.prior_lat),
                float(base.target_lon), float(base.target_lat),
            )
            opposite_lon, opposite_lat, _ = GEOD.fwd(
                float(base.prior_lon), float(base.prior_lat),
                azimuth + 180.0, displacement_m,
            )

            scene = Scene(reader="ahi_hsd", filenames=files)
            scene.load(["B13"], calibration="brightness_temperature")
            channel = scene["B13"]

            try:
                oracle_crop = crop_b13(channel, base.target_lat, base.target_lon, device)
                opposite_crop = crop_b13(channel, opposite_lat, opposite_lon, device)
            except ValueError as exc:
                expected_qc = (
                    "falls outside this B13 scene",
                    "too small for bilinear sampling",
                    "contains invalid temperatures",
                )
                if not any(reason in str(exc) for reason in expected_qc):
                    raise
                finish_case(index, "new_crop_qc_failed", str(exc))
                continue
            finally:
                del channel, scene
                gc.collect()

            # Both new crops use the original motion-prior numeric inputs.
            x = original_features(manifest.loc[[index]])
            ridge_en = ridge.predict(x).astype(np.float32)[0]
            scaled = prep["numeric_scaler"].transform(x).astype(np.float32)
            x_gpu = torch.as_tensor(scaled, device=device).expand(2, -1)
            images = torch.as_tensor(
                np.stack([oracle_crop, opposite_crop])[:, None],
                dtype=torch.float32,
                device=device,
            ).contiguous()

            frame_records = []
            for seed in SEEDS:
                with torch.inference_mode():
                    residual = (
                        models[seed](images, x_gpu).cpu().numpy()
                        * prep["residual_scale"]
                    )

                source_row = old_scores.loc[(index, seed)]
                weight = WEIGHTS[frame.basin]
                assert np.isclose(float(source_row.weight), weight)
                oracle_en, opposite_en = ridge_en + weight * residual

                frame_records.append({
                    "manifest_index": index,
                    "basin": frame.basin,
                    "storm": frame.storm,
                    "seed": seed,
                    "time_utc": frame.time.isoformat(),
                    "shift_distance_km": displacement_m / 1000.0,
                    "saved_prior_error_km": float(source_row.independent_error_km),
                    "oracle_error_km": error_km(base, oracle_en),
                    "opposite_error_km": error_km(base, opposite_en),
                })

            # Save both seed rows together before recording case completion.
            records.extend(frame_records)
            save_csv(pd.DataFrame(records), FRAME_RESULTS)
            finish_case(index, "complete")
    finally:
        progress.close()

    status_df = pd.DataFrame(status)
    print("\nMATCHED-CROP COVERAGE")
    print(status_df.groupby("status").size().rename("frames").to_string())

    if not records:
        raise RuntimeError("No usable matched pairs. Review case_status.csv.")

    result = pd.DataFrame(records)
    if result.duplicated(["manifest_index", "seed"]).any():
        raise RuntimeError(f"Duplicate frame/seed records in {FRAME_RESULTS}")

    summary = summarize(result)
    print("\nMATCHED-CROP RESULTS | negative means the first arm has lower error")
    print(summary.round(3).to_string(index=False))
    print("\nMATCHED-CROP DIAGNOSTIC COMPLETE:", OUT)


run_matched_crop()