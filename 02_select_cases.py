# Extracted verbatim from research_notebook.ipynb cell 109.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
STUDY = WORK / "tc_full_rebuild_v1"
OUT = WORK / "tc_b13_expansion_v1"

OWNER = "soumyadeep142"
RESULT_SLUG = "cyclone-b13-results-101987a7181572bb"
MANIFEST_SHA = "f66c11ce079b497d7f073436816796520fb7175d6da69df7aa556d25136f2b51"
PREVIOUS_SAMPLE_SHA = "101987a7181572bb31edc225d04b94135681d1868f8672e8d497188f843c82c6"
EXPECTED_STORMS = {"AU": 33, "WP": 59}
SEEDS = (42, 123)
WINDOW_START = "2020-01-01T00:00:00Z"
WINDOW_STOP = "2022-12-01T00:00:00Z"  # Exclusive
STORM_KEYS = ["basin", "storm"]
FRAME_KEYS = STORM_KEYS + ["time"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_file(path, payload):
    """Create on the first run. On reruns, require exactly the same bytes."""
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen file differs: {path}")
        return "UNCHANGED"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return "CREATED"


locations = [
    INPUT / "datasets" / OWNER / RESULT_SLUG,
    INPUT / OWNER / RESULT_SLUG,
    INPUT / RESULT_SLUG,
]
previous_root = next(
    (p for p in locations if (p / "frozen_sample.csv").is_file()), None
)
if previous_root is None:
    raise FileNotFoundError(f"Mount {OWNER}/{RESULT_SLUG} with Kaggle Add Input.")

manifest_path = STUDY / "split_manifest.csv"
valid_path = STUDY / "valid.npy"
sample_path = previous_root / "frozen_sample.csv"
previous_protocol_path = previous_root / "frozen_protocol.json"
results_checksums = json.loads((previous_root / "results_checksums.json").read_text())

assert sha256(manifest_path) == MANIFEST_SHA, "Restored manifest differs"
assert sha256(sample_path) == PREVIOUS_SAMPLE_SHA, "Prior B13 sample differs"
assert sha256(previous_protocol_path) == results_checksums["frozen_protocol.json"]
previous_protocol = json.loads(previous_protocol_path.read_text())
assert previous_protocol["base_manifest_sha256"] == MANIFEST_SHA
assert previous_protocol["sample_sha256"] == PREVIOUS_SAMPLE_SHA

checkpoint_hashes = {}
for seed in SEEDS:
    checkpoint = STUDY / f"residual_gpu_seed{seed}/best.pt"
    current_hash = sha256(checkpoint)
    assert current_hash == previous_protocol["checkpoint_sha256"][str(seed)], checkpoint
    checkpoint_hashes[str(seed)] = current_hash

ridge_hash = sha256(STUDY / "ridge_train_only.joblib")
weights = previous_protocol["weights"]
assert weights == {"AU": 0.50, "WP": 0.75}, f"Unexpected B13 weights: {weights}"

# Read selection metadata only. Targets and scored errors are excluded.
columns = FRAME_KEYS + ["split", "image_path", "prior_lat", "prior_lon"]
m = pd.read_csv(manifest_path, usecols=columns)
m["time"] = pd.to_datetime(m["time"], utc=True, errors="raise")
m["manifest_index"] = m.index

valid = np.load(valid_path, mmap_mode="r", allow_pickle=False)
assert len(m) == 23_815 and valid.shape == (len(m),)
assert np.isin(valid, [0, 1]).all()
assert not m.duplicated(FRAME_KEYS).any()
assert m.groupby(STORM_KEYS)["split"].nunique().max() == 1

previous = pd.read_csv(sample_path, usecols=FRAME_KEYS)
previous["time"] = pd.to_datetime(previous["time"], utc=True, errors="raise")
assert len(previous) == 60 and not previous.duplicated(FRAME_KEYS).any()
previous_storms = previous[STORM_KEYS].drop_duplicates()
assert len(previous_storms) == 20
assert len(previous.merge(m.loc[m.split.eq("test"), FRAME_KEYS], on=FRAME_KEYS)) == 60

sensor_regex = r"-(?:HMW8|HMWR8|H8|H08|HIMAWARI8|HIMAWARI08)-\d+\.H5$"
eligible = m.loc[
    m.split.eq("test")
    & (valid == 1)
    & m.image_path.str.upper().str.contains(sensor_regex, regex=True, na=False)
    & np.isfinite(m.prior_lat)
    & np.isfinite(m.prior_lon)
    & m.time.ge(pd.Timestamp(WINDOW_START))
    & m.time.lt(pd.Timestamp(WINDOW_STOP))
].merge(
    previous_storms.assign(previous_b13=True), on=STORM_KEYS, how="left"
)
eligible = eligible.loc[~eligible.previous_b13.eq(True)]
eligible = eligible.sort_values(STORM_KEYS + ["time", "manifest_index"])


def three_ranks(n):
    """Approximate quartile ranks with three distinct rows even when n is 3 or 4."""
    if n < 3:
        raise ValueError("At least three eligible frames required")
    nominal = np.rint(np.array([0.25, 0.50, 0.75]) * (n - 1)).astype(int)
    chosen = []
    for j, rank in enumerate(nominal):
        lower = chosen[-1] + 1 if chosen else 0
        upper = n - (3 - j)
        chosen.append(min(max(int(rank), lower), upper))
    assert len(set(chosen)) == 3 and 0 <= chosen[0] < chosen[-1] < n
    return chosen


selected = []
for _, group in eligible.groupby(STORM_KEYS, sort=True):
    if len(group) >= 3:
        chosen = group.iloc[three_ranks(len(group))].copy()
        chosen["slot"] = [1, 2, 3]
        chosen["eligible_frames_in_storm"] = len(group)
        selected.append(chosen)

keep = [
    "basin", "storm", "slot", "time", "manifest_index",
    "prior_lat", "prior_lon", "eligible_frames_in_storm",
]
cases = pd.concat(selected, ignore_index=True)[keep]
cases = cases.sort_values(STORM_KEYS + ["slot"]).reset_index(drop=True)
storm_counts = cases.groupby("basin")["storm"].nunique().to_dict()

assert storm_counts == EXPECTED_STORMS, f"Unexpected storm counts: {storm_counts}"
assert len(cases) == 276 and cases.manifest_index.nunique() == 276
assert cases.groupby(STORM_KEYS).size().eq(3).all()
assert cases.merge(previous_storms, on=STORM_KEYS).empty

csv_cases = cases.copy()
csv_cases["time"] = csv_cases["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
case_bytes = csv_cases.to_csv(
    index=False, lineterminator="\n", float_format="%.17g"
).encode("utf-8")
case_hash = hashlib.sha256(case_bytes).hexdigest()

plan = {
    "version": "tc_b13_expansion_v1",
    "status": "Locally frozen retrospective case list and analysis plan",
    "case_list_sha256": case_hash,
    "manifest_sha256": MANIFEST_SHA,
    "valid_mask_sha256": sha256(valid_path),
    "previous_b13_sample_sha256": PREVIOUS_SAMPLE_SHA,
    "checkpoint_sha256": checkpoint_hashes,
    "ridge_sha256": ridge_hash,
    "previous_b13_protocol_sha256": sha256(previous_protocol_path),
    "exposure": (
        "Earlier B13 storms excluded by basin and storm ID. Original archive "
        "scoring ledger unavailable at freeze. Prior archive exposure unresolved."
    ),
    "dates_utc": {"start_inclusive": WINDOW_START, "stop_exclusive": WINDOW_STOP},
    "selection": {
        "partition": "test",
        "sensor": "Himawari-8 AHI B13 full disk",
        "eligibility": "Rebuilt archive-valid mask, recognized H8 token, finite motion prior",
        "storm_counts": EXPECTED_STORMS,
        "frames_planned": len(cases),
        "frames_per_storm": 3,
        "rule": "All eligible storms; three distinct rows nearest 25/50/75% time ranks",
        "frame_replacement": "None. Keep missing and rejected case IDs in the disposition log.",
    },
    "crop": {
        "center": "Frozen retrospective motion prior",
        "coordinates": "WGS84 geodesic east/north grid, north up",
        "width_m": 1_250_000,
        "sample_grid": [256, 256],
        "sample_method": "Bilinear sampling in source image, align_corners=True",
        "model_input": "2x2 average pooling to 128x128; clip 170–300 K; normalize (K-170)/130",
    },
    "analysis": {
        "primary_region": "WP",
        "secondary_region": "AU",
        "candidate": "Ridge plus basin-weighted mean EN residual of seeds 42 and 123",
        "correction_weights": weights,
        "primary_comparator": "Nonlinear image-free baseline using the same predictors as Ridge",
        "direct_correction_comparator": "Frozen Ridge",
        "other_comparators": ["Motion prior", "Persistence if supported by verified history"],
        "primary_scan_rule": "Exact nominal UTC B13 scan, complete and passing crop QC",
        "minimum_exact_frames_per_storm": 2,
        "sensitivities": [
            "Restrict to storms with all three exact frames",
            "Separate nearby-scan run: exact, then -10, then +10 minutes",
            "Report individual seeds separately",
        ],
        "endpoint": (
            "WGS84 geodesic error; comparator minus candidate in km; "
            "mean within storm, then equal weight across storms within basin"
        ),
        "paired_bootstrap": {"unit": "storm", "draws": 20_000, "seed": 20261206, "ci": 0.95},
    },
    "nonlinear_baseline": {
        "estimator": "HistGradientBoostingRegressor, separate east/north targets",
        "feature_source": "Identical numeric input columns to frozen Ridge",
        "fit_split": "train only",
        "select_split": "validation only",
        "selection_metric": "Lowest equal-basin mean of storm-mean WGS84 errors",
        "fixed_params": {
            "loss": "squared_error",
            "learning_rate": 0.05,
            "max_iter": 300,
            "early_stopping": False,
            "min_samples_leaf": 20,
            "random_state": 20261206,
        },
        "grid": {"max_leaf_nodes": [7, 15, 31], "l2_regularization": [0.0, 1.0]},
        "tie_break": "Smaller max_leaf_nodes, then larger l2_regularization",
    },
    "inference_gate": (
        "Replay saved validation scores, finish validation-only baseline selection, "
        "verify the crop implementation, and write a separate final inference lock "
        "containing fitted artifact hashes and code hashes before scoring test cases."
    ),
}
plan_bytes = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode("utf-8")

OUT.mkdir(parents=True, exist_ok=True)
# Check both files before writing either one.
outputs = {
    OUT / "frozen_cases.csv": case_bytes,
    OUT / "frozen_analysis_plan.json": plan_bytes,
}
for path, payload in outputs.items():
    if path.exists() and path.read_bytes() != payload:
        raise RuntimeError(f"Frozen file differs: {path}")
for path, payload in outputs.items():
    print(f"{freeze_file(path, payload)} {path.name} | SHA256 {hashlib.sha256(payload).hexdigest()}")

coverage = cases.groupby("basin").agg(
    planned_storms=("storm", "nunique"),
    planned_frames=("slot", "size"),
    unique_nominal_scans=("time", "nunique"),
)
print("\nFROZEN COVERAGE")
print(coverage.to_string())
print("\nMODEL CHECKPOINTS MATCH PRIOR B13 PROTOCOL:", checkpoint_hashes)
print("ARCHIVE EXPOSURE: unresolved; prior B13 storms excluded.")
print("STAGE 2 CASE FREEZE COMPLETE:", OUT)