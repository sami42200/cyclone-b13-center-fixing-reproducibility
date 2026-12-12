# Extracted verbatim from research_notebook.ipynb cell 111.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import torch

WORK = Path("/kaggle/working")
STUDY = WORK / "tc_full_rebuild_v1"
EXP = WORK / "tc_b13_expansion_v1"
MODELS = EXP / "validated_models"
LOCK = EXP / "final_inference_lock.json"

EXPECTED_STAGE3_SHA = "237ce3db1fd1028a60d7acfb1488e58dfbd8b39697071eca5121e278650415f2"
EXPECTED_CASE_SHA = "d91f979fa03e7ace1d656580483e3992d40905f21e412b9cb0eb09b582ac773f"
EXPECTED_PLAN_SHA = "bdbcff736cc7d5995166942319578153923806fc17a076de4ab9509903674d0d"

REFERENCES = {
    "AU": (4044, "AU-201726_4044_B13_prior_centred.npy"),
    "WP": (18824, "WP-201705_18824_B13_prior_centred.npy"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def save_exact(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Existing verified artifact differs: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


receipt_path = MODELS / "stage3_validation_receipt.json"
plan_path = EXP / "frozen_analysis_plan.json"
assert sha256(receipt_path) == EXPECTED_STAGE3_SHA
assert sha256(plan_path) == EXPECTED_PLAN_SHA
assert sha256(EXP / "frozen_cases.csv") == EXPECTED_CASE_SHA

receipt = json.loads(receipt_path.read_text())
plan = json.loads(plan_path.read_text())
assert receipt["case_list_sha256"] == plan["case_list_sha256"] == EXPECTED_CASE_SHA
assert receipt["analysis_plan_sha256"] == EXPECTED_PLAN_SHA
assert receipt["ridge_sha256"] == plan["ridge_sha256"]
assert receipt["checkpoint_sha256"] == plan["checkpoint_sha256"]
assert sha256(STUDY / "split_manifest.csv") == plan["manifest_sha256"]
assert sha256(STUDY / "valid.npy") == plan["valid_mask_sha256"]
assert sha256(STUDY / "ridge_train_only.joblib") == plan["ridge_sha256"]
for filename, expected in receipt["sha256"].items():
    assert sha256(MODELS / filename) == expected, filename
for seed, expected in plan["checkpoint_sha256"].items():
    assert sha256(STUDY / f"residual_gpu_seed{seed}/best.pt") == expected, seed

assert torch.cuda.is_available(), "Enable the Kaggle T4."
device = torch.device("cuda:0")

if importlib.util.find_spec("satpy") is None:
    print("Satpy missing. Installing the notebook's version, 0.60.0.", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "satpy==0.60.0"])

import satpy
from satpy import Scene

# This same module will crop the locked cases in Stage 4B.
crop_source = """import numpy as np
import torch
import torch.nn.functional as F
from pyproj import Geod

_GEOD = Geod(ellps="WGS84")


def motion_grid(prior_lat, prior_lon):
    size = 256
    axis = (np.arange(size, dtype=np.float64) - (size - 1) / 2)
    axis *= 1_250_000.0 / size
    east, north = np.meshgrid(axis, -axis)
    azimuth = np.degrees(np.arctan2(east, north))
    distance = np.hypot(east, north)
    lon, lat, _ = _GEOD.fwd(
        np.full_like(east, float(prior_lon)),
        np.full_like(north, float(prior_lat)),
        azimuth, distance,
    )
    return lon, lat


@torch.inference_mode()
def crop_b13(channel, prior_lat, prior_lon, device):
    if channel.attrs.get("units") != "K":
        raise ValueError("Expected B13 brightness temperature in kelvin")

    lon, lat = motion_grid(prior_lat, prior_lon)
    col, row = channel.attrs["area"].get_array_coordinates_from_lonlat(lon, lat)
    col = np.ma.filled(np.ma.asarray(col, dtype=np.float64), np.nan)
    row = np.ma.filled(np.ma.asarray(row, dtype=np.float64), np.nan)
    pixels = np.asarray(channel.values, dtype=np.float32)
    height, width = pixels.shape

    inside = (
        np.isfinite(col) & np.isfinite(row)
        & (col >= 0) & (col <= width - 1)
        & (row >= 0) & (row <= height - 1)
    )
    if not inside.all():
        raise ValueError("Part of the motion-prior grid falls outside this B13 scene")

    left = int(np.floor(col.min()))
    top = int(np.floor(row.min()))
    right = min(width, int(np.ceil(col.max())) + 2)
    bottom = min(height, int(np.ceil(row.max())) + 2)
    if right - left < 2 or bottom - top < 2:
        raise ValueError("B13 tile is too small for bilinear sampling")

    tile = torch.as_tensor(
        np.ascontiguousarray(pixels[top:bottom, left:right]),
        dtype=torch.float32, device=device,
    )[None, None]
    gx = 2 * (col - left) / (right - left - 1) - 1
    gy = 2 * (row - top) / (bottom - top - 1) - 1
    grid = torch.as_tensor(
        np.stack((gx, gy), axis=-1)[None], dtype=torch.float32, device=device,
    )
    sampled = F.grid_sample(tile, grid, mode="bilinear", align_corners=True)
    if not bool(torch.isfinite(sampled).all()):
        raise ValueError("B13 crop contains invalid temperatures")

    pooled = F.avg_pool2d(sampled, kernel_size=2)
    return pooled[0, 0].clamp(170, 300).cpu().numpy()
"""

module = {}
exec(compile(crop_source, "b13_crop.py", "exec"), module)
crop_b13 = module["crop_b13"]

manifest = pd.read_csv(
    STUDY / "split_manifest.csv",
    usecols=["basin", "storm", "split", "time", "prior_lat", "prior_lon"],
)
raw_pattern = re.compile(
    r"HS_H08_(\d{8}_\d{4})_B13_FLDK_R20_S(\d{2})(\d{2})"
    r"\.DAT(?:\.bz2)?$",
    flags=re.IGNORECASE,
)
by_stamp = {}
for path in sorted(STUDY.rglob("*B13*")):
    match = raw_pattern.fullmatch(path.name)
    if match and path.is_file():
        stamp, segment, total = match.groups()
        by_stamp.setdefault(stamp, {}).setdefault((int(segment), int(total)), path)

diagnostics = STUDY / "independent_geometry_check"
rows = []
reference_provenance = {}
for basin, (index, filename) in REFERENCES.items():
    frame = manifest.iloc[index]
    assert frame.basin == basin and frame.split == "val", (basin, index, frame.split)

    reference_paths = sorted(p for p in diagnostics.rglob(filename) if p.is_file())
    if len(reference_paths) != 1:
        raise RuntimeError(f"Expected one saved crop for {basin}: {filename}; found {reference_paths}")
    reference_path = reference_paths[0]
    reference = np.load(reference_path, allow_pickle=False).astype(np.float32)
    assert reference.shape == (128, 128) and np.isfinite(reference).all()

    stamp = pd.Timestamp(frame.time).strftime("%Y%m%d_%H%M")
    candidates = by_stamp.get(stamp, {})
    sources = None
    for total in (1, 10):
        if all((segment, total) in candidates for segment in range(1, total + 1)):
            sources = [candidates[segment, total] for segment in range(1, total + 1)]
            break
    if sources is None:
        raise FileNotFoundError(
            f"No complete saved B13 scan for {basin}, row {index}, time {stamp}. "
            f"Found segment keys: {sorted(candidates)}"
        )

    print(f"REBUILDING REFERENCE | {basin} | row {index} | {stamp}", flush=True)
    scene = Scene(reader="ahi_hsd", filenames=[str(p) for p in sources])
    scene.load(["B13"], calibration="brightness_temperature")
    channel = scene["B13"]
    rebuilt = crop_b13(channel, frame.prior_lat, frame.prior_lon, device)
    assert rebuilt.shape == (128, 128) and np.isfinite(rebuilt).all()

    diff = np.abs(rebuilt - reference)
    rows.append({
        "basin": basin,
        "manifest_index": index,
        "source_stamp_utc": stamp,
        "segments": len(sources),
        "mae_K": float(diff.mean()),
        "p95_K": float(np.quantile(diff, 0.95)),
        "max_K": float(diff.max()),
    })
    reference_provenance[basin] = {
        "manifest_index": index,
        "reference_crop": reference_path.name,
        "reference_crop_sha256": sha256(reference_path),
        "source_files": {p.name: sha256(p) for p in sources},
    }
    del channel, scene

parity = pd.DataFrame(rows)
print("\nB13 REFERENCE PARITY | 256 grid, pooled to 128")
print(parity.round(6).to_string(index=False))
assert parity.mae_K.le(0.15).all() and parity.p95_K.le(0.30).all(), (
    "Reference crop parity failed. Send this table before processing any new case."
)

crop_path = EXP / "b13_crop.py"
crop_bytes = crop_source.encode("utf-8")
parity_path = EXP / "b13_reference_parity.csv"
parity_bytes = parity.to_csv(index=False, lineterminator="\n").encode("utf-8")
lock_data = {
    "status": "Frozen cases, model artifacts and verified B13 crop implementation",
    "case_list_sha256": EXPECTED_CASE_SHA,
    "analysis_plan_sha256": EXPECTED_PLAN_SHA,
    "stage3_validation_receipt_sha256": EXPECTED_STAGE3_SHA,
    "manifest_sha256": plan["manifest_sha256"],
    "valid_mask_sha256": plan["valid_mask_sha256"],
    "ridge_sha256": plan["ridge_sha256"],
    "cnn_checkpoint_sha256": plan["checkpoint_sha256"],
    "validated_model_artifact_sha256": receipt["sha256"],
    "crop_code_sha256": hashlib.sha256(crop_bytes).hexdigest(),
    "reference_parity_csv_sha256": hashlib.sha256(parity_bytes).hexdigest(),
    "reference_provenance": reference_provenance,
    "reference_limits_K": {"mae": 0.15, "p95": 0.30},
    "versions": {
        "satpy": satpy.__version__,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pyproj": pyproj.__version__,
    },
}
save_exact(crop_path, crop_bytes)
save_exact(parity_path, parity_bytes)
save_exact(LOCK, json_bytes(lock_data))

print("\nFINAL INFERENCE LOCK:", LOCK)
print("FINAL INFERENCE LOCK SHA256:", sha256(LOCK))
print("STAGE 4A COMPLETE")