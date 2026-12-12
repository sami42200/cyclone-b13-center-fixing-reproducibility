# Extracted verbatim from research_notebook.ipynb cell 110.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyproj
import sklearn
import torch
from pyproj import Geod
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

WORK = Path("/kaggle/working")
STUDY = WORK / "tc_full_rebuild_v1"
EXP = WORK / "tc_b13_expansion_v1"
ARTIFACTS = EXP / "validated_models"

EXPECTED_CASE_SHA = "d91f979fa03e7ace1d656580483e3992d40905f21e412b9cb0eb09b582ac773f"
EXPECTED_PLAN_SHA = "bdbcff736cc7d5995166942319578153923806fc17a076de4ab9509903674d0d"

if (EXP / "final_inference_lock.json").exists():
    raise RuntimeError("Final inference lock already exists. Reuse the locked artifacts.")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_text_atomic(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


assert sha256(EXP / "frozen_cases.csv") == EXPECTED_CASE_SHA
plan_path = EXP / "frozen_analysis_plan.json"
assert sha256(plan_path) == EXPECTED_PLAN_SHA
plan = json.loads(plan_path.read_text())
assert plan["case_list_sha256"] == EXPECTED_CASE_SHA

manifest_path = STUDY / "split_manifest.csv"
mask_path = STUDY / "valid.npy"
ridge_path = STUDY / "ridge_train_only.joblib"
assert sha256(manifest_path) == plan["manifest_sha256"]
assert sha256(mask_path) == plan["valid_mask_sha256"]
assert sha256(ridge_path) == plan["ridge_sha256"]
assert torch.cuda.is_available(), "Enable the Kaggle GPU accelerator for the CNN replay."
device = torch.device("cuda:0")
print("VALIDATION DEVICE:", torch.cuda.get_device_name(0), flush=True)

# Reusable inference code. The feature order, model and normalization come
# from the notebook's verified restoration cell.
core_source = """import numpy as np
import pandas as pd
import torch
from torch import nn


def original_features(frame):
    day = pd.to_datetime(frame["time"], utc=True).dt.dayofyear.to_numpy(dtype=np.float32)
    wind = np.nan_to_num(frame["prev_wind"].to_numpy(dtype=np.float32), nan=-1.0)
    lon = np.deg2rad(frame["prior_lon"].to_numpy(dtype=np.float32))
    return np.column_stack([
        frame["prior_lat"].to_numpy(dtype=np.float32),
        np.sin(lon),
        np.cos(lon),
        frame["vx6"].to_numpy(dtype=np.float32),
        frame["vy6"].to_numpy(dtype=np.float32),
        frame["smooth_vx6"].to_numpy(dtype=np.float32),
        frame["smooth_vy6"].to_numpy(dtype=np.float32),
        wind,
        (wind >= 0).astype(np.float32),
        np.sin(2 * np.pi * day / 365.25),
        np.cos(2 * np.pi * day / 365.25),
        frame["basin"].eq("AU").to_numpy(dtype=np.float32),
    ])


class RestoredSpatialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (3, 16, 32, 64, 96)
        layers = []
        for in_channels, out_channels in zip(widths[:-1], widths[1:]):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
                nn.AvgPool2d(2),
            ])
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Sequential(nn.Linear(6156, 128), nn.SiLU(), nn.Linear(128, 2))
        axis = torch.linspace(-1, 1, 128)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((xx, yy))[None], persistent=False)

    def forward(self, image_kelvin, numeric):
        image = (image_kelvin - 170.0) / 130.0
        coords = self.coordinates.expand(len(image), -1, -1, -1)
        encoded = self.encoder(torch.cat((image, coords), dim=1))
        return self.head(torch.cat((encoded, numeric), dim=1))
"""

core = {}
exec(compile(core_source, "inference_core.py", "exec"), core)
original_features = core["original_features"]
RestoredSpatialCNN = core["RestoredSpatialCNN"]

valid = np.load(mask_path, mmap_mode="r", allow_pickle=False)
assert valid.shape == (23_815,)

# Keep original CSV row indices for the image memmap. Materialize target
# columns only for rows that pass the train/validation and validity filters.
text_cols = ["basin", "storm", "time", "split"]
numeric_cols = [
    "prior_lat", "prior_lon", "prev_wind", "vx6", "vy6",
    "smooth_vx6", "smooth_vy6", "target_dx", "target_dy",
    "target_lat", "target_lon",
]
data_rows = []
with manifest_path.open(newline="", encoding="utf-8") as stream:
    reader = csv.DictReader(stream)
    assert set(text_cols + numeric_cols) <= set(reader.fieldnames or [])
    for index, row in enumerate(reader):
        if row["split"] not in {"train", "val"} or valid[index] != 1:
            continue
        record = {"manifest_index": index}
        record.update({name: row[name] for name in text_cols + numeric_cols})
        data_rows.append(record)

data = pd.DataFrame(data_rows).set_index("manifest_index")
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors="raise")

train = data.loc[data.split.eq("train")]
val = data.loc[data.split.eq("val")]
assert (len(train), len(val)) == (16_112, 3_473), (len(train), len(val))
assert set(zip(train.basin, train.storm)).isdisjoint(zip(val.basin, val.storm))

x_train = original_features(train)
x_val = original_features(val)
y_train = train[["target_dx", "target_dy"]].to_numpy(dtype=np.float32)
assert x_train.shape[1] == x_val.shape[1] == 12
assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
assert np.isfinite(y_train).all()

# The Ridge file is from your verified private checkpoint.
ridge = joblib.load(ridge_path)
train_ridge = ridge.predict(x_train).astype(np.float32)
val_ridge = ridge.predict(x_val).astype(np.float32)
scaler = StandardScaler().fit(x_train)
residual_scale = np.maximum(
    np.std(y_train - train_ridge, axis=0), 1.0
).astype(np.float32)
val_numeric = torch.as_tensor(
    scaler.transform(x_val).astype(np.float32), device=device
)

geod = Geod(ellps="WGS84")
val_keys = val[["basin", "storm"]]


def validation_errors(displacement):
    east, north = np.asarray(displacement).T
    lon, lat, _ = geod.fwd(
        val.prior_lon.to_numpy(), val.prior_lat.to_numpy(),
        np.degrees(np.arctan2(east, north)), 1000 * np.hypot(east, north),
    )
    _, _, metres = geod.inv(
        lon, lat, val.target_lon.to_numpy(), val.target_lat.to_numpy()
    )
    errors = metres / 1000.0
    assert np.isfinite(errors).all()
    return errors


def basin_scores(errors):
    return (
        val_keys.assign(error_km=errors)
        .groupby(["basin", "storm"]).error_km.mean()
        .groupby(level="basin").mean()
    )


replay = {"Ridge": float(basin_scores(validation_errors(val_ridge)).mean())}
crop_cache = np.load(STUDY / "crops_128.npy", mmap_mode="r", allow_pickle=False)
assert crop_cache.shape == (23_815, 128, 128)
val_indices = val.index.to_numpy()

for seed, expected_epoch in [(42, 6), (123, 7)]:
    path = STUDY / f"residual_gpu_seed{seed}/best.pt"
    assert sha256(path) == plan["checkpoint_sha256"][str(seed)], path
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert int(state["epoch"]) == expected_epoch

    model = RestoredSpatialCNN().to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(val), 128):
            stop = min(start + 128, len(val))
            images = torch.as_tensor(
                np.asarray(crop_cache[val_indices[start:stop]], dtype=np.float32)[:, None],
                device=device,
            )
            batches.append(model(images, val_numeric[start:stop]).cpu().numpy())

    correction = np.concatenate(batches) * residual_scale
    replay[f"Seed {seed}"] = float(
        basin_scores(validation_errors(val_ridge + correction)).mean()
    )
    del model, state

references = {"Ridge": 42.2638, "Seed 42": 39.9729, "Seed 123": 40.1271}
print("\nVALIDATION REPLAY | storm-weighted within basin, equal weight across basins")
for name, expected in references.items():
    print(f"{name:8s} restored={replay[name]:.4f} km | original={expected:.4f} km")
assert all(abs(replay[k] - v) < 0.01 for k, v in references.items()), (
    "Validation replay failed. Stop before fitting the nonlinear comparator."
)

# Fit the prespecified grid on training rows and compare on validation rows.
configuration = plan["nonlinear_baseline"]
grid = configuration["grid"]
fixed = configuration["fixed_params"]
rows, fitted = [], {}
with threadpool_limits(limits=4):
    for leaves, l2 in itertools.product(grid["max_leaf_nodes"], grid["l2_regularization"]):
        models = []
        for axis in range(2):
            estimator = HistGradientBoostingRegressor(
                **fixed, max_leaf_nodes=leaves, l2_regularization=l2
            )
            estimator.fit(x_train, y_train[:, axis])
            models.append(estimator)

        vectors = np.column_stack([estimator.predict(x_val) for estimator in models])
        scores = basin_scores(validation_errors(vectors))
        row = {
            "max_leaf_nodes": leaves,
            "l2_regularization": l2,
            "AU_km": float(scores["AU"]),
            "WP_km": float(scores["WP"]),
            "equal_basin_km": float(scores.mean()),
        }
        rows.append(row)
        fitted[(leaves, l2)] = models
        print(f"NONLINEAR VALIDATION | {row}", flush=True)

results = pd.DataFrame(rows).sort_values(
    ["equal_basin_km", "max_leaf_nodes", "l2_regularization"],
    ascending=[True, True, False],
).reset_index(drop=True)
winner = results.iloc[0]
chosen = (int(winner.max_leaf_nodes), float(winner.l2_regularization))

# Save the exact training-only preprocessing and selected fitted comparator.
ARTIFACTS.mkdir(parents=True, exist_ok=True)
core_path = ARTIFACTS / "inference_core.py"
if core_path.exists() and core_path.read_text(encoding="utf-8") != core_source:
    raise RuntimeError(f"Existing inference code differs: {core_path}")
write_text_atomic(core_path, core_source)

payloads = {
    "cnn_numeric_preprocessing.joblib": {
        "numeric_scaler": scaler,
        "residual_scale": residual_scale,
    },
    "nonlinear_image_free.joblib": {
        "east": fitted[chosen][0],
        "north": fitted[chosen][1],
    },
}
for name, payload in payloads.items():
    destination = ARTIFACTS / name
    temporary = destination.with_name(destination.name + ".tmp")
    joblib.dump(payload, temporary, compress=3)
    temporary.replace(destination)

grid_path = ARTIFACTS / "nonlinear_validation_grid.csv"
write_text_atomic(grid_path, results.to_csv(index=False, lineterminator="\n"))

receipt = {
    "status": "Validation replay passed and nonlinear comparator selected",
    "case_list_sha256": EXPECTED_CASE_SHA,
    "analysis_plan_sha256": EXPECTED_PLAN_SHA,
    "ridge_sha256": plan["ridge_sha256"],
    "checkpoint_sha256": plan["checkpoint_sha256"],
    "train_frames": len(train),
    "validation_frames": len(val),
    "validation_replay_km": replay,
    "selected_nonlinear": {
        "max_leaf_nodes": chosen[0],
        "l2_regularization": chosen[1],
        "validation_km": {
            "AU": float(winner.AU_km),
            "WP": float(winner.WP_km),
            "equal_basin": float(winner.equal_basin_km),
        },
    },
    "sha256": {
        name: sha256(ARTIFACTS / name)
        for name in [core_path.name, grid_path.name, *payloads]
    },
    "versions": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "pyproj": pyproj.__version__,
    },
}
receipt_path = ARTIFACTS / "stage3_validation_receipt.json"
write_text_atomic(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")

print("\nSELECTED NONLINEAR BASELINE")
print(results.head(1).to_string(index=False))
print(f"Ridge validation: {replay['Ridge']:.4f} km")
print("STAGE 3 COMPLETE:", receipt_path)
print("STAGE 3 RECEIPT SHA256:", sha256(receipt_path))