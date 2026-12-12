# Extracted verbatim from research_notebook.ipynb cell 112.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

MODE = "full"  # After PILOT PASS, change to "full" and rerun this same cell.

import gc
import hashlib
import json
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import satpy
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

assert MODE in {"pilot", "full"}

EXP = Path("/kaggle/working/tc_b13_expansion_v1")
OUT = EXP / "b13_acquisition"
CROPS = OUT / "crops"
RECORDS = OUT / "records"
LOCK_PATH = EXP / "final_inference_lock.json"
LOCK_SHA = "d3cdc17e47eb014d85ae471a2b94afc0f1a75cef4d6639ab51df74f60c500801"
BUCKET = "https://noaa-himawari8.s3.amazonaws.com"
XML_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json_atomic(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


assert sha256(LOCK_PATH) == LOCK_SHA, "Inference lock changed"
lock = json.loads(LOCK_PATH.read_text())
case_path = EXP / "frozen_cases.csv"
crop_path = EXP / "b13_crop.py"
assert sha256(case_path) == lock["case_list_sha256"], "Frozen case list changed"
assert sha256(EXP / "frozen_analysis_plan.json") == lock["analysis_plan_sha256"]
assert sha256(crop_path) == lock["crop_code_sha256"], "Locked crop code changed"
assert satpy.__version__ == lock["versions"]["satpy"], "Satpy version differs from parity check"
assert str(torch.__version__) == lock["versions"]["torch"], "Torch version differs from parity check"
assert torch.cuda.is_available(), "Enable the Kaggle T4."

device = torch.device("cuda:0")
crop_module = {}
exec(compile(crop_path.read_text(), str(crop_path), "exec"), crop_module)
crop_b13 = crop_module["crop_b13"]

cases = pd.read_csv(case_path)
cases["time"] = pd.to_datetime(cases.time, utc=True, errors="raise")
assert len(cases) == 276 and cases.manifest_index.nunique() == 276

CROPS.mkdir(parents=True, exist_ok=True)
RECORDS.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods={"GET"},
)))

# Cache small source listings in memory during this run.
listing_cache = {}


def list_scene(timestamp):
    if timestamp in listing_cache:
        return listing_cache[timestamp]

    prefix = f"AHI-L1b-FLDK/{timestamp:%Y/%m/%d/%H%M}/"
    pattern = re.compile(
        rf"HS_H08_{timestamp:%Y%m%d}_{timestamp:%H%M}"
        r"_B13_FLDK_R20_S(\d{2})(\d{2})\.DAT(?:\.bz2)?$",
        re.IGNORECASE,
    )
    response = session.get(
        BUCKET, params={"list-type": "2", "prefix": prefix}, timeout=(15, 60)
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    if root.findtext("s:IsTruncated", default="false", namespaces=XML_NS) == "true":
        raise RuntimeError(f"Unexpected paginated listing at {prefix}")

    by_layout = {}
    for item in root.findall("s:Contents", XML_NS):
        key = item.findtext("s:Key", namespaces=XML_NS)
        match = pattern.fullmatch(Path(key).name)
        if not match:
            continue
        segment, total = map(int, match.groups())
        segments = by_layout.setdefault(total, {})
        if segment in segments:
            raise RuntimeError(f"Duplicate B13 segment: {key}")
        segments[segment] = {
            "key": key,
            "bytes": int(item.findtext("s:Size", namespaces=XML_NS)),
            "etag": item.findtext("s:ETag", default="", namespaces=XML_NS).strip('"'),
        }

    complete = None
    for total in (1, 10):
        segments = by_layout.get(total, {})
        if set(segments) == set(range(1, total + 1)):
            ordered = [segments[i] for i in range(1, total + 1)]
            if all(item["bytes"] > 0 for item in ordered):
                complete = ordered
                break

    listing_cache[timestamp] = complete
    return complete


def download(item, directory):
    target = directory / Path(item["key"]).name
    url = f"{BUCKET}/{quote(item['key'], safe='/')}"
    digest = hashlib.sha256()
    etag = item["etag"].lower()
    md5 = hashlib.md5() if re.fullmatch(r"[0-9a-f]{32}", etag) else None

    with session.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with target.open("wb") as stream:
            for block in response.iter_content(chunk_size=1024 * 1024):
                if not block:
                    continue
                stream.write(block)
                digest.update(block)
                if md5 is not None:
                    md5.update(block)

    if target.stat().st_size != item["bytes"]:
        raise IOError(f"Source byte count differs: {target.name}")
    if md5 is not None and md5.hexdigest() != etag:
        raise IOError(f"Source ETag verification failed: {target.name}")
    return target, {**item, "sha256": digest.hexdigest()}


def case_record(frame):
    index = int(frame.manifest_index)
    return {
        "lock_sha256": LOCK_SHA,
        "manifest_index": index,
        "basin": frame.basin,
        "storm": frame.storm,
        "slot": int(frame.slot),
        "nominal_utc": frame.time.isoformat(),
    }


def load_completed(frame):
    index = int(frame.manifest_index)
    path = RECORDS / f"{index}.json"
    if not path.is_file():
        return None

    record = json.loads(path.read_text())
    for key, value in case_record(frame).items():
        if record.get(key) != value:
            raise RuntimeError(f"Saved case identity changed: {path.name}, {key}")

    if record["status"] in {"ok_exact", "ok_nearby"}:
        saved_crop = CROPS / f"{index}.npy"
        assert sha256(saved_crop) == record["crop_sha256"], saved_crop
    elif record["status"] not in {"no_complete_scan", "crop_qc_failed"}:
        raise RuntimeError(f"Unknown acquisition status: {record['status']}")
    return record


def save_completed(frame, status, **fields):
    index = int(frame.manifest_index)
    record = {**case_record(frame), "status": status, **fields}
    write_json_atomic(RECORDS / f"{index}.json", record)
    return record


def acquire_nominal(timestamp, frames):
    # Fallback applies when the exact scan is missing or incomplete.
    # A QC failure on a complete scene stays a recorded QC failure.
    scene_items = None
    for offset in (0, -10, 10):
        source_time = timestamp + pd.Timedelta(minutes=offset)
        scene_items = list_scene(source_time)
        if scene_items is not None:
            break
    if scene_items is None:
        return [save_completed(frame, "no_complete_scan") for frame in frames], 0

    scene_bytes = sum(item["bytes"] for item in scene_items)
    if shutil.disk_usage(OUT).free < 4 * scene_bytes + 512 * 1024**2:
        raise OSError("Insufficient temporary storage for this B13 scan")

    completed = []
    with tempfile.TemporaryDirectory(prefix="b13_scan_", dir=OUT) as directory:
        files, provenance = [], []
        for item in scene_items:
            path, details = download(item, Path(directory))
            files.append(str(path))
            provenance.append(details)

        scene = satpy.Scene(reader="ahi_hsd", filenames=files)
        scene.load(["B13"], calibration="brightness_temperature")
        channel = scene["B13"]
        fields = {
            "source_utc": source_time.isoformat(),
            "source_offset_minutes": offset,
            "source_bytes": scene_bytes,
            "sources": provenance,
        }

        for frame in frames:
            try:
                crop = crop_b13(channel, frame.prior_lat, frame.prior_lon, device)
            except ValueError as exc:
                known_qc = (
                    "falls outside this B13 scene",
                    "too small for bilinear sampling",
                    "contains invalid temperatures",
                )
                if not any(reason in str(exc) for reason in known_qc):
                    raise
                completed.append(save_completed(
                    frame, "crop_qc_failed", reason=str(exc), **fields
                ))
                continue

            assert crop.shape == (128, 128) and np.isfinite(crop).all()
            index = int(frame.manifest_index)
            target = CROPS / f"{index}.npy"
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, crop, allow_pickle=False)
            temporary.replace(target)
            completed.append(save_completed(
                frame, "ok_exact" if offset == 0 else "ok_nearby",
                crop_sha256=sha256(target), **fields
            ))

        del channel, scene
        gc.collect()
    return completed, scene_bytes


if MODE == "pilot":
    # First two distinct planned times in each basin, chosen by metadata only.
    # Take every planned case sharing those times to avoid repeated downloads.
    pilot_times = set()
    for basin in ("AU", "WP"):
        pilot_times.update(
            cases.loc[cases.basin.eq(basin), "time"].sort_values().drop_duplicates().head(2)
        )
    selected = cases.loc[cases.time.isin(pilot_times)]
else:
    pilot_receipt = OUT / "pilot_pass.json"
    assert pilot_receipt.is_file(), "Run pilot mode first."
    assert json.loads(pilot_receipt.read_text())["lock_sha256"] == LOCK_SHA
    selected = cases

start = time.monotonic()
downloaded_bytes = 0
fetched_scans = 0
scan_count = selected.time.nunique()

print(f"ACQUISITION MODE | {MODE} | {len(selected)} cases | {scan_count} nominal scan times")
for scan_no, (timestamp, group) in enumerate(selected.groupby("time", sort=True), 1):
    pending = []
    for frame in group.itertuples(index=False):
        if load_completed(frame) is None:
            pending.append(frame)
    if not pending:
        continue

    completed, nbytes = acquire_nominal(timestamp, pending)
    downloaded_bytes += nbytes
    fetched_scans += int(nbytes > 0)
    outcomes = ", ".join(
        f"{record['basin']}:{record['manifest_index']}={record['status']}"
        for record in completed
    )
    print(f"{scan_no}/{scan_count} | {timestamp.isoformat()} | {outcomes}", flush=True)

# Create a compact case ledger, including unprocessed rows during pilot mode.
rows = []
for frame in cases.itertuples(index=False):
    saved = load_completed(frame)
    row = case_record(frame)
    row["status"] = saved["status"] if saved else "pending"
    if saved:
        for key in ("source_utc", "source_offset_minutes", "source_bytes", "reason"):
            row[key] = saved.get(key)
    rows.append(row)

status = pd.DataFrame(rows)
status_path = OUT / "b13_crop_status.csv"
temporary_status = status_path.with_suffix(".tmp")
status.to_csv(temporary_status, index=False)
temporary_status.replace(status_path)

selected_status = status.loc[status.manifest_index.isin(selected.manifest_index)]
elapsed = time.monotonic() - start
print("\nB13 ACQUISITION COVERAGE")
print(status.groupby(["basin", "status"]).size().rename("frames").to_string())
print(f"THIS RUN | {fetched_scans} scans downloaded | "
      f"{downloaded_bytes / 1e6:.1f} MB | {elapsed:.1f} seconds")
print("CASE LEDGER:", status_path)

if MODE == "pilot":
    actual_exact = set(selected_status.loc[selected_status.status.eq("ok_exact"), "basin"])
    if actual_exact != {"AU", "WP"}:
        raise RuntimeError(f"Pilot requires an exact usable crop in both basins. Got {actual_exact}.")

    # Compute the size estimate from logged unique pilot scenes, including on reruns.
    measured = selected_status.dropna(subset=["source_utc", "source_bytes"]).drop_duplicates("source_utc")
    if len(measured):
        estimated_gb = measured.source_bytes.mean() * cases.time.nunique() / 1e9
        print(f"PILOT ESTIMATE | about {estimated_gb:.2f} GB transferred for the full run")
    if fetched_scans:
        estimate_min = elapsed / fetched_scans * cases.time.nunique() / 60
        print(f"PILOT ESTIMATE | roughly {estimate_min:.1f} min at this pilot rate")
    write_json_atomic(OUT / "pilot_pass.json", {"lock_sha256": LOCK_SHA})
    print("PILOT PASS | exact usable crop in both basins")
else:
    assert len(status) == 276 and not status.status.eq("pending").any()
    exact_counts = (
        status.loc[status.status.eq("ok_exact")]
        .groupby(["basin", "storm"]).size().rename("exact_frames")
    )
    included = exact_counts.loc[exact_counts.ge(2)].reset_index()
    print("\nPRIMARY COVERAGE | storms with at least 2 exact usable frames")
    print(included.groupby("basin").agg(
        storms=("storm", "size"), exact_frames=("exact_frames", "sum")
    ).to_string())
    print("STAGE 4B COMPLETE | all 276 planned cases have a recorded outcome")