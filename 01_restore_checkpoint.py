# Extracted verbatim from research_notebook.ipynb cell 108.
# Run on Kaggle with the archived study datasets mounted.
# These cells assume the specified /kaggle/working and /kaggle/input paths.

# Kaggle Stage 1B — restore the verified checkpoint and count eligible storms.
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
OWNER = "soumyadeep142"
CHECKPOINT = "cyclone-study-checkpoint-253f40ea9d4442d4"
RESULTS = "cyclone-b13-results-101987a7181572bb"
STUDY = "tc_full_rebuild_v1"

BACKUP_SHA = "253f40ea9d4442d4725535badebfddb5f543f041a7a83ad7f0d16bd35981ce42"
MANIFEST_SHA = "f66c11ce079b497d7f073436816796520fb7175d6da69df7aa556d25136f2b51"
SAMPLE_SHA = "101987a7181572bb31edc225d04b94135681d1868f8672e8d497188f843c82c6"

OUT = WORK / "tc_stage1_audit"
STAGING = WORK / f"tc_restore_staging_{BACKUP_SHA[:16]}"
RECEIPT = OUT / "verified_restore.json"
# Change this path if you later mount the original archive-scoring CSV elsewhere.
ARCHIVE_SCORED = WORK / "tc_full_v1/test_predictions_scored.csv"
CHUNK = 8 * 1024**2


def find_mount(slug, required_file):
    choices = [
        INPUT / "datasets" / OWNER / slug,
        INPUT / OWNER / slug,
        INPUT / slug,
    ]
    for folder in choices:
        if (folder / required_file).is_file():
            return folder
    raise FileNotFoundError(f"Mount {OWNER}/{slug} with Kaggle Add Input.")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_file(path, info):
    return (
        path.is_file()
        and path.stat().st_size == info["bytes"]
        and sha256(path) == info["sha256"]
    )


def safe_relative(name):
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != name
        or (name != "kaggle_tc_study.py" and not name.startswith(STUDY + "/"))
    ):
        raise ValueError(f"Unexpected archive path: {name}")
    return Path(name)


mount = find_mount(CHECKPOINT, "backup_index.json")
result_mount = find_mount(RESULTS, "frozen_sample.csv")
index_path = mount / "backup_index.json"
index = json.loads(index_path.read_text())
parts = index["parts"]

assert index["format"] == "tc-study-tar-parts-v1"
assert index["manifest_sha256"] == BACKUP_SHA
assert [part["name"] for part in parts] == [
    f"tc_archive.part{i:03d}" for i in range(1, 6)
]
assert sum(part["bytes"] for part in parts) == index["archive_bytes"]
for part in parts:
    assert (mount / part["name"]).stat().st_size == part["bytes"], part["name"]

# Verify the embedded file manifest against the digest recorded in the notebook.
with (mount / parts[0]["name"]).open("rb") as first:
    with tarfile.open(fileobj=first, mode="r|") as package:
        item = package.next()
        assert item is not None and item.isfile()
        assert item.name == "backup_manifest.json" and item.size < 2_000_000
        payload = package.extractfile(item).read()

assert hashlib.sha256(payload).hexdigest() == BACKUP_SHA, "Backup manifest mismatch"
records = json.loads(payload)["files"]
entries = {row["path"]: row for row in records}
assert len(records) == len(entries) == index["file_count"] == 269
assert entries[f"{STUDY}/split_manifest.csv"]["sha256"] == MANIFEST_SHA

STAGING.mkdir(parents=True, exist_ok=True)
remaining = {}
already_restored = 0
for name, info in entries.items():
    relative = safe_relative(name)
    destination = WORK / relative
    if destination.exists():
        if not verified_file(destination, info):
            raise RuntimeError(f"Existing file differs from the checkpoint: {destination}")
        already_restored += 1
    elif not verified_file(STAGING / relative, info):
        remaining[name] = info

needed = sum(info["bytes"] for info in remaining.values())
print(f"RESTORE PLAN | already restored: {already_restored} | "
      f"need to stage: {len(remaining)} files, {needed / 1e9:.2f} GB", flush=True)
if remaining and shutil.disk_usage(WORK).free < needed + 512 * 1024**2:
    raise OSError("Insufficient free disk for the remaining checkpoint files")


class VerifiedParts:
    """Read the numbered backup parts as one stream and verify each part."""
    def __init__(self):
        self.pending = iter(parts)
        self.stream = None
        self.verified = 0

    def read(self, size):
        blocks = []
        while size:
            if self.stream is None:
                self.part = next(self.pending, None)
                if self.part is None:
                    break
                self.stream = (mount / self.part["name"]).open("rb")
                self.digest = hashlib.sha256()

            block = self.stream.read(size)
            if block:
                self.digest.update(block)
                blocks.append(block)
                size -= len(block)
            else:
                self.close()
                if self.digest.hexdigest() != self.part["sha256"]:
                    raise IOError(f"Part checksum failed: {self.part['name']}")
                self.verified += 1
                print(f"PART VERIFIED {self.verified}/{len(parts)}", flush=True)
        return b"".join(blocks)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


expected_receipt = {
    "backup_manifest_sha256": BACKUP_SHA,
    "index_sha256": sha256(index_path),
    "parts_verified": len(parts),
    "files_verified": len(entries),
}
previous_receipt = json.loads(RECEIPT.read_text()) if RECEIPT.is_file() else {}

if remaining or already_restored != len(entries) or previous_receipt != expected_receipt:
    source = VerifiedParts()
    seen = set()
    try:
        with tarfile.open(fileobj=source, mode="r|", bufsize=1024**2) as package:
            for item in package:
                if item.name == "backup_manifest.json":
                    continue
                relative = safe_relative(item.name)
                info = entries.get(item.name)
                if (
                    info is None or item.name in seen
                    or not item.isfile() or item.size != info["bytes"]
                ):
                    raise ValueError(f"Unexpected, duplicate, or invalid member: {item.name}")
                seen.add(item.name)
                if item.name not in remaining:
                    continue

                staged = STAGING / relative
                staged.parent.mkdir(parents=True, exist_ok=True)
                partial = staged.with_name(staged.name + ".partial")
                digest = hashlib.sha256()
                with package.extractfile(item) as src, partial.open("wb") as dst:
                    while block := src.read(CHUNK):
                        digest.update(block)
                        dst.write(block)
                if partial.stat().st_size != info["bytes"] or digest.hexdigest() != info["sha256"]:
                    raise IOError(f"Restored file checksum failed: {item.name}")
                partial.replace(staged)

        # Verify trailing bytes after the TAR end markers, if any.
        while source.read(CHUNK):
            pass
        assert source.verified == len(parts) and seen == set(entries)
    finally:
        source.close()

    # Publish verified staged files without overwriting an existing file.
    for name in entries:
        relative = safe_relative(name)
        staged, destination = STAGING / relative, WORK / relative
        if destination.is_file():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.hardlink_to(staged)
        staged.unlink()

    OUT.mkdir(parents=True, exist_ok=True)
    temporary_receipt = RECEIPT.with_suffix(".tmp")
    temporary_receipt.write_text(json.dumps(expected_receipt, indent=2) + "\n")
    temporary_receipt.replace(RECEIPT)

print(f"RESTORE VERIFIED | {len(parts)} parts | {len(entries)} files | {RECEIPT}")

# Inspect eligibility metadata only. No center targets or errors are read here.
study = WORK / STUDY
columns = ["basin", "storm", "time", "split", "image_path", "prior_lat", "prior_lon"]
manifest_path = study / "split_manifest.csv"
assert sha256(manifest_path) == MANIFEST_SHA
m = pd.read_csv(manifest_path, usecols=columns)
m["time"] = pd.to_datetime(m["time"], utc=True, errors="raise")
valid = np.load(study / "valid.npy", mmap_mode="r", allow_pickle=False)
assert len(m) == 23_815 and valid.shape == (len(m),) and np.isin(valid, [0, 1]).all()
assert not m.duplicated(["basin", "storm", "time"]).any()

sample_path = result_mount / "frozen_sample.csv"
assert sha256(sample_path) == SAMPLE_SHA
previous = pd.read_csv(sample_path, usecols=["basin", "storm", "time"])
previous["time"] = pd.to_datetime(previous["time"], utc=True, errors="raise")
storm_keys = ["basin", "storm"]
frame_keys = storm_keys + ["time"]
assert len(previous) == 60 and len(previous[storm_keys].drop_duplicates()) == 20
assert len(previous.merge(m.loc[m.split.eq("test"), frame_keys], on=frame_keys)) == 60
print("PREVIOUS B13 SAMPLE | 20 storms, 60 frames, all match rebuilt test partition")

# Reproduce the previous study's archive-validity and Himawari-8 sensor filters.
sensor = r"-(?:HMW8|HMWR8|H8|H08|HIMAWARI8|HIMAWARI08)-\d+\.H5$"
eligible = m.loc[
    m.split.eq("test")
    & (valid == 1)
    & m.image_path.str.upper().str.contains(sensor, regex=True, na=False)
    & np.isfinite(m.prior_lat)
    & np.isfinite(m.prior_lon)
].copy()

same_window = eligible.loc[
    eligible.time.ge("2020-01-01") & eligible.time.lt("2022-12-01")
]
storms = same_window.groupby(storm_keys).size().rename("frames").reset_index()
storms = storms.loc[storms.frames.ge(3)].merge(
    previous[storm_keys].drop_duplicates().assign(previous_b13=True),
    on=storm_keys, how="left",
)
storms["previous_b13"] = storms.previous_b13.eq(True)
group_cols = ["basin", "previous_b13"]

if ARCHIVE_SCORED.is_file():
    scored = pd.read_csv(ARCHIVE_SCORED, usecols=frame_keys).drop_duplicates()
    scored["time"] = pd.to_datetime(scored["time"], utc=True, errors="raise")
    storms = storms.merge(
        scored[storm_keys].drop_duplicates().assign(in_archive_scored_csv=True),
        on=storm_keys, how="left",
    )
    storms["in_archive_scored_csv"] = storms.in_archive_scored_csv.eq(True)
    group_cols.append("in_archive_scored_csv")
    print("ARCHIVE COVERAGE | unique scored frames:", len(scored),
          "| previous B13 frames also scored in archive:",
          len(previous.merge(scored, on=frame_keys)))
else:
    print("ARCHIVE COVERAGE | original scored CSV unavailable; exact overlap unresolved")

capacity = storms.groupby(group_cols, as_index=False).agg(
    eligible_storms=("storm", "size"), eligible_frames=("frames", "sum"),
)
annual = eligible.assign(year=eligible.time.dt.year).groupby(
    ["basin", "year"], as_index=False
).agg(storms=("storm", "nunique"), frames=("time", "size"))

print("\nSAME-WINDOW CAPACITY | at least 3 eligible frames per storm")
print(capacity.to_string(index=False))
print("\nHIMAWARI-8 TEST INVENTORY | full manifest; before 3-frame minimum")
print(annual.to_string(index=False))

storms.to_csv(OUT / "stage1b_storm_inventory.csv", index=False)
capacity.to_csv(OUT / "stage1b_same_window_capacity.csv", index=False)
annual.to_csv(OUT / "stage1b_himawari8_year_inventory.csv", index=False)
print("\nSTAGE 1B COMPLETE:", OUT)