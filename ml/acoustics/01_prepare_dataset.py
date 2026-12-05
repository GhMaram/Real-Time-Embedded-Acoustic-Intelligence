from pathlib import Path
from collections import Counter
import csv
import re
import wave
import hashlib
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "dataset" / "raw"
PROCESSED = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "acoustic"
MEDIA = ROOT / "media"

for folder in [PROCESSED, RESULTS, MEDIA]:
    folder.mkdir(parents=True, exist_ok=True)

SPLIT_MAP = {
    "00": "train",
    "02": "train",
    "04": "validation",
    "06": "test"
}

LABEL_MAP = {
    "normal": 0,
    "anomaly": 1
}

EXPECTED_SR = 16000

PATTERN = re.compile(
    r"(normal|anomaly)_id_(\d+)_(\d+)\.wav",
    re.IGNORECASE
)

# ==========================================
# 2. Locate the industrial fan dataset
# ==========================================

candidates = [
    p for p in RAW.rglob("fan")
    if p.is_dir() and (p / "test").is_dir()
]

if len(candidates) != 1:
    raise RuntimeError(
        "Expected exactly one fan dataset folder. "
        f"Found: {candidates}"
    )

FAN = candidates[0]

files = sorted(
    (FAN / "test").glob("*.wav")
)

if not files:
    raise FileNotFoundError(
        "No WAV recordings found."
    )

print("===== ACOUSTICSENSE RT =====")
print("Dataset:", FAN)
print("Labeled recordings found:", len(files))

# ==========================================
# 3. Inspect all recordings
# ==========================================

records = []
seen_hashes = {}

for path in files:

    match = PATTERN.fullmatch(path.name)

    if not match:
        raise ValueError(
            f"Unexpected filename: {path.name}"
        )

    condition, machine_id, recording_id = (
        match.groups()
    )

    condition = condition.lower()

    if machine_id not in SPLIT_MAP:
        raise ValueError(
            f"Unexpected machine ID: {machine_id}"
        )

    split = SPLIT_MAP[machine_id]

    with wave.open(str(path), "rb") as audio:

        sample_rate = audio.getframerate()
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        frames = audio.getnframes()

        if sample_rate != EXPECTED_SR:
            raise ValueError(
                f"Unexpected sample rate: {path}"
            )

        if channels != 1 or sample_width != 2:
            raise ValueError(
                f"Expected mono PCM16: {path}"
            )

        if frames < EXPECTED_SR:
            raise ValueError(
                f"Recording too short: {path}"
            )

        pcm = audio.readframes(frames)

        fingerprint = hashlib.sha256(
            pcm
        ).hexdigest()

    # Detect exact duplicate PCM data
    # crossing dataset partitions.
    previous = seen_hashes.get(fingerprint)

    if previous is not None:

        if previous != split:
            raise RuntimeError(
                "Duplicate recording across splits: "
                f"{path.name}"
            )

    seen_hashes[fingerprint] = split

    records.append({
        "path": path.relative_to(ROOT).as_posix(),
        "machine_id": machine_id,
        "recording_id": recording_id,
        "condition": condition,
        "label": LABEL_MAP[condition],
        "split": split,
        "sample_rate": sample_rate,
        "samples": frames,
        "duration_s": round(
            frames / sample_rate, 4
        ),
        "sha256": fingerprint
    })

# ==========================================
# 4. Validate dataset partitions
# ==========================================

counts = Counter(
    (r["split"], r["condition"])
    for r in records
)

print("\n===== MACHINE-BASED SPLIT =====")

for split in ["train", "validation", "test"]:

    normal = counts[(split, "normal")]
    anomaly = counts[(split, "anomaly")]

    if normal == 0 or anomaly == 0:
        raise RuntimeError(
            f"Missing class in {split}"
        )

    print(
        f"{split:12s} | "
        f"Normal: {normal:4d} | "
        f"Anomaly: {anomaly:4d} | "
        f"Total: {normal + anomaly:4d}"
    )

print("\nMachine ID separation: PASSED")
print("Cross-split exact duplicate check: PASSED")

# ==========================================
# 5. Save dataset manifest
# ==========================================

manifest = PROCESSED / "fan_manifest.csv"

with manifest.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)

print("\nManifest saved:", manifest)

# ==========================================
# 6. Save dataset summary
# ==========================================

summary = {
    "dataset": "DCASE 2020 Task 2 - fan",
    "method": "Supervised custom split",
    "source_subset": "development/test",
    "sample_rate": EXPECTED_SR,
    "total_recordings": len(records),
    "machine_split": SPLIT_MAP,
    "class_mapping": LABEL_MAP,
    "counts": {
        split: {
            condition: counts[
                (split, condition)
            ]
            for condition in LABEL_MAP
        }
        for split in [
            "train",
            "validation",
            "test"
        ]
    }
}

summary_path = (
    RESULTS / "dataset_summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

# ==========================================
# 7. Visualize two training recordings
# ==========================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 7)
)

for ax, condition, color in zip(
    axes,
    ["normal", "anomaly"],
    ["#428D83", "#C47868"]
):

    record = next(
        r for r in records
        if r["split"] == "train"
        and r["condition"] == condition
    )

    with wave.open(
        str(ROOT / record["path"]),
        "rb"
    ) as audio:

        pcm = audio.readframes(
            EXPECTED_SR
        )

    signal = np.frombuffer(
        pcm,
        dtype="<i2"
    ).astype(np.float32) / 32768.0

    time_axis = (
        np.arange(len(signal)) / EXPECTED_SR
    )

    ax.plot(
        time_axis,
        signal,
        color=color,
        linewidth=0.7
    )

    ax.set_title(
        f"{condition.upper()} - "
        f"Fan {record['machine_id']}"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_ylim(-1, 1)

    ax.grid(alpha=0.2)

fig.suptitle(
    "AcousticSense RT - Training Audio Signals",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    MEDIA / "acoustic_waveforms.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 8. Dataset distribution figure
# ==========================================

splits = ["train", "validation", "test"]

normal_counts = [
    counts[(s, "normal")] for s in splits
]

anomaly_counts = [
    counts[(s, "anomaly")] for s in splits
]

x = np.arange(len(splits))

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - 0.18,
    normal_counts,
    width=0.36,
    color="#428D83",
    label="Normal"
)

bars2 = ax.bar(
    x + 0.18,
    anomaly_counts,
    width=0.36,
    color="#C47868",
    label="Anomaly"
)

ax.bar_label(bars1)
ax.bar_label(bars2)

ax.set_xticks(x, splits)
ax.set_ylabel("Number of recordings")
ax.set_title("AcousticSense RT - Dataset Distribution")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    MEDIA / "acoustic_dataset_distribution.png",
    dpi=200
)

plt.close(fig)

print("\n===== DATASET PREPARATION COMPLETE =====")
print("Recordings:", len(records))
print("Summary:", summary_path)
print("Manifest:", manifest)
print("Figures generated successfully.")