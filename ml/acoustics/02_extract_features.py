"""AcousticSense RT: Log-Mel feature extraction."""

from pathlib import Path
from collections import Counter
import csv
import json
import wave

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "acoustic"
MEDIA = ROOT / "media"

for folder in (OUT, RESULTS, MEDIA):
    folder.mkdir(parents=True, exist_ok=True)

cfg = json.loads(
    (ROOT / "config/acoustic_config.json")
    .read_text(encoding="utf-8-sig")
)

a = cfg["audio"]
f = cfg["features"]

SR = int(a["sample_rate"])
WIN = int(a["window_samples"])
STEP = int(a["window_hop_samples"])

FFT = int(f["n_fft"])
HOP = int(f["hop_length"])
MELS = int(f["n_mels"])

FMIN = float(f["fmin"])
FMAX = float(f["fmax"])

FRAMES = 1 + (WIN - FFT) // HOP
SHAPE = (FRAMES, MELS)

SPLITS = ("train", "validation", "test")
EPS = 1e-10

assert f["type"] == "log_mel"
assert f["window"] == "hann"
assert not f["center"]
assert SR == 16000
assert a["channels"] == 1
assert 0 <= FMIN < FMAX <= SR / 2
assert 0 < HOP <= FFT <= WIN
assert STEP > 0
assert WIN == round(SR * a["window_seconds"])
assert SHAPE == tuple(f["input_shape"])

assert cfg["classes"] == {
    "normal": 0,
    "anomaly": 1
}

# ==========================================
# 2. Hann window and Mel filter bank
# ==========================================

HANN = np.hanning(FFT + 1)[:-1].astype(
    np.float32
)

POWER_SCALE = float(np.sum(HANN ** 2))


def hz_to_mel(hz):
    return 2595.0 * np.log10(
        1.0 + hz / 700.0
    )


def mel_to_hz(mel):
    return 700.0 * (
        10.0 ** (mel / 2595.0) - 1.0
    )


edges = mel_to_hz(
    np.linspace(
        hz_to_mel(FMIN),
        hz_to_mel(FMAX),
        MELS + 2
    )
)

bins = np.fft.rfftfreq(
    FFT,
    d=1.0 / SR
)

left = edges[:-2]
mid = edges[1:-1]
right = edges[2:]

up = (bins[:, None] - left) / (mid - left)

down = (right - bins[:, None]) / (
    right - mid
)

FILTERS = np.maximum(
    0,
    np.minimum(up, down)
).astype(np.float32)

assert FILTERS.shape == (
    FFT // 2 + 1,
    MELS
)

assert np.all(
    FILTERS.sum(axis=0) > 0
), "Empty Mel filter"

# ==========================================
# 3. Audio loading
# ==========================================


def read_audio(path, expected_samples):

    with wave.open(str(path), "rb") as wav:

        assert wav.getframerate() == SR
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getcomptype() == "NONE"

        assert (
            wav.getnframes() == expected_samples
        )

        pcm = wav.readframes(expected_samples)

    signal = np.frombuffer(
        pcm,
        dtype="<i2"
    ).astype(np.float32) / 32768.0

    assert len(signal) == expected_samples

    return signal

# ==========================================
# 4. FFT and Log-Mel feature extraction
# ==========================================


def log_mel(windows):

    frames = (
        np.lib.stride_tricks.sliding_window_view(
            windows,
            FFT,
            axis=-1
        )
    )

    frames = frames[:, ::HOP, :]

    spectrum = np.fft.rfft(
        frames * HANN,
        axis=-1
    )

    power = (
        np.abs(spectrum) ** 2 / POWER_SCALE
    ).astype(np.float32)

    mel_power = power @ FILTERS

    features = (
        10.0 * np.log10(
            np.maximum(mel_power, EPS)
        )
    ).astype(np.float32)

    assert features.shape == (
        len(windows),
        *SHAPE
    )

    assert np.isfinite(features).all()

    return features

# ==========================================
# 5. Read the validated dataset manifest
# ==========================================

with (OUT / "fan_manifest.csv").open(
    newline="",
    encoding="utf-8-sig"
) as stream:

    records = list(csv.DictReader(stream))

assert records, "Empty dataset manifest"

assert len({
    r["path"] for r in records
}) == len(records), "Duplicate manifest path"

for r in records:

    assert r["split"] in SPLITS

    assert cfg["machine_split"][
        r["machine_id"]
    ] == r["split"]

    assert int(r["label"]) == cfg["classes"][
        r["condition"]
    ]

    assert int(r["sample_rate"]) == SR
    assert int(r["samples"]) >= WIN

machine_sets = {
    s: {
        r["machine_id"]
        for r in records
        if r["split"] == s
    }
    for s in SPLITS
}

for i, s in enumerate(SPLITS):

    for t in SPLITS[i + 1:]:

        assert machine_sets[s].isdisjoint(
            machine_sets[t]
        ), "Machine leakage"

# ==========================================
# 6. Extract each dataset partition
# ==========================================


def num_windows(record):

    return 1 + (
        int(record["samples"]) - WIN
    ) // STEP


def extract_split(split):

    subset = [
        r for r in records
        if r["split"] == split
    ]

    assert subset

    assert {
        int(r["label"]) for r in subset
    } == {0, 1}

    total = sum(
        num_windows(r) for r in subset
    )

    X = np.empty(
        (total, *SHAPE),
        dtype=np.float32
    )

    y = np.empty(
        total,
        dtype=np.int64
    )

    recording_paths = []

    window_index = np.empty(
        total,
        dtype=np.int32
    )

    examples = {}
    pos = 0

    print(
        f"\n{split.upper()}: "
        f"{len(subset)} recordings, "
        f"{total} windows",
        flush=True
    )

    for i, r in enumerate(subset, 1):

        audio = read_audio(
            ROOT / r["path"],
            int(r["samples"])
        )

        windows = (
            np.lib.stride_tricks
            .sliding_window_view(audio, WIN)
        )[::STEP]

        features = log_mel(windows)

        n = len(features)

        assert n == num_windows(r)

        end = pos + n
        label = int(r["label"])

        X[pos:end] = features
        y[pos:end] = label

        recording_paths.extend(
            [r["path"]] * n
        )

        window_index[pos:end] = np.arange(
            n,
            dtype=np.int32
        )

        if (
            split == "train"
            and label not in examples
        ):

            examples[label] = (
                windows[0].copy(),
                features[0].copy(),
                r["machine_id"]
            )

        pos = end

        if i % 100 == 0 or i == len(subset):

            print(
                f"  Processed "
                f"{i}/{len(subset)} recordings",
                flush=True
            )

    assert pos == total
    assert np.isfinite(X).all()

    return (
        X,
        y,
        np.asarray(
            recording_paths,
            dtype=str
        ),
        window_index,
        examples
    )

# ==========================================
# 7. Training-only normalization
# ==========================================

print(
    "===== ACOUSTICSENSE RT - "
    "LOG-MEL FEATURES ====="
)

print("Feature shape:", SHAPE)
print("Machine ID separation: PASSED")
print("Mel filter bank:", FILTERS.shape)

summary = {
    "feature_shape": list(SHAPE),
    "dtype": "float32",
    "feature_definition": (
        "HTK Mel, peak triangular filters, "
        "periodic Hann, unpadded FFT, "
        "10*log10(max(power, 1e-10))"
    ),
    "fft_power_scale": (
        "sum(Hann squared); "
        "no one-sided doubling"
    ),
    "normalization": (
        "Per Mel band using training data only"
    ),
    "normalization_std_floor": 1e-6,
    "splits": {}
}

for split in SPLITS:

    (
        X,
        y,
        recording,
        window_index,
        examples
    ) = extract_split(split)

    if split == "train":

        mean = X.mean(
            axis=(0, 1),
            dtype=np.float64
        ).astype(np.float32)

        std = X.std(
            axis=(0, 1),
            dtype=np.float64
        ).astype(np.float32)

        scale = np.maximum(
            std,
            np.float32(1e-6)
        )

        np.savez(
            OUT / "normalization.npz",
            mean=mean,
            std=scale
        )

        train_examples = examples

    # Apply the same training statistics
    # to all three dataset partitions.

    X -= mean
    X /= scale

    assert X.dtype == np.float32
    assert np.isfinite(X).all()

    if split == "train":

        normalized_mean = X.mean(
            axis=(0, 1),
            dtype=np.float64
        )

        normalized_std = X.std(
            axis=(0, 1),
            dtype=np.float64
        )

        print(
            "Normalized training mean (max abs):",
            float(
                np.abs(normalized_mean).max()
            )
        )

        print(
            "Normalized training std range:",
            float(normalized_std.min()),
            float(normalized_std.max())
        )

    path = OUT / f"{split}_features.npz"

    np.savez(
        path,
        X=X,
        y=y,
        recording=recording,
        window_index=window_index
    )

    counts = Counter(y.tolist())

    summary["splits"][split] = {
        "machines": sorted(
            machine_sets[split]
        ),
        "recordings": int(
            len(np.unique(recording))
        ),
        "windows": len(y),
        "normal_windows": counts[0],
        "anomaly_windows": counts[1],
        "X_shape": list(X.shape),
        "file_bytes": path.stat().st_size
    }

    print(
        f"  X: {X.shape} | "
        f"y: {y.shape} | "
        f"normal={counts[0]} | "
        f"anomaly={counts[1]}"
    )

    print(
        f"  Saved {path.name} "
        f"({path.stat().st_size / 1024**2:.2f} MiB)"
    )

    del X, y, recording, window_index, examples

# ==========================================
# 8. Generate acoustic visualizations
# ==========================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 7),
    constrained_layout=True
)

lo = min(
    float(train_examples[k][1].min())
    for k in (0, 1)
)

hi = max(
    float(train_examples[k][1].max())
    for k in (0, 1)
)

frame_times = (
    np.arange(FRAMES) * HOP + FFT / 2
) / SR

extent = [
    frame_times[0] - HOP / (2 * SR),
    frame_times[-1] + HOP / (2 * SR),
    0,
    MELS
]

for k in (0, 1):

    signal, feature, machine = (
        train_examples[k]
    )

    label = (
        "NORMAL" if k == 0 else "ANOMALY"
    )

    axes[k, 0].plot(
        np.arange(WIN) / SR,
        signal,
        linewidth=0.65,
        color=("#428d83", "#bc7b83")[k]
    )

    axes[k, 0].set(
        title=f"{label} - Fan {machine}",
        xlabel="Time (s)",
        ylabel="PCM amplitude",
        ylim=(-1, 1)
    )

    axes[k, 0].grid(alpha=0.2)

    image = axes[k, 1].imshow(
        feature.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=lo,
        vmax=hi
    )

    axes[k, 1].set(
        title=f"{label} - Log-Mel",
        xlabel="Time (s)",
        ylabel="Mel band"
    )

fig.colorbar(
    image,
    ax=axes[:, 1],
    label="Log power (dB, relative units)"
)

fig.suptitle(
    "AcousticSense RT - Acoustic Features",
    fontsize=15,
    fontweight="bold"
)

fig.savefig(
    MEDIA / "acoustic_logmel_examples.png",
    dpi=180
)

plt.close(fig)

# ==========================================
# 9. Save final summary
# ==========================================

summary["total_windows"] = sum(
    s["windows"]
    for s in summary["splits"].values()
)

(
    RESULTS / "feature_summary.json"
).write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(
    "\n===== FEATURE EXTRACTION COMPLETE ====="
)

print(
    "Total windows:",
    summary["total_windows"]
)

print("Training-only normalization: SAVED")
print("Feature arrays: SAVED")
print("Training feature visualization: SAVED")
print("All checks: PASSED")