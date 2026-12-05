from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "dataset" / "raw"

# Automatically locate the dataset
matches = list(RAW.rglob("y_train.txt"))

if not matches:
    raise FileNotFoundError(
        "Extract the UCI HAR dataset inside dataset/raw."
    )

TRAIN = matches[0].parent
SIGNALS = TRAIN / "Inertial Signals"

# Activity labels
activities = {
    1: "Walking",
    2: "Walking upstairs",
    3: "Walking downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Lying down"
}

# Load the six sensor channels
channels = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z"
]

signals = []

for channel in channels:
    file = SIGNALS / f"{channel}_train.txt"

    data = np.loadtxt(
        file,
        dtype=np.float32
    )

    signals.append(data)

# Combine channels into one input tensor
X = np.stack(signals, axis=-1)

# Load activity labels
y = np.loadtxt(
    TRAIN / "y_train.txt",
    dtype=np.int32
)

assert X.shape == (len(y), 128, 6)

print("===== UCI HAR DATASET =====")
print("Input shape:", X.shape)
print("Labels shape:", y.shape)
print("Data type:", X.dtype)
print("Samples per window:", X.shape[1])
print("Number of channels:", X.shape[2])
print("Bytes per input window:", X[0].nbytes)

print("\n===== ACTIVITY DISTRIBUTION =====")

for label, name in activities.items():
    count = np.sum(y == label)
    print(f"{label}: {name} -> {count} windows")

# Time axis: sampling frequency = 50 Hz
time = np.arange(128) / 50

# Compare walking and sitting
fig, axes = plt.subplots(
    2, 2, figsize=(12, 7)
)

for row, label in enumerate([1, 4]):

    index = np.where(y == label)[0][0]

    # Accelerometer
    for axis in range(3):
        axes[row, 0].plot(
            time,
            X[index, :, axis],
            label=["X", "Y", "Z"][axis]
        )

    axes[row, 0].set_title(
        f"{activities[label]} - Accelerometer"
    )

    axes[row, 0].set_ylabel("Acceleration (g)")

    # Gyroscope
    for axis in range(3):
        axes[row, 1].plot(
            time,
            X[index, :, axis + 3],
            label=["X", "Y", "Z"][axis]
        )

    axes[row, 1].set_title(
        f"{activities[label]} - Gyroscope"
    )

    axes[row, 1].set_ylabel(
        "Angular velocity (rad/s)"
    )

for ax in axes.flat:
    ax.set_xlabel("Time (s)")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

# Save the figure
output = ROOT / "media" / "dataset_exploration.png"
output.parent.mkdir(exist_ok=True)

plt.savefig(output, dpi=200)

print("\nFigure saved:", output)

plt.close(fig)