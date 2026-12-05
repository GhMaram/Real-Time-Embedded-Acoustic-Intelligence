"""
AcousticSense RT
FP32 CNN training and validation
Target: STM32F407VGT6
"""

from pathlib import Path
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "dataset/processed"
MODELS = ROOT / "models/acoustic"
RESULTS = ROOT / "results/acoustic"
MEDIA = ROOT / "media"

for folder in (MODELS, RESULTS, MEDIA):
    folder.mkdir(parents=True, exist_ok=True)

cfg = json.loads(
    (ROOT / "config/acoustic_config.json")
    .read_text(encoding="utf-8-sig")
)

SEED = cfg["seed"]
INPUT_SHAPE = tuple(
    cfg["features"]["input_shape"]
)

EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001
THRESHOLD = 0.5

keras.utils.set_random_seed(SEED)

keras.mixed_precision.set_global_policy(
    "float32"
)

# ==========================================
# 2. Load training and validation data
# ==========================================


def load_split(split):

    path = DATA / f"{split}_features.npz"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. "
            "Run 02_extract_features.py first."
        )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]
        recording = data["recording"]

    assert X.ndim == 3
    assert X.shape[1:] == INPUT_SHAPE
    assert X.dtype == np.float32
    assert y.ndim == 1
    assert len(X) == len(y) == len(recording)
    assert len(X) > 0
    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}

    return X, y, recording


X_train, y_train, rec_train = load_split(
    "train"
)

X_val, y_val, rec_val = load_split(
    "validation"
)

assert set(rec_train).isdisjoint(
    set(rec_val)
), "Recording leakage detected"

print("===== ACOUSTICSENSE RT =====")
print("TensorFlow:", tf.__version__)
print("Training inputs:", X_train.shape)
print("Validation inputs:", X_val.shape)
print("Recording separation: PASSED")
print("Independent test data: NOT LOADED")

# ==========================================
# 3. Calculate class weights
# ==========================================

counts = np.bincount(
    y_train,
    minlength=2
)

assert np.all(counts > 0)

class_weights = {
    i: float(
        len(y_train) / (2 * counts[i])
    )
    for i in range(2)
}

print("\n===== CLASS WEIGHTS =====")

print("Normal windows:", counts[0])
print("Anomaly windows:", counts[1])

print("Normal weight:", class_weights[0])
print("Anomaly weight:", class_weights[1])

# ==========================================
# 4. Load the existing CNN architecture
# ==========================================

architecture = (
    MODELS / "cnn_v1_architecture.json"
)

model = keras.models.model_from_json(
    architecture.read_text(encoding="utf-8")
)

assert model.input_shape[1:] == INPUT_SHAPE
assert model.output_shape[-1] == 2
assert model.count_params() == 6154

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(
            name="accuracy"
        )
    ]
)

model.summary()

# ==========================================
# 5. Classification metrics
# ==========================================


def classification_metrics(y_true, scores):

    predicted = (
        scores >= THRESHOLD
    ).astype(np.int64)

    tn = int(np.sum(
        (y_true == 0) & (predicted == 0)
    ))

    fp = int(np.sum(
        (y_true == 0) & (predicted == 1)
    ))

    fn = int(np.sum(
        (y_true == 1) & (predicted == 0)
    ))

    tp = int(np.sum(
        (y_true == 1) & (predicted == 1)
    ))

    def divide(a, b):
        return float(a / b) if b else 0.0

    normal_recall = divide(tn, tn + fp)
    anomaly_recall = divide(tp, tp + fn)

    normal_precision = divide(tn, tn + fn)
    anomaly_precision = divide(tp, tp + fp)

    normal_f1 = divide(
        2 * tn,
        2 * tn + fp + fn
    )

    anomaly_f1 = divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return {
        "accuracy": divide(
            tp + tn,
            len(y_true)
        ),
        "balanced_accuracy": (
            normal_recall + anomaly_recall
        ) / 2,
        "macro_f1": (
            normal_f1 + anomaly_f1
        ) / 2,
        "normal_precision": normal_precision,
        "anomaly_precision": anomaly_precision,
        "normal_recall": normal_recall,
        "anomaly_recall": anomaly_recall,
        "normal_f1": normal_f1,
        "anomaly_f1": anomaly_f1,
        "confusion_matrix": [
            [tn, fp],
            [fn, tp]
        ]
    }


# ==========================================
# 6. Recording-level score aggregation
# ==========================================


def recording_metrics(
    y_true,
    scores,
    recording
):

    unique_records, inverse = np.unique(
        recording,
        return_inverse=True
    )

    sizes = np.bincount(inverse)

    label_sums = np.bincount(
        inverse,
        weights=y_true
    )

    # Each recording must have one label.

    assert np.all(
        (label_sums == 0)
        | (label_sums == sizes)
    )

    record_labels = (
        label_sums / sizes
    ).astype(np.int64)

    record_scores = (
        np.bincount(
            inverse,
            weights=scores
        ) / sizes
    )

    metrics = classification_metrics(
        record_labels,
        record_scores
    )

    metrics["recordings"] = len(
        unique_records
    )

    return metrics


# ==========================================
# 7. Validation callback
# ==========================================


class RecordingValidation(keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs=None):

        if logs is None:
            logs = {}

        probabilities = self.model.predict(
            X_val,
            batch_size=128,
            verbose=0
        )

        scores = probabilities[:, 1]

        window = classification_metrics(
            y_val,
            scores
        )

        record = recording_metrics(
            y_val,
            scores,
            rec_val
        )

        logs["val_window_macro_f1"] = (
            window["macro_f1"]
        )

        logs["val_recording_macro_f1"] = (
            record["macro_f1"]
        )

        logs["val_recording_balanced_accuracy"] = (
            record["balanced_accuracy"]
        )

        print(
            "\nValidation recording macro F1: "
            f"{record['macro_f1']:.4f}"
            " | Balanced accuracy: "
            f"{record['balanced_accuracy']:.4f}"
        )


# ==========================================
# 8. Training callbacks
# ==========================================

callbacks = [

    RecordingValidation(),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_recording_macro_f1",
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_recording_macro_f1",
        mode="max",
        patience=6,
        min_delta=0.0,
        restore_best_weights=True,
        verbose=1
    ),

    keras.callbacks.CSVLogger(
        str(
            RESULTS / "fp32_training_log.csv"
        ),
        append=False
    ),

    keras.callbacks.TerminateOnNaN()
]

# ==========================================
# 9. Train the FP32 model
# ==========================================

print("\n===== STARTING FP32 TRAINING =====")

start = time.perf_counter()

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    class_weight=class_weights,
    callbacks=callbacks,

    shuffle=True,
    verbose=2
)

training_seconds = (
    time.perf_counter() - start
)

history_data = {
    key: [float(v) for v in values]
    for key, values in history.history.items()
}

assert all(
    np.isfinite(values).all()
    for values in history_data.values()
), "Non-finite training metrics"

assert "val_recording_macro_f1" in history_data

best_epoch = int(
    np.argmax(
        history_data["val_recording_macro_f1"]
    ) + 1
)

# ==========================================
# 10. Evaluate the restored best model
# ==========================================

probabilities = model.predict(
    X_val,
    batch_size=128,
    verbose=0
)

assert np.isfinite(probabilities).all()

assert np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-5
)

scores = probabilities[:, 1]

window_results = classification_metrics(
    y_val,
    scores
)

recording_results = recording_metrics(
    y_val,
    scores,
    rec_val
)

print("\n===== VALIDATION RESULTS =====")

for name, metrics in [
    ("Window level", window_results),
    ("Recording level", recording_results)
]:

    print(f"\n{name}")

    print(
        "Accuracy:",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        "Balanced accuracy:",
        f"{metrics['balanced_accuracy'] * 100:.2f}%"
    )

    print(
        "Macro F1:",
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        "Normal recall:",
        f"{metrics['normal_recall'] * 100:.2f}%"
    )

    print(
        "Anomaly recall:",
        f"{metrics['anomaly_recall'] * 100:.2f}%"
    )

    print(
        "Confusion matrix:",
        metrics["confusion_matrix"]
    )

# ==========================================
# 11. Save and verify the trained model
# ==========================================

model_path = (
    MODELS / "fp32_cnn_v1.keras"
)

model.save(model_path)

reloaded = keras.models.load_model(
    model_path,
    compile=False
)

original_output = model(
    X_val[:8],
    training=False
).numpy()

reloaded_output = reloaded(
    X_val[:8],
    training=False
).numpy()

assert np.allclose(
    original_output,
    reloaded_output,
    atol=1e-6,
    rtol=1e-5
), "Saved model verification failed"

print("\nModel save/reload verification: PASSED")

# ==========================================
# 12. Save experimental results
# ==========================================

summary = {
    "model": model.name,
    "precision": "FP32",
    "parameters": model.count_params(),
    "input_shape": list(INPUT_SHAPE),
    "seed": SEED,

    "training_windows": len(X_train),
    "validation_windows": len(X_val),

    "class_weights": class_weights,

    "batch_size": BATCH_SIZE,
    "initial_learning_rate": LEARNING_RATE,
    "epochs_executed": len(
        history_data["loss"]
    ),
    "best_epoch": best_epoch,
    "training_seconds": round(
        training_seconds, 2
    ),

    "selection_metric": (
        "validation_recording_macro_f1"
    ),
    "decision_threshold": THRESHOLD,

    "validation_window_metrics": (
        window_results
    ),
    "validation_recording_metrics": (
        recording_results
    ),

    "model_file_bytes": (
        model_path.stat().st_size
    ),

    "save_reload_validation": "PASSED",
    "independent_test_evaluated": False,
    "hardware_validated": False
}

(
    RESULTS / "fp32_training_summary.json"
).write_text(
    json.dumps(
        summary,
        indent=4,
        allow_nan=False
    ),
    encoding="utf-8"
)

(
    RESULTS / "fp32_training_history.json"
).write_text(
    json.dumps(
        history_data,
        indent=4,
        allow_nan=False
    ),
    encoding="utf-8"
)

# ==========================================
# 13. Generate training curves
# ==========================================

epochs = np.arange(
    1,
    len(history_data["loss"]) + 1
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9),
    constrained_layout=True
)

# Training and validation loss

axes[0, 0].plot(
    epochs,
    history_data["loss"],
    color="#7965AD",
    label="Training"
)

axes[0, 0].plot(
    epochs,
    history_data["val_loss"],
    color="#C17C94",
    label="Validation"
)

axes[0, 0].set_title(
    "Training and Validation Loss"
)

axes[0, 0].set_ylabel(
    "Cross-entropy loss"
)

# Accuracy

axes[0, 1].plot(
    epochs,
    history_data["accuracy"],
    color="#7965AD",
    label="Training"
)

axes[0, 1].plot(
    epochs,
    history_data["val_accuracy"],
    color="#428D83",
    label="Validation"
)

axes[0, 1].set_title(
    "Window-Level Accuracy"
)

axes[0, 1].set_ylim(0, 1.05)

# Macro F1

axes[1, 0].plot(
    epochs,
    history_data["val_window_macro_f1"],
    color="#548BA8",
    label="Window level"
)

axes[1, 0].plot(
    epochs,
    history_data["val_recording_macro_f1"],
    color="#BD9455",
    label="Recording level"
)

axes[1, 0].set_title(
    "Validation Macro F1"
)

axes[1, 0].set_ylim(0, 1.05)

# Balanced accuracy

axes[1, 1].plot(
    epochs,
    history_data[
        "val_recording_balanced_accuracy"
    ],
    color="#428D83",
    label="Recording level"
)

axes[1, 1].set_title(
    "Validation Balanced Accuracy"
)

axes[1, 1].set_ylim(0, 1.05)

for ax in axes.flat:

    ax.axvline(
        best_epoch,
        color="#9B8BB7",
        linestyle="--",
        label="Selected epoch"
    )

    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "AcousticSense RT - FP32 Training",
    fontsize=17,
    fontweight="bold"
)

fig.savefig(
    MEDIA / "fp32_training_curves.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 14. Final status
# ==========================================

print("\n===== FP32 TRAINING COMPLETE =====")

print(
    "Epochs executed:",
    summary["epochs_executed"]
)

print("Best epoch:", best_epoch)

print(
    "Training duration:",
    round(training_seconds, 2),
    "seconds"
)

print(
    "Recording macro F1:",
    f"{recording_results['macro_f1'] * 100:.2f}%"
)

print("Model:", model_path)
print("Training curves: SAVED")
print("Training summary: SAVED")
print("Model save/reload: PASSED")
print("Independent test evaluation: PENDING")
print("STM32 deployment: PENDING")
