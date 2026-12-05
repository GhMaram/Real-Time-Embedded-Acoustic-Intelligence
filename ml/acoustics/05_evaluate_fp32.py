"""
AcousticSense RT
FP32 validation and independent test evaluation
"""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve
)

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

RESULTS.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS / "fp32_cnn_v1.keras"

THRESHOLD_PATH = RESULTS / "fp32_decision_threshold.json"

INPUT_SHAPE = (61, 32)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--test",
    action="store_true",
    help="Evaluate independent test data"
)

args = parser.parse_args()


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 2. Load trained FP32 model
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

assert model.input_shape[1:] == INPUT_SHAPE
assert model.output_shape[-1] == 2
assert model.count_params() == 6154

model_hash = file_hash(MODEL_PATH)

print("===== ACOUSTICSENSE RT =====")
print("Model:", model.name)
print("Parameters:", model.count_params())


# ==========================================
# 3. Load acoustic features
# ==========================================

def load_split(split):

    with np.load(
        DATA / f"{split}_features.npz",
        allow_pickle=False
    ) as dataset:

        X = dataset["X"]
        y = dataset["y"]
        recording = dataset["recording"]

    assert X.shape[1:] == INPUT_SHAPE
    assert X.dtype == np.float32
    assert y.ndim == 1

    assert len(X) == len(y) == len(recording)
    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}

    return X, y, recording


def predict_scores(X):

    probabilities = model.predict(
        X,
        batch_size=128,
        verbose=0
    )

    assert probabilities.shape == (len(X), 2)

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    )

    return probabilities[:, 1]


# ==========================================
# 4. Recording-level aggregation
# ==========================================

def aggregate_recordings(y, scores, recording):

    names, inverse = np.unique(
        recording,
        return_inverse=True
    )

    counts = np.bincount(inverse)

    label_sums = np.bincount(
        inverse,
        weights=y
    )

    assert np.all(
        (label_sums == 0)
        | (label_sums == counts)
    )

    labels = (
        label_sums / counts
    ).astype(np.int64)

    mean_scores = (
        np.bincount(
            inverse,
            weights=scores
        ) / counts
    )

    return labels, mean_scores


# ==========================================
# 5. Evaluation metrics
# ==========================================

def evaluate(y, scores, threshold):

    predicted = (
        scores >= threshold
    ).astype(np.int64)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            predicted,
            labels=[0, 1],
            zero_division=0
        )
    )

    return {
        "samples": len(y),

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, predicted)
        ),

        "macro_f1": float(
            f1_score(
                y,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y, scores)
        ),

        "normal_precision": float(precision[0]),
        "anomaly_precision": float(precision[1]),

        "normal_recall": float(recall[0]),
        "anomaly_recall": float(recall[1]),

        "normal_f1": float(f1[0]),
        "anomaly_f1": float(f1[1]),

        "normal_support": int(support[0]),
        "anomaly_support": int(support[1]),

        "confusion_matrix": confusion_matrix(
            y,
            predicted,
            labels=[0, 1]
        ).tolist()
    }


def print_metrics(title, metrics):

    print(f"\n===== {title} =====")

    for key in (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "normal_precision",
        "anomaly_precision",
        "normal_recall",
        "anomaly_recall",
        "roc_auc"
    ):

        print(
            f"{key:22s}: "
            f"{metrics[key] * 100:.2f}%"
        )

    print(
        "Confusion matrix:",
        metrics["confusion_matrix"]
    )


# ==========================================
# 6. Validation-only threshold selection
# ==========================================

def select_threshold():

    X, y, recording = load_split(
        "validation"
    )

    scores = predict_scores(X)

    ry, rs = aggregate_recordings(
        y,
        scores,
        recording
    )

    thresholds = np.linspace(
        0.05,
        0.95,
        91
    )

    macro_scores = []
    balanced_scores = []

    for threshold in thresholds:

        metrics = evaluate(
            ry,
            rs,
            threshold
        )

        macro_scores.append(
            metrics["macro_f1"]
        )

        balanced_scores.append(
            metrics["balanced_accuracy"]
        )

    # Prefer maximum recording-level macro F1.
    # For ties, prefer a threshold closer to 0.5.

    best_index = max(
        range(len(thresholds)),
        key=lambda i: (
            macro_scores[i],
            -abs(thresholds[i] - 0.5)
        )
    )

    best_threshold = float(
        thresholds[best_index]
    )

    baseline = evaluate(
        ry,
        rs,
        0.5
    )

    selected = evaluate(
        ry,
        rs,
        best_threshold
    )

    window_metrics = evaluate(
        y,
        scores,
        best_threshold
    )

    print_metrics(
        "VALIDATION - DEFAULT THRESHOLD",
        baseline
    )

    print_metrics(
        "VALIDATION - SELECTED THRESHOLD",
        selected
    )

    summary = {
        "model": MODEL_PATH.name,
        "model_sha256": model_hash,

        "selection_dataset": "validation",

        "selection_metric": (
            "recording_level_macro_f1"
        ),

        "threshold": best_threshold,

        "aggregation": "mean_window_score",

        "validation_default_metrics": baseline,

        "validation_recording_metrics": selected,

        "validation_window_metrics": window_metrics
    }

    save_json(
        THRESHOLD_PATH,
        summary
    )

    # Threshold selection plot

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        thresholds,
        macro_scores,
        color="#7965AD",
        linewidth=2,
        label="Macro F1"
    )

    ax.plot(
        thresholds,
        balanced_scores,
        color="#428D83",
        linewidth=2,
        label="Balanced accuracy"
    )

    ax.axvline(
        best_threshold,
        color="#C17C94",
        linestyle="--",
        label=f"Selected: {best_threshold:.2f}"
    )

    ax.set(
        title="AcousticSense RT - Threshold Selection",
        xlabel="Anomaly decision threshold",
        ylabel="Validation score",
        ylim=(0, 1.05)
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        MEDIA / "fp32_threshold_selection.png",
        dpi=200
    )

    plt.close(fig)

    print(
        "\nSelected threshold:",
        round(best_threshold, 4)
    )

    print("Threshold configuration: SAVED")
    print("Independent test data: NOT LOADED")

    print(
        "\n===== VALIDATION COMPLETE ====="
    )


# ==========================================
# 7. Confusion matrix visualization
# ==========================================

def draw_confusion(ax, metrics, title):

    matrix = np.asarray(
        metrics["confusion_matrix"]
    )

    ax.imshow(
        matrix,
        cmap="Purples"
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=17,
                fontweight="bold",
                color=(
                    "white"
                    if matrix[i, j] >
                    matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(
        [0, 1],
        ["Normal", "Anomaly"]
    )

    ax.set_yticks(
        [0, 1],
        ["Normal", "Anomaly"]
    )

    ax.set(
        xlabel="Predicted condition",
        ylabel="Actual condition",
        title=title
    )


# ==========================================
# 8. Independent test evaluation
# ==========================================

def evaluate_test():

    if not THRESHOLD_PATH.is_file():

        raise RuntimeError(
            "Run validation-only threshold "
            "selection first."
        )

    selection = json.loads(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    if selection["model_sha256"] != model_hash:

        raise RuntimeError(
            "The trained model has changed. "
            "Repeat validation before testing."
        )

    threshold = float(
        selection["threshold"]
    )

    X, y, recording = load_split(
        "test"
    )

    scores = predict_scores(X)

    ry, rs = aggregate_recordings(
        y,
        scores,
        recording
    )

    window = evaluate(
        y,
        scores,
        threshold
    )

    record = evaluate(
        ry,
        rs,
        threshold
    )

    print_metrics(
        "INDEPENDENT TEST - WINDOW LEVEL",
        window
    )

    print_metrics(
        "INDEPENDENT TEST - RECORDING LEVEL",
        record
    )

    summary = {
        "model": MODEL_PATH.name,
        "model_sha256": model_hash,
        "precision": "FP32",
        "test_machine": "06",

        "threshold": threshold,

        "window_metrics": window,
        "recording_metrics": record,

        "targets": {
            "macro_f1_at_least_85_pct": (
                record["macro_f1"] >= 0.85
            ),
            "anomaly_recall_at_least_80_pct": (
                record["anomaly_recall"] >= 0.80
            ),
            "normal_recall_at_least_80_pct": (
                record["normal_recall"] >= 0.80
            )
        },

        "hardware_validated": False
    }

    save_json(
        RESULTS / "fp32_test_summary.json",
        summary
    )

    # Confusion matrices

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    draw_confusion(
        axes[0],
        window,
        "Window-Level Confusion Matrix"
    )

    draw_confusion(
        axes[1],
        record,
        "Recording-Level Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        MEDIA / "fp32_confusion_matrices.png",
        dpi=200
    )

    plt.close(fig)

    # ROC curves

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for labels, values, name, color in [
        (y, scores, "Window level", "#7965AD"),
        (ry, rs, "Recording level", "#428D83")
    ]:

        fpr, tpr, _ = roc_curve(
            labels,
            values
        )

        auc = roc_auc_score(
            labels,
            values
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=color,
            label=f"{name} - AUC: {auc:.3f}"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="#999999",
        label="Random classifier"
    )

    ax.set(
        title="AcousticSense RT - FP32 ROC Curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.05)
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        MEDIA / "fp32_roc_curves.png",
        dpi=200
    )

    plt.close(fig)

    print("\n===== TARGET VERIFICATION =====")

    for target, passed in summary["targets"].items():

        print(
            target,
            "PASS" if passed else "NOT MET"
        )

    print(
        "\n===== FP32 EVALUATION COMPLETE ====="
    )

    print("Test summary: SAVED")
    print("Confusion matrices: SAVED")
    print("ROC curves: SAVED")
    print("STM32 validation: PENDING")


# ==========================================
# 9. Execution
# ==========================================

if __name__ == "__main__":

    if args.test:
        evaluate_test()
    else:
        select_threshold()