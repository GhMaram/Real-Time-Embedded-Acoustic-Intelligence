"""
AcousticSense RT
FP32 versus INT8 comparative evaluation
Target: STM32F407VGT6
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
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
RESULTS = ROOT / "results/quantization"
ACOUSTIC = ROOT / "results/acoustic"
MEDIA = ROOT / "media"

RESULTS.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

FP32_PATH = MODELS / "fp32_cnn_v1.tflite"
INT8_PATH = MODELS / "int8_cnn_v1.tflite"

INPUT_SHAPE = (1, 61, 32)

PURPLE = "#7965AD"
TEAL = "#428D83"
PINK = "#C17C94"
GOLD = "#BD9455"


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


conversion = read_json(
    RESULTS / "conversion_summary.json"
)

selection = read_json(
    ACOUSTIC / "fp32_decision_threshold.json"
)

reference = read_json(
    ACOUSTIC / "fp32_test_summary.json"
)

THRESHOLD = float(selection["threshold"])

assert 0 <= THRESHOLD <= 1

# Verify that the reference model and
# both converted models have not changed.

assert (
    conversion["source_model_sha256"]
    == selection["model_sha256"]
    == reference["model_sha256"]
)

assert (
    sha256(FP32_PATH)
    == conversion["fp32"]["sha256"]
)

assert (
    sha256(INT8_PATH)
    == conversion["int8"]["sha256"]
)

assert np.isclose(
    THRESHOLD,
    conversion["decision_threshold"]
)

assert np.isclose(
    THRESHOLD,
    reference["threshold"]
)

print("===== ACOUSTICSENSE RT =====")
print("Model fingerprints: VERIFIED")
print("Frozen decision threshold:", THRESHOLD)

# ==========================================
# 2. Load the independent test dataset
# ==========================================

with np.load(
    DATA / "test_features.npz",
    allow_pickle=False
) as dataset:

    X = dataset["X"]
    y = dataset["y"]
    recording = dataset["recording"]

assert X.shape[1:] == (61, 32)
assert X.dtype == np.float32
assert y.ndim == 1
assert len(X) == len(y) == len(recording)
assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1}

assert len(np.unique(recording)) == 461

print("\n===== TEST DATASET =====")
print("Test windows:", X.shape)
print("Unique recordings:", len(np.unique(recording)))
print("Test machine: Fan 06")

# ==========================================
# 3. Initialize TFLite interpreters
# ==========================================

try:

    Interpreter = tf.lite.Interpreter

except AttributeError:

    from ai_edge_litert.interpreter import (
        Interpreter
    )


def create_interpreter(path, dtype):

    interpreter = Interpreter(
        model_path=str(path),
        num_threads=1
    )

    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    assert tuple(inp["shape"]) == INPUT_SHAPE
    assert tuple(out["shape"]) == (1, 2)

    assert inp["dtype"] == dtype
    assert out["dtype"] == dtype

    return interpreter, inp, out


fp32_runner = create_interpreter(
    FP32_PATH,
    np.float32
)

int8_runner = create_interpreter(
    INT8_PATH,
    np.int8
)

# ==========================================
# 4. Execute desktop inference
# ==========================================


def predict(runner, samples, name):

    interpreter, inp, out = runner

    quantized = inp["dtype"] == np.int8

    scores = np.empty(
        len(samples),
        dtype=np.float32
    )

    clipped = 0
    total = 0

    if quantized:

        input_scale, input_zero = (
            inp["quantization"]
        )

        output_scale, output_zero = (
            out["quantization"]
        )

        assert input_scale > 0
        assert output_scale > 0

    for i, sample in enumerate(samples):

        x = sample.reshape(INPUT_SHAPE)

        if quantized:

            q = (
                np.rint(x / input_scale)
                + input_zero
            )

            clipped += int(
                np.count_nonzero(
                    (q < -128) | (q > 127)
                )
            )

            total += q.size

            x = np.clip(
                q, -128, 127
            ).astype(np.int8)

        interpreter.set_tensor(
            inp["index"],
            x
        )

        interpreter.invoke()

        result = interpreter.get_tensor(
            out["index"]
        )[0]

        if quantized:

            result = (
                result.astype(np.float32)
                - output_zero
            ) * output_scale

        scores[i] = result[1]

        if (
            (i + 1) % 1000 == 0
            or i + 1 == len(samples)
        ):

            print(
                f"{name}: "
                f"{i + 1}/{len(samples)}"
            )

    assert np.isfinite(scores).all()

    clipping_pct = (
        100.0 * clipped / total
        if total else 0.0
    )

    return scores, clipping_pct


print("\n===== FP32 INFERENCE =====")

fp32_scores, _ = predict(
    fp32_runner,
    X,
    "FP32"
)

print("\n===== INT8 INFERENCE =====")

int8_scores, clipping_pct = predict(
    int8_runner,
    X,
    "INT8"
)

# ==========================================
# 5. Recording-level aggregation
# ==========================================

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

record_y = (
    label_sums / counts
).astype(np.int64)

assert np.bincount(
    record_y,
    minlength=2
).tolist() == [100, 361]


def aggregate(scores):

    return (
        np.bincount(
            inverse,
            weights=scores
        ) / counts
    )


record_fp32 = aggregate(fp32_scores)
record_int8 = aggregate(int8_scores)

# ==========================================
# 6. Classification metrics
# ==========================================


def evaluate(labels, scores):

    predicted = (
        scores >= THRESHOLD
    ).astype(np.int64)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predicted,
            labels=[0, 1],
            zero_division=0
        )
    )

    return {
        "samples": len(labels),

        "accuracy": float(
            accuracy_score(labels, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predicted
            )
        ),

        "macro_f1": float(f1.mean()),
        "roc_auc": float(
            roc_auc_score(labels, scores)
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
            labels,
            predicted,
            labels=[0, 1]
        ).tolist()
    }


fp32_window = evaluate(
    y, fp32_scores
)

int8_window = evaluate(
    y, int8_scores
)

fp32_record = evaluate(
    record_y, record_fp32
)

int8_record = evaluate(
    record_y, record_int8
)

# ==========================================
# 7. Quantization impact
# ==========================================


def compare_scores(fp32, int8):

    error = np.abs(fp32 - int8)

    fp32_pred = fp32 >= THRESHOLD
    int8_pred = int8 >= THRESHOLD

    return {
        "mean_absolute_error": float(
            error.mean()
        ),

        "maximum_absolute_error": float(
            error.max()
        ),

        "p95_absolute_error": float(
            np.percentile(error, 95)
        ),

        "decision_agreement_pct": float(
            100 * np.mean(
                fp32_pred == int8_pred
            )
        ),

        "changed_decisions": int(
            np.count_nonzero(
                fp32_pred != int8_pred
            )
        )
    }


window_error = compare_scores(
    fp32_scores,
    int8_scores
)

record_error = compare_scores(
    record_fp32,
    record_int8
)

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "normal_recall",
    "anomaly_recall",
    "roc_auc"
]

record_delta = {
    key: float(
        100 * (
            int8_record[key]
            - fp32_record[key]
        )
    )
    for key in METRICS
}

window_delta = {
    key: float(
        100 * (
            int8_window[key]
            - fp32_window[key]
        )
    )
    for key in METRICS
}

f1_drop = -record_delta["macro_f1"]

# ==========================================
# 8. Model storage comparison
# ==========================================

fp32_size = FP32_PATH.stat().st_size
int8_size = INT8_PATH.stat().st_size

reduction = 100 * (
    1 - int8_size / fp32_size
)

compression = fp32_size / int8_size

# Compare FP32 TFLite with our
# previously evaluated Keras reference.

keras_reference_delta = {
    key: float(
        100 * (
            fp32_record[key]
            - reference["recording_metrics"][key]
        )
    )
    for key in METRICS
}

# ==========================================
# 9. Research target verification
# ==========================================

targets = {
    "fp32_recording_macro_f1_ge_85_pct": (
        fp32_record["macro_f1"] >= 0.85
    ),

    "int8_f1_drop_le_3_pp": (
        f1_drop <= 3.0 + 1e-9
    ),

    "int8_anomaly_recall_ge_80_pct": (
        int8_record["anomaly_recall"] >= 0.80
    ),

    "int8_normal_recall_ge_80_pct": (
        int8_record["normal_recall"] >= 0.80
    )
}

# ==========================================
# 10. Save experimental summary
# ==========================================

summary = {
    "project": "AcousticSense RT",

    "evaluation_platform": "PC TFLite runtime",

    "source_model_sha256": (
        conversion["source_model_sha256"]
    ),

    "fp32_sha256": sha256(FP32_PATH),
    "int8_sha256": sha256(INT8_PATH),

    "test_machine": "06",
    "test_windows": len(y),
    "test_recordings": len(record_y),

    "decision_threshold": THRESHOLD,
    "recording_aggregation": "mean_window_score",

    "fp32": {
        "file_bytes": fp32_size,
        "window_metrics": fp32_window,
        "recording_metrics": fp32_record
    },

    "int8": {
        "file_bytes": int8_size,
        "window_metrics": int8_window,
        "recording_metrics": int8_record,
        "input_clipping_pct": clipping_pct
    },

    "comparison": {
        "file_size_reduction_pct": reduction,
        "compression_ratio": compression,

        "recording_metric_delta_pp": record_delta,
        "window_metric_delta_pp": window_delta,

        "recording_f1_drop_pp": f1_drop,

        "window_score_error": window_error,
        "recording_score_error": record_error,

        "keras_to_fp32_recording_delta_pp": (
            keras_reference_delta
        )
    },

    "targets": targets,
    "hardware_validated": False
}

summary_path = (
    RESULTS / "fp32_int8_comparison.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=4,
        allow_nan=False
    ),
    encoding="utf-8"
)

# ==========================================
# 11. Performance comparison graphs
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10),
    constrained_layout=True
)

# Classification comparison

keys = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "normal_recall",
    "anomaly_recall"
]

labels = [
    "Accuracy",
    "Balanced\naccuracy",
    "Macro F1",
    "Normal\nrecall",
    "Anomaly\nrecall"
]

positions = np.arange(len(keys))

bars1 = axes[0, 0].bar(
    positions - 0.18,
    [100 * fp32_record[k] for k in keys],
    width=0.36,
    color=PURPLE,
    label="FP32"
)

bars2 = axes[0, 0].bar(
    positions + 0.18,
    [100 * int8_record[k] for k in keys],
    width=0.36,
    color=TEAL,
    label="INT8"
)

axes[0, 0].bar_label(
    bars1, fmt="%.1f", fontsize=8
)

axes[0, 0].bar_label(
    bars2, fmt="%.1f", fontsize=8
)

axes[0, 0].set_xticks(
    positions, labels
)

axes[0, 0].set(
    title="Recording-Level Classification",
    ylabel="Performance (%)",
    ylim=(0, 110)
)

axes[0, 0].legend()

# Model size comparison

bars = axes[0, 1].bar(
    ["FP32", "INT8"],
    [fp32_size / 1024, int8_size / 1024],
    color=[PURPLE, TEAL]
)

axes[0, 1].bar_label(
    bars, fmt="%.2f KiB"
)

axes[0, 1].set(
    title=(
        f"TFLite Storage Reduction: "
        f"{reduction:.2f}%"
    ),
    ylabel="Model file size (KiB)"
)

axes[0, 1].margins(y=0.15)

# Numerical score agreement

axes[1, 0].scatter(
    record_fp32,
    record_int8,
    color=PURPLE,
    alpha=0.55,
    s=15
)

axes[1, 0].plot(
    [0, 1], [0, 1],
    "--",
    color="#999999",
    label="Perfect agreement"
)

axes[1, 0].set(
    title="Recording-Level Score Agreement",
    xlabel="FP32 anomaly score",
    ylabel="INT8 anomaly score",
    xlim=(0, 1.02),
    ylim=(0, 1.02)
)

axes[1, 0].legend()

# Quantization error distribution

axes[1, 1].hist(
    np.abs(fp32_scores - int8_scores),
    bins=40,
    color=PINK,
    edgecolor="white"
)

axes[1, 1].set(
    title="Window-Level Quantization Error",
    xlabel="Absolute anomaly-score error",
    ylabel="Number of windows"
)

for ax in axes.flat:

    ax.grid(alpha=0.18)

fig.suptitle(
    "AcousticSense RT - FP32 vs INT8",
    fontsize=18,
    fontweight="bold"
)

fig.savefig(
    MEDIA / "fp32_int8_comparison.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 12. Confusion matrices
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 5),
    constrained_layout=True
)

matrices = [
    np.array(fp32_record["confusion_matrix"]),
    np.array(int8_record["confusion_matrix"])
]

vmax = max(m.max() for m in matrices)

for ax, matrix, name, cmap in zip(
    axes,
    matrices,
    ["FP32", "INT8"],
    ["Purples", "Greens"]
):

    ax.imshow(
        matrix,
        cmap=cmap,
        vmin=0,
        vmax=vmax
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j, i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color=(
                    "white"
                    if matrix[i, j] > vmax / 2
                    else "black"
                )
            )

    ax.set_xticks(
        [0, 1], ["Normal", "Anomaly"]
    )

    ax.set_yticks(
        [0, 1], ["Normal", "Anomaly"]
    )

    ax.set(
        title=name,
        xlabel="Predicted condition",
        ylabel="Actual condition"
    )

fig.suptitle(
    "Recording-Level Confusion Matrices",
    fontsize=16,
    fontweight="bold"
)

fig.savefig(
    MEDIA / "fp32_int8_confusion_matrices.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 13. ROC comparison
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

for scores, name, color in [
    (record_fp32, "FP32", PURPLE),
    (record_int8, "INT8", TEAL)
]:

    fpr, tpr, _ = roc_curve(
        record_y, scores
    )

    auc = roc_auc_score(
        record_y, scores
    )

    ax.plot(
        fpr, tpr,
        linewidth=2,
        color=color,
        label=f"{name} - AUC: {auc:.3f}"
    )

ax.plot(
    [0, 1], [0, 1],
    "--",
    color="#999999",
    label="Random classifier"
)

ax.set(
    title="FP32 vs INT8 - Recording-Level ROC",
    xlabel="False positive rate",
    ylabel="True positive rate",
    xlim=(0, 1),
    ylim=(0, 1.05)
)

ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    MEDIA / "fp32_int8_roc.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 14. Final terminal report
# ==========================================

print("\n===== RECORDING-LEVEL COMPARISON =====")

print(
    f"{'Metric':24s}"
    f"{'FP32':>10s}"
    f"{'INT8':>10s}"
    f"{'Delta pp':>12s}"
)

for key in METRICS:

    print(
        f"{key:24s}"
        f"{100 * fp32_record[key]:10.2f}"
        f"{100 * int8_record[key]:10.2f}"
        f"{record_delta[key]:+12.2f}"
    )

print("\n===== STORAGE =====")
print("FP32 model:", fp32_size, "bytes")
print("INT8 model:", int8_size, "bytes")

print(
    "Model size reduction:",
    f"{reduction:.2f}%"
)

print(
    "Compression ratio:",
    f"{compression:.2f}x"
)

print("\n===== QUANTIZATION IMPACT =====")

print(
    "Recording F1 degradation:",
    f"{f1_drop:.2f} pp"
)

print(
    "Window decision agreement:",
    f"{window_error['decision_agreement_pct']:.2f}%"
)

print(
    "Recording decision agreement:",
    f"{record_error['decision_agreement_pct']:.2f}%"
)

print(
    "INT8 input clipping:",
    f"{clipping_pct:.4f}%"
)

print("\n===== RESEARCH TARGETS =====")

for target, passed in targets.items():

    print(
        target,
        "PASS" if passed else "NOT MET"
    )

print("\n===== COMPARISON COMPLETE =====")
print("FP32 evaluation: COMPLETED")
print("INT8 evaluation: COMPLETED")
print("Comparison graphs: SAVED")
print("Experimental summary: SAVED")
print("STM32 performance measurements: PENDING")
print("Summary:", summary_path)
