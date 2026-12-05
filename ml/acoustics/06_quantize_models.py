"""
AcousticSense RT
FP32 conversion and full INT8 post-training quantization
Target: STM32F407VGT6
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import tempfile

import numpy as np
import tensorflow as tf

# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "dataset/processed"
MODELS = ROOT / "models/acoustic"
RESULTS = ROOT / "results/quantization"

RESULTS.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS / "fp32_cnn_v1.keras"

FP32_PATH = MODELS / "fp32_cnn_v1.tflite"
INT8_PATH = MODELS / "int8_cnn_v1.tflite"

cfg = json.loads(
    (ROOT / "config/acoustic_config.json")
    .read_text(encoding="utf-8-sig")
)

SEED = cfg["seed"]

INPUT_SHAPE = tuple(
    cfg["features"]["input_shape"]
)

BATCH_SHAPE = (1, *INPUT_SHAPE)

CALIBRATION_PER_CLASS = 200
SMOKE_TEST_SAMPLES = 64

rng = np.random.default_rng(SEED)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 2. Load the frozen trained model
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

assert model.input_shape[1:] == INPUT_SHAPE
assert model.output_shape[-1] == 2
assert model.count_params() == 6154

model_hash = sha256(MODEL_PATH)

threshold_config = json.loads(
    (
        ROOT / "results/acoustic/"
        "fp32_decision_threshold.json"
    ).read_text(encoding="utf-8-sig")
)

assert (
    threshold_config["model_sha256"]
    == model_hash
), "The trained FP32 model has changed"

THRESHOLD = float(
    threshold_config["threshold"]
)

print("===== ACOUSTICSENSE RT =====")
print("TensorFlow:", tf.__version__)
print("Source model:", model.name)
print("Parameters:", model.count_params())
print("Input shape:", BATCH_SHAPE)
print("Frozen threshold:", THRESHOLD)
print("Model fingerprint: VERIFIED")

# ==========================================
# 3. Prepare calibration data
# ==========================================

with np.load(
    DATA / "train_features.npz",
    allow_pickle=False
) as dataset:

    X_train = dataset["X"]
    y_train = dataset["y"]

assert X_train.shape[1:] == INPUT_SHAPE
assert X_train.dtype == np.float32
assert np.isfinite(X_train).all()
assert len(X_train) == len(y_train)

selected_indices = []

for label in (0, 1):

    indices = np.flatnonzero(
        y_train == label
    )

    if len(indices) < CALIBRATION_PER_CLASS:

        raise RuntimeError(
            f"Insufficient calibration "
            f"samples for class {label}"
        )

    chosen = rng.choice(
        indices,
        size=CALIBRATION_PER_CLASS,
        replace=False
    )

    selected_indices.extend(
        chosen.tolist()
    )

selected_indices = np.asarray(
    selected_indices,
    dtype=np.int64
)

rng.shuffle(selected_indices)

X_calibration = X_train[
    selected_indices
].copy()

calibration_counts = Counter(
    y_train[selected_indices].tolist()
)

del X_train, y_train

print("\n===== CALIBRATION DATA =====")

print(
    "Normal windows:",
    calibration_counts[0]
)

print(
    "Anomaly windows:",
    calibration_counts[1]
)

print(
    "Total calibration windows:",
    len(X_calibration)
)

print("Calibration source: TRAINING ONLY")
print("Test data: NOT LOADED")


def representative_dataset():

    for sample in X_calibration:

        yield [
            sample.reshape(
                BATCH_SHAPE
            ).astype(np.float32)
        ]


# ==========================================
# 4. Export fixed-batch inference model
# ==========================================

with tempfile.TemporaryDirectory() as temp:

    saved_model_path = (
        Path(temp) / "saved_model"
    )

    model.export(
        str(saved_model_path),
        format="tf_saved_model",
        input_signature=[
            tf.TensorSpec(
                shape=BATCH_SHAPE,
                dtype=tf.float32,
                name="acoustic_input"
            )
        ]
    )

    # ======================================
    # 5. Convert FP32 model
    # ======================================

    print("\n===== FP32 CONVERSION =====")

    converter_fp32 = (
        tf.lite.TFLiteConverter
        .from_saved_model(
            str(saved_model_path),
            signature_keys=[
                "serving_default"
            ]
        )
    )

    converter_fp32.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    fp32_model = converter_fp32.convert()

    FP32_PATH.write_bytes(fp32_model)

    print("FP32 TFLite model: SAVED")

    # ======================================
    # 6. Convert full INT8 model
    # ======================================

    print("\n===== INT8 QUANTIZATION =====")

    converter_int8 = (
        tf.lite.TFLiteConverter
        .from_saved_model(
            str(saved_model_path),
            signature_keys=[
                "serving_default"
            ]
        )
    )

    converter_int8.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter_int8.representative_dataset = (
        representative_dataset
    )

    converter_int8.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter_int8.inference_input_type = (
        tf.int8
    )

    converter_int8.inference_output_type = (
        tf.int8
    )

    int8_model = converter_int8.convert()

    INT8_PATH.write_bytes(int8_model)

    print("Full INT8 TFLite model: SAVED")


# ==========================================
# 7. Initialize desktop interpreters
# ==========================================

try:

    Interpreter = tf.lite.Interpreter

except AttributeError:

    from ai_edge_litert.interpreter import (
        Interpreter
    )


def inspect_model(path, expected_dtype):

    interpreter = Interpreter(
        model_path=str(path),
        num_threads=1
    )

    interpreter.allocate_tensors()

    input_details = (
        interpreter.get_input_details()[0]
    )

    output_details = (
        interpreter.get_output_details()[0]
    )

    assert tuple(
        input_details["shape"]
    ) == BATCH_SHAPE

    assert tuple(
        output_details["shape"]
    ) == (1, 2)

    assert (
        input_details["dtype"]
        == expected_dtype
    )

    assert (
        output_details["dtype"]
        == expected_dtype
    )

    input_scale, input_zero = (
        input_details["quantization"]
    )

    output_scale, output_zero = (
        output_details["quantization"]
    )

    tensor_types = Counter(
        np.dtype(t["dtype"]).name
        for t in interpreter.get_tensor_details()
    )

    if expected_dtype == np.int8:

        assert input_scale > 0
        assert output_scale > 0

        float_tensors = [
            t["name"]
            for t in interpreter.get_tensor_details()
            if np.issubdtype(
                t["dtype"],
                np.floating
            )
        ]

        assert not float_tensors, (
            f"Unexpected floating-point "
            f"tensors: {float_tensors}"
        )

    info = {
        "file": path.name,
        "file_bytes": path.stat().st_size,
        "sha256": sha256(path),

        "input_shape": (
            input_details["shape"].tolist()
        ),

        "output_shape": (
            output_details["shape"].tolist()
        ),

        "input_dtype": (
            np.dtype(
                input_details["dtype"]
            ).name
        ),

        "output_dtype": (
            np.dtype(
                output_details["dtype"]
            ).name
        ),

        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero),

        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero),

        "tensor_dtypes": dict(tensor_types)
    }

    print(f"\nModel: {path.name}")
    print("Input type:", info["input_dtype"])
    print("Output type:", info["output_dtype"])
    print("Input shape:", info["input_shape"])
    print("File size:", info["file_bytes"])
    print("Tensor types:", tensor_types)

    return (
        interpreter,
        input_details,
        output_details,
        info
    )


fp32_runner = inspect_model(
    FP32_PATH,
    np.float32
)

int8_runner = inspect_model(
    INT8_PATH,
    np.int8
)


# ==========================================
# 8. Quantization and inference functions
# ==========================================

def predict_tflite(runner, samples):

    interpreter, inp, out, info = runner

    predictions = []

    clipped_values = 0
    total_values = 0

    quantized = (
        inp["dtype"] == np.int8
    )

    for sample in samples:

        x = sample.reshape(
            BATCH_SHAPE
        )

        if quantized:

            scale = info["input_scale"]
            zero = info["input_zero_point"]

            raw_q = (
                np.rint(x / scale) + zero
            )

            clipped_values += int(
                np.count_nonzero(
                    (raw_q < -128)
                    | (raw_q > 127)
                )
            )

            total_values += raw_q.size

            x = np.clip(
                raw_q,
                -128,
                127
            ).astype(np.int8)

        else:

            x = x.astype(np.float32)

        interpreter.set_tensor(
            inp["index"],
            x
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            out["index"]
        )

        if quantized:

            output = (
                output.astype(np.float32)
                - info["output_zero_point"]
            ) * info["output_scale"]

        predictions.append(
            output[0].copy()
        )

    predictions = np.asarray(
        predictions,
        dtype=np.float32
    )

    assert np.isfinite(
        predictions
    ).all()

    clipping_pct = (
        100.0 * clipped_values / total_values
        if total_values
        else 0.0
    )

    return predictions, clipping_pct


# ==========================================
# 9. Validation smoke test
# ==========================================

print("\n===== DESKTOP SMOKE TEST =====")

with np.load(
    DATA / "validation_features.npz",
    allow_pickle=False
) as dataset:

    X_val = dataset["X"]
    y_val = dataset["y"]

assert X_val.shape[1:] == INPUT_SHAPE
assert X_val.dtype == np.float32
assert np.isfinite(X_val).all()

smoke_indices = []

for label in (0, 1):

    indices = np.flatnonzero(
        y_val == label
    )

    n = min(
        SMOKE_TEST_SAMPLES // 2,
        len(indices)
    )

    assert n > 0

    smoke_indices.extend(
        rng.choice(
            indices,
            size=n,
            replace=False
        ).tolist()
    )

X_smoke = X_val[
    smoke_indices
].copy()

del X_val, y_val

keras_predictions = model.predict(
    X_smoke,
    batch_size=32,
    verbose=0
)

fp32_predictions, _ = predict_tflite(
    fp32_runner,
    X_smoke
)

int8_predictions, clipping_pct = (
    predict_tflite(
        int8_runner,
        X_smoke
    )
)

# FP32 conversion must preserve the
# original model's numerical behavior.

np.testing.assert_allclose(
    keras_predictions,
    fp32_predictions,
    rtol=1e-4,
    atol=1e-5
)

print("Keras vs FP32 TFLite parity: PASSED")

fp32_error = np.abs(
    keras_predictions
    - fp32_predictions
)

int8_score_error = np.abs(
    fp32_predictions[:, 1]
    - int8_predictions[:, 1]
)

fp32_labels = (
    fp32_predictions[:, 1] >= THRESHOLD
)

int8_labels = (
    int8_predictions[:, 1] >= THRESHOLD
)

agreement = float(
    np.mean(fp32_labels == int8_labels)
)

print(
    "INT8 inference smoke test: PASSED"
)

print(
    "INT8 mean anomaly-score error:",
    float(int8_score_error.mean())
)

print(
    "INT8 maximum anomaly-score error:",
    float(int8_score_error.max())
)

print(
    "Decision agreement:",
    f"{agreement * 100:.2f}%"
)

print(
    "INT8 input clipping:",
    f"{clipping_pct:.4f}%"
)


# ==========================================
# 10. Calculate actual model file savings
# ==========================================

fp32_info = fp32_runner[3]
int8_info = int8_runner[3]

fp32_size = fp32_info["file_bytes"]
int8_size = int8_info["file_bytes"]

reduction = 100.0 * (
    1.0 - int8_size / fp32_size
)

summary = {
    "project": "AcousticSense RT",

    "method": (
        "Full integer post-training quantization"
    ),

    "tensorflow_version": tf.__version__,

    "source_model": MODEL_PATH.name,
    "source_model_sha256": model_hash,

    "parameters": model.count_params(),
    "decision_threshold": THRESHOLD,

    "calibration": {
        "source": "train",
        "seed": SEED,
        "samples": len(X_calibration),
        "normal": calibration_counts[0],
        "anomaly": calibration_counts[1],
        "selected_indices": (
            selected_indices.tolist()
        )
    },

    "fp32": fp32_info,
    "int8": int8_info,

    "tflite_file_reduction_pct": round(
        reduction,
        4
    ),

    "smoke_test": {
        "source": "validation",
        "samples": len(X_smoke),

        "keras_fp32_parity": "PASSED",

        "keras_fp32_max_abs_error": float(
            fp32_error.max()
        ),

        "int8_mean_score_error": float(
            int8_score_error.mean()
        ),

        "int8_max_score_error": float(
            int8_score_error.max()
        ),

        "fp32_int8_decision_agreement_pct": (
            agreement * 100
        ),

        "int8_input_clipping_pct": (
            clipping_pct
        )
    },

    "independent_test_evaluated": False,
    "stm32_compatibility_verified": False,
    "hardware_validated": False
}

summary_path = (
    RESULTS / "conversion_summary.json"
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
# 11. Final report
# ==========================================

print("\n===== MODEL SIZE COMPARISON =====")

print(
    "FP32 TFLite:",
    fp32_size,
    "bytes"
)

print(
    "INT8 TFLite:",
    int8_size,
    "bytes"
)

print(
    "File size reduction:",
    f"{reduction:.2f}%"
)

print("\n===== INT8 QUANTIZATION DETAILS =====")

print(
    "Input scale:",
    int8_info["input_scale"]
)

print(
    "Input zero point:",
    int8_info["input_zero_point"]
)

print(
    "Output scale:",
    int8_info["output_scale"]
)

print(
    "Output zero point:",
    int8_info["output_zero_point"]
)

print("\n===== CONVERSION COMPLETE =====")
print("FP32 conversion: PASSED")
print("Full INT8 conversion: PASSED")
print("FP32 numerical parity: PASSED")
print("INT8 desktop inference: PASSED")
print("Full classification comparison: PENDING")
print("STM32 compatibility: PENDING")
print("Summary:", summary_path)
