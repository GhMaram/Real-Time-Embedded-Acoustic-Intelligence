"""
AcousticSense RT
Resource-aware 1D CNN architecture
Target: STM32F407VGT6
"""

from pathlib import Path
import json

import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "config/acoustic_config.json"
DATA = ROOT / "dataset/processed"
MODELS = ROOT / "models/acoustic"
RESULTS = ROOT / "results/acoustic"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

cfg = json.loads(
    CONFIG.read_text(encoding="utf-8-sig")
)

INPUT_SHAPE = tuple(
    cfg["features"]["input_shape"]
)

NUM_CLASSES = len(cfg["classes"])
SEED = cfg["seed"]

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. CNN architecture
# ==========================================


def build_model():

    inputs = keras.Input(
        shape=INPUT_SHAPE,
        name="acoustic_input"
    )

    # Block 1: Initial temporal features

    x = layers.Conv1D(
        filters=16,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv1"
    )(inputs)

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool1"
    )(x)

    # Block 2: Intermediate acoustic patterns

    x = layers.Conv1D(
        filters=24,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv2"
    )(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool2"
    )(x)

    # Block 3: Higher-level acoustic features

    x = layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv3"
    )(x)

    # Compact feature aggregation

    x = layers.GlobalAveragePooling1D(
        name="global_average_pool"
    )(x)

    # Binary acoustic classification

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification"
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="AcousticSense_RT_CNN_V1"
    )

    return model


# ==========================================
# 3. Architecture analysis
# ==========================================


def analyze_model(model):

    total_params = model.count_params()

    weight_params = 0
    bias_params = 0
    macs = 0

    layer_info = []

    for layer in model.layers:

        info = {
            "name": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": list(
                layer.output.shape
            ),
            "parameters": layer.count_params()
        }

        if isinstance(layer, layers.Conv1D):

            weights = layer.get_weights()

            kernel = weights[0]

            weight_params += kernel.size

            if layer.use_bias:
                bias_params += weights[1].size

            output_length = int(
                layer.output.shape[1]
            )

            layer_macs = (
                output_length * kernel.size
            )

            macs += layer_macs
            info["macs"] = int(layer_macs)

        elif isinstance(layer, layers.Dense):

            weights = layer.get_weights()

            kernel = weights[0]

            weight_params += kernel.size

            if layer.use_bias:
                bias_params += weights[1].size

            macs += kernel.size
            info["macs"] = int(kernel.size)

        layer_info.append(info)

    assert (
        total_params ==
        weight_params + bias_params
    )

    fp32_bytes = total_params * 4

    # INT8 weights and INT32 biases.
    # Quantization metadata is excluded.

    int8_bytes = (
        weight_params +
        bias_params * 4
    )

    reduction = 100.0 * (
        1.0 - int8_bytes / fp32_bytes
    )

    return {
        "model": model.name,
        "input_shape": list(INPUT_SHAPE),
        "output_classes": NUM_CLASSES,

        "total_parameters": int(total_params),
        "weight_parameters": int(weight_params),
        "bias_parameters": int(bias_params),

        "fp32_parameter_bytes": int(fp32_bytes),

        "estimated_int8_parameter_bytes": int(
            int8_bytes
        ),

        "estimated_parameter_reduction_pct": round(
            reduction, 2
        ),

        "estimated_conv_dense_macs": int(macs),

        "layers": layer_info
    }


# ==========================================
# 4. Training input validation
# ==========================================


def validate_training_input(model):

    required_files = [
        "train_features.npz",
        "validation_features.npz",
        "test_features.npz",
        "normalization.npz"
    ]

    for name in required_files:

        if not (DATA / name).is_file():

            raise FileNotFoundError(
                f"Missing feature file: {name}. "
                "Run 02_extract_features.py first."
            )

    # Load training data only.
    # Independent test data remains untouched.

    with np.load(
        DATA / "train_features.npz",
        allow_pickle=False
    ) as dataset:

        X = dataset["X"]
        y = dataset["y"]

    assert X.ndim == 3

    assert tuple(
        X.shape[1:]
    ) == INPUT_SHAPE

    assert X.dtype == np.float32
    assert len(X) == len(y)
    assert len(X) > 0

    assert set(
        np.unique(y).tolist()
    ) == {0, 1}

    assert np.isfinite(X).all()

    print("\n===== TRAINING DATA CHECK =====")
    print("Training inputs:", X.shape)
    print("Training labels:", y.shape)

    # Forward-pass smoke test only.
    # This is NOT model training.

    sample = X[:8]

    prediction = model(
        sample,
        training=False
    ).numpy()

    assert prediction.shape == (
        len(sample),
        NUM_CLASSES
    )

    assert np.isfinite(prediction).all()

    assert np.allclose(
        prediction.sum(axis=1),
        1.0,
        atol=1e-5
    )

    print("CNN input compatibility: PASSED")
    print("Forward-pass smoke test: PASSED")
    print("Softmax output validation: PASSED")

    return list(X.shape)


# ==========================================
# 5. Main program
# ==========================================


def main():

    print(
        "===== ACOUSTICSENSE RT - "
        "CNN ARCHITECTURE ====="
    )

    print("TensorFlow:", tf.__version__)

    model = build_model()

    model.summary()

    summary = analyze_model(model)

    training_shape = validate_training_input(
        model
    )

    summary["training_input_shape"] = (
        training_shape
    )

    summary["forward_pass_test"] = "PASSED"
    summary["model_trained"] = False

    # Save the architecture without weights.

    architecture_file = (
        MODELS / "cnn_v1_architecture.json"
    )

    architecture_file.write_text(
        model.to_json(),
        encoding="utf-8"
    )

    summary_file = (
        RESULTS / "cnn_architecture_summary.json"
    )

    summary_file.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n===== RESOURCE ESTIMATES =====")

    print(
        "Total parameters:",
        summary["total_parameters"]
    )

    print(
        "FP32 parameter storage:",
        summary["fp32_parameter_bytes"],
        "bytes"
    )

    print(
        "Estimated INT8 parameter storage:",
        summary["estimated_int8_parameter_bytes"],
        "bytes"
    )

    print(
        "Estimated parameter reduction:",
        summary["estimated_parameter_reduction_pct"],
        "%"
    )

    print(
        "Estimated convolution/dense MACs:",
        summary["estimated_conv_dense_macs"]
    )

    print("\nArchitecture:", architecture_file)
    print("Analysis:", summary_file)

    print(
        "\n===== CNN ARCHITECTURE COMPLETE ====="
    )

    print("Architecture validation: PASSED")
    print("Model training: PENDING")
    print("STM32 deployment: PENDING")


if __name__ == "__main__":
    main()