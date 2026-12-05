from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

# ==========================================
# 1. Manual 1D convolution
# ==========================================

signal = np.array(
    [0, 0, 1, 3, 1, 0, 0, 0],
    dtype=np.float32
)

kernel = np.array(
    [-1, 0, 1],
    dtype=np.float32
)

kernel_size = len(kernel)

convolution = []

print("===== MANUAL CONVOLUTION =====")

for i in range(len(signal) - kernel_size + 1):

    window = signal[i:i + kernel_size]

    result = np.sum(window * kernel)

    convolution.append(result)

    print(
        f"Window: {window} | "
        f"Output: {result}"
    )

convolution = np.array(convolution)

# ==========================================
# 2. ReLU activation
# ==========================================

relu = np.maximum(0, convolution)

# ==========================================
# 3. Max pooling
# ==========================================

pooling = np.array([
    np.max(relu[i:i + 2])
    for i in range(0, len(relu) - 1, 2)
])

print("\n===== SIGNAL PROCESSING =====")

print("Input:", signal)
print("Kernel:", kernel)
print("Convolution:", convolution)
print("ReLU:", relu)
print("Max pooling:", pooling)

# ==========================================
# 4. Build a lightweight 1D CNN
# ==========================================

tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(128, 6)
    ),

    tf.keras.layers.Conv1D(
        filters=8,
        kernel_size=3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.MaxPooling1D(
        pool_size=2
    ),

    tf.keras.layers.Conv1D(
        filters=16,
        kernel_size=3,
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.GlobalAveragePooling1D(),

    tf.keras.layers.Dense(
        3,
        activation="softmax"
    )

], name="Educational_Tiny_CNN")

print("\n===== CNN ARCHITECTURE =====")

model.summary()

# ==========================================
# 5. Parameter memory estimation
# ==========================================

params = model.count_params()

weights = 0
biases = 0

for layer in model.layers:

    if isinstance(
        layer,
        (tf.keras.layers.Conv1D,
         tf.keras.layers.Dense)
    ):
        weights += int(np.prod(layer.kernel.shape))

        if layer.use_bias:
            biases += int(np.prod(layer.bias.shape))

fp32_bytes = params * 4

# Simplified estimate:
# INT8 weights and INT32 biases
quantized_bytes = weights + biases * 4

print("\n===== PARAMETER MEMORY =====")

print("Total parameters:", params)
print("Weights:", weights)
print("Biases:", biases)

print("FP32 parameter bytes:", fp32_bytes)

print(
    "Estimated quantized parameter bytes:",
    quantized_bytes
)

reduction = (
    1 - quantized_bytes / fp32_bytes
) * 100

print(
    f"Estimated reduction: {reduction:.2f}%"
)

# ==========================================
# 6. Test the model input and output shapes
# ==========================================

rng = np.random.default_rng(42)

dummy_input = rng.normal(
    size=(1, 128, 6)
).astype(np.float32)

prediction = model(
    dummy_input,
    training=False
).numpy()

print("\n===== FORWARD PROPAGATION =====")

print("Input shape:", dummy_input.shape)
print("Output shape:", prediction.shape)
print("Output probabilities:", prediction)
print("Probability sum:", prediction.sum())

print(
    "Note: The CNN is untrained. "
    "These predictions are not meaningful."
)

# ==========================================
# 7. Generate the educational visualization
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

output = ROOT / "media" / "cnn_fundamentals.png"

output.parent.mkdir(exist_ok=True)

fig, axes = plt.subplots(
    2, 2, figsize=(12, 8)
)

stages = [
    (signal, "Original signal", "#7659B5"),
    (convolution, "Convolution", "#D99749"),
    (relu, "ReLU activation", "#478DAD"),
    (pooling, "Max pooling", "#258F83")
]

for ax, (values, title, color) in zip(
    axes.flat, stages
):

    ax.bar(
        np.arange(len(values)),
        values,
        color=color
    )

    ax.set_title(title)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Value")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)

fig.suptitle(
    "1D CNN Fundamentals",
    fontsize=18,
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(output, dpi=200)

plt.close(fig)

print("\nFigure saved:", output)