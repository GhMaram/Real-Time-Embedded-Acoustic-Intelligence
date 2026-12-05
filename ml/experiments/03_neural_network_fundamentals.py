from pathlib import Path
import numpy as np
import matplotlib

# Avoid the previous Tcl/Tk problem
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==========================================
# 1. Educational training dataset
# ==========================================

# Two binary inputs
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

# Expected outputs: AND logic
y = np.array([
    [0],
    [0],
    [0],
    [1]
], dtype=np.float32)

# ==========================================
# 2. Initialize model parameters
# ==========================================

rng = np.random.default_rng(42)

weights = rng.normal(
    0, 0.1, size=(2, 1)
).astype(np.float32)

bias = np.zeros(1, dtype=np.float32)

learning_rate = 0.1
epochs = 5000

loss_history = []

# ==========================================
# 3. Activation function
# ==========================================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ==========================================
# 4. Train the neuron
# ==========================================

print("===== INITIAL PARAMETERS =====")
print("Weights:", weights.flatten())
print("Bias:", bias)

for epoch in range(epochs):

    # Forward propagation
    z = X @ weights + bias
    predictions = sigmoid(z)

    # Binary cross-entropy loss
    eps = 1e-7

    p = np.clip(predictions, eps, 1 - eps)

    loss = -np.mean(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
    )

    loss_history.append(float(loss))

    # Calculate gradients
    error = predictions - y

    dw = X.T @ error / len(X)
    db = np.mean(error, axis=0)

    # Update parameters
    weights -= learning_rate * dw
    bias -= learning_rate * db

    if epoch % 500 == 0:
        print(
            f"Epoch {epoch:4d} | "
            f"Loss: {loss:.6f}"
        )

# ==========================================
# 5. Evaluate the trained neuron
# ==========================================

print("\n===== TRAINED PARAMETERS =====")
print("Weights:", weights.flatten())
print("Bias:", bias)

probabilities = sigmoid(X @ weights + bias)

classes = (
    probabilities >= 0.5
).astype(np.int32)

print("\n===== PREDICTIONS =====")

for inputs, probability, predicted, target in zip(
    X, probabilities, classes, y
):
    print(
        f"Input: {inputs.astype(int)} | "
        f"Probability: {probability[0]:.4f} | "
        f"Prediction: {predicted[0]} | "
        f"Expected: {int(target[0])}"
    )

accuracy = np.mean(classes == y) * 100

print(f"\nTraining accuracy: {accuracy:.2f}%")

# ==========================================
# 6. Calculate parameter memory
# ==========================================

parameter_count = weights.size + bias.size

print("\n===== MEMORY ANALYSIS =====")
print("Parameters:", parameter_count)
print("FP32 bytes:", parameter_count * 4)
print("Theoretical INT8 bytes:", parameter_count)

# ==========================================
# 7. Save the learning curve
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

output = ROOT / "media" / "neuron_training.png"

output.parent.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    loss_history,
    color="#7659B5",
    linewidth=2
)

ax.set_title("Artificial Neuron - Learning Curve")
ax.set_xlabel("Epoch")
ax.set_ylabel("Binary Cross-Entropy Loss")

ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(output, dpi=200)

plt.close(fig)

print("\nFigure saved:", output)