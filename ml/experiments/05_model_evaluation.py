from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. Generate an educational dataset
# ==========================================

X, y = make_moons(
    n_samples=1200,
    noise=0.30,
    random_state=42
)

print("===== DATASET =====")
print("Input shape:", X.shape)
print("Labels shape:", y.shape)

# ==========================================
# 2. Split the dataset: 60 / 20 / 20
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n===== DATASET SPLIT =====")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ==========================================
# 3. Compare different model complexities
# ==========================================

depths = range(1, 21)

train_scores = []
val_scores = []

models = []

print("\n===== MODEL COMPARISON =====")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_acc = accuracy_score(
        y_train, train_pred
    )

    val_acc = accuracy_score(
        y_val, val_pred
    )

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    models.append(model)

    print(
        f"Depth {depth:2d} | "
        f"Training: {train_acc:.4f} | "
        f"Validation: {val_acc:.4f}"
    )

# ==========================================
# 4. Select the best model
# ==========================================

best_index = np.argmax(val_scores)

best_model = models[best_index]
best_depth = list(depths)[best_index]

print("\n===== MODEL SELECTION =====")

print("Best depth:", best_depth)

print(
    "Best validation accuracy:",
    f"{val_scores[best_index] * 100:.2f}%"
)

# ==========================================
# 5. Final independent test evaluation
# ==========================================

predictions = best_model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

precision = precision_score(
    y_test, predictions,
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    zero_division=0
)

cm = confusion_matrix(
    y_test, predictions,
    labels=[0, 1]
)

print("\n===== FINAL TEST RESULTS =====")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Class 0", "Class 1"],
        zero_division=0
    )
)

# ==========================================
# 6. Prepare output directory
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MEDIA = ROOT / "media"
MEDIA.mkdir(exist_ok=True)

# ==========================================
# 7. Plot model complexity vs accuracy
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    list(depths),
    train_scores,
    marker="o",
    color="#7659B5",
    label="Training accuracy"
)

ax.plot(
    list(depths),
    val_scores,
    marker="s",
    color="#D99749",
    label="Validation accuracy"
)

ax.axvline(
    best_depth,
    color="#258F83",
    linestyle="--",
    label=f"Selected depth: {best_depth}"
)

ax.set_title(
    "Model Complexity and Generalization",
    fontweight="bold"
)

ax.set_xlabel("Decision Tree Depth")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1.05)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    MEDIA / "model_complexity.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 8. Plot confusion matrix
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    cbar=False,
    xticklabels=["Class 0", "Class 1"],
    yticklabels=["Class 0", "Class 1"],
    ax=ax
)

ax.set_title("Test Confusion Matrix")
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")

fig.tight_layout()

fig.savefig(
    MEDIA / "confusion_matrix.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 9. Visualize the dataset
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

for label, color in [
    (0, "#7659B5"),
    (1, "#258F83")
]:

    ax.scatter(
        X[y == label, 0],
        X[y == label, 1],
        color=color,
        alpha=0.6,
        s=15,
        label=f"Class {label}"
    )

ax.set_title("Educational Classification Dataset")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    MEDIA / "classification_dataset.png",
    dpi=200
)

plt.close(fig)

print("\n===== EXPERIMENT COMPLETED =====")
print("Generated figures:")
print(MEDIA / "model_complexity.png")
print(MEDIA / "confusion_matrix.png")
print(MEDIA / "classification_dataset.png")