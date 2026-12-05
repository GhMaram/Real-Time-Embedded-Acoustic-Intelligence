from pathlib import Path
import time
import numpy as np
import matplotlib

# Avoid Tcl/Tk graphical backend errors
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# ==========================================
# 1. Project configuration
# ==========================================

SEED = 42

tf.keras.utils.set_random_seed(SEED)

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "dataset" / "raw"
MEDIA = ROOT / "media"
MODELS = ROOT / "models" / "educational"

MEDIA.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

matches = list(RAW.rglob("y_train.txt"))

if not matches:
    raise FileNotFoundError(
        "UCI HAR dataset not found in dataset/raw"
    )

DATASET = matches[0].parent.parent

ACTIVITIES = [
    "Walking",
    "Walking upstairs",
    "Walking downstairs",
    "Sitting",
    "Standing",
    "Lying down"
]

CHANNELS = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z"
]

# ==========================================
# 2. Load sensor signals and labels
# ==========================================

def load_dataset(split):

    folder = DATASET / split

    signals_folder = folder / "Inertial Signals"

    signals = []

    for channel in CHANNELS:

        file = (
            signals_folder /
            f"{channel}_{split}.txt"
        )

        data = np.loadtxt(
            file,
            dtype=np.float32
        )

        signals.append(data)

    X = np.stack(signals, axis=-1)

    y = np.loadtxt(
        folder / f"y_{split}.txt",
        dtype=np.int32
    ) - 1

    subjects = np.loadtxt(
        folder / f"subject_{split}.txt",
        dtype=np.int32
    )

    assert X.shape == (len(y), 128, 6)

    return X, y, subjects


X_all, y_all, subjects_all = load_dataset("train")

X_test, y_test, subjects_test = load_dataset("test")

print("===== ORIGINAL DATASET =====")
print("Training pool:", X_all.shape)
print("Test set:", X_test.shape)

# ==========================================
# 3. Create subject-based validation split
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_indices, val_indices = next(
    splitter.split(
        X_all,
        y_all,
        groups=subjects_all
    )
)

X_train = X_all[train_indices]
y_train = y_all[train_indices]

X_val = X_all[val_indices]
y_val = y_all[val_indices]

train_subjects = set(
    subjects_all[train_indices]
)

val_subjects = set(
    subjects_all[val_indices]
)

test_subjects = set(subjects_test)

# Verify that participants do not overlap
assert train_subjects.isdisjoint(val_subjects)
assert train_subjects.isdisjoint(test_subjects)
assert val_subjects.isdisjoint(test_subjects)

print("\n===== DATASET SPLIT =====")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Training subjects:", len(train_subjects))
print("Validation subjects:", len(val_subjects))
print("Test subjects:", len(test_subjects))

print("Subject overlap: None")

# The UCI signals are already preprocessed.
# No additional normalization in this exercise.

# ==========================================
# 4. Build the 1D CNN
# ==========================================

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
        6,
        activation="softmax"
    )

], name="Educational_Tiny_CNN")

print("\n===== MODEL ARCHITECTURE =====")

model.summary()

# ==========================================
# 5. Configure the training process
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)

# ==========================================
# 6. Train the model
# ==========================================

print("\n===== TRAINING =====")

start_time = time.perf_counter()

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=25,

    batch_size=32,

    callbacks=[early_stopping],

    verbose=1

)

training_time = (
    time.perf_counter() - start_time
)

best_epoch = (
    np.argmin(history.history["val_loss"]) + 1
)

print("\nTraining duration:",
      f"{training_time:.2f} seconds")

print("Completed epochs:",
      len(history.history["loss"]))

print("Best validation-loss epoch:",
      best_epoch)

# ==========================================
# 7. Independent test evaluation
# ==========================================

print("\n===== TEST EVALUATION =====")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

probabilities = model.predict(
    X_test,
    verbose=0
)

predictions = np.argmax(
    probabilities,
    axis=1
)

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(6)
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=np.arange(6),
        target_names=ACTIVITIES,
        zero_division=0
    )
)

print("Confusion matrix:")
print(cm)

# ==========================================
# 8. Parameter memory estimation
# ==========================================

params = model.count_params()

fp32_storage = params * 4

print("\n===== RESOURCE ESTIMATION =====")

print("Model parameters:", params)

print(
    "FP32 parameter storage:",
    fp32_storage,
    "bytes"
)

print(
    "FP32 input storage:",
    X_test[0].nbytes,
    "bytes"
)

# ==========================================
# 9. Save training curves
# ==========================================

epochs = np.arange(
    1, len(history.history["loss"]) + 1
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

axes[0].plot(
    epochs,
    history.history["accuracy"],
    label="Training",
    color="#7659B5"
)

axes[0].plot(
    epochs,
    history.history["val_accuracy"],
    label="Validation",
    color="#D99749"
)

axes[0].set_title("Model Accuracy")
axes[0].set_ylabel("Accuracy")

axes[1].plot(
    epochs,
    history.history["loss"],
    label="Training",
    color="#7659B5"
)

axes[1].plot(
    epochs,
    history.history["val_loss"],
    label="Validation",
    color="#D99749"
)

axes[1].set_title("Model Loss")
axes[1].set_ylabel("Loss")

for ax in axes:

    ax.axvline(
        best_epoch,
        linestyle="--",
        color="#258F83",
        label="Best epoch"
    )

    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.25)

fig.suptitle(
    "Educational TinyML CNN - Training Results",
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    MEDIA / "cnn_training_curves.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 10. Save confusion matrix
# ==========================================

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=ACTIVITIES,
    yticklabels=ACTIVITIES,
    ax=ax
)

ax.set_title(
    "CNN - Independent Test Confusion Matrix",
    fontweight="bold"
)

ax.set_xlabel("Predicted activity")
ax.set_ylabel("Actual activity")

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

fig.tight_layout()

fig.savefig(
    MEDIA / "cnn_confusion_matrix.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 11. Save the trained neural network
# ==========================================

model_path = MODELS / "educational_cnn.keras"

model.save(model_path)

print("\n===== SAVED MODEL =====")

print("Model path:", model_path)

print(
    "Keras file size:",
    model_path.stat().st_size,
    "bytes"
)

# ==========================================
# 12. Reload the model and perform inference
# ==========================================

loaded_model = tf.keras.models.load_model(
    model_path
)

sample = X_test[0:1]

original_output = model.predict(
    sample,
    verbose=0
)

loaded_output = loaded_model.predict(
    sample,
    verbose=0
)

np.testing.assert_allclose(
    original_output,
    loaded_output,
    rtol=1e-5,
    atol=1e-6
)

predicted_class = int(
    np.argmax(loaded_output[0])
)

actual_class = int(y_test[0])

print("\n===== RELOADED MODEL INFERENCE =====")

print(
    "Actual activity:",
    ACTIVITIES[actual_class]
)

print(
    "Predicted activity:",
    ACTIVITIES[predicted_class]
)

print("\nOutput probabilities:")

for name, probability in zip(
    ACTIVITIES,
    loaded_output[0]
):
    print(
        f"{name}: {probability * 100:.2f}%"
    )

print(
    "\nModel reload verification: PASSED"
)

print("\n===== EXPERIMENT COMPLETED =====")

print("Generated files:")
print(MEDIA / "cnn_training_curves.png")
print(MEDIA / "cnn_confusion_matrix.png")
print(model_path)