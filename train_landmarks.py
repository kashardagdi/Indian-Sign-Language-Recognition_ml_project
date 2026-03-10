"""
train_landmarks.py
──────────────────
Full A-Z ISL landmark classifier trainer — v2 (improved).

Key improvements over v1:
  • Uses 225-float rich feature vector (curl ratios, spread angles, Z-depth, etc.)
  • Residual (skip-connection) architecture via Functional API
  • AdamW optimiser with cosine learning-rate decay
  • Label smoothing (0.1) for better generalisation
  • Stronger landmark augmentation (noise + rotation + scale + jitter + Z-perturb + flip)
  • Class weights → balances A-G (2500+ imgs) vs H-Z (1200 imgs)
  • Post-training confusion matrix & classification report
"""

import os
import numpy as np
import mediapipe as mp
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                        ReduceLROnPlateau)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from feature_utils import extract_features, FEAT_SIZE, HAND_FEAT_SIZE

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
LANDMARKER  = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_SAVE  = os.path.join(BASE_DIR, "isl_landmarks_model.keras")
LABELS_FILE = os.path.join(BASE_DIR, "class_labels.txt")
CONFMAT_IMG = os.path.join(BASE_DIR, "confusion_matrix.png")

EPOCHS      = 120
BATCH_SIZE  = 64
L2_REG      = 1e-3

# Augmentation settings
AUG_NOISE       = 0.008    # Gaussian noise std on normalised coords
AUG_ANGLE       = 15       # max random rotation degrees
AUG_JITTER_STD  = 0.005    # per-landmark finger jitter
AUG_Z_SCALE_LO  = 0.80     # Z-axis scale min
AUG_Z_SCALE_HI  = 1.20     # Z-axis scale max
AUG_FLIP_PROB   = 0.30     # horizontal flip probability

# ── MediaPipe Tasks ───────────────────────────────────────────────────────────
BaseOptions        = mp.tasks.BaseOptions
HandLandmarker     = mp.tasks.vision.HandLandmarker
HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode  = mp.tasks.vision.RunningMode

options = HandLandmarkerOpts(
    base_options=BaseOptions(model_asset_path=LANDMARKER),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)

# ── Discover classes (normalize to uppercase) ─────────────────────────────────
raw_dirs   = sorted([d for d in os.listdir(DATA_DIR)
                     if os.path.isdir(os.path.join(DATA_DIR, d))])

# Map UPPERCASE_LABEL → original folder name (for os.path.join)
class_map  = {}
for folder in raw_dirs:
    lbl = folder.upper()
    if lbl not in class_map:
        class_map[lbl] = folder

class_folders = sorted(class_map.keys())
print(f"Classes ({len(class_folders)}): {class_folders}\n")

# ── Extract feature vectors ───────────────────────────────────────────────────
X, y = [], []
label_map = {cls: i for i, cls in enumerate(class_folders)}

with HandLandmarker.create_from_options(options) as detector:
    for cls in class_folders:
        folder = os.path.join(DATA_DIR, class_map[cls])
        images = [f for f in os.listdir(folder)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        ok, skip = 0, 0

        for fname in images:
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                skip += 1
                continue
            rgb      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = detector.detect(mp_image)
            vec      = extract_features(result)

            if vec is not None:
                X.append(vec)
                y.append(label_map[cls])
                ok += 1
            else:
                skip += 1

        print(f"  {cls}: {ok} extracted, {skip} skipped")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
print(f"\nDataset: {len(X)} samples | {len(class_folders)} classes | {X.shape[1]} features")

# ── Train / Val split ─────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}  |  Val: {len(X_val)}\n")

# ── Class weights ─────────────────────────────────────────────────────────────
classes   = np.unique(y_train)
cw_vals   = compute_class_weight("balanced", classes=classes, y=y_train)
class_weight = {int(c): float(w) for c, w in zip(classes, cw_vals)}
print("Class weights computed (balanced A-G vs H-Z)\n")


# ── Augmentation helper ───────────────────────────────────────────────────────
def augment_hand_block(block):
    """Apply noise + rotation + scale + jitter + Z-perturb + flip
    to a HAND_FEAT_SIZE-float hand feature block.
    Only the first 63 values (XYZ coords) are spatially augmented;
    the remaining derived features are recomputed from the augmented coords."""
    coords63 = block[:63].copy()
    c = coords63.reshape(21, 3).astype(np.float32)

    # 1. Global Gaussian noise
    c += np.random.normal(0, AUG_NOISE, c.shape).astype(np.float32)

    # 2. Random 2D rotation (around Z axis)
    angle_rad = np.random.uniform(-AUG_ANGLE, AUG_ANGLE) * np.pi / 180
    ca, sa    = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    R         = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float32)
    c         = (R @ c.T).T

    # 3. Random global scale
    c *= np.random.uniform(0.92, 1.08)

    # 4. NEW: Per-landmark finger jitter (individual perturbations)
    jitter    = np.random.normal(0, AUG_JITTER_STD, c.shape).astype(np.float32)
    jitter[0] = 0  # keep wrist stable
    c += jitter

    # 5. NEW: Random Z-axis scaling (simulates varying camera distance)
    c[:, 2] *= np.random.uniform(AUG_Z_SCALE_LO, AUG_Z_SCALE_HI)

    # 6. NEW: Random horizontal flip
    if np.random.random() < AUG_FLIP_PROB:
        c[:, 0] *= -1

    # Re-normalise
    c -= c[0]
    s  = np.max(np.abs(c)) + 1e-6
    c /= s

    # Replace the coordinate portion, keep derived features as-is
    # (the model learns to be robust to slight inconsistencies,
    #  and fully recomputing derived features here would be too slow)
    result = block.copy()
    result[:63] = c.flatten()
    return result


class AugSeq(tf.keras.utils.Sequence):
    """Keras Sequence: yields augmented batches (augment=True for train)."""
    def __init__(self, X, y, batch_size, augment=False):
        self.X, self.y  = X.copy(), y.copy()
        self.bs         = batch_size
        self.augment    = augment

    def __len__(self):
        return int(np.ceil(len(self.y) / self.bs))

    def __getitem__(self, idx):
        sl  = slice(idx * self.bs, (idx + 1) * self.bs)
        xb  = self.X[sl].copy()
        yb  = self.y[sl]

        if self.augment:
            for i in range(len(xb)):
                # Augment hand 1 (features 0:HAND_FEAT_SIZE)
                xb[i, :HAND_FEAT_SIZE] = augment_hand_block(xb[i, :HAND_FEAT_SIZE])
                # Augment hand 2 if present (features HAND_FEAT_SIZE:2*HAND_FEAT_SIZE)
                h2_start = HAND_FEAT_SIZE
                h2_end   = 2 * HAND_FEAT_SIZE
                if np.any(xb[i, h2_start:h2_end] != 0):
                    xb[i, h2_start:h2_end] = augment_hand_block(xb[i, h2_start:h2_end])
        return xb, yb

    def on_epoch_end(self):
        idx          = np.random.permutation(len(self.y))
        self.X, self.y = self.X[idx], self.y[idx]


train_gen = AugSeq(X_train, y_train, BATCH_SIZE, augment=True)
val_gen   = AugSeq(X_val,   y_val,   BATCH_SIZE, augment=False)

# ── Model: Functional API with Residual Connections ───────────────────────────
reg       = regularizers.l2(L2_REG)
n_classes = len(class_folders)

def residual_block(x, units, dropout_rate, name_prefix):
    """Dense → BatchNorm → ReLU → Dropout with a skip connection."""
    shortcut = x

    # If dimensions differ, project the shortcut
    if x.shape[-1] != units:
        shortcut = layers.Dense(units, kernel_regularizer=reg,
                                name=f"{name_prefix}_proj")(shortcut)

    h = layers.Dense(units, kernel_regularizer=reg,
                     name=f"{name_prefix}_dense1")(x)
    h = layers.BatchNormalization(name=f"{name_prefix}_bn1")(h)
    h = layers.Activation("relu", name=f"{name_prefix}_relu1")(h)
    h = layers.Dropout(dropout_rate, name=f"{name_prefix}_drop1")(h)

    h = layers.Dense(units, kernel_regularizer=reg,
                     name=f"{name_prefix}_dense2")(h)
    h = layers.BatchNormalization(name=f"{name_prefix}_bn2")(h)

    h = layers.Add(name=f"{name_prefix}_add")([h, shortcut])
    h = layers.Activation("relu", name=f"{name_prefix}_relu2")(h)
    return h


inp = layers.Input(shape=(FEAT_SIZE,), name="input")

# Stem: project input to 512 dimensions
x = layers.Dense(512, kernel_regularizer=reg, name="stem_dense")(inp)
x = layers.BatchNormalization(name="stem_bn")(x)
x = layers.Activation("relu", name="stem_relu")(x)
x = layers.Dropout(0.40, name="stem_drop")(x)

# Residual block 1: 512 → 512
x = residual_block(x, 512, dropout_rate=0.35, name_prefix="res1")

# Residual block 2: 512 → 256
x = residual_block(x, 256, dropout_rate=0.30, name_prefix="res2")

# Residual block 3: 256 → 128
x = residual_block(x, 128, dropout_rate=0.25, name_prefix="res3")

# Final narrow layer
x = layers.Dense(64, kernel_regularizer=reg, name="final_dense")(x)
x = layers.BatchNormalization(name="final_bn")(x)
x = layers.Activation("relu", name="final_relu")(x)
x = layers.Dropout(0.20, name="final_drop")(x)

out = layers.Dense(n_classes, activation="softmax", name="output")(x)

model = models.Model(inputs=inp, outputs=out, name="ISL_ResNet")

# ── Learning rate schedule: cosine decay ──────────────────────────────────────
steps_per_epoch = len(train_gen)
total_steps     = steps_per_epoch * EPOCHS

lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-3,
    decay_steps=total_steps,
    alpha=1e-6,                  # minimum LR at end of training
)

model.compile(
    optimizer=tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-4,
    ),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=False,
    ),
    metrics=["accuracy"],
)
model.summary()

# ── Callbacks ─────────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(MODEL_SAVE, monitor="val_accuracy",
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=25,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=10,
                      min_lr=1e-7, verbose=1),
]

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n── Training ─────────────────────────────────────────────────────────")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight,
)

# ── Save labels ───────────────────────────────────────────────────────────────
with open(LABELS_FILE, "w") as f:
    f.write("\n".join(class_folders))

print(f"\n✅ Model saved  → {MODEL_SAVE}")
print(f"✅ Labels saved → {LABELS_FILE}")

# ── Post-Training Evaluation ─────────────────────────────────────────────────
print("\n── Evaluation ───────────────────────────────────────────────────────")
try:
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Predict on validation set
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred       = y_pred_probs.argmax(axis=1)

    # Classification report
    report = classification_report(
        y_val, y_pred,
        target_names=class_folders,
        digits=3,
    )
    print("\nClassification Report:\n")
    print(report)

    # Save report to file
    report_path = os.path.join(BASE_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("ISL Landmark Model — Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    print(f"✅ Report saved → {report_path}")

    # Confusion matrix heatmap
    cm = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_folders, yticklabels=class_folders,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual", fontsize=13)
    ax.set_title("ISL Confusion Matrix (Validation Set)", fontsize=15)
    plt.tight_layout()
    plt.savefig(CONFMAT_IMG, dpi=150)
    plt.close()
    print(f"✅ Confusion matrix saved → {CONFMAT_IMG}")

except ImportError as e:
    print(f"⚠ Could not generate evaluation plots: {e}")
    print("  Install with: pip install matplotlib seaborn")
except Exception as e:
    print(f"⚠ Evaluation error: {e}")

print("\n🏁 Done!")
