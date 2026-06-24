"""
SignBridge - ASL Model Training Script
Run: python train_model.py

Dataset: ASL Alphabet Dataset
Source: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
"""

import os, json, time, numpy as np
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR      = "dataset/asl_alphabet_train"
MODEL_OUT     = "models/asl_model.h5"
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS_FROZEN = 10     # Train head only
EPOCHS_FINE   = 10     # Unfreeze and fine-tune
LR_INITIAL    = 1e-3
LR_FINETUNE   = 1e-5
CLASSES       = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES   = len(CLASSES)
SEED          = 42

os.makedirs("models", exist_ok=True)

# ── Data Pipeline ─────────────────────────────────────────────────────────────
def make_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.15,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASSES
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.15,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASSES
    )

    # Augmentation for training
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.1),
        layers.RandomContrast(0.1),
    ])
    normalize = layers.Rescaling(1.0 / 255)

    train_ds = (
        train_ds
        .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        .map(lambda x, y: (normalize(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        val_ds
        .map(lambda x, y: (normalize(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds

# ── Build Model ───────────────────────────────────────────────────────────────
def build_model(trainable_base=False):
    base = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = trainable_base

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs)

# ── Train ──────────────────────────────────────────────────────────────────────
def train():
    print("\n[SignBridge] Starting training pipeline...\n")

    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] Dataset not found at '{DATA_DIR}'")
        print("Download from: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
        print("Then: unzip to dataset/asl_alphabet_train/")
        return

    train_ds, val_ds = make_datasets()
    print(f"[✓] Dataset loaded from {DATA_DIR}")

    # Phase 1: Train head only (frozen base)
    model = build_model(trainable_base=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_INITIAL),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    cb = [
        callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True, monitor="val_accuracy", verbose=1),
        callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
        callbacks.TensorBoard(log_dir="logs/phase1"),
    ]

    print(f"\n[Phase 1] Training head — {EPOCHS_FROZEN} epochs")
    hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FROZEN, callbacks=cb)

    # Phase 2: Fine-tune (unfreeze top layers of base)
    print("\n[Phase 2] Fine-tuning base model")
    model.layers[1].trainable = True
    for layer in model.layers[1].layers[:-30]:  # Freeze early layers
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_FINETUNE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    cb2 = [
        callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True, monitor="val_accuracy", verbose=1),
        callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.TensorBoard(log_dir="logs/phase2"),
    ]

    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=cb2)

    # Save class mapping
    with open("models/class_names.json", "w") as f:
        json.dump(CLASSES, f)

    # Evaluate
    print("\n[Evaluation]")
    loss, acc = model.evaluate(val_ds, verbose=1)
    print(f"  Final Accuracy : {acc*100:.2f}%")
    print(f"  Final Loss     : {loss:.4f}")
    print(f"\n[✓] Model saved to {MODEL_OUT}")

if __name__ == "__main__":
    train()
