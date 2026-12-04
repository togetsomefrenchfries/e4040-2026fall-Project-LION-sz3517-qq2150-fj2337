import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# Experiment settings
# -----------------------------
SEED = 42
BATCH_SIZE = 64
EPOCHS = 50
INITIAL_LR = 0.01
MOMENTUM = 0.9
CHANNELS = [32, 64, 128, 256]

keras.utils.set_random_seed(SEED)

output_dir = Path("results/baseline_symmetric")
output_dir.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load data and saved split
# -----------------------------
(x_all, y_all), _ = keras.datasets.cifar10.load_data()
split = np.load("data/cifar10_split.npz")

train_indices = split["train_indices"]
val_indices = split["val_indices"]

mean = tf.constant(split["mean"], dtype=tf.float32)
std = tf.constant(split["std"], dtype=tf.float32)

x_train = x_all[train_indices]
y_train = y_all[train_indices].reshape(-1)

x_val = x_all[val_indices]
y_val = y_all[val_indices].reshape(-1)

# -----------------------------
# Data preprocessing
# -----------------------------
def prepare_train(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - mean) / std

    # Random crop after padding, and random horizontal flip.
    image = tf.pad(image, [[4, 4], [4, 4], [0, 0]])
    image = tf.image.random_crop(image, size=[32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    return image, label

def prepare_val(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - mean) / std
    return image, label

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_ds = train_ds.shuffle(len(x_train), seed=SEED, reshuffle_each_iteration=True)
train_ds = train_ds.map(prepare_train, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
val_ds = val_ds.map(prepare_val, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# -----------------------------
# Baseline model
# -----------------------------
def build_baseline():
    inputs = keras.Input(shape=(32, 32, 3))
    x = inputs

    for stage, channels in enumerate(CHANNELS):
        for block in range(2):
            stride = 2 if stage > 0 and block == 0 else 1

            x = layers.ZeroPadding2D(padding=1)(x)
            x = layers.Conv2D(
                filters=channels,
                kernel_size=3,
                strides=stride,
                padding="valid",
                use_bias=False,
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)

    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="baseline")

model = build_baseline()
model.summary()

steps_per_epoch = math.ceil(len(x_train) / BATCH_SIZE)

learning_rate = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=INITIAL_LR,
    decay_steps=steps_per_epoch * EPOCHS,
)

model.compile(
    optimizer=keras.optimizers.SGD(
        learning_rate=learning_rate,
        momentum=MOMENTUM,
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=str(output_dir / "best_model.keras"),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.CSVLogger(
        filename=str(output_dir / "training_log.csv"),
    ),
]

print("\nStarting baseline training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)
best_val_accuracy = float(max(history.history["val_accuracy"]))

print("\nTraining completed.")
print(f"Best epoch: {best_epoch}")
print(f"Best validation accuracy: {best_val_accuracy:.4f}")
