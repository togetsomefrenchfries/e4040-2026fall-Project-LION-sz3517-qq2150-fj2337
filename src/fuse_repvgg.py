# Date (first repository commit): 2026-12-20T19:18:16-05:00 | JinFangZhuo | 2fd94de
# Team LION | Qing Qin <qq2150@columbia.edu> | 33.33% of total project hours
# Contribution: Convolution and batch-normalization folding, branch fusion and model export.
# Team log W1 (11/23-11/29) | QQ2 Qing Qin | Conv-BN folding and branch fusion.
# Team log W2 (11/30-12/6) | QQ3 Qing Qin | fusion entry point.
# Team log W2 (11/30-12/6) | QQ5 Qing Qin | RepVGG experiments and fusion checks.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

INPUT_MODEL = Path("results/repvgg/best_model.keras")
OUTPUT_DIR = Path("results/repvgg_fusion")
SPLIT_FILE = Path("data/cifar10_split.npz")
BATCH_SIZE = 128
CHANNELS = [32, 64, 128, 256]


def fold_conv_bn(kernel, bn):
    """Fold batch normalization into convolution kernel and bias."""
    gamma, beta, moving_mean, moving_var = bn.get_weights()

    scale = gamma / np.sqrt(moving_var + bn.epsilon)
    fused_kernel = kernel * scale.reshape(1, 1, 1, -1)
    fused_bias = beta - moving_mean * scale

    return fused_kernel, fused_bias


def fuse_block(source_model, block_name, input_channels, output_channels):
    """Fuse one RepVGG block into a single 3x3 convolution."""
    conv3 = source_model.get_layer(f"{block_name}_conv3")
    bn3 = source_model.get_layer(f"{block_name}_bn3")

    kernel3, bias3 = fold_conv_bn(conv3.get_weights()[0], bn3)

    conv1 = source_model.get_layer(f"{block_name}_conv1")
    bn1 = source_model.get_layer(f"{block_name}_bn1")

    kernel1, bias1 = fold_conv_bn(conv1.get_weights()[0], bn1)

    # Put the 1x1 kernel in the center of a 3x3 kernel.
    kernel1_padded = np.zeros_like(kernel3)
    kernel1_padded[1:2, 1:2, :, :] = kernel1

    fused_kernel = kernel3 + kernel1_padded
    fused_bias = bias3 + bias1

    # Add the identity branch only if it exists.
    try:
        bn_identity = source_model.get_layer(f"{block_name}_bn_identity")
    except ValueError:
        bn_identity = None

    if bn_identity is not None:
        identity_kernel = np.zeros(
            (3, 3, input_channels, output_channels),
            dtype=np.float32,
        )

        for channel in range(input_channels):
            identity_kernel[1, 1, channel, channel] = 1.0

        identity_kernel, identity_bias = fold_conv_bn(
            identity_kernel,
            bn_identity,
        )

        fused_kernel += identity_kernel
        fused_bias += identity_bias

    return fused_kernel, fused_bias


def build_fused_model(source_model):
    inputs = keras.Input(shape=(32, 32, 3), name="image")
    x = inputs
    input_channels = 3

    for stage, output_channels in enumerate(CHANNELS):
        for block in range(2):
            stride = 2 if stage > 0 and block == 0 else 1
            block_name = f"stage{stage + 1}_block{block + 1}"

            x = layers.ZeroPadding2D(
                padding=1,
                name=f"{block_name}_fused_pad",
            )(x)

            x = layers.Conv2D(
                filters=output_channels,
                kernel_size=3,
                strides=stride,
                padding="valid",
                use_bias=True,
                name=f"{block_name}_fused_conv",
            )(x)

            x = layers.ReLU(name=f"{block_name}_fused_relu")(x)
            input_channels = output_channels

    x = layers.GlobalAveragePooling2D(name="fused_global_pool")(x)
    logits = layers.Dense(10, name="fused_logits")(x)
    probabilities = layers.Softmax(name="fused_softmax")(logits)

    fused_model = keras.Model(
        inputs,
        probabilities,
        name="repvgg_fused",
    )

    # Copy the calculated fused weights into each block.
    input_channels = 3

    for stage, output_channels in enumerate(CHANNELS):
        for block in range(2):
            block_name = f"stage{stage + 1}_block{block + 1}"

            kernel, bias = fuse_block(
                source_model,
                block_name,
                input_channels,
                output_channels,
            )

            fused_model.get_layer(
                f"{block_name}_fused_conv"
            ).set_weights([kernel, bias])

            input_channels = output_channels

    # Copy the original classifier's kernel and bias.
    classifier_weights = source_model.get_layer("classifier").get_weights()
    fused_model.get_layer("fused_logits").set_weights(classifier_weights)

    return fused_model


if not INPUT_MODEL.exists():
    raise FileNotFoundError(f"Model not found: {INPUT_MODEL}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading trained RepVGG...")
source_model = keras.models.load_model(INPUT_MODEL, compile=False)

print("Fusing the full model...")
fused_model = build_fused_model(source_model)

# Get classifier inputs so we can compare actual pre-softmax logits.
source_classifier = source_model.get_layer("classifier")
source_features_model = keras.Model(
    source_model.input,
    source_classifier.input,
)
fused_logits_model = keras.Model(
    fused_model.input,
    fused_model.get_layer("fused_logits").output,
)

classifier_kernel, classifier_bias = source_classifier.get_weights()

# Load the validation split and training-set normalization statistics.
(x_all, y_all), _ = keras.datasets.cifar10.load_data()
split = np.load(SPLIT_FILE)

val_indices = split["val_indices"]
mean = split["mean"].astype(np.float32)
std = split["std"].astype(np.float32)

max_logit_error = 0.0
max_probability_error = 0.0
matching_predictions = 0
original_correct = 0
fused_correct = 0
total = 0

print(f"Comparing models on {len(val_indices)} validation images...")

for start in range(0, len(val_indices), BATCH_SIZE):
    indices = val_indices[start:start + BATCH_SIZE]

    x = x_all[indices].astype(np.float32) / 255.0
    x = (x - mean) / std
    y = y_all[indices].reshape(-1)

    features = source_features_model(x, training=False)
    original_logits = (
        tf.linalg.matmul(features, classifier_kernel) + classifier_bias
    ).numpy()

    original_probabilities = source_model(x, training=False).numpy()

    fused_logits = fused_logits_model(x, training=False).numpy()
    fused_probabilities = fused_model(x, training=False).numpy()

    max_logit_error = max(
        max_logit_error,
        float(np.max(np.abs(original_logits - fused_logits))),
    )
    max_probability_error = max(
        max_probability_error,
        float(np.max(np.abs(original_probabilities - fused_probabilities))),
    )

    original_predictions = np.argmax(original_probabilities, axis=1)
    fused_predictions = np.argmax(fused_probabilities, axis=1)

    matching_predictions += int(
        np.sum(original_predictions == fused_predictions)
    )
    original_correct += int(np.sum(original_predictions == y))
    fused_correct += int(np.sum(fused_predictions == y))
    total += len(indices)

agreement = matching_predictions / total
original_accuracy = original_correct / total
fused_accuracy = fused_correct / total

# Save the fused model for later testing and benchmarking.
fused_path = OUTPUT_DIR / "fused_model.keras"
fused_model.save(fused_path)

results = {
    "dataset": "validation",
    "number_of_images": total,
    "max_absolute_logit_error": max_logit_error,
    "max_absolute_probability_error": max_probability_error,
    "matching_predictions": matching_predictions,
    "prediction_agreement": agreement,
    "original_accuracy": original_accuracy,
    "fused_accuracy": fused_accuracy,
}

with open(OUTPUT_DIR / "validation_equivalence.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nFull-model fusion check completed.")
print(f"Images checked: {total}")
print(f"Maximum absolute logit error: {max_logit_error:.8f}")
print(f"Maximum probability error: {max_probability_error:.8f}")
print(f"Prediction agreement: {matching_predictions}/{total} = {agreement:.4%}")
print(f"Original validation accuracy: {original_accuracy:.4%}")
print(f"Fused validation accuracy: {fused_accuracy:.4%}")
print(f"Fused model saved: {fused_path}")

if max_logit_error > 1e-3 or agreement < 1.0:
    print("\nPlease inspect these results before benchmarking.")
else:
    print("\nThe two models agree within the chosen check threshold.")
