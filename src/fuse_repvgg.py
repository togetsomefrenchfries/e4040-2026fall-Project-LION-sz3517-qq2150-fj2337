from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

INPUT_MODEL = Path("results/repvgg/best_model.keras")
OUTPUT_DIR = Path("results/repvgg_fusion")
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

fused_path = OUTPUT_DIR / "fused_model.keras"
fused_model.save(fused_path)
print(f"Fused model saved: {fused_path}")
