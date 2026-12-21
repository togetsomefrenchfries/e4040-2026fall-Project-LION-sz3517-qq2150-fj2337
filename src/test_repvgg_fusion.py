# Date (first repository commit): 2026-12-20T19:18:16-05:00 | JinFangZhuo | 2fd94de
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Numerical equivalence tests for individual blocks before and after fusion.
# Team LION | Original project share: 33.3%. Planned follow-up (see README):
# W2 (2026-12-28 to 2027-01-03): QQ3 Qing Qin.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)


def build_test_block(input_channels, output_channels, stride):
    """Build a RepVGG-style block using symmetric padding."""
    inputs = keras.Input(shape=(32, 32, input_channels))

    # 3x3 branch: explicitly pad one pixel on each side.
    x3 = layers.ZeroPadding2D(padding=1)(inputs)
    x3 = layers.Conv2D(
        output_channels,
        kernel_size=3,
        strides=stride,
        padding="valid",
        use_bias=False,
        name="conv3",
    )(x3)
    x3 = layers.BatchNormalization(name="bn3")(x3)

    # 1x1 branch.
    x1 = layers.Conv2D(
        output_channels,
        kernel_size=1,
        strides=stride,
        padding="valid",
        use_bias=False,
        name="conv1",
    )(inputs)
    x1 = layers.BatchNormalization(name="bn1")(x1)

    branches = [x3, x1]

    # Identity branch exists only when shapes match.
    has_identity = stride == 1 and input_channels == output_channels
    if has_identity:
        identity = layers.BatchNormalization(name="bn_identity")(inputs)
        branches.append(identity)

    outputs = layers.Add()(branches)
    outputs = layers.ReLU()(outputs)

    return keras.Model(inputs, outputs), has_identity


def set_test_bn_statistics(model):
    """Use nontrivial BN values to test the folding calculation."""
    rng = np.random.default_rng(SEED)

    for layer in model.layers:
        if isinstance(layer, layers.BatchNormalization):
            gamma, beta, moving_mean, moving_var = layer.get_weights()
            size = gamma.shape

            gamma = rng.uniform(0.5, 1.5, size).astype(np.float32)
            beta = rng.uniform(-0.3, 0.3, size).astype(np.float32)
            moving_mean = rng.uniform(-0.5, 0.5, size).astype(np.float32)
            moving_var = rng.uniform(0.5, 1.5, size).astype(np.float32)

            layer.set_weights([gamma, beta, moving_mean, moving_var])


def fold_conv_bn(kernel, bn):
    """Fold batch normalization into a convolution kernel and bias."""
    gamma, beta, moving_mean, moving_var = bn.get_weights()

    scale = gamma / np.sqrt(moving_var + bn.epsilon)
    fused_kernel = kernel * scale.reshape(1, 1, 1, -1)
    fused_bias = beta - moving_mean * scale

    return fused_kernel, fused_bias


def fuse_block(model, input_channels, output_channels, has_identity):
    # Fold 3x3 convolution and BN.
    kernel3 = model.get_layer("conv3").get_weights()[0]
    kernel3, bias3 = fold_conv_bn(kernel3, model.get_layer("bn3"))

    # Fold 1x1 convolution and BN, then place it in the center of 3x3.
    kernel1 = model.get_layer("conv1").get_weights()[0]
    kernel1, bias1 = fold_conv_bn(kernel1, model.get_layer("bn1"))

    kernel1_padded = np.zeros_like(kernel3)
    kernel1_padded[1:2, 1:2, :, :] = kernel1

    fused_kernel = kernel3 + kernel1_padded
    fused_bias = bias3 + bias1

    if has_identity:
        # Create a 3x3 identity convolution kernel.
        identity_kernel = np.zeros(
            (3, 3, input_channels, output_channels),
            dtype=np.float32,
        )
        for channel in range(input_channels):
            identity_kernel[1, 1, channel, channel] = 1.0

        identity_kernel, identity_bias = fold_conv_bn(
            identity_kernel,
            model.get_layer("bn_identity"),
        )

        fused_kernel += identity_kernel
        fused_bias += identity_bias

    return fused_kernel, fused_bias


def run_test(input_channels, output_channels, stride):
    model, has_identity = build_test_block(
        input_channels,
        output_channels,
        stride,
    )
    set_test_bn_statistics(model)

    fused_kernel, fused_bias = fuse_block(
        model,
        input_channels,
        output_channels,
        has_identity,
    )

    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((4, 32, 32, input_channels)).astype(np.float32)

    # The original block runs in inference mode.
    original_output = model(x, training=False)

    # The fused block uses the same symmetric padding.
    x_padded = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]])
    fused_output = tf.nn.conv2d(
        x_padded,
        filters=fused_kernel,
        strides=[1, stride, stride, 1],
        padding="VALID",
    )
    fused_output = tf.nn.bias_add(fused_output, fused_bias)
    fused_output = tf.nn.relu(fused_output)

    max_error = float(
        tf.reduce_max(tf.abs(original_output - fused_output)).numpy()
    )

    passed = np.allclose(
        original_output.numpy(),
        fused_output.numpy(),
        rtol=1e-4,
        atol=1e-4,
    )

    print(
        f"Input channels: {input_channels:2d} | "
        f"Output channels: {output_channels:2d} | "
        f"Stride: {stride} | "
        f"Identity: {has_identity} | "
        f"Max error: {max_error:.8f} | "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed


print("\nTesting RepVGG block fusion...\n")

results = [
    run_test(input_channels=16, output_channels=16, stride=1),
    run_test(input_channels=16, output_channels=32, stride=2),
    run_test(input_channels=16, output_channels=32, stride=1),
]

if all(results):
    print("\nAll fusion tests passed.")
else:
    raise RuntimeError("A fusion test failed. Check the output above.")
