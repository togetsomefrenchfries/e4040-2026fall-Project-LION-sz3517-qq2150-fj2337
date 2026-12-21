# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""RepVGG, Secs. 3.2-3.4. All graphs use only serializable Keras layers."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Tables 2 and 3. Width multipliers a and b apply to stages 1-4 and 5.
WIDTHS = {
    "A0": (0.75, 2.5),
    "A1": (1, 2.5),
    "A2": (1.5, 2.75),
    "B0": (1, 2.5),
    "B1": (2, 4),
    "B2": (2.5, 5),
    "B3": (3, 5),
}
DEPTHS = {"A": (1, 2, 4, 14, 1), "B": (1, 4, 6, 16, 1)}
# Table 6. The 3x3 branch is always active.
BRANCHES = {
    "plain": (False, False),
    "no_identity": (True, False),
    "no_1x1": (False, True),
    "full": (True, True),
}


def layout(variant="B0", small_input=False):
    """Yield (name, channels, stride, groups) in execution order."""
    key, sep, suffix = variant.upper().partition("G")
    if key not in WIDTHS or (sep and suffix not in ("2", "4")):
        raise ValueError("Use A0-A2 or B0-B3, optionally followed by g2 or g4")
    groups = int(suffix) if sep else 1
    a, b = WIDTHS[key]
    widths = (min(64, int(64 * a)), int(64 * a), int(128 * a), int(256 * a), int(512 * b))
    index = 0
    for stage, (count, width) in enumerate(zip(DEPTHS[key[0]], widths), 1):
        for block in range(1, count + 1):
            index += 1
            downsample = block == 1 and (stage != 1 or not small_input)
            # Sec. 3.4 numbers blocks from one. The stem is always dense.
            g = groups if index >= 3 and index % 2 == 1 else 1
            yield f"s{stage}_b{block}", width, 2 if downsample else 1, g


def _block(x, name, channels, stride, groups, branches, deploy):
    pointwise, identity = BRANCHES[branches]

    def conv(z, size):
        # Uniform bounds +/- 1/sqrt(fan_in) keep the initial parallel paths
        # smaller than an independent He initialization on each branch.
        init = keras.initializers.VarianceScaling(
            scale=1 / 3, mode="fan_in", distribution="uniform"
        )
        return layers.Conv2D(
            channels,
            size,
            strides=stride,
            padding="valid",
            groups=groups,
            use_bias=deploy,
            kernel_initializer=init,
            name=f"{name}_conv{size}",
        )(z)

    def norm(z, tag):
        return layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name=f"{name}_bn{tag}")(z)

    # Symmetric padding keeps 3x3 centers aligned with 1x1 at stride 2.
    y = conv(layers.ZeroPadding2D(1, name=name + "_pad")(x), 3)
    if not deploy:
        paths = [norm(y, "3")]
        if pointwise:
            paths.append(norm(conv(x, 1), "1"))
        if identity and stride == 1 and x.shape[-1] == channels:
            paths.append(norm(x, "id"))
        y = layers.Add(name=name + "_sum")(paths) if len(paths) > 1 else paths[0]
    return layers.ReLU(name=name + "_relu")(y)


def build_repvgg(
    variant="B0",
    *,
    input_shape=(224, 224, 3),
    classes=1000,
    small_input=False,
    branches="full",
    deploy=False,
):
    """Build an NHWC classifier returning logits. A deployment graph starts untrained."""
    if branches not in BRANCHES:
        raise ValueError(f"Choose branches from {tuple(BRANCHES)}")
    if len(input_shape) != 3 or input_shape[-1] != 3 or classes < 2:
        raise ValueError("Expected RGB input and at least two classes")
    image = keras.Input(shape=input_shape, name="image")
    x = image
    for spec in layout(variant, small_input):
        x = _block(x, *spec, branches, deploy)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    logits = layers.Dense(classes, name="classifier")(x)
    return keras.Model(image, logits, name="repvgg_" + variant + ("_deploy" if deploy else ""))


def _fold(kernel, bn):
    """Eq. 3, with a bias-free convolution and fixed inference moments."""
    scale = bn.gamma * tf.math.rsqrt(bn.moving_variance + bn.epsilon)
    return kernel * scale, bn.beta - bn.moving_mean * scale


def _fuse_block(lookup, name):
    conv = lookup[name + "_conv3"]
    w, b = _fold(conv.kernel, lookup[name + "_bn3"])
    if name + "_conv1" in lookup:
        k, offset = _fold(lookup[name + "_conv1"].kernel, lookup[name + "_bn1"])
        w = w + tf.pad(k, [[1, 1], [1, 1], [0, 0], [0, 0]])
        b = b + offset
    if name + "_bnid" in lookup:
        # HWIO stores only the input channels local to each output group.
        local = conv.filters // conv.groups
        eye = tf.tile(tf.eye(local, dtype=w.dtype), [1, conv.groups])
        k, offset = _fold(eye[None, None, :, :], lookup[name + "_bnid"])
        w = w + tf.pad(k, [[1, 1], [1, 1], [0, 0], [0, 0]])
        b = b + offset
    return w, b


def convert_to_deploy(model):
    """Create a separate single-path model, including after a .keras reload."""
    lookup = {layer.name: layer for layer in model.layers}
    if "s1_b1_bn3" not in lookup:
        raise ValueError("Expected a training graph from build_repvgg")
    # Read the actual block metadata so no variant or input flags are needed.
    image = keras.Input(shape=model.input_shape[1:], name="image")
    x = image
    blocks = [
        layer
        for layer in model.layers
        if isinstance(layer, layers.Conv2D) and layer.name.endswith("_conv3")
    ]
    for layer in blocks:
        x = _block(x, layer.name[:-6], layer.filters, layer.strides[0], layer.groups, "plain", True)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    head = layers.Dense(model.output_shape[-1], name="classifier")
    logits = head(x)
    head.set_weights(lookup["classifier"].get_weights())
    result = keras.Model(image, logits, name=model.name + "_deploy")
    for layer in blocks:
        fused = result.get_layer(layer.name)
        w, b = _fuse_block(lookup, layer.name[:-6])
        fused.kernel.assign(w)
        fused.bias.assign(b)
    return result
