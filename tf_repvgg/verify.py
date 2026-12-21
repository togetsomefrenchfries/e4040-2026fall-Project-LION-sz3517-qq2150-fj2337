# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""Offline ImageNet-shape B0 verification. No dataset or pretrained weights required."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import tensorflow as tf
from tensorflow import keras

from .model import build_repvgg, convert_to_deploy


def verify_b0():
    keras.utils.set_random_seed(42)
    model = build_repvgg()
    conv = keras.layers.Conv2D
    stages = []
    for i, (depth, width, size) in enumerate(
        zip([1, 4, 6, 16, 1], [64, 64, 128, 256, 1280], [112, 56, 28, 14, 7]), start=1
    ):
        last = model.get_layer(f"s{i}_b{depth}_relu")
        if tuple(last.output.shape[1:]) != (size, size, width):
            raise AssertionError(last.output.shape)
        stages.append(dict(stage=i, blocks=depth, output=[size, size, width]))
    if sum(isinstance(l, conv) for l in model.layers) != 56 or model.output_shape != (None, 1000):
        raise AssertionError("Expected 28 pairs of convolutions and a 1000-way classifier")

    inputs = tf.random.stateless_normal((2, 224, 224, 3), seed=[42, 123])
    with tf.GradientTape() as tape:
        logits = model(inputs, training=True)
        loss = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(labels=[3, 4], logits=logits)
        )
    gradients = tape.gradient(loss, model.trainable_variables)
    if any(g is None for g in gradients):
        raise AssertionError("Disconnected training path")
    norm = tf.linalg.global_norm(gradients)
    tf.debugging.assert_all_finite(norm, "Invalid gradient")
    tf.debugging.assert_positive(norm)
    keras.optimizers.SGD(0.001).apply_gradients(zip(gradients, model.trainable_variables))
    before = model(inputs, training=False)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "train.keras"
        dest = Path(tmp) / "deploy.keras"
        model.save(source)
        restored = keras.models.load_model(source, compile=False)
        deployed = convert_to_deploy(restored)
        deployed.save(dest)
        restored_deploy = keras.models.load_model(dest, compile=False)
        after = restored_deploy(inputs, training=False)
    convs = [layer for layer in deployed.layers if isinstance(layer, conv)]
    if len(convs) != 28 or not all(l.kernel_size == (3, 3) and l.use_bias for l in convs):
        raise AssertionError("Expected 28 biased 3x3 convolutions")
    if any(
        isinstance(l, (keras.layers.BatchNormalization, keras.layers.Add)) for l in deployed.layers
    ):
        raise AssertionError("Training branches remain in the exported graph")
    if deployed.count_params() != 14339048:
        raise AssertionError(deployed.count_params())
    tf.debugging.assert_near(before, after, atol=1e-4, rtol=1e-4)
    tf.debugging.assert_equal(tf.argmax(before, 1), tf.argmax(after, 1))
    return dict(
        protocol="Synthetic FP32 smoke test, one SGD update, train and deploy .keras round trips",
        tensorflow=tf.__version__,
        keras=keras.__version__,
        device=after.device.split("device:")[-1],
        onednn=os.environ.get("TF_ENABLE_ONEDNN_OPTS", "default"),
        variant="B0",
        input=list(inputs.shape),
        stages=stages,
        classes=1000,
        train_graph_parameters_including_bn_state=model.count_params(),
        deploy_parameters=deployed.count_params(),
        deploy_convolutions=len(convs),
        gradient_tensors=len(gradients),
        gradient_norm=float(norm),
        max_abs_logit_error=float(tf.reduce_max(tf.abs(before - after))),
        matching_predictions=int(
            tf.reduce_sum(tf.cast(tf.argmax(before, 1) == tf.argmax(after, 1), tf.int32))
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify_b0(), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            f.write(report + "\n")
    print(report)
