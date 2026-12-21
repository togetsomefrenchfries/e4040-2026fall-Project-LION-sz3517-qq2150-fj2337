# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""Train one TensorFlow RepVGG, export and evaluate its fused counterpart."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import cifar10, folders
from .model import BRANCHES, build_repvgg, convert_to_deploy


def evaluate(model, deployed, dataset, out):
    forward = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    fused = tf.function(lambda x: deployed(x, training=False), reduce_retracing=True)
    labels, predictions, converted, top5 = [], [], [], []
    error = 0.0
    for x, y in dataset:
        a, b = forward(x), fused(x)
        tf.debugging.assert_all_finite(a, "Invalid training-graph logits")
        tf.debugging.assert_all_finite(b, "Invalid deployment logits")
        labels.append(y.numpy())
        predictions.append(tf.argmax(a, 1).numpy())
        converted.append(tf.argmax(b, 1).numpy())
        top5.append(tf.math.in_top_k(tf.cast(y, tf.int32), a, min(5, a.shape[1])).numpy())
        error = max(error, float(tf.reduce_max(tf.abs(a - b))))
    y, p, q, hits = map(np.concatenate, (labels, predictions, converted, top5))
    np.savez_compressed(out / "predictions.npz", labels=y, original=p, fused=q, top5=hits)
    return dict(
        images=len(y),
        correct=int(sum(y == p)),
        top1=float(np.mean(y == p)),
        top5=float(hits.mean()),
        fused_top1=float(np.mean(y == q)),
        matching_predictions=int(sum(p == q)),
        max_abs_logit_error=error,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--cifar10", action="store_true")
    data.add_argument("--images", type=Path, help="Root containing train/ and val/ class folders")
    parser.add_argument(
        "--exclude", type=Path, help="Project duplicates.json for the custom subset"
    )
    parser.add_argument("--variant", default="B0")
    parser.add_argument("--branches", choices=BRANCHES, default="full")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 20 if args.cifar10 else 120
    if args.epochs < 1 or args.batch < 1 or (args.cifar10 and args.exclude):
        parser.error("Need positive epochs and batch size. Exclusions are only for image folders.")
    if args.out.exists():
        parser.error("Use a new run directory")
    keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpus:
        raise RuntimeError("TensorFlow cannot see a GPU")
    device = tf.matmul(tf.ones([2, 2]), tf.ones([2, 2])).device
    if args.require_gpu and "GPU" not in device:
        raise RuntimeError(device)
    print("TensorFlow", tf.__version__, device, flush=True)
    if args.cifar10:
        train, val, test = cifar10(args.seed, args.batch)
        size, names = 32, list(range(10))
    else:
        exclude = set()
        if args.exclude:
            groups = json.loads(args.exclude.read_text()).values()
            exclude = {
                (f"{r['label']:04d}", r["name"])
                for group in groups
                for r in group
                if r["split"] == "val"
            }
        train, val, names = folders(args.images, args.seed, args.batch, exclude)
        test = val
        size = 224

    model = build_repvgg(
        args.variant,
        input_shape=(size, size, 3),
        classes=len(names),
        small_input=args.cifar10,
        branches=args.branches,
    )
    schedule = keras.optimizers.schedules.CosineDecay(0.1, len(train) * args.epochs)
    optimizer = keras.optimizers.SGD(learning_rate=schedule, momentum=0.9, weight_decay=1e-4)
    optimizer.exclude_from_weight_decay(
        var_list=[v for v in model.trainable_weights if len(v.shape) == 1]
    )
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
        jit_compile=False,
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        variant=args.variant,
        branches=args.branches,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        steps_per_epoch=len(train),
        lr=0.1,
        schedule="cosine",
        weight_decay=1e-4,
        momentum=0.9,
        optimizer="SGD",
        classes=names,
        input_size=size,
        tensorflow=tf.__version__,
        keras=keras.__version__,
        device=device,
        dataset="cifar10" if args.cifar10 else "folders",
        excluded_val=len(exclude) if not args.cifar10 else 0,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    callbacks = [
        keras.callbacks.CSVLogger(str(out / "training.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]
    best = out / "best.weights.h5"
    if args.cifar10:
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                str(best),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
            )
        )
    start = time.perf_counter()
    history = model.fit(
        train,
        validation_data=val if args.cifar10 else None,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.perf_counter() - start
    if len(history.epoch) != args.epochs or not np.isfinite(history.history["loss"]).all():
        raise RuntimeError("Training failed")
    if args.cifar10:
        model.load_weights(best)
        epoch = int(np.argmax(history.history["val_accuracy"])) + 1
    else:
        model.save_weights(best)
        epoch = args.epochs
    deployed = convert_to_deploy(model)
    deployed.save(out / "deploy.keras")
    result = evaluate(model, deployed, test, out)
    result.update(
        selected_epoch=epoch, fit_seconds=elapsed, split="test" if args.cifar10 else "validation"
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    main()
