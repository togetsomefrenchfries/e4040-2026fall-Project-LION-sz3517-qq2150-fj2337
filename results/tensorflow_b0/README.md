# TensorFlow RepVGG-B0 checkpoints

All eight runs use seed 42. Choose a row to download either the unfused weights or the ready-to-run Keras classifier. Each directory also has its exact configuration, log, metrics and held-out predictions. The 100-class subset uses a local class index specified by the ordered `classes` array in `config.json`.

| Dataset | Branches | Selected epoch | Top-1 | Training graph | Deployment graph |
| --- | --- | ---: | ---: | --- | --- |
| CIFAR-10 | plain | 19 | 52.87% | [Weights](cifar10/plain/best.weights.h5) | [Fused](cifar10/plain/deploy.keras) |
| CIFAR-10 | no_identity | 20 | 70.17% | [Weights](cifar10/no_identity/best.weights.h5) | [Fused](cifar10/no_identity/deploy.keras) |
| CIFAR-10 | no_1x1 | 18 | 83.82% | [Weights](cifar10/no_1x1/best.weights.h5) | [Fused](cifar10/no_1x1/deploy.keras) |
| CIFAR-10 | full | 18 | 81.16% | [Weights](cifar10/full/best.weights.h5) | [Fused](cifar10/full/deploy.keras) |
| ImageNet subset | plain | 10 | 4.70% | [Weights](imagenet100/plain/best.weights.h5) | [Fused](imagenet100/plain/deploy.keras) |
| ImageNet subset | no_identity | 10 | 4.56% | [Weights](imagenet100/no_identity/best.weights.h5) | [Fused](imagenet100/no_identity/deploy.keras) |
| ImageNet subset | no_1x1 | 10 | 23.12% | [Weights](imagenet100/no_1x1/best.weights.h5) | [Fused](imagenet100/no_1x1/deploy.keras) |
| ImageNet subset | full | 10 | 18.31% | [Weights](imagenet100/full/best.weights.h5) | [Fused](imagenet100/full/deploy.keras) |

## Load a pair from the repository root

```python
import json
from pathlib import Path
import tensorflow as tf
from tf_repvgg import build_repvgg

run = Path("results/tensorflow_b0/cifar10/full")
cfg = json.loads((run / "config.json").read_text())
side = cfg["input_size"]
model = build_repvgg(cfg["variant"], input_shape=(side, side, 3),
                      classes=len(cfg["classes"]), small_input=side == 32,
                      branches=cfg["branches"])
model.load_weights(run / "best.weights.h5")
deploy = tf.keras.models.load_model(run / "deploy.keras", compile=False)
x = tf.random.stateless_normal([2, side, side, 3], seed=[71, 42])
tf.debugging.assert_near(model(x, training=False), deploy(x, training=False),
                         atol=0.003, rtol=0.001)
```

This checks agreement on synthetic inputs. For actual images use the normalization in [data.py](../../tf_repvgg/data.py). Models return logits. The notebook checks SHA-256 values for the published files. Run `python results/tensorflow_b0/check.py` for the separate accuracy audit from saved predictions.

## Recheck CIFAR-10 on real images

Run the following after the loading example. Keras downloads CIFAR-10 if it is absent. This optional check uses the official test order and the training split's channel statistics. It compares each submitted deployment model with its archived DCU predictions, separately from the original within-device fusion check.

```python
import numpy as np
from tf_repvgg.data import cifar10

_, _, test = cifar10(seed=42, batch=128)

def compare_cpu(folder):
    net = tf.keras.models.load_model(folder / "deploy.keras", compile=False)

    @tf.function(reduce_retracing=True)
    def classify(images):
        return tf.argmax(net(images, training=False), axis=1)

    predicted = np.concatenate([classify(x).numpy() for x, _ in test])
    with np.load(folder / "predictions.npz") as saved:
        changed = np.flatnonzero(predicted != saved["fused"])
        print(folder.name, (predicted == saved["labels"]).mean(), changed)

for key in ("full", "no_1x1", "no_identity", "plain"):
    compare_cpu(Path("results/tensorflow_b0/cifar10") / key)
```

In a local TensorFlow 2.18.0 CPU check with oneDNN enabled and batches of 128, 39,999 of 40,000 classifications matched the DCU archive. Full B0 reproduced 8,116 correct predictions. For `no_identity`, test index 7627 (zero-based) changed from cat to dog, giving 70.16% on CPU versus 70.17% in the archive. The top two logits differed by less than 0.000004 in two follow-up evaluations with different batch sizes. Near ties can change the winning class with numerical rounding. All original measurements remain unchanged.

Repeating the `no_identity` check with `TF_ENABLE_ONEDNN_OPTS=0` set before importing TensorFlow reproduced all 10,000 archived labels and 70.17% accuracy. This is a cross-device check of the same fused file. The DCU comparison of the training and deployment graphs is a separate test.

## Provenance and limits

The [manifest](checkpoints.json) lists the hash of each original lab checkpoint and the hashes of the submitted files. The lab training environment used TensorFlow 2.18.0 and Keras 3.12.1. We reloaded the weights into the matching uncompiled model using Keras 3.9.0 and saved only model state. All layer tensors, including batch normalization statistics, matched the original tensors exactly. The smaller files omit optimizer state, so start a new optimizer for fine-tuning. The deployment files are byte-for-byte copies of the lab exports.

CIFAR-10 uses the best validation epoch. The ImageNet subset uses epoch 10. No trained 1,000-class checkpoint is claimed. The [1,000-class verification](verification_dcu.json) used synthetic inputs. For branch definitions, training commands and access to the datasets see the [reproduction guide](../../tf_repvgg/README.md).
