# RepVGG in TensorFlow

This AI-assisted implementation follows [Ding et al., Sec. 3 and Tables 2, 3, 6](https://arxiv.org/pdf/2101.03697). It uses TensorFlow and Keras throughout. It imports no upstream model code, weights or other training framework. The earlier eight-block experiment in `src/` remains independently reproducible.

## Load a trained model

See the [checkpoint index and loading example](../results/tensorflow_b0/README.md). For the notebook, install [the B0 CPU environment](requirements.txt) with Python 3.10.

## Build the paper classifier

Run from the repository root. The lab experiments used TensorFlow 2.18.0 and Keras 3.12.1 on Hygon DCUs with DTK 26.04. The local CPU tests used TensorFlow 2.18.0 with Keras 3.9.0. On a standard CPU, use Python 3.10 in a fresh environment and run `python -m pip install tensorflow==2.18.0 keras==3.9.0 numpy==1.26.4`. DCU training requires the corresponding accelerator build.

```python
import tensorflow as tf
from tf_repvgg import build_repvgg, convert_to_deploy

model = build_repvgg("B0")  # NHWC RGB input, 1,000 logits, untrained
model.summary()
# Load matching weights or train before using the predictions.
deploy = convert_to_deploy(model)
print(deploy.count_params())  # 14339048
```

| B0 stage | Blocks | Channels | Spatial output for 224 x 224 |
| --- | ---: | ---: | ---: |
| 1 | 1 | 64 | 112 x 112 |
| 2 | 4 | 64 | 56 x 56 |
| 3 | 6 | 128 | 28 x 28 |
| 4 | 16 | 256 | 14 x 14 |
| 5 | 1 | 1,280 | 7 x 7 |

[model.py](model.py) defines the A0, A1, A2, B0, B1, B2 and B3 layouts. The optional `g2` and `g4` suffixes group both convolution branches at the odd-numbered layers starting at 3, e.g. `B1g4`. Only B0 was trained in this TensorFlow study. Every full block sums normalized 3x3 and 1x1 branches, plus a normalized identity branch for equal shapes, before a single ReLU. The deployment graph folds each BN using its stored moments and adds the kernels and biases. Each block then has one biased 3x3 convolution and ReLU. Global average pooling and a linear classifier complete the network.

Run the following offline checks.

```bash
python -m tf_repvgg.test_model -v
python -m tf_repvgg.verify
python results/tensorflow_b0/check.py
```

[test_model.py](test_model.py) checks all layouts, the small-input path and 36 combinations of branch, group and stride/channel settings. [verify.py](verify.py) runs a synthetic 224 x 224 forward and backward pass with an SGD update, then saves and reloads the training and deployment graphs. [The CPU record](../results/tensorflow_b0/verification.json) measures numerical agreement only. [check.py](../results/tensorflow_b0/check.py) independently recomputes the archived accuracies and agreement from prediction arrays.

## Train and evaluate

[train.py](train.py) initializes a fresh classifier, trains it with a cosine schedule, exports a fused Keras model and evaluates both graphs on the same inputs. The four settings vary only the optional branches.

| Command-line value | 3x3 | 1x1 | Identity where possible |
| --- | --- | --- | --- |
| `plain` | yes | no | no |
| `no_identity` | yes | yes | no |
| `no_1x1` | yes | no | yes |
| `full` | yes | yes | yes |

[data.py](data.py) uses the [fixed split](../data/cifar10_split.npz) and training-only channel statistics on CIFAR-10. Keras obtains the dataset if absent. Per-channel normalization precedes zero padding, random cropping and flipping. Only the first stride changes to 1 for 32 x 32 inputs. We select the checkpoint with the highest accuracy on 5,000 validation images, then evaluate the 10,000 test images.

For the custom ImageNet subset, use [the pinned manifest](../results/supplement/selection.json) and the [offline extraction script](../supplement/imagenet_data.py) on authorized local shards. Run `python supplement/imagenet_data.py --shards /path/to/shards` from the repository root to create `images/train/<class>/` and `images/val/<class>/`. The loader expects those directories to contain only the selected files. We use all 12,800 training examples and remove the four flagged validation images before evaluation. We use random area crops with horizontal flips during training, a 256-pixel short side followed by a 224-pixel center crop at validation, and ImageNet normalization. All five downsampling steps remain. The final checkpoint sees 1,000 training updates and is evaluated on 4,996 images.

The following Bash loop reproduces the eight runs, one at a time. Omit `--require-gpu` to allow CPU execution. Change the output root before rerunning.

```bash
for branch in plain no_identity no_1x1 full; do
  python -m tf_repvgg.train --cifar10 --variant B0 --branches "$branch" \
    --seed 42 --batch 256 --epochs 20 --require-gpu --out "runs/tf/cifar10/$branch"
  python -m tf_repvgg.train --images images --variant B0 --branches "$branch" \
    --exclude results/supplement/duplicates.json --seed 42 --batch 128 --epochs 10 \
    --require-gpu --out "runs/tf/imagenet100/$branch"
done
```

For a separately prepared, complete ImageNet-1K tree, use `--images /path/to/imagenet --epochs 120 --batch 256 --variant B0 --out runs/tf/imagenet1k` with the training module. Class names in the two splits must match. This run has not been performed. The input resolution and classifier defaults follow the paper. Training here uses one device per job and Keras SGD with momentum 0.9, initial learning rate 0.1 and decoupled weight decay 0.0001 on kernels. This optimizer detail can differ from coupled SGD regularization. The 120-epoch option targets B0. Larger model recipes with mixup and label smoothing are outside this experiment.

Each output directory contains `config.json`, `training.csv`, `best.weights.h5`, `deploy.keras`, `metrics.json` and `predictions.npz`. In folder mode the weights are from the last epoch. The [eight submitted runs](../results/tensorflow_b0/README.md) include the trained layer weights without optimizer slots, the original deployment graphs, metrics, training logs and predictions. The original optimizer checkpoints remain on the lab machine. To load a deployment graph, use `tf.keras.models.load_model("path/to/deploy.keras", compile=False)` on normalized NHWC inputs. Apply softmax only if probabilities are needed.
