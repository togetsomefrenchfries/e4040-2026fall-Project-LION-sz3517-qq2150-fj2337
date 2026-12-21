# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""TensorFlow input pipelines for the project split and local ImageNet folders."""

from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]


def cifar10(seed, batch):
    (images, labels), (xt, yt) = tf.keras.datasets.cifar10.load_data()
    with np.load(ROOT / "data/cifar10_split.npz") as split:
        tr, va = split["train_indices"], split["val_indices"]
        mean, std = (tf.constant(split[key], tf.float32) for key in ("mean", "std"))
    np.testing.assert_array_equal(np.sort(np.r_[tr, va]), np.arange(50000))
    np.testing.assert_array_equal(np.bincount(labels[va].ravel()), np.full(10, 500))

    def dataset(x, y, training=False):
        def prepare(image, label):
            image = (tf.cast(image, tf.float32) / 255.0 - mean) / std
            if training:
                image = tf.pad(image, [[4, 4], [4, 4], [0, 0]])
                image = tf.image.random_crop(image, [32, 32, 3])
                image = tf.image.random_flip_left_right(image)
            return image, label

        ds = tf.data.Dataset.from_tensor_slices((x, y.ravel()))
        if training:
            ds = ds.shuffle(len(x), seed=seed)
        return ds.map(prepare, num_parallel_calls=4).batch(batch).prefetch(2)

    return dataset(images[tr], labels[tr], True), dataset(images[va], labels[va]), dataset(xt, yt)


def folders(root, seed, batch, exclude=()):
    """Read train/<class>/ and val/<class>/. Validation is used only for reporting."""

    def classes(split):
        return sorted(p.name for p in (root / split).iterdir() if p.is_dir())

    names = classes("train")
    if names != classes("val") or len(names) < 2:
        raise ValueError("Expected at least two matching class directories in train and val")

    def dataset(training):
        split = "train" if training else "val"
        paths, labels = [], []
        for index, name in enumerate(names):
            selected = sorted(
                str(p)
                for p in (root / split / name).iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                and (training or (name, p.name) not in exclude)
            )
            if not selected:
                raise ValueError(f"Empty class {name} in {split}")
            paths.extend(selected)
            labels.extend([index] * len(selected))

        def prepare(path, label):
            x = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            if training:
                begin, size, _ = tf.image.sample_distorted_bounding_box(
                    tf.shape(x),
                    bounding_boxes=tf.zeros([1, 0, 4]),
                    min_object_covered=0.0,
                    area_range=(0.08, 1.0),
                    aspect_ratio_range=(0.75, 4 / 3),
                    max_attempts=10,
                    use_image_if_no_bounding_boxes=True,
                )
                x = tf.image.resize(tf.slice(x, begin, size), (224, 224), antialias=True)
                x = tf.image.random_flip_left_right(x)
            else:
                hw = tf.cast(tf.shape(x)[:2], tf.float32)
                x = tf.image.resize(
                    x, tf.cast(hw * 256 / tf.reduce_min(hw), tf.int32), antialias=True
                )
                x = tf.image.resize_with_crop_or_pad(x, 224, 224)
            x = tf.ensure_shape(x, (224, 224, 3))
            return (x / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], label

        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(len(paths), seed=seed)
        return ds.map(prepare, num_parallel_calls=6).batch(batch).prefetch(2)

    return dataset(True), dataset(False), names
