# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""Regression checks for the CVPR layouts, ablations and grouped kernels."""

import unittest
from itertools import product

import tensorflow as tf
from tensorflow import keras
from .model import BRANCHES, _block, build_repvgg, convert_to_deploy, layout


class RepVGGTests(unittest.TestCase):
    def setUp(self):
        keras.backend.clear_session()
        keras.utils.set_random_seed(123)

    def test_paper_layouts(self):
        for variant, widths in {
            "A0": [48, 48, 96, 192, 1280],
            "A1": [64, 64, 128, 256, 1280],
            "A2": [64, 96, 192, 384, 1408],
            "B0": [64, 64, 128, 256, 1280],
            "B1": [64, 128, 256, 512, 2048],
            "B2": [64, 160, 320, 640, 2560],
            "B3": [64, 192, 384, 768, 2560],
        }.items():
            for suffix, groups in [("", 1), ("g2", 2), ("g4", 4)]:
                specs = list(layout(variant + suffix))
                self.assertEqual(len(specs), 22 if variant.startswith("A") else 28)
                self.assertEqual([w for _, w, s, _ in specs if s == 2], widths)
                self.assertEqual(
                    [g for _, _, _, g in specs],
                    [groups if i >= 3 and i % 2 == 1 else 1 for i in range(1, len(specs) + 1)],
                )

    def test_fusion(self):
        # Odd and even sizes catch grid misalignment at stride two.
        for variant, groups, (size, stride, width) in product(
            BRANCHES, [1, 2, 4], [(8, 1, 8), (8, 2, 16), (9, 2, 8)]
        ):
            with self.subTest(variant=variant, groups=groups, size=size, stride=stride):
                inp = keras.Input((size, size, 8))
                y = _block(inp, "s1_b1", width, stride, groups, variant, False)
                out = keras.layers.Dense(5, name="classifier")(
                    keras.layers.GlobalAveragePooling2D()(y)
                )
                net = keras.Model(inp, out)
                self.assertEqual(
                    any(l.name.endswith("_bnid") for l in net.layers),
                    BRANCHES[variant][1] and stride == 1 and width == 8,
                )
                x = tf.random.normal((2, size, size, 8))
                net(x + 0.5, training=True)
                # Exercise nonzero offsets and non-unit gains as well as moving statistics.
                for layer in net.layers:
                    if isinstance(layer, keras.layers.BatchNormalization):
                        layer.gamma.assign(tf.linspace(0.4, 1.3, width))
                        layer.beta.assign(tf.linspace(-0.2, 0.2, width))
                fused = convert_to_deploy(net)
                tf.debugging.assert_near(net(x, training=False), fused(x), atol=1e-5)

    def test_cifar(self):
        net = build_repvgg("B0", input_shape=(32, 32, 3), classes=10, small_input=True)
        self.assertEqual(net.get_layer("s1_b1_conv3").strides, (1, 1))
        self.assertEqual(net.get_layer("s5_b1_relu").output.shape[1:], (2, 2, 1280))
        self.assertEqual(net.output_shape, (None, 10))
        with self.assertRaises(ValueError):
            convert_to_deploy(convert_to_deploy(net))


if __name__ == "__main__":
    unittest.main()
