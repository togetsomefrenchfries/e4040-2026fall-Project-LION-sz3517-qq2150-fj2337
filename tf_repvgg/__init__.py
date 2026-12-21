# Team LION | AI-assisted TensorFlow implementation by OpenAI Codex, 2026-12-20.
# Design: Ding et al., CVPR 2021, https://arxiv.org/abs/2101.03697
# Independent of the authors' source and the archived PyTorch experiments.

"""TensorFlow RepVGG classifiers from the CVPR 2021 paper."""

from .model import build_repvgg, convert_to_deploy, layout
