# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The eval transform a torchvision classifier was trained against, as numpy.

One place for it, so calibration (`quantize_prepare.py --calibration-dir`, and
the frozen `quantize_onnx_int8.py --torchvision-weights`) and evaluation
(`accuracy_gate/accuracy_gate.py`) cannot drift apart. The
transform comes from the weights enum itself rather than being restated: the
`.DEFAULT` weights `export_onnx.py` exports are `IMAGENET1K_V2` for ResNet50
and MobileNetV2, which resize the short side to 232 (not the classic 256)
before the 224 crop, and normalize per channel. A scalar mean/std, or the
256 resize, calibrates and scores against inputs the model never saw.
"""

from __future__ import annotations

import numpy as np


def torchvision_transform(weights_name: str):
    """`ResNet50_Weights.IMAGENET1K_V2` (or `.DEFAULT`) -> its eval transform."""
    from torchvision import models

    enum_name, _, member = weights_name.partition(".")
    if not member:
        raise SystemExit(
            f"--torchvision-weights wants ENUM.MEMBER, e.g. "
            f"ResNet50_Weights.DEFAULT; got {weights_name!r}"
        )
    weights = getattr(getattr(models, enum_name), member)
    return weights.transforms()


TIMM_PREFIX = "timm:"


def eval_transform(name: str):
    """A torchvision weights name, or `timm:MODEL` -> that model's eval transform.

    timm models carry their own preprocessing in their pretrained config, and
    it is not torchvision's: `mobilenetv1_100.ra4_e3600_r224_in1k` resizes
    bicubic to 256 and normalizes with mean = std = 0.5, so ImageNet's mean
    and std would score it on inputs it never saw.
    """
    if not name.startswith(TIMM_PREFIX):
        return torchvision_transform(name)
    import timm
    from timm.data import create_transform, resolve_model_data_config

    model = timm.create_model(name[len(TIMM_PREFIX):], pretrained=False)
    return create_transform(**resolve_model_data_config(model), is_training=False)


def describe(transform) -> str:
    """A one-line identity for a transform, recorded beside preprocessed data."""
    return " ".join(repr(transform).split())


def preprocess(image, transform) -> np.ndarray:
    """A PIL image -> the model's float32 CHW input."""
    return transform(image.convert("RGB")).numpy().astype(np.float32, copy=False)
