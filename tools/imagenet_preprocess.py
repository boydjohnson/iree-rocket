#!/usr/bin/env python3
# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Moved to pip/src/rocket_compiler/importer/imagenet_preprocess.py, part of the `rocket`
command. This shim keeps `import imagenet_preprocess` (with tools/ on sys.path) and
`tools/imagenet_preprocess.py ...` working for the repository's own scripts: the import
gives the package's module itself, so attributes set on it are seen there.
"""

import importlib
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pip" / "src"))

if __name__ == "__main__":
    runpy.run_module("rocket_compiler.importer.imagenet_preprocess", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("rocket_compiler.importer.imagenet_preprocess")
