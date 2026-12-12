# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from generate import _load_model
from model import Transformer, transformer_configs


class TestModelName(unittest.TestCase):
    def test_load_from_custom_directory(self):
        config = dict(n_layer=1, n_head=2, dim=16, vocab_size=32, intermediate_size=32)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            transformer_configs, {"stories-test": config}
        ):
            model = Transformer.from_name("stories-test")
            checkpoint = Path(directory) / "model.pth"
            torch.save({"model": model.state_dict()}, checkpoint)
            loaded = _load_model(checkpoint, "cpu", torch.float32, False, "stories-test")
            torch.testing.assert_close(loaded.state_dict(), model.state_dict())
