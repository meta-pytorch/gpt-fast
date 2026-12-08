import unittest

from checkpoint_utils import load_model_checkpoint

try:
    import torch
except ImportError:
    torch = None


class StrictDummyModel:
    """Minimal stand-in for nn.Module.load_state_dict's strict checks."""

    expected_keys = {"weight"}

    def load_state_dict(self, state_dict, assign=False):
        missing = self.expected_keys - set(state_dict)
        unexpected = set(state_dict) - self.expected_keys
        if missing or unexpected:
            raise RuntimeError(
                f"missing keys: {sorted(missing)}; "
                f"unexpected keys: {sorted(unexpected)}"
            )
        self.loaded_state_dict = dict(state_dict)
        self.assign = assign
        return "loaded"


class LoadModelCheckpointTests(unittest.TestCase):
    def test_ignores_only_legacy_rope_frequencies(self):
        weight = object()
        checkpoint = {"weight": weight, "rope.freqs": object()}
        model = StrictDummyModel()

        result = load_model_checkpoint(model, checkpoint)

        self.assertEqual(result, "loaded")
        self.assertEqual(model.loaded_state_dict, {"weight": weight})
        self.assertTrue(model.assign)
        self.assertNotIn("rope.freqs", checkpoint)

    def test_unrelated_unexpected_keys_still_fail(self):
        checkpoint = {"weight": object(), "unexpected.weight": object()}

        with self.assertRaisesRegex(RuntimeError, "unexpected.weight"):
            load_model_checkpoint(StrictDummyModel(), checkpoint)

    def test_missing_weights_still_fail(self):
        with self.assertRaisesRegex(RuntimeError, "weight"):
            load_model_checkpoint(StrictDummyModel(), {"rope.freqs": object()})

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_pytorch_loading_remains_strict(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

        model = TinyModel()
        load_model_checkpoint(
            model,
            {"weight": torch.zeros(1), "rope.freqs": torch.ones(1)},
        )
        self.assertTrue(torch.equal(model.weight, torch.zeros(1)))

        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            load_model_checkpoint(
                TinyModel(),
                {"weight": torch.ones(1), "unexpected.weight": torch.ones(1)},
            )
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            load_model_checkpoint(TinyModel(), {"rope.freqs": torch.ones(1)})


if __name__ == "__main__":
    unittest.main()
