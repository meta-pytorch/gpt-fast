"""Helpers for loading model checkpoints."""

LEGACY_ROPE_FREQS_KEY = "rope.freqs"


def load_model_checkpoint(model, checkpoint):
    """Load checkpoint weights while ignoring the legacy RoPE cache entry.

    Older LLaMA checkpoints may save ``rope.freqs`` as a derived cache. The
    current Transformer regenerates RoPE frequencies during cache setup, so
    this entry is not a model parameter. Keep PyTorch's default strict loading
    enabled so other missing or unexpected keys still fail.
    """
    checkpoint.pop(LEGACY_ROPE_FREQS_KEY, None)
    return model.load_state_dict(checkpoint, assign=True)
