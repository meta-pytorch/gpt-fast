import pytest
import torch

from generate import logits_to_probs


def test_default_sampling():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    probs = logits_to_probs(logits)

    assert torch.allclose(probs.sum(dim=-1), torch.tensor([1.0]))
    assert torch.all(probs > 0)


def test_top_k_one():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    probs = logits_to_probs(logits, top_k=1)

    assert torch.equal(probs, torch.tensor([[0.0, 0.0, 1.0]]))


def test_top_k_two():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    probs = logits_to_probs(logits, top_k=2)

    assert torch.equal(probs[:, :1], torch.tensor([[0.0]]))
    assert torch.allclose(probs.sum(dim=-1), torch.tensor([1.0]))


def test_top_k_larger_than_vocabulary():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    probs = logits_to_probs(logits, top_k=10)

    assert torch.allclose(probs.sum(dim=-1), torch.tensor([1.0]))


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k):
    logits = torch.tensor([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        logits_to_probs(logits, top_k=top_k)