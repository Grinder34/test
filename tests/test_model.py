import pytest

torch = pytest.importorskip("torch")

from llm52 import MiniGPT, ModelConfig


def test_forward_shapes():
    cfg = ModelConfig(vocab_size=100, max_seq_len=16, d_model=64, n_heads=4, n_layers=2)
    model = MiniGPT(cfg)
    x = torch.randint(0, 100, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 100)
    assert loss is not None
