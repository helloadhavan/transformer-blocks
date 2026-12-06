import importlib.util
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "transformer-blocks" / "attention-blocks.py"
_spec = importlib.util.spec_from_file_location("attention_blocks", MODULE_PATH)
attention_blocks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attention_blocks)

SingleAttentionHead = attention_blocks.SingleAttentionHead

D_MODEL = 8
D_K = 4


def make_head(dropout=0.0):
    torch.manual_seed(0)
    return SingleAttentionHead(D_MODEL, D_K, dropout=dropout).eval()


def test_output_shape():
    head = make_head()
    x = torch.randn(2, 5, D_MODEL)  # (batch, seq_len, d_model)
    out = head(x)
    assert out.shape == (2, 5, D_K), out.shape


def test_causal_mask_preserves_prefix():
    head = make_head()
    x = torch.randn(2, 6, D_MODEL)

    full = head(x, is_causal=True)
    prefix = head(x[:, :3], is_causal=True)

    # A causal head must not let later tokens change earlier outputs.
    torch.testing.assert_close(full[:, :3], prefix)


def test_dropout_is_noop_in_eval_mode():
    head = make_head(dropout=0.5)
    x = torch.randn(2, 5, D_MODEL)
    torch.testing.assert_close(head(x), head(x))


def test_gradients_flow():
    head = make_head().train()
    x = torch.randn(2, 5, D_MODEL, requires_grad=True)
    head(x).sum().backward()

    assert x.grad is not None
    assert head.w_q.weight.grad is not None


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
