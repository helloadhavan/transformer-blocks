import importlib.util
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "transformer-blocks" / "attention-blocks.py"
_spec = importlib.util.spec_from_file_location("attention_blocks", MODULE_PATH)
attention_blocks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attention_blocks)

SingleAttentionHead = attention_blocks.SingleAttentionHead
MultiHeadAttention = attention_blocks.MultiHeadAttention
GroupedQueryAttention = attention_blocks.GroupedQueryAttention
MultiQueryAttention = attention_blocks.MultiQueryAttention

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


MHA_D_MODEL = 8
MHA_HEADS = 2


def make_mha(dropout=0.0):
    torch.manual_seed(0)
    return MultiHeadAttention(MHA_D_MODEL, MHA_HEADS, dropout=dropout).eval()


def test_mha_output_shape():
    mha = make_mha()
    x = torch.randn(2, 5, MHA_D_MODEL)  # (batch, seq_len, d_model)
    out = mha(x)
    assert out.shape == (2, 5, MHA_D_MODEL), out.shape


def test_mha_causal_mask_preserves_prefix():
    mha = make_mha()
    x = torch.randn(2, 6, MHA_D_MODEL)

    full = mha(x, is_causal=True)
    prefix = mha(x[:, :3], is_causal=True)

    # A causal MHA must not let later tokens change earlier outputs.
    torch.testing.assert_close(full[:, :3], prefix)


def test_mha_dropout_is_noop_in_eval_mode():
    mha = make_mha(dropout=0.5)
    x = torch.randn(2, 5, MHA_D_MODEL)
    torch.testing.assert_close(mha(x), mha(x))


def test_mha_gradients_flow():
    mha = make_mha().train()
    x = torch.randn(2, 5, MHA_D_MODEL, requires_grad=True)
    mha(x).sum().backward()

    assert x.grad is not None
    assert mha.qkv.weight.grad is not None
    assert mha.linear.weight.grad is not None


def test_mha_matches_manual_attention():
    mha = make_mha()
    x = torch.randn(3, 5, MHA_D_MODEL)

    with torch.no_grad():
        out = mha(x)

        # Rebuild the same computation by hand: split into heads, split q/k/v,
        # scale by 1/sqrt(d_k), softmax, mix values, then merge heads.
        qkv = mha.qkv(x).view(3, 5, MHA_HEADS, 3 * mha.d_k).permute(2, 0, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)

        scores = q @ k.transpose(-2, -1) / mha.d_k ** 0.5
        weights = scores.softmax(dim=-1)

        expected = (weights @ v).permute(1, 2, 0, 3).reshape(3, 5, MHA_D_MODEL)
        expected = mha.linear(expected)

    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_mha_rejects_indivisible_d_model():
    try:
        MultiHeadAttention(d_model=10, num_heads=3)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError when d_model % num_heads != 0")


KV_D_MODEL = 8
KV_HEADS = 2


def make_gqa(dropout=0.0):
    torch.manual_seed(0)
    return GroupedQueryAttention(KV_D_MODEL, KV_HEADS, dropout=dropout).eval()


def make_mqa(dropout=0.0):
    torch.manual_seed(0)
    return MultiQueryAttention(KV_D_MODEL, KV_HEADS, dropout=dropout).eval()


# ---- Grouped-query attention ----

def test_gqa_output_shape():
    gqa = make_gqa()
    x = torch.randn(2, 5, KV_D_MODEL)  # (batch, seq_len, d_model)
    out = gqa(x)
    assert out.shape == (2, 5, KV_D_MODEL), out.shape


def test_gqa_causal_mask_preserves_prefix():
    gqa = make_gqa()
    x = torch.randn(2, 6, KV_D_MODEL)

    full = gqa(x, is_causal=True)
    prefix = gqa(x[:, :3], is_causal=True)

    # A causal block must not let later tokens change earlier outputs.
    torch.testing.assert_close(full[:, :3], prefix)


def test_gqa_dropout_is_noop_in_eval_mode():
    gqa = make_gqa(dropout=0.5)
    x = torch.randn(2, 5, KV_D_MODEL)
    torch.testing.assert_close(gqa(x), gqa(x))


def test_gqa_gradients_flow():
    gqa = make_gqa().train()
    x = torch.randn(2, 5, KV_D_MODEL, requires_grad=True)
    gqa(x).sum().backward()

    assert x.grad is not None
    assert gqa.qkv.weight.grad is not None
    assert gqa.linear.weight.grad is not None


def test_gqa_rejects_indivisible_d_model():
    try:
        GroupedQueryAttention(d_model=10, num_heads=3)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError when d_model % num_heads != 0")


# ---- Multi-query attention ----

def test_mqa_output_shape():
    mqa = make_mqa()
    x = torch.randn(2, 5, KV_D_MODEL)  # (batch, seq_len, d_model)
    out = mqa(x)
    assert out.shape == (2, 5, KV_D_MODEL), out.shape


def test_mqa_output_differs_across_positions():
    mqa = make_mqa()
    x = torch.randn(2, 6, KV_D_MODEL)
    out = mqa(x)

    # MQA shares one K/V per token across all query heads, but each position
    # still has its own query, so the outputs must not collapse to one vector.
    assert not torch.allclose(out, out[:, :1].expand_as(out)), (
        "every position produced the same output; K/V are not being taken per token"
    )


def test_mqa_attends_to_all_tokens_when_not_causal():
    mqa = make_mqa()
    x = torch.randn(2, 6, KV_D_MODEL)
    edited = x.clone()
    edited[:, -1] = torch.randn(2, KV_D_MODEL)

    # Without a causal mask every token is visible, so editing the last token
    # must change the output at the earlier positions too.
    assert not torch.allclose(mqa(x), mqa(edited))


def test_mqa_causal_mask_preserves_prefix():
    mqa = make_mqa()
    x = torch.randn(2, 6, KV_D_MODEL)

    full = mqa(x, is_causal=True)
    prefix = mqa(x[:, :3], is_causal=True)

    torch.testing.assert_close(full[:, :3], prefix)


def test_mqa_dropout_is_noop_in_eval_mode():
    mqa = make_mqa(dropout=0.5)
    x = torch.randn(2, 5, KV_D_MODEL)
    torch.testing.assert_close(mqa(x), mqa(x))


def test_mqa_gradients_flow():
    mqa = make_mqa().train()
    x = torch.randn(2, 5, KV_D_MODEL, requires_grad=True)
    mqa(x).sum().backward()

    assert x.grad is not None
    assert mqa.qkv.weight.grad is not None
    assert mqa.linear.weight.grad is not None


def test_mqa_rejects_indivisible_d_model():
    try:
        MultiQueryAttention(d_model=10, num_heads=3)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError when d_model % num_heads != 0")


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
