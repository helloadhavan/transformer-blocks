import torch
from torch import nn

class SingleAttentionHead(nn.Module):
    def __init__(self, d_model, d_k, dropout=0.1):
        super().__init__()

        self.dropout = dropout

        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x, is_causal=False):
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        return nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            attn_mask=None,
            is_causal=is_causal,
        )

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.linear = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, is_causal=False):
        batch_size, seq_len, d_model = x.size()
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, self.num_heads, 3 * self.d_k)
        qkv = qkv.permute(2, 0, 1, 3)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        attn_output = nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            attn_mask=None,
            is_causal=is_causal,
        )

        attn_output = attn_output.permute(1, 2, 0, 3).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, d_model)

        return self.linear(attn_output)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.linear = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, is_causal=False):
        batch_size, seq_len, d_model = x.size()
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, self.num_heads, 3 * self.d_k)
        qkv = qkv.permute(2, 0, 1, 3)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        grouped_q = q.view(self.num_heads, batch_size * seq_len // self.num_heads, self.d_k)
        grouped_k = k.view(self.num_heads, batch_size * seq_len // self.num_heads, self.d_k)
        grouped_v = v.view(self.num_heads, batch_size * seq_len // self.num_heads, self.d_k)

        attn_output = nn.functional.scaled_dot_product_attention(
            grouped_q, grouped_k, grouped_v,
            dropout_p=self.dropout if self.training else 0.0,
            attn_mask=None,
            is_causal=is_causal,
        )

        attn_output = attn_output.view(self.num_heads, batch_size, seq_len // self.num_heads, self.d_k)
        attn_output = attn_output.permute(1, 2, 0, 3).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, d_model)

        return self.linear(attn_output)

class MultiQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.linear = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, is_causal=False):
        batch_size, seq_len, d_model = x.size()
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, self.num_heads, 3 * self.d_k)
        qkv = qkv.permute(2, 0, 1, 3)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        multi_query_kv = torch.cat([k[:, :, :1], v[:, :, :1]], dim=-1)

        attn_output = nn.functional.scaled_dot_product_attention(
            q, multi_query_kv[:, :, :, :self.d_k], multi_query_kv[:, :, :, self.d_k:],
            dropout_p=self.dropout if self.training else 0.0,
            attn_mask=None,
            is_causal=is_causal,
        )

        attn_output = attn_output.permute(1, 2, 0, 3).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, d_model)

        return self.linear(attn_output)