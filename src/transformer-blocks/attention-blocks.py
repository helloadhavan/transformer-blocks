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