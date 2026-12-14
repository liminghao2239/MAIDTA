"""Graph Transformer encoders used for drug and protein structural graphs."""
import torch
from torch import nn

class GraphTransformerLayer(nn.Module):
    def __init__(self, dim=128, heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        h, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask,
                         attn_mask=attn_mask, need_weights=False)
        x = self.norm1(x + self.dropout(h))
        return self.norm2(x + self.dropout(self.ffn(x)))

class GraphEncoder(nn.Module):
    """Projects graph node features and applies stacked Transformer layers."""
    def __init__(self, input_dim, dim=128, layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.layers = nn.ModuleList([
            GraphTransformerLayer(dim, heads, dropout) for _ in range(layers)
        ])

    def forward(self, node_features, key_padding_mask=None, attn_mask=None):
        x = self.input(node_features)
        for layer in self.layers:
            x = layer(x, key_padding_mask, attn_mask)
        return x
