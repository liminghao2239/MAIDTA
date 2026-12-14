"""Cross-scale feature fusion with bidirectional multi-head attention."""
from torch import nn

class CrossAttention(nn.Module):
    def __init__(self, dim=128, heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, key_value, key_padding_mask=None, attn_mask=None):
        out, _ = self.attn(query, key_value, key_value,
                           key_padding_mask=key_padding_mask,
                           attn_mask=attn_mask, need_weights=False)
        return self.norm(query + out)

class CrossScaleFusion(nn.Module):
    def __init__(self, dim=128, heads=4, dropout=0.1):
        super().__init__()
        self.drug_seq_to_binding = CrossAttention(dim, heads, dropout)
        self.binding_to_drug_seq = CrossAttention(dim, heads, dropout)
        self.protein_seq_to_binding = CrossAttention(dim, heads, dropout)
        self.binding_to_protein_seq = CrossAttention(dim, heads, dropout)

    def forward(self, drug_seq, protein_seq, binding_feature, binding_key_mask=None):
        d1 = self.drug_seq_to_binding(drug_seq, binding_feature, binding_key_mask)
        d2 = self.binding_to_drug_seq(binding_feature, drug_seq)
        p1 = self.protein_seq_to_binding(protein_seq, binding_feature, binding_key_mask)
        p2 = self.binding_to_protein_seq(binding_feature, protein_seq)
        drug_vector = (d1.mean(1) + d2.mean(1)) / 2
        protein_vector = (p1.mean(1) + p2.mean(1)) / 2
        return drug_vector, protein_vector
