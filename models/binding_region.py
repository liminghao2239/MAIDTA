"""Interpretable atom-residue attention and binding-region feature construction."""
import torch
from torch import nn

class BindingRegionModule(nn.Module):
    def __init__(self, dim=128, threshold=0.45):
        super().__init__()
        self.drug_proj = nn.Linear(dim, dim)
        self.protein_proj = nn.Linear(dim, dim)
        self.score = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, 1), nn.Sigmoid())
        self.threshold = threshold

    def forward(self, drug_atoms, protein_residues, protein_mask=None):
        # Pairwise atom-residue interaction scores [B, atoms, residues]
        d = self.drug_proj(drug_atoms)
        p = self.protein_proj(protein_residues)
        d_pair = d.unsqueeze(2).expand(-1, -1, p.size(1), -1)
        p_pair = p.unsqueeze(1).expand(-1, d.size(1), -1, -1)
        interaction = self.score(torch.cat([d_pair, p_pair], dim=-1)).squeeze(-1)
        residue_score = interaction.mean(dim=1)
        if protein_mask is not None:
            residue_score = residue_score * protein_mask
        binding_mask = residue_score >= self.threshold
        # Keep at least one residue available for attention.
        empty = ~binding_mask.any(dim=1)
        if empty.any():
            best = residue_score.argmax(dim=1)
            binding_mask[empty, best[empty]] = True
        drug_global = drug_atoms.mean(dim=1, keepdim=True)
        binding_feature = (drug_global * residue_score.unsqueeze(-1)
                           + protein_residues * (1.0 - residue_score.unsqueeze(-1)))
        return interaction, residue_score, binding_mask, binding_feature
