"""MAIDTA: multimodal drug-target affinity prediction model skeleton."""
import torch
from torch import nn
from .graph_encoder import GraphEncoder
from .sequence_encoder import DrugSequenceEncoder, ProteinSequenceEncoder
from .binding_region import BindingRegionModule
from .cross_attention import CrossScaleFusion

class MAIDTA(nn.Module):
    def __init__(self, drug_node_dim, protein_node_dim, dim=128, heads=4,
                 graph_layers=3, threshold=0.45, dropout=0.1):
        super().__init__()
        self.drug_graph_encoder = GraphEncoder(drug_node_dim, dim, graph_layers, heads, dropout)
        self.protein_graph_encoder = GraphEncoder(protein_node_dim, dim, graph_layers, heads, dropout)
        self.drug_sequence_encoder = DrugSequenceEncoder(300, dim)
        self.protein_sequence_encoder = ProteinSequenceEncoder(1280, dim)
        self.binding_region = BindingRegionModule(dim, threshold)
        self.fusion = CrossScaleFusion(dim, heads, dropout)
        self.predictor = nn.Sequential(
            nn.Linear(dim * 2, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, drug_graph, protein_graph, mol2vec_tokens, esm_features,
                drug_mask=None, protein_mask=None):
        drug_atoms = self.drug_graph_encoder(drug_graph, drug_mask)
        protein_residues = self.protein_graph_encoder(protein_graph, protein_mask)
        drug_seq = self.drug_sequence_encoder(mol2vec_tokens)
        protein_seq = self.protein_sequence_encoder(esm_features)
        interaction, residue_score, binding_mask, binding_feature = self.binding_region(
            drug_atoms, protein_residues, protein_mask
        )
        binding_key_mask = ~binding_mask
        d_vec, p_vec = self.fusion(drug_seq, protein_seq, binding_feature, binding_key_mask)
        prediction = self.predictor(torch.cat([d_vec, p_vec], dim=-1)).squeeze(-1)
        return prediction, {
            "interaction": interaction,
            "binding_score": residue_score,
            "binding_mask": binding_mask
        }
