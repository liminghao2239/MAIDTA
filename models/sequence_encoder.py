"""Sequence encoders: Mol2Vec + RNN for drugs, ESM-1v features for proteins."""
from torch import nn

class DrugSequenceEncoder(nn.Module):
    def __init__(self, mol2vec_dim=300, hidden_dim=128):
        super().__init__()
        self.rnn = nn.GRU(mol2vec_dim, hidden_dim, batch_first=True)

    def forward(self, mol2vec_tokens):
        # mol2vec_tokens: [batch, drug_tokens, mol2vec_dim]
        output, _ = self.rnn(mol2vec_tokens)
        return output

class ProteinSequenceEncoder(nn.Module):
    def __init__(self, esm_dim=1280, hidden_dim=128):
        super().__init__()
        self.projection = nn.Linear(esm_dim, hidden_dim)

    def forward(self, esm_residue_features):
        # esm_residue_features: [batch, residues, 1280]
        return self.projection(esm_residue_features)
