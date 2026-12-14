# Repository update notes

This update reorganizes the model around the paper's named components:
Graph Transformer structural encoders, Mol2Vec/RNN and ESM-1v sequence encoders,
interpretable atom-residue binding-region module, cross-scale attention fusion,
and MLP affinity prediction.

The code is a concise architecture-level framework. It is not represented as a
validated end-to-end training reproduction. In particular, dataset-specific
collation, pretrained Mol2Vec vocabulary loading, AlphaFold structure acquisition,
and full fold-aware training integration require project-specific data details.
