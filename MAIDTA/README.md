# MAIDTA

Reference implementation framework for the paper:

**MAIDTA: an interpretable attention-based multi-modal model for drug-target affinity prediction**

This repository provides the main code organization and model components corresponding to the paper. It is intended as a concise research-code release, not a claim of exact numerical reproduction.

## Main architecture

1. Drug and protein structural representations using Graph Transformer encoders.
2. Drug sequence representation using Mol2Vec token embeddings followed by an RNN.
3. Protein sequence representation using residue-level ESM-1v embeddings (1280 dimensions).
4. Interpretable atom-residue attention, residue binding scores and a thresholded binding-region mask.
5. Cross-scale feature fusion with bidirectional multi-head attention and binding-region-guided attention.
6. MLP affinity regression with MSE objective.

## Repository layout

- `models/`: model modules.
- `data/davis/`, `data/kiba/`: benchmark data and provided folds.
- `data/sc/`: binding-site related data.
- `configs/`: model hyperparameters.
- `dataset.py`, `train.py`, `metrics.py`, `utils.py`: project entry points and utilities.

## Paper settings represented in the configuration

- Hidden dimension: 128
- Attention heads: 4
- Initial learning rate: 0.0005
- Batch size: 128
- Maximum epochs: 1000
- Protein graph edge cutoff: 10 Å
- Binding threshold: Davis 0.45; KIBA 0.50
- Regression loss: MSE

The exact feature preprocessing, graph batching, sequence embedding files and fold evaluation should be kept consistent with the data preparation used for the reported experiments. The paper does not specify every low-level implementation detail; choices not explicit in the paper should be documented rather than presented as exact author-specified settings.
