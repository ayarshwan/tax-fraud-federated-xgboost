# Closest literature / implementation references

This list is intentionally focused on papers that affect model/method choice or novelty claims.

## Selective / missing labels in FL

- Lin et al., **Federated Learning with Positive and Unlabeled Data (FedPU)**, ICML 2022. https://proceedings.mlr.press/v162/lin22b.html
  - Blocks any claim that PU supervision in federation is novel by itself.

- Mai & Wu, **Federated Learning under Sample Selection Heterogeneity**, IEEE BigData 2024. https://ieeexplore.ieee.org/document/10825387/
  - Very close conceptual baseline for heterogeneous MNAR/sample-selection mechanisms.

## Tabular backbone choice

- Gorishniy et al., **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling**, ICLR 2025. https://openreview.net/forum?id=Sd4wYYOhmY
  - Strong neural tabular baseline if the team wants a neural comparison.

- Holzmüller et al., **Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data (RealMLP)**, NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract-Conference.html
  - Supports using a strong MLP rather than a vanilla MLP if neural controls are needed.

## Imbalanced / heterogeneous FL

- Park et al., **Class-Grouped Normalized Momentum and Faster Hyperparameter Exploration to Tackle Class Imbalance in Federated Learning (FedCGNM)**, ICML 2026 / PMLR 306. https://arxiv.org/abs/2607.01474
  - Relevant if retaining gradient-based FL baselines under rare class counts.

- Li et al., **Federated Learning with Profile Mapping under Distribution Shifts and Drifts (FEROMA)**, ICLR 2026. https://openreview.net/forum?id=thoPskdIcE
  - Relevant for a later explicit state-shift + temporal-drift extension.

## Secure federated trees

- Xu et al., **Secure Federated XGBoost with CUDA-accelerated Homomorphic Encryption via NVIDIA FLARE**, 2025. https://arxiv.org/abs/2504.03909
  - Primary security/deployment reference for the selected tree backbone.

## Research-practice implication

None of these references contains, based on the literature sweep so far, the exact TaxSyn combination of client-balanced cross-fitted federated teacher construction, selective institutional labels, zero-positive silos, and a federated full-population student. That is a **candidate gap**, not permission to write a “first ever” claim without a dedicated final novelty search.
