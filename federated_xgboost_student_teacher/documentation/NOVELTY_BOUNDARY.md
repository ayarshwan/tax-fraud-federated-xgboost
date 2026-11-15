# Novelty boundary — use conservative wording

## Not novel individually

Do not claim novelty for any of the following by themselves:

- federated learning or horizontal cross-silo FL;
- hierarchical FL;
- XGBoost / federated XGBoost / histogram aggregation;
- inverse-propensity weighting;
- doubly robust / AIPW pseudo-outcomes;
- positive-unlabeled federated learning;
- pseudo-labeling or EM under selective labels;
- cross-fitting;
- teacher-student distillation;
- secure aggregation / TLS / homomorphic encryption;
- class-imbalance-aware FL.

## Defensible research gap under test

The combination that remains interesting is:

**federated institutional learning where labels are produced by each client's sparse selective decision process, some clients have zero observed positives, and complete latent truth exists only for benchmark evaluation.**

The working algorithmic contribution is the construction of **client-balanced cross-fitted federated teacher supervision over the full unlabeled population**, followed by a globally federated student and a small selection-aware audit anchor.

## Required closest baselines

At minimum compare against:

- direct FedXGBoost;
- local-only and pooled-oracle controls;
- EM-style selective-label pseudo-labeling;
- FedPU / PU-inspired approaches where technically applicable;
- FL-MNAR/sample-selection-aware FL;
- strong class-imbalance FL such as FedCGNM-inspired controls if a neural/gradient baseline is retained;
- a strong centralized tabular baseline (LightGBM/XGBoost; optionally TabM/RealMLP as architecture controls).

## What would strengthen the novelty claim

1. Reproduce the method on one or more non-TaxSyn tabular datasets with simulated or naturally selective labels.
2. Show the gain increases as positive labels per client approach zero.
3. Show the client-balanced fold construction beats ordinary stratified cross-fitting across multiple seeds.
4. Formalize the bias/variance or effective-supervision argument for the federated student.
5. Demonstrate privacy-preserving deployment with HE-secured federated histograms.

Until that is done, avoid “first” language.
