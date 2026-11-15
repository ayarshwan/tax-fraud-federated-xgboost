# Experiment history and interpretation

## Early architecture gate

The first experiments are preserved verbatim under `upstream/initial_fl_gates/`.

Key conclusions:

- causal history matters much more than using a fashionable sequence architecture;
- ordinary SGD FedAvg is unsuitable for this rare-event setting;
- adaptive/focal neural FL can work but did not provide a reason to abandon strong trees;
- making 25 clients exposes severe positive-label starvation;
- local/personalized models are the wrong primitive when clients have only tens, single digits, or zero positives;
- local tree model ensembling recovers some state-level performance but fragments badly at office scale;
- naive denoising self-supervision improved AUROC/Brier but not the headline AUPRC.

## Shift to positive-tax-gap audit supervision

Generic issue detection was found to be a poorer proxy for positive tax gap than an observed monetary finding. Strong-label clipped IPW produced roughly 0.504 AUPRC centrally and improved 1% tax-gap capture relative to conventional issue-label training.

## Distillation / pseudo-outcome phase

Cross-fitted outcome modeling and DR-style pseudo-outcomes improved pooled performance. A critical ablation then showed that correction strength zero was already nearly as strong, identifying **population distillation** as the dominant mechanism.

An EM-style selective-label comparator was intentionally added because pseudo-labeling under selective labels has prior art. It was strong centrally and remains a required baseline.

## Actual federated histogram training

The study then moved from local-tree ensembling to XGBoost's actual federated communicator. Federated histogram aggregation preserved much more performance under 25-client fragmentation than training local office trees.

## Balanced cross-fit teacher ensemble

Two later changes were useful:

1. average multiple federated cross-fit teacher predictions for unlabeled taxpayers while maintaining strict OOF predictions for audited taxpayers;
2. balance scarce positive audits across cross-fit folds and clients.

The second change raised the best completed 5-state latent-test AUPRC from 0.4894 to 0.4930.

## Negative results worth retaining in the paper/appendix

- state-leave-out/client-excluded teacher: ~0.4625 AP;
- positive-mass shrinkage: no improvement over clipped IPW;
- full private state classifier heads: collapsed in low-positive regime;
- censored-negative/evidence-aware anchor: conceptually cleaner but not better;
- score blending: cannot simultaneously maximize incidence AP and broad dollar capture;
- hierarchy without better supervision: not enough.

## Unfinished experiment

A 4x positive-class scaling improved the federated audit teacher to ~0.4691 AP in the last gate. The five balanced cross-fit teacher folds and final student were not all completed. This is the first experiment to continue.
