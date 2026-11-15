# Security / privacy engineering status

## Current executable prototype

The handoff uses XGBoost's experimental **federated communicator** for true horizontal distributed histogram training. A TLS-enabled smoke test was also run during development and produced the same predictive metrics as plaintext transport.

TLS protects client/server transport against network eavesdropping. It does **not** by itself hide aggregated gradient/histogram statistics from the coordinating server.

## Recommended strong threat model

Assume an honest-but-curious coordinator and mutually non-sharing institutional clients. Raw taxpayer rows and client-local audit-policy information should not be centralized.

For stronger protection of training statistics, integrate **Secure Federated XGBoost with homomorphic encryption via NVIDIA FLARE**. That work explicitly secures horizontal and vertical federated XGBoost intermediate statistics using HE.

Recommended reference:

- Xu et al., *Secure Federated XGBoost with CUDA-accelerated Homomorphic Encryption via NVIDIA FLARE*, 2025. https://arxiv.org/abs/2504.03909

## What not to claim

- FL alone does not guarantee privacy.
- TLS is not secure aggregation.
- This handoff has not yet implemented a formal differential-privacy guarantee.
- HE runtime/communication overhead has not been benchmarked on TaxSyn in this package.

## TLS test certificates

Use `scripts/07_generate_tls_certs.sh` only for local testing. Do not ship generated private keys as production credentials.
