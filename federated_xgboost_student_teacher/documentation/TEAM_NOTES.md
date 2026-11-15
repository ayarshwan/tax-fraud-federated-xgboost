# Team continuation notes

## Canonical dataset

Use only `production_100k_v21` unless the project owner explicitly branches the study. The project treats it as final even though its embedded manifest says `authoritative_release: false`.

## Preferred topology vocabulary

- **Natural setting:** horizontal cross-silo FL with five state clients.
- **Stress setting:** 25 deterministic persistent pseudo-offices (five per state).
- **Do not call this vertical or hybrid FL.**
- If state-level intermediate coordination is explicitly implemented, describe it as hierarchical horizontal cross-silo FL.

## Current method vocabulary

Use "cross-fitted federated selective distillation" as the descriptive phrase. `CF-FSD` is only a working short name.

## Do not erase failed experiments

The negative results are useful and protect the paper from architecture-shopping criticism. Preserve them in the appendix/experiment log.

## Dataset improvement for a later release

If TaxSyn is regenerated in the future, add a persistent county/district/office variable so the office hierarchy is semantically real instead of a controlled pseudo-client partition. Do not block the present FL paper on that regeneration.
