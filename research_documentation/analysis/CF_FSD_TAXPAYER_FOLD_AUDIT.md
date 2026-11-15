# CF-FSD taxpayer-level fold audit (read-only)

Date 2026-10-24. Nothing was retrained; no B1-B3.6 output or code was modified. Script: `research/analysis/audit_taxpayer_fold_overlap.py` (reads `pseudo_targets.parquet` of the frozen B1 run and the five B3.6 runs; raw numbers in `research/analysis/taxpayer_fold_overlap.json`). No Codex was used; the check is a short groupby that I wrote and ran myself.

## Answers
1. **Unique audited taxpayers:** 2,348 `tax_unit_id` values among the 2,360 operational audited training rows.
2. **Rows per taxpayer:** 2,336 taxpayers have exactly 1 audited row; 12 have more than 1 (all exactly 2, i.e. 24 rows).
3. **Maximum audited rows per taxpayer:** 2.
4. **Any taxpayer in more than one fold:** yes.
5. **Spanning taxpayers (original fold seed 20260819):** 10 taxpayers, 20 audited rows = 0.85% of 2,360; each spans exactly 2 folds. The other 2 two-row taxpayers happen to sit in a single fold.
6. **Original validated seed 20260819:** the frozen B1 run and B3.6 fold seed 20260819 give identical counts (10 / 20 / 0.85%).
7. **All five B3.6 fold seeds:**

| Fold seed | Taxpayers spanning folds | Affected rows | % of 2,360 |
|---|---:|---:|---:|
| 20260819 | 10 | 20 | 0.85% |
| 20260820 | 8 | 16 | 0.68% |
| 20260821 | 8 | 16 | 0.68% |
| 20260822 | 11 | 22 | 0.93% |
| 20260823 | 8 | 16 | 0.68% |

The data facts (2,348 / 2,336 / 12 / max 2) are the same in every run; the spanning count is consistent in size (8-11 taxpayers, 0.68-0.93% of rows) but the specific taxpayers vary with the seed. All 12 two-row taxpayers have both rows in the same client (state), and none has more than one positive audited row.
8. **What `balanced_audit_folds` groups by:** `taxsyn_fl/folds.py` groups by **client (state) only**, then by the observed label within the client (positives shuffled and spread round-robin, negatives placed in the least-populated fold). The unit assigned is the **row**; `tax_unit_id` is never used. In `pipeline.py` the function receives the audited rows with `client_id` and `observed_positive_gap` only.
9. **Entity-level leakage concern:** see below.

## Which guarantee the implementation provides
**ROW-LEVEL OOF.** An audited row is scored by the teacher that did not train on that exact row (`assemble_base_scores` takes teacher f's score for fold f; asserted and validated in B1/B3.6). It does **not** provide entity-level OOF: for the 10 spanning taxpayers (seed 20260819) the teacher scoring one row was trained on the same taxpayer's other-year audited row, including its label and (through lags) overlapping history features. Unaudited rows are not affected in this way (no teacher trains on them).

## Assessment
- Scope is tiny: at most 22 of 2,360 audited rows (0.93%) in any tested assignment, and no taxpayer has two positive audited rows. A leaked partner row could therefore inform at most a held-out row from a taxpayer with a different observed label or shared history features, not a duplicated positive.
- Direction: any effect would mildly optimistic-bias the OOF base score for those rows, which are ~1% of the audited rows and ~0.005% of the 400,000 training rows used by the student. The B3.6 fold-to-fold differences (AUPRC std 0.0099) arise with 16-22 affected rows in every assignment, so this overlap cannot explain the observed variation or the Direct comparison in any way I can establish; I did not measure its effect.
- **Scientific concern: LOW.** Row-level OOF is a correct description of what B1-B3.6 did, and the paper should say row-level, not entity-level.

## Recommendation
**Documentation only.** State in the Methods/limitations that cross-fitting is row-level and that 10-11 of 2,348 audited taxpayers (about 0.4-0.5%) have rows in two folds. A grouped-by-taxpayer fold ablation is optional and low priority (a cheap robustness row if the paper wants it, requiring a new fold function and a new phase; no redesign is warranted). The main tracker was not modified because nothing here changes the interpretation of B1 or B3.6.
