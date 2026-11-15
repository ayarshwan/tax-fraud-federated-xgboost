# TaxSyn release: production_100k_v21

- Tax units: 100,000
- Person/tax-unit years: 700,000
- Years: 2019–2025
- States: CA, FL, IL, NY, TX
- Latent intentional noncompliance rate: 1.589%
- Rows with positive true tax gap: 2.660%
- Audit selection rate: 0.635%
- Validation: PASS
- Authoritative release: False

## Label semantics

The complete synthetic ground truth is available for each tax-unit-year. Audit-observed labels are
selection-biased and must not be substituted for latent population truth. Intent, accidental error,
nonfiling, underreporting, underpayment, selection, detection, and dollar gap are distinct outcomes.

## Limitations

The federal tax layer uses pinned Tax-Calculator and mature IRS SOI targets through 2022.
Tax years 2023–2025 are explicitly projected, so the complete seven-year panel is a validated
research release rather than a fully administrative-certified population. See `manifest.json`
for exact lineage, limitations, and hashes.
