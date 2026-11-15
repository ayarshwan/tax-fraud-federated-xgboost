# Methodology and evidence boundary

TaxSyn V2 is a transparent hybrid dynamic microsimulation. ACS PUMS initializes the population;
annual hazard/transition models propagate tax units; explicit economic dependencies generate truth;
Tax-Calculator produces correct federal returns; behavioral mechanisms produce reported returns;
and separate audit-selection and detection models produce censored observations.

IRS SOI state × AGI cells, filing-status margins, and line-item totals calibrate 2019–2022.
Tax years 2023–2025 are explicit projections from the bundled last mature administrative year.
The release is therefore `authoritative_release=false` even when every validation gate passes.

Complete simulator truth exists at `tax_unit_id × tax_year` in `labels_latent`. This includes
intent, accidental error, nonfiling, underreporting, underpayment, and dollar tax-gap components.
It is a research ground truth under the simulator, not an observed allegation. `labels_observed`
contains only selected audit outcomes and censors unaudited units.

Neural generators are not part of the production path. They may be evaluated for stochastic root
variables or residual uncertainty only and cannot replace tax rules, accounting identities,
relationship constraints, outcome semantics, or audit-selection separation. Admission requires
zero hard-constraint regressions and improvement over the transparent baseline.
