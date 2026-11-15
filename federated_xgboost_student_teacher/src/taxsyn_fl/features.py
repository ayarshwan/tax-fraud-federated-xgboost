from __future__ import annotations

CONTEXT = [
    "tax_year", "state", "age", "filing_status", "dependents", "employed", "homeowner",
]
REPORTED_IDENTITY = ["filed_return", "reported_filing_status", "reported_dependents"]
REPORTED_AMOUNTS = [
    "reported_wages", "reported_business_income", "reported_farm_income",
    "reported_investment_income", "reported_interest_income", "reported_dividend_income",
    "reported_capital_gains", "reported_rental_income", "reported_retirement_income",
    "reported_unemployment_income", "reported_other_income", "reported_pass_through_other_income",
    "reported_ordinary_loss", "reported_itemized_deductions", "reported_gross_income",
    "reported_adjusted_gross_income", "reported_deduction", "reported_itemized_deduction_used",
    "reported_taxable_income", "reported_regular_income_tax", "reported_self_employment_tax",
    "reported_nonrefundable_credits", "reported_refundable_credits", "reported_credits",
    "reported_net_income_tax", "reported_income_tax_after_credits", "reported_total_tax",
    "reported_other_taxes_excluded_from_iitax",
]
SCHEDULE_FLAGS = [
    "form_1040", "schedule_a", "schedule_c", "schedule_d", "schedule_e", "schedule_f",
    "schedule_1", "schedule_b", "schedule_se", "schedule_2", "schedule_3",
]
DOCS_PAYMENTS = [
    "observed_document_count", "observed_document_total", "true_withholding",
    "true_estimated_payments", "true_refundable_credit_payments",
]
FULL54 = CONTEXT + REPORTED_IDENTITY + REPORTED_AMOUNTS + SCHEDULE_FLAGS + DOCS_PAYMENTS
MONETARY_FOR_DELTAS = REPORTED_AMOUNTS + [
    "observed_document_total", "true_withholding", "true_estimated_payments",
    "true_refundable_credit_payments",
]
CATEGORICAL_BASE = {"state", "filing_status", "reported_filing_status"}

FORBIDDEN = (
    "latent_noncompliance", "accidental_error", "noncompliance_mechanism",
    "true_tax_gap", "audit_selected", "issue_detected", "detected_additional_tax",
    "civil_fraud_penalty", "noncompliance_episode", "intent_transition",
)

def validate_predictors(cols: list[str]) -> None:
    bad = [c for c in cols if any(p in c.lower() for p in FORBIDDEN)]
    if bad:
        raise ValueError(f"Forbidden target/audit fields in predictors: {bad}")
    if "tax_unit_id" in cols:
        raise ValueError("tax_unit_id cannot be a predictor")
