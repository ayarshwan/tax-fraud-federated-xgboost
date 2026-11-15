import pytest

from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors


def test_full54_has_no_duplicates_and_expected_count():
    assert len(FULL54) == len(set(FULL54))
    assert len(FULL54) == 54


def test_monetary_for_deltas_is_subset_of_full54_plus_extras():
    # every delta column is either a FULL54 predictor or one of the documented extras
    extras = {"observed_document_total", "true_withholding", "true_estimated_payments", "true_refundable_credit_payments"}
    assert set(MONETARY_FOR_DELTAS) <= set(FULL54) | extras


def test_validate_predictors_accepts_clean_list():
    validate_predictors(["reported_wages", "state", "schedule_a"])


@pytest.mark.parametrize(
    "bad_col",
    ["true_tax_gap_amount", "audit_selected", "observed_issue_detected", "civil_fraud_penalty_amount"],
)
def test_validate_predictors_rejects_forbidden_fields(bad_col):
    with pytest.raises(ValueError, match="Forbidden"):
        validate_predictors(["reported_wages", bad_col])


def test_validate_predictors_rejects_identifier():
    with pytest.raises(ValueError, match="tax_unit_id"):
        validate_predictors(["reported_wages", "tax_unit_id"])
