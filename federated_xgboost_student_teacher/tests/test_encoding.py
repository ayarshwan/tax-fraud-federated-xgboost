import numpy as np
import pandas as pd

from taxsyn_fl.encoding import encode_frame, fit_category_maps


def test_fit_category_maps_only_covers_categorical_columns():
    df = pd.DataFrame({"state": ["CA", "TX", "CA"], "amount": [1.0, 2.0, 3.0]})
    maps = fit_category_maps(df, ["state", "amount"])
    assert set(maps.keys()) == {"state"}
    assert maps["state"] == {"CA": 0, "TX": 1}


def test_encode_frame_maps_categoricals_and_coerces_numerics():
    train = pd.DataFrame({"state": ["CA", "TX"], "amount": [1.0, 2.0]})
    maps = fit_category_maps(train, ["state", "amount"])
    X, maps_out = encode_frame(train, ["state", "amount"], maps)
    assert X.dtype == np.float32
    assert X.shape == (2, 2)
    np.testing.assert_array_equal(X[:, 0], [0.0, 1.0])
    np.testing.assert_array_equal(X[:, 1], [1.0, 2.0])
    assert maps_out is maps


def test_encode_frame_maps_unseen_category_to_negative_one():
    train = pd.DataFrame({"state": ["CA", "TX"]})
    maps = fit_category_maps(train, ["state"])
    test = pd.DataFrame({"state": ["CA", "NY"]})  # NY was never seen at fit time
    X, _ = encode_frame(test, ["state"], maps)
    assert X[0, 0] == 0.0
    assert X[1, 0] == -1.0


def test_encode_frame_fills_missing_numeric_values_with_zero():
    # an empty/falsy maps dict is treated as "not fitted yet" and triggers auto-fit (`maps or
    # fit_category_maps(...)`), so a non-empty dict is required to keep a genuinely numeric
    # column out of the categorical path.
    df = pd.DataFrame({"amount": [1.0, np.nan, 3.5], "unused": ["x", "y", "z"]})
    maps = fit_category_maps(df, ["unused"])
    X, _ = encode_frame(df, ["amount"], maps)
    np.testing.assert_array_equal(X[:, 0], [1.0, 0.0, 3.5])
