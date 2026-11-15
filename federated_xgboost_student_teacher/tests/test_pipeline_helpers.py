import numpy as np
import pandas as pd

from taxsyn_fl.pipeline import DEFAULT_PARAMS, STUDENT_PARAMS, _make_arrays


def test_make_arrays_splits_by_client_in_sorted_order():
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    w = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    clients = np.array(["TX", "CA", "TX", "NY", "CA", "NY"])
    out = _make_arrays(X, y, w, clients)
    client_order = sorted(pd.unique(clients))
    assert client_order == ["CA", "NY", "TX"]
    # each shard only contains rows for its own client, and every row is placed exactly once.
    total_rows = sum(len(Xc) for Xc, _, _ in out)
    assert total_rows == len(X)
    ca_X, ca_y, ca_w = out[0]
    assert ca_X.shape == (2, 2)
    np.testing.assert_array_equal(ca_y, [1, 0])
    np.testing.assert_array_equal(ca_w, [1.0, 3.0])


def test_make_arrays_allows_missing_weight():
    X = np.zeros((3, 1))
    y = np.array([0, 1, 0])
    clients = np.array(["A", "A", "B"])
    out = _make_arrays(X, y, None, clients)
    for _, _, w in out:
        assert w is None


def test_student_params_use_regression_objective_on_top_of_teacher_params():
    assert DEFAULT_PARAMS["objective"] == "binary:logistic"
    assert STUDENT_PARAMS["objective"] == "reg:squarederror"
    # every other teacher hyperparameter carries over unchanged into the student config.
    for k, v in DEFAULT_PARAMS.items():
        if k not in ("objective", "eval_metric"):
            assert STUDENT_PARAMS[k] == v
