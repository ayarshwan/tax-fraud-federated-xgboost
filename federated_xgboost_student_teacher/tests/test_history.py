import pandas as pd

from taxsyn_fl.history import add_causal_history


def make_panel():
    rows = []
    for u in ["a", "b"]:
        for y in [2019, 2020, 2021]:
            rows.append(
                {
                    "tax_unit_id": u,
                    "tax_year": y,
                    "state": "CA",
                    "reported_wages": (1 if u == "a" else 10) * (y - 2018),
                }
            )
    return pd.DataFrame(rows)


def test_causal_history_lag_and_delta_boundaries():
    out, cols = add_causal_history(make_panel(), ["state", "reported_wages"], ["reported_wages"])
    assert cols == [
        "state",
        "reported_wages",
        "state__lag1",
        "reported_wages__lag1",
        "reported_wages__delta1",
        "history_length",
    ]
    a = out[out.tax_unit_id == "a"].sort_values("tax_year")
    b = out[out.tax_unit_id == "b"].sort_values("tax_year")
    # first year of each entity has no history: numeric lag is 0, categorical lag is a sentinel,
    # and history_length is 0.
    assert a.iloc[0]["reported_wages__lag1"] == 0
    assert a.iloc[0]["state__lag1"] == "__NO_HISTORY__"
    assert a.iloc[0]["history_length"] == 0
    # later years carry the true prior-year value and a nonzero history length.
    assert a.iloc[1]["reported_wages__lag1"] == 1
    assert a.iloc[1]["reported_wages__delta1"] == 1
    assert a.iloc[1]["history_length"] == 1
    assert b.iloc[1]["reported_wages__lag1"] == 10
    # history_length is clipped at the lag (1), not the running count.
    assert a.iloc[2]["history_length"] == 1


def test_causal_history_never_crosses_entities():
    out, _ = add_causal_history(make_panel(), ["reported_wages"], ["reported_wages"])
    b_first = out[(out.tax_unit_id == "b") & (out.tax_year == 2019)].iloc[0]
    # b's first row must not see a's last value even though a sorts before b.
    assert b_first["reported_wages__lag1"] == 0
