import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pl_plateau import model as M
from pl_plateau.clean import ambiguous_names, drop_token_meets, one_row_per_day
from pl_plateau.states import add_states
from pl_plateau.survival import episodes, kaplan_meier


def meets(totals, name="A", start=2015):
    rows = []
    for i, t in enumerate(totals):
        rows.append(
            {
                "Name": name,
                "Sex": "M",
                "Date": dt.date(start + i, 6, 1),
                "total": t,
                "Dots": None if t is None else t / 2.0,
                "age": 25.0 + i,
                "Tested": "Yes",
                "Best3SquatKg": 200.0,
                "Best3BenchKg": 100.0,
                "Best3DeadliftKg": 250.0,
            }
        )
    return pl.DataFrame(rows, schema_overrides={"total": pl.Float64, "Dots": pl.Float64})


def test_stall_and_pr_by_hand():
    st = add_states(meets([500.0, 510.0, 505.0, None, 510.0, 512.5]))
    assert st["pr"].to_list() == [True, False, False, False, True]
    assert st["stall"].to_list() == [0, 0, 1, 2, 3]
    assert st["best"].to_list() == [500.0, 510.0, 510.0, 510.0, 510.0]
    assert st["last_bomb"].to_list() == [False, False, False, True, False]
    assert st["last_vs_best"].to_list()[2] == pytest.approx(100 * (505 / 510 - 1))


def test_first_valid_total_is_not_a_pr():
    st = add_states(meets([None, 400.0, 410.0]))
    assert st.height == 1 and st["pr"].to_list() == [True]


def test_episodes_count_meets_until_pr_or_end():
    df = pl.concat([meets([500.0, 490.0, 495.0, 505.0]), meets([500.0, 490.0, 480.0], name="B")])
    ep = episodes(add_states(df), 1)
    assert ep["time"].to_list() == [2, 1] and ep["event"].to_list() == [True, False]


def test_kaplan_meier_by_hand():
    est = kaplan_meier([1, 1, 2, 2], [True, False, True, False])
    assert est == pytest.approx([0.25, 1 - 0.75 * 0.5, 1 - 0.75 * 0.5])


def test_cleaning_rules():
    base = {"Federation": "X", "MeetName": "Open", "Age": 30.0, "Sex": "M", "BodyweightKg": 90.0}
    df = pl.DataFrame(
        [
            {"Name": "Two ages", "Date": dt.date(2020, 1, 1), "total": 500.0, **base},
            {"Name": "Two ages", "Date": dt.date(2021, 1, 1), "total": 500.0, **base, "Age": 45.0},
            {"Name": "Two meets", "Date": dt.date(2020, 1, 1), "total": 500.0, **base},
            {"Name": "Two meets", "Date": dt.date(2020, 1, 1), "total": 400.0, **base, "MeetName": "Cup"},
            {"Name": "Fine", "Date": dt.date(2020, 1, 1), "total": 500.0, **base},
            {"Name": "Fine", "Date": dt.date(2020, 1, 1), "total": 520.0, **base},
        ]
    )
    assert sorted(ambiguous_names(df)["Name"]) == ["Two ages", "Two meets"]
    assert one_row_per_day(df.filter(pl.col("Name") == "Fine"))["total"].to_list() == [520.0]


def test_token_meets_are_dropped():
    df = meets([550.0, 400.0, 560.0]).with_columns(pl.Series("Best3SquatKg", [200.0, 60.0, 205.0]))
    assert drop_token_meets(df)["total"].to_list() == [550.0, 560.0]


def test_model_recovers_a_known_rate():
    rng = np.random.default_rng(0)
    n = 20000
    df = pd.DataFrame(
        {
            "stall": rng.integers(0, 5, n),
            "stall_months": rng.uniform(0, 40, n),
            "last_vs_best": -rng.uniform(0, 12, n),
            "last_bomb": False,
            "gap_months": rng.uniform(2, 20, n),
            "age": rng.uniform(16, 60, n),
            "years": rng.uniform(0, 8, n),
            "best_dots": rng.uniform(250, 500, n),
            "male": rng.integers(0, 2, n).astype(float),
            "meet_no": rng.integers(1, 15, n),
        }
    )
    p = 1 / (1 + np.exp(-(1 - 0.2 * np.clip(-df["last_vs_best"], 0, 5))))
    df["pr"] = rng.random(n) < p
    assert np.abs(M.predict_logistic(M.fit_logistic(df), df) - p).mean() < 0.03


def test_a_first_total_is_kept_apart_from_a_real_pr():
    st = add_states(meets([500.0, 510.0, 505.0]))
    assert episodes(st, 0, first=True)["event"].to_list() == [True]
    assert episodes(st, 0, first=False)["event"].to_list() == [False]


def test_an_episode_starts_only_at_the_given_length():
    st = add_states(meets([500.0] + [490.0] * 7))
    assert episodes(st, 5)["time"].to_list() == [2]
    assert episodes(st.filter(pl.col("stall") >= 6), 5).height == 0


def test_later_meets_count_only_while_there_is_no_pr():
    df = M.add_horizons(M.frame(add_states(meets([500.0, 490.0, 510.0, 505.0]))))
    assert df["risk_1"].tolist() == [True, True, True]
    assert df["risk_2"].tolist() == [True, False, False]
    assert df["risk_3"].tolist() == [False, False, False]


def test_models_never_see_the_test_years(monkeypatch):
    seen = []
    monkeypatch.setattr(M, "fit_logistic", lambda use, target: seen.append((use, target)))
    df = M.add_horizons(M.frame(add_states(meets([500.0] + [490.0] * 6, start=2020))))
    M.fit_horizons(df)
    for step, (use, _) in enumerate(seen, 1):
        assert (use[f"date_{step}"] < pd.Timestamp(M.SPLIT)).all()
    train, test = M.split(df)
    assert train["Date"].max() < pd.Timestamp(M.SPLIT) <= test["Date"].min()


def test_chance_within_three_meets_combines_the_single_chances(monkeypatch):
    monkeypatch.setattr(M, "predict_logistic", lambda p, df: np.full(len(df), p))
    assert M.within([0.5, 0.4, 0.2], pd.DataFrame(index=[0]))[0] == pytest.approx([0.5, 0.7, 0.76])
