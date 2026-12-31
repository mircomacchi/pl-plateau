"""Run the whole analysis: python -m pl_plateau.report DATA [--out results]"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from . import model as M
from .clean import clean
from .states import START, add_states, with_next_step
from .survival import episodes, kaplan_meier, km_with_interval

# Label, meets without a PR, and whether the best is the first total (True) or a real PR (False).
STARTS = [("First total", 0, True), ("0", 0, False), *[(str(k), k, None) for k in range(1, 6)]]


def stall_table(states, label="Main", draws=300):
    rows = []
    for name, k, first in STARTS:
        ep = episodes(states, k, first)
        est, low, high = km_with_interval(ep, draws=draws)
        for m in range(3):
            rows.append(
                {
                    "analysis": label,
                    "stall": name,
                    "within_meets": m + 1,
                    "stalls": ep.height,
                    "lifters": ep["Name"].n_unique(),
                    "pr": 100 * est[m],
                    "low": 100 * low[m],
                    "high": 100 * high[m],
                }
            )
    return rows


def continuing(meets):
    """Who competes again within two years, and the PR rate with weights for those who do not."""
    st = with_next_step(meets)
    end = meets["Date"].max()
    st = st.filter(((pl.lit(end) - pl.col("last_date")).dt.total_days() >= 730) & (pl.col("last_date") >= START)).with_columns(
        (pl.col("competes") & ((pl.col("Date") - pl.col("last_date")).dt.total_days() <= 730)).alias("again")
    )
    df = M.frame(st.with_columns(pl.lit(6.0).alias("gap_months")))
    df["again"] = st["again"].to_numpy()
    model = M.fit_logistic(df, "again")
    df["w"] = 1 / np.clip(M.predict_logistic(model, df), 0.05, 1)
    df = df[df["stall"] <= 5].copy()
    df["group"] = np.where((df["stall"] == 0) & (df["prs_before"].fillna(0) == 0), "First total", df["stall"].astype(str))
    seen = df[df["again"]]
    out = pd.DataFrame(
        {
            "stalls": df.groupby("group").size(),
            "again_pct": 100 * df.groupby("group")["again"].mean(),
            "pr_next_pct": 100 * seen.groupby("group")["pr"].mean(),
            "pr_next_weighted_pct": 100 * seen.groupby("group").apply(lambda g: np.average(g["pr"], weights=g["w"]), include_groups=False),
        }
    )
    return out.reset_index(names="stall")


def by_distance(states):
    """PR rate at the next meet by length of the stall and by how far the last total was from the best."""
    far = pl.col("last_vs_best").neg()
    df = states.filter((pl.col("stall") >= 1) & ~pl.col("last_bomb")).with_columns(
        pl.when(far <= 2)
        .then(pl.lit("0 to 2%"))
        .when(far <= 5)
        .then(pl.lit("2 to 5%"))
        .when(far <= 10)
        .then(pl.lit("5 to 10%"))
        .otherwise(pl.lit("more than 10%"))
        .alias("below_best"),
        pl.when(pl.col("stall") >= 5).then(pl.lit("5+")).otherwise(pl.col("stall").cast(pl.Utf8)).alias("length"),
    )
    return (
        df.group_by(["length", "below_best"])
        .agg(pl.len().alias("meets"), (100 * pl.col("pr").mean()).alias("pr_next_pct"))
        .sort(["length", "below_best"])
        .to_pandas()
    )


def forecast(states):
    df = M.frame(states)
    train, test = M.split(df)
    pred, _ = M.predictions(train, test)
    y, names = test["pr"].to_numpy(), test["Name"].to_numpy()
    score = pd.DataFrame({n: M.scores(y, p) for n, p in pred.items()}).T.rename_axis("method").reset_index()
    diffs = [
        {
            "comparison": f"Logistic model minus {q}",
            **dict(zip(["difference", "low", "high"], M.loss_difference(y, pred["Logistic model"], pred[q], names, 500))),
        }
        for q in ("Stall length only", "Gradient boosting")
    ]
    in_stall = test["stall"].to_numpy() >= 1
    s = pd.DataFrame({n: M.scores(y[in_stall], p[in_stall]) for n, p in pred.items()}).T.rename_axis("method").reset_index()
    return score, pd.DataFrame(diffs), M.calibration(y, pred["Logistic model"]), s


def forecast_three(states):
    """Test the forecast for three meets on states from 2024 on, and fit the final model."""
    df = M.add_horizons(M.frame(states))
    test = df[df["Date"] >= pd.Timestamp(M.SPLIT)]
    p = M.within(M.fit_horizons(df), test)[:, 2]
    time = np.select(
        [
            test["pr_1"] == True,
            (test["pr_2"] == True) & test["risk_2"],
            (test["pr_3"] == True) & test["risk_3"],
        ],
        [1, 2, 3],
        0,
    )
    event = time > 0
    followed = test["risk_1"].astype(int) + test["risk_2"].astype(int) + test["risk_3"].astype(int)
    time = np.where(event, time, followed)
    bins = pd.qcut(p, 10, labels=False)
    cal = pd.DataFrame(
        [
            {
                "states": int((bins == b).sum()),
                "predicted": p[bins == b].mean(),
                "observed": kaplan_meier(time[bins == b], event[bins == b])[2],
            }
            for b in range(10)
        ]
    )
    final = M.fit_horizons(df, before="2100-01-01")
    return cal, [{"intercept": i, "coef": c.to_dict()} for c, i in final]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    meets, steps = clean(a.data)
    states = add_states(meets)
    ages = meets.filter(pl.col("Age").is_not_null())
    checks = [
        (add_states(ages), "Only meets with a recorded age"),
        (states.filter(pl.col("tested")), "Only drug-tested meets"),
        (add_states(meets, "Dots"), "PR in Dots"),
    ]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        main_job = pool.submit(stall_table, states)
        check_jobs = [pool.submit(stall_table, s, label, 100) for s, label in checks]
        again_job, one_job, three_job = pool.submit(continuing, meets), pool.submit(forecast, states), pool.submit(forecast_three, states)
        tables = {
            "cleaning": steps.to_pandas(),
            "stalls": pd.DataFrame(main_job.result()),
            "checks": pd.DataFrame([r for j in check_jobs for r in j.result()]),
            "competing_again": again_job.result(),
            "by_distance": by_distance(states),
        }
        tables["forecast"], tables["forecast_difference"], tables["calibration"], tables["forecast_in_stall"] = one_job.result()
        tables["calibration_three_meets"], final = three_job.result()
    for name, t in tables.items():
        t.round(4).to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n", t.round(4).to_string(index=False))
    (out / "model.json").write_text(json.dumps(final, indent=1))
    average = {r["stall"]: r["pr"] for _, r in tables["stalls"][tables["stalls"].within_meets == 1].iterrows()}
    # The calculator groups every meet from the fifth on, so it needs the rate over all of them.
    del average["5"]
    average["5+"] = 100 * states.filter(pl.col("stall") >= 5)["pr"].mean()
    print("\nAverage shown in the calculator:", {k: round(v, 1) for k, v in average.items()})
    web = Path("web/data.js")
    if web.parent.is_dir():
        web.write_text(f"// Written by pl_plateau.report\nconst MODEL = {json.dumps(final)};\nconst AVERAGE = {json.dumps(average)};\n")


if __name__ == "__main__":
    main()
