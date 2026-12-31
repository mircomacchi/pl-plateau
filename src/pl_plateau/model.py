"""Probability of a personal record at the next meet, tested on later years."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

SPLIT = "2024-01-01"
AGE_KNOTS = [18, 23, 30, 40, 55]
INPUTS = [
    "stall",
    "stall_months",
    "last_vs_best",
    "last_bomb",
    "gap_months",
    "age",
    "years",
    "best_dots",
    "male",
    "meet_no",
    "prs_before",
    "last_gain",
]


def hinge(x, knots):
    return {f"h{k}": np.clip(x - k, 0, None) for k in knots}


def design(df):
    """Features of the logistic model. Every term can be computed by hand in the web page."""
    age = df["age"].fillna(26.0).clip(13, 80)
    k = df["stall"].clip(0, 10)
    out = {
        "stall_1": (k >= 1),
        "stall_2": (k >= 2),
        "stall_3": (k >= 3),
        "stall_more": np.clip(k - 3, 0, None),
        "log_stall_months": np.log1p(df["stall_months"].clip(0, 120)),
        "below_5": np.clip(-df["last_vs_best"], 0, 5),
        "below_5_15": np.clip(-df["last_vs_best"] - 5, 0, 10),
        "below_15": np.clip(-df["last_vs_best"] - 15, 0, 15),
        "last_bomb": df["last_bomb"],
        "log_gap": np.log(df["gap_months"].clip(0.5, 60)),
        "log_gap_sq": np.log(df["gap_months"].clip(0.5, 60)) ** 2,
        "long_gap": np.clip(np.log(df["gap_months"].clip(0.5, 60)) - np.log(12), 0, None),
        "age_missing": df["age"].isna(),
        "age": age - 13,
        **{f"age_{n}": v for n, v in hinge(age, AGE_KNOTS).items()},
        "log_years": np.log1p(df["years"].clip(0, 30)),
        "log_meets": np.log(df["meet_no"].clip(1, 60)),
        "dots": (df["best_dots"].clip(100, 650) - 350) / 100,
        "dots_sq": ((df["best_dots"].clip(100, 650) - 350) / 100) ** 2,
        "male": df["male"],
        "male_dots": df["male"] * (df["best_dots"].clip(100, 650) - 350) / 100,
    }
    return pd.DataFrame({n: np.asarray(v, dtype=float) for n, v in out.items()}, index=df.index)


def frame(states):
    df = states.select(
        "Name",
        "Date",
        "pr",
        "stall",
        "stall_months",
        "last_vs_best",
        "last_bomb",
        "gap_months",
        "age",
        "years",
        "best_dots",
        "Sex",
        "meet_no",
        "prs_before",
        "last_gain",
        "tested",
    ).to_pandas()
    df["male"] = (df.pop("Sex") == "M").astype(float)
    df["best_dots"] = df["best_dots"].fillna(df["best_dots"].median())
    return df


def split(df):
    test = df["Date"] >= pd.Timestamp(SPLIT)
    return df[~test], df[test]


def fit_logistic(train, target="pr"):
    x = design(train)
    mean, sd = x.mean(), x.std().replace(0, 1)
    fit = LogisticRegression(max_iter=500).fit((x - mean) / sd, train[target])
    coef = pd.Series(fit.coef_[0] / sd.to_numpy(), index=x.columns)
    return coef, float(fit.intercept_[0] - (coef * mean).sum())


def predict_logistic(model, df):
    coef, intercept = model
    return 1 / (1 + np.exp(-(design(df)[coef.index] @ coef + intercept).to_numpy()))


def predictions(train, test):
    """Predicted probabilities on the test years for each method."""
    by_stall = train.groupby(train["stall"].clip(0, 8))["pr"].mean()
    boost = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)
    boost.fit(train[INPUTS].astype(float), train["pr"])
    model = fit_logistic(train)
    return {
        "Constant rate": np.full(len(test), train["pr"].mean()),
        "Stall length only": test["stall"].clip(0, 8).map(by_stall).to_numpy(),
        "Logistic model": predict_logistic(model, test),
        "Gradient boosting": boost.predict_proba(test[INPUTS].astype(float))[:, 1],
    }, model


def scores(y, p):
    return {
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p) if np.ptp(p) > 0 else 0.5,
        "mean_predicted": p.mean(),
        "observed": y.mean(),
    }


def loss_difference(y, p, q, names, draws=1000, seed=0):
    """Log loss of p minus log loss of q, with a 95% bootstrap interval by lifter."""

    def loss(z):
        return -np.where(y, np.log(z), np.log1p(-z))

    codes = np.unique(names, return_inverse=True)[1]
    diff, n = np.bincount(codes, loss(p) - loss(q)), np.bincount(codes)
    rng = np.random.default_rng(seed)
    sims = [(w @ diff) / (w @ n) for w in (rng.poisson(1, len(n)) for _ in range(draws))]
    return diff.sum() / n.sum(), *np.percentile(sims, [2.5, 97.5])


def calibration(y, p, bins=10):
    group = pd.qcut(p, bins, labels=False, duplicates="drop")
    return (
        pd.DataFrame({"y": y, "p": p, "g": group})
        .groupby("g")
        .agg(meets=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index(drop=True)
    )


def add_horizons(df, steps=3):
    """For every state, what happened at the 1st, 2nd and 3rd meet after it while there was no PR."""
    df = df.sort_values(["Name", "Date"])
    by = df.groupby("Name")
    clear = np.ones(len(df), bool)
    for s in range(1, steps + 1):
        pr = by["pr"].shift(-(s - 1))
        df[f"pr_{s}"], df[f"date_{s}"] = pr, by["Date"].shift(-(s - 1))
        df[f"risk_{s}"] = clear & pr.notna().to_numpy()
        clear = clear & (pr == False).to_numpy()
    return df


def fit_horizons(df, before=SPLIT, steps=3):
    """One logistic model per meet ahead, all from what is known now."""
    out = []
    for s in range(1, steps + 1):
        use = df[df[f"risk_{s}"] & (df[f"date_{s}"] < pd.Timestamp(before))]
        out.append(fit_logistic(use.assign(**{f"pr_{s}": use[f"pr_{s}"].astype(int)}), f"pr_{s}"))
    return out


def within(models, df):
    """Probability of a PR within 1, 2, 3 meets, if the lifter keeps competing."""
    miss, out = np.ones(len(df)), []
    for m in models:
        miss = miss * (1 - predict_logistic(m, df))
        out.append(1 - miss)
    return np.column_stack(out)
