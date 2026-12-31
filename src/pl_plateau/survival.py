"""Kaplan-Meier: how many more meets until a personal record, from a stall of k meets."""

import numpy as np
import polars as pl


def episodes(states, k, first=None):
    """One row per stall that reached k meets: meets until the PR, or until the last meet.

    With `first` set, keep only lifters whose best is their first total (True) or a real PR (False).
    """
    if first is not None:
        states = states.filter((pl.col("prs_before").fill_null(0) == 0) == first)
    df = states.sort(["Name", "Date"]).select("Name", "meet_no", "best_no", "stall", "pr", "last_date", "years", "Sex")
    # A stall of length s before a meet: the lifter already did s meets without a PR.
    start = df.filter(pl.col("stall") == k)
    ep = start.group_by(["Name", "best_no"]).agg(
        pl.col("stall").min().alias("start_stall"), pl.col("years").min().alias("years"), pl.col("Sex").first()
    )
    rest = df.join(ep.select("Name", "best_no", "start_stall"), on=["Name", "best_no"]).filter(pl.col("stall") >= pl.col("start_stall"))
    times = rest.group_by(["Name", "best_no"]).agg(pl.len().alias("time"), pl.col("pr").any().alias("event"))
    return ep.join(times, on=["Name", "best_no"]).sort(["Name", "best_no"])


def kaplan_meier(time, event, weight=None, horizon=3):
    """Probability of a PR within 1..horizon meets."""
    time, event = np.asarray(time), np.asarray(event, dtype=bool)
    weight = np.ones(len(time)) if weight is None else np.asarray(weight, dtype=float)
    alive, out = 1.0, []
    for m in range(1, horizon + 1):
        at_risk = weight[time >= m].sum()
        hit = weight[(time == m) & event].sum()
        alive *= 1 - (hit / at_risk if at_risk else 0)
        out.append(1 - alive)
    return np.array(out)


def km_with_interval(ep, horizon=3, draws=300, seed=0):
    """Estimates with a 95% bootstrap interval, drawing lifters and not stalls."""
    rng = np.random.default_rng(seed)
    time, event = ep["time"].to_numpy(), ep["event"].to_numpy()
    codes = np.unique(ep["Name"].to_numpy(), return_inverse=True)[1]
    est = kaplan_meier(time, event, horizon=horizon)
    sims = []
    for _ in range(draws):
        w = rng.poisson(1, codes.max() + 1)[codes]
        sims.append(kaplan_meier(time, event, w, horizon))
    low, high = np.percentile(sims, [2.5, 97.5], axis=0)
    return est, low, high
