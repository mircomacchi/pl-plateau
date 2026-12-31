"""Describe each lifter before every meet: how long the stall is and what is known."""

import polars as pl

START = pl.date(2012, 1, 1)


def add_states(meets, score="total"):
    """One row per meet after the first valid total, with the state before that meet.

    `score` is the column used for the record: "total" (kg) or "Dots".
    """
    lifter = "Name"
    df = meets.sort([lifter, "Date"]).with_columns(pl.when(pl.col("total").is_not_null()).then(pl.col(score)).alias("score"))
    df = df.with_columns(
        pl.int_range(pl.len()).over(lifter).alias("meet_no"),
        pl.col("score").cum_max().shift(1).forward_fill().over(lifter).alias("best"),
        pl.col("Date").first().over(lifter).alias("first_date"),
        pl.col("Date").shift(1).over(lifter).alias("last_date"),
        pl.col("score").shift(1).over(lifter).alias("last_score"),
        pl.col("score").forward_fill().shift(1).over(lifter).alias("last_valid"),
    )
    # A new best: the first valid total sets it, later ones must be higher.
    df = df.with_columns(
        (pl.col("score") > pl.col("best")).fill_null(False).alias("pr"),
        (pl.col("score").is_not_null() & (pl.col("best").is_null() | (pl.col("score") > pl.col("best")))).alias("sets_best"),
    )
    df = df.with_columns(
        pl.when("sets_best").then(pl.col("meet_no")).forward_fill().shift(1).over(lifter).alias("best_no"),
        pl.when("sets_best").then(pl.col("Date")).forward_fill().shift(1).over(lifter).alias("best_date"),
        pl.when("sets_best").then(pl.col("Dots")).forward_fill().shift(1).over(lifter).alias("best_dots"),
        pl.when("pr").then(pl.col("score") / pl.col("best") - 1).forward_fill().shift(1).over(lifter).alias("last_gain"),
        pl.col("pr").cum_sum().shift(1).over(lifter).alias("prs_before"),
    )
    return (
        df.filter(pl.col("best").is_not_null())
        .with_columns(
            (pl.col("meet_no") - 1 - pl.col("best_no")).alias("stall"),
            ((pl.col("last_date") - pl.col("best_date")).dt.total_days() / 30.44).alias("stall_months"),
            ((pl.col("Date") - pl.col("last_date")).dt.total_days() / 30.44).alias("gap_months"),
            ((pl.col("last_date") - pl.col("first_date")).dt.total_days() / 365.25).alias("years"),
            (100 * (pl.col("last_valid") / pl.col("best") - 1)).alias("last_vs_best"),
            pl.col("last_score").is_null().alias("last_bomb"),
            (pl.col("Tested") == "Yes").fill_null(False).alias("tested"),
        )
        .filter(pl.col("Date") >= START)
    )


FUTURE = pl.date(2100, 1, 1)


def with_next_step(meets):
    """Also describe each lifter after their last meet, to see who does not compete again."""
    last = (
        meets.group_by("Name")
        .agg(pl.col("Sex").first(), pl.col("birth_year").first())
        .with_columns(FUTURE.alias("Date"), pl.lit("last").alias("MeetName"))
    )
    every = pl.concat([meets, last], how="diagonal_relaxed")
    age_now = (pl.col("last_date").dt.year() - pl.col("birth_year")).alias("age")
    return add_states(every).with_columns((pl.col("Date") < FUTURE).alias("competes"), age_now)
