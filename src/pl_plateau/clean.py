"""Clean raw full power results: one row per lifter and day, namesakes removed."""

import polars as pl

LIFTS = ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]
NUMERIC = LIFTS + ["TotalKg", "BodyweightKg", "Age", "Dots", "Goodlift"]
COLUMNS = [
    "Name",
    "Sex",
    "Event",
    "Equipment",
    "Age",
    "BodyweightKg",
    "WeightClassKg",
    *LIFTS,
    "TotalKg",
    "Place",
    "Dots",
    "Goodlift",
    "Tested",
    "Country",
    "Federation",
    "ParentFederation",
    "Date",
    "MeetCountry",
    "MeetName",
    "Sanctioned",
]


def read_raw(path):
    """Read the official CSV, or a parquet copy of it."""
    if str(path).endswith(".parquet"):
        df = pl.scan_parquet(path)
    else:
        df = pl.scan_csv(path, infer_schema_length=0)
        df = df.with_columns(pl.col("Date").str.to_date())
    return df.select(COLUMNS).with_columns(pl.col(NUMERIC).cast(pl.Float64, strict=False))


def full_power_raw(df):
    """Keep raw squat, bench and deadlift meets that were really contested."""
    return df.filter(
        (pl.col("Event") == "SBD")
        & (pl.col("Equipment") == "Raw")
        & pl.col("Sex").is_in(["M", "F"])
        & (pl.col("Sanctioned") == "Yes")
        & ~pl.col("Place").is_in(["NS", "DD"])
    ).with_columns(pl.when((pl.col("TotalKg") > 0) & (pl.col("Place") != "DQ")).then(pl.col("TotalKg")).alias("total"))


def ambiguous_names(df):
    """Names that seem to belong to more than one person."""
    birth = pl.col("Date").dt.year() - pl.col("Age")
    by_name = df.group_by("Name").agg(
        (pl.col("Sex").n_unique() > 1).alias("two_sexes"),
        ((birth.max() - birth.min()) > 2.5).fill_null(False).alias("two_ages"),
    )
    by_day = df.group_by(["Name", "Date"]).agg(
        ((pl.col("MeetName").n_unique() > 1) | (pl.col("Federation").n_unique() > 1)).alias("two_meets")
    )
    by_day = by_day.group_by("Name").agg(pl.col("two_meets").any())
    return by_name.join(by_day, on="Name").filter(pl.col("two_sexes") | pl.col("two_ages") | pl.col("two_meets"))


def one_row_per_day(df):
    """Lifters entered in several divisions appear more than once: keep the best row."""
    return df.sort(["Name", "Date", "total", "BodyweightKg"], descending=[False, False, True, False], nulls_last=True).unique(
        ["Name", "Date"], keep="first", maintain_order=True
    )


def drop_token_meets(df):
    """Drop meets where a best lift is under half of the earlier best in that lift."""
    df = df.sort(["Name", "Date"])
    token = pl.lit(False)
    for lift in LIFTS:
        earlier = pl.col(lift).clip(0).cum_max().shift(1).forward_fill().over("Name")
        token = token | ((pl.col(lift) > 0) & (pl.col(lift) < 0.5 * earlier)).fill_null(False)
    return df.filter(~(token & pl.col("total").is_not_null()))


def clean(path):
    """Return the clean meets and a table with the rows left after each step."""
    steps = []

    def note(label, df):
        steps.append({"step": label, "rows": df.height, "lifters": df["Name"].n_unique()})
        return df

    df = note("Raw full power results", full_power_raw(read_raw(path)).collect())
    bad = ambiguous_names(df)
    df = note("Without names that mix people", df.join(bad.select("Name"), on="Name", how="anti"))
    df = note("One row per lifter and day", one_row_per_day(df))
    df = note("Without token meets", drop_token_meets(df))
    birth = (pl.col("Date").dt.year() - pl.col("Age")).median().over("Name")
    df = df.with_columns(birth.alias("birth_year")).with_columns((pl.col("Date").dt.year() - pl.col("birth_year")).alias("age"))
    return df.sort(["Name", "Date"]), pl.DataFrame(steps)
