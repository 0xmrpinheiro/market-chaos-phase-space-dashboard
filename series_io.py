"""Read one series from a CSV file: a date column and one value column.

No Streamlit here, so every rule can be tested on its own. Problems raise
``SeriesError`` with a message meant for the person who made the file.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


MAX_UPLOAD_MB = 5  # keep in step with server.maxUploadSize in .streamlit/config.toml
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = 50_000
MIN_VALUES = 120  # the metrics need this many values after the transform

TRANSFORMS = ("as is", "log returns", "first differences")
DATE_NAMES = ("date", "datetime", "timestamp", "time", "day")
PRICE_NAMES = ("close", "adj close", "adj_close", "price")
SEPARATORS = (",", ";", "\t", "|")


class SeriesError(ValueError):
    """The file cannot be used; the message says why in plain words."""


@dataclass
class Series:
    """A cleaned, sorted series and what was done to get it."""

    dates: pd.DatetimeIndex
    values: np.ndarray
    transform: str
    column: str
    notes: list[str] = field(default_factory=list)


def read_csv(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes into a table of strings, within the size limits."""
    if len(data) > MAX_BYTES:
        raise SeriesError(
            f"The file is {len(data) / 1024 / 1024:.1f} MB. The limit is {MAX_UPLOAD_MB} MB."
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SeriesError("The file is not UTF-8 text. Save it as CSV (UTF-8) and try again.")
    if not text.strip():
        raise SeriesError("The file is empty.")
    # The separator is the comma, semicolon, tab or bar used most in the header.
    header = text.lstrip().splitlines()[0]
    sep = max(SEPARATORS, key=header.count)
    if header.count(sep) == 0:
        raise SeriesError(
            "Found only one column. The file needs a date column and a value column, "
            "with a header row, for example: date,close"
        )
    try:
        table = pd.read_csv(
            io.StringIO(text), sep=sep, dtype=str, nrows=MAX_ROWS + 1,
            skipinitialspace=True, skip_blank_lines=True,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error, ValueError) as error:
        raise SeriesError(f"Could not read the file as CSV: {error}")
    if len(table) > MAX_ROWS:
        raise SeriesError(f"The file has more than {MAX_ROWS:,} rows. Keep the most recent ones.")
    if table.shape[1] < 2:
        raise SeriesError(
            "Found only one column. The file needs a date column and a value column, "
            "with a header row, for example: date,close"
        )
    table.columns = [str(name).strip() for name in table.columns]
    if len(set(table.columns)) < len(table.columns):
        raise SeriesError("Two columns have the same name. Give each column its own name.")
    return table


def guess_columns(table: pd.DataFrame) -> tuple[str, str]:
    """Pick a likely date column and value column; the user can change both."""
    names = list(table.columns)
    lower = [name.lower() for name in names]
    date_column = next((n for n, low in zip(names, lower) if low in DATE_NAMES), names[0])
    others = [n for n in names if n != date_column]
    preferred = ("close", "adj close", "adj_close", "price", "value", "return", "returns")
    value_column = next((n for n in others if n.lower() in preferred), None)
    if value_column is None:
        numeric = [n for n in others if pd.to_numeric(table[n], errors="coerce").notna().any()]
        value_column = (numeric or others)[0]
    return date_column, value_column


def default_transform(column: str) -> str:
    """Log returns for a column named like a price, otherwise the values as they are."""
    return "log returns" if column.strip().lower() in PRICE_NAMES else "as is"


def _row(index: int) -> str:
    return f"row {index + 1} after the header"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _when(stamp) -> str:
    stamp = pd.Timestamp(stamp)
    return f"{stamp:%Y-%m-%d}" if stamp == stamp.normalize() else f"{stamp:%Y-%m-%d %H:%M:%S}"


def prepare_series(
    table: pd.DataFrame, date_column: str, value_column: str, transform: str
) -> Series:
    """Clean, sort and transform one column. Raises SeriesError on bad input."""
    if transform not in TRANSFORMS:
        raise SeriesError(f"Unknown transform {transform!r}. Choose one of: {', '.join(TRANSFORMS)}.")
    if date_column == value_column:
        raise SeriesError("Choose two different columns for the dates and the values.")
    for column in (date_column, value_column):
        if column not in table.columns:
            raise SeriesError(f"There is no column named {column!r}.")
    notes: list[str] = []

    raw_dates = table[date_column].fillna("").astype(str).str.strip()
    raw_values = table[value_column].fillna("").astype(str).str.strip()

    blank_dates = np.flatnonzero(raw_dates.eq("").to_numpy())
    if len(blank_dates):
        raise SeriesError(f"The date is missing in {_row(blank_dates[0])}. Every row needs one.")
    dates = pd.to_datetime(raw_dates, errors="coerce", format="ISO8601", utc=True)
    if dates.isna().any():  # slower, but reads formats such as 01/31/2024 too
        dates = pd.to_datetime(raw_dates, errors="coerce", format="mixed", utc=True)
    bad_dates = np.flatnonzero(dates.isna().to_numpy())
    if len(bad_dates):
        first = bad_dates[0]
        raise SeriesError(
            f"Could not read {raw_dates.iloc[first]!r} in column {date_column!r} "
            f"({_row(first)}) as a date. Use a format like 2024-01-31."
        )
    dates = dates.dt.tz_localize(None)

    values = pd.to_numeric(raw_values, errors="coerce")
    bad_values = np.flatnonzero((values.isna() & raw_values.ne("")).to_numpy())
    if len(bad_values):
        first = bad_values[0]
        raise SeriesError(
            f"Could not read {raw_values.iloc[first]!r} in column {value_column!r} "
            f"({_row(first)}) as a number. Use plain numbers with a dot as the decimal "
            "mark and no thousands separators."
        )
    if not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
        raise SeriesError(f"Column {value_column!r} holds an infinite value.")

    frame = pd.DataFrame({"date": dates.to_numpy(), "value": values.to_numpy(dtype=float)})
    blank = frame["value"].isna()
    if blank.any():
        shown = ", ".join(_when(d) for d in frame.loc[blank, "date"].head(3))
        notes.append(
            f"Left out {_count(int(blank.sum()), 'row')} with no value ({shown}"
            f"{', ...' if blank.sum() > 3 else ''}). The values around them are joined."
        )
        frame = frame[~blank]

    repeated = frame.duplicated(keep="first")
    if repeated.any():
        notes.append(
            f"Left out {_count(int(repeated.sum()), 'row')} that repeated an earlier row exactly."
        )
        frame = frame[~repeated]

    if not frame["date"].is_monotonic_increasing:
        how = "newest first" if frame["date"].is_monotonic_decreasing else "not in date order"
        notes.append(f"Sorted the rows by date (the file had them {how}).")
        frame = frame.sort_values("date", kind="stable")
    clashes = frame["date"][frame["date"].duplicated(keep=False)].unique()
    if len(clashes):
        shown = ", ".join(_when(d) for d in clashes[:3])
        raise SeriesError(
            f"Found {_count(len(clashes), 'date')} with more than one value ({shown}"
            f"{', ...' if len(clashes) > 3 else ''}). Keep one row per date."
        )

    steps = frame["date"].diff().dropna()
    if len(steps):
        usual = steps.median()
        longer = steps[steps > 1.5 * usual]
        if len(longer):
            where = frame["date"].loc[longer.idxmax()]
            notes.append(
                f"The dates are not evenly spaced. The usual step is {_duration(usual)}, but "
                f"{len(longer)} of {len(steps)} steps are clearly longer (the longest is "
                f"{_duration(longer.max())}, ending {_when(where)}). The metrics treat "
                "the rows as evenly spaced. Weekends and holidays in daily market data are normal."
            )

    x = frame["value"].to_numpy(dtype=float)
    out_dates = pd.DatetimeIndex(frame["date"])
    if transform == "log returns":
        not_positive = np.flatnonzero(x <= 0)
        if len(not_positive):
            raise SeriesError(
                f"Log returns need values above zero, but {value_column!r} has "
                f"{x[not_positive[0]]:g} on {_when(out_dates[not_positive[0]])}. "
                "Choose first differences or use the values as they are."
            )
        x, out_dates = np.diff(np.log(x)), out_dates[1:]
    elif transform == "first differences":
        x, out_dates = np.diff(x), out_dates[1:]

    if len(x) < MIN_VALUES:
        raise SeriesError(
            f"Only {len(x)} values are left after cleaning and the transform. "
            f"The metrics need at least {MIN_VALUES}."
        )
    if np.ptp(x) == 0:
        raise SeriesError("Every value is the same, so there is nothing to measure.")
    return Series(out_dates, x, transform, value_column, notes)


def load_series(
    data: bytes,
    date_column: Optional[str] = None,
    value_column: Optional[str] = None,
    transform: Optional[str] = None,
) -> Series:
    """Read CSV bytes and return the cleaned series, guessing what is not given."""
    table = read_csv(data)
    guessed_date, guessed_value = guess_columns(table)
    value_column = value_column or guessed_value
    return prepare_series(
        table,
        date_column or guessed_date,
        value_column,
        transform or default_transform(value_column),
    )


def _duration(delta: pd.Timedelta) -> str:
    seconds = delta.total_seconds()
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if seconds >= size and seconds % size == 0:
            count = int(seconds // size)
            return f"{count} {unit}{'s' if count != 1 else ''}"
    return str(delta)
