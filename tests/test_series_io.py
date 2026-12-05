"""Reading a series from a CSV file: every rule and every error message."""

from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

from data_feed import chaos_noise_reference, example_tables
from series_io import (
    MAX_BYTES,
    MAX_ROWS,
    MIN_VALUES,
    SeriesError,
    default_transform,
    guess_columns,
    load_series,
    prepare_series,
    read_csv,
)


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DAYS = pd.date_range("2024-01-01", periods=200, freq="D")
PRICES = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 200)))


def csv(rows, header="date,close", sep=","):
    return (header.replace(",", sep) + "\n" + "\n".join(rows)).encode()


def price_rows(dates=DAYS, prices=PRICES, sep=",", fmt="%Y-%m-%d"):
    return [f"{d.strftime(fmt)}{sep}{p:.6f}" for d, p in zip(dates, prices)]


class ReadingTests(TestCase):
    def test_prices_become_log_returns_by_default(self):
        series = load_series(csv(price_rows()))
        self.assertEqual(series.transform, "log returns")
        self.assertEqual(series.column, "close")
        np.testing.assert_allclose(series.values, np.diff(np.log(np.round(PRICES, 6))))
        self.assertTrue((series.dates == DAYS[1:]).all())
        self.assertEqual(series.notes, [])

    def test_each_transform_does_what_it_says(self):
        table = read_csv(csv(price_rows()))
        x = np.round(PRICES, 6)
        cases = {"as is": x, "log returns": np.diff(np.log(x)), "first differences": np.diff(x)}
        for transform, expected in cases.items():
            series = prepare_series(table, "date", "close", transform)
            np.testing.assert_allclose(series.values, expected)
            self.assertEqual(len(series.dates), len(expected))

    def test_default_transform_depends_on_the_column_name(self):
        for name in ("close", "Close", "Adj Close", "price"):
            self.assertEqual(default_transform(name), "log returns")
        for name in ("value", "return", "x"):
            self.assertEqual(default_transform(name), "as is")
        self.assertEqual(load_series(csv(price_rows(), "date,value")).transform, "as is")

    def test_columns_are_guessed_and_can_be_chosen(self):
        header = "Date,Open,High,Low,Close,Volume"
        rows = [f"{d:%Y-%m-%d},1,2,0.5,{p},{1000 + i}" for i, (d, p) in enumerate(zip(DAYS, PRICES))]
        table = read_csv(csv(rows, header))
        self.assertEqual(guess_columns(table), ("Date", "Close"))
        self.assertEqual(guess_columns(read_csv(csv(price_rows(), "when,x"))), ("when", "x"))
        series = load_series(csv(rows, header), value_column="Volume", transform="as is")
        self.assertEqual(series.column, "Volume")

    def test_semicolons_tabs_and_bars_separate_columns(self):
        for sep in (";", "\t", "|"):
            series = load_series(csv(price_rows(sep=sep), sep=sep))
            self.assertEqual(len(series.values), 199)

    def test_newest_first_rows_are_sorted_and_reported(self):
        series = load_series(csv(price_rows()[::-1]))
        self.assertTrue(series.dates.is_monotonic_increasing)
        np.testing.assert_allclose(series.values, load_series(csv(price_rows())).values)
        self.assertEqual(series.notes, ["Sorted the rows by date (the file had them newest first)."])

    def test_shuffled_rows_are_sorted_and_reported(self):
        rows = price_rows()
        rows[10], rows[50] = rows[50], rows[10]
        series = load_series(csv(rows))
        self.assertTrue(series.dates.is_monotonic_increasing)
        self.assertIn("not in date order", series.notes[0])

    def test_exact_repeats_are_dropped_and_reported(self):
        rows = price_rows()
        series = load_series(csv(rows[:20] + rows[18:20] + rows[20:]))
        self.assertEqual(len(series.values), 199)
        self.assertEqual(series.notes, ["Left out 2 rows that repeated an earlier row exactly."])

    def test_empty_values_are_dropped_and_reported(self):
        rows = price_rows()
        rows[5] = "2024-01-06,"
        series = load_series(csv(rows))
        self.assertEqual(len(series.values), 198)
        self.assertIn("Left out 1 row with no value (2024-01-06)", series.notes[0])

    def test_gaps_in_the_dates_are_reported(self):
        business = pd.bdate_range("2024-01-01", periods=200)
        series = load_series(csv(price_rows(business)))
        self.assertEqual(len(series.notes), 1)
        self.assertIn("The usual step is 1 day, but 39 of 199 steps are clearly longer", series.notes[0])
        self.assertIn("the longest is 3 days, ending 2024-01-08", series.notes[0])
        one_gap = load_series(csv(price_rows()[:50] + price_rows()[51:])).notes
        self.assertIn("The usual step is 1 day, but 1 of 198 steps is clearly longer", one_gap[0])
        hourly = pd.date_range("2024-01-01", periods=200, freq="h")
        self.assertEqual(load_series(csv(price_rows(hourly, fmt="%Y-%m-%d %H:%M"))).notes, [])

    def test_times_and_time_zones_are_read(self):
        stamps = [str(t) for t in pd.date_range("2024-01-01", periods=200, freq="h", tz="Europe/Berlin")]
        rows = [f"{t},{p}" for t, p in zip(stamps, PRICES)]
        series = load_series(csv(rows), transform="as is")
        self.assertEqual(series.dates[0], pd.Timestamp("2023-12-31 23:00"))  # in UTC

    def test_other_date_formats_are_read(self):
        layouts = {
            "month/day/year": "%m/%d/%Y",
            "day/month/year": "%d/%m/%Y",
            "day.month.year": "%d.%m.%Y",
            "day-month name-year (two digits)": "%d-%b-%y",
        }
        returns = np.diff(np.log(np.round(PRICES, 6)))
        for name, layout in layouts.items():
            for time_of_day in ("", " 0:00", " 00:00:00"):  # Excel writes "1/31/2024 0:00"
                series = load_series(csv(price_rows(sep=";", fmt=layout + time_of_day), sep=";"))
                self.assertTrue((series.dates == DAYS[1:]).all(), (name, time_of_day))
                np.testing.assert_allclose(series.values, returns)
                self.assertEqual(series.notes, [f"Read the dates in column 'date' as {name}."])

    def test_day_first_dates_keep_their_order(self):
        # Read row by row, 05/01/2024 became May 1 and the rows were re-sorted.
        for layout in ("%d/%m/%Y", "%d.%m.%Y"):
            series = load_series(csv(price_rows(fmt=layout)))
            self.assertTrue((series.dates == DAYS[1:]).all(), layout)
            np.testing.assert_allclose(series.values, np.diff(np.log(np.round(PRICES, 6))))
            self.assertEqual(len(series.notes), 1, series.notes)  # no "Sorted the rows"

    def test_a_byte_order_mark_is_ignored(self):
        bom = b"\xef\xbb\xbf"
        self.assertEqual(list(read_csv(bom + csv(price_rows())).columns), ["date", "close"])
        quoted = bom + csv(price_rows(), header='"date","close"')
        self.assertEqual(list(read_csv(quoted).columns), ["date", "close"])
        self.assertEqual(len(load_series(quoted).values), 199)
        # pandas drops a mark right before the header, but not one before a blank line.
        self.assertEqual(list(read_csv(bom + b"\r\n" + csv(price_rows())).columns), ["date", "close"])
        with self.assertRaisesRegex(SeriesError, "The file is empty."):
            read_csv(bom + b"\n")

    def test_windows_1252_files_are_read_with_a_note(self):
        header = "Data;Preço €"  # cedilla and euro sign, as Excel saves them
        data = csv(price_rows(sep=";", fmt="%d.%m.%Y"), header, sep=";").decode().encode("cp1252")
        series = load_series(data, transform="log returns")
        self.assertEqual(series.column, "Preço €")
        self.assertTrue((series.dates == DAYS[1:]).all())
        self.assertIn("so it was read as Windows-1252", series.notes[0])


class ErrorTests(TestCase):
    def assertFails(self, data, message, **kwargs):
        with self.assertRaises(SeriesError) as caught:
            load_series(data, **kwargs)
        self.assertIn(message, str(caught.exception))

    def test_empty_file(self):
        self.assertFails(b"", "The file is empty.")
        self.assertFails(b"  \n\n", "The file is empty.")

    def test_file_too_large(self):
        self.assertFails(b"0" * (MAX_BYTES + 1), "The limit is 5 MB.")

    def test_too_many_rows(self):
        rows = [f"2024-01-01,{i}" for i in range(MAX_ROWS + 1)]
        self.assertFails(csv(rows), "more than 50,000 rows")

    def test_not_utf8(self):
        self.assertFails(csv(price_rows()).decode().encode("utf-16"), "not UTF-8")
        self.assertFails(b"date,close\n2024-01-01,1\x81", "not UTF-8")  # not Windows-1252 either

    def test_one_column(self):
        self.assertFails(b"close\n1\n2\n3", "Found only one column")

    def test_missing_date(self):
        rows = price_rows()
        rows[3] = ",101.5"
        self.assertFails(csv(rows), "The date is missing in row 4 after the header.")

    def test_unreadable_date(self):
        rows = price_rows()
        rows[5] = "2024-13-45,101.5"
        self.assertFails(csv(rows), "Could not read '2024-13-45' in column 'date' (row 6 after")

    def test_ambiguous_dates_are_refused(self):
        # Monthly data: every day is 1, so 02/01/2000 is February 1 or January 2.
        months = pd.date_range("2000-01-01", periods=200, freq="MS")
        for layout in ("%m/%d/%Y", "%d/%m/%Y"):
            self.assertFails(
                csv(price_rows(months, fmt=layout)),
                "can be read as month/day/year and as day/month/year, because no day is above 12",
            )
        self.assertEqual(len(load_series(csv(price_rows(months))).values), 199)  # ISO is fine

    def test_mixed_date_formats_are_refused(self):
        rows = price_rows()
        rows[5] = f"01/06/2024,{PRICES[5]}"
        self.assertFails(csv(rows), "Could not read '01/06/2024' in column 'date' (row 6 after")
        rows = price_rows(fmt="%d/%m/%Y")
        rows[20] = f"2024-01-21,{PRICES[20]}"
        self.assertFails(csv(rows), "Could not read '2024-01-21' in column 'date' (row 21 after")

    def test_rows_with_more_fields_than_the_header(self):
        trailing = [row + "," for row in price_rows()]
        self.assertFails(
            csv(trailing),
            "Row 1 after the header has 3 fields separated by commas, but the header has 2.",
        )
        rows = price_rows()
        rows[3] = "2024-01-04,1,234.5"
        self.assertFails(csv(rows), "Row 4 after the header has 3 fields")
        self.assertFails(csv(rows), "thousands separator in 1,234.5")
        rows = price_rows(sep=";")
        rows[7] = "2024-01-08;101.5;"
        self.assertFails(csv(rows, sep=";"), "Row 8 after the header has 3 fields separated by semicolons")
        quoted = price_rows()
        quoted[3] = '2024-01-04,"1,234.5"'  # in quotes the comma belongs to the value
        self.assertFails(csv(quoted), "Could not read '1,234.5' in column 'close' (row 4 after")

    def test_unreadable_number(self):
        for bad in ("abc", "1,234.5", "12,5"):
            rows = price_rows(sep=";")
            rows[7] = f"2024-01-08;{bad}"
            self.assertFails(csv(rows, sep=";"), f"Could not read '{bad}' in column 'close'")

    def test_infinite_value(self):
        rows = price_rows()
        rows[7] = "2024-01-08,inf"
        self.assertFails(csv(rows), "holds an infinite value")

    def test_same_date_with_different_values(self):
        rows = price_rows() + ["2024-01-04,99.5", "2024-01-09,99.5"]
        self.assertFails(csv(rows), "Found 2 dates with more than one value (2024-01-04, 2024-01-09)")

    def test_log_returns_of_values_that_are_not_positive(self):
        rows = price_rows()
        rows[9] = "2024-01-10,-3"
        self.assertFails(csv(rows), "Log returns need values above zero, but 'close' has -3 on 2024-01-10")
        self.assertEqual(len(load_series(csv(rows), transform="first differences").values), 199)
        rows[9] = "2024-01-10,0"
        self.assertFails(csv(rows), "Log returns need values above zero, but 'close' has 0 on 2024-01-10")

    def test_too_few_values(self):
        rows = price_rows()[:MIN_VALUES]
        self.assertFails(csv(rows), f"Only {MIN_VALUES - 1} values are left")
        self.assertEqual(len(load_series(csv(rows), transform="as is").values), MIN_VALUES)

    def test_constant_values(self):
        rows = [f"{d:%Y-%m-%d},5" for d in DAYS]
        self.assertFails(csv(rows), "Every value is the same", transform="as is")

    def test_bad_choices(self):
        data = csv(price_rows())
        self.assertFails(data, "Unknown transform 'squared'", transform="squared")
        self.assertFails(data, "two different columns", value_column="date")
        self.assertFails(data, "no column named 'volume'", value_column="volume")


class ExampleFileTests(TestCase):
    def test_example_files_match_their_recipes(self):
        tables = example_tables()
        self.assertEqual(sorted(p.name for p in EXAMPLES.glob("*.csv")), sorted(tables))
        for name, expected in tables.items():
            pd.testing.assert_frame_equal(pd.read_csv(EXAMPLES / name), expected)

    def test_examples_load_with_the_expected_transform(self):
        logistic = load_series((EXAMPLES / "logistic_map.csv").read_bytes())
        self.assertEqual(logistic.transform, "as is")
        np.testing.assert_array_equal(logistic.values, chaos_noise_reference(400)[0])
        prices = load_series((EXAMPLES / "simulated_prices.csv").read_bytes())
        self.assertEqual((prices.transform, len(prices.values)), ("log returns", 400))
        self.assertEqual(len(prices.notes), 1)  # weekends
        self.assertEqual(len(load_series((EXAMPLES / "ar1.csv").read_bytes()).values), 400)
