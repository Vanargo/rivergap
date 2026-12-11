import csv
import gzip
import tempfile
import unittest
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from rivergap.data import Basin, Camels, Period, Series, build_examples, eligible, station_registry
from rivergap.model import METHODS, Predictions
from rivergap.scores import (FIELDS, Evaluation, assess, block_weights, independent_scores,
                            interval_values, method_scores, verdict, water_year)


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.basin = Basin('01013500', '01', 10, 70, 50)
        self.series = Series(date(1984, 8, 24), np.arange(96, dtype=float),
                             np.tile([2., 4., 10.], (96, 1)), ['A'] * 96, 100.)

    def test_calendar_leading_history_and_hidden_inputs(self):
        examples = build_examples(self.series, self.basin)
        target = np.datetime64('1984-10-01')
        row = np.where(examples.dates == target)[0].item()
        index = (target - np.datetime64(self.series.start)).astype(int)
        expected_flow = (index - 8) / 10
        self.assertAlmostEqual(examples.combined[row, 3, -4], expected_flow)
        self.assertAlmostEqual(examples.weather[row, 4], 60)
        self.assertEqual(water_year(examples.dates[row-1:row+1]).tolist(), [1984, 1985])
        self.series.flow[index - 7:] += 300
        self.series.weather[index - 1:, 0] += 300
        changed = build_examples(self.series, self.basin)
        np.testing.assert_array_equal(examples.combined[row, 3], changed.combined[row, 3])
        self.assertNotEqual(examples.combined[row, 0, -4], changed.combined[row, 0, -4])

    def test_missing_values_never_jump_calendar_days(self):
        self.series.flow[40] = np.nan
        self.series.weather[55, :] = np.nan
        usable = set(eligible(self.series))
        self.assertTrue({39, 55, 56, 87}.issubset(usable))
        self.assertTrue(usable.isdisjoint(range(40, 55)))
        self.assertTrue(usable.isdisjoint(range(57, 87)))

    def test_archive_rows_and_leap_day(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('x/usgs_streamflow/01/01013500_streamflow_qc.txt',
                                 '01013500 1984 10 01 0 A\n01013500 1984 10 02 -999 M\n')
                archive.writestr('x/basin_mean_forcing/daymet/01/01013500_x_forcing_leap.txt',
                                 '1\n2\n100\nYear Mnth Day Hr prcp(mm/day) tmax(C) tmin(C)\n'
                                 '1984 12 30 0 0 4 3\n1984 12 31 0 7 11 8\n1985 01 01 0 -999 4 3\n')
            with Camels(path) as archive:
                series = archive.read('01013500', Period(1985, 1985))
            self.assertEqual(series.flow[31], 0)
            self.assertTrue(np.isnan(series.flow[32]))
            self.assertEqual(series.flags[32], 'M')
            index = (date(1984, 12, 30) - series.start).days
            np.testing.assert_array_equal(series.weather[index], [0, 3, 4])
            self.assertTrue(np.isnan(series.weather[index+1:index+3]).all())
            registry = Path(directory) / 'camels_name.txt'
            registry.write_text('gauge_id;huc_02;gauge_name\n01013500;01;Fish River\n', encoding='utf-8')
            self.assertEqual(station_registry(registry)['01013500'].region, '01')


class ScoreTests(unittest.TestCase):
    def test_reference_interval(self):
        bounds = np.tile([2., 5.], (5, 1))
        score, covered, *_ = interval_values(bounds, np.array([3, 1, 7, 2, 5]))
        np.testing.assert_array_equal(score, [3, 23, 43, 3, 3])
        np.testing.assert_array_equal(covered, [True, False, False, True, True])

    def test_day_weights_after_resampling_and_equal_basin_weights(self):
        counts = np.array([[[1, 1], [1, 1]], [[2, 2], [4, 4]]])
        sums = np.array([[[2, 12], [8, 8]], [[12, 24], [32, 32]]])[..., None]
        scores = method_scores(counts, sums, np.array([[1, 1], [2, 0]]))
        np.testing.assert_allclose(scores[:, 0], [((14 / 3 + 12) / 2 + 8) / 2, 7.5])
        weights = block_weights(12, 2, 100)
        np.testing.assert_array_equal(weights.sum(axis=1), np.full(100, 12))
        np.testing.assert_array_equal(weights, block_weights(12, 2, 100))

    def test_strict_verdict_boundaries(self):
        self.assertEqual(verdict({'1': [1, 5], '2': [2, 5], '3': [1, 5]}), 'inconclusive')
        self.assertEqual(verdict({'1': [1, 5], '2': [2.01, 5], '3': [1, 5]}), 'practical_benefit')
        self.assertEqual(verdict({'1': [1, 5], '2': [-3, -0.01], '3': [1, 5]}), 'worse')
        self.assertEqual(verdict({'1': [1, 5], '2': [-3, 1.99], '3': [1, 5]}), 'below_practical_threshold')
        self.assertEqual(verdict({'1': None, '2': [2.01, 5], '3': [1, 5]}), 'unavailable')

    def test_independent_recalculation_reads_saved_predictions(self):
        basin = Basin('01013500', '01', 10., 9., 10)
        series = Series(date(1984, 8, 31), np.full(34, 10.), np.full((34, 3), 5.), ['A'] * 34, 100.)
        examples = build_examples(series, basin)
        size = len(examples.dates) * 4
        point = np.ones(size)
        bounds = {method: np.tile([0., 2.], (size, 1)) for method in METHODS}
        bounds['rivergap'] = np.tile([0.5, 1.5], (size, 1))
        indicators = {method: np.zeros(size, dtype=bool) for method in METHODS}
        predictions = Predictions(point, point, bounds, indicators, indicators)
        evaluation = Evaluation([1985, 1986], [basin])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.csv.gz'
            with gzip.open(path, 'wt', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                evaluation.add(writer, 0, examples, predictions)
            independent = independent_scores(path, [basin])
        self.assertEqual(independent, {'no_gap_signal': 2., 'rivergap': 1.})
        outcome = assess(evaluation, pilot=True)
        self.assertEqual(outcome['delta_percent'], 50)
        self.assertEqual(outcome['reason'], 'missing_evaluation_basin_year')


if __name__ == '__main__':
    unittest.main()
