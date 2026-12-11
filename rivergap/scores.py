"""Score paired prediction intervals and quantify the main comparison (§4–5)."""

import csv
import gzip
from collections import defaultdict
from datetime import date

import numpy as np

from .data import DELAYS
from .model import METHODS, SEED

MEASURES = ('score', 'coverage', 'width', 'below', 'above', 'crossed', 'clipped')
MAIN_METHODS = ('no_gap_signal', 'rivergap')
FIELDS = ('gauge_id', 'huc_02', 'target_date', 'water_year', 'delay', 'flow_cfs', 'scale_cfs', 'flag',
          'high_flow', 'observed', 'point', 'weather_point', 'last_flow') + tuple(
    f'{method}_{field}' for method in METHODS for field in ('lower', 'upper', 'crossed', 'clipped'))


def water_year(dates):
    year = dates.astype('datetime64[Y]').astype(int) + 1970
    month = dates.astype('datetime64[M]').astype(int) % 12 + 1
    return year + (month >= 10)


def interval_values(bounds, observed):
    lower, upper = bounds.T
    width = upper - lower
    below = observed < lower
    above = observed > upper
    score = width + 20 * np.maximum(lower - observed, 0) + 20 * np.maximum(observed - upper, 0)
    return score, ~(below | above), width, below, above


class Evaluation:
    def __init__(self, years, panel):
        self.years = list(years)
        self.panel = panel
        self.counts = np.zeros((len(self.years), len(panel), len(DELAYS)), dtype=np.int64)
        self.sums = np.zeros((*self.counts.shape, len(METHODS)), dtype=np.float64)
        self.groups = defaultdict(dict)
        self.point_groups = []

    def add(self, writer, basin_index, examples, predictions):
        basin = self.panel[basin_index]
        dates = np.repeat(examples.dates, len(DELAYS))
        years = water_year(dates)
        delayed = np.tile(DELAYS, len(examples.dates))
        flows = np.repeat(examples.flows, len(DELAYS))
        flags = np.repeat(examples.flags, len(DELAYS))
        y = flows / basin.scale
        high = flows > basin.high
        last_flow = examples.combined[:, :, -4].ravel()
        scores = {}
        for method_index, method in enumerate(METHODS):
            values = np.column_stack((*interval_values(predictions.bounds[method], y),
                                      predictions.crossed[method], predictions.clipped[method]))
            scores[method] = values
            for year_index, year in enumerate(self.years):
                for delay_index, delay in enumerate(DELAYS):
                    mask = (years == year) & (delayed == delay)
                    self.counts[year_index, basin_index, delay_index] = mask.sum()
                    self.sums[year_index, basin_index, delay_index, method_index] = values[mask, 0].sum()
        for delay in DELAYS:
            mask = delayed == delay
            if mask.any():
                self.point_groups.append((int(delay), int(mask.sum()),
                    float(np.abs(predictions.point[mask] - y[mask]).mean()),
                    float(np.abs(last_flow[mask] - y[mask]).mean())))
            categories = [('all', mask), ('high_flow', mask & high), (f'region_{basin.region}', mask)]
            categories.extend((f'year_{year}', mask & (years == year)) for year in self.years)
            for category, group in categories:
                if group.any():
                    key = (category, int(delay))
                    self.groups[key][basin.gauge] = (int(group.sum()), np.array([
                        scores[method][group].mean(axis=0) for method in METHODS]))

        for i in range(len(dates)):
            row = [basin.gauge, basin.region, str(dates[i]), int(years[i]), int(delayed[i]), flows[i],
                   basin.scale, flags[i], int(high[i]), y[i], predictions.point[i], predictions.weather_point[i], last_flow[i]]
            for method in METHODS:
                row.extend((*predictions.bounds[method][i], int(predictions.crossed[method][i]), int(predictions.clipped[method][i])))
            writer.writerow(row)

    def summary(self):
        records = []
        for (category, delay), by_basin in sorted(self.groups.items()):
            means = np.mean([values for _, values in by_basin.values()], axis=0)
            count = sum(n for n, _ in by_basin.values())
            for method, measures in zip(METHODS, means):
                records.append({'group': category, 'delay': delay, 'method': method,
                                'rows': count, 'basins': len(by_basin), **dict(zip(MEASURES, map(float, measures)))})
        points = []
        for delay in DELAYS:
            groups = [(n, f, last) for d, n, f, last in self.point_groups if d == delay]
            if groups:
                points.append({'delay': int(delay), 'rows': sum(n for n, _, _ in groups), 'basins': len(groups),
                               'mae_f': float(np.mean([f for _, f, _ in groups])),
                               'mae_persistence': float(np.mean([last for _, _, last in groups]))})
        return records, points


def method_scores(counts, sums, weights):
    """Keep every sampled day, then weight delays and basins equally."""
    years, basins, delays = counts.shape
    sample_count = weights @ counts.reshape(years, -1)
    sample_total = weights @ sums.reshape(years, -1)
    sample_count = sample_count.reshape(-1, basins, delays, 1)
    sample_total = sample_total.reshape(-1, basins, delays, sums.shape[-1])
    means = np.divide(sample_total, sample_count, out=np.zeros(sample_total.shape, dtype=np.float64), where=sample_count > 0)
    # Each retained basin must supply each scenario. Ignore only entirely empty basins in descriptive output.
    active = (sample_count > 0).all(axis=2)
    basin_count = active.sum(axis=1)
    totals = (means.mean(axis=2) * active).sum(axis=1)
    return np.divide(totals, basin_count, out=np.full_like(totals, np.nan), where=basin_count > 0)


def effect(scores):
    baseline = scores[..., METHODS.index('no_gap_signal')]
    rivergap = scores[..., METHODS.index('rivergap')]
    with np.errstate(divide='ignore', invalid='ignore'):
        fraction = np.where(baseline > 0, rivergap / baseline, np.nan)
    return 100 * (1 - fraction)


def block_weights(nyears, length, repeats):
    if nyears % length:
        raise ValueError('year count must be divisible by block length')
    rng = np.random.Generator(np.random.PCG64(SEED))
    starts = rng.integers(0, nyears, size=(repeats, nyears // length))
    members = ((starts[:, :, None] + np.arange(length)) % nyears).reshape(repeats, nyears)
    weights = np.zeros((repeats, nyears), dtype=np.int64)
    np.add.at(weights, (np.arange(repeats)[:, None], members), 1)
    return weights


def verdict(bounds):
    first, main, third = (bounds.get(str(length)) for length in (1, 2, 3))
    if any(interval is None for interval in (first, main, third)):
        return 'unavailable'
    if main[0] > 2 and first[0] > 0 and third[0] > 0:
        return 'practical_benefit'
    if main[1] < 0:
        return 'worse'
    if main[1] < 2:
        return 'below_practical_threshold'
    return 'inconclusive'


def assess(evaluation, pilot):
    counts = evaluation.counts[:, :, 2:]
    sums = evaluation.sums[:, :, 2:]
    nyears = len(evaluation.years)
    main = method_scores(counts, sums, np.ones((1, nyears), dtype=np.int64))[0]
    delta = effect(main)
    result = {'scores': {method: float(value) if np.isfinite(value) else None for method, value in zip(METHODS, main)},
              'delta_percent': float(delta) if np.isfinite(delta) else None, 'intervals': {}, 'omit_one_year': {},
              'absolute_difference': None, 'reason': None}
    if np.isfinite(main).all():
        result['absolute_difference'] = float(main[METHODS.index('no_gap_signal')] - main[METHODS.index('rivergap')])
    if not (counts > 0).all():
        result['reason'] = 'missing_evaluation_basin_year'
    elif not np.isfinite(delta):
        result['reason'] = 'zero_comparison_score'
    else:
        # Limit the multiplication to the same basin/scenario summaries used for the main mean.
        for length in (1, 2) if pilot else (1, 2, 3):
            weights = block_weights(nyears, length, 20_000)
            samples = effect(method_scores(counts, sums, weights))
            result['intervals'][str(length)] = (np.quantile(samples, (0.025, 0.975), method='linear').tolist()
                                                if np.isfinite(samples).all() else None)
        omit = effect(method_scores(counts, sums, 1 - np.eye(nyears, dtype=np.int64)))
        result['omit_one_year'] = {str(year): float(value) if np.isfinite(value) else None
                                   for year, value in zip(evaluation.years, omit)}
        if any(bounds is None for bounds in result['intervals'].values()):
            result['reason'] = 'zero_comparison_score_in_resample'
    result['verdict'] = 'pilot' if pilot else verdict(result['intervals'])
    return result


def independent_scores(path, panel):
    """Read the saved observations and compute the main scores without using the model or scoring arrays."""
    sums = defaultdict(lambda: [0, 0.0, 0.0])
    previous = None
    shared = None
    gauge_ids = {basin.gauge for basin in panel}
    with gzip.open(path, 'rt', newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream)
        if next(reader) != list(FIELDS):
            raise ValueError('prediction table header mismatch')
        positions = [FIELDS.index(f'{method}_lower') for method in MAIN_METHODS]
        for row in reader:
            gauge, _, day, _, delay_text, real, scale = row[:7]
            delay = int(delay_text)
            key = (gauge, day, delay)
            if len(row) != len(FIELDS) or gauge not in gauge_ids or (previous and key <= previous):
                raise ValueError(f'invalid, duplicate, or unordered prediction key {key}')
            new_date = previous is None or key[:2] != previous[:2]
            if new_date:
                if delay != 0 or (previous and previous[2] != 7):
                    raise ValueError(f'incomplete set of delays at {key}')
                date.fromisoformat(day)
                shared = row[5:10]
            elif {0: 1, 1: 3, 3: 7}[previous[2]] != delay or shared != row[5:10]:
                raise ValueError(f'different observations for common target {key}')
            previous = key
            if delay not in (3, 7):
                continue
            y = float(real) / float(scale)
            if not np.isclose(y, float(row[9]), rtol=1e-12, atol=1e-12):
                raise ValueError(f'normalized observation mismatch {key}')
            group = sums[gauge, delay]
            group[0] += 1
            for method, index in enumerate(positions, start=1):
                lower, upper = float(row[index]), float(row[index + 1])
                if not 0 <= lower <= upper or not np.isfinite(upper):
                    raise ValueError(f'invalid interval bounds {key}')
                loss = upper - lower
                if y < lower:
                    loss += 20 * (lower - y)
                elif y > upper:
                    loss += 20 * (y - upper)
                group[method] += loss
    if previous and previous[2] != 7:
        raise ValueError('incomplete final set of delays')
    totals = [0.0, 0.0]
    for (gauge, delay), (count, baseline, rivergap) in sums.items():
        if not sums.get((gauge, 10 - delay)):
            raise ValueError(f'missing paired scenario at {gauge}')
        totals[0] += baseline / count
        totals[1] += rivergap / count
    return {method: total / len(sums) if sums else None for method, total in zip(MAIN_METHODS, totals)}
