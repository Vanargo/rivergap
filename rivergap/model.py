"""Point and interval models frozen by research_protocol.md §3."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .data import DELAYS

SEED = 20261211
LEVELS = (0.05, 0.95)
METHODS = ('persistence', 'age', 'no_gap_signal', 'rivergap', 'direct_quantiles')
PARAMETERS = dict(max_iter=150, max_leaf_nodes=31, learning_rate=0.1, min_samples_leaf=100,
                  max_bins=255, l2_regularization=1.0, early_stopping=False,
                  categorical_features=None, random_state=SEED)


@dataclass
class FitRows:
    x: np.ndarray
    w: np.ndarray
    y: np.ndarray


@dataclass
class Predictions:
    point: np.ndarray
    weather_point: np.ndarray
    bounds: dict
    crossed: dict
    clipped: dict


def fit_model(x, y, quantile=None):
    loss = {'loss': 'absolute_error'} if quantile is None else {'loss': 'quantile', 'quantile': quantile}
    return HistGradientBoostingRegressor(**PARAMETERS, **loss).fit(x, y)


def fit_pair(x, y):
    return tuple(fit_model(x, y, quantile) for quantile in LEVELS)


def pair_predict(pair, x):
    return np.column_stack([model.predict(x) for model in pair])


@dataclass
class Models:
    f: HistGradientBoostingRegressor
    g: HistGradientBoostingRegressor
    persistence: np.ndarray
    age: np.ndarray
    without_gap: tuple
    with_gap: tuple
    direct: tuple

    def predict(self, examples):
        x = examples.combined.reshape(-1, examples.combined.shape[-1])
        f = np.maximum(0, self.f.predict(x))
        g = np.repeat(np.maximum(0, self.g.predict(examples.weather)), len(DELAYS))
        gap = np.abs(f - g)
        last = x[:, -4]
        common = np.column_stack((x, f))
        plus_gap = np.column_stack((common, gap))
        delay_indices = np.tile(np.arange(len(DELAYS)), len(examples.dates))
        raw = {
            'persistence': last[:, None] + self.persistence[delay_indices],
            'age': f[:, None] + self.age[delay_indices],
            'no_gap_signal': f[:, None] + pair_predict(self.without_gap, common),
            'rivergap': f[:, None] + pair_predict(self.with_gap, plus_gap),
            'direct_quantiles': pair_predict(self.direct, x),
        }
        if not all(np.isfinite(values).all() for values in raw.values()):
            raise ValueError('model returned non-finite bounds')
        crossed = {method: values[:, 0] > values[:, 1] for method, values in raw.items()}
        clipped = {method: (values < 0).any(axis=1) for method, values in raw.items()}
        bounds = {method: np.maximum(0, np.sort(values, axis=1)) for method, values in raw.items()}
        return Predictions(f, g, bounds, crossed, clipped)


def fit(training, calibration, direct, threads):
    x_train = training.x.reshape(-1, training.x.shape[-1])
    x = calibration.x.reshape(-1, calibration.x.shape[-1])
    y = np.repeat(calibration.y, len(DELAYS))
    with threadpool_limits(limits=threads):
        print('Training the two point models', flush=True)
        f = fit_model(x_train, np.repeat(training.y, len(DELAYS)))
        g = fit_model(training.w, training.y)
        prediction = np.maximum(0, f.predict(x))
        weather_prediction = np.repeat(np.maximum(0, g.predict(calibration.w)), len(DELAYS))
        errors = y - prediction
        persistence_errors = y - x[:, -4]
        age = np.quantile(errors.reshape(-1, len(DELAYS)), LEVELS, axis=0, method='linear').T
        persistence = np.quantile(persistence_errors.reshape(-1, len(DELAYS)), LEVELS, axis=0, method='linear').T
        common = np.column_stack((x, prediction))
        print('Fitting intervals without and with the disagreement', flush=True)
        without_gap = fit_pair(common, errors)
        with_gap = fit_pair(np.column_stack((common, np.abs(prediction - weather_prediction))), errors)
        print('Fitting direct quantile intervals', flush=True)
        direct_pair = fit_pair(direct.x.reshape(-1, direct.x.shape[-1]), np.repeat(direct.y, len(DELAYS)))
    return Models(f, g, persistence, age, without_gap, with_gap, direct_pair)
