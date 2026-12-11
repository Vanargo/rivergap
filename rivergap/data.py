"""Read CAMELS-US and construct calendar-aligned examples (protocol §2–3)."""

import csv
import hashlib
import re
from calendar import isleap
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from io import TextIOWrapper
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DELAYS = np.array([0, 1, 3, 7], dtype=np.int8)
MISSING = (-999.0, -9999.0)
WEATHER_COLUMNS = ('prcp(mm/day)', 'tmin(C)', 'tmax(C)')


@dataclass(frozen=True)
class Period:
    first_year: int
    last_year: int

    @property
    def start(self):
        return date(self.first_year - 1, 10, 1)

    @property
    def end(self):
        return date(self.last_year, 9, 30)


@dataclass(frozen=True)
class Station:
    gauge: str
    region: str


@dataclass(frozen=True)
class Basin:
    gauge: str
    region: str
    scale: float
    high: float
    train_days: int


@dataclass
class Series:
    start: date
    flow: np.ndarray
    weather: np.ndarray
    flags: list
    area: float


@dataclass
class Examples:
    """One observation per date, with a four-scenario axis on inputs X."""

    dates: np.ndarray
    flows: np.ndarray
    flags: list
    weather: np.ndarray
    combined: np.ndarray


def station_registry(path):
    stations = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream, delimiter=';')
        if rows.fieldnames != ['gauge_id', 'huc_02', 'gauge_name']:
            raise ValueError(f'{path}: unexpected registry header {rows.fieldnames}')
        for row in rows:
            gauge, region = row['gauge_id'], row['huc_02']
            if not re.fullmatch(r'\d{8}', gauge or '') or not re.fullmatch(r'\d{2}', region or ''):
                raise ValueError(f'{path}:{rows.line_num}: invalid station or region')
            if gauge in stations or None in row or row['gauge_name'] is None:
                raise ValueError(f'{path}:{rows.line_num}: duplicate station or invalid row')
            stations[gauge] = Station(gauge, region)
    if not stations:
        raise ValueError(f'{path}: no stations')
    return stations


class Camels:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.archive = ZipFile(self.path)
        self.members = {}
        try:
            for entry in self.archive.infolist():
                flow = re.search(r'(?:^|/)usgs_streamflow/(?:[^/]+/)*(\d{8})_streamflow_qc\.txt$', entry.filename)
                weather = re.search(r'(?:^|/)basin_mean_forcing/daymet/(?:[^/]+/)*(\d{8})_[^/]+_forcing_leap\.txt$', entry.filename)
                if flow or weather:
                    key = ('flow', flow[1]) if flow else ('weather', weather[1])
                    if key in self.members:
                        raise ValueError(f'{key}: conflicting archive entries')
                    self.members[key] = entry
        except Exception:
            self.archive.close()
            raise
        return self

    def __exit__(self, *exc):
        self.archive.close()

    @contextmanager
    def open(self, kind, gauge):
        entry = self.members[kind, gauge]
        with self.archive.open(entry) as raw, TextIOWrapper(raw, encoding='ascii') as stream:
            try:
                yield stream
            except (ValueError, IndexError) as error:
                raise ValueError(f'{entry.filename}: {error}') from error

    def read(self, gauge, period):
        start = period.start - timedelta(days=31)
        length = (period.end - start).days + 1
        flow = np.full(length, np.nan)
        weather = np.full((length, 3), np.nan)
        flags = [''] * length
        with self.open('flow', gauge) as stream:
            for index, fields in dated_rows(stream, start, period.end, 1):
                if len(fields) != 6 or fields[0] != gauge:
                    raise ValueError('invalid observed-flow row')
                value = float(fields[4])
                if np.isfinite(value) and value >= 0:
                    flow[index] = value
                flags[index] = fields[5]
        with self.open('weather', gauge) as stream:
            stream.readline()
            stream.readline()
            area = float(stream.readline())
            if not np.isfinite(area) or area <= 0:
                raise ValueError('invalid area in square metres')
            header = stream.readline().split()
            if header[:3] != ['Year', 'Mnth', 'Day'] or any(header.count(name) != 1 for name in WEATHER_COLUMNS):
                raise ValueError(f'unexpected Daymet columns or units: {header}')
            columns = [header.index(name) for name in WEATHER_COLUMNS]
            for index, fields in dated_rows(stream, start, period.end, 0):
                if len(fields) != len(header):
                    raise ValueError('invalid Daymet row length')
                current = start + timedelta(days=index)
                if current.month == 12 and current.day == 31 and isleap(current.year):
                    continue
                rain, low, high = (float(fields[column]) for column in columns)
                if all(np.isfinite(v) and v not in MISSING for v in (rain, low, high)) and rain >= 0 and low <= high:
                    weather[index] = rain, low, high
        return Series(start, flow, weather, flags, area)


def dated_rows(stream, start, end, offset):
    previous = None
    for row in stream:
        fields = row.split()
        if not fields:
            continue
        current = date(*map(int, fields[offset:offset + 3]))
        if previous is not None and current <= previous:
            raise ValueError(f'duplicate or out-of-order date {current}')
        if current > end:
            break
        previous = current
        if current >= start:
            yield (current - start).days, fields


def eligible(series):
    flow_ok = np.isfinite(series.flow)
    weather_ok = np.isfinite(series.weather).all(axis=1)
    # Target index i: discharge i-14 through i, weather i-31 through i-2.
    flow_complete = sliding_window_view(flow_ok, 15).all(axis=1)[17:]
    weather_complete = sliding_window_view(weather_ok, 30).all(axis=1)[:-2]
    return np.flatnonzero(flow_complete & weather_complete) + 31


def select_basins(camels, stations, training, pilot):
    regions = sorted({station.region for station in stations.values()})
    regions = regions[:4] if pilot else regions
    limit = 1 if pilot else 4
    total_days = (training.end - training.start).days + 1
    panel, diagnostics = [], []
    for region in regions:
        candidates = sorted(
            (s for s in stations.values() if s.region == region),
            key=lambda s: (hashlib.sha256(f'RiverGap/v1|{s.gauge}'.encode()).hexdigest(), s.gauge),
        )
        selected = 0
        for station in candidates:
            if any((kind, station.gauge) not in camels.members for kind in ('flow', 'weather')):
                raise ValueError(f'{station.gauge}: registry station lacks paired files')
            series = camels.read(station.gauge, training)
            flows = series.flow[eligible(series)]
            fraction = len(flows) / total_days
            mean = float(flows.mean()) if len(flows) else None
            reason = 'selected'
            if fraction < 0.95:
                reason = 'coverage_below_95_percent'
            elif mean is None or not np.isfinite(mean) or mean <= 0:
                reason = 'unusable_training_mean'
            elif selected >= limit:
                reason = 'regional_limit'
            if reason == 'selected':
                high = float(np.quantile(flows, 0.90, method='linear'))
                panel.append(Basin(station.gauge, region, mean, high, len(flows)))
                selected += 1
            diagnostics.append({'gauge': station.gauge, 'region': region, 'days': len(flows), 'reason': reason})
    if not panel:
        raise ValueError('no eligible stations')
    return sorted(panel, key=lambda basin: basin.gauge), diagnostics


def build_examples(series, basin):
    index = eligible(series)
    dates = np.datetime64(series.start) + index.astype('timedelta64[D]')
    current = dates - np.timedelta64(1, 'D')
    start_year = current.astype('datetime64[Y]')
    year_length = ((start_year + np.timedelta64(1, 'Y')).astype('datetime64[D]') - start_year.astype('datetime64[D]')).astype(int)
    phase = 2 * np.pi * (current - start_year.astype('datetime64[D]')).astype(int) / year_length
    rain, low, high = series.weather.T
    temperature = (low + high) / 2
    weather_end = index - 2
    rain_windows = [sliding_window_view(rain, n)[weather_end - n + 1].sum(axis=1) for n in (3, 7, 14, 30)]
    temp_windows = [sliding_window_view(temperature, n)[weather_end - n + 1].mean(axis=1) for n in (3, 7)]
    weather = np.column_stack((rain[weather_end], *rain_windows, low[weather_end], high[weather_end],
                               *temp_windows, np.full(len(index), np.log(series.area)), np.sin(phase), np.cos(phase)))
    combined = np.empty((len(index), len(DELAYS), weather.shape[1] + 5), dtype=np.float64)
    combined[:, :, :weather.shape[1]] = weather[:, None, :]
    flow = series.flow / basin.scale
    for column, delay in enumerate(DELAYS):
        end = index - 1 - int(delay)
        combined[:, column, -5:] = np.column_stack((np.full(len(index), delay), flow[end],
            sliding_window_view(flow, 3)[end - 2].mean(axis=1),
            sliding_window_view(flow, 7)[end - 6].mean(axis=1), flow[end] - flow[end - 2]))
    return Examples(dates, series.flow[index], [series.flags[i] for i in index], weather, combined)
