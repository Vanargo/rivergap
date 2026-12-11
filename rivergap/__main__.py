"""Run and audit the RiverGap study locally."""

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Camels, Period, build_examples, select_basins, station_registry
from .download import ARCHIVE, REGISTRY, verified_inputs
from .model import PARAMETERS, FitRows, fit
from .report import plot_example, write_report
from .scores import FIELDS, Evaluation, assess, independent_scores

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = ROOT / 'research_protocol.md'
PERIODS = {
    'pilot': (Period(1982, 1986), Period(1987, 1988), Period(1989, 1990)),
    'confirm': (Period(1982, 1996), Period(1997, 2002), Period(2003, 2014)),
}


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_table(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    paths = sorted((ROOT / 'rivergap').glob('*.py')) + [PROTOCOL_PATH, ROOT / 'requirements-win-py312.lock']
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def git_revision(require_clean):
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        names = list(source_hashes())
        status = subprocess.check_output(['git', 'status', '--porcelain', '--', *names], cwd=ROOT, text=True)
        if status.strip() and require_clean:
            raise ValueError('commit the verified source and protocol before the final evaluation')
        return {'commit': revision, 'changed_study_files': bool(status.strip())}
    except (OSError, subprocess.CalledProcessError) as error:
        if require_clean:
            raise ValueError('a Git record is required before the final evaluation') from error
        return {'commit': None, 'changed_study_files': True}


def peak_memory():
    if sys.platform != 'win32':
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2 ** 20 if sys.platform == 'darwin' else 1024)

    import ctypes
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak', 'working', 'peak_pool', 'pool', 'peak_nonpaged',
                                                 'nonpaged', 'pagefile', 'peak_pagefile')]

    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    counters = MemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if not read(current_process(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak / 2 ** 20


def fit_rows(camels, panel, period):
    blocks, coverage = [], []
    for basin in panel:
        example = build_examples(camels.read(basin.gauge, period), basin)
        blocks.append(FitRows(example.combined, example.weather, example.flows / basin.scale))
        coverage.append(len(example.dates))
    return FitRows(np.concatenate([block.x for block in blocks]),
                   np.concatenate([block.w for block in blocks]), np.concatenate([block.y for block in blocks])), coverage


def require_calibration(panel, counts):
    failures = [f'{basin.gauge}: {n}' for basin, n in zip(panel, counts) if n < 365]
    if failures:
        raise ValueError(f'less than 365 calibration dates for {", ".join(failures)}')


def evaluate(camels, models, panel, period, run_dir, threads):
    evaluation = Evaluation(range(period.first_year, period.last_year + 1), panel)
    quality = Counter()
    output = run_dir / 'predictions.csv.gz'
    with gzip.open(output, 'wt', encoding='utf-8', newline='', compresslevel=4) as table, threadpool_limits(limits=threads):
        writer = csv.writer(table)
        writer.writerow(FIELDS)
        for index, basin in enumerate(panel):
            values = camels.read(basin.gauge, period)
            eligible = build_examples(values, basin)
            quality.update(eligible.flags)
            if len(eligible.dates):
                evaluation.add(writer, index, eligible, models.predict(eligible))
            if (index + 1) % 8 == 0 or index + 1 == len(panel):
                print(f'Evaluated {index + 1}/{len(panel)} basins', flush=True)
    write_json(run_dir / 'observation_flags.json', dict(sorted(quality.items())))
    return evaluation, output


def coverage_records(evaluation):
    records = []
    for index, year in enumerate(evaluation.years):
        period = Period(year, year)
        expected = (period.end - period.start).days + 1
        for position, basin in enumerate(evaluation.panel):
            days = int(evaluation.counts[index, position, 0])
            records.append({'gauge': basin.gauge, 'region': basin.region, 'year': year, 'calendar_days': expected,
                            'eligible_days': days, 'excluded_days': expected - days, 'eligible_share': days / expected})
    return records


def require_pilot(path, source, inputs, dependencies):
    if path is None:
        raise ValueError('provide the successful pilot manifest with --pilot-manifest')
    pilot = json.loads(path.read_text(encoding='utf-8'))
    if (pilot['mode'], pilot['status'], pilot['source'], pilot['inputs'], pilot['dependencies']) != (
            'pilot', 'complete', source, inputs, dependencies):
        raise ValueError('the successful pilot must match the study source, inputs and dependency versions')


def run(args):
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2 ** 32:
        raise ValueError('RiverGap requires 64-bit CPython 3.12')
    started = time.monotonic()
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S.%fZ')
    run_dir = args.runs_dir / f'{args.mode}-{stamp}'
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / 'manifest.json'
    manifest = {'status': 'running', 'mode': args.mode, 'utc_timestamp': stamp, 'threads': args.threads,
                'platform': platform.platform(), 'python': sys.version, 'command': sys.argv,
                'model_parameters': PARAMETERS, 'periods': [asdict(spec) for spec in PERIODS[args.mode]]}
    write_json(manifest_path, manifest)
    print(f'Run directory: {run_dir.resolve()}', flush=True)
    try:
        pilot = args.mode == 'pilot'
        training, calibration, final = PERIODS[args.mode]
        manifest['source'] = source_hashes()
        manifest['git'] = git_revision(require_clean=not pilot)
        manifest['dependencies'] = dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()))
        if manifest['dependencies'].get('scikit-learn') != '1.7.2':
            raise ValueError('the study requires scikit-learn 1.7.2')
        print('Verifying CAMELS-US input hashes', flush=True)
        manifest['inputs'] = verified_inputs(args.data_dir)
        if not pilot:
            require_pilot(args.pilot_manifest, manifest['source'], manifest['inputs'], manifest['dependencies'])
        with Camels(args.data_dir / ARCHIVE) as camels:
            stations = station_registry(args.data_dir / REGISTRY)
            print('Selecting basins using only the training period', flush=True)
            panel, diagnostics = select_basins(camels, stations, training, pilot)
            manifest['panel'] = [asdict(basin) for basin in panel]
            write_json(run_dir / 'frozen_design.json', manifest)
            write_table(run_dir / 'selection.csv', diagnostics)
            train_rows, _ = fit_rows(camels, panel, training)
            cal_rows, calibration_counts = fit_rows(camels, panel, calibration)
            write_table(run_dir / 'calibration.csv', [{'gauge': basin.gauge, 'eligible_days': count}
                                                        for basin, count in zip(panel, calibration_counts)])
            require_calibration(panel, calibration_counts)
            direct_rows, _ = fit_rows(camels, panel, Period(training.first_year, calibration.last_year))
            models = fit(train_rows, cal_rows, direct_rows, args.threads)
            del train_rows, cal_rows, direct_rows
            manifest['before_evaluation'] = datetime.now(UTC).isoformat()
            write_json(manifest_path, manifest)
            if source_hashes() != manifest['source']:
                raise ValueError('study source changed during model fitting')
            evaluation, forecasts = evaluate(camels, models, panel, final, run_dir, args.threads)
        with threadpool_limits(limits=args.threads):
            result = assess(evaluation, pilot)
            independently = independent_scores(forecasts, panel)
        for method, expected in independently.items():
            actual = result['scores'][method]
            if actual != expected and (actual is None or expected is None or not np.isclose(actual, expected, rtol=1e-10, atol=1e-12)):
                raise ValueError(f'independent score mismatch for {method}: {expected} vs {actual}')
        result['independent_scores'] = independently
        summary, point = evaluation.summary()
        write_table(run_dir / 'metrics.csv', summary)
        write_table(run_dir / 'point_metrics.csv', point)
        write_table(run_dir / 'coverage.csv', coverage_records(evaluation))
        write_json(run_dir / 'result.json', result)
        plot_example(forecasts, run_dir / 'historical_example.png')
        manifest['resources'] = {'seconds': time.monotonic() - started, 'peak_mib': peak_memory(),
                                 'run_bytes': sum(p.stat().st_size for p in run_dir.iterdir() if p.is_file())}
        write_report(run_dir, result, summary, manifest['resources'], evaluation)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest['status'] = 'failed'
        manifest['error'] = str(error)
        raise
    finally:
        write_json(manifest_path, manifest)
    print(f"Completed {args.mode} run: {result['verdict']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=PERIODS)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--pilot-manifest', type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(args)


if __name__ == '__main__':
    main()
