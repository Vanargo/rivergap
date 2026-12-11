"""Produce a readable run report and one deterministically selected historical illustration."""

import csv
import gzip
from datetime import date

VERDICTS = {
    'pilot': 'Пробный запуск', 'unavailable': 'Подтверждающий вывод недоступен',
    'practical_benefit': 'Подтверждена практически заметная польза в данном эксперименте',
    'worse': 'Ухудшение', 'below_practical_threshold': 'Практический выигрыш ниже заданного порога',
    'inconclusive': 'Результат недостаточно определён для H1',
}
REASONS = {
    'missing_evaluation_basin_year': 'в некоторых бассейнах есть годы без пригодных наблюдений',
    'zero_comparison_score': 'основная оценка способа сравнения равна нулю',
    'zero_comparison_score_in_resample': 'оценка способа сравнения равна нулю в одном или нескольких пересчётах',
}


def number(value):
    return 'недоступно' if value is None else f'{value:.6g}'


def write_report(run_dir, result, summary, resources, evaluation):
    status = VERDICTS[result['verdict']]
    lines = ['# RiverGap', '', f'**{status}.**', '']
    if result['reason']:
        lines += [f"Причина ограничения вывода — {REASONS[result['reason']]}", '']
    years = evaluation.years
    lines += [f'Годы оценки — {years[0]}–{years[-1]}. Бассейнов в утверждённом наборе — {len(evaluation.panel)}.', '',
              'Оценка учитывает ширину диапазона и штраф за выход наблюдения за его границы. Меньшая оценка лучше.', '',
              '## Сравнение при задержках 3 и 7 суток', '', '| Способ | Оценка |', '|---|---:|']
    lines += [f'| {method} | {number(score)} |' for method, score in result['scores'].items()]
    change = number(result['delta_percent'])
    if result['delta_percent'] is not None:
        change += '%'
    lines += ['', f"Изменение основной оценки — **{change}**. Положительное значение соответствует улучшению.",
              f"Абсолютная разница оценок — {number(result['absolute_difference'])} в единицах нормированного расхода.", '']
    for length, values in result['intervals'].items():
        shown = f'{values[0]:.4g}% … {values[1]:.4g}%' if values else 'недоступен'
        lines.append(f'- 95%-й диапазон для изменения оценки, при пересчёте группами по {length} г. — {shown}.')
    if result['intervals']:
        lines += ['', 'При пересчёте способы сравниваются на одних и тех же повторно выбранных годах. '
                  'Оценка неопределённости относится к выбранным рекам и обученным моделям. '
                  'Изменение результата при исключении каждого отдельного года приведено в `result.json`.']
    lines += ['', '## Все задержки', '', '| Задержка, сут. | Способ | Оценка | Попадания, % | Ширина | Ниже, % | Выше, % | Дней |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['group'] == 'all':
            lines.append(f"| {row['delay']} | {row['method']} | {row['score']:.4f} | {row['coverage']:.2%} | "
                         f"{row['width']:.4f} | {row['below']:.2%} | {row['above']:.2%} | {row['rows']} |")
    lines += ['', 'Значения в таблице усреднены с равным весом бассейнов. Число дней — сумма по бассейнам.',
              'Отдельные оценки по областям, годам и высокому стоку находятся в `metrics.csv`.',
              'Сравнение точечных прогнозов находится в `point_metrics.csv`. Полнота наблюдений — в `coverage.csv`.', '',
              'Данные взяты из архива CAMELS-US. Вывод относится к выбранным рекам и заданным сценариям искусственной задержки. '
              'Длительные реальные перебои могут приходиться на даты, исключённые правилами отбора.', '',
              '[Архив NCAR](https://zenodo.org/records/15529996) · [Newman и соавторы](https://doi.org/10.5194/hess-19-209-2015) · '
              '[Addor и соавторы](https://doi.org/10.5194/hess-21-5293-2017)', '',
              '## Повторение и затраты', '',
              'В `manifest.json` приведены контрольные суммы, версии среды и параметры запуска.',
              f"Расчёт и проверка заняли {resources['seconds']:.1f} с. Пик памяти процесса — {resources['peak_mib']:.1f} МиБ.", '']
    if (run_dir / 'historical_example.png').exists():
        lines += ['![Архивный пример для двух задержек](historical_example.png)', '',
                  'Для иллюстрации взяты первые 90 пригодных дней первого бассейна с результатом, в порядке его номера. '
                  'Пропуски показаны разрывами. Числа для вывода рассчитаны по всем пригодным дням.', '']
    (run_dir / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def plot_example(path, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rows = {3: {}, 7: {}}
    with gzip.open(path, 'rt', newline='', encoding='utf-8') as stream:
        first = None
        for row in csv.DictReader(stream):
            first = first or row['gauge_id']
            if row['gauge_id'] != first or len(rows[7]) >= 90:
                break
            delay = int(row['delay'])
            if delay in rows:
                scale = float(row['scale_cfs'])
                day = date.fromisoformat(row['target_date'])
                rows[delay][day] = (float(row['flow_cfs']), scale * float(row['rivergap_lower']),
                                    scale * float(row['rivergap_upper']))
    if not rows[7]:
        return
    days = np.arange(min(rows[7]), max(rows[7]) + date.resolution, dtype='datetime64[D]')
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.7), sharex=True, constrained_layout=True)
    fig.suptitle(f'RiverGap · historical example · USGS {first}')
    for axis, (delay, values) in zip(axes, rows.items()):
        observed, lower, upper = np.array([values.get(day.astype(object), (np.nan,) * 3) for day in days]).T
        axis.fill_between(days, lower, upper, alpha=0.25, color='#186873', label='90% forecast interval')
        axis.plot(days, observed, color='#172923', linewidth=1.1, label='Observed streamflow')
        axis.set(title=f'{delay}-day observation delay', ylabel='Streamflow (ft³/s)')
        axis.legend(loc='upper right', frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)
