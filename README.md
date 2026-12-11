# RiverGap

RiverGap evaluates next-day streamflow prediction intervals when recent gauge readings are delayed. It compares two ways of estimating a nominal 90% interval from the same point forecast. One also uses the absolute difference between two point predictions. Both point models use weather, basin area and calendar inputs, and one also uses the available streamflow history. The comparison uses the same dates, observations, and delay scenarios for both methods. See the [Russian summary](README.ru.md) and [research protocol](research_protocol.md).

The study uses archived CAMELS-US observations. Its conclusions apply to the selected basins and simulated delays. The [evidence review](evidence_review.md) documents the prior work and scope of the comparison. The [US Army Corps of Engineers' HEC-HMS manual](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/4.12/forecasting-streamflow/forecast-alternatives) describes the role of recent observations in operational forecasting.

## Results

Across the available days in 72 basins and water years 2003–2014, RiverGap's mean interval score was 0.77% lower than the score of the same approach without the disagreement input at 3- and 7-day delays. This is a descriptive result. Three of the 864 basin-year combinations had no observed flow values, so the prespecified confirmatory criterion could not be evaluated. On high-flow days, the direct-quantile model had a lower interval score than RiverGap at both delays. [Report in Russian](results/report.md) · [Machine-readable results](results/result.json) · [Reproduction record](results/reproduction.json)

## Reproduce on Windows

Use 64-bit CPython 3.12 and run these commands from the repository root in PowerShell. The data download is about 3.4 GB and can temporarily use about twice that much disk space.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r requirements-win-py312.lock
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m rivergap.download
.\.venv\Scripts\python.exe -m rivergap pilot
```

The pilot prints its output directory. To run the final comparison from a clean Git checkout, pass the completed pilot's manifest. The program checks that the inputs, study code, and dependency versions agree with the pilot. Use `--threads` to set the CPU thread limit.

```powershell
$pilotManifest = Get-ChildItem runs -Directory -Filter 'pilot-*' |
    Sort-Object Name -Descending | Select-Object -First 1 |
    ForEach-Object { Join-Path $_.FullName 'manifest.json' }
.\.venv\Scripts\python.exe -m rivergap confirm --pilot-manifest $pilotManifest
```

Each run has its own output directory. `report.md` and `historical_example.png` summarize the comparison. `predictions.csv.gz` holds the paired predictions and observed targets. `result.json` includes the main result and a separate recalculation from the saved predictions. `metrics.csv` and `coverage.csv` document performance and data availability. `frozen_design.json` records the selected basins and the study setup before final evaluation. Check `manifest.json` for the execution status, input fingerprints, software versions, and measured resource use.

## Data and contributions

The project reads the time series and station registry from [NCAR CAMELS-US](https://zenodo.org/records/15529996), under CC BY 4.0. It aligns the archive by calendar date, constructs simulated information delays and normalizes streamflow using the training period. Cite [Newman et al. (2015)](https://doi.org/10.5194/hess-19-209-2015) for the time series and [Addor et al. (2017)](https://doi.org/10.5194/hess-21-5293-2017) for catchment attributes. The raw archive and local run directories are stored outside version control.

The archive's `readme_streamflow.txt` identifies discharge in cubic feet per second and marks missing flow as −999. The Daymet header identifies precipitation in mm/day and minimum and maximum temperature in °C, and `readme_basin_mean_forcing.txt` identifies basin area in m². An inspected Daymet row had `Hr=12`, although the archive README describes that field as zero. RiverGap uses calendar dates as specified in the protocol, with weather available through the day before the forecast origin. See the [publisher's archive](https://zenodo.org/records/15529996#files) and the [Daymet leap-year convention](https://daymet.ornl.gov/overview#calendar).

John approved the research question and development scope. Codex implemented the data and evaluation workflow, wrote the checks, and prepared the reproducibility instructions. The run records document the checks and calculations actually performed.
