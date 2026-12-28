# Early warning of intraoperative hypotension with VitalDB

**Minnkyung Kim**

A retrospective study of discrete-time survival models and adaptive frailty

[Study protocol](docs/FINAL_PROTOCOL.md) · [Exploratory follow-up](docs/EXPLORATORY.md) · [Full results](docs/RESULTS.md) · [All 27 settings](reference/metrics.csv) · [Confidence intervals](reference/intervals.csv) · [Reproduction](#reproduction)

Two patients with similar blood pressure can have different histories of hypotension during surgery. Does updating each patient's risk as observations accumulate help an alert arrive **2–5 minutes before onset**?

**The internal test did not establish an improvement in timely detection.** At thresholds fixed before testing, adaptive frailty produced 113 fewer false alerts than the discrete-time survival model. It also detected seven fewer events on time and missed 60 more events.

## Internal test results

### Primary analysis with fixed thresholds

| Five-minute risk model | Timely | Late | Missed | Timely rate | Miss rate | False alerts | False alerts/h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Discrete-time survival (DT_any) | 124 | 310 | 145 | 21.42% | 25.04% | 666 | 0.584 |
| Adaptive frailty (Adaptive_any) | 117 | 257 | 205 | 20.21% | 35.41% | 553 | 0.485 |

The difference in timely detection was **−1.21 percentage points** (adaptive minus standard survival, 95% CI −4.60 to +2.00). I paired the models' predictions for [each of the same 579 events](reference/transition.csv). Updating brought 34 events into the timely window, but 41 previously timely events became late or missed. Confidence intervals use 2,000 paired patient-level bootstrap samples.

### Secondary analysis at 0.5 false alerts per hour

The standard model exceeded the target false alert rate on the test set. To compare models at the same burden, I interpolated between the two neighboring points at the first crossing of 0.5 false alerts/h on each test curve.

| Model | Timely rate | Miss rate |
|---|---:|---:|
| MAP threshold | 17.00% | 42.56% |
| Logistic regression | 16.41% | 44.04% |
| XGBoost | 19.00% | 31.43% |
| Multi-horizon XGBoost (weight 0.75) | 17.62% | 53.20% |
| Discrete-time survival | 18.86% | 29.33% |
| Adaptive frailty | 20.73% | 34.37% |
| Adaptive frailty with preoperative data | 20.73% | 34.54% |
| Time-adjusted frailty | 21.93% | 34.72% |
| Time-varying coefficient frailty | 21.24% | 34.54% |

Compared with standard survival, adaptive frailty changed the timely rate by +1.86 percentage points (95% CI −1.76 to +4.53) and the miss rate by +5.04 points (+0.92 to +9.04). These descriptive estimates did not determine a new alert threshold or change the primary model.

## Exploratory follow-up: missed alerts and discounted adaptive frailty

**This is a post hoc analysis of a previously examined test cohort.** The original misses motivated discounting, so the replay cannot independently validate the new model.

Of 90 events detected by standard survival but missed by adaptive frailty, five had alerts suppressed and 85 never reached the adaptive threshold. At the first standard survival alert, updating reduced the score in 79 of those 85 events relative to the same model with its population prior.

I discounted older verified observations and selected a 30-minute half-life on development data. At a matched burden of 0.5 false alerts/h, the replay yielded the following estimates.

| Model | Timely rate | Miss rate |
|---|---:|---:|
| Standard survival | 18.86% | 29.33% |
| Adaptive frailty | 20.73% | 34.37% |
| Discounted adaptive frailty (30 min) | 20.90% | 29.88% |

Relative to adaptive frailty, the miss rate fell by 4.49 percentage points (95% CI −7.72 to −1.65). The timely rate changed by +0.17 points (−1.77 to +3.43). At its own fixed threshold, discounting detected 48 of the 85 selected events, including 14 on time, but **exceeded the target at 0.539 false alerts/h**. A new cohort is needed to assess generalization.

[Missed-event audit](exploratory/audit.py) · [Model implementation](exploratory/discounted.py) · [Methods, results and limitations](docs/EXPLORATORY.md) · [Aggregate tables](reference/exploratory/)

## Research process and contributions

I designed the research question, event rules and evaluation protocol. I used AI coding assistance to implement the pipeline and checked alert timing independently by replaying the signals in chronological order.

| Stage | Research decision | Implementation |
|---|---|---|
| Pilot | Inspected 50 training operations to distinguish transient dips, persistent hypotension and recurrence after recovery. | [Signal processing and events](src/analyze.py) |
| Baselines | Screened 2,191 training operations. Built 80 features from current values and 1-, 3- and 5-minute histories of mean, systolic, diastolic and pulse pressure and heart rate. Compared any onset within five minutes with onset at 2–5 minutes. | [Features](src/baseline.py), [training](src/train_expanded.py) |
| Timing | Compared a weighted subtraction of two-minute risk from five-minute risk with cumulative risk from discrete hazards. An internal split preserves the inclusive 120-second boundary on the two-second grid. | [Multi-horizon scores](src/mh_eval.py), [survival](src/survival_fit.py) |
| Individual risk | Estimated hazard offsets by five-fold cross-fitting grouped by patient. Added intercept calibration and shared lognormal frailty. Reset the posterior at each operation and updated it only after outcomes became observable. | [Cross-fitting](src/frailty_oof.py), [frailty](src/frailty_fit.py) |
| Heterogeneity | Adding age, sex, BMI, ASA class, emergency status, hypertension and diabetes reduced training frailty variance from 0.417 to 0.388 (6.8%). I also tested whether effects varied with elapsed time. | [Preoperative variables](src/preop_fit.py), [time effects](src/time_fit.py) |
| Holdout | At equal false alert rates, timely detection rose from 21.76% to 25.04% on development validation. I chose this comparison and froze the plan and thresholds before retrieving test signals. | [Protocol](docs/FINAL_PROTOCOL.md), [evaluation](src/final_eval.py), [independent replay](tests/test_final.py) |

## Cohort and endpoints

The study includes adult operations under general anesthesia with valid operative times and an arterial MAP track in [VitalDB](https://vitaldb.net/dataset/). The split used unique patients and seed 20261228. The pilot is part of training.

| Purpose | Split | Candidate operations | Eligible operations | Patients analyzed | Primary events |
|---|---|---:|---:|---:|---:|
| Training | train | 2,191 | 2,072 | 2,004 | 2,375 |
| Threshold selection | threshold | 368 | 348 | 334 | 332 |
| Development validation | tune | 538 | 513 | 503 | 579 |
| Internal test | test | 557 | 521 | 492 | 579 |

Of 557 test operations, 35 lacked usable mean arterial pressure (MAP) and one lacked eligible prediction times. The test set contributed 1,139.58 hours. Development and test sets happened to contain the same number of primary events. They shared no patients.

- **Event.** MAP below 65 mmHg for 60 consecutive seconds on a two-second grid. Onset is the first low bin. A new event requires 60 seconds of recovery. Primary events start at least 600 seconds after the beginning and 360 seconds before the end of a continuous segment.
- **Alert.** Evaluate every 30 seconds. Suppress repeat alerts for 300 seconds within the same segment. Only nonoverlapping windows that began at least 360 seconds earlier can update frailty.
- **Outcome.** Link alerts to the next event. The first linked alert is timely at 120–300 seconds before onset and late at more than zero but under 120 seconds. An event with no alert in the preceding five minutes is missed. These three proportions sum to 100%.
- **Burden.** Divide alerts without an event in the next five minutes by eligible observation hours. Boundary events count for alert linkage. Operations without events contribute observation time.

## Reproduction

### Environment and offline checks

Use Python 3.12 on macOS or Linux, a POSIX shell and curl with parallel download support. The original environment used Python 3.12.16. If XGBoost cannot load OpenMP on macOS, check your libomp installation. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
sh run.sh test
```

With no local data, 37 tests run and 26 integration tests skip. [Aggregate checks](tests/test_reference.py) verify counts, proportions, thresholds, event transitions and paired estimates. Recomputing bootstrap intervals requires local data.

### Rebuild from source data

Review the [VitalDB dataset terms](https://vitaldb.net/dataset/) before downloading. The scripts retrieve the required tracks from the VitalDB API. Use the same private working directory throughout.

```sh
export VITALDB_WORK="$HOME/vitaldb-private"
sh run.sh pilot
sh run.sh develop
sh run.sh holdout
```

Alternatively, run `sh run.sh all` once. By default the working directory is `vitaldb-private/` beside the checkout. To override the Python interpreter, set `PYTHON` to its absolute path.

| Stage | Tasks | Local outputs relative to the working directory |
|---|---|---|
| pilot | Metadata, patient splits, pilot EDA and baselines | `results/EDA.html`, `results/baseline/comparison.html` |
| develop | Training, threshold selection, development evaluation and freeze | `results/time_effects/metrics.csv`, `results/final/lock.sha256` |
| holdout | Integrity checks, test inference, replay, bootstrap and tests | `results/final/comparison.html`, `results/final/metrics.csv` |

The [freeze step](src/freeze.py) requires all 27 development thresholds to match the [original settings](reference/locked.csv). The holdout stage checks local file integrity and development prediction parity. Checksums detect changes after the local freeze. The original private model files are excluded.

If a strict check fails, inspect cohort counts, dependency versions and development outputs. Data releases, numerical libraries and hardware can affect reproducibility. Do not tune thresholds on test outcomes. Future model changes require a new independent evaluation cohort.

### Optional exploratory replay

After the holdout stage, run `sh run.sh explore` with the same private working directory. This separate command creates aggregate tables under `results/exploratory/`. See the [reproduction checks](docs/EXPLORATORY.md#reproduction).

### Compare aggregate results

```sh
# Use the VITALDB_WORK value set above.
for name in locked metrics intervals transition; do
  diff -q "reference/$name.csv" "$VITALDB_WORK/results/final/$name.csv"
done
```

Identical files produce no output. In `metrics.csv`, fixed denotes frozen thresholds and matched denotes interpolation. TES and miss_rate are proportions. FPH is false alerts per hour. Fractional counts are interpolated expectations. In `intervals.csv`, a blank reference denotes an individual model estimate. Otherwise the estimate is model minus reference.

## Repository and privacy

- [src/](src/) contains preprocessing, training, evaluation and local report generators. [run.sh](run.sh) defines execution order.
- [tests/](tests/) covers synthetic edge cases, split isolation, model behavior and independent replay.
- [docs/](docs/) records the plan and interpretation. [reference/](reference/) contains only aggregate metrics, intervals, event transitions and thresholds.
- **Keep the entire working directory private.** It can contain raw signals, identifiers, features, models, individual predictions, lead times, interactive HTML with patient traces and logs. Keep it outside version control and shared sync folders.
- [.gitignore](.gitignore) explicitly allows selected files. Review new files before extending the list. Avoid forced additions and inspect both `git diff --cached --name-only` and `git diff --cached` before committing.

## Limitations and next steps

This single-center retrospective analysis requires sufficiently observable segments. Treatment and measurement conditions may influence results. The main comparison includes intercept calibration as well as frailty updating, so it cannot isolate the contribution of updating alone. Intervals exclude retraining variability.

A future study should define acceptable limits for both false alerts and missed events in advance, then examine late or absent alerts in another institution or time period. This research code has not been validated for clinical use.

## Data attribution

Lee HC et al. [VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients](https://doi.org/10.1038/s41597-022-01411-5). *Scientific Data*, 2022.

[VitalDB Open Dataset](https://vitaldb.net/dataset/) · [Variable definitions](https://vitaldb.net/docs/?documentId=OpenDataset%2FOverview.md) · [Lee H, Jung C (2022). PhysioNet VitalDB 1.0.0](https://physionet.org/content/vitaldb/1.0.0/)

The analysis aligned signals to a two-second grid, defined events, derived features, fitted models and aggregated results. This repository does not redistribute source records.
