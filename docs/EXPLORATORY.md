# Exploratory analysis of missed alerts and discounted adaptive frailty

**Evidence status.** The original [internal test](RESULTS.md) did not establish an improvement in timely detection. Reviewing its missed events motivated the new model. The test cohort therefore informed the research question, even though half-life selection used development data. All results below from that cohort are **post hoc, exploratory replays**. Independent confirmation requires new data.

[Audit code](../exploratory/audit.py) · [Discounted model](../exploratory/discounted.py) · [Aggregate results](../reference/exploratory/) · [Reproduction](#reproduction)

## Which events did adaptive frailty miss?

The original internal test comprised 521 operations in 492 patients, 1,139.58 eligible hours and 579 primary events. The discrete-time survival model detected 434 events. Of these, the original adaptive model detected 344 and missed 90. In the reverse direction, adaptive frailty detected 30 events that standard survival missed, giving a net increase of 60 misses.

For five of the 90 events, scores reached the adaptive threshold but the five-minute repeat-alert rule suppressed the alert. The remaining **85 events in 70 operations and 69 patients** never reached the threshold at any eligible prediction time linked to the event. The original survival alerts were timely for 29 and late for 56. Median lead time was 66 seconds.

### How did the score change at the same instant?

I held the signal history and fitted hazard model fixed at the first standard survival alert for each event. Marginal frailty averages over the population distribution. Adaptive frailty averages over the posterior given verified history in that operation. This comparison isolates the score change associated with the history update while retaining the same intercept and prior distribution.

- Scores fell in 79 events, were unchanged in three and rose in three. The median paired change was **−4.66 percentage points** (interquartile range −6.89 to −2.17). The marginal and adaptive medians were 26.98% and 23.09%. A median paired change need not equal a difference of medians.
- In 54 events, verified windows existed but contained no prior onset. All 54 scores fell, with a median change of −5.29 points. Among 28 events with at least one prior onset, 25 scores fell. Three events had no verified history.
- Among the 82 events with history, the median effect of adding just the latest verified window was −0.21 points. Accumulated evidence may have mattered more than the latest update. Selecting events by their low adaptive scores limits how far this explanation generalizes.

[Counts](../reference/exploratory/audit/summary.csv) · [History groups](../reference/exploratory/audit/history.csv) · [Quartiles](../reference/exploratory/audit/quartiles.csv)

| Minutes before onset | Events | Median MAP, mmHg | Standard survival | Marginal frailty | Adaptive frailty |
|---|---:|---:|---:|---:|---:|
| 4–5 | 79 | 71 | 10.36% | 8.47% | 6.56% |
| 3–4 | 79 | 70 | 11.54% | 9.43% | 7.86% |
| 2–3 | 79 | 69 | 15.97% | 12.99% | 10.18% |
| 1–2 | 79 | 68 | 20.62% | 16.70% | 14.00% |
| 0–1 | 78 | 66 | 32.17% | 25.82% | 21.86% |

The [trajectory](../reference/exploratory/audit/trajectory.csv) uses each event's last eligible tick in each minute, with lead time greater than the lower bound and at most the upper bound. Each risk column is the median predicted five-minute risk. The events contributing to each row can differ.

### Separating score changes from threshold changes

At the adaptive cutoff of 26.81%, replacing the posterior with the population distribution brought 53 of 85 events to threshold. Replaying full operations yielded 52 alerts for these events after suppression. Keeping adaptive scores but using the marginal cutoff of 24.10% detected 38. The interventions overlap and cannot be added.

In the [crossing groups](../reference/exploratory/audit/groups.csv), 26 events reached threshold only when updating was removed, 11 only when the cutoff was lowered, 27 under either change and 21 only under both changes. The [full replay](../reference/exploratory/audit/policies.csv) shows why selected-event recovery alone is insufficient. Removing updates at the adaptive cutoff increased total misses from 205 to 208.

## Discounted Adaptive Frailty

I kept the trained signal model, intercept, prior and quadrature grid fixed. Each nonoverlapping five-minute observation window becomes available only after a further minute for outcome confirmation. For verification time v, prediction time t and half-life H in the same units, a verified window contributes weight **2^−((t − v)/H)**. Future windows have zero weight.

The implementation sums weighted log-likelihood contributions, adds the original log prior once and normalizes across the 81 quadrature nodes. It integrates five-minute survival over those posterior weights and resets history at each operation. Both event and event-free evidence decay. A 30-minute half-life retains 50%, 25% and 6.25% of a contribution after 30, 60 and 120 minutes.

### Half-life selection at 0.5 false alerts per hour

On 513 development operations, I restricted the six candidates to miss rates no higher than cumulative adaptive frailty, then maximized timely detection and broke ties by lower miss rate. **30 minutes** tied with 120 minutes for timely detection and had fewer misses. I retained that choice for the exploratory replay.

| Half-life | Development timely | Development missed | Replay timely | Replay missed |
|---|---:|---:|---:|---:|
| No decay | 25.04% | 29.36% | 20.73% | 34.37% |
| 5 min | 23.49% | 27.98% | 18.65% | 29.88% |
| 10 min | 24.20% | 26.92% | 20.38% | 27.81% |
| 20 min | 24.70% | 26.25% | 20.73% | 29.88% |
| **30 min** | **25.39%** | **27.29%** | **20.90%** | **29.88%** |
| 60 min | 25.04% | 27.81% | 20.21% | 31.43% |
| 120 min | 25.39% | 28.50% | 19.69% | 33.33% |

[Development](../reference/exploratory/discounted/development.csv) · [Selection](../reference/exploratory/discounted/choice.txt) · [All replay models and budgets](../reference/exploratory/discounted/replay.csv)

### Matched burden and uncertainty

Each curve was interpolated at its first crossing of 0.5 false alerts/h. The differences below are 30-minute discounting minus the comparator, in percentage points. Higher timely detection and lower miss rates are favorable.

| Comparator | Timely difference (95% CI) | Miss difference (95% CI) |
|---|---:|---:|
| Adaptive frailty | +0.17 (−1.77 to +3.43) | −4.49 (−7.72 to −1.65) |
| Discrete-time survival | +2.04 (−0.49 to +5.02) | +0.55 (−3.14 to +3.95) |
| XGBoost | +1.90 (−1.83 to +5.40) | −1.55 (−5.20 to +3.76) |

The [paired intervals](../reference/exploratory/discounted/paired.csv) use 2,000 patient bootstrap samples with interpolation repeated in each sample. They exclude retraining, hypothesis generation and model selection uncertainty. No multiplicity correction was applied. The reduction in misses relative to adaptive frailty warrants replication. Neither outcome establishes superiority over standard survival.

### Fixed thresholds and the original 85 misses

Thresholds came from 348 separate operations. This diagnostic crosses the two score functions with both thresholds. All rows use the same five-minute alert suppression rule. The observed false alert burden varies.

| Scores | Cutoff | Detected of 85 | Timely of 85 | Timely of 579 | Missed of 579 | False alerts/h |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive | 26.81% | 0 | 0 | 117 | 205 | 0.485 |
| Adaptive | 25.11% | 24 | 5 | 124 | 175 | 0.579 |
| Discounted | 26.81% | 30 | 10 | 112 | 194 | 0.446 |
| Discounted | 25.11% | 48 | 14 | 130 | 161 | 0.539 |

The median peak score among the 85 events rose from 23.49% to 25.68%. With its own cutoff, the discounted model detected 48 of these events, 14 on time and 34 late. Across all primary events, it gained 58 detections and lost 14. False alerts increased from 553 to 614, **exceeding the 0.5/h target**. The recovery of 48 events includes the effects of both discounting and changing the threshold.

[Thresholds](../reference/exploratory/discounted/thresholds.csv) · [Crossed policies](../reference/exploratory/discounted/crosscheck.csv) · [Event transitions](../reference/exploratory/discounted/switches.csv)

## Reproduction

After the [original pipeline](../README.md#reproduction), keep the same private working directory and run the optional extension from the repository root.

```sh
sh run.sh explore
sh run.sh test
diff -qr reference/exploratory "${VITALDB_WORK:-../vitaldb-private}/results/exploratory"
```

The extension reads local model and score caches. It requires no new data downloads or model retraining. It writes aggregates to the private working directory. The original protocol, main results and default pipeline remain unchanged. Offline tests check the decay rule, verification boundary, operation reset, infinite half-life limit and aggregate consistency. Full replay also checks the original predictions and verifies recursive weights against direct summation.

For a future independent study, freeze the half-life, threshold and acceptable miss and false alert rates before accessing a new cohort. Evaluate first and recurrent events separately to assess whether discounting removes useful evidence of recurrence.
