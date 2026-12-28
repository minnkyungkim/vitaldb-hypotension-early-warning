# Final internal test of intraoperative hypotension alerts

[Protocol](FINAL_PROTOCOL.md) · [All 27 model settings](../reference/metrics.csv) · [Confidence intervals](../reference/intervals.csv) · [Event transitions](../reference/transition.csv)

**The test did not support the primary hypothesis.** Adaptive frailty produced 113 fewer false alerts than five-minute discrete-time survival, but detected seven fewer events on time and missed 60 more. With false alerts matched at 0.5 per hour, the interval for timely detection still included zero and the miss rate remained higher.

## Population and design

The initial question concerned preoperative information. After reviewing development results, I selected the effect of frailty updating on timely detection as the primary comparison. I recorded the internal protocol and checksums for fitted models and thresholds before downloading test signals. There was no public preregistration.

The analysis used 2,072 operations for training, 348 for threshold selection and 513 for development validation. After freezing the models, I retrieved four signal tracks for all 557 test operations in 528 patients. I excluded 35 operations without usable MAP and one without eligible prediction times. The remaining 521 operations in 492 patients contributed 1,139.58 eligible hours and 123,631 prediction times. There were 579 primary events across 199 operations in 186 patients. Development validation also contained 579 primary events, with no overlap in patients or operations.

An event required MAP below 65 mmHg for 60 seconds. Primary onsets occurred at least 600 seconds after the start of a continuous segment and at least 360 seconds before its end. Alerts were evaluated every 30 seconds with five-minute suppression after an alert. The first alert linked to an onset was timely at 120–300 seconds before onset and late at less than 120 seconds. No linked alert meant a miss. An alert without a subsequent event within five minutes was false. Linkage included boundary events, so alert precision and primary event detection use different denominators.

## Primary analysis

The thresholds were approximately 0.268098 for Adaptive_any and 0.299788 for DT_any. Analysis used the [full stored precision](../reference/locked.csv). The adaptive model added intercept calibration, shared lognormal frailty and posterior updates to the standard model. Each operation started with a fresh prior. Only nonoverlapping windows at least 360 seconds old contributed to updates.

| Fixed policy | Timely | Late | Missed | Timely rate | Miss rate | False alerts/h | Alert PPV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive frailty | 117 | 257 | 205 | 20.21% | 35.41% | 0.485 | 43.69% |
| Standard survival | 124 | 310 | 145 | 21.42% | 25.04% | 0.584 | 42.29% |

| Adaptive minus standard | Estimate | 95% CI |
|---|---:|---:|
| Timely detection, percentage points | −1.21 | −4.60 to +2.00 |
| Miss rate, percentage points | +10.36 | +5.96 to +15.51 |
| False alerts per hour | −0.099 | −0.156 to −0.046 |

The comparator exceeded the target false alert rate, so the two policies imposed different burdens. Giving equal weight to each patient with events yielded timely rates of 14.04% for adaptive frailty and 19.87% for standard survival.

### Where did the alerts change?

Rows show the original survival model. Columns show adaptive frailty.

| Original outcome | Timely | Late | Missed |
|---|---:|---:|---:|
| Timely | 83 | 11 | 30 |
| Late | 23 | 227 | 60 |
| Missed | 11 | 19 | 115 |

Updating brought 34 previously late or missed events into the timely window. Of the 124 previously timely events, 41 became late or missed. Adaptive frailty produced 553 false alerts among 982 alerts, compared with 666 among 1,154 for standard survival.

## Secondary analysis at 0.5 false alerts per hour

The timely detection difference was +3.28 percentage points on development validation and +1.86 on the test set (95% CI −1.76 to +4.53). The test miss rate difference was +5.04 points (+0.92 to +9.04). These rates use interpolation between neighboring operating points.

| Model or rule | Timely rate | Miss rate |
|---|---:|---:|
| MAP threshold | 17.00% | 42.56% |
| Logistic regression | 16.41% | 44.04% |
| XGBoost | 19.00% | 31.43% |
| Multi-horizon 0.75 | 17.62% | 53.20% |
| Standard survival | 18.86% | 29.33% |
| Adaptive frailty | 20.73% | 34.37% |
| Adaptive frailty with preoperative data | 20.73% | 34.54% |
| Time-adjusted frailty | 21.93% | 34.72% |
| Time-varying coefficient frailty | 21.24% | 34.54% |

The time-adjusted model had the highest point estimate. Its timely rate exceeded adaptive frailty by 1.21 percentage points (95% CI −0.45 to +4.18). Adding preoperative variables to adaptive frailty changed the timely rate by 0.00 points. These comparisons were exploratory. The primary model remained unchanged.

## Validation and limitations

I used 2,000 paired patient bootstrap samples, retaining the fixed cutoffs for the primary comparison and repeating interpolation for each secondary sample. An independent forward scan verified lead times and false alert counts for both primary models. Confidence intervals exclude retraining variability.

The analysis required sufficient observable time. Treatment effects and institutional differences remain uncontrolled. This internal retrospective evaluation cannot establish clinical benefit or external generalizability. Testing future changes requires an independent cohort.
