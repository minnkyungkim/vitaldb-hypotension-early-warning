# Final internal test protocol, version 1

This English translation records the internal plan fixed after development validation and before downloading test signals. The plan was not publicly preregistered. The original question about the added value of preoperative information became secondary.

At 0.5 false alerts per hour on development validation, adding patient-specific updating to five-minute survival risk increased timely detection from 21.76% to 25.04%. The miss rate rose from 28.15% to 29.36%. These findings motivated one primary comparison.

## Hypothesis and decision rule

The primary hypothesis is that Adaptive_any detects a higher proportion of events 2–5 minutes before onset than DT_any. Both use the same physiological signals and five-minute cumulative risk. The frailty stage includes intercept and distributional calibration in addition to within-operation updating.

Use the [27 frozen settings](../reference/locked.csv) selected on the threshold selection set with a target of at most 0.5 false alerts per hour. No refitting, recalibration or model reselection is allowed on test data.

The primary effect is the difference in event-level timely detection rates, Adaptive_any minus DT_any. Use 2,000 paired bootstrap samples of patients with replacement, seed 20261228, and a two-sided 95% percentile interval. The lower confidence bound must exceed zero to support improvement. Do not claim superiority within budget if the adaptive model exceeds 0.5 false alerts per hour or exceeds the comparator rate by more than 0.05 per hour.

## Secondary analyses

Report miss rate and observed false alerts per hour alongside timely detection. No noninferiority margin was specified. Explore all comparators, event transitions at fixed thresholds, the contribution of preoperative variables and elapsed time effects.

For a descriptive comparison at equal burden, interpolate between the two adjacent points at the first crossing of 0.5 false alerts per hour on each test curve. Repeat interpolation in each bootstrap sample. These estimates must not determine a deployment threshold.

## Test population and alert replay

Apply the same preprocessing to all 557 operations assigned to the test split by patient. Exclude operations with no eligible prediction times and document the reasons.

- Retain the primary event definition of MAP below 65 mmHg for at least 60 seconds. The first low bin marks onset. Require at least 600 seconds of continuous observation before onset and 360 seconds afterward.
- Evaluate every 30 seconds. Suppress repeat alerts for 300 seconds within each continuous segment.
- The first linked alert is timely at 120–300 seconds before onset, late at more than zero but under 120 seconds, and absent for a missed event.
- Count an alert as false if the next five minutes contain no event. Include boundary events in linkage and operations without events in the burden denominator.
- Reset frailty at each operation. Only nonoverlapping observations starting at least 360 seconds before the current prediction time may update the posterior.

This is a retrospective holdout from the same institution. External validation remains necessary. All comparisons beyond the single primary contrast are exploratory, with no multiplicity adjustment for those test-set comparisons.
