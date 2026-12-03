# SHAP interpretation and operational assurance

Author: Tariq Hussain

1. Long-window features dominate the two compared rolling-window families, with aggregate mean absolute SHAP values of 0.2358 for long windows and 0.0997 for short windows. This is consistent with sustained drift or persistent changes in the operating regime, rather than exclusively sudden spikes. This describes model behaviour, not proof of the physical failure mechanism.

2. Calendar features contribute 25.34% of total mean absolute SHAP importance (material under a descriptive 5% threshold); dependence on calendar features could cause false alarms or missed incidents when operating schedules change.

3. The maximum additivity error of 1.066e-14 shows that the base log-odds plus individual feature contributions reconstruct the model's raw output, providing a numerically traceable explanation for alert review and audit without establishing causality.

## Task 6: Operational log classifier deployment

The metadata model achieved PR-AUC 0.9964, while content-only achieved 0.9950. The difference is +0.0015. I would not deploy the metadata model solely on the strength of these shuffled cross-validation results. Level may encode the alert decision itself, creating a target-proxy leakage risk. Content-only is preferable for independent alert detection, subject to chronological and unseen-template validation before production deployment.

The original evaluation fits the vocabulary before cross-validation. An additional fold-local audit fits preprocessing only on training folds. Its metadata PR-AUC is 0.9964, and content-only PR-AUC is 0.9950. Repeated log templates and shuffled temporal records remain potential sources of optimistic performance.
