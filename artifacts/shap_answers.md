# SHAP interpretation and operational assurance

Author: Tariq Hussain

1. Long-window features dominate the two compared rolling-window families, with aggregate mean absolute SHAP values of 0.2358 for long windows and 0.0997 for short windows. This is consistent with sustained drift or persistent changes in the operating regime, rather than exclusively sudden spikes. This describes model behaviour, not proof of the physical failure mechanism.

2. Calendar features contribute 25.34% of total mean absolute SHAP importance (material under a descriptive 5% threshold); dependence on calendar features could cause false alarms or missed incidents when operating schedules change.

3. The maximum additivity error of 1.066e-14 shows that the base log-odds plus individual feature contributions reconstruct the model's raw output, providing a numerically traceable explanation for alert review and audit without establishing causality.
