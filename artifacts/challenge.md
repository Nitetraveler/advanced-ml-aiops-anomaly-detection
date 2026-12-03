# Forecast-residual detection and NAB challenge

Author: Tariq Hussain

## Methodology

Holt-Winters additive seasonality, no trend, 48 half-hour observations per seasonal cycle. Daily refitting and causal one-step forecasting use only past observations. Residual scaling uses the preceding 48 residuals.

The forecast threshold is selected using source inner-validation NAB scores. The LightGBM threshold is selected using source inner-validation F1. The autoencoder uses the official 0.995 training error quantile.

All three detectors share 30-minute decision bins. AE and LightGBM scores are aggregated using the maximum score available by each decision time.

## Results

| Series | Detector | NAB score | Detected | False episodes |
|---|---|---:|---:|---:|
| temperature | forecast | -0.100 | 1/1 | 10 |
| temperature | ae | 0.560 | 1/1 | 4 |
| temperature | lgbm | -1.200 | 1/1 | 20 |
| ec2_latency | forecast | 1.890 | 2/2 | 1 |
| ec2_latency | ae | 1.890 | 2/2 | 1 |
| ec2_latency | lgbm | 1.670 | 2/2 | 3 |

## Transfer comparison

Second-series chronological cutoff: 2014-03-15 13:16:00.

The forecast model is fitted to unlabeled target history and therefore adapts to the target scale without requiring target anomaly labels.

The autoencoder transfers fixed source weights, source normalization and its source threshold. Different measurement units and operating ranges can produce excessive reconstruction errors.

LightGBM transfers the source-trained model and source-selected threshold unchanged. Absolute temperature features and calendar dependence may not generalize to request latency.

Target labels are used only for retrospective evaluation, not for fitting or threshold selection.

## Limitations

This is a simplified event scorer, not the full official NAB scoring implementation. The small number of incidents limits statistical conclusions. Aggregation to 30-minute bins changes detection resolution relative to Task 5.

Highest observed NAB score for temperature: ae, 0.560.

Highest observed NAB score for ec2_latency: forecast, 1.890.
