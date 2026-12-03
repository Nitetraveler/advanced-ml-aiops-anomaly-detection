# Advanced ML for AIOps

## Gradient Boosting, Autoencoder Anomaly Detection and Explainability on Operational Metrics

**Author: Tariq Hussain**

![Architecture](portfolio/01_system_architecture.png)

## Project overview

End-to-end operational machine learning using causal time-series features, supervised gradient boosting, normal-only anomaly detection, explainable AI, experiment tracking and REST model serving.

## Verified completion

| Deliverable | Result |
|---|---:|
| Main tasks | 7/7 |
| Original acceptance checks | 11/11 |
| Failed acceptance checks | 0 |
| MLflow experiments | 40/40 |
| Optuna trials | 30/30 |
| Challenge metrics | 6/6 |
| Portfolio graphics | 30/30 |
| Dataset checksums | 4/4 |

![Completion](portfolio/30_completion_dashboard.png)

## Technology stack

Python 3.12, Ubuntu 24.04, Docker, XGBoost, LightGBM, Optuna, PyTorch CPU, Isolation Forest, SHAP, MLflow, statsmodels, pandas and scikit-learn.

## Datasets

- NAB temperature: 22,695 observations.
- Anomalous observations: 2,268.
- NAB EC2 latency: 4,032 observations.
- BGL logs: 2,000 records and 143 alerts.

## Measured model performance

| Model | ROC-AUC | Average precision |
|---|---:|---:|
| xgboost | 0.830296 | 0.237168 |
| lightgbm | 0.860251 | 0.278432 |
| Tuned LightGBM | 0.865407 | 0.299267 |
| autoencoder | 0.879082 | 0.319150 |
| isolation_forest | 0.990482 | 0.874932 |

Test prevalence: 10.5587%.

![Optuna](portfolio/14_optuna_optimization.png)

![Autoencoder](portfolio/15_autoencoder_learning.png)

## SHAP explainability

- Top feature: roll_std_288.
- Additivity error: 1.066e-14.
- Explained observations: 5,370.
- Calendar importance: 25.34%.

![SHAP](portfolio/21_global_shap_importance.png)

## Log classification

| Feature variant | Average precision |
|---|---:|
| content+metadata | 0.996421 |
| content_only | 0.994966 |

## Advanced challenge

| Dataset | Detector | NAB score | Detected | False episodes |
|---|---|---:|---:|---:|
| temperature | forecast | -0.100 | 1/1 | 10 |
| temperature | ae | 0.560 | 1/1 | 4 |
| temperature | lgbm | -1.200 | 1/1 | 20 |
| ec2_latency | forecast | 1.890 | 2/2 | 1 |
| ec2_latency | ae | 1.890 | 2/2 | 1 |
| ec2_latency | lgbm | 1.670 | 2/2 | 3 |

![Challenge](portfolio/29_cross_series_comparison.png)

## Deployment assurance

- MLflow registered champion model.
- Five REST predictions matched local inference.
- Missing required feature rejected with HTTP 400.
- Original validator preserved.

## Repository structure

- src/: Complete training and evaluation source.
- artifacts/: Trained models, predictions and analytical reports.
- evidence/: Execution logs and validation results.
- portfolio/: Thirty Full HD technical graphics.
- tools/: Reproduction and portfolio scripts.
- docs/: Technical documentation.

## Documentation

- [Technical report](docs/TECHNICAL_REPORT.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Limitations](docs/LIMITATIONS.md)
- [Portfolio gallery](docs/PORTFOLIO.md)
- [Challenge report](artifacts/challenge.md)
- [SHAP interpretation](artifacts/shap_answers.md)
- [Acceptance evidence](evidence/final-original-validation.txt)

## Integrity verification

    sha256sum -c evidence/SHA256SUMS

## Author

**Tariq Hussain**

GitHub: https://github.com/Nitetraveler

Educational laboratory results, not production performance guarantees.
