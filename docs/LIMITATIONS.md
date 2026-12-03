# Operational limitations

Author: Tariq Hussain

- Twelve extra duplicate timestamps were retained.
- Supervised tuning uses one chronological validation interval.
- Validation performance exceeds held-out performance.
- The champion's default 0.5 threshold produces no positive
  test predictions.
- The validation-selected threshold is evaluated separately.
- REST consistency does not establish detection effectiveness.
- SHAP explanations do not establish physical causality.
- Calendar dependence introduces schedule sensitivity.
- Autoencoder training uses labelled normal windows.
- Overlapping windows limit internal validation independence.
- Original log CV preprocessing is supplemented by a fold-local audit.
- Repeated log templates may still inflate CV performance.
- Challenge scoring is a simplified NAB implementation.
- Cross-series transfer is affected by distribution differences.
- Production deployment requires additional security and monitoring.
