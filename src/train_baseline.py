import json
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier

from common import ART, EXPERIMENT, load_series, split_masks
from features import make_features

X, y = make_features(load_series()[0])
m = split_masks(X.index)

Xtr, ytr = X[m["train"]], y[m["train"]]
Xte, yte = X[m["test"]], y[m["test"]]

assert X.shape == (22408, 17)
assert len(Xtr) == 17038
assert len(Xte) == 5370
assert Xtr.index.max() < Xte.index.min()

spw = float((ytr == 0).sum() / (ytr == 1).sum())

print(
    f"train={len(Xtr)} test={len(Xte)} "
    f"test positive rate={yte.mean():.3f} "
    f"scale_pos_weight={spw:.2f}"
)

models = {
    "xgboost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        scale_pos_weight=spw,
        eval_metric="aucpr",
        n_jobs=2,
        random_state=42
    ),
    "lightgbm": lgb.LGBMClassifier(
        n_estimators=300,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        n_jobs=2,
        random_state=42,
        verbose=-1
    )
}

mlflow.set_experiment(EXPERIMENT)

results = {}
run_ids = {}

predictions = pd.DataFrame(
    {"label": yte.to_numpy()},
    index=Xte.index
)

for name, model in models.items():
    with mlflow.start_run(run_name=f"baseline-{name}") as run:
        print(f"Training {name}...", flush=True)

        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0

        p = model.predict_proba(Xte)[:, 1]

        assert len(p) == len(yte)
        assert np.isfinite(p).all()

        res = {
            "roc_auc": float(roc_auc_score(yte, p)),
            "pr_auc": float(average_precision_score(yte, p)),
            "f1_at_0.5": float(
                f1_score(yte, (p >= 0.5).astype(int))
            ),
            "fit_seconds": float(fit_s)
        }

        mlflow.log_params({
            "model": name,
            **{
                k: v for k, v in model.get_params().items()
                if k in (
                    "n_estimators",
                    "max_depth",
                    "num_leaves",
                    "learning_rate",
                    "scale_pos_weight"
                )
            }
        })

        mlflow.log_metrics(res)

        results[name] = res
        predictions[name] = p
        run_ids[name] = run.info.run_id

        print(
            f"{name:9s} "
            f"ROC-AUC={res['roc_auc']:.3f} "
            f"PR-AUC={res['pr_auc']:.3f} "
            f"F1@0.5={res['f1_at_0.5']:.3f} "
            f"fit={fit_s:.1f}s"
        )

results["test_positive_rate"] = float(yte.mean())
results["train_rows"] = len(Xtr)
results["test_rows"] = len(Xte)
results["scale_pos_weight"] = spw
results["run_ids"] = run_ids

with open(ART / "metrics_baseline.json", "w") as f:
    json.dump(results, f, indent=2)

predictions.to_csv(ART / "baseline_predictions.csv")

print("Saved artifacts/metrics_baseline.json")
print("Saved artifacts/baseline_predictions.csv")
