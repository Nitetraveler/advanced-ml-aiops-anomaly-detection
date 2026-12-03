import json

import joblib
import lightgbm as lgb
import mlflow
import optuna
import pandas as pd

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

from common import ART, EXPERIMENT, MODEL_NAME, load_series, split_masks
from features import make_features

N_TRIALS = 30

X, y = make_features(load_series()[0])
m = split_masks(X.index)

Xi, yi = X[m["inner_train"]], y[m["inner_train"]]
Xv, yv = X[m["inner_valid"]], y[m["inner_valid"]]
Xtr, ytr = X[m["train"]], y[m["train"]]
Xte, yte = X[m["test"]], y[m["test"]]

assert Xi.index.max() < Xv.index.min()
assert Xv.index.max() < Xte.index.min()

print("Inner training:", Xi.shape)
print("Inner validation:", Xv.shape)
print("Full training:", Xtr.shape)
print("Held-out test:", Xte.shape)


def build(params, ytrain):
    spw = float((ytrain == 0).sum() / (ytrain == 1).sum())

    return lgb.LGBMClassifier(
        **params,
        subsample_freq=1,
        scale_pos_weight=spw,
        n_jobs=2,
        random_state=42,
        verbose=-1
    )


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 600, step=50
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-3, 0.2, log=True
        ),
        "num_leaves": trial.suggest_int(
            "num_leaves", 8, 64
        ),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", 10, 200
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.5, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1e-3, 10.0, log=True
        ),
    }

    with mlflow.start_run(
        run_name=f"trial-{trial.number:02d}",
        nested=True
    ):
        model = build(params, yi).fit(Xi, yi)

        ap = float(average_precision_score(
            yv, model.predict_proba(Xv)[:, 1]
        ))

        mlflow.log_params(params)
        mlflow.log_metric("val_pr_auc", ap)

        print(
            f"Trial {trial.number + 1:02d}/{N_TRIALS}: "
            f"validation PR-AUC={ap:.6f}",
            flush=True
        )

    return ap


mlflow.set_experiment(EXPERIMENT)
optuna.logging.set_verbosity(optuna.logging.WARNING)

with mlflow.start_run(run_name="optuna-lightgbm") as parent:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="lgbm-machine-temp"
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        show_progress_bar=False
    )

    assert len(study.trials) == N_TRIALS
    assert all(
        t.state == optuna.trial.TrialState.COMPLETE
        for t in study.trials
    )

    print(
        f"Best validation PR-AUC: {study.best_value:.6f} "
        f"(trial {study.best_trial.number})"
    )

    print("Best parameters:")
    print(json.dumps(study.best_params, indent=2))

    # Select challenge threshold using inner validation only.
    inner_model = build(study.best_params, yi).fit(Xi, yi)
    pv = inner_model.predict_proba(Xv)[:, 1]

    precision, recall, thresholds = precision_recall_curve(yv, pv)

    f1 = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(f1.argmax())
    threshold = float(thresholds[best_index])

    pd.DataFrame({
        "label": yv.to_numpy(),
        "probability": pv
    }, index=Xv.index).to_csv(
        ART / "tuned_validation_predictions.csv"
    )

    print("Validation-selected threshold:", threshold)

    # Refit using all training observations.
    final = build(study.best_params, ytr).fit(Xtr, ytr)

    p = final.predict_proba(Xte)[:, 1]

    test = {
        "test_roc_auc": float(roc_auc_score(yte, p)),
        "test_pr_auc": float(average_precision_score(yte, p))
    }

    print(
        f"Test ROC-AUC={test['test_roc_auc']:.6f} "
        f"Test PR-AUC={test['test_pr_auc']:.6f}"
    )

    mlflow.log_params({
        f"best_{k}": v
        for k, v in study.best_params.items()
    })

    mlflow.log_metrics({
        "best_val_pr_auc": study.best_value,
        "validation_selected_threshold": threshold,
        "validation_best_f1": float(f1[best_index]),
        **test
    })

    trials = study.trials_dataframe()

    trials[["number", "value"]].sort_values(
        "value", ascending=False
    ).to_csv(ART / "optuna_trials.csv", index=False)

    trials.to_csv(
        ART / "optuna_trials_full.csv", index=False
    )

    pd.DataFrame({
        "label": yte.to_numpy(),
        "probability": p,
        "prediction": final.predict(Xte)
    }, index=Xte.index).to_csv(
        ART / "tuned_test_predictions.csv"
    )

    for name in (
        "optuna_trials.csv",
        "optuna_trials_full.csv",
        "tuned_validation_predictions.csv",
        "tuned_test_predictions.csv"
    ):
        mlflow.log_artifact(str(ART / name))

    signature = infer_signature(
        Xte, final.predict(Xte)
    )

    info = mlflow.lightgbm.log_model(
        final,
        artifact_path="model",
        signature=signature,
        input_example=Xte.head(3),
        registered_model_name=MODEL_NAME
    )

    parent_id = parent.info.run_id

client = MlflowClient()

versions = [
    v for v in client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )
    if v.run_id == parent_id
]

assert versions, "Registered version not found"

version = max(int(v.version) for v in versions)

client.set_registered_model_alias(
    MODEL_NAME, "champion", str(version)
)

champion = client.get_model_version_by_alias(
    MODEL_NAME, "champion"
)

assert champion.status == "READY"
assert int(champion.version) == version

print(
    f"Registered {MODEL_NAME} version {version} "
    "with alias 'champion'"
)

joblib.dump(final, ART / "lgbm_tuned.joblib")

summary = {
    **test,
    "best_val_pr_auc": float(study.best_value),
    "best_params": study.best_params,
    "best_trial": study.best_trial.number,
    "model_version": version,
    "n_trials": N_TRIALS,
    "parent_run_id": parent_id,
    "validation_selected_threshold": threshold,
    "validation_best_f1": float(f1[best_index]),
    "validation_test_gap": float(
        study.best_value - test["test_pr_auc"]
    )
}

with open(ART / "metrics_tuned.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Saved tuned model and optimization evidence")
