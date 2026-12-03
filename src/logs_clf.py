import json

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import ART, BASE, EXPERIMENT


def build_features(df, use_metadata):
    vectorizer = CountVectorizer(
        token_pattern=r"[A-Za-z]{3,}",
        lowercase=True,
        min_df=2,
        binary=True
    )

    X_text = vectorizer.fit_transform(
        df.Content.fillna("")
    )

    names = [
        "tok_" + x
        for x in vectorizer.get_feature_names_out()
    ]

    X = X_text

    if use_metadata:
        meta = pd.get_dummies(
            df[["Level", "Component"]]
        )

        X_meta = sparse.csr_matrix(
            meta.to_numpy(dtype=np.float32)
        )

        X = sparse.hstack(
            [X_text, X_meta],
            format="csr"
        )

        names.extend(meta.columns.tolist())

    return X.astype(np.float32).tocsr(), names


def build_model():
    return lgb.LGBMClassifier(
        n_estimators=200,
        num_leaves=15,
        learning_rate=0.05,
        min_child_samples=5,
        n_jobs=2,
        random_state=42,
        verbose=-1
    )


def main():
    df = pd.read_csv(
        BASE / "data/loghub/BGL_2k.log_structured.csv"
    )

    y = (df.Label != "-").astype(int).to_numpy()

    results = {}

    predictions = pd.DataFrame({
        "LineId": df.LineId,
        "label": y
    })

    mlflow.set_experiment(EXPERIMENT)

    for variant, use_meta in (
        ("content+metadata", True),
        ("content_only", False)
    ):
        X, names = build_features(df, use_meta)

        assert sparse.isspmatrix_csr(X)
        assert X.dtype == np.float32
        assert len(names) == X.shape[1]

        clf = build_model()

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        p = cross_val_predict(
            clf,
            X,
            y,
            cv=cv,
            method="predict_proba"
        )[:, 1]

        res = {
            "pr_auc": float(
                average_precision_score(y, p)
            ),
            "f1": float(
                f1_score(y, (p >= 0.5).astype(int))
            ),
            "n_features": X.shape[1]
        }

        clf.fit(X, y)

        gain = pd.Series(
            clf.booster_.feature_importance("gain"),
            index=names
        ).sort_values(ascending=False)

        res["top_features"] = gain.head(5).index.tolist()

        results[variant] = res
        predictions[variant] = p

        safe_name = variant.replace("+", "_")

        gain.to_csv(
            ART / f"log_gain_{safe_name}.csv",
            header=["gain"]
        )

        print(
            f"{variant:17s} "
            f"features={X.shape[1]:4d} "
            f"PR-AUC={res['pr_auc']:.6f} "
            f"F1={res['f1']:.6f}"
        )

        print("Top by gain:", res["top_features"])

        with mlflow.start_run(
            run_name=f"logs-{safe_name}"
        ):
            mlflow.log_params({
                "variant": variant,
                "n_features": X.shape[1],
                "cv_folds": 5
            })

            mlflow.log_metrics({
                "pr_auc": res["pr_auc"],
                "f1": res["f1"]
            })

            mlflow.log_artifact(str(
                ART / f"log_gain_{safe_name}.csv"
            ))

    (ART / "metrics_logs.json").write_text(
        json.dumps(results, indent=2)
    )

    predictions.to_csv(
        ART / "log_cv_predictions.csv",
        index=False
    )


if __name__ == "__main__":
    main()
