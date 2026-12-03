import json

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold

from common import ART, BASE
from logs_clf import build_model

df = pd.read_csv(
    BASE / "data/loghub/BGL_2k.log_structured.csv"
)

y = (df.Label != "-").astype(int).to_numpy()

results = {}

for variant, use_meta in (
    ("content+metadata", True),
    ("content_only", False)
):
    predictions = np.zeros(len(df))

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for fold, (tr, te) in enumerate(
        cv.split(df, y), 1
    ):
        train = df.iloc[tr]
        test = df.iloc[te]

        vectorizer = CountVectorizer(
            token_pattern=r"[A-Za-z]{3,}",
            lowercase=True,
            min_df=2,
            binary=True
        )

        Xtr = vectorizer.fit_transform(
            train.Content.fillna("")
        )

        Xte = vectorizer.transform(
            test.Content.fillna("")
        )

        if use_meta:
            mt = pd.get_dummies(
                train[["Level", "Component"]]
            )

            me = pd.get_dummies(
                test[["Level", "Component"]]
            ).reindex(
                columns=mt.columns,
                fill_value=0
            )

            Xtr = sparse.hstack([
                Xtr,
                sparse.csr_matrix(
                    mt.to_numpy(dtype=np.float32)
                )
            ])

            Xte = sparse.hstack([
                Xte,
                sparse.csr_matrix(
                    me.to_numpy(dtype=np.float32)
                )
            ])

        Xtr = Xtr.astype(np.float32).tocsr()
        Xte = Xte.astype(np.float32).tocsr()

        model = build_model().fit(Xtr, y[tr])

        predictions[te] = model.predict_proba(Xte)[:, 1]

        print(
            f"PASS: {variant} fold {fold}: "
            "preprocessing fitted on training fold only"
        )

    results[variant] = {
        "pr_auc": float(
            average_precision_score(y, predictions)
        ),
        "f1": float(
            f1_score(y, predictions >= 0.5)
        )
    }

(ART / "metrics_logs_fold_local.json").write_text(
    json.dumps(results, indent=2)
)

print(json.dumps(results, indent=2))
