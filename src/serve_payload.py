import json

import joblib
import numpy as np

from common import ART, BASE, load_series, split_masks
from features import make_features

X, y = make_features(load_series()[0])

te = split_masks(X.index)["test"]

Xte, yte = X[te], y[te]

normal = np.flatnonzero(yte.to_numpy() == 0)[:3]
anomaly = np.flatnonzero(yte.to_numpy() == 1)[[200, 300]]

positions = np.concatenate([normal, anomaly])

sample = Xte.iloc[positions]
labels = yte.iloc[positions].tolist()

assert sample.shape == (5, 17)
assert labels == [0, 0, 0, 1, 1]

payload = {
    "dataframe_split": {
        "columns": sample.columns.tolist(),
        "data": sample.values.tolist()
    }
}

(BASE / "payload.json").write_text(
    json.dumps(payload, indent=2)
)

model = joblib.load(ART / "lgbm_tuned.joblib")

metadata = {
    "timestamps": [str(t) for t in sample.index],
    "labels": labels,
    "local_predictions": model.predict(sample).tolist(),
    "local_probabilities": model.predict_proba(sample)[:, 1].tolist()
}

(BASE / "payload_meta.json").write_text(
    json.dumps(metadata, indent=2)
)

print("Payload shape:", sample.shape)
print("Actual labels:", labels)
print("Local predictions:", metadata["local_predictions"])
print("Local probabilities:", metadata["local_probabilities"])
