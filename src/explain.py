import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap

from common import ART, EXPERIMENT, load_series, split_masks
from features import make_features

model = joblib.load(ART / "lgbm_tuned.joblib")

X, y = make_features(load_series()[0])
mask = split_masks(X.index)["test"]

Xte = X[mask]
yte = y[mask]

assert Xte.index.equals(yte.index)

print("Computing TreeSHAP explanations...", flush=True)

explainer = shap.TreeExplainer(model)

sv = explainer.shap_values(Xte)

# Handle binary classifier output representations.
if isinstance(sv, list):
    sv = sv[1]

sv = np.asarray(sv)

if sv.ndim == 3 and sv.shape[-1] == 2:
    sv = sv[:, :, 1]

base_values = np.asarray(
    explainer.expected_value
).reshape(-1)

base = float(base_values[-1])

assert sv.shape == Xte.shape, sv.shape

print("SHAP matrix shape:", sv.shape)

margin = model.predict(Xte, raw_score=True)

err = float(
    np.abs(base + sv.sum(axis=1) - margin).max()
)

print(f"Max additivity error: {err:.2e}")

assert err < 1e-3

imp = pd.Series(
    np.abs(sv).mean(axis=0),
    index=Xte.columns
).sort_values(ascending=False)

print("\nGlobal importance (mean |SHAP|, log-odds):")
print(imp.round(6).to_string())

imp.to_csv(
    ART / "shap_importance.csv",
    header=["mean_abs_shap"]
)

shap.summary_plot(
    sv, Xte,
    show=False,
    max_display=12
)

plt.tight_layout()
plt.savefig(ART / "shap_summary.png", dpi=90)
plt.close()

top = imp.index[0]

shap.dependence_plot(
    top, sv, Xte,
    show=False
)

plt.tight_layout()
plt.savefig(ART / "shap_dependence_top.png", dpi=90)
plt.close()

proba = model.predict_proba(Xte)[:, 1]
i = int(np.argmax(proba))

row = pd.DataFrame({
    "value": Xte.iloc[i].to_numpy(),
    "shap": sv[i]
}, index=Xte.columns).sort_values(
    "shap", key=np.abs, ascending=False
)

print(
    f"\nTop alarm at {Xte.index[i]} "
    f"p={proba[i]:.6f} "
    f"true label={int(yte.iloc[i])}"
)

print(row.head(5).round(6).to_string())

row.to_csv(ART / "shap_local_alarm.csv")

pd.DataFrame(
    sv,
    index=Xte.index,
    columns=Xte.columns
).to_csv(ART / "shap_values.csv")

long_features = [
    "roll_mean_288",
    "roll_std_288",
    "zscore_288"
]

short_features = [
    "roll_mean_12",
    "roll_std_12",
    "roll_mean_36",
    "roll_std_36",
    "dev_from_mean_36"
]

long_total = float(imp[long_features].sum())
short_total = float(imp[short_features].sum())
calendar_total = float(imp[["hour", "dayofweek"]].sum())

calendar_share = float(
    calendar_total / imp.sum()
)

summary = {
    "top_feature": top,
    "additivity_error": err,
    "top_alarm_time": str(Xte.index[i]),
    "top_alarm_probability": float(proba[i]),
    "top_alarm_label": int(yte.iloc[i]),
    "base_log_odds": base,
    "top_alarm_raw_margin": float(margin[i]),
    "long_window_importance": long_total,
    "short_window_importance": short_total,
    "calendar_importance_share": calendar_share,
    "shap_rows": sv.shape[0],
    "shap_features": sv.shape[1]
}

with open(ART / "shap_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Generate written answers using measured feature importance.
if long_total > short_total:
    family = "Long-window"
    interpretation = (
        "This is consistent with sustained drift or "
        "persistent changes in the operating regime, "
        "rather than exclusively sudden spikes."
    )
else:
    family = "Short-window"
    interpretation = (
        "This is consistent with greater sensitivity to "
        "short-term changes or sudden deviations, "
        "rather than exclusively gradual drift."
    )

calendar_assessment = (
    "limited" if calendar_share < 0.05 else "material"
)

answers = (
    "# SHAP interpretation and operational assurance\n\n"
    "Author: Tariq Hussain\n\n"
    f"1. {family} features dominate the two compared "
    f"rolling-window families, with aggregate mean absolute "
    f"SHAP values of {long_total:.4f} for long windows and "
    f"{short_total:.4f} for short windows. "
    f"{interpretation} This describes model behaviour, "
    "not proof of the physical failure mechanism.\n\n"
    f"2. Calendar features contribute "
    f"{calendar_share:.2%} of total mean absolute SHAP "
    f"importance ({calendar_assessment} under a descriptive "
    "5% threshold); dependence on calendar features could "
    "cause false alarms or missed incidents when operating "
    "schedules change.\n\n"
    f"3. The maximum additivity error of {err:.3e} "
    "shows that the base log-odds plus individual feature "
    "contributions reconstruct the model's raw output, "
    "providing a numerically traceable explanation for "
    "alert review and audit without establishing causality.\n"
)

(ART / "shap_answers.md").write_text(answers)

mlflow.set_experiment(EXPERIMENT)

with mlflow.start_run(run_name="shap-explanations"):
    mlflow.log_metrics({
        "additivity_error": err,
        "long_window_importance": long_total,
        "short_window_importance": short_total,
        "calendar_importance_share": calendar_share
    })

    mlflow.log_param("top_feature", top)

    for f in (
        "shap_importance.csv",
        "shap_summary.png",
        "shap_dependence_top.png",
        "shap_local_alarm.csv",
        "shap_summary.json",
        "shap_answers.md"
    ):
        mlflow.log_artifact(str(ART / f))

print("\nSHAP interpretation:")
print(answers)

print("All SHAP evidence saved")
