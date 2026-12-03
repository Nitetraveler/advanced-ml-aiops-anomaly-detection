import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from common import ART, TRAIN_END, load_series, split_masks

df, windows = load_series()

assert df.index.is_monotonic_increasing
print("Duplicate timestamp count:", int(df.index.duplicated().sum()))
assert not df.value.isna().any()

print(f"Rows: {len(df)}  Range: {df.index.min()} -> {df.index.max()}")
print(f"Median sampling interval: {df.index.to_series().diff().median()}")

print("Anomaly windows:")
for s, e in windows:
    print(f"  {s[:16]} -> {e[:16]}")

print(f"Labelled points: {df.label.sum()} ({df.label.mean():.1%})")

m = split_masks(df.index)
splits = {}

for k, mask in m.items():
    sub = df[mask]
    splits[k] = {
        "rows": len(sub),
        "positives": int(sub.label.sum()),
        "positive_rate": float(sub.label.mean())
    }

    print(
        f"{k:12s} rows={len(sub):6d} "
        f"positives={int(sub.label.sum()):5d} "
        f"rate={sub.label.mean():.3f}"
    )

print("\nValue summary:\n", df.value.describe().round(2).to_string())

print("\nRunning robust STL decomposition...", flush=True)

stl = STL(df.value, period=288, robust=True).fit()
resid = stl.resid

resid_in = float(resid[df.label == 1].abs().mean())
resid_out = float(resid[df.label == 0].abs().mean())

print(f"STL residual std: {resid.std():.2f}")
print(f"Mean |residual| inside windows : {resid_in:.2f}")
print(f"Mean |residual| outside windows: {resid_out:.2f}")

adf_stat, pval, *_ = adfuller(
    df.value.values[::6], autolag="AIC"
)

print(f"ADF statistic={adf_stat:.3f}  p-value={pval:.4f}")

fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

for a, series, title in zip(
    ax,
    [df.value, stl.trend, stl.seasonal, resid],
    ["value", "trend", "seasonal (daily)", "residual"]
):
    a.plot(series.index, series.values, lw=0.6)
    a.set_title(title)

    for s, e in windows:
        a.axvspan(
            pd.Timestamp(s),
            pd.Timestamp(e),
            color="red",
            alpha=0.15
        )

ax[0].axvline(TRAIN_END, color="k", ls="--")

plt.tight_layout()
plt.savefig(ART / "eda_stl.png", dpi=90)
plt.close(fig)

summary = {
    "rows": len(df),
    "positives": int(df.label.sum()),
    "positive_rate": float(df.label.mean()),
    "anomaly_windows": len(windows),
    "resid_in": resid_in,
    "resid_out": resid_out,
    "residual_std": float(resid.std()),
    "adf_statistic": float(adf_stat),
    "adf_pvalue": float(pval),
    "splits": splits
}

with open(ART / "eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

pd.DataFrame({
    "value": df.value,
    "label": df.label,
    "trend": stl.trend,
    "seasonal": stl.seasonal,
    "residual": resid
}).to_csv(ART / "eda_components.csv")

print("Saved artifacts/eda_stl.png")
print("Saved artifacts/eda_summary.json")
print("Saved artifacts/eda_components.csv")
