import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch

from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from common import (
    ART, NAB, SERIES, EXPERIMENT,
    INNER_END, TRAIN_END, load_series
)

from autoencoder import AE
from features import make_features

SECOND = "realKnownCause/ec2_request_latency_system_failure.csv"

torch.set_num_threads(2)

ae = AE()

ae.load_state_dict(torch.load(
    ART / "autoencoder.pt",
    map_location="cpu",
    weights_only=True
))

ae.eval()

lgbm = joblib.load(ART / "lgbm_tuned.joblib")

norm = json.loads(
    (ART / "ae_normalization.json").read_text()
)

tuned = json.loads(
    (ART / "metrics_tuned.json").read_text()
)

AE_THRESHOLD = float(norm["threshold"])

LGBM_THRESHOLD = float(
    tuned["validation_selected_threshold"]
)


def load_other():
    df = pd.read_csv(
        NAB / "data" / SECOND,
        parse_dates=["timestamp"]
    )

    df = df.set_index(
        "timestamp"
    ).sort_index(kind="stable")

    windows = json.loads(
        (NAB / "labels" / "combined_windows.json").read_text()
    )[SECOND]

    df["label"] = 0

    for s, e in windows:
        df.loc[pd.Timestamp(s):pd.Timestamp(e), "label"] = 1

    return df, windows


def forecast_scores(df, cutoff):
    # Right-labelled bins use only available observations.
    series = df.value.resample(
        "30min",
        closed="right",
        label="right"
    ).mean().ffill().dropna()

    train = series[series.index < cutoff]
    test = series[series.index >= cutoff]

    assert len(train) >= 96
    assert len(test) > 0

    def fit_model(values):
        return ExponentialSmoothing(
            values,
            trend=None,
            seasonal="add",
            seasonal_periods=48,
            initialization_method="estimated"
        ).fit(optimized=True)

    fit = fit_model(train)

    history = train.tolist()

    residuals = (
        train - fit.fittedvalues
    ).dropna().tolist()

    scores = []
    forecasts = []

    for i, (timestamp, actual) in enumerate(test.items()):

        # Refit every 48 observations using past data only.
        if i % 48 == 0:
            past = pd.Series(
                history,
                index=series.index[:len(history)]
            )

            fit = fit_model(past)

            level = float(fit.level.iloc[-1])
            season = fit.season.iloc[-48:].to_numpy().copy()

            alpha = float(fit.params["smoothing_level"])
            gamma = float(fit.params["smoothing_seasonal"])

        j = i % 48

        prediction = level + season[j]

        residual = float(actual - prediction)

        # Prior 24-hour residuals only.
        scale = max(
            float(np.std(residuals[-48:], ddof=1)),
            1e-8
        )

        score = abs(residual) / scale

        forecasts.append(prediction)
        scores.append(score)

        old_level = level

        level = (
            alpha * (actual - season[j])
            + (1 - alpha) * level
        )

        season[j] = (
            gamma * (actual - old_level)
            + (1 - gamma) * season[j]
        )

        history.append(float(actual))
        residuals.append(residual)

    return pd.DataFrame({
        "actual": test.to_numpy(),
        "forecast": forecasts,
        "forecast_score": scores
    }, index=test.index)


def nab_score(alarms, windows):
    alarms = alarms.astype(bool)

    times = alarms.index

    inside = np.zeros(len(times), dtype=bool)

    detections = []
    relevant = 0

    for start, end in windows:
        start, end = pd.Timestamp(start), pd.Timestamp(end)

        mask = (times >= start) & (times <= end)

        if not mask.any():
            continue

        relevant += 1
        inside |= mask

        hits = times[mask & alarms.to_numpy()]

        if len(hits):
            detections.append(str(hits[0]))

    false = alarms.to_numpy() & ~inside

    episodes = int(
        false[0] + (false[1:] & ~false[:-1]).sum()
    )

    score = len(detections) - 0.11 * episodes

    return {
        "nab_score": float(score),
        "windows": relevant,
        "detected": len(detections),
        "false_alarm_episodes": episodes,
        "first_detections": detections
    }


def aggregate_scores(values, index):
    return pd.Series(
        values, index=index
    ).resample(
        "30min",
        closed="right",
        label="right"
    ).max()


def evaluate_series(name, df, windows, cutoff, forecast_threshold):

    forecast = forecast_scores(df, cutoff)

    # Fixed source-trained AE weights and normalization.
    z = (
        df.value.to_numpy() - norm["mean"]
    ) / norm["std"]

    W = sliding_window_view(
        z, int(norm["window"])
    ).astype(np.float32)

    with torch.no_grad():
        tensor = torch.from_numpy(W)

        error = (
            (ae(tensor) - tensor) ** 2
        ).mean(1).numpy()

    ae_scores = aggregate_scores(
        error, df.index[int(norm["window"]) - 1:]
    )

    # Fixed source-trained supervised model.
    X, _ = make_features(df)

    p = lgbm.predict_proba(X)[:, 1]

    lgbm_scores = aggregate_scores(p, X.index)

    combined = forecast.join(
        ae_scores.rename("ae_score")
    ).join(
        lgbm_scores.rename("lgbm_score")
    ).dropna()

    assert len(combined) > 0

    # All detectors evaluated at identical decision times.
    combined["forecast_alarm"] = (
        combined.forecast_score > forecast_threshold
    )

    combined["ae_alarm"] = (
        combined.ae_score > AE_THRESHOLD
    )

    combined["lgbm_alarm"] = (
        combined.lgbm_score >= LGBM_THRESHOLD
    )

    results = {}

    for detector in ("forecast", "ae", "lgbm"):
        results[detector] = nab_score(
            combined[f"{detector}_alarm"],
            windows
        )

    combined.to_csv(
        ART / f"challenge_{name}_scores.csv"
    )

    print(
        f"\n{name}: {len(combined)} "
        "common 30-minute evaluation bins"
    )

    print(json.dumps(results, indent=2))

    return results


def main():
    df, windows = load_series()

    print("========== CALIBRATE FORECAST THRESHOLD ==========")

    # Calibrate on source inner-validation period only.
    inner = df[df.index < TRAIN_END]

    validation = forecast_scores(inner, INNER_END)

    candidates = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]

    calibration = []

    for threshold in candidates:
        metrics = nab_score(
            validation.forecast_score > threshold,
            windows
        )

        calibration.append({
            "threshold": threshold,
            **metrics
        })

    # Deterministic tie-break: higher threshold.
    best = max(
        calibration,
        key=lambda r: (r["nab_score"], r["threshold"])
    )

    forecast_threshold = float(best["threshold"])

    pd.DataFrame(calibration).to_csv(
        ART / "challenge_forecast_calibration.csv",
        index=False
    )

    print("Forecast threshold:", forecast_threshold)
    print("AE threshold:", AE_THRESHOLD)
    print("LightGBM threshold:", LGBM_THRESHOLD)

    print("========== EVALUATE SOURCE SERIES ==========")

    source = evaluate_series(
        "temperature",
        df,
        windows,
        TRAIN_END,
        forecast_threshold
    )

    print("========== EVALUATE SECOND SERIES ==========")

    other, other_windows = load_other()

    # Chronological 60/40 split, selected by position.
    # No target labels used for model fitting or calibration.
    cutoff = other.index[int(len(other) * 0.6)]

    print("Second series range:", other.index.min(), other.index.max())
    print("Second series cutoff:", cutoff)
    print("Second series sampling interval:",
          other.index.to_series().diff().median())

    target = evaluate_series(
        "ec2_latency",
        other,
        other_windows,
        cutoff,
        forecast_threshold
    )

    results = {
        "temperature": source,
        "ec2_latency": target,
        "thresholds": {
            "forecast": forecast_threshold,
            "ae": AE_THRESHOLD,
            "lgbm": LGBM_THRESHOLD
        },
        "second_series_cutoff": str(cutoff)
    }

    (ART / "challenge_metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    rows = []

    for series, result in (
        ("temperature", source),
        ("ec2_latency", target)
    ):
        for detector, metrics in result.items():
            rows.append({
                "series": series,
                "detector": detector,
                **metrics
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        ART / "challenge_comparison.csv",
        index=False
    )

    report = [
        "# Forecast-residual detection and NAB challenge",
        "",
        "Author: Tariq Hussain",
        "",
        "## Methodology",
        "",
        "Holt-Winters additive seasonality, no trend, "
        "48 half-hour observations per seasonal cycle. "
        "Daily refitting and causal one-step forecasting "
        "use only past observations. Residual scaling uses "
        "the preceding 48 residuals.",
        "",
        "The forecast threshold is selected using source "
        "inner-validation NAB scores. The LightGBM threshold "
        "is selected using source inner-validation F1. "
        "The autoencoder uses the official 0.995 training "
        "error quantile.",
        "",
        "All three detectors share 30-minute decision bins. "
        "AE and LightGBM scores are aggregated using the "
        "maximum score available by each decision time.",
        "",
        "## Results",
        "",
        "| Series | Detector | NAB score | Detected | False episodes |",
        "|---|---|---:|---:|---:|"
    ]

    for row in rows:
        report.append(
            f"| {row['series']} | {row['detector']} | "
            f"{row['nab_score']:.3f} | "
            f"{row['detected']}/{row['windows']} | "
            f"{row['false_alarm_episodes']} |"
        )

    report.extend([
        "",
        "## Transfer comparison",
        "",
        f"Second-series chronological cutoff: {cutoff}.",
        "",
        "The forecast model is fitted to unlabeled target "
        "history and therefore adapts to the target scale "
        "without requiring target anomaly labels.",
        "",
        "The autoencoder transfers fixed source weights, "
        "source normalization and its source threshold. "
        "Different measurement units and operating ranges "
        "can produce excessive reconstruction errors.",
        "",
        "LightGBM transfers the source-trained model and "
        "source-selected threshold unchanged. Absolute "
        "temperature features and calendar dependence may "
        "not generalize to request latency.",
        "",
        "Target labels are used only for retrospective "
        "evaluation, not for fitting or threshold selection.",
        "",
        "## Limitations",
        "",
        "This is a simplified event scorer, not the full "
        "official NAB scoring implementation. The small "
        "number of incidents limits statistical conclusions. "
        "Aggregation to 30-minute bins changes detection "
        "resolution relative to Task 5."
    ])

    for series, result in (
        ("temperature", source),
        ("ec2_latency", target)
    ):
        best = max(
            result,
            key=lambda k: result[k]["nab_score"]
        )

        report.extend([
            "",
            f"Highest observed NAB score for {series}: "
            f"{best}, {result[best]['nab_score']:.3f}."
        ])

    (ART / "challenge.md").write_text(
        "\n".join(report) + "\n"
    )

    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(
        run_name="challenge-nab-score"
    ) as run:
        metrics = {
            f"nab_{series}_{detector}": values["nab_score"]
            for series, result in (
                ("temperature", source),
                ("ec2_latency", target)
            )
            for detector, values in result.items()
        }

        assert len(metrics) == 6

        mlflow.log_metrics(metrics)

        mlflow.log_params({
            "forecast_threshold": forecast_threshold,
            "ae_threshold": AE_THRESHOLD,
            "lgbm_threshold": LGBM_THRESHOLD,
            "seasonal_periods": 48,
            "resample": "30min",
            "target_cutoff": str(cutoff),
            "false_episode_penalty": 0.11
        })

        for path in ART.glob("challenge*"):
            if path.is_file():
                mlflow.log_artifact(str(path))

        results["mlflow_run_id"] = run.info.run_id

    (ART / "challenge_metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\nChallenge run:", results["mlflow_run_id"])
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
