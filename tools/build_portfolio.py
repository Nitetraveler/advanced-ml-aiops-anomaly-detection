"""Measured AIOps lab portfolio.
Author: Tariq Hussain
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import FancyBboxPatch

A = Path("artifacts")
P = Path("portfolio")
P.mkdir(exist_ok=True)

AUTHOR = "Tariq Hussain"

BG = "#081426"
PANEL = "#12243B"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
BLUE = "#38BDF8"
GREEN = "#34D399"
GOLD = "#FBBF24"
RED = "#FB7185"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": WHITE,
    "text.color": WHITE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#334155",
    "grid.alpha": 0.4,
    "legend.facecolor": PANEL,
    "legend.labelcolor": WHITE,
    "savefig.facecolor": BG
})

def read(name):
    return json.loads((A / name).read_text())

eda = read("eda_summary.json")
base = read("metrics_baseline.json")
tuned = read("metrics_tuned.json")
shap = read("shap_summary.json")
unsup = read("metrics_unsupervised.json")
logs = read("metrics_logs.json")
strict = read("metrics_logs_fold_local.json")
challenge = read("challenge_metrics.json")
norm = read("ae_normalization.json")

def frame(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.text(.055, .94, "ADVANCED ML  /  AIOPS",
             color=BLUE, fontsize=13, weight="bold")
    fig.text(.055, .875, title,
             fontsize=27, weight="bold")
    fig.text(.055, .825, subtitle,
             fontsize=12, color=MUTED)
    fig.text(.055, .035, AUTHOR,
             fontsize=11, weight="bold")
    fig.text(.945, .035,
             "OPERATIONAL ML  |  TECHNICAL PORTFOLIO",
             ha="right", fontsize=10, color=MUTED)
    return fig

def save(fig, name):
    fig.savefig(P / f"{name}.png", dpi=120)
    plt.close(fig)
    print("CREATED:", name)

def flow(name, title, subtitle, steps):
    fig = frame(title, subtitle)
    ax = fig.add_axes([.055,.13,.89,.64])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(steps)
    h = min(.135, .79/n)
    for i, (heading, desc) in enumerate(steps):
        y = .93 - i*.91/n - h
        rect = FancyBboxPatch(
            (.12,y),.76,h,
            boxstyle="round,pad=0.012",
            facecolor=PANEL,
            edgecolor=BLUE if i%2==0 else GREEN
        )
        ax.add_patch(rect)
        ax.text(.15,y+h*.68,heading,
                fontsize=15,weight="bold")
        ax.text(.15,y+h*.25,desc,
                fontsize=11,color=MUTED)
        if i<n-1:
            ax.annotate("",xy=(.5,y-.045),
                        xytext=(.5,y),
                        arrowprops=dict(
                            arrowstyle="->",color=MUTED))
    save(fig,name)

def bars(name,title,subtitle,labels,values,
         ylabel="",horizontal=False):
    fig = frame(title,subtitle)
    ax = fig.add_axes([.14,.16,.79,.59])
    colors = [BLUE,GREEN,GOLD,RED]
    if horizontal:
        b = ax.barh(labels,values,
                    color=[colors[i%4]
                           for i in range(len(values))])
        ax.invert_yaxis()
        ax.bar_label(b,fmt="%.4g",padding=6,
                     color=WHITE)
        ax.set_xlabel(ylabel)
        ax.margins(x=.18)
        ax.grid(axis="x")
    else:
        b = ax.bar(labels,values,
                   color=[colors[i%4]
                          for i in range(len(values))])
        ax.bar_label(b,fmt="%.4g",padding=6,
                     color=WHITE)
        ax.set_ylabel(ylabel)
        ax.margins(y=.20)
        ax.grid(axis="y")
    save(fig,name)

def lines(name,title,subtitle,x,series,
          ylabel="",log=False):
    fig = frame(title,subtitle)
    ax = fig.add_axes([.10,.17,.84,.58])
    for i,(label,y) in enumerate(series.items()):
        ax.plot(x,y,label=label,
                color=[BLUE,GREEN,GOLD,RED][i%4],
                linewidth=1.4)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend()
    fig.autofmt_xdate()
    save(fig,name)

def kpis(name,title,subtitle,items):
    fig = frame(title,subtitle)
    for i,(label,value,detail) in enumerate(items):
        col,row = i%2,i//2
        ax = fig.add_axes([
            .055+col*.455,
            .49-row*.32,
            .43,.27
        ])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(.06,.78,label,
                color=MUTED,fontsize=13)
        ax.text(.06,.40,str(value),
                fontsize=30,color=GREEN,
                weight="bold")
        ax.text(.06,.13,detail,
                fontsize=11)
    save(fig,name)

# 01-08: Architecture and methodology.

flow("01_system_architecture",
     "End-to-end AIOps architecture",
     "Reproducible CPU-based operational machine learning",
     [
       ("Operational datasets","NAB temperature, EC2 latency and BGL logs"),
       ("Feature engineering","17 causal time-series features and sparse log tokens"),
       ("Model training","XGBoost, LightGBM, autoencoder and Isolation Forest"),
       ("MLflow assurance","Experiment tracking, model registry and champion alias"),
       ("Operational delivery","REST inference, schema validation and event scoring")
     ])

flow("02_data_pipeline",
     "Operational data pipeline",
     "Pinned sources and verified dataset integrity",
     [
       ("NAB temperature","22,695 original observations"),
       ("Timestamp audit","12 duplicate timestamps retained in stable order"),
       ("Chronological labels","Four anomaly windows; 2,268 labelled points"),
       ("Feature matrix","22,408 rows and 17 causal features")
     ])

flow("03_temporal_validation",
     "Chronological validation strategy",
     "No random shuffling of operational time-series test data",
     [
       ("Inner training","Before 20 January 2014"),
       ("Inner validation","20 January to 1 February 2014"),
       ("Full training","All observations before 1 February"),
       ("Held-out test","5,370 observations after the training boundary")
     ])

flow("04_feature_architecture",
     "Causal feature architecture",
     "Feature construction uses current and historical observations",
     [
       ("Raw observation","Current operational measurement"),
       ("Lag and difference features","Lags 1, 3, 6, 12; differences 1 and 12"),
       ("Rolling statistics","12, 36 and 288 observation windows"),
       ("Deviation features","Rolling z-score and relative mean deviation"),
       ("Calendar features","Hour and day of week")
     ])

flow("05_gradient_boosting",
     "Gradient boosting model pipeline",
     "Supervised operational anomaly classification",
     [
       ("Feature matrix","17 numeric features"),
       ("Baseline training","XGBoost and LightGBM"),
       ("Optuna search","30 trials using inner validation"),
       ("Champion refit","Best parameters on full training data"),
       ("Held-out evaluation","ROC-AUC and average precision")
     ])

flow("06_autoencoder_architecture",
     "Neural autoencoder architecture",
     "Normal-window reconstruction and anomaly scoring",
     [
       ("Input layer","36 normalized observations"),
       ("Encoder","36 to 16 hidden units"),
       ("Latent representation","4-dimensional bottleneck"),
       ("Decoder","4 to 16 to 36 reconstructed observations"),
       ("Anomaly score","Mean squared reconstruction error")
     ])

flow("07_mlflow_lifecycle",
     "MLflow model lifecycle",
     "Experiment tracking and registered model delivery",
     [
       ("Experiments","40 completed runs"),
       ("Hyperparameter optimization","30 nested Optuna trials"),
       ("Registry","machine-temp-anomaly, version 1"),
       ("Deployment alias","champion"),
       ("REST service","Loopback-only scoring on port 5001")
     ])

flow("08_log_classifier",
     "Operational log classification",
     "Independent comparison of content and metadata features",
     [
       ("BGL logs","2,000 records, including 143 alerts"),
       ("Token extraction","Binary CountVectorizer features"),
       ("Model variants","Content-only versus content plus metadata"),
       ("Evaluation","Five-fold stratified cross-validation"),
       ("Leakage assurance","Additional fold-local preprocessing audit")
     ])

# 09-20: Measured analytics.

bars("09_dataset_distribution",
     "Temperature dataset distribution",
     "Original labelled NAB observations",
     ["Normal","Anomalous"],
     [eda["rows"]-eda["positives"],eda["positives"]],
     "Observations")

bars("10_temporal_splits",
     "Chronological data partitions",
     "Original observations before feature warm-up",
     ["Inner train","Inner valid","Full train","Test"],
     [eda["splits"][k]["rows"] for k in
      ["inner_train","inner_valid","train","test"]],
     "Observations")

bars("11_stl_residual_analysis",
     "STL residual separation",
     "Mean absolute residual inside and outside anomaly windows",
     ["Inside windows","Outside windows"],
     [eda["resid_in"],eda["resid_out"]],
     "Mean absolute residual")

bars("12_baseline_roc_auc",
     "Gradient boosting baseline ROC-AUC",
     "Held-out chronological test performance",
     ["XGBoost","LightGBM"],
     [base[k]["roc_auc"] for k in
      ["xgboost","lightgbm"]],
     "ROC-AUC")

bars("13_baseline_pr_auc",
     "Baseline precision-recall performance",
     "Average precision versus test prevalence",
     ["XGBoost","LightGBM","Prevalence"],
     [base["xgboost"]["pr_auc"],
      base["lightgbm"]["pr_auc"],
      base["test_positive_rate"]],
     "Average precision")

trials = pd.read_csv(A/"optuna_trials.csv")
trials = trials.sort_values("number")

lines("14_optuna_optimization",
      "Optuna hyperparameter optimization",
      "Actual validation performance across 30 trials",
      trials["number"],
      {"Trial PR-AUC":trials["value"],
       "Best so far":trials["value"].cummax()},
      "Validation average precision")

hist = pd.read_csv(A/"ae_training_history.csv")

lines("15_autoencoder_learning",
      "Autoencoder training convergence",
      "Measured reconstruction loss over 25 epochs",
      hist["epoch"],
      {"Training MSE":hist["train_mse"],
       "Validation MSE":hist["val_mse"]},
      "Mean squared error",log=True)

bars("16_unsupervised_roc_auc",
     "Anomaly detector discrimination",
     "Held-out ROC-AUC",
     ["Autoencoder","Isolation Forest"],
     [unsup[k]["roc_auc"] for k in
      ["autoencoder","isolation_forest"]],
     "ROC-AUC")

bars("17_unsupervised_pr_auc",
     "Anomaly detector precision-recall",
     "Held-out average precision",
     ["Autoencoder","Isolation Forest"],
     [unsup[k]["pr_auc"] for k in
      ["autoencoder","isolation_forest"]],
     "Average precision")

q = pd.read_csv(A/"threshold_comparison.csv")

fig = frame("Threshold sensitivity",
            "Measured false-alarm episodes per day")
ax = fig.add_axes([.10,.16,.84,.59])

for model,color in [
    ("autoencoder",BLUE),
    ("isolation_forest",GREEN)
]:
    g = q[q.model==model].sort_values("quantile")
    ax.plot(g["quantile"].astype(str),g.fa_per_day,
            marker="o",linewidth=2,
            color=color,label=model)

ax.set_ylabel("False-alarm episodes/day")
ax.set_xlabel("Training score quantile")
ax.legend()
ax.grid(True)
save(fig,"18_threshold_sensitivity")

bars("19_log_classifier_pr_auc",
     "Log classifier average precision",
     "Original five-fold stratified evaluation",
     ["Content + metadata","Content only"],
     [logs[k]["pr_auc"] for k in
      ["content+metadata","content_only"]],
     "Average precision")

bars("20_fold_local_audit",
     "Fold-local preprocessing audit",
     "Vocabulary and metadata encoding fitted within training folds",
     ["Content + metadata","Content only"],
     [strict[k]["pr_auc"] for k in
      ["content+metadata","content_only"]],
     "Average precision")

# 21-26: Explainability and assurance.

importance = pd.read_csv(A/"shap_importance.csv")
names = importance.iloc[:,0].astype(str)
values = pd.to_numeric(importance.iloc[:,1])

order = np.argsort(-values.to_numpy())[:12]

bars("21_global_shap_importance",
     "Global SHAP feature importance",
     "Top twelve features by mean absolute contribution",
     names.iloc[order].tolist(),
     values.iloc[order].tolist(),
     "Mean absolute SHAP value",horizontal=True)

bars("22_window_family_importance",
     "Long versus short window importance",
     "Aggregate mean absolute SHAP contribution",
     ["Long windows","Short windows"],
     [shap["long_window_importance"],
      shap["short_window_importance"]],
     "Aggregate importance")

fig = frame("Calendar dependence",
            "Operational schedule sensitivity")
ax = fig.add_axes([.23,.13,.54,.62])
share = shap["calendar_importance_share"]
ax.pie([share,1-share],
       labels=["Calendar features","Other features"],
       colors=[GOLD,BLUE],
       autopct="%1.2f%%",
       wedgeprops={"width":.38},
       textprops={"color":WHITE,"fontsize":14})
save(fig,"23_calendar_dependence")

kpis("24_shap_numerical_assurance",
     "SHAP numerical assurance",
     "Measured explanation integrity",
     [
       ("Maximum additivity error",
        f'{shap["additivity_error"]:.2e}',
        "Acceptance limit: 0.001"),
       ("Explained test observations",
        f'{shap["shap_rows"]:,}',
        "Held-out predictions"),
       ("Features per explanation",
        shap["shap_features"],
        "Complete feature attribution"),
       ("Top alarm probability",
        f'{shap["top_alarm_probability"]:.2%}',
        "Highest test score; actual label normal")
     ])

flow("25_rest_schema_assurance",
     "REST inference and schema assurance",
     "Verified MLflow 2.16.2 scoring behaviour",
     [
       ("Valid request","Five observations and 17 required features"),
       ("Successful response","Five binary predictions"),
       ("Consistency test","REST predictions equal local predictions"),
       ("Invalid request","Required value feature removed"),
       ("Schema enforcement","HTTP 400 / INVALID_PARAMETER_VALUE")
     ])

payload = json.loads(
    Path("payload_meta.json").read_text()
)

bars("26_served_probabilities",
     "Champion inference probabilities",
     "Local probabilities for the five REST test observations",
     ["Normal 1","Normal 2","Normal 3",
      "Anomaly 1","Anomaly 2"],
     payload["local_probabilities"],
     "Anomaly probability")

# 27-30: Challenge and final completion.

for number,series,title in [
    (27,"temperature","Temperature challenge"),
    (28,"ec2_latency","EC2 latency transfer challenge")
]:
    bars(f"{number}_{series}_nab",
         title,
         "Simplified NAB score: detection reward minus false-alarm penalty",
         ["Holt-Winters","Autoencoder","LightGBM"],
         [challenge[series][k]["nab_score"]
          for k in ["forecast","ae","lgbm"]],
         "Simplified NAB score")

fig = frame("Cross-series operational comparison",
            "Measured false-alarm episodes across both challenge datasets")
ax = fig.add_axes([.10,.16,.84,.59])
x = np.arange(3)

for i,(series,color) in enumerate([
    ("temperature",BLUE),
    ("ec2_latency",GREEN)
]):
    ax.bar(x+(i-.5)*.32,
           [challenge[series][k]["false_alarm_episodes"]
            for k in ["forecast","ae","lgbm"]],
           width=.32,label=series,color=color)

ax.set_xticks(x,["Holt-Winters","Autoencoder","LightGBM"])
ax.set_ylabel("False-alarm episodes")
ax.legend()
ax.grid(axis="y")
save(fig,"29_cross_series_comparison")

validation = Path(
    "evidence/final-original-validation.txt"
).read_text().splitlines()

passed = sum(s.startswith("PASS  ") for s in validation)
failed = sum(s.startswith("FAIL  ") for s in validation)

runs = json.loads(
    Path("evidence/final-mlflow-runs.json").read_text()
)["runs"]

finished = sum(
    r["info"]["status"]=="FINISHED" for r in runs
)

assert passed==11 and failed==0
assert len(runs)==finished==40

kpis("30_completion_dashboard",
     "Final technical completion dashboard",
     "Verified original acceptance and experiment evidence",
     [
       ("Main tasks","7 / 7","All required tasks completed"),
       ("Original acceptance",f"{passed} / 11",
        f"{failed} failed checks"),
       ("MLflow experiments",f"{finished} / {len(runs)}",
        "All recorded runs finished"),
       ("Advanced challenge","6 / 6",
        "Two datasets and three detectors")
     ])

print("Portfolio generation complete.")
