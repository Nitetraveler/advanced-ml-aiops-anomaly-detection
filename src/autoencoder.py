import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch

from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from common import ART, EXPERIMENT, TRAIN_END, load_series, split_masks
from features import make_features

WIN, EPOCHS = 36, 25
QUANTILE = float(os.environ.get("AE_QUANTILE", "0.995"))


class AE(nn.Module):
    def __init__(self, n=WIN):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n, 16),
            nn.ReLU(),
            nn.Linear(16, 4)
        )
        self.dec = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, n)
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def event_metrics(alarm, labels, times):
    detected = bool((alarm & (labels == 1)).any())

    fa = alarm & (labels == 0)

    episodes = int(
        (fa[1:] & ~fa[:-1]).sum() + int(fa[0])
    )

    days = (
        times[-1] - times[0]
    ).total_seconds() / 86400

    first = (
        times[np.argmax(alarm & (labels == 1))]
        if detected else None
    )

    return detected, episodes, episodes / days, first


def evaluate(labels, scores, times, threshold):
    detected, episodes, per_day, first = event_metrics(
        scores > threshold, labels, times
    )

    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "detected": detected,
        "fa_episodes": episodes,
        "fa_per_day": float(per_day),
        "first_detection": str(first)
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)

    df, _ = load_series()

    v = df.value.to_numpy()
    lab = df.label.to_numpy()
    idx = df.index

    train_pts = (idx < TRAIN_END) & (lab == 0)

    mu = float(v[train_pts].mean())
    sd = float(v[train_pts].std())

    assert sd > 0

    z = (v - mu) / sd

    W = sliding_window_view(z, WIN).astype(np.float32)
    W_lab = sliding_window_view(lab, WIN).max(1)

    end_t = idx[WIN - 1:]
    end_lab = lab[WIN - 1:]

    tr_mask = (end_t < TRAIN_END) & (W_lab == 0)
    te_mask = end_t >= TRAIN_END

    assert not W_lab[tr_mask].any()

    print(
        f"windows total={len(W)} "
        f"train(normal)={tr_mask.sum()} "
        f"test={te_mask.sum()}"
    )

    Xtr = torch.from_numpy(W[tr_mask])

    perm = torch.randperm(len(Xtr))
    n_val = len(Xtr) // 10

    Xval = Xtr[perm[:n_val]]
    Xfit = Xtr[perm[n_val:]]

    model = AE()
    loss_fn = nn.MSELoss()

    opt = torch.optim.Adam(
        model.parameters(), lr=1e-3
    )

    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        shuffled = Xfit[torch.randperm(len(Xfit))]

        for b in torch.split(shuffled, 256):
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()

        model.eval()

        with torch.no_grad():
            train_mse = float(loss_fn(model(Xfit), Xfit))
            val_mse = float(loss_fn(model(Xval), Xval))

        history.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse
        })

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:2d} "
                f"train_mse={train_mse:.6f} "
                f"val_mse={val_mse:.6f}",
                flush=True
            )

    model.eval()

    with torch.no_grad():
        tensor = torch.from_numpy(W)

        err = (
            (model(tensor) - tensor) ** 2
        ).mean(1).numpy()

    thr = float(np.quantile(err[tr_mask], QUANTILE))

    yt = end_lab[te_mask]
    et = err[te_mask]
    tt = end_t[te_mask]

    ae = evaluate(yt, et, tt, thr)

    print("Autoencoder:", json.dumps(ae))

    print("Training Isolation Forest...", flush=True)

    X, y = make_features(df)
    m = split_masks(X.index)

    normal_train = m["train"] & (y.to_numpy() == 0)

    iso = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=2
    )

    iso.fit(X[normal_train])

    s_tr = -iso.score_samples(X[normal_train])
    s_te = -iso.score_samples(X[m["test"]])

    iso_thr = float(np.quantile(s_tr, QUANTILE))

    y_te = y[m["test"]].to_numpy()

    isf = evaluate(
        y_te,
        s_te,
        X.index[m["test"]],
        iso_thr
    )

    print("IsolationFor:", json.dumps(isf))

    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(
        run_name="autoencoder-vs-iforest"
    ) as run:
        mlflow.log_params({
            "window": WIN,
            "epochs": EPOCHS,
            "quantile": QUANTILE,
            "latent_dim": 4
        })

        mlflow.log_metrics({
            f"ae_{k}": float(v)
            for k, v in ae.items()
            if k != "first_detection"
        })

        mlflow.log_metrics({
            f"if_{k}": float(v)
            for k, v in isf.items()
            if k != "first_detection"
        })

        for row in history:
            mlflow.log_metrics({
                "train_mse": row["train_mse"],
                "val_mse": row["val_mse"]
            }, step=row["epoch"])

        result = {
            "autoencoder": ae,
            "isolation_forest": isf
        }

        suffix = str(QUANTILE).replace(".", "_")

        path = ART / f"unsupervised_q{suffix}.json"

        path.write_text(json.dumps(result, indent=2))

        mlflow.log_artifact(str(path))

        # Preserve the official operating point artifacts.
        if QUANTILE == 0.995:
            fig, ax = plt.subplots(
                2, 1, figsize=(14, 6), sharex=True
            )

            ax[0].plot(
                tt, v[WIN - 1:][te_mask], lw=0.6
            )
            ax[0].set_title("Test: machine temperature")

            ax[1].plot(tt, et, lw=0.6)
            ax[1].axhline(thr, color="r", ls="--")
            ax[1].set_yscale("log")
            ax[1].set_title(
                "Autoencoder reconstruction error"
            )

            for a in ax:
                a.fill_between(
                    tt, 0, 1,
                    where=yt == 1,
                    color="red",
                    alpha=0.15,
                    transform=a.get_xaxis_transform()
                )

            plt.tight_layout()
            plt.savefig(ART / "ae_test_error.png", dpi=90)
            plt.close(fig)

            torch.save(
                model.state_dict(),
                ART / "autoencoder.pt"
            )

            joblib.dump(
                iso, ART / "isolation_forest.joblib"
            )

            (ART / "ae_normalization.json").write_text(
                json.dumps({
                    "mean": mu,
                    "std": sd,
                    "window": WIN,
                    "threshold": thr
                }, indent=2)
            )

            pd.DataFrame(history).to_csv(
                ART / "ae_training_history.csv",
                index=False
            )

            pd.DataFrame({
                "label": yt,
                "score": et,
                "alarm": et > thr
            }, index=tt).to_csv(
                ART / "ae_test_scores.csv"
            )

            pd.DataFrame({
                "label": y_te,
                "score": s_te,
                "alarm": s_te > iso_thr
            }, index=X.index[m["test"]]).to_csv(
                ART / "iforest_test_scores.csv"
            )

            (ART / "metrics_unsupervised.json").write_text(
                json.dumps(result, indent=2)
            )

            for name in (
                "ae_test_error.png",
                "autoencoder.pt",
                "ae_normalization.json",
                "ae_training_history.csv",
                "metrics_unsupervised.json"
            ):
                mlflow.log_artifact(str(ART / name))

    print("MLflow run:", run.info.run_id)
    print("Saved quantile experiment:", QUANTILE)


if __name__ == "__main__":
    main()
