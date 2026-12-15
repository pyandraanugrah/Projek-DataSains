"""Train the BPNN used by the web application.

Architecture mirrors the Colab notebook: 8 -> 16 -> 8 -> 1, ReLU hidden,
sigmoid output, binary cross-entropy, SGD learning rate 0.01, 200 epochs,
batch size 16. Weights are stored as JSON so the app runs without TensorFlow.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
SEED = 42


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def relu(z):
    return np.maximum(0.0, z)


def main():
    df = pd.read_csv(ROOT / "data" / "diabetes.csv").drop_duplicates()
    X = df[FEATURES].copy()
    y = df["Outcome"].to_numpy(dtype=float)

    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    Xva, Xte, yva, yte = train_test_split(
        Xtmp, ytmp, test_size=0.50, random_state=SEED, stratify=ytmp)

    medians = Xtr[ZERO_INVALID].replace(0, np.nan).median()
    mu = Xtr.copy()
    mu[ZERO_INVALID] = mu[ZERO_INVALID].replace(0, np.nan).fillna(medians)
    mean = mu.mean().to_numpy()
    std = mu.std(ddof=0).to_numpy()
    std[std == 0] = 1.0

    def scale(frame):
        f = frame.copy()
        f[ZERO_INVALID] = f[ZERO_INVALID].replace(0, np.nan).fillna(medians)
        return ((f.to_numpy(dtype=float) - mean) / std)

    Xtr_s, Xva_s, Xte_s = scale(Xtr), scale(Xva), scale(Xte)
    ytr = ytr.reshape(-1, 1)
    dims = [8, 16, 8, 1]

    rng = np.random.default_rng(SEED)
    # Keras Dense default initializer: Glorot uniform.
    W = [rng.uniform(-np.sqrt(6.0 / (n + m)), np.sqrt(6.0 / (n + m)), size=(n, m))
         for n, m in zip(dims[:-1], dims[1:])]
    b = [np.zeros((1, m)) for m in dims[1:]]
    lr, epochs, batch = 0.01, 200, 16
    n = len(Xtr_s)
    history = {"train_loss": [], "val_loss": []}

    def bce(y_true, p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

    def _predict(Xs):
        A = Xs
        for l in range(len(W)):
            Z = A @ W[l] + b[l]
            A = sigmoid(Z) if l == len(W) - 1 else relu(Z)
        return A.ravel()

    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch):
            bi = idx[start:start + batch]
            A = Xtr_s[bi]
            cache = [(None, A)]
            for l in range(len(W)):
                Z = A @ W[l] + b[l]
                A = sigmoid(Z) if l == len(W) - 1 else relu(Z)
                cache.append((Z, A))
            dZ = A - ytr[bi]
            for l in reversed(range(len(W))):
                A_prev = cache[l][1]
                dW = A_prev.T @ dZ / len(bi)
                db = dZ.sum(axis=0, keepdims=True) / len(bi)
                if l > 0:
                    dA = dZ @ W[l].T
                    dZ = dA * (cache[l][0] > 0)
                W[l] -= lr * dW
                b[l] -= lr * db

        history["train_loss"].append(bce(ytr.ravel(), _predict(Xtr_s)))
        history["val_loss"].append(bce(yva, _predict(Xva_s)))

    def probs(Xs):
        A = Xs
        for l in range(len(W)):
            Z = A @ W[l] + b[l]
            A = sigmoid(Z) if l == len(W) - 1 else relu(Z)
        return A.ravel()

    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    p_te = probs(Xte_s)
    pred = (p_te >= 0.5).astype(int)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yte, pred)
    fpr, tpr, _ = roc_curve(yte, p_te)
    metrics = {
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yte, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(yte, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(yte, p_te)), 4),
        "n_test": int(len(yte)),
        "confusion_matrix": cm.tolist(),
        "roc": {
            "fpr": np.round(fpr, 4).tolist(),
            "tpr": np.round(tpr, 4).tolist(),
        },
    }

    artifact = {
        "architecture": dims,
        "layers": [
            {"weights": W[l].round(6).tolist(), "bias": b[l].round(6).tolist(),
             "activation": "sigmoid" if l == len(W) - 1 else "relu"}
            for l in range(len(W))
        ],
        "features": FEATURES,
        "zero_invalid": ZERO_INVALID,
        "medians": {k: float(v) for k, v in medians.items()},
        "mean": mean.round(6).tolist(),
        "std": std.round(6).tolist(),
        "metrics": metrics,
        "history": {k: np.round(v, 5).tolist() for k, v in history.items()},
        "source": "Replicated from Colab notebook: 8-16-8-1, SGD lr=0.01, 200 epoch, batch 16",
    }
    out = ROOT / "app" / "model" / "model.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", out)
    print(metrics)


if __name__ == "__main__":
    main()
