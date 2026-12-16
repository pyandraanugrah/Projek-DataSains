"""Tempel fungsi ini di notebook Colab setelah model terbaik dilatih.

Contoh pemakaian di Colab:
    payload = export_keras_weights(
        model, scaler, medians,
        metrics={"accuracy": 0.7845, "precision": 0.7188, "recall": 0.5610,
                 "f1": 0.6301, "auc": 0.8491, "n_test": 116,
                 "confusion_matrix": [[66, 9], [18, 23]],
                 "roc": {"fpr": [...], "tpr": [...]}},
        history={"train_loss": [...], "val_loss": [...]},
    )
    open("model.json", "w").write(payload)

Kemudian unduh model.json dan timpa app/model/model.json di proyek ini.
"""
import json
import numpy as np


def export_keras_weights(model, scaler, medians, features=None, metrics=None, history=None):
    features = features or [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    weights, biases = model.get_weights()[0::2], model.get_weights()[1::2]
    layers = []
    for i, (w, b) in enumerate(zip(weights, biases)):
        layers.append({
            "weights": np.round(w, 6).tolist(),
            "bias": np.round(b, 6).tolist(),
            "activation": "sigmoid" if i == len(weights) - 1 else "relu",
        })
    return json.dumps({
        "architecture": [w.shape[0] for w in weights] + [weights[-1].shape[1]],
        "layers": layers,
        "features": features,
        "zero_invalid": zero_invalid,
        "medians": {c: float(v) for c, v in medians.items()},  # median dari data training
        "mean": scaler.mean_.round(6).tolist(),
        "std": scaler.scale_.round(6).tolist(),
        "metrics": metrics or {},
        "history": history or {"train_loss": [], "val_loss": []},
        "source": "Diekspor dari model Keras terbaik di Google Colab",
    }, ensure_ascii=False, indent=2)
