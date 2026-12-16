"""Backend for the diabetes BPNN web application."""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ART = json.loads((ROOT / "app" / "model" / "model.json").read_text(encoding="utf-8"))

FEATURES = ART["features"]
ZERO_INVALID = ART["zero_invalid"]
MEDIANS = np.array([ART["medians"][c] for c in ZERO_INVALID], dtype=float)
MEAN = np.array(ART["mean"], dtype=float)
STD = np.array(ART["std"], dtype=float)
LAYERS = ART["layers"]

# Range and scientific description: every row comes from the same single journal.
REFERENCE = [
    ("Pregnancies", "Jumlah kehamilan", "kali", "0–17",
     "Number of times a participant is pregnant"),
    ("Glucose", "Glukosa plasma 2 jam OGTT", "mg/dL", "0–199",
     "Plasma glucose concentration a 2 h in an oral glucose tolerance test"),
    ("BloodPressure", "Tekanan darah diastolik", "mm Hg", "0–122",
     "Diastolic blood pressure (mm Hg)"),
    ("SkinThickness", "Ketebalan lipatan kulit trisep", "mm", "0–99",
     "Triceps skinfold thickness (mm)"),
    ("Insulin", "Insulin serum 2 jam", "µU/ml", "0–846",
     "2-Hour serum insulin (mu U/ml)"),
    ("BMI", "Indeks massa tubuh", "kg/m²", "0–67.1",
     "Body mass index (weight in kg/(height in m)^2)"),
    ("DiabetesPedigreeFunction", "Fungsi silsilah genetik diabetes", "skor", "0.078–2.42",
     "Diabetes pedigree function"),
    ("Age", "Usia partisipan", "tahun", "21–81",
     "Age of participants"),
]

# Results reported by the Colab experiments. They are NOT the metrics of the
# artifact deployed in this app; the deployed artifact's metrics live in
# model.json and are served separately as `deployed`.
BASE_EXPERIMENTS = [
    {"name": "Model 1", "label": "BPNN · 1 hidden layer",
     "arch": "8 → 8 → 1", "hidden_layer": 1, "hidden_node": "8",
     "activation": "ReLU", "optimizer": "SGD", "lr": "0,01", "epoch": 100, "batch": 16,
     "colab_accuracy": 0.7672, "colab_precision": 0.7188,
     "colab_recall": 0.5610, "colab_f1": 0.6301,
     "colab_confusion_matrix": [[66, 9], [18, 23]]},
    {"name": "Model 2", "label": "BPNN · 2 hidden layer",
     "arch": "8 → 16 → 8 → 1", "hidden_layer": 2, "hidden_node": "16–8",
     "activation": "ReLU", "optimizer": "SGD", "lr": "0,01", "epoch": 200, "batch": 16,
     "colab_accuracy": 0.7672, "colab_precision": 0.7333,
     "colab_recall": 0.5366, "colab_f1": 0.6197,
     "colab_confusion_matrix": [[67, 8], [19, 22]]},
    {"name": "Model 3", "label": "BPNN · 2 hidden layer (lebih lebar)",
     "arch": "8 → 50 → 50 → 1", "hidden_layer": 2, "hidden_node": "50–50",
     "activation": "ReLU", "optimizer": "SGD", "lr": "0,1", "epoch": 500, "batch": 16,
     "colab_accuracy": 0.7155, "colab_precision": 0.6176,
     "colab_recall": 0.5122, "colab_f1": 0.5600,
     "colab_confusion_matrix": [[62, 13], [20, 21]]},
]

nb_files = sorted((ROOT / "colab").glob("*.ipynb"))
COLAB_NOTEBOOK = nb_files[0] if nb_files else None


def _colab_text() -> str:
    """Gabungkan semua teks output dari notebook yang ada di folder."""
    if COLAB_NOTEBOOK is None:
        return ""
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            text = out.get("text")
            if isinstance(text, list):
                chunks.append("".join(text))
            elif isinstance(text, str):
                chunks.append(text)
            plain = out.get("data", {}).get("text/plain")
            if isinstance(plain, list):
                chunks.append("".join(plain))
            elif isinstance(plain, str):
                chunks.append(plain)
    return "\n".join(chunks)


def load_experiments() -> list[dict]:
    """Ambil metrik dan confusion matrix langsung dari output notebook Colab."""
    text = _colab_text()
    metrics = {}
    for m in re.finditer(
        r"Model (\d+): \{'Akurasi': ([\d.]+), 'Precision': ([\d.]+), "
        r"'Recall': ([\d.]+), 'F1': ([\d.]+)\}",
        text,
    ):
        metrics[int(m.group(1))] = [float(x) for x in m.groups()[1:]]
    cms = {}
    for m in re.finditer(
        r"Confusion Matrix Model (\d+)[^\n]*\n\s*"
        r"\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\]",
        text,
    ):
        cms[int(m.group(1))] = [
            [int(m.group(2)), int(m.group(3))],
            [int(m.group(4)), int(m.group(5))],
        ]

    result = []
    for e in BASE_EXPERIMENTS:
        n = int(e["name"].split()[-1])
        if n in metrics:
            acc, prec, rec, f1 = metrics[n]
            e = {
                **e,
                "colab_accuracy": round(acc, 4),
                "colab_precision": round(prec, 4),
                "colab_recall": round(rec, 4),
                "colab_f1": round(f1, 4),
            }
        if n in cms:
            e = {**e, "colab_confusion_matrix": cms[n]}
        result.append(e)
    return result


EXPERIMENTS = load_experiments()

app = FastAPI(title="Klasifikasi Diabetes Mellitus — BPNN")
app.mount("/static", StaticFiles(directory=str(WEB)), name="static")


def clean_and_scale(row: dict) -> tuple[np.ndarray, list[str]]:
    values = np.array([float(row[f]) for f in FEATURES], dtype=float)
    imputed = [FEATURES[i] for i, f in enumerate(FEATURES) if f in ZERO_INVALID and values[i] == 0]
    fixed = values.copy()
    idx = [FEATURES.index(c) for c in ZERO_INVALID]
    fixed[idx] = np.where(fixed[idx] == 0, MEDIANS, fixed[idx])
    return (fixed - MEAN) / STD, imputed


def forward(x: np.ndarray) -> tuple[float, list[float]]:
    a = x.reshape(1, -1)
    first_hidden: list[float] = []
    for i, layer in enumerate(LAYERS):
        W = np.array(layer["weights"])
        b = np.array(layer["bias"])
        z = a @ W + b
        if layer["activation"] == "relu":
            a = np.maximum(0.0, z)
        else:
            a = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        if i == 0:
            first_hidden = [round(float(v), 4) for v in a.ravel()]
    return float(a.ravel()[0]), first_hidden


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/styles.css")
def styles():
    return FileResponse(WEB / "styles.css")


@app.get("/app.js")
def script():
    return FileResponse(WEB / "app.js")


@app.get("/mobile-preview", response_class=HTMLResponse)
def mobile_preview():
    return """<!doctype html><html><head><meta charset="utf-8">
    <title>Pratinjau mobile</title>
    <style>html,body{margin:0;background:#ddd}iframe{display:block;width:390px;height:844px;border:0}</style>
    </head><body><iframe src="/" title="Pratinjau mobile 390px"></iframe></body></html>"""


@app.get("/api/meta")
def meta():
    return {
        "features": [
            {"key": k, "label": label, "unit": unit, "range": rng, "description": desc}
            for k, label, unit, rng, desc in REFERENCE
        ],
        "experiments": EXPERIMENTS,
        "deployed": {
            "architecture": ART["architecture"],
            "metrics": ART["metrics"],
            "history": ART["history"],
            "source": ART["source"],
        },
        "source": "Sultan (2020), International Journal of Research in Pharmaceutical Sciences 11(1):1109-1116",
    }


@app.post("/api/predict")
async def predict(payload: dict):
    try:
        row = {f: float(payload[f]) for f in FEATURES}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, f"Input tidak valid: {exc}")
    x, imputed = clean_and_scale(row)
    prob, trace = forward(x)
    return {
        "probability": round(prob, 6),
        "percent": round(prob * 100, 2),
        "label": "Terindikasi Diabetes" if prob >= 0.5 else "Tidak Terindikasi Diabetes",
        "class": int(prob >= 0.5),
        "imputed": imputed,
        "trace": trace,
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    missing = [f for f in FEATURES if f not in (reader.fieldnames or [])]
    if missing:
        return JSONResponse({"error": "Kolom kurang: " + ", ".join(missing)}, status_code=400)
    rows = []
    for r in reader:
        try:
            x, _ = clean_and_scale({f: r[f] for f in FEATURES})
            p, _ = forward(x)
        except (TypeError, ValueError):
            continue
        out = dict(r)
        out["Probabilitas_Diabetes"] = round(p, 4)
        outPred = int(p >= 0.5)
        out["Prediksi_Outcome"] = outPred
        out["Label"] = "Terindikasi Diabetes" if outPred else "Tidak Diabetes"
        rows.append(out)
    return {"total": len(rows), "rows": rows[:100]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8501)
