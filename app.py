import os
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

def load_artifacts(artifact_dir="model_artifacts"):
    meta_path = os.path.join(artifact_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"File metadata.json tidak ditemukan di folder: {artifact_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    bundle = {"meta": meta, "tanah": {}, "artifact_dir": artifact_dir}
    for jenis, info in meta["tanah"].items():
        jenis_key = str(jenis).strip().upper()
        scaler = joblib.load(os.path.join(artifact_dir, info["scaler_file"]))
        le = joblib.load(os.path.join(artifact_dir, info["label_encoder_file"]))

        models = {}
        model_info = {}
        for nama_model, m_info in info["models"].items():
            path = os.path.join(artifact_dir, m_info["file"])
            if not os.path.isfile(path):
                raise FileNotFoundError(f"File model '{nama_model}' tidak ditemukan: {path}")

            if nama_model.lower() == "xgboost" or path.lower().endswith((".json", ".ubj")):
                if not XGB_AVAILABLE:
                    raise ImportError("Paket xgboost belum terpasang. Jalankan: pip install xgboost")
                m = xgb.XGBClassifier()
                m.load_model(path)
            else:
                m = joblib.load(path)

            models[nama_model] = m
            model_info[nama_model] = m_info

        bundle["tanah"][jenis_key] = {
            "features": list(info["features"]),
            "scaler": scaler,
            "le": le,
            "models": models,
            "model_info": model_info,
            "best_model": info["best_model"],
        }
    return bundle

def prediksi_status_hara(data_blok, bundle, pilih_model=None):
    jenis = str(data_blok["Jenis Tanah"]).strip().upper()
    t = bundle["tanah"][jenis]
    nama_model = pilih_model or t["best_model"]

    row_full = lengkapi_fitur_blok(data_blok)
    x_in = pd.DataFrame([{col: row_full.get(col, np.nan) for col in t["features"]}])
    x_in = x_in.apply(pd.to_numeric, errors="coerce")
    x_sc = pd.DataFrame(t["scaler"].transform(x_in), columns=t["features"])

    model = t["models"][nama_model]
    raw_pred = model.predict(x_sc)
    pred_enc = int(np.asarray(raw_pred).flatten()[0])
    pred_label = " ".join(str(t["le"].inverse_transform([pred_enc])[0]).split())
    return pred_label, nama_model