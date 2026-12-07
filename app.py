import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="ML Predict API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "outputs/model.joblib")

try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as exc:
    model = None
    print(f"Erreur chargement modèle ({MODEL_PATH}) : {exc}")


class PredictRequest(BaseModel):
    features: dict


def _get_column_types(pipeline):
    """Détecte les colonnes numériques et catégorielles dans le ColumnTransformer 'prep'."""
    num_cols = set()
    cat_cols = set()
    expected_cols = list(getattr(pipeline, "feature_names_in_", []))

    prep = getattr(pipeline, "named_steps", {}).get("prep")
    if prep is not None and hasattr(prep, "transformers_"):
        for _, transformer, cols in prep.transformers_:
            if cols == "drop" or transformer == "drop":
                continue
            col_list = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else [cols]
            if not expected_cols:
                expected_cols.extend(col_list)
            t_name = type(transformer).__name__.lower()
            if "onehot" in t_name or "ordinal" in t_name or "cat" in t_name:
                cat_cols.update(col_list)
            else:
                num_cols.update(col_list)

    return expected_cols, num_cols, cat_cols


def predict(features: dict):
    """Effectue une prédiction à partir d'un dictionnaire de caractéristiques."""
    if model is None:
        raise RuntimeError(f"Le modèle n'est pas chargé depuis {MODEL_PATH}.")

    expected_cols, num_cols, cat_cols = _get_column_types(model)

    row = {}
    cols_to_build = expected_cols if expected_cols else list(features.keys())

    for col in cols_to_build:
        if col in cat_cols and col not in num_cols:
            val = features.get(col, "Unknown")
            row[col] = "Unknown" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val)
        else:
            val = features.get(col, 0.0)
            num_val = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
            row[col] = 0.0 if pd.isna(num_val) else float(num_val)

    df = pd.DataFrame([row])
    if expected_cols:
        df = df[expected_cols]

    raw_pred = model.predict(df)
    value = raw_pred[0]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    return value


@app.post("/predict")
def predict_endpoint(payload: PredictRequest):
    """Effectue une prédiction en fonction des caractéristiques fournies."""
    try:
        result = predict(payload.features)
        return {"prediction": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
