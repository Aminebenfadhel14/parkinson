"""Local inference for the saved research models; no Streamlit dependency."""

from pathlib import Path
import sys
import threading

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_model2_lstm import LongitudinalBiLSTM, FEATURE_COLS as LSTM_COLS
from train_model1_xgboost import FEATURE_COLS as TABULAR_COLS
from train_model3_imaging import IMAGING_FEATURES
from train_fusion_models import (
    ALL_FEATURE_COLS, CLINICAL_COLS, IMAGING_COLS, DEMO_COLS,
    EarlyFusionModel, LateFusionModel, CrossAttentionFusionModel,
)

MODEL_NAMES = {
    "late_fusion.pt": "Multimodal late fusion",
    "model2_bilstm.pt": "Longitudinal BiLSTM",
    "model1_xgboost_24m.json": "Tabular XGBoost",
    "model3_imaging_xgboost_24m.json": "Imaging XGBoost",
    "cross-attention_transformer.pt": "Cross-attention transformer",
    "early_fusion.pt": "Early fusion",
}


def number(value):
    return float(value) if pd.notna(value) and np.isfinite(float(value)) else None


class InferenceService:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        data = self.root / "data" / "processed"
        required = ["test_tabular_latest.parquet", "test_longitudinal.parquet", "train_longitudinal.parquet"]
        missing = [name for name in required if not (data / name).is_file()]
        if missing:
            raise FileNotFoundError("Missing local data/processed files: " + ", ".join(missing))
        self.tabular = pd.read_parquet(data / required[0]).sort_values("PATNO").set_index("PATNO", drop=False)
        self.longitudinal = pd.read_parquet(data / required[1]).sort_values(["PATNO", "visit_date"])
        train = pd.read_parquet(data / required[2])
        self.medians = train[ALL_FEATURE_COLS].median().fillna(0.0)
        self.scaler = StandardScaler().fit(train[ALL_FEATURE_COLS].fillna(self.medians))
        models = self.root / "models"
        # The checkpoint was produced by this project's training script and also
        # stores NumPy scalars, optimizer state and the fitted preprocessing.
        checkpoint = torch.load(models / "model2_bilstm.pt", map_location="cpu", weights_only=False)
        if checkpoint["feature_cols"] != LSTM_COLS:
            raise ValueError("BiLSTM checkpoint feature order differs from source code")
        self.lstm_medians = pd.Series(checkpoint["train_medians"]).reindex(LSTM_COLS)
        self.lstm_mean = np.asarray(checkpoint["scaler_mean"])
        self.lstm_scale = np.asarray(checkpoint["scaler_scale"])
        self.models = {}
        dimensions = dict(clin_dim=len(CLINICAL_COLS), img_dim=len(IMAGING_COLS), demo_dim=len(DEMO_COLS))
        neural = {
            "late_fusion.pt": LateFusionModel(**dimensions, hidden_dim=48, dropout=0.25),
            "early_fusion.pt": EarlyFusionModel(input_dim=len(ALL_FEATURE_COLS), hidden_dim=64, dropout=0.25),
            "cross-attention_transformer.pt": CrossAttentionFusionModel(**dimensions, hidden_dim=64, num_heads=4, dropout=0.25),
            "model2_bilstm.pt": LongitudinalBiLSTM(input_dim=len(LSTM_COLS), hidden_dim=64, num_layers=2, dropout=0.25),
        }
        for key, model in neural.items():
            state = checkpoint["model_state_dict"] if key == "model2_bilstm.pt" else torch.load(models / key, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self.models[key] = model.eval()
        for prefix in ["model1_xgboost", "model3_imaging_xgboost"]:
            pair = []
            for horizon in [12, 24]:
                model = xgb.XGBRegressor()
                model.load_model(models / f"{prefix}_{horizon}m.json")
                pair.append(model)
            self.models[f"{prefix}_24m.json"] = pair
        self.lock = threading.Lock()

    def catalog(self):
        return [{"key": "auto", "name": "Automatic selection by available data"}] + [
            {"key": key, "name": name} for key, name in MODEL_NAMES.items()
        ]

    def history(self, patno):
        row = self.tabular.loc[patno]
        return self.longitudinal[(self.longitudinal.PATNO == patno) & (self.longitudinal.visit_date <= row.visit_date)].copy()

    def patients(self):
        return [{
            "patno": int(row.PATNO), "visit_date": str(row.visit_date)[:10],
            "motor_score": number(row.NP3TOT), "age": number(row.get("age_at_visit")),
        } for _, row in self.tabular.iterrows()]

    def predict(self, patno, key="auto"):
        if isinstance(patno, bool) or not str(patno).isdigit():
            raise ValueError("patno must be an integer patient identifier")
        patno = int(patno)
        if patno not in self.tabular.index:
            raise KeyError("Patient is not in the locally available test cohort")
        if key != "auto" and key not in self.models:
            raise ValueError("Unknown model")
        row = self.tabular.loc[patno]
        history = self.history(patno)
        if history.empty:
            raise ValueError("No history at or before the prediction visit")
        has_imaging = bool(history[IMAGING_COLS].notna().any().any())
        requested = key
        if key == "auto":
            if len(history) > 1:
                key = "late_fusion.pt" if has_imaging else "model2_bilstm.pt"
            else:
                key = "model1_xgboost_24m.json"
        probability = None
        explanations = {}
        with self.lock, torch.inference_mode():
            model = self.models[key]
            if isinstance(model, list):
                columns = IMAGING_FEATURES if key.startswith("model3_") else TABULAR_COLS
                features = pd.DataFrame([row[columns]], columns=columns)
                pred12, pred24 = [float(part.predict(features)[0]) for part in model]
            else:
                if key == "model2_bilstm.pt":
                    features = history[LSTM_COLS].ffill().fillna(self.lstm_medians)
                    values = (features.to_numpy(dtype=float) - self.lstm_mean) / self.lstm_scale
                    anchor_index = LSTM_COLS.index("NP3TOT")
                else:
                    features = history[ALL_FEATURE_COLS].ffill().fillna(self.medians)
                    values = self.scaler.transform(features)
                    anchor_index = ALL_FEATURE_COLS.index("NP3TOT")
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite model inputs after preprocessing")
                x = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
                mask = torch.ones((1, len(history)), dtype=torch.bool)
                lengths = torch.tensor([len(history)], dtype=torch.long)
                # Preserve the saved models' training contract: extraction in the
                # original training scripts takes this anchor from the scaled data.
                anchor = x[:, -1, anchor_index]
                p12, p24, logits, weights = model(x, mask, lengths, anchor)
                pred12, pred24 = float(p12.item()), float(p24.item())
                probability = float(torch.sigmoid(logits).item())
                if key == "late_fusion.pt":
                    explanations["modality_gates"] = {"clinical": float(weights[0, 0]), "imaging": float(weights[0, 1])}
                elif key in ["model2_bilstm.pt", "early_fusion.pt"]:
                    explanations["temporal_attention"] = weights[0].tolist()
        if not np.isfinite([pred12, pred24]).all():
            raise ValueError("Model returned non-finite predictions")
        return {
            "patno": patno, "visit_date": str(row.visit_date)[:10],
            "model": key, "model_name": MODEL_NAMES[key], "requested_model": requested,
            "current_score": number(row.NP3TOT),
            "predictions": {"12": pred12, "24": pred24},
            "worsening_probability_12m": probability,
            "history": [{"date": str(record.visit_date)[:10], "score": number(record.NP3TOT)} for _, record in history.iterrows()],
            "input_visits": len(history), "observed_imaging": has_imaging,
            "explanations": explanations,
            "source": "local_trained_checkpoint", "usage": "research",
        }


_service = None
_service_lock = threading.Lock()


def get_service():
    global _service
    with _service_lock:
        if _service is None:
            _service = InferenceService()
        return _service
