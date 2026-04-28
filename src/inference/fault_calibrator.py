from pathlib import Path
from typing import Dict, Optional

import numpy as np


class FaultCalibrator:
    def __init__(self, model_path: str):
        data = np.load(model_path, allow_pickle=True)
        self.feature_names = [str(x) for x in data["feature_names"].tolist()]
        self.weight = data["weight"].astype(np.float32)
        self.bias = data["bias"].astype(np.float32)
        self.scaler_mean = data["scaler_mean"].astype(np.float32)
        self.scaler_std = data["scaler_std"].astype(np.float32)
        self.scaler_std = np.where(self.scaler_std < 1e-6, 1.0, self.scaler_std)

    def predict_fault_percent(self, feature_dict: Dict[str, float]) -> float:
        x = np.array([float(feature_dict.get(k, 0.0)) for k in self.feature_names], dtype=np.float32)
        xs = (x - self.scaler_mean) / self.scaler_std
        pred = float(xs @ self.weight + self.bias)
        return float(np.clip(pred, 0.0, 100.0))


_CALIBRATOR_CACHE: Dict[str, FaultCalibrator] = {}


def load_calibrator_if_exists(model_path: Optional[str]) -> Optional[FaultCalibrator]:
    if not model_path:
        return None
    p = Path(model_path)
    if not p.exists():
        return None
    key = str(p.resolve())
    if key not in _CALIBRATOR_CACHE:
        _CALIBRATOR_CACHE[key] = FaultCalibrator(key)
    return _CALIBRATOR_CACHE[key]

