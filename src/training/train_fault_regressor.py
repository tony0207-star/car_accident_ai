import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DEFAULT_FEATURES = [
    "heuristic_fault_accident",
    "accident_car_direction_change_deg",
    "accident_car_speed_score",
    "accident_car_roi_weight",
    "accident_car_approach_score",
    "selection_confidence",
    "selection_margin",
    "selection_best_value",
    "selection_second_best_value",
    "selection_collision_proximity",
    "selection_collision_closing",
    "selection_peak_alignment",
    "best_event_score",
    "best_event_distance_to_blackbox_proxy",
    "event_density",
    "collision_frame_ratio",
    "accident_track_length",
    "accident_track_length_ratio",
    "track_speed_k3",
    "track_speed_k5",
    "track_heading_change",
    "track_max_risk",
    "track_mean_risk",
    "track_risk_cnt45_ratio",
    "track_risk_cnt60_ratio",
    "track_streak45_ratio",
    "track_area_growth",
    "track_min_dist_norm",
    "track_approach_dist_norm",
    "event_score_mean",
    "event_score_std",
    "event_score_max",
    "event_peak_sharpness",
    "event_dist_mean",
    "event_dist_min",
    "event_first_frame_ratio",
    "event_last_frame_ratio",
    "collision_after_first_event_ratio",
    "label_accident_type",
    "label_accident_place",
    "label_accident_place_feature",
    "label_vehicle_a_progress_info",
    "label_vehicle_b_progress_info",
]


def _to_float(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _build_xy(rows: List[dict], features: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.array([[_to_float(r.get(k, 0.0)) for k in features] for r in rows], dtype=np.float32)
    y = np.array([_to_float(r.get("true_fault_accident", 50.0)) for r in rows], dtype=np.float32)
    return x, y


def _heuristic_target(rows: List[dict]) -> np.ndarray:
    return np.array([_to_float(r.get("heuristic_fault_accident", 50.0)) for r in rows], dtype=np.float32)


def _split_rows(rows: List[dict], train_ratio: float, val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    n = len(rows)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    tr = [rows[i] for i in idx[:n_train]]
    va = [rows[i] for i in idx[n_train : n_train + n_val]]
    te = [rows[i] for i in idx[n_train + n_val :]]
    return tr, va, te


def _fit_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    xs = (x - mu) / sigma

    x_aug = np.concatenate([xs, np.ones((xs.shape[0], 1), dtype=np.float32)], axis=1)
    a = x_aug.T @ x_aug
    reg = np.eye(a.shape[0], dtype=np.float32) * float(l2)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(a + reg, x_aug.T @ y)
    return w[:-1], w[-1:], (mu, sigma)


def _predict(x: np.ndarray, w: np.ndarray, b: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    xs = (x - mu) / sigma
    pred = xs @ w + b
    return np.clip(pred, 0.0, 100.0)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    within10 = float(np.mean(np.abs(err) <= 10.0))
    return {"mae": mae, "rmse": rmse, "within_10pct_ratio": within10}


def train_and_eval(
    features_csv: Path,
    model_npz: Path,
    metrics_json: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    l2: float,
):
    rows = _load_rows(features_csv)
    if len(rows) < 20:
        raise ValueError(f"Not enough rows for training: {len(rows)}")

    train_rows, val_rows, test_rows = _split_rows(rows, train_ratio, val_ratio, seed)
    xtr, ytr = _build_xy(train_rows, DEFAULT_FEATURES)
    xva, yva = _build_xy(val_rows, DEFAULT_FEATURES)
    xte, yte = _build_xy(test_rows, DEFAULT_FEATURES)

    w, b, scaler = _fit_ridge(xtr, ytr, l2=l2)
    mu, sigma = scaler

    tr_pred = _predict(xtr, w, b, mu, sigma)
    va_pred = _predict(xva, w, b, mu, sigma)
    te_pred = _predict(xte, w, b, mu, sigma)
    tr_heur = _heuristic_target(train_rows)
    va_heur = _heuristic_target(val_rows)
    te_heur = _heuristic_target(test_rows)

    model_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        model_npz,
        feature_names=np.array(DEFAULT_FEATURES),
        weight=w.astype(np.float32),
        bias=b.astype(np.float32),
        scaler_mean=mu.astype(np.float32),
        scaler_std=sigma.astype(np.float32),
        meta_seed=np.array([seed], dtype=np.int64),
    )

    report = {
        "features_csv": str(features_csv),
        "model_npz": str(model_npz),
        "rows_total": len(rows),
        "rows_train": len(train_rows),
        "rows_val": len(val_rows),
        "rows_test": len(test_rows),
        "l2": l2,
        "train_metrics": _metrics(ytr, tr_pred),
        "val_metrics": _metrics(yva, va_pred),
        "test_metrics": _metrics(yte, te_pred),
        "heuristic_baseline_train": _metrics(ytr, tr_heur),
        "heuristic_baseline_val": _metrics(yva, va_heur),
        "heuristic_baseline_test": _metrics(yte, te_heur),
    }
    report["improvement_vs_heuristic"] = {
        "train_mae_delta": report["heuristic_baseline_train"]["mae"] - report["train_metrics"]["mae"],
        "val_mae_delta": report["heuristic_baseline_val"]["mae"] - report["val_metrics"]["mae"],
        "test_mae_delta": report["heuristic_baseline_test"]["mae"] - report["test_metrics"]["mae"],
    }
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train accident-fault calibrator (ridge regressor).")
    parser.add_argument(
        "--features-csv",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_features.csv",
    )
    parser.add_argument(
        "--model-npz",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\models\fault_regressor_v1.npz",
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\models\fault_regressor_v1_metrics.json",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--l2", type=float, default=1.0)
    args = parser.parse_args()

    train_and_eval(
        features_csv=Path(args.features_csv),
        model_npz=Path(args.model_npz),
        metrics_json=Path(args.metrics_json),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        l2=args.l2,
    )


if __name__ == "__main__":
    main()
