# Fault Model Training Guide

This guide trains a calibrated fault-ratio model using matched `TS/TL` accident data.

## 1) Build Manifest (video-label pairing)

```powershell
venv\Scripts\python.exe -m src.training.prepare_fault_manifest `
  --training-root "C:\Users\tony_\car_accident_ai\data\095.교통사고 영상 데이터\01.데이터\1.Training" `
  --output-csv "C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_manifest.csv"
```

Output:
- `data/training_artifacts/fault_manifest.csv`
- `data/training_artifacts/fault_manifest_summary.json`

## 2) Extract Features (run current analyzer on labeled videos)

```powershell
venv\Scripts\python.exe -m src.training.extract_fault_features `
  --manifest-csv "C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_manifest.csv" `
  --output-csv "C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_features.csv" `
  --model-path "C:\Users\tony_\car_accident_ai\yolov8n.pt" `
  --max-samples 200
```

Notes:
- Start with small `--max-samples` for smoke tests.
- Then run full extraction (remove `--max-samples`).
- If feature schema changes, delete old `fault_features.csv` first and re-extract.

## 3) Train Calibrator

```powershell
venv\Scripts\python.exe -m src.training.train_fault_regressor `
  --features-csv "C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_features.csv" `
  --model-npz "C:\Users\tony_\car_accident_ai\models\fault_regressor_v1.npz" `
  --metrics-json "C:\Users\tony_\car_accident_ai\models\fault_regressor_v1_metrics.json"
```

Output:
- `models/fault_regressor_v1.npz`
- `models/fault_regressor_v1_metrics.json`

## 4) Optional End-to-End One Command

```powershell
venv\Scripts\python.exe -m src.training.run_fault_pipeline --max-samples 200
```

## 4-1) Long-Run Safe Mode (resume-friendly)

Run in chunks and append:

```powershell
venv\Scripts\python.exe -m src.training.run_fault_pipeline `
  --max-samples 500 `
  --start-index 0 `
  --append-features `
  --skip-existing-features `
  --skip-train
```

Then continue with next chunk:

```powershell
venv\Scripts\python.exe -m src.training.run_fault_pipeline `
  --max-samples 500 `
  --start-index 500 `
  --append-features `
  --skip-existing-features `
  --skip-train
```

After extraction is complete, train once:

```powershell
venv\Scripts\python.exe -m src.training.train_fault_regressor `
  --features-csv "C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_features.csv"
```

## 4-2) Expand Data + Rebuild Features (Recommended Now)

Current model quality is sensitive to data volume. Recommended workflow:

1. Extract additional chunks with append mode.
2. Once enough data is accumulated, retrain.
3. Check `improvement_vs_heuristic` in metrics JSON.

## 5) Runtime Integration

`src/inference/analyze_video.py` now auto-loads:

`C:\Users\tony_\car_accident_ai\models\fault_regressor_v1.npz`

If present, heuristic fault is calibrated by the trained regressor.
