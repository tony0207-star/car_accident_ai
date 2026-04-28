import argparse
from pathlib import Path

from src.training.prepare_fault_manifest import build_manifest
from src.training.extract_fault_features import run_feature_extraction
from src.training.train_fault_regressor import train_and_eval


def main():
    parser = argparse.ArgumentParser(description="End-to-end fault model pipeline: manifest -> features -> train")
    parser.add_argument(
        "--training-root",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\095.교통사고 영상 데이터\01.데이터\1.Training",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts",
    )
    parser.add_argument("--model-path", type=str, default=r"C:\Users\tony_\car_accident_ai\yolov8n.pt")
    parser.add_argument("--danger-distance-px", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--append-features", action="store_true")
    parser.add_argument("--skip-existing-features", action="store_true")
    parser.add_argument("--skip-feature-extract", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)
    manifest_csv = artifacts / "fault_manifest.csv"
    manifest_summary = artifacts / "fault_manifest_summary.json"
    features_csv = artifacts / "fault_features.csv"
    model_npz = Path(r"C:\Users\tony_\car_accident_ai\models\fault_regressor_v1.npz")
    metrics_json = Path(r"C:\Users\tony_\car_accident_ai\models\fault_regressor_v1_metrics.json")

    print("[1/3] Building manifest...")
    build_manifest(
        training_root=Path(args.training_root),
        output_csv=manifest_csv,
        output_summary_json=manifest_summary,
    )

    if not args.skip_feature_extract:
        print("[2/3] Extracting features...")
        run_feature_extraction(
            manifest_csv=manifest_csv,
            output_csv=features_csv,
            model_path=args.model_path,
            danger_distance_px=args.danger_distance_px,
            max_samples=args.max_samples,
            start_index=args.start_index,
            append=args.append_features,
            skip_existing=args.skip_existing_features,
        )

    if not args.skip_train:
        print("[3/3] Training calibrator...")
        train_and_eval(
            features_csv=features_csv,
            model_npz=model_npz,
            metrics_json=metrics_json,
            train_ratio=0.8,
            val_ratio=0.1,
            seed=42,
            l2=1.0,
        )

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
