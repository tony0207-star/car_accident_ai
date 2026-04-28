import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from zipfile import ZipFile

import numpy as np

from src.inference.analyze_video import (
    analyze_pass,
    estimate_fault_ratio_accident_vs_blackbox,
)


def _read_manifest(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_existing_stems(features_csv: Path) -> set:
    if not features_csv.exists():
        return set()
    try:
        with features_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return {r.get("video_stem", "") for r in rows if r.get("video_stem")}
    except Exception:
        return set()


def _to_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _extract_video_to_temp(source_zip_path: str, source_video_entry: str, temp_dir: Path) -> Path:
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / Path(source_video_entry).name
    with ZipFile(source_zip_path, "r") as zf:
        data = zf.read(source_video_entry)
    with out_path.open("wb") as f:
        f.write(data)
    return out_path


def _build_feature_row(
    sample: dict,
    analysis_result: dict,
    fault_result: Optional[dict],
) -> dict:
    best_event = analysis_result.get("best_event") or {}
    final_meta = analysis_result.get("final_selection_meta") or {}
    tracker = analysis_result["tracker"]
    accident_id = analysis_result.get("accident_car_track_id")
    collision_frame_idx = analysis_result.get("collision_frame_idx")
    total_frames = max(1, int(analysis_result.get("total_frames", 1)))
    event_candidates = analysis_result.get("event_candidates") or []
    frame_w = int(analysis_result.get("frame_w", 1))
    frame_h = int(analysis_result.get("frame_h", 1))
    ego = (frame_w / 2.0, frame_h * 0.95)

    track_len = 0
    tr = None
    if accident_id is not None and accident_id in tracker.tracks:
        tr = tracker.tracks[accident_id]
        track_len = len(tr.frame_indices)

    # Track-level dynamics
    track_speed_k3 = float(tr.get_speed(k=3)) if tr is not None else 0.0
    track_speed_k5 = float(tr.get_speed(k=5)) if tr is not None else 0.0
    track_heading_change = float(tr.heading_change_near_end(pre_n=5, post_n=5)) if tr is not None else 0.0
    track_max_risk = float(tr.max_risk()) if tr is not None else 0.0
    track_mean_risk = float(tr.mean_risk()) if tr is not None else 0.0
    track_risk_cnt45 = int(tr.risk_count_above(thr=0.45)) if tr is not None else 0
    track_risk_cnt60 = int(tr.risk_count_above(thr=0.60)) if tr is not None else 0
    track_streak45 = int(tr.high_risk_streak(thr=0.45)) if tr is not None else 0
    track_area_growth = float(tr.area_growth_score()) if tr is not None else 0.0

    min_dist = float(frame_h * 2)
    approach_dist = 0.0
    if tr is not None and tr.center_history:
        dists = [float(np.linalg.norm(np.array(c, dtype=np.float32) - np.array(ego, dtype=np.float32))) for c in tr.center_history]
        min_dist = min(dists)
        approach_dist = max(dists) - min(dists)

    # Event-curve dynamics
    ev_scores = [float(ev.get("score", 0.0)) for ev in event_candidates]
    ev_dists = [float(ev.get("distance_to_blackbox_proxy", 0.0)) for ev in event_candidates]
    ev_score_mean = float(np.mean(ev_scores)) if ev_scores else 0.0
    ev_score_std = float(np.std(ev_scores)) if ev_scores else 0.0
    ev_score_max = float(np.max(ev_scores)) if ev_scores else 0.0
    ev_peak_sharpness = (ev_score_max - ev_score_mean) / (ev_score_std + 1e-6) if ev_scores else 0.0
    ev_dist_mean = float(np.mean(ev_dists)) if ev_dists else 0.0
    ev_dist_min = float(np.min(ev_dists)) if ev_dists else 0.0
    first_ev_idx = int(event_candidates[0].get("frame_idx", 0)) if event_candidates else 0
    last_ev_idx = int(event_candidates[-1].get("frame_idx", 0)) if event_candidates else 0
    collision_idx = int(collision_frame_idx) if collision_frame_idx is not None else 0

    features = {
        "video_stem": sample["video_stem"],
        "true_fault_accident": _to_float(sample.get("true_fault_accident", 0)),
        "true_fault_blackbox": _to_float(sample.get("true_fault_blackbox", 0)),
        "heuristic_fault_accident": _to_float((fault_result or {}).get("accident_car_fault_percent", 50)),
        "heuristic_fault_blackbox": _to_float((fault_result or {}).get("blackbox_car_fault_percent", 50)),
        "accident_car_direction_change_deg": _to_float((fault_result or {}).get("accident_car_direction_change_deg", 0)),
        "accident_car_speed_score": _to_float((fault_result or {}).get("accident_car_speed_score", 0)),
        "accident_car_roi_weight": _to_float((fault_result or {}).get("accident_car_roi_weight", 0)),
        "accident_car_approach_score": _to_float((fault_result or {}).get("accident_car_approach_score", 0)),
        "selection_confidence": _to_float(final_meta.get("confidence", 0)),
        "selection_margin": _to_float(final_meta.get("selection_margin", 0)),
        "selection_best_value": _to_float(final_meta.get("best_value", 0)),
        "selection_second_best_value": _to_float(final_meta.get("second_best_value", 0)),
        "selection_collision_proximity": _to_float(final_meta.get("collision_proximity", 0)),
        "selection_collision_closing": _to_float(final_meta.get("collision_closing", 0)),
        "selection_peak_alignment": _to_float(final_meta.get("peak_alignment", 0)),
        "best_event_score": _to_float(best_event.get("score", 0)),
        "best_event_distance_to_blackbox_proxy": _to_float(best_event.get("distance_to_blackbox_proxy", 0)),
        "event_density": float(len(event_candidates)) / float(total_frames),
        "collision_frame_ratio": float(_to_float(collision_frame_idx, 0)) / float(total_frames),
        "accident_track_length": float(track_len),
        "accident_track_length_ratio": float(track_len) / float(total_frames),
        "track_speed_k3": track_speed_k3,
        "track_speed_k5": track_speed_k5,
        "track_heading_change": track_heading_change,
        "track_max_risk": track_max_risk,
        "track_mean_risk": track_mean_risk,
        "track_risk_cnt45_ratio": float(track_risk_cnt45) / float(max(track_len, 1)),
        "track_risk_cnt60_ratio": float(track_risk_cnt60) / float(max(track_len, 1)),
        "track_streak45_ratio": float(track_streak45) / float(max(track_len, 1)),
        "track_area_growth": track_area_growth,
        "track_min_dist_norm": min_dist / float(max(frame_h, 1)),
        "track_approach_dist_norm": approach_dist / float(max(frame_h, 1)),
        "event_score_mean": ev_score_mean,
        "event_score_std": ev_score_std,
        "event_score_max": ev_score_max,
        "event_peak_sharpness": ev_peak_sharpness,
        "event_dist_mean": ev_dist_mean,
        "event_dist_min": ev_dist_min,
        "event_first_frame_ratio": float(first_ev_idx) / float(total_frames),
        "event_last_frame_ratio": float(last_ev_idx) / float(total_frames),
        "collision_after_first_event_ratio": float(max(0, collision_idx - first_ev_idx)) / float(total_frames),
        "label_accident_type": _to_float(sample.get("accident_type", 0)),
        "label_accident_place": _to_float(sample.get("accident_place", 0)),
        "label_accident_place_feature": _to_float(sample.get("accident_place_feature", 0)),
        "label_vehicle_a_progress_info": _to_float(sample.get("vehicle_a_progress_info", 0)),
        "label_vehicle_b_progress_info": _to_float(sample.get("vehicle_b_progress_info", 0)),
    }
    return features


def run_feature_extraction(
    manifest_csv: Path,
    output_csv: Path,
    model_path: str,
    danger_distance_px: int,
    max_samples: Optional[int],
    start_index: int,
    append: bool,
    skip_existing: bool,
):
    rows = _read_manifest(manifest_csv)
    if start_index > 0:
        rows = rows[start_index:]
    if max_samples is not None:
        rows = rows[:max_samples]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="fault_feat_"))
    existing_stems = _read_existing_stems(output_csv) if (append or skip_existing) else set()
    if skip_existing and existing_stems:
        rows = [r for r in rows if r.get("video_stem", "") not in existing_stems]

    all_rows: List[dict] = []
    failed: List[dict] = []

    for idx, sample in enumerate(rows, 1):
        source_zip = sample["source_zip_path"]
        source_entry = sample["source_video_entry"]
        video_path = None
        try:
            video_path = _extract_video_to_temp(source_zip, source_entry, temp_root)
            analysis = analyze_pass(
                video_path=str(video_path),
                danger_distance_px=danger_distance_px,
                model_path=model_path,
            )
            accident_id = analysis.get("accident_car_track_id")
            tracker = analysis["tracker"]
            fault_result = None
            if accident_id is not None and accident_id in tracker.tracks:
                fault_result = estimate_fault_ratio_accident_vs_blackbox(
                    accident_track=tracker.tracks[accident_id],
                    frame_w=analysis["frame_w"],
                    frame_h=analysis["frame_h"],
                )

            all_rows.append(_build_feature_row(sample, analysis, fault_result))
            if idx % 10 == 0:
                print(f"[progress] {idx}/{len(rows)} extracted")
        except Exception as e:
            failed.append(
                {
                    "video_stem": sample.get("video_stem", ""),
                    "source_zip_path": source_zip,
                    "source_video_entry": source_entry,
                    "error": str(e),
                }
            )
        finally:
            if video_path is not None and video_path.exists():
                try:
                    video_path.unlink()
                except Exception:
                    pass

    if all_rows:
        fieldnames = list(all_rows[0].keys())
        write_header = True
        mode = "w"
        if append and output_csv.exists():
            mode = "a"
            write_header = False
        with output_csv.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(all_rows)

    fail_json = output_csv.with_suffix(".failed.json")
    with fail_json.open("w", encoding="utf-8") as f:
        json.dump(failed, f, ensure_ascii=False, indent=2)

    summary = {
        "manifest_csv": str(manifest_csv),
        "output_csv": str(output_csv),
        "model_path": model_path,
        "requested_samples": len(rows),
        "success": len(all_rows),
        "failed": len(failed),
        "append": append,
        "skip_existing": skip_existing,
        "existing_rows_detected": len(existing_stems),
        "failed_log": str(fail_json),
    }
    summary_json = output_csv.with_suffix(".summary.json")
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Extract fault training features from TL/TS manifest.")
    parser.add_argument(
        "--manifest-csv",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_manifest.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_features.csv",
    )
    parser.add_argument("--model-path", type=str, default=r"C:\Users\tony_\car_accident_ai\yolov8n.pt")
    parser.add_argument("--danger-distance-px", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    run_feature_extraction(
        manifest_csv=Path(args.manifest_csv),
        output_csv=Path(args.output_csv),
        model_path=args.model_path,
        danger_distance_px=args.danger_distance_px,
        max_samples=args.max_samples,
        start_index=args.start_index,
        append=args.append,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
