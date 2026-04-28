import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zipfile import ZipFile


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class LabelRecord:
    video_stem: str
    true_fault_accident: float
    true_fault_blackbox: float
    raw_field_type: str
    label_zip_path: str
    label_entry: str
    accident_type: Optional[float]
    accident_place: Optional[float]
    accident_place_feature: Optional[float]
    vehicle_a_progress_info: Optional[float]
    vehicle_b_progress_info: Optional[float]


def _safe_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def _parse_fault_fields(video_meta: dict) -> Tuple[Optional[float], Optional[float], str]:
    """
    Normalize heterogeneous label schema into:
    - true_fault_accident
    - true_fault_blackbox

    Known schema variants:
    1) accident_negligence_rate: <accident fault percent>
    2) accident_negligence_rateA / accident_negligence_rateB
       We treat A as blackbox-side and B as 상대(사고차) side for BB viewpoint datasets.
    """
    rate = _safe_float(video_meta.get("accident_negligence_rate"))
    if rate is not None:
        rate = max(0.0, min(100.0, rate))
        return rate, 100.0 - rate, "accident_negligence_rate"

    rate_a = _safe_float(video_meta.get("accident_negligence_rateA"))
    rate_b = _safe_float(video_meta.get("accident_negligence_rateB"))
    if rate_a is not None and rate_b is not None:
        # In this dataset, BB POV records usually encode A/B side negligence.
        # We map B -> accident car, A -> blackbox car.
        rate_a = max(0.0, min(100.0, rate_a))
        rate_b = max(0.0, min(100.0, rate_b))
        return rate_b, rate_a, "accident_negligence_rateA_B"

    return None, None, "missing"


def _load_labels_from_tl_zip(tl_zip: Path) -> Dict[str, LabelRecord]:
    out: Dict[str, LabelRecord] = {}
    with ZipFile(tl_zip, "r") as zf:
        for entry in zf.namelist():
            if not entry.lower().endswith(".json"):
                continue
            try:
                raw = json.loads(zf.read(entry).decode("utf-8"))
            except Exception:
                continue
            video_meta = raw.get("video", {})
            video_name = video_meta.get("video_name", "")
            if not video_name:
                video_name = Path(entry).stem
            video_stem = Path(video_name).stem

            fault_acc, fault_bb, field_type = _parse_fault_fields(video_meta)
            if fault_acc is None or fault_bb is None:
                continue

            out[video_stem] = LabelRecord(
                video_stem=video_stem,
                true_fault_accident=fault_acc,
                true_fault_blackbox=fault_bb,
                raw_field_type=field_type,
                label_zip_path=str(tl_zip),
                label_entry=entry,
                accident_type=_safe_float(video_meta.get("accident_type", video_meta.get("traffic_accident_type"))),
                accident_place=_safe_float(video_meta.get("accident_place")),
                accident_place_feature=_safe_float(video_meta.get("accident_place_feature")),
                vehicle_a_progress_info=_safe_float(video_meta.get("vehicle_a_progress_info")),
                vehicle_b_progress_info=_safe_float(video_meta.get("vehicle_b_progress_info")),
            )
    return out


def _load_video_entries_from_ts_zip(ts_zip: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with ZipFile(ts_zip, "r") as zf:
        for entry in zf.namelist():
            ext = Path(entry).suffix.lower()
            if ext not in VIDEO_EXTS:
                continue
            stem = Path(entry).stem
            out[stem] = entry
    return out


def _pair_tl_ts(training_root: Path) -> List[Tuple[Path, Path]]:
    tl_zips = sorted(training_root.rglob("TL_*.zip"))
    ts_by_name = {p.name.replace("TS_", ""): p for p in training_root.rglob("TS_*.zip")}
    pairs = []
    for tl in tl_zips:
        key = tl.name.replace("TL_", "")
        ts = ts_by_name.get(key)
        if ts is not None:
            pairs.append((tl, ts))
    return pairs


def build_manifest(training_root: Path, output_csv: Path, output_summary_json: Path) -> dict:
    pairs = _pair_tl_ts(training_root)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    missing_source_count = 0

    for tl_zip, ts_zip in pairs:
        labels = _load_labels_from_tl_zip(tl_zip)
        videos = _load_video_entries_from_ts_zip(ts_zip)

        for stem, rec in labels.items():
            src_entry = videos.get(stem)
            if src_entry is None:
                missing_source_count += 1
                continue
            rows.append(
                {
                    "video_stem": stem,
                    "source_zip_path": str(ts_zip),
                    "source_video_entry": src_entry,
                    "label_zip_path": rec.label_zip_path,
                    "label_entry": rec.label_entry,
                    "true_fault_accident": rec.true_fault_accident,
                    "true_fault_blackbox": rec.true_fault_blackbox,
                    "raw_field_type": rec.raw_field_type,
                    "accident_type": rec.accident_type,
                    "accident_place": rec.accident_place,
                    "accident_place_feature": rec.accident_place_feature,
                    "vehicle_a_progress_info": rec.vehicle_a_progress_info,
                    "vehicle_b_progress_info": rec.vehicle_b_progress_info,
                }
            )

    rows.sort(key=lambda x: x["video_stem"])

    fieldnames = [
        "video_stem",
        "source_zip_path",
        "source_video_entry",
        "label_zip_path",
        "label_entry",
        "true_fault_accident",
        "true_fault_blackbox",
        "raw_field_type",
        "accident_type",
        "accident_place",
        "accident_place_feature",
        "vehicle_a_progress_info",
        "vehicle_b_progress_info",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "training_root": str(training_root),
        "paired_tl_ts_zip_count": len(pairs),
        "manifest_rows": len(rows),
        "missing_source_count": missing_source_count,
        "output_csv": str(output_csv),
    }
    with output_summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build normalized video-label manifest from TL/TS zip pairs.")
    parser.add_argument(
        "--training-root",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\095.교통사고 영상 데이터\01.데이터\1.Training",
        help="Root path that contains TL_*.zip and TS_*.zip",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_manifest.csv",
    )
    parser.add_argument(
        "--output-summary-json",
        type=str,
        default=r"C:\Users\tony_\car_accident_ai\data\training_artifacts\fault_manifest_summary.json",
    )
    args = parser.parse_args()

    summary = build_manifest(
        training_root=Path(args.training_root),
        output_csv=Path(args.output_csv),
        output_summary_json=Path(args.output_summary_json),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

