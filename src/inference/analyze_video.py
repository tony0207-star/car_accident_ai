import os
import math
import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.simulation.simulate_3d import create_3d_simulation
from src.inference.fault_calibrator import load_calibrator_if_exists


def put_text_korean(vis: np.ndarray, text: str, pos: Tuple[int, int], font_size: int, color: Tuple[int, int, int]):
    img_pil = Image.fromarray(vis)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("malgun.ttf", font_size)
    except IOError:
        # Fallback to default if malgun is not found
        font = ImageFont.load_default(size=font_size) if hasattr(ImageFont, "load_default") else ImageFont.load_default()
    
    b, g, r = color
    # draw.text expects top-left, OpenCV putText is bottom-left
    draw.text((pos[0], pos[1] - font_size), text, font=font, fill=(r, g, b))
    return np.array(img_pil)


# =========================================================
# ?ㅼ젙媛?
# =========================================================
VEHICLE_CLASS_NAMES = {"car", "bus", "truck", "motorcycle"}
DEFAULT_MODEL_PATH = "yolov8n.pt"


# =========================================================
# ?좏떥
# =========================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def euclidean(p1, p2):
    return float(np.linalg.norm(np.array(p1, dtype=np.float32) - np.array(p2, dtype=np.float32)))


def bbox_center(x1, y1, x2, y2):
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_area(x1, y1, x2, y2):
    return max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))


def angle_deg_from_points(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.degrees(math.atan2(dy, dx))


def angle_diff_deg(a, b):
    d = (a - b + 180) % 360 - 180
    return abs(d)


def bbox_iou(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    inter_x1 = max(x1, a1)
    inter_y1 = max(y1, b1)
    inter_x2 = min(x2, a2)
    inter_y2 = min(y2, b2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = bbox_area(x1, y1, x2, y2)
    area2 = bbox_area(a1, b1, a2, b2)
    union = area1 + area2 - inter_area + 1e-6

    return float(inter_area / union)


def bbox_min_distance(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    dx = max(a1 - x2, x1 - a2, 0)
    dy = max(b1 - y2, y1 - b2, 0)
    return float(math.sqrt(dx * dx + dy * dy))


def get_ego_point(frame_w: int, frame_h: int) -> Tuple[float, float]:
    return (frame_w / 2.0, frame_h * 0.95)


def get_ego_box(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    """
    釉붾컯李④? ?덈뒗 ?섎떒 以묒븰 媛??諛뺤뒪
    """
    return (
        int(frame_w * 0.43),
        int(frame_h * 0.86),
        int(frame_w * 0.57),
        frame_h - 1
    )


def get_ego_lane_box(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    """
    釉붾컯李?吏꾪뻾 ?곸뿭??????섑??대뒗 以묒븰 ?섎떒 ROI
    """
    return (
        int(frame_w * 0.30),
        int(frame_h * 0.40),
        int(frame_w * 0.70),
        frame_h - 1
    )


# =========================================================
# ?꾨젅???붾뱾由?蹂댁젙湲?
# =========================================================
class VideoStabilizer:
    def __init__(self):
        self.prev_gray = None

    def stabilize(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return frame.copy()

        prev_pts = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=20,
            blockSize=3
        )

        if prev_pts is None:
            self.prev_gray = gray
            return frame.copy()

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, prev_pts, None)

        if curr_pts is None or status is None:
            self.prev_gray = gray
            return frame.copy()

        good_prev = prev_pts[status.flatten() == 1]
        good_curr = curr_pts[status.flatten() == 1]

        if len(good_prev) < 10 or len(good_curr) < 10:
            self.prev_gray = gray
            return frame.copy()

        transform, _ = cv2.estimateAffinePartial2D(good_curr, good_prev)

        if transform is None:
            self.prev_gray = gray
            return frame.copy()

        stabilized = cv2.warpAffine(
            frame,
            transform,
            (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        self.prev_gray = gray
        return stabilized


# =========================================================
# ?몃옓
# =========================================================
@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    center_history: List[Tuple[float, float]] = field(default_factory=list)
    bbox_history: List[Tuple[int, int, int, int]] = field(default_factory=list)
    frame_indices: List[int] = field(default_factory=list)
    risk_history: List[float] = field(default_factory=list)
    risk_frame_indices: List[int] = field(default_factory=list)
    lost_count: int = 0
    first_frame: int = 0
    last_frame: int = 0

    def update(self, bbox, center, frame_idx):
        self.bbox = bbox
        self.center_history.append(center)
        self.bbox_history.append(bbox)
        self.frame_indices.append(frame_idx)
        self.last_frame = frame_idx
        self.lost_count = 0

    def add_risk(self, risk_score: float, frame_idx: int):
        self.risk_history.append(float(risk_score))
        self.risk_frame_indices.append(frame_idx)

    def mark_lost(self):
        self.lost_count += 1

    def get_speed(self, k=3):
        if len(self.center_history) < k + 1:
            return 0.0
        p1 = self.center_history[-k - 1]
        p2 = self.center_history[-1]
        return euclidean(p1, p2) / k

    def get_heading(self):
        if len(self.center_history) < 2:
            return None
        return angle_deg_from_points(self.center_history[-2], self.center_history[-1])

    def heading_change_near_end(self, pre_n=5, post_n=5):
        n = len(self.center_history)
        if n < pre_n + post_n + 2:
            return 0.0

        pre_p1 = self.center_history[max(0, n - post_n - pre_n - 1)]
        pre_p2 = self.center_history[max(0, n - post_n - 1)]
        post_p1 = self.center_history[max(0, n - 2)]
        post_p2 = self.center_history[-1]

        pre_angle = angle_deg_from_points(pre_p1, pre_p2)
        post_angle = angle_deg_from_points(post_p1, post_p2)
        return angle_diff_deg(post_angle, pre_angle)

    def max_risk(self):
        return float(max(self.risk_history)) if self.risk_history else 0.0

    def mean_risk(self):
        return float(np.mean(self.risk_history)) if self.risk_history else 0.0

    def risk_count_above(self, thr=0.45):
        if not self.risk_history:
            return 0
        return int(sum(1 for x in self.risk_history if x >= thr))

    def high_risk_streak(self, thr=0.45):
        if not self.risk_history:
            return 0
        best = 0
        cur = 0
        for x in self.risk_history:
            if x >= thr:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    def latest_center(self):
        return self.center_history[-1] if self.center_history else None

    def latest_bbox(self):
        return self.bbox_history[-1] if self.bbox_history else None

    def area_growth_score(self):
        if len(self.bbox_history) < 3:
            return 0.0
        recent = self.bbox_history[-3:]
        areas = [bbox_area(*b) for b in recent]
        growth = (areas[-1] - areas[0]) / (areas[0] + 1e-6)
        return float(clamp(growth, 0.0, 1.0))


# =========================================================
# ?몃옒而?
# =========================================================
class SimpleTracker:
    def __init__(self, max_distance=80.0, max_lost=10):
        self.max_distance = max_distance
        self.max_lost = max_lost
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[dict], frame_idx: int):
        assigned_track_ids = set()
        assigned_det_ids = set()
        existing_track_ids = list(self.tracks.keys())

        # 1) 湲곗〈 ?몃옓 留ㅼ묶: IoU + 嫄곕━ + ?대옒??
        for det_idx, det in enumerate(detections):
            best_track_id = None
            best_cost = float("inf")

            det_center = det["center"]
            det_bbox = det["bbox"]
            det_class = det["class_name"]

            for tid in existing_track_ids:
                if tid in assigned_track_ids:
                    continue

                tr = self.tracks[tid]
                if not tr.center_history:
                    continue
                if tr.class_name != det_class:
                    continue
                if tr.lost_count > self.max_lost:
                    continue

                last_center = tr.center_history[-1]
                last_bbox = tr.bbox_history[-1]

                dist = euclidean(last_center, det_center)
                if dist > self.max_distance:
                    continue

                iou = bbox_iou(last_bbox, det_bbox)

                last_area = bbox_area(*last_bbox)
                det_area = bbox_area(*det_bbox)
                area_ratio = min(last_area, det_area) / max(max(last_area, det_area), 1.0)
                
                if area_ratio < 0.2:
                    continue

                # cost ??쓣?섎줉 醫뗭쓬
                cost = dist - (iou * 80.0) - (area_ratio * 20.0)

                if cost < best_cost:
                    best_cost = cost
                    best_track_id = tid

            if best_track_id is not None:
                tr = self.tracks[best_track_id]
                tr.update(det_bbox, det_center, frame_idx)
                assigned_track_ids.add(best_track_id)
                assigned_det_ids.add(det_idx)

        # 2) ???몃옓 ?앹꽦
        for det_idx, det in enumerate(detections):
            if det_idx in assigned_det_ids:
                continue

            tid = self.next_id
            self.next_id += 1
            tr = Track(
                track_id=tid,
                class_name=det["class_name"],
                bbox=det["bbox"],
                first_frame=frame_idx,
                last_frame=frame_idx
            )
            tr.update(det["bbox"], det["center"], frame_idx)
            self.tracks[tid] = tr
            assigned_track_ids.add(tid)

        # 3) 紐?蹂?湲곗〈 ?몃옓留?lost
        for tid in existing_track_ids:
            if tid not in assigned_track_ids:
                self.tracks[tid].mark_lost()

        return self.tracks


# =========================================================
# ROI 媛以묒튂
# =========================================================
def compute_roi_weight(center: Tuple[float, float], frame_w: int, frame_h: int) -> float:
    cx, cy = center
    nx = abs(cx - frame_w / 2) / (frame_w / 2 + 1e-6)
    ny = cy / (frame_h + 1e-6)

    center_weight = 1.0 - clamp(nx, 0.0, 1.0)
    bottom_weight = clamp(ny, 0.0, 1.0)

    weight = 0.55 * center_weight + 0.45 * bottom_weight
    return float(clamp(weight, 0.0, 1.0))


def compute_approach_factor(track: Track, frame_w: int, frame_h: int) -> float:
    if len(track.center_history) < 2:
        return 0.0

    ego = get_ego_point(frame_w, frame_h)
    prev_center = track.center_history[-2]
    curr_center = track.center_history[-1]

    prev_dist = euclidean(prev_center, ego)
    curr_dist = euclidean(curr_center, ego)

    delta = prev_dist - curr_dist
    return float(clamp(delta / 30.0, 0.0, 1.0))


def compute_center_intrusion(center: Tuple[float, float], frame_w: int, frame_h: int) -> float:
    cx, cy = center

    x_score = 1.0 - clamp(abs(cx - frame_w / 2) / (frame_w / 2 + 1e-6), 0.0, 1.0)
    y_score = clamp(cy / (frame_h + 1e-6), 0.0, 1.0)

    return float(0.6 * x_score + 0.4 * y_score)


def compute_lane_overlap_score(track_bbox, frame_w: int, frame_h: int) -> float:
    ego_lane_box = get_ego_lane_box(frame_w, frame_h)
    iou = bbox_iou(track_bbox, ego_lane_box)
    return float(clamp(iou * 4.0, 0.0, 1.0))



def compute_self_vehicle_penalty(track: Track, frame_w: int, frame_h: int) -> float:
    """
    Dashcam 본인 차량(보닛) 오검출 가능성 패널티.
    화면 하단-중앙에 매우 크게, 거의 움직이지 않는 트랙은 사고차 후보에서 감점.
    """
    bbox = track.latest_bbox()
    center = track.latest_center()
    if bbox is None or center is None:
        return 0.0

    x1, y1, x2, y2 = bbox
    area = bbox_area(x1, y1, x2, y2)
    frame_area = max(1.0, frame_w * frame_h)
    area_ratio = area / frame_area

    bottom_score = clamp((y2 - frame_h * 0.82) / (frame_h * 0.18 + 1e-6), 0.0, 1.0)
    center_score = 1.0 - clamp(abs(center[0] - frame_w / 2) / (frame_w * 0.22 + 1e-6), 0.0, 1.0)
    big_score = clamp((area_ratio - 0.06) / 0.18, 0.0, 1.0)

    if len(track.center_history) >= 6:
        move = euclidean(track.center_history[-6], track.center_history[-1])
        low_motion = 1.0 - clamp(move / 40.0, 0.0, 1.0)
    else:
        low_motion = 0.3

    penalty = 0.30 * bottom_score + 0.25 * center_score + 0.25 * big_score + 0.20 * low_motion
    return float(clamp(penalty, 0.0, 1.0))


def build_track_vote_scores(event_candidates: List[dict], best_event: Optional[dict], fps: float) -> Dict[int, float]:
    """
    단일 프레임 peak가 아닌, 위험 프레임들의 누적 투표 점수.
    peak 시점에 가까울수록 높은 가중치를 부여한다.
    """
    if not event_candidates:
        return {}

    peak_frame = best_event["frame_idx"] if best_event is not None else event_candidates[-1]["frame_idx"]
    time_sigma = max(2.0, fps * 1.3)
    votes: Dict[int, float] = {}

    for ev in event_candidates:
        tid = ev["accident_car_track_id"]
        base = clamp(ev.get("score", 0.0), 0.0, 1.0)
        dt = abs(ev["frame_idx"] - peak_frame)
        time_weight = math.exp(-0.5 * (dt / time_sigma) ** 2)
        votes[tid] = votes.get(tid, 0.0) + (base * time_weight)

    return votes


def estimate_collision_frame(event_candidates: List[dict], best_event: Optional[dict], fps: float) -> Optional[int]:
    if not event_candidates:
        return int(best_event["frame_idx"]) if best_event is not None and "frame_idx" in best_event else None

    peak_score = max(float(ev.get("score", 0.0)) for ev in event_candidates)
    if peak_score <= 0:
        return int(best_event["frame_idx"]) if best_event is not None and "frame_idx" in best_event else None

    thr = peak_score * 0.82
    high_events = [ev for ev in event_candidates if float(ev.get("score", 0.0)) >= thr]
    if not high_events:
        high_events = event_candidates

    peak_frame = int(best_event["frame_idx"]) if best_event is not None and "frame_idx" in best_event else int(
        max(high_events, key=lambda x: float(x.get("score", 0.0)))["frame_idx"]
    )

    sigma = max(2.0, fps * 0.5)
    num = 0.0
    den = 1e-6
    for ev in high_events:
        fi = int(ev["frame_idx"])
        base = float(ev.get("score", 0.0)) / max(peak_score, 1e-6)
        dt = abs(fi - peak_frame)
        tw = math.exp(-0.5 * (dt / sigma) ** 2)
        w = base * tw
        num += fi * w
        den += w
    return int(round(num / den))
# =========================================================
# ?꾪뿕 ?먯닔
# =========================================================
def compute_ego_collision_risk(
    track: Track,
    frame_w: int,
    frame_h: int,
    danger_distance_px: int
) -> Tuple[float, float]:
    """
    釉붾컯李?vs ?몃? 李⑤웾 1? ?꾪뿕 ?먯닔
    """
    if not track.center_history or not track.bbox_history:
        return 0.0, 1e9

    center = track.center_history[-1]
    x1, y1, x2, y2 = track.bbox_history[-1]
    speed = track.get_speed(k=3)
    roi_weight = compute_roi_weight(center, frame_w, frame_h)
    ego = get_ego_point(frame_w, frame_h)
    ego_box = get_ego_box(frame_w, frame_h)

    dist_to_ego = euclidean(center, ego)
    proximity = 1.0 - clamp(dist_to_ego / max(danger_distance_px * 1.35, 1.0), 0.0, 1.0)

    edge_dist = bbox_min_distance((x1, y1, x2, y2), ego_box)
    edge_proximity = 1.0 - clamp(edge_dist / max(danger_distance_px, 1.0), 0.0, 1.0)

    speed_norm = clamp(speed / 25.0, 0.0, 1.0)
    approach_factor = compute_approach_factor(track, frame_w, frame_h)

    area = bbox_area(x1, y1, x2, y2)
    frame_area = max(1.0, frame_w * frame_h)
    area_norm = clamp((area / frame_area) * 10.0, 0.0, 1.0)

    center_intrusion = compute_center_intrusion(center, frame_w, frame_h)
    lane_overlap = compute_lane_overlap_score((x1, y1, x2, y2), frame_w, frame_h)
    area_growth = track.area_growth_score()

    score = (
        0.30 * proximity +
        0.20 * edge_proximity +
        0.15 * approach_factor +
        0.10 * lane_overlap +
        0.08 * roi_weight +
        0.07 * speed_norm +
        0.06 * area_norm +
        0.04 * center_intrusion
    )

    return float(score), float(dist_to_ego)


# =========================================================
# ?ш퀬李?理쒖쥌 ?좎젙
# =========================================================
def select_final_accident_car(tracker: SimpleTracker, frame_w: int, frame_h: int, danger_distance_px: int):
    """
    ???꾨젅??理쒓퀬?먯씠 ?꾨땲??
    ?꾩쟻 ?꾪뿕??+ ?곗냽 ?꾪뿕 援ш컙 + 以묒븰 移⑤쾾 ?뺣룄瑜??④퍡 遊?
    """
    best_track_id = None
    best_value = -1.0
    best_meta = None
    second_best_value = -1.0

    vote_scores = build_track_vote_scores(
        getattr(tracker, "_event_candidates", []),
        getattr(tracker, "_best_event", None),
        getattr(tracker, "_fps", 30.0),
    )
    total_votes = sum(vote_scores.values()) + 1e-6
    peak_frame_idx = getattr(tracker, "_best_event", {}).get("frame_idx") if getattr(tracker, "_best_event", None) is not None else None
    collision_frame_idx = getattr(tracker, "_collision_frame_idx", peak_frame_idx)

    for tid, tr in tracker.tracks.items():
        if len(tr.frame_indices) < 4:
            continue

        center = tr.latest_center()
        bbox = tr.latest_bbox()
        if center is None or bbox is None:
            continue

        roi_weight = compute_roi_weight(center, frame_w, frame_h)
        center_intrusion = compute_center_intrusion(center, frame_w, frame_h)
        lane_overlap = compute_lane_overlap_score(bbox, frame_w, frame_h)
        max_risk = tr.max_risk()
        mean_risk = tr.mean_risk()
        risk_count = tr.risk_count_above(thr=0.45)
        streak = tr.high_risk_streak(thr=0.45)
        area_growth = tr.area_growth_score()

        recency_bonus = 1.0 / (1.0 + max(0, tr.lost_count))
        ego = get_ego_point(frame_w, frame_h)
        dists = [euclidean(c, ego) for c in tr.center_history]
        min_dist = min(dists) if dists else 1e9
        max_dist = max(dists) if dists else 1e9
        approach_dist = max_dist - min_dist

        approach_score = clamp(approach_dist / (frame_h * 0.3), 0.0, 1.0)
        close_proximity_score = 1.0 - clamp(min_dist / (danger_distance_px * 2.0), 0.0, 1.0)
        vote_ratio = clamp(vote_scores.get(tid, 0.0) / total_votes, 0.0, 1.0)

        if peak_frame_idx is not None and tr.frame_indices:
            nearest_peak_gap = min(abs(fi - peak_frame_idx) for fi in tr.frame_indices)
            peak_alignment = 1.0 - clamp(nearest_peak_gap / 20.0, 0.0, 1.0)
        else:
            peak_alignment = 0.5

        if collision_frame_idx is not None and tr.frame_indices:
            nearest_collision_gap = min(abs(fi - collision_frame_idx) for fi in tr.frame_indices)
            collision_alignment = 1.0 - clamp(nearest_collision_gap / 12.0, 0.0, 1.0)
            col_idx = int(np.argmin([abs(fi - collision_frame_idx) for fi in tr.frame_indices]))
            col_center = tr.center_history[col_idx]
            col_dist = euclidean(col_center, ego)
            collision_proximity = 1.0 - clamp(col_dist / (danger_distance_px * 1.8), 0.0, 1.0)
            lo = max(0, col_idx - 3)
            hi = min(len(tr.center_history) - 1, col_idx + 3)
            if hi > lo:
                d_pre = euclidean(tr.center_history[lo], ego)
                d_post = euclidean(tr.center_history[hi], ego)
                collision_closing = clamp((d_pre - d_post) / 35.0, 0.0, 1.0)
            else:
                collision_closing = 0.0
        else:
            collision_alignment = 0.4
            collision_proximity = 0.0
            collision_closing = 0.0

        self_vehicle_penalty = compute_self_vehicle_penalty(tr, frame_w, frame_h)

        final_value = (
            0.14 * max_risk +
            0.10 * mean_risk +
            0.10 * close_proximity_score +
            0.09 * approach_score +
            0.08 * min(risk_count / 10.0, 1.0) +
            0.06 * min(streak / 6.0, 1.0) +
            0.08 * vote_ratio +
            0.06 * peak_alignment +
            0.09 * collision_alignment +
            0.07 * collision_proximity +
            0.05 * collision_closing +
            0.04 * lane_overlap +
            0.03 * center_intrusion +
            0.02 * area_growth +
            0.01 * recency_bonus -
            0.10 * self_vehicle_penalty
        )

        if min_dist > danger_distance_px * 2.5:
            final_value *= 0.1

        if final_value > best_value:
            second_best_value = best_value
        elif final_value > second_best_value:
            second_best_value = final_value

        if final_value > best_value:
            best_value = final_value
            best_track_id = tid
            best_meta = {
                "track_id": tid,
                "final_value": round(final_value, 4),
                "max_risk": round(max_risk, 4),
                "mean_risk": round(mean_risk, 4),
                "risk_count_above_0_45": risk_count,
                "high_risk_streak": streak,
                "lane_overlap": round(lane_overlap, 4),
                "roi_weight": round(roi_weight, 4),
                "center_intrusion": round(center_intrusion, 4),
                "area_growth": round(area_growth, 4),
                "min_dist_to_ego": round(min_dist, 2),
                "approach_dist": round(approach_dist, 2),
                "vote_ratio": round(vote_ratio, 4),
                "peak_alignment": round(peak_alignment, 4),
                "collision_alignment": round(collision_alignment, 4),
                "collision_proximity": round(collision_proximity, 4),
                "collision_closing": round(collision_closing, 4),
                "self_vehicle_penalty": round(self_vehicle_penalty, 4),
            }

    if best_track_id is None:
        return None, None

    margin = max(0.0, best_value - max(0.0, second_best_value))
    confidence = clamp(0.55 * best_value + 0.45 * margin, 0.0, 1.0)

    if best_meta is not None:
        best_meta["confidence"] = round(confidence, 4)
        best_meta["selection_margin"] = round(margin, 4)
        best_meta["best_value"] = round(best_value, 4)
        best_meta["second_best_value"] = round(max(0.0, second_best_value), 4)

    return best_track_id, best_meta


# =========================================================
# 怨쇱떎 異붿젙
# =========================================================
def estimate_fault_ratio_accident_vs_blackbox(
    accident_track: Track,
    frame_w: int,
    frame_h: int
) -> dict:
    speed = accident_track.get_speed(k=4)
    dir_change = accident_track.heading_change_near_end(pre_n=5, post_n=5)
    center = accident_track.center_history[-1] if accident_track.center_history else (frame_w / 2, frame_h / 2)

    roi_weight = compute_roi_weight(center, frame_w, frame_h)
    approach_factor = compute_approach_factor(accident_track, frame_w, frame_h)

    speed_norm = clamp(speed / 25.0, 0.0, 1.0)
    dir_norm = clamp(dir_change / 90.0, 0.0, 1.0)

    lateral_offset = abs(center[0] - frame_w / 2) / (frame_w / 2 + 1e-6)
    center_intrusion = 1.0 - clamp(lateral_offset, 0.0, 1.0)

    accident_fault_raw = (
        50
        + 20 * dir_norm
        + 15 * speed_norm
        + 10 * approach_factor
        + 5 * center_intrusion
    )

    # 10?⑥쐞濡?諛섏삱由?(?? 70:30, 20:80)
    rounded_fault = int(round(clamp(accident_fault_raw, 0, 100) / 10.0)) * 10
    accident_fault_percent = int(clamp(rounded_fault, 10, 90))
    blackbox_fault_percent = 100 - accident_fault_percent

    reasons = []
    if dir_norm > 0.35:
        reasons.append("사고차의 충돌 전후 진행 방향 변화가 크게 관측됨")
    if speed_norm > 0.35:
        reasons.append("사고차의 상대 이동 속도가 높게 추정됨")
    if approach_factor > 0.30:
        reasons.append("사고차가 블랙박스 차량 방향으로 접근하는 움직임이 확인됨")
    if center_intrusion > 0.65:
        reasons.append("사고차가 도로 중앙 진행 영역으로 깊게 진입한 것으로 보임")
    if not reasons:
        reasons.append("사고차의 운동 특성이 기준치 대비 크지 않아 보수적으로 과실 비율을 추정함")

    return {
        "accident_car_track_id": accident_track.track_id,
        "accident_car_fault_percent": accident_fault_percent,
        "blackbox_car_fault_percent": blackbox_fault_percent,
        "accident_car_direction_change_deg": round(dir_change, 2),
        "accident_car_speed_score": round(speed, 2),
        "accident_car_roi_weight": round(roi_weight, 3),
        "accident_car_approach_score": round(approach_factor, 3),
        "reasons": reasons,
        "note": "본 결과는 영상 기반 휴리스틱 추정이며, 법적 판단을 대체하지 않습니다."
    }


def build_fault_calibration_features(
    fault_result: dict,
    final_selection_meta: Optional[dict],
    best_event: Optional[dict],
    event_candidates: List[dict],
    collision_frame_idx: Optional[int],
    total_frames: int,
    accident_track_length: int = 0,
):
    final_selection_meta = final_selection_meta or {}
    best_event = best_event or {}
    total_frames = max(1, int(total_frames))

    return {
        "heuristic_fault_accident": float(fault_result.get("accident_car_fault_percent", 50)),
        "accident_car_direction_change_deg": float(fault_result.get("accident_car_direction_change_deg", 0)),
        "accident_car_speed_score": float(fault_result.get("accident_car_speed_score", 0)),
        "accident_car_roi_weight": float(fault_result.get("accident_car_roi_weight", 0)),
        "accident_car_approach_score": float(fault_result.get("accident_car_approach_score", 0)),
        "selection_confidence": float(final_selection_meta.get("confidence", 0)),
        "selection_margin": float(final_selection_meta.get("selection_margin", 0)),
        "selection_best_value": float(final_selection_meta.get("best_value", 0)),
        "selection_second_best_value": float(final_selection_meta.get("second_best_value", 0)),
        "selection_collision_proximity": float(final_selection_meta.get("collision_proximity", 0)),
        "selection_collision_closing": float(final_selection_meta.get("collision_closing", 0)),
        "selection_peak_alignment": float(final_selection_meta.get("peak_alignment", 0)),
        "best_event_score": float(best_event.get("score", 0)),
        "best_event_distance_to_blackbox_proxy": float(best_event.get("distance_to_blackbox_proxy", 0)),
        "event_density": float(len(event_candidates)) / float(total_frames),
        "collision_frame_ratio": float(collision_frame_idx if collision_frame_idx is not None else 0) / float(total_frames),
        "accident_track_length": float(accident_track_length),
    }


# =========================================================
# YOLO 寃異?
# =========================================================
def detect_vehicles(model: YOLO, frame: np.ndarray):
    results = model.predict(frame, verbose=False, conf=0.35)
    detections = []

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_idx = int(box.cls[0].item())
            class_name = model.names[cls_idx]
            if class_name not in VEHICLE_CLASS_NAMES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
            conf = float(box.conf[0].item())
            center = bbox_center(x1, y1, x2, y2)

            detections.append({
                "bbox": (x1, y1, x2, y2),
                "center": center,
                "class_name": class_name,
                "conf": conf
            })

    return detections


# =========================================================
# 1李?遺꾩꽍
# =========================================================
def analyze_pass(
    video_path: str,
    danger_distance_px: int,
    model_path: str
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"?곸긽???????놁뒿?덈떎: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model = YOLO(model_path)
    stabilizer = VideoStabilizer()
    tracker = SimpleTracker(max_distance=95.0, max_lost=12)

    frame_idx = 0
    best_event = None
    event_candidates = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stabilized_frame = stabilizer.stabilize(frame)
        detections = detect_vehicles(model, stabilized_frame)
        tracks = tracker.update(detections, frame_idx)

        active_tracks = []
        for tid, tr in tracks.items():
            if len(tr.frame_indices) == 0:
                continue
            if tr.last_frame == frame_idx:
                active_tracks.append(tr)

        frame_best_track_id = None
        frame_best_score = -1.0
        frame_best_dist = 1e9

        for tr in active_tracks:
            risk_score, dist_to_ego = compute_ego_collision_risk(
                tr, frame_w, frame_h, danger_distance_px
            )
            tr.add_risk(risk_score, frame_idx)

            if risk_score > frame_best_score:
                frame_best_score = risk_score
                frame_best_dist = dist_to_ego
                frame_best_track_id = tr.track_id

        if frame_best_track_id is not None:
            event_info = {
                "frame_idx": frame_idx,
                "time_sec": round(frame_idx / fps, 2),
                "accident_car_track_id": frame_best_track_id,
                "score": round(frame_best_score, 4),
                "distance_to_blackbox_proxy": round(frame_best_dist, 2)
            }
            event_candidates.append(event_info)

            if best_event is None or frame_best_score > best_event["score"]:
                best_event = event_info.copy()

        frame_idx += 1

    cap.release()

    collision_frame_idx = estimate_collision_frame(event_candidates, best_event, fps)
    tracker._event_candidates = event_candidates
    tracker._best_event = best_event
    tracker._fps = fps
    tracker._collision_frame_idx = collision_frame_idx

    accident_car_track_id, final_selection_meta = select_final_accident_car(tracker, frame_w, frame_h, danger_distance_px)

    if accident_car_track_id is None and best_event is not None:
        accident_car_track_id = best_event["accident_car_track_id"]
        final_selection_meta = {
            "fallback": True,
            "reason": "누적 위험도 기반 선택이 실패하여 최고 단일 이벤트 결과를 대체 사용"
        }

    return {
        "fps": fps,
        "frame_w": frame_w,
        "frame_h": frame_h,
        "total_frames": total_frames,
        "tracker": tracker,
        "best_event": best_event,
        "collision_frame_idx": collision_frame_idx,
        "event_candidates": event_candidates,
        "accident_car_track_id": accident_car_track_id,
        "final_selection_meta": final_selection_meta
    }


# =========================================================
# 2李??뚮뜑留?
# =========================================================
def render_annotated_video(
    video_path: str,
    output_video_path: str,
    accident_car_track_id: Optional[int],
    fault_result: Optional[dict],
    danger_distance_px: int,
    model_path: str
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"?곸긽???????놁뒿?덈떎: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 釉뚮씪?곗? ?ъ깮 ?명솚?깆쓣 ?꾪빐 avc1 (H.264) ?ъ슜 沅뚯옣
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_w, frame_h))

    model = YOLO(model_path)
    stabilizer = VideoStabilizer()
    tracker = SimpleTracker(max_distance=95.0, max_lost=12)

    frame_idx = 0
    ego_x, ego_y = get_ego_point(frame_w, frame_h)
    ego_lane_box = get_ego_lane_box(frame_w, frame_h)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stabilized_frame = stabilizer.stabilize(frame)
        detections = detect_vehicles(model, stabilized_frame)
        tracks = tracker.update(detections, frame_idx)

        active_tracks = []
        for tid, tr in tracks.items():
            if len(tr.frame_indices) == 0:
                continue
            if tr.last_frame == frame_idx:
                active_tracks.append(tr)

        vis = stabilized_frame.copy()

        cv2.rectangle(
            vis,
            (ego_lane_box[0], ego_lane_box[1]),
            (ego_lane_box[2], ego_lane_box[3]),
            (0, 255, 255),
            2
        )
        cv2.putText(
            vis,
            "EGO LANE ROI",
            (ego_lane_box[0], max(20, ego_lane_box[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.circle(vis, (int(ego_x), int(ego_y)), 8, (255, 255, 0), -1)
        cv2.putText(
            vis,
            "BLACKBOX CAR",
            (int(ego_x) - 90, int(ego_y) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        for tr in active_tracks:
            x1, y1, x2, y2 = tr.bbox
            cx, cy = tr.center_history[-1]
            speed = tr.get_speed(k=3)
            heading = tr.get_heading()
            roi_weight = compute_roi_weight((cx, cy), frame_w, frame_h)
            risk_score, dist_to_ego = compute_ego_collision_risk(tr, frame_w, frame_h, danger_distance_px)

            is_accident_car = (accident_car_track_id is not None and tr.track_id == accident_car_track_id)

            color = (0, 255, 0)
            label = f"ID {tr.track_id} {tr.class_name}"

            if is_accident_car:
                color = (0, 0, 255)
                fault_pct = fault_result.get("accident_car_fault_percent", 0) if fault_result else 0
                label = f"?ш퀬李⑤웾(怨쇱떎 {fault_pct}%) | ID {tr.track_id}"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.circle(vis, (int(cx), int(cy)), 4, color, -1)

            text1 = label
            text2 = f"spd:{speed:.1f} roi:{roi_weight:.2f}"
            text3 = f"risk:{risk_score:.2f} dist:{dist_to_ego:.1f}"
            text4 = f"heading:{heading:.1f}" if heading is not None else "heading:NA"

            if is_accident_car:
                vis = put_text_korean(vis, text1, (x1, max(28, y1 - 10)), 18, color)
            else:
                cv2.putText(vis, text1, (x1, max(20, y1 - 28)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(vis, text2, (x1, max(40, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
            cv2.putText(vis, text3, (x1, max(60, y1 + 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
            cv2.putText(vis, text4, (x1, max(80, y1 + 26)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

            pts = tr.center_history[-20:]
            for k in range(1, len(pts)):
                p1 = (int(pts[k - 1][0]), int(pts[k - 1][1]))
                p2 = (int(pts[k][0]), int(pts[k][1]))
                cv2.line(vis, p1, p2, color, 2)

        if fault_result is not None:
            summary_text = f"?ш퀬李?怨쇱떎: {fault_result['accident_car_fault_percent']}% / 釉붾컯李?怨쇱떎: {fault_result['blackbox_car_fault_percent']}%"
            vis = put_text_korean(vis, summary_text, (20, 45), 24, (0, 0, 255))
        elif accident_car_track_id is not None:
            cv2.putText(
                vis,
                f"Selected accident car: Track {accident_car_track_id}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        writer.write(vis)
        frame_idx += 1

    cap.release()
    writer.release()


# =========================================================
# ?ш퀬 ?꾨젅??罹≪쿂
# =========================================================
def save_capture_frames(
    video_path: str,
    capture_dir: str,
    event_candidates: List[dict],
    fps: float
):
    capture_paths = []
    if not event_candidates:
        return capture_paths

    event_candidates_sorted = sorted(event_candidates, key=lambda x: x["score"], reverse=True)

    selected_events = []
    used_frames = []

    for ev in event_candidates_sorted:
        if all(abs(ev["frame_idx"] - uf) > int(fps * 0.8) for uf in used_frames):
            selected_events.append(ev)
            used_frames.append(ev["frame_idx"])
        if len(selected_events) >= 3:
            break

    cap = cv2.VideoCapture(video_path)
    idx_to_event = {ev["frame_idx"]: ev for ev in selected_events}
    fidx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if fidx in idx_to_event:
            save_name = f"capture_frame_{fidx}.jpg"
            save_path = os.path.join(capture_dir, save_name)
            cv2.imwrite(save_path, frame)
            capture_paths.append(save_path)

        fidx += 1

    cap.release()
    return capture_paths


# =========================================================
# 硫붿씤
# =========================================================
def analyze_video(
    video_path: str,
    output_dir: str,
    danger_distance_px: int = 200,
    model_path: str = DEFAULT_MODEL_PATH,
    calibration_model_path: str = r"C:\Users\tony_\car_accident_ai\models\fault_regressor_v1.npz",
):
    ensure_dir(output_dir)
    capture_dir = os.path.join(os.path.dirname(output_dir), "captures")
    ensure_dir(capture_dir)

    output_video_path = os.path.join(output_dir, f"analyzed_{os.path.basename(video_path)}")

    analysis_result = analyze_pass(
        video_path=video_path,
        danger_distance_px=danger_distance_px,
        model_path=model_path
    )

    fps = analysis_result["fps"]
    frame_w = analysis_result["frame_w"]
    frame_h = analysis_result["frame_h"]
    total_frames = analysis_result["total_frames"]
    tracker = analysis_result["tracker"]
    best_event = analysis_result["best_event"]
    collision_frame_idx = analysis_result.get("collision_frame_idx")
    event_candidates = analysis_result["event_candidates"]
    accident_car_track_id = analysis_result["accident_car_track_id"]
    final_selection_meta = analysis_result["final_selection_meta"]

    capture_paths = save_capture_frames(
        video_path=video_path,
        capture_dir=capture_dir,
        event_candidates=event_candidates,
        fps=fps
    )

    fault_result = None
    if accident_car_track_id is not None and accident_car_track_id in tracker.tracks:
        accident_track = tracker.tracks[accident_car_track_id]
        fault_result = estimate_fault_ratio_accident_vs_blackbox(
            accident_track=accident_track,
            frame_w=frame_w,
            frame_h=frame_h
        )
        calibrator = load_calibrator_if_exists(calibration_model_path)
        if calibrator is not None:
            feat = build_fault_calibration_features(
                fault_result=fault_result,
                final_selection_meta=final_selection_meta,
                best_event=best_event,
                event_candidates=event_candidates,
                collision_frame_idx=collision_frame_idx,
                total_frames=total_frames,
                accident_track_length=len(accident_track.frame_indices),
            )
            pred_fault = float(calibrator.predict_fault_percent(feat))
            pred_fault = float(clamp(pred_fault, 0.0, 100.0))
            old_fault = int(fault_result.get("accident_car_fault_percent", 50))
            fault_result["accident_car_fault_percent_heuristic"] = old_fault
            fault_result["blackbox_car_fault_percent_heuristic"] = 100 - old_fault
            fault_result["accident_car_fault_percent"] = int(round(pred_fault))
            fault_result["blackbox_car_fault_percent"] = int(round(100.0 - pred_fault))
            fault_result["calibration_model_path"] = calibration_model_path
            fault_result["calibration_applied"] = True
            fault_result["calibrated_features"] = feat

    render_annotated_video(
        video_path=video_path,
        output_video_path=output_video_path,
        accident_car_track_id=accident_car_track_id,
        fault_result=fault_result,
        danger_distance_px=danger_distance_px,
        model_path=model_path
    )

    # Generate simulation video (OpenCV 3D renderer)
    simulation_video_path = os.path.join(output_dir, f"simulation_{os.path.basename(video_path)}")
    create_3d_simulation(
        output_path=simulation_video_path,
        tracker=tracker,
        accident_car_track_id=accident_car_track_id,
        frame_w=frame_w,
        frame_h=frame_h,
        fps=fps,
        total_frames=total_frames,
        best_event=best_event,
        collision_frame_idx=collision_frame_idx,
    )

    summary = {
        "video_path": video_path,
        "output_video_path": output_video_path,
        "simulation_video_path": simulation_video_path,
        "capture_paths": capture_paths,
        "total_frames": total_frames,
        "fps": fps,
        "frame_size": [frame_w, frame_h],
        "accident_car_track_id": accident_car_track_id,
        "best_event": best_event,
        "collision_frame_idx": collision_frame_idx,
        "final_selection_meta": final_selection_meta,
        "fault_result": fault_result,
        "fault_ratio_display": (
            f"사고차 {fault_result['accident_car_fault_percent']} / 블랙박스차 {fault_result['blackbox_car_fault_percent']}"
            if fault_result is not None else None
        ),
        "note": "과실 판단은 영상 기반 휴리스틱 추정 결과입니다."
    }

    json_path = os.path.join(
        output_dir,
        f"{os.path.splitext(os.path.basename(video_path))[0]}_summary.json"
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary["summary_json_path"] = json_path
    return summary


