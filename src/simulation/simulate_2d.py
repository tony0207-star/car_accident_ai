import math
import os
from bisect import bisect_left
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _draw_rotated_car(
    canvas: np.ndarray,
    center: Tuple[float, float],
    length_px: float,
    width_px: float,
    heading_deg: float,
    color: Tuple[int, int, int],
):
    cx, cy = center
    theta = math.radians(heading_deg)

    fwd = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    right = np.array([math.cos(theta + math.pi / 2), math.sin(theta + math.pi / 2)], dtype=np.float32)

    half_l = length_px * 0.5
    half_w = width_px * 0.5

    p1 = np.array([cx, cy], dtype=np.float32) + fwd * half_l + right * half_w
    p2 = np.array([cx, cy], dtype=np.float32) + fwd * half_l - right * half_w
    p3 = np.array([cx, cy], dtype=np.float32) - fwd * half_l - right * half_w
    p4 = np.array([cx, cy], dtype=np.float32) - fwd * half_l + right * half_w
    pts = np.array([p1, p2, p3, p4], dtype=np.int32)

    cv2.fillConvexPoly(canvas, pts, color)
    cv2.polylines(canvas, [pts], isClosed=True, color=(20, 20, 20), thickness=2)

    # Front marker
    front = np.array([cx, cy], dtype=np.float32) + fwd * (half_l * 0.75)
    cv2.circle(canvas, (int(front[0]), int(front[1])), max(2, int(width_px * 0.12)), (235, 235, 255), -1)


def _interp_at_frame(frames: List[int], values: List[Tuple[float, float]], frame_idx: int) -> Optional[Tuple[float, float]]:
    if not frames or not values:
        return None
    if frame_idx <= frames[0]:
        return values[0]
    if frame_idx >= frames[-1]:
        return values[-1]

    pos = bisect_left(frames, frame_idx)
    if pos < len(frames) and frames[pos] == frame_idx:
        return values[pos]

    f0, f1 = frames[pos - 1], frames[pos]
    v0 = np.array(values[pos - 1], dtype=np.float32)
    v1 = np.array(values[pos], dtype=np.float32)
    t = (frame_idx - f0) / max(1.0, float(f1 - f0))
    out = v0 * (1.0 - t) + v1 * t
    return float(out[0]), float(out[1])


def _heading_from_history(samples: List[Tuple[float, float]], fallback_deg: float = -90.0) -> float:
    if len(samples) < 2:
        return fallback_deg
    p1 = samples[-2]
    p2 = samples[-1]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return fallback_deg
    return math.degrees(math.atan2(dy, dx))


def _to_birdeye_point(
    frame_pt: Tuple[float, float],
    frame_w: int,
    frame_h: int,
    sim_w: int,
    sim_h: int,
) -> Tuple[float, float]:
    cx, cy = frame_pt

    ego_x = sim_w * 0.5
    ego_y = sim_h * 0.82

    lateral_scale = sim_w * 0.52 / max(frame_w, 1)
    depth_scale = sim_h * 0.75 / max(frame_h, 1)

    x = ego_x + (cx - frame_w * 0.5) * lateral_scale
    y = ego_y - (frame_h * 0.95 - cy) * depth_scale

    x = float(max(30, min(sim_w - 30, x)))
    y = float(max(20, min(sim_h - 20, y)))
    return x, y


def create_2d_simulation(
    output_path: str,
    tracker=None,
    accident_car_track_id: Optional[int] = None,
    frame_w: int = 1280,
    frame_h: int = 720,
    fps: float = 30.0,
    total_frames: int = 150,
    best_event: Optional[dict] = None,
):
    """
    블랙박스 영상 추적 결과 기반 2D 탑뷰 시뮬레이션 생성.
    - 블랙박스 차량(ego): 화면 하단 중심 고정
    - 사고차: 추적 중심 좌표를 탑뷰 좌표로 투영하여 재현
    """
    sim_w, sim_h = 880, 1120
    fps = max(1.0, float(fps))
    total_frames = max(1, int(total_frames))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (sim_w, sim_h))

    ego_center = (sim_w * 0.5, sim_h * 0.82)
    ego_heading = -90.0
    ego_len, ego_wid = 120.0, 62.0

    acc_frames: List[int] = []
    acc_centers: List[Tuple[float, float]] = []
    acc_sizes: List[Tuple[float, float]] = []

    if tracker is not None and accident_car_track_id is not None and accident_car_track_id in tracker.tracks:
        tr = tracker.tracks[accident_car_track_id]
        acc_frames = [int(x) for x in tr.frame_indices]
        acc_centers = [(float(c[0]), float(c[1])) for c in tr.center_history]
        for b in tr.bbox_history:
            bw = max(1.0, float(b[2] - b[0]))
            bh = max(1.0, float(b[3] - b[1]))
            # bbox 크기를 탑뷰 차량 크기로 스케일
            sim_len = float(np.clip((bh / max(frame_h, 1)) * 420.0, 85.0, 170.0))
            sim_wid = float(np.clip((bw / max(frame_w, 1)) * 360.0, 42.0, 90.0))
            acc_sizes.append((sim_len, sim_wid))

    if not acc_frames:
        # 추적 정보가 없을 때 fallback 데모
        acc_frames = list(range(total_frames))
        acc_centers = [(frame_w * 0.58 - i * 1.3, frame_h * 0.8 - i * 1.8) for i in range(total_frames)]
        acc_sizes = [(120.0, 62.0)] * total_frames

    collision_frame = None
    if best_event is not None and "frame_idx" in best_event:
        collision_frame = int(best_event["frame_idx"])

    acc_bev_history: List[Tuple[float, float]] = []
    acc_heading_history: List[float] = []
    collided = False
    collision_center = None

    for frame_idx in range(total_frames):
        canvas = np.full((sim_h, sim_w, 3), (38, 42, 51), dtype=np.uint8)

        # Road
        road_left = int(sim_w * 0.20)
        road_right = int(sim_w * 0.80)
        cv2.rectangle(canvas, (road_left, 0), (road_right, sim_h), (56, 60, 70), -1)
        cv2.line(canvas, (road_left, 0), (road_left, sim_h), (124, 129, 141), 3)
        cv2.line(canvas, (road_right, 0), (road_right, sim_h), (124, 129, 141), 3)

        # Moving lane markers
        lane_x = int((road_left + road_right) * 0.5)
        dash_h = 55
        gap = 45
        offset = int((frame_idx * 18) % (dash_h + gap))
        y = -offset
        while y < sim_h:
            cv2.line(canvas, (lane_x, y), (lane_x, y + dash_h), (235, 235, 235), 5)
            y += dash_h + gap

        # Accident car position and heading (video-based)
        frame_pt = _interp_at_frame(acc_frames, acc_centers, frame_idx)
        size_pt = _interp_at_frame(acc_frames, acc_sizes, frame_idx)
        if frame_pt is not None:
            acc_bev = _to_birdeye_point(frame_pt, frame_w, frame_h, sim_w, sim_h)
            acc_bev_history.append(acc_bev)
            acc_heading = _heading_from_history(acc_bev_history, fallback_deg=-90.0)
            acc_heading_history.append(acc_heading)
            acc_len, acc_wid = size_pt if size_pt is not None else (120.0, 62.0)
        else:
            acc_bev = None
            acc_len, acc_wid = 120.0, 62.0
            acc_heading = acc_heading_history[-1] if acc_heading_history else -90.0

        # Collision trigger
        if acc_bev is not None and not collided:
            if collision_frame is not None:
                if abs(frame_idx - collision_frame) <= 1:
                    collided = True
                    collision_center = (int((acc_bev[0] + ego_center[0]) * 0.5), int((acc_bev[1] + ego_center[1]) * 0.5))
            else:
                dist = float(np.linalg.norm(np.array(acc_bev) - np.array(ego_center)))
                if dist <= (ego_len * 0.42 + acc_len * 0.42):
                    collided = True
                    collision_center = (int((acc_bev[0] + ego_center[0]) * 0.5), int((acc_bev[1] + ego_center[1]) * 0.5))

        # Draw path
        if len(acc_bev_history) > 1:
            for i in range(1, len(acc_bev_history)):
                p1 = (int(acc_bev_history[i - 1][0]), int(acc_bev_history[i - 1][1]))
                p2 = (int(acc_bev_history[i][0]), int(acc_bev_history[i][1]))
                cv2.line(canvas, p1, p2, (70, 100, 255), 3)

        # Draw cars
        _draw_rotated_car(canvas, ego_center, ego_len, ego_wid, ego_heading, (255, 140, 80))
        if acc_bev is not None:
            _draw_rotated_car(canvas, acc_bev, acc_len, acc_wid, acc_heading, (70, 90, 255))

        # Collision effect
        if collided and collision_center is not None:
            pulse = 36 + int(8 * math.sin(frame_idx * 0.5))
            cv2.circle(canvas, collision_center, pulse, (0, 190, 255), -1)
            cv2.circle(canvas, collision_center, max(10, pulse // 2), (0, 245, 255), -1)
            cv2.putText(
                canvas,
                "COLLISION",
                (int(sim_w * 0.38), int(sim_h * 0.15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 40, 240),
                3,
            )

        # HUD
        cv2.putText(canvas, "Top View Simulation (Video-Based)", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (235, 235, 240), 2)
        cv2.putText(canvas, "Orange: Blackbox car  |  Blue: Accident car", (22, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 235), 2)
        cv2.putText(canvas, f"Frame: {frame_idx}", (22, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 195, 210), 2)

        writer.write(canvas)

    writer.release()
    return output_path


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "outputs", "videos")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "simulation_2d.mp4")
    create_2d_simulation(out_path)
