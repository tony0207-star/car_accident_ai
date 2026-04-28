import math
import os
from bisect import bisect_left
from typing import List, Optional, Tuple

import cv2
import numpy as np
try:
    import trimesh  # type: ignore
except Exception:
    trimesh = None

MESH_MODEL_CANDIDATES = [
    os.path.join("assets", "models", "turbosquid_simple_car_1102392.obj"),
    os.path.join("assets", "models", "simple_car.obj"),
    os.path.join("assets", "models", "simple_car.fbx"),
    os.path.join("assets", "models", "simple_car.obj.fbx"),
    os.path.join("assets", "models", "simple_car.3ds"),
    os.path.join("assets", "models", "car.obj"),
    os.path.join("assets", "models", "car.fbx"),
    os.path.join("assets", "models", "car.3ds"),
]
_MESH_CACHE = {"loaded": False, "model": None}
MESH_WIREFRAME = True
DEFAULT_SIM_VIEW = "chase"  # "chase" or "top"
PARTICLE_COUNT = 45
SPARK_COLOR = (120, 240, 255)
GLASS_COLOR = (220, 235, 245)

class ParticleSystem:
    def __init__(self):
        self.particles = []

    def emit(self, pos: np.ndarray, vel_base: np.ndarray, count: int, ptype: str = "spark"):
        for _ in range(count):
            # random direction and speed
            v = vel_base + np.random.normal(0, 2.5, 3)
            life = np.random.uniform(0.5, 1.8)
            size = np.random.uniform(1.5, 4.0) if ptype == "spark" else np.random.uniform(2.5, 6.0)
            color = SPARK_COLOR if ptype == "spark" else GLASS_COLOR
            self.particles.append({
                "pos": pos.copy(),
                "vel": v,
                "life": life,
                "max_life": life,
                "size": size,
                "color": color,
                "type": ptype
            })

    def update(self, dt: float):
        still_alive = []
        for p in self.particles:
            p["life"] -= dt
            if p["life"] > 0:
                p["pos"] += p["vel"] * dt
                p["vel"][1] -= 9.8 * dt  # gravity
                still_alive.append(p)
        self.particles = still_alive

    def draw(self, canvas: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray, fx: float, fy: float, cx: float, cy: float):
        for p in self.particles:
            pp = _project_point(p["pos"], cam_pos, cam_rot, fx, fy, cx, cy)
            if pp:
                alpha = p["life"] / p["max_life"]
                r = int(p["size"] * (0.5 + 0.5 * alpha))
                col = tuple(int(c * alpha) for c in p["color"])
                cv2.circle(canvas, (pp[0], pp[1]), r, col, -1, lineType=cv2.LINE_AA)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v) + 1e-8
    return v / n


def _smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _look_at(camera: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    z_axis = _normalize(target - camera)
    x_axis = _normalize(np.cross(up, z_axis))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=0)


def _project_point(
    p_world: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Optional[Tuple[int, int, float]]:
    rel = p_world - cam_pos
    pc = cam_rot @ rel
    if pc[2] <= 0.2:
        return None
    u = fx * (pc[0] / pc[2]) + cx
    v = cy - fy * (pc[1] / pc[2])  # keep world-up rendered upward
    return int(u), int(v), float(pc[2])


def _interp_at_frame(frames: List[int], values: List[Tuple[float, ...]], frame_idx: int) -> Optional[Tuple[float, ...]]:
    if not frames or not values:
        return None
    # Guard against length mismatch between timeline and value series.
    n = min(len(frames), len(values))
    if n <= 0:
        return None
    frames = frames[:n]
    values = values[:n]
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
    return tuple(float(x) for x in out.tolist())


def _moving_average(vals: List[float], k: int = 5) -> List[float]:
    if not vals:
        return vals
    k = max(1, int(k))
    pad = k // 2
    arr = np.array(vals, dtype=np.float32)
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    out = np.convolve(padded, kernel, mode="valid")
    return [float(x) for x in out]


def _build_natural_relative_path(
    rel_frames: List[int],
    rel_x: List[float],
    rel_z: List[float],
    total_frames: int,
    impact_idx: int,
) -> Tuple[List[float], List[float]]:
    # Convert noisy tracked path into a sparse, human-readable trajectory.
    if total_frames <= 0:
        return [], []

    if not rel_frames or not rel_x or not rel_z:
        x = [2.0 - 0.012 * i for i in range(total_frames)]
        z = [20.0 - 0.075 * i for i in range(total_frames)]
        return _moving_average(x, 9), _moving_average(z, 9)

    values = list(zip(rel_x, rel_z))
    raw_x = []
    raw_z = []
    for f in range(total_frames):
        p = _interp_at_frame(rel_frames, values, f)
        if p is None:
            p = (rel_x[-1], rel_z[-1])
        raw_x.append(float(p[0]))
        raw_z.append(float(p[1]))

    i0 = 0
    i1 = int(np.clip(impact_idx - 28, 0, total_frames - 1))
    i2 = int(np.clip(impact_idx - 10, 0, total_frames - 1))
    i3 = int(np.clip(impact_idx, 0, total_frames - 1))
    i4 = int(np.clip(impact_idx + 18, 0, total_frames - 1))
    i5 = total_frames - 1
    anchors = sorted(set([i0, i1, i2, i3, i4, i5]))

    def local_med(arr: List[float], idx: int, r: int = 3) -> float:
        s = max(0, idx - r)
        e = min(total_frames, idx + r + 1)
        return float(np.median(np.array(arr[s:e], dtype=np.float32)))

    ax = [local_med(raw_x, i, 3) for i in anchors]
    az = [local_med(raw_z, i, 3) for i in anchors]

    # Detect side-entry tendency around impact.
    w0 = max(0, impact_idx - 18)
    w1 = int(np.clip(impact_idx, 0, total_frames - 1))
    dx_win = raw_x[w1] - raw_x[w0]
    dz_win = raw_z[w1] - raw_z[w0]
    side_mode = abs(dx_win) > (abs(dz_win) * 0.8 + 0.35)

    # Pre-impact smoothing:
    # - frontal cases: stronger stabilization
    # - side-entry cases: keep lateral movement to preserve crossing impact
    pre_end = max(1, anchors.index(i3) if i3 in anchors else len(anchors) // 2)
    x_start = ax[0]
    x_end = ax[pre_end]
    for k in range(pre_end + 1):
        t = k / max(1, pre_end)
        x_line = x_start * (1.0 - t) + x_end * t
        if side_mode:
            ax[k] = float(0.80 * ax[k] + 0.20 * x_line)
        else:
            ax[k] = float(0.45 * ax[k] + 0.55 * x_line)

    # Keep non-zero lateral contact point for side collisions.
    impact_anchor_idx = anchors.index(i3) if i3 in anchors else pre_end
    if side_mode and abs(ax[impact_anchor_idx]) < 0.95:
        sgn = 1.0 if dx_win >= 0 else -1.0
        ax[impact_anchor_idx] = 1.20 * sgn

    # Keep depth change natural (no harsh jumps).
    for k in range(1, len(az)):
        if anchors[k] <= i3:
            az[k] = min(az[k - 1] - 0.02, az[k])
        else:
            az[k] = max(az[k], az[k - 1] - 0.25)

    out_x = np.interp(np.arange(total_frames), np.array(anchors), np.array(ax)).astype(np.float32).tolist()
    out_z = np.interp(np.arange(total_frames), np.array(anchors), np.array(az)).astype(np.float32).tolist()
    out_x = _moving_average(out_x, 11)
    out_z = _moving_average(out_z, 11)
    return out_x, out_z


def _build_human_friendly_scenario_path(
    total_frames: int,
    impact_idx: int,
    side_mode: bool,
    side_sign: float,
    obs_x: Optional[List[float]] = None,
    obs_z: Optional[List[float]] = None,
) -> Tuple[List[float], List[float]]:
    if total_frames <= 0:
        return [], []

    imp = int(np.clip(impact_idx, 1, total_frames - 2))

    def med(arr: List[float], s: int, e: int, fallback: float) -> float:
        s = int(np.clip(s, 0, total_frames - 1))
        e = int(np.clip(e, s + 1, total_frames))
        if not arr:
            return fallback
        return float(np.median(np.array(arr[s:e], dtype=np.float32)))

    use_obs = bool(obs_x) and bool(obs_z) and len(obs_x) >= total_frames and len(obs_z) >= total_frames
    if use_obs:
        start_x = med(obs_x, 0, max(2, total_frames // 6), side_sign * 1.4)
        pre_x = med(obs_x, imp - 24, imp - 8, side_sign * 1.0)
        impact_x = med(obs_x, imp - 3, imp + 4, side_sign * 0.8)
        post_x = med(obs_x, imp + 8, imp + 26, side_sign * 0.3)
        end_x = med(obs_x, total_frames - max(2, total_frames // 6), total_frames, side_sign * 0.1)

        start_z = med(obs_z, 0, max(2, total_frames // 6), 10.5)
        pre_z = med(obs_z, imp - 24, imp - 8, 7.2)
        impact_z = med(obs_z, imp - 3, imp + 4, 5.0)
        post_z = med(obs_z, imp + 8, imp + 26, 4.8)
        end_z = med(obs_z, total_frames - max(2, total_frames // 6), total_frames, 5.0)
    else:
        start_x, pre_x, impact_x, post_x, end_x = (1.2 * side_sign, 0.95 * side_sign, 0.55 * side_sign, 0.25 * side_sign, 0.05 * side_sign)
        start_z, pre_z, impact_z, post_z, end_z = (11.5, 9.0, 6.7, 5.0, 4.8)

    if side_mode:
        # Ensure visible crossing path for side collisions.
        if abs(start_x) < 2.2:
            start_x = side_sign * 3.2
        if abs(pre_x) < 1.7:
            pre_x = side_sign * 2.1
        if abs(impact_x) < 0.9:
            impact_x = side_sign * 1.1
        impact_z = float(np.clip(impact_z, 4.6, 6.2))
    else:
        start_x = float(np.clip(start_x, -2.2, 2.2))
        pre_x = float(np.clip(pre_x, -1.8, 1.8))
        impact_x = float(np.clip(impact_x, -1.3, 1.3))

    anchors_f = [0, max(0, imp - 28), max(0, imp - 10), imp, min(total_frames - 1, imp + 14), total_frames - 1]
    anchors_x = [start_x, pre_x, impact_x, impact_x, post_x, end_x]
    anchors_z = [start_z, pre_z, max(impact_z, 5.2 if side_mode else 4.8), impact_z, post_z, end_z]

    f = np.array(anchors_f, dtype=np.int32)
    x = np.array(anchors_x, dtype=np.float32)
    z = np.array(anchors_z, dtype=np.float32)
    rel_x = np.interp(np.arange(total_frames), f, x).astype(np.float32).tolist()
    rel_z = np.interp(np.arange(total_frames), f, z).astype(np.float32).tolist()
    rel_x = _moving_average(rel_x, 13 if side_mode else 11)
    rel_z = _moving_average(rel_z, 13 if side_mode else 11)
    return rel_x, rel_z


def _heading_deg_from_points(p1: Tuple[float, float], p2: Tuple[float, float], fallback: float = 0.0) -> float:
    dx = p2[0] - p1[0]
    dz = p2[1] - p1[1]
    if abs(dx) < 1e-6 and abs(dz) < 1e-6:
        return fallback
    return math.degrees(math.atan2(dx, dz))


def _bbox_to_relative_world(frame_pt: Tuple[float, float], frame_w: int, frame_h: int) -> Tuple[float, float]:
    cx, cy = frame_pt
    rel_x = ((cx - frame_w * 0.5) / max(frame_w * 0.5, 1.0)) * 5.4
    rel_z = ((frame_h * 0.95 - cy) / max(frame_h, 1.0)) * 44.0 + 4.0
    return float(rel_x), float(np.clip(rel_z, 1.5, 80.0))


def _box_vertices(
    center_x: float,
    center_y: float,
    center_z: float,
    yaw_deg: float,
    length: float,
    width: float,
    height: float,
) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)

    hl = length * 0.5
    hw = width * 0.5
    hh = height * 0.5

    local = np.array(
        [
            [hl, -hh, hw],
            [hl, -hh, -hw],
            [-hl, -hh, -hw],
            [-hl, -hh, hw],
            [hl, hh, hw],
            [hl, hh, -hw],
            [-hl, hh, -hw],
            [-hl, hh, hw],
        ],
        dtype=np.float32,
    )

    out = []
    for lx, ly, lz in local:
        wx = center_x + (lz * c - lx * s)
        wz = center_z + (lz * s + lx * c)
        wy = center_y + ly
        out.append([wx, wy, wz])
    return np.array(out, dtype=np.float32)


def _shade(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    b, g, r = color
    return (
        int(np.clip(b * factor, 0, 255)),
        int(np.clip(g * factor, 0, 255)),
        int(np.clip(r * factor, 0, 255)),
    )


def _make_video_writer(path: str, fps: float, width: int, height: int):
    # Prefer H.264 for quality; fallback to mp4v if unavailable.
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    return writer


def _apply_post_fx(frame_bgr: np.ndarray, prev_bgr: Optional[np.ndarray], collision_active: bool) -> np.ndarray:
    frame = frame_bgr.astype(np.float32)
    # Keep image natural and stable
    if prev_bgr is not None and prev_bgr.shape == frame_bgr.shape:
        prevf = prev_bgr.astype(np.float32)
        alpha = 0.06
        frame = np.clip(frame * (1.0 - alpha) + prevf * alpha, 0, 255)

    if collision_active:
        # 충돌 시 화면 플래시 효과 (Impact flash)
        overlay = np.ones_like(frame_bgr) * 255
        alpha = 0.12 * np.random.uniform(0.4, 1.0)
        frame = cv2.addWeighted(frame.astype(np.uint8), 1.0 - alpha, overlay.astype(np.uint8), alpha, 0).astype(np.float32)

    return frame.astype(np.uint8)


def _draw_poly(canvas: np.ndarray, pts: List[Tuple[int, int]], color: Tuple[int, int, int], border: Tuple[int, int, int] = (28, 28, 34)):
    if len(pts) < 3:
        return
    arr = np.array(pts, dtype=np.int32)
    cv2.fillConvexPoly(canvas, arr, color, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [arr], True, border, 1, lineType=cv2.LINE_AA)


def _project_many(
    verts: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
):
    proj = []
    for v in verts:
        p = _project_point(v, cam_pos, cam_rot, fx, fy, cx, cy)
        if p is None:
            return None
        proj.append(p)
    return proj


def _draw_prism(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    center_x: float,
    center_y: float,
    center_z: float,
    yaw_deg: float,
    length: float,
    width: float,
    height: float,
    color: Tuple[int, int, int],
):
    verts = _box_vertices(center_x, center_y, center_z, yaw_deg, length, width, height)
    proj = _project_many(verts, cam_pos, cam_rot, fx, fy, cx, cy)
    if proj is None:
        return

    faces = [
        ([4, 5, 6, 7], _shade(color, 1.18)),
        ([0, 1, 5, 4], _shade(color, 1.00)),
        ([1, 2, 6, 5], _shade(color, 0.88)),
        ([3, 0, 4, 7], _shade(color, 0.82)),
        ([2, 3, 7, 6], _shade(color, 0.74)),
    ]

    items = []
    for idxs, c in faces:
        depth = float(np.mean([proj[i][2] for i in idxs]))
        items.append((depth, [(proj[i][0], proj[i][1]) for i in idxs], c))
    items.sort(key=lambda x: x[0], reverse=True)
    for _, pts, col in items:
        _draw_poly(canvas, pts, col)


def _draw_vehicle_high_quality(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    x: float,
    z: float,
    yaw: float,
    length: float,
    width: float,
    height: float,
    body_color: Tuple[int, int, int],
):
    mesh_drawn = _draw_mesh_vehicle_if_available(
        canvas=canvas,
        cam_pos=cam_pos,
        cam_rot=cam_rot,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        x=x,
        z=z,
        yaw=yaw,
        length=length,
        width=width,
        height=height,
        body_color=body_color,
    )

    # shadow footprint
    shadow = _box_vertices(x, 0.02, z, yaw, length, width, 0.02)
    shadow_proj = _project_many(shadow, cam_pos, cam_rot, fx, fy, cx, cy)
    if shadow_proj is not None:
        _draw_poly(canvas, [(shadow_proj[i][0], shadow_proj[i][1]) for i in [0, 1, 2, 3]], (16, 16, 20), border=(16, 16, 20))

    if not mesh_drawn:
        # body
        _draw_prism(
            canvas,
            cam_pos,
            cam_rot,
            fx,
            fy,
            cx,
            cy,
            x,
            0.55,
            z,
            yaw,
            length,
            width,
            height * 0.62,
            body_color,
        )

        # cabin
        _draw_prism(
            canvas,
            cam_pos,
            cam_rot,
            fx,
            fy,
            cx,
            cy,
            x - (length * 0.08) * math.sin(math.radians(yaw)),
            1.02,
            z - (length * 0.08) * math.cos(math.radians(yaw)),
            yaw,
            length * 0.54,
            width * 0.76,
            height * 0.48,
            _shade(body_color, 1.08),
        )

    # wheels (always draw to keep car identity clear even with mesh)
    wheel_l = length * 0.20
    wheel_w = width * 0.18
    wheel_h = 0.40
    yaw_r = math.radians(yaw)
    for sx in [-1, 1]:
        for sz in [-1, 1]:
            off_x = sx * (width * 0.42)
            off_z = sz * (length * 0.36)
            wx = x + off_x * math.cos(yaw_r) + off_z * math.sin(yaw_r)
            wz = z + off_x * math.sin(yaw_r) - off_z * math.cos(yaw_r)
            _draw_prism(
                canvas,
                cam_pos,
                cam_rot,
                fx,
                fy,
                cx,
                cy,
                wx,
                0.22,
                wz,
                yaw,
                wheel_l,
                wheel_w,
                wheel_h,
                (26, 26, 28),
            )
            hub = _project_point(np.array([wx, 0.25, wz], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
            if hub is not None:
                r = int(np.clip(22.0 / max(hub[2], 1.0), 2, 7))
                cv2.circle(canvas, (hub[0], hub[1]), r, (188, 192, 198), -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (hub[0], hub[1]), max(1, r - 2), (104, 108, 114), 1, lineType=cv2.LINE_AA)

    # windshield
    front = _box_vertices(x, 1.1, z, yaw, length * 0.30, width * 0.58, 0.22)
    fp = _project_many(front, cam_pos, cam_rot, fx, fy, cx, cy)
    if fp is not None:
        _draw_poly(canvas, [(fp[i][0], fp[i][1]) for i in [4, 5, 1, 0]], (198, 212, 226), border=(96, 110, 124))

    # headlights / taillights to strengthen car silhouette
    fwd_x = math.sin(yaw_r)
    fwd_z = math.cos(yaw_r)
    lat_x = math.cos(yaw_r)
    lat_z = math.sin(yaw_r)
    for side in [-1.0, 1.0]:
        fxw = x + fwd_x * (length * 0.48) + lat_x * side * (width * 0.28)
        fzw = z + fwd_z * (length * 0.48) + lat_z * side * (width * 0.28)
        rxw = x - fwd_x * (length * 0.48) + lat_x * side * (width * 0.28)
        rzw = z - fwd_z * (length * 0.48) + lat_z * side * (width * 0.28)
        ph = _project_point(np.array([fxw, 0.62, fzw], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
        pt = _project_point(np.array([rxw, 0.58, rzw], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
        if ph is not None:
            rr = int(np.clip(26.0 / max(ph[2], 1.0), 2, 6))
            cv2.circle(canvas, (ph[0], ph[1]), rr, (235, 242, 255), -1, lineType=cv2.LINE_AA)
        if pt is not None:
            rr = int(np.clip(24.0 / max(pt[2], 1.0), 2, 5))
            cv2.circle(canvas, (pt[0], pt[1]), rr, (70, 90, 228), -1, lineType=cv2.LINE_AA)


def _load_obj_mesh(obj_path: str):
    if not os.path.exists(obj_path):
        return None

    vertices = []
    faces = []

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = []
                for p in parts:
                    token = p.split("/")[0]
                    if token:
                        idxs.append(int(token) - 1)
                if len(idxs) >= 3:
                    for i in range(1, len(idxs) - 1):
                        faces.append((idxs[0], idxs[i], idxs[i + 1]))

    if not vertices or not faces:
        return None

    v = np.array(vertices, dtype=np.float32)
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    center = (v_min + v_max) * 0.5
    span = np.maximum(v_max - v_min, 1e-6)

    # normalize to roughly [-0.5, 0.5]
    v = (v - center) / max(float(span.max()), 1e-6)
    edges = set()
    for a, b, c in faces:
        edges.add(tuple(sorted((int(a), int(b)))))
        edges.add(tuple(sorted((int(b), int(c)))))
        edges.add(tuple(sorted((int(c), int(a)))))
    return {"vertices": v, "faces": faces, "edges": list(edges)}


def _load_mesh_any(mesh_path: str):
    if not os.path.exists(mesh_path):
        return None

    ext = os.path.splitext(mesh_path)[1].lower()
    if ext == ".obj":
        return _load_obj_mesh(mesh_path)

    # FBX and others: try trimesh loader
    if trimesh is None:
        return None
    try:
        loaded = trimesh.load(mesh_path, force="mesh")
    except Exception:
        return None

    if loaded is None:
        return None

    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            return None
        mesh = trimesh.util.concatenate(tuple(g for g in loaded.geometry.values()))
    else:
        mesh = loaded

    if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        return None
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None

    v = np.array(mesh.vertices, dtype=np.float32)
    f = np.array(mesh.faces, dtype=np.int32)
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    center = (v_min + v_max) * 0.5
    span = np.maximum(v_max - v_min, 1e-6)
    v = (v - center) / max(float(span.max()), 1e-6)

    faces = [(int(a), int(b), int(c)) for a, b, c in f.tolist()]
    edges = set()
    for a, b, c in faces:
        edges.add(tuple(sorted((int(a), int(b)))))
        edges.add(tuple(sorted((int(b), int(c)))))
        edges.add(tuple(sorted((int(c), int(a)))))
    return {"vertices": v, "faces": faces, "edges": list(edges)}


def _build_default_van_mesh():
    # Procedural fallback mesh that looks like a compact van.
    xs = np.linspace(-0.5, 0.5, 13)
    zs = np.linspace(-0.56, 0.56, 17)
    vertices = []
    idx_map = {}
    for iz, z in enumerate(zs):
        for ix, x in enumerate(xs):
            az = abs(float(z))
            ax = abs(float(x))
            # Smooth roof curve
            roof_curve = 0.12 * (1.0 - min(1.0, ax / 0.5) ** 1.8)
            # Front sloping hood
            front_drop = 0.22 * np.clip((z - 0.08) / 0.48, 0.0, 1.0)
            # Rear hatch truncation
            rear_round = 0.05 * np.clip((-z - 0.25) / 0.31, 0.0, 1.0)
            
            y_top = 0.65 + roof_curve - front_drop - rear_round
            # Taper sides for aerodynamic look
            side_taper = 1.0 - 0.12 * np.clip((y_top - 0.5) / 0.3, 0.0, 1.0)
            xw = x * side_taper
            yb = -0.06 - 0.02 * (1.0 - min(1.0, az / 0.56))
            yt = y_top
            base = len(vertices)
            vertices.append([xw, yb, z])
            vertices.append([xw, yt, z])
            idx_map[(iz, ix)] = (base, base + 1)

    faces = []
    for iz in range(len(zs) - 1):
        for ix in range(len(xs) - 1):
            b00, t00 = idx_map[(iz, ix)]
            b10, t10 = idx_map[(iz, ix + 1)]
            b01, t01 = idx_map[(iz + 1, ix)]
            b11, t11 = idx_map[(iz + 1, ix + 1)]
            # roof/body skin
            faces.append((t00, t10, t11))
            faces.append((t00, t11, t01))
            # underbody
            faces.append((b00, b11, b10))
            faces.append((b00, b01, b11))
            # side strips
            if ix == 0 or ix == len(xs) - 2:
                faces.append((b00, t11, t10))
                faces.append((b00, b01, t11))
                faces.append((b01, b11, t11))
                faces.append((b01, t00, b00))
            # front/rear closure
            if iz == 0 or iz == len(zs) - 2:
                faces.append((b00, t10, t00))
                faces.append((b00, b10, t10))
                faces.append((b01, t01, t11))
                faces.append((b01, t11, b11))

    v = np.array(vertices, dtype=np.float32)
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    center = (v_min + v_max) * 0.5
    span = np.maximum(v_max - v_min, 1e-6)
    v = (v - center) / max(float(span.max()), 1e-6)

    edges = set()
    for a, b, c in faces:
        edges.add(tuple(sorted((int(a), int(b)))))
        edges.add(tuple(sorted((int(b), int(c)))))
        edges.add(tuple(sorted((int(c), int(a)))))
    return {"vertices": v, "faces": faces, "edges": list(edges)}


def _get_mesh_model():
    if _MESH_CACHE["loaded"]:
        return _MESH_CACHE["model"]

    model = None
    for p in MESH_MODEL_CANDIDATES:
        model = _load_mesh_any(p)
        if model is not None:
            break

    if model is None:
        model = _build_default_van_mesh()
    _MESH_CACHE["loaded"] = True
    _MESH_CACHE["model"] = model
    return model


def _draw_mesh_vehicle_if_available(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    x: float,
    z: float,
    yaw: float,
    length: float,
    width: float,
    height: float,
    body_color: Tuple[int, int, int],
) -> bool:
    model = _get_mesh_model()
    if model is None:
        return False

    verts = model["vertices"]
    faces = model["faces"]
    edges = model.get("edges", [])

    # assume normalized mesh: x lateral, y up, z forward
    vx = verts[:, 0] * width * 1.4
    vy = verts[:, 1] * height * 2.0
    vz = verts[:, 2] * length * 1.9

    yaw_r = math.radians(yaw)
    c = math.cos(yaw_r)
    s = math.sin(yaw_r)

    wx = x + vx * c + vz * s
    wz = z + vx * s - vz * c
    wy = 0.55 + vy

    world = np.stack([wx, wy, wz], axis=1)

    proj = []
    for p in world:
        pp = _project_point(p, cam_pos, cam_rot, fx, fy, cx, cy)
        if pp is None:
            proj.append(None)
        else:
            proj.append(pp)

    light_dir = _normalize(np.array([0.32, 0.84, 0.44], dtype=np.float32))
    tri_items = []
    for a, b, cidx in faces:
        pa = world[a]
        pb = world[b]
        pc = world[cidx]
        p2a = proj[a]
        p2b = proj[b]
        p2c = proj[cidx]
        if p2a is None or p2b is None or p2c is None:
            continue

        n = np.cross(pb - pa, pc - pa)
        ln = np.linalg.norm(n)
        if ln < 1e-7:
            continue
        n = n / ln
        tri_center = (pa + pb + pc) / 3.0
        view_dir = _normalize(cam_pos - tri_center)
        ndotl = float(np.clip(np.dot(n, light_dir), 0.0, 1.0))
        reflect = 2.0 * ndotl * n - light_dir
        spec = float(np.power(np.clip(np.dot(_normalize(reflect), view_dir), 0.0, 1.0), 18.0))
        shade = float(np.clip(0.38 + 0.62 * ndotl + 0.28 * spec, 0.35, 1.22))
        col = _shade(body_color, shade)
        depth = (p2a[2] + p2b[2] + p2c[2]) / 3.0
        tri_items.append((depth, [(p2a[0], p2a[1]), (p2b[0], p2b[1]), (p2c[0], p2c[1])], col))

    if not tri_items:
        return False

    tri_items.sort(key=lambda x: x[0], reverse=True)
    for _, pts, col in tri_items:
        _draw_poly(canvas, pts, col, border=(26, 26, 30))

    if MESH_WIREFRAME and edges:
        for a, b in edges:
            p1 = proj[a]
            p2 = proj[b]
            if p1 is None or p2 is None:
                continue
            if p1[2] < 0.25 or p2[2] < 0.25:
                continue
            cv2.line(
                canvas,
                (int(p1[0]), int(p1[1])),
                (int(p2[0]), int(p2[1])),
                (76, 76, 82),
                1,
                lineType=cv2.LINE_AA,
            )
    return True


def _draw_background(canvas: np.ndarray):
    h, w = canvas.shape[:2]
    for y in range(h):
        t = y / max(h - 1, 1)
        # Deep blue to lighter horizon sky
        top = np.array([45, 25, 15], dtype=np.float32)  # BGR
        bot = np.array([215, 185, 145], dtype=np.float32)
        c = (top * (1.0 - t) + bot * t).astype(np.uint8)
        canvas[y, :, :] = c
    # Distant mountains or city silhouette
    cv2.rectangle(canvas, (0, int(h * 0.44)), (w, int(h * 0.56)), (45, 48, 52), -1)


def _draw_road(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
):
    _draw_background(canvas)

    def proj(p):
        return _project_point(np.array(p, dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)

    # asphalt
    road = [(-8.5, 0.0, -2.0), (8.5, 0.0, -2.0), (13.0, 0.0, 94.0), (-13.0, 0.0, 94.0)]
    rp = [proj(p) for p in road]
    if all(p is not None for p in rp):
        _draw_poly(canvas, [(p[0], p[1]) for p in rp], (66, 68, 76), border=(88, 90, 98))

    # side walls (highway tunnel-like feeling)
    left_wall = [(-12.8, 0.0, -2.0), (-11.2, 0.0, -2.0), (-11.2, 3.6, 94.0), (-12.8, 3.9, 94.0)]
    right_wall = [(11.2, 0.0, -2.0), (12.8, 0.0, -2.0), (12.8, 3.9, 94.0), (11.2, 3.6, 94.0)]
    for wall, col in [(left_wall, (170, 176, 186)), (right_wall, (172, 178, 188))]:
        wp = [proj(p) for p in wall]
        if all(p is not None for p in wp):
            _draw_poly(canvas, [(p[0], p[1]) for p in wp], col, border=(120, 124, 132))

    # wall panel seams
    for z in np.arange(4.0, 92.0, 5.2):
        for sx in [-12.0, 12.0]:
            p1 = proj((sx, 0.4, z))
            p2 = proj((sx, 3.4, z))
            if p1 is not None and p2 is not None:
                cv2.line(canvas, (p1[0], p1[1]), (p2[0], p2[1]), (128, 132, 140), 1, lineType=cv2.LINE_AA)

    # asphalt texture strips (pseudo AO / grain)
    for k in range(35):
        z0 = 0.5 + k * 2.8
        z1 = z0 + 1.2
        p1 = proj((-8.8, 0.01, z0))
        p2 = proj((8.8, 0.01, z0))
        p3 = proj((8.8, 0.01, z1))
        p4 = proj((-8.8, 0.01, z1))
        if all(p is not None for p in [p1, p2, p3, p4]):
            shade = 58 + (k % 3) * 2
            _draw_poly(
                canvas,
                [(p1[0], p1[1]), (p2[0], p2[1]), (p3[0], p3[1]), (p4[0], p4[1])],
                (shade, shade + 1, shade + 3),
                border=(shade-5, shade-4, shade-2),
            )

    # lane markers
    for lane_x in [-5.8, -2.9, 0.0, 2.9, 5.8]:
        z = 1.5
        while z < 92.0:
            p1 = proj((lane_x, 0.03, z))
            p2 = proj((lane_x, 0.03, min(92.0, z + 2.8)))
            if p1 is not None and p2 is not None:
                cv2.line(canvas, (p1[0], p1[1]), (p2[0], p2[1]), (242, 242, 248), 2, lineType=cv2.LINE_AA)
            z += 4.8

    # 가로등 (Streetlights)
    for z in np.arange(10.0, 90.0, 18.0):
        for sx in [-10.8, 10.8]:
            # pole
            p_base = proj((sx, 0.0, z))
            p_top = proj((sx, 6.5, z))
            p_end = proj((sx * 0.75, 6.7, z))
            if p_base and p_top and p_end:
                cv2.line(canvas, (p_base[0], p_base[1]), (p_top[0], p_top[1]), (140, 145, 150), 4, cv2.LINE_AA)
                cv2.line(canvas, (p_top[0], p_top[1]), (p_end[0], p_end[1]), (145, 150, 155), 3, cv2.LINE_AA)
                # light source
                cv2.circle(canvas, (p_end[0], p_end[1]), 5, (220, 255, 255), -1, cv2.LINE_AA)

    # intersection crosswalk
    base_z = 32.0
    for i in range(10):
        z0 = base_z + i * 1.15
        p1 = proj((-8.5, 0.03, z0))
        p2 = proj((8.5, 0.03, z0))
        p3 = proj((8.5, 0.03, z0 + 0.65))
        p4 = proj((-8.5, 0.03, z0 + 0.65))
        if all(p is not None for p in [p1, p2, p3, p4]):
            _draw_poly(canvas, [(p1[0], p1[1]), (p2[0], p2[1]), (p3[0], p3[1]), (p4[0], p4[1])], (238, 240, 245), border=(220, 222, 228))


def _draw_top_vehicle_outline(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    x: float,
    z: float,
    yaw_deg: float,
    length: float,
    width: float,
    color: Tuple[int, int, int],
):
    fp = _vehicle_footprint(x, z, yaw_deg, length, width)
    proj = []
    for px, pz in fp:
        p = _project_point(np.array([float(px), 0.10, float(pz)], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
        if p is None:
            return
        proj.append((int(p[0]), int(p[1])))
    arr = np.array(proj, dtype=np.int32)
    fill = _shade(color, 0.82)
    cv2.fillConvexPoly(canvas, arr, fill, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [arr], True, (20, 20, 24), 3, lineType=cv2.LINE_AA)


def _vehicle_footprint(x: float, z: float, yaw_deg: float, length: float, width: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)
    hl, hw = length * 0.5, width * 0.5
    pts = np.array(
        [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]],
        dtype=np.float32,
    )
    out = []
    for pz, px in pts:  # local forward=z, lateral=x
        wx = x + px * c + pz * s
        wz = z + px * s - pz * c
        out.append([wx, wz])
    return np.array(out, dtype=np.float32)


def _sat_overlap(poly1: np.ndarray, poly2: np.ndarray) -> bool:
    def axes(poly):
        out = []
        for i in range(len(poly)):
            p1 = poly[i]
            p2 = poly[(i + 1) % len(poly)]
            e = p2 - p1
            n = np.array([-e[1], e[0]], dtype=np.float32)
            ln = np.linalg.norm(n)
            if ln > 1e-8:
                out.append(n / ln)
        return out

    for axis in axes(poly1) + axes(poly2):
        p1 = poly1 @ axis
        p2 = poly2 @ axis
        if p1.max() < p2.min() or p2.max() < p1.min():
            return False
    return True


def _velocity_series(x: List[float], z: List[float], fps: float) -> Tuple[List[float], List[float], List[float]]:
    vx = [0.0] * len(x)
    vz = [0.0] * len(z)
    spd = [0.0] * len(x)
    if len(x) < 2:
        return vx, vz, spd
    for i in range(1, len(x)):
        dx = (x[i] - x[i - 1]) * fps
        dz = (z[i] - z[i - 1]) * fps
        vx[i] = dx
        vz[i] = dz
        spd[i] = float(math.hypot(dx, dz))
    return vx, vz, spd


def create_3d_simulation(
    output_path: str,
    tracker=None,
    accident_car_track_id: Optional[int] = None,
    frame_w: int = 1280,
    frame_h: int = 720,
    fps: float = 30.0,
    total_frames: int = 150,
    best_event: Optional[dict] = None,
    collision_frame_idx: Optional[int] = None,
):
    out_w, out_h = 1920, 1080
    render_scale = 1.5
    render_w, render_h = int(out_w * render_scale), int(out_h * render_scale)
    fps = max(1.0, float(fps))
    total_frames = max(1, int(total_frames))

    writer = _make_video_writer(output_path, fps, out_w, out_h)

    # ego path (forward progression, later tuned by relative closing speed)
    ego_x = [0.0] * total_frames
    ego_z = [6.8 + 0.20 * i for i in range(total_frames)]
    ego_yaw = [0.0] * total_frames

    rel_frames: List[int] = []
    rel_x: List[float] = []
    rel_z: List[float] = []
    acc_sizes: List[Tuple[float, float, float]] = []
    acc_size_frames: List[int] = []

    if tracker is not None and accident_car_track_id is not None and accident_car_track_id in tracker.tracks:
        tr = tracker.tracks[accident_car_track_id]
        rel_frames = [int(f) for f in tr.frame_indices]
        for i, c in enumerate(tr.center_history):
            rx, rz = _bbox_to_relative_world((float(c[0]), float(c[1])), frame_w, frame_h)
            rel_x.append(rx)
            rel_z.append(rz)

            b = tr.bbox_history[i]
            bw = max(1.0, float(b[2] - b[0]))
            bh = max(1.0, float(b[3] - b[1]))
            length = float(np.clip(4.2 + (bh / max(frame_h, 1)) * 2.2, 4.2, 5.6))
            width = float(np.clip(1.75 + (bw / max(frame_w, 1)) * 1.5, 1.8, 2.35))
            height = float(np.clip(1.5 + (bh / max(frame_h, 1)) * 0.8, 1.5, 2.1))
            acc_sizes.append((length, width, height))

        rel_x = _moving_average(rel_x, k=5)
        rel_z = _moving_average(rel_z, k=5)
        acc_size_frames = rel_frames[: len(acc_sizes)]

    if not rel_frames:
        rel_frames = list(range(total_frames))
        rel_x = [2.2 - 0.015 * i for i in range(total_frames)]
        rel_z = [20.0 - 0.07 * i for i in range(total_frames)]
        acc_sizes = [(4.9, 2.0, 1.7)] * total_frames
        acc_size_frames = rel_frames[:]
    elif not acc_size_frames:
        # fallback safety if tracker path exists but size timeline wasn't populated
        acc_size_frames = rel_frames[: len(acc_sizes)]

    # align collision position to estimated collision frame from analysis
    if collision_frame_idx is not None:
        impact_idx = int(np.clip(collision_frame_idx, 0, total_frames - 1))
    elif best_event and "frame_idx" in best_event:
        impact_idx = int(np.clip(best_event["frame_idx"], 0, total_frames - 1))
    else:
        impact_idx = total_frames // 2
    # Hybrid path: keep observed motion pattern from video, but denoise with
    # scenario trajectory so humans perceive it as natural.
    raw_vals = list(zip(rel_x, rel_z))
    obs_x = []
    obs_z = []
    for f in range(total_frames):
        p = _interp_at_frame(rel_frames, raw_vals, f)
        if p is None:
            p = (rel_x[-1], rel_z[-1])
        obs_x.append(float(p[0]))
        obs_z.append(float(p[1]))
    obs_x = _moving_average(obs_x, k=9)
    obs_z = _moving_average(obs_z, k=9)

    raw_impact = _interp_at_frame(list(range(total_frames)), list(zip(obs_x, obs_z)), impact_idx)
    raw_pre = _interp_at_frame(list(range(total_frames)), list(zip(obs_x, obs_z)), max(0, impact_idx - 14))
    side_mode = False
    side_sign = 1.0
    if raw_impact is not None and raw_pre is not None:
        dx_i = raw_impact[0] - raw_pre[0]
        dz_i = raw_impact[1] - raw_pre[1]
        side_mode = abs(dx_i) > (abs(dz_i) * 0.75 + 0.30)
        if abs(raw_pre[0]) > 0.12:
            side_sign = 1.0 if raw_pre[0] >= 0 else -1.0
        elif abs(dx_i) > 0.05:
            side_sign = 1.0 if dx_i >= 0 else -1.0
    elif raw_impact is not None and abs(raw_impact[0]) > 0.2:
        side_sign = 1.0 if raw_impact[0] >= 0 else -1.0

    style_x, style_z = _build_human_friendly_scenario_path(
        total_frames=total_frames,
        impact_idx=impact_idx,
        side_mode=side_mode,
        side_sign=side_sign,
        obs_x=obs_x,
        obs_z=obs_z,
    )
    rel_x = []
    rel_z = []
    for f in range(total_frames):
        # Strongly follow observed path before/around impact, relax after impact.
        d = abs(f - impact_idx)
        if d <= 12:
            w_obs = 0.84
        elif f < impact_idx:
            w_obs = 0.78
        else:
            w_obs = 0.58
        if side_mode:
            # Keep lateral crossing pattern for side collisions.
            wx = min(0.93, w_obs + 0.08)
            wz = max(0.50, w_obs - 0.06)
        else:
            wx = w_obs
            wz = w_obs
        rel_x.append(float(wx * obs_x[f] + (1.0 - wx) * style_x[f]))
        rel_z.append(float(wz * obs_z[f] + (1.0 - wz) * style_z[f]))

    rel_x = _moving_average(rel_x, k=7)
    rel_z = _moving_average(rel_z, k=7)
    rel_frames = list(range(total_frames))

    rel_impact = _interp_at_frame(rel_frames, list(zip(rel_x, rel_z)), impact_idx)
    if rel_impact is not None:
        # Keep impact anchor tied to observation; avoid collapsing to pure frontal contact.
        if side_mode:
            desired_x = 1.15 * side_sign
            desired_z = 5.0
        else:
            desired_x = 0.25 * side_sign
            desired_z = 5.0
        if raw_impact is not None:
            desired_x = float(0.7 * desired_x + 0.3 * np.clip(raw_impact[0], -2.4, 2.4))
            desired_z = float(0.7 * desired_z + 0.3 * np.clip(raw_impact[1], 4.2, 7.0))
        desired_rel = (desired_x, desired_z)
        dx = desired_rel[0] - rel_impact[0]
        dz = desired_rel[1] - rel_impact[1]
        align_gain = 0.32
        rel_x = [x + dx * align_gain for x in rel_x]
        rel_z = [z + dz * align_gain for z in rel_z]

    # ego speed profile is adapted from relative depth change near impact
    rel_speed = [0.0] * total_frames
    for f in range(1, total_frames):
        p_prev = _interp_at_frame(rel_frames, list(zip(rel_x, rel_z)), f - 1)
        p_curr = _interp_at_frame(rel_frames, list(zip(rel_x, rel_z)), f)
        if p_prev is None or p_curr is None:
            continue
        rel_speed[f] = (p_prev[1] - p_curr[1]) * fps

    rel_speed = _moving_average(rel_speed, k=15)
    ego_speed = [max(0.09, 0.185 + 0.0018 * rs) for rs in rel_speed]
    ego_speed = [float(np.clip(v, 0.14, 0.28)) for v in ego_speed]
    ego_z = [ego_z[0]]
    for f in range(1, total_frames):
        ego_z.append(ego_z[-1] + ego_speed[f])

    # rebuild global accident path with updated ego trajectory
    acc_x = []
    acc_z = []
    for f in range(total_frames):
        p = _interp_at_frame(rel_frames, list(zip(rel_x, rel_z)), f)
        if p is None:
            rx, rz = (2.0, 17.0)
        else:
            rx, rz = p
        acc_x.append(ego_x[f] + rx)
        acc_z.append(ego_z[f] + rz)
    acc_x = _moving_average(acc_x, k=5)
    acc_z = _moving_average(acc_z, k=5)

    acc_yaw: List[float] = []
    for f in range(total_frames):
        if f == 0:
            acc_yaw.append(0.0)
        else:
            acc_yaw.append(_heading_deg_from_points((acc_x[f - 1], acc_z[f - 1]), (acc_x[f], acc_z[f]), fallback=0.0))
    acc_yaw = _moving_average(acc_yaw, k=7)

    collision_started = False
    collision_start_idx = None
    mesh_enabled = _get_mesh_model() is not None

    # detect first true overlap frame (geometry-based)
    for f in range(total_frames):
        size = _interp_at_frame(acc_size_frames, acc_sizes, f)
        al, aw, _ = size if size is not None else (4.9, 2.0, 1.7)
        ego_poly = _vehicle_footprint(ego_x[f], ego_z[f], ego_yaw[f], 4.9, 2.0)
        acc_poly = _vehicle_footprint(acc_x[f], acc_z[f], acc_yaw[f], al, aw)
        if _sat_overlap(ego_poly, acc_poly):
            collision_started = True
            collision_start_idx = f
            break

    # If overlap detection misses due to mapping noise, use estimated impact frame.
    if collision_start_idx is None:
        collision_start_idx = impact_idx
        collision_started = True

    ego_vx, ego_vz, _ = _velocity_series(ego_x, ego_z, fps)
    acc_vx, acc_vz, _ = _velocity_series(acc_x, acc_z, fps)

    imp_i = int(np.clip(collision_start_idx, 1, total_frames - 1))
    rel_vx = acc_vx[imp_i] - ego_vx[imp_i]
    rel_vz = acc_vz[imp_i] - ego_vz[imp_i]
    rel_speed = float(math.hypot(rel_vx, rel_vz))

    sep_x = acc_x[imp_i] - ego_x[imp_i]
    sep_z = acc_z[imp_i] - ego_z[imp_i]
    sep_norm = math.hypot(sep_x, sep_z) + 1e-6
    sep_x /= sep_norm
    sep_z /= sep_norm

    # post-impact response with damped impulse integration
    # This yields smoother, more physically plausible crash motion.
    ego_m = 1700.0
    acc_m = 1450.0
    restitution = 0.12
    tangential_friction = 0.22

    nx, nz = sep_x, sep_z
    tx, tz = -nz, nx
    vrel_n = rel_vx * nx + rel_vz * nz
    vrel_t = rel_vx * tx + rel_vz * tz

    jn = max(0.0, -(1.0 + restitution) * vrel_n / (1.0 / ego_m + 1.0 / acc_m))
    jt = -tangential_friction * vrel_t / (1.0 / ego_m + 1.0 / acc_m)
    jt_limit = 0.45 * jn
    jt = float(np.clip(jt, -jt_limit, jt_limit))

    ego_imp_vx = -(jn * nx + jt * tx) / ego_m
    ego_imp_vz = -(jn * nz + jt * tz) / ego_m
    acc_imp_vx = (jn * nx + jt * tx) / acc_m
    acc_imp_vz = (jn * nz + jt * tz) / acc_m

    spin_scale = float(np.clip(rel_speed * 0.18, 3.0, 11.0))
    yaw_sign = 1.0 if sep_x >= 0 else -1.0
    ego_spin = -yaw_sign * spin_scale * 0.45
    acc_spin = yaw_sign * spin_scale

    for f in range(imp_i, total_frames):
        dt = 1.0 / max(1.0, fps)
        t = (f - imp_i) / max(1.0, fps * 1.35)
        damping = math.exp(-2.2 * t)

        ego_x[f] += ego_imp_vx * damping * dt * (f - imp_i + 1)
        ego_z[f] += ego_imp_vz * damping * dt * (f - imp_i + 1)
        acc_x[f] += acc_imp_vx * damping * dt * (f - imp_i + 1)
        acc_z[f] += acc_imp_vz * damping * dt * (f - imp_i + 1)

        ego_yaw[f] += ego_spin * damping * dt * (f - imp_i + 1)
        acc_yaw[f] += acc_spin * damping * dt * (f - imp_i + 1)

    sim_view = os.environ.get("SIM_VIEW", DEFAULT_SIM_VIEW).strip().lower()
    center0_x = (ego_x[0] + acc_x[0]) * 0.5
    center0_z = (ego_z[0] + acc_z[0]) * 0.5
    if sim_view == "top":
        cam_pos_state = np.array([center0_x, 24.0, center0_z], dtype=np.float32)
        cam_target_state = np.array([center0_x, 0.0, center0_z], dtype=np.float32)
    else:
        yaw0 = math.radians(ego_yaw[0] if ego_yaw else 0.0)
        fx0, fz0 = math.sin(yaw0), math.cos(yaw0)
        cam_pos_state = np.array([ego_x[0] - fx0 * 8.5, 4.8, ego_z[0] - fz0 * 10.0], dtype=np.float32)
        cam_target_state = np.array([ego_x[0] + fx0 * 18.0, 1.2, ego_z[0] + fz0 * 20.0], dtype=np.float32)
    prev_out = None
    skid_points_ego: List[Tuple[float, float]] = []
    skid_points_acc: List[Tuple[float, float]] = []

    ps = ParticleSystem()
    shake_intensity = 0.0

    for f in range(total_frames):
        canvas = np.zeros((render_h, render_w, 3), dtype=np.uint8)

        # 충돌 발생 시 효과 트리거
        is_colliding = collision_started and collision_start_idx is not None and f >= collision_start_idx
        if collision_started and collision_start_idx is not None and f == collision_start_idx:
            # 파티클 방출 (Emitting particles)
            impact_pos = np.array([(ego_x[f] + acc_x[f]) * 0.5, 0.6, (ego_z[f] + acc_z[f]) * 0.5], dtype=np.float32)
            ps.emit(impact_pos, np.array([rel_vx * 0.2, 5.0, rel_vz * 0.2], dtype=np.float32), 30, "spark")
            ps.emit(impact_pos, np.array([rel_vx * 0.1, 3.0, rel_vz * 0.1], dtype=np.float32), 40, "glass")
            shake_intensity = float(np.clip(rel_speed * 0.05, 0.2, 0.8))

        center_x = (ego_x[f] + acc_x[f]) * 0.5
        center_z = (ego_z[f] + acc_z[f]) * 0.5
        if sim_view == "top":
            cam_pos_des = np.array([center_x, 24.0, center_z], dtype=np.float32)
            cam_target_des = np.array([center_x, 0.0, center_z], dtype=np.float32)
            # top-view tracking with mild smoothing
            cam_pos_state = cam_pos_state * 0.90 + cam_pos_des * 0.10
            cam_target_state = cam_target_state * 0.90 + cam_target_des * 0.10
        else:
            yaw_r = math.radians(ego_yaw[f] if f < len(ego_yaw) else 0.0)
            fwd_x, fwd_z = math.sin(yaw_r), math.cos(yaw_r)
            cam_pos_des = np.array([ego_x[f] - fwd_x * 8.2, 4.9, ego_z[f] - fwd_z * 10.6], dtype=np.float32)
            look_x = ego_x[f] + fwd_x * 19.0 + (acc_x[f] - ego_x[f]) * 0.18
            look_z = ego_z[f] + fwd_z * 22.0 + (acc_z[f] - ego_z[f]) * 0.18
            cam_target_des = np.array([look_x, 1.1, look_z], dtype=np.float32)
            cam_pos_state = cam_pos_state * 0.86 + cam_pos_des * 0.14
            cam_target_state = cam_target_state * 0.84 + cam_target_des * 0.16

        cam_pos = cam_pos_state
        cam_target = cam_target_state
        if sim_view == "top":
            # Use -Z as screen-up so road direction is intuitive in top view.
            cam_up = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            fx = fy = 1180.0 * render_scale
            cx, cy = render_w * 0.5, render_h * 0.5
        else:
            cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            fx = fy = 1080.0 * render_scale
            cx, cy = render_w * 0.5, render_h * 0.58

        # 카메라 흔들림 적용 (Apply camera shake)
        if shake_intensity > 0.01:
            cam_pos = cam_pos + np.random.normal(0, shake_intensity, 3)
            shake_intensity *= 0.92

        cam_rot = _look_at(cam_pos, cam_target, cam_up)

        _draw_road(canvas, cam_pos, cam_rot, fx, fy, cx, cy)

        size = _interp_at_frame(acc_size_frames, acc_sizes, f)
        if size is None:
            al, aw, ah = (4.9, 2.0, 1.7)
        else:
            al, aw, ah = size

        # draw accident car first then ego to keep ego foreground
        _draw_vehicle_high_quality(
            canvas,
            cam_pos,
            cam_rot,
            fx,
            fy,
            cx,
            cy,
            acc_x[f],
            acc_z[f],
            acc_yaw[f],
            al,
            aw,
            ah,
            (210, 214, 222),
        )
        if sim_view == "top":
            _draw_top_vehicle_outline(canvas, cam_pos, cam_rot, fx, fy, cx, cy, acc_x[f], acc_z[f], acc_yaw[f], al, aw, (190, 194, 202))
        _draw_vehicle_high_quality(
            canvas,
            cam_pos,
            cam_rot,
            fx,
            fy,
            cx,
            cy,
            ego_x[f],
            ego_z[f],
            ego_yaw[f],
            4.9,
            2.0,
            1.68,
            (236, 240, 246),
        )
        if sim_view == "top":
            _draw_top_vehicle_outline(canvas, cam_pos, cam_rot, fx, fy, cx, cy, ego_x[f], ego_z[f], ego_yaw[f], 4.9, 2.0, (230, 235, 242))

        # 파티클 업데이트 및 그리기
        ps.update(1.0 / fps)
        ps.draw(canvas, cam_pos, cam_rot, fx, fy, cx, cy)

        if collision_started and collision_start_idx is not None and f >= collision_start_idx:
            skid_points_ego.append((ego_x[f], ego_z[f]))
            skid_points_acc.append((acc_x[f], acc_z[f]))

        # subtle skid marks only (no exaggerated effects)
        if len(skid_points_ego) > 1:
            for i in range(1, len(skid_points_ego)):
                e1 = _project_point(np.array([skid_points_ego[i - 1][0], 0.03, skid_points_ego[i - 1][1]], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
                e2 = _project_point(np.array([skid_points_ego[i][0], 0.03, skid_points_ego[i][1]], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
                a1 = _project_point(np.array([skid_points_acc[i - 1][0], 0.03, skid_points_acc[i - 1][1]], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
                a2 = _project_point(np.array([skid_points_acc[i][0], 0.03, skid_points_acc[i][1]], dtype=np.float32), cam_pos, cam_rot, fx, fy, cx, cy)
                if e1 is not None and e2 is not None:
                    cv2.line(canvas, (e1[0], e1[1]), (e2[0], e2[1]), (44, 44, 48), 1, lineType=cv2.LINE_AA)
                if a1 is not None and a2 is not None:
                    cv2.line(canvas, (a1[0], a1[1]), (a2[0], a2[1]), (48, 48, 52), 1, lineType=cv2.LINE_AA)

        title = "3D 사고 상황 재구성 (추격 뷰)" if sim_view != "top" else "3D 사고 상황 재구성 (탑 뷰)"
        cv2.putText(canvas, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 30, 36), 3, cv2.LINE_AA)
        cv2.putText(canvas, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (244, 247, 252), 1, cv2.LINE_AA)
        cv2.putText(canvas, "연회색: 블랙박스 차량   회색: 사고 차량", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (241, 243, 248), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"차량 메쉬: {'사용 중' if mesh_enabled else '미사용'}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (120, 255, 210) if mesh_enabled else (90, 170, 255),
            2,
            cv2.LINE_AA,
        )

        out_frame = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
        out_frame = _apply_post_fx(out_frame, prev_out, collision_started and collision_start_idx is not None and f >= collision_start_idx)
        writer.write(out_frame)
        prev_out = out_frame.copy()

    writer.release()
    return output_path


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "outputs", "videos")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "simulation_3d.mp4")
    create_3d_simulation(out_path)
