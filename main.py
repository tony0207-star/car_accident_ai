import os
import math
import cv2
from ultralytics import YOLO

# 입력 / 출력 경로
video_path = "data/raw_videos/bb_1_130330_vehicle_143_128.mp4"
output_path = "outputs/videos/risk_distance_bb_1_130330_vehicle_143_128.mp4"

# 위험 거리 기준 (픽셀)
danger_distance_px = 200

# 입력 파일 확인
if not os.path.exists(video_path):
    print(f"영상 파일이 없습니다: {video_path}")
    exit()

# 출력 폴더 생성
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# 모델 로드
model = YOLO("yolov8n.pt")

# 영상 열기
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("영상을 열 수 없습니다.")
    exit()

# 영상 정보
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0:
    fps = 30

# 저장 객체
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_count = 0
target_classes = ["car", "truck", "bus", "motorcycle"]

# track_id별 중심점 저장
track_history = {}

# 위험 프레임 저장
danger_frames = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # tracking
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    annotated_frame = frame.copy()

    # 현재 프레임 차량 정보 저장
    current_objects = []

    for result in results:
        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            class_name = model.names[cls_id]

            if class_name not in target_classes:
                continue

            if box.id is None:
                continue

            track_id = int(box.id[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # 중심점
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # 히스토리 저장
            if track_id not in track_history:
                track_history[track_id] = []

            track_history[track_id].append((cx, cy))

            # 최근 30개만 유지
            if len(track_history[track_id]) > 30:
                track_history[track_id] = track_history[track_id][-30:]

            # 현재 프레임 객체 저장
            current_objects.append({
                "track_id": track_id,
                "class_name": class_name,
                "conf": conf,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy)
            })

            # 기본 박스
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 중심점
            cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)

            # 라벨
            label = f"{class_name} ID:{track_id} {conf:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # 궤적
            points = track_history[track_id]
            for i in range(1, len(points)):
                cv2.line(annotated_frame, points[i - 1], points[i], (255, 0, 0), 2)

    # 차량 간 거리 계산
    frame_has_danger = False

    for i in range(len(current_objects)):
        for j in range(i + 1, len(current_objects)):
            obj1 = current_objects[i]
            obj2 = current_objects[j]

            id1 = obj1["track_id"]
            id2 = obj2["track_id"]

            cx1, cy1 = obj1["center"]
            cx2, cy2 = obj2["center"]

            distance = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
            distance_int = int(distance)

            # 중심점 연결선 기본값
            line_color = (255, 255, 0)
            line_thickness = 1

            # 위험 거리 이하일 때
            if distance <= danger_distance_px:
                line_color = (0, 0, 255)
                line_thickness = 3
                frame_has_danger = True

                x1a, y1a, x2a, y2a = obj1["bbox"]
                x1b, y1b, x2b, y2b = obj2["bbox"]

                cv2.rectangle(annotated_frame, (x1a, y1a), (x2a, y2a), (0, 0, 255), 3)
                cv2.rectangle(annotated_frame, (x1b, y1b), (x2b, y2b), (0, 0, 255), 3)

                cv2.putText(
                    annotated_frame,
                    f"DANGER: ID {id1} <-> ID {id2}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3
                )

            cv2.line(annotated_frame, (cx1, cy1), (cx2, cy2), line_color, line_thickness)

            # 거리 텍스트
            mid_x = (cx1 + cx2) // 2
            mid_y = (cy1 + cy2) // 2

            cv2.putText(
                annotated_frame,
                f"{distance_int}px",
                (mid_x, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                line_color,
                2
            )

    if frame_has_danger:
        danger_frames.append(frame_count)

    # 프레임 번호 표시
    cv2.putText(
        annotated_frame,
        f"Frame: {frame_count}",
        (30, height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("Risk Distance Analysis", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

danger_frames = sorted(list(set(danger_frames)))

print("객체 추적 + 궤적 + 거리 위험 분석 완료")
print(f"총 프레임 수: {frame_count}")
print(f"저장된 결과 영상: {output_path}")
print(f"추적된 객체 수: {len(track_history)}")
print(f"위험 프레임 수: {len(danger_frames)}")
print(f"위험 프레임 목록: {danger_frames}")