# 🚗 사고 차량 탐지 모델 튜닝가이드 (YOLO Fine-Tuning)

이 가이드는 기본 YOLOv8 모델(`yolov8n.pt` 등)의 성능을 향상시키기 위해, **사용자의 직접 라벨링한 블랙박스 영상 데이터를 활용하여 맞춤형 모델을 학습(Fine-Tuning)하는 방법**을 설명합니다.

---

## 📌 1단계: 학습용 데이터 수집 및 라벨링 (Roboflow 등 활용)

YOLO 모델이 '사고차량'이나 '블랙박스 환경'에 더 잘 적응하려면, 다양한 블랙박스 영상에서 직접 바운딩 박스를 그려주는 작업(라벨링)이 필수적입니다.

### 🛠 추천 도구: [Roboflow (무료)](https://roboflow.com/)

1. **가입 후 새 프로젝트 생성:**
   - 프로젝트 유형: `Object Detection` (객체 탐지)
2. **사고 영상 이미지 업로드:**
   - 수집한 블랙박스 MP4 영상이나 프레임 이미지를 프로젝트에 업로드합니다.
3. **라벨 그리기 (Bounding Box):**
   - 이미지 속 차량(Car), 버스(Bus), 트럭(Truck), 오토바이(Motorcycle)에 박스를 치고 클래스 명을 지정해 줍니다.
4. **데이터셋 추출(Export):**
   - 모든 라벨링이 끝나면 **"YOLOv8"** 포맷으로 Dataset을 추출(Export)하여 다운로드합니다. 다운로드한 폴더 안에는 `data.yaml` 파일과 `train`, `valid` 폴더들이 포함되어 있습니다.

---

## 📌 2단계: 데이터셋 준비

다운로드한 데이터셋 압축 파일을 해제하고, 현재 프로젝트 폴더 안(예: `car_accident_ai/datasets/`)에 배치합니다.

폴더 구조 예시:
```
car_accident_ai/
├── datasets/
│   └── my_custom_dataset/
│       ├── train/
│       ├── valid/
│       └── data.yaml    <-- 이 파일의 위치가 매우 중요합니다!!!
├── app.py
└── train_custom_model.py
```

> **주의!** `data.yaml` 파일을 텍스트 에디터로 열어서 `train:` 과 `val:` 경로가 내 컴퓨터의 실제 경로 내지 상대 경로로 올바르게 지정되어 있는지 확인하세요.

---

## 📌 3단계: 맞춤형 모델 학습 시작 (학습 스크립트 런칭)

제공해드린 `train_custom_model.py` 스크립트를 사용하여 손쉽게 학습을 시작할 수 있습니다.

### 사용법
터미널(또는 명령 프롬프트)을 열고 아래 명령어를 칩니다.

```bash
python train_custom_model.py --data datasets/my_custom_dataset/data.yaml --epochs 50 --batch 16
```

- `--data` : 앞서 다운로드한 `data.yaml` 파일의 절대적/상대적 경로
- `--epochs` : 전체 데이터셋을 반복 학습할 횟수 (보통 50 ~ 100 권장)
- `--batch` : 한 번에 학습할 이미지 장 수 (메모리가 부족하면 `8` 로 낮추세요)
- `--model` : 초기 모델 (기본값: `yolov8n.pt`)

### 🏆 학습 결과
학습이 진행됨에 따라 터미널에 중간 성능(mAP)이 표시됩니다. 학습이 완전히 끝나면 생성된 가장 뛰어난 모델 파일이 아래 위치에 저장됩니다:

`runs/detect/car_accident_custom/weights/best.pt`

---

## 📌 4단계: 실전 앱에 내 맞춤형 모델 적용하기

학습된 `best.pt` 모델을 이용하여 분석을 진행하려면, 이 파일을 복사하거나 경로를 설정해주면 됩니다.
현재 `app.py` 등에서는 `analyze_video(..., model_path="yolov8n.pt")` 부분을 `model_path="runs/detect/car_accident_custom/weights/best.pt"` 로 바꾸어 주거나 변수를 연동하시면 나만의 튜닝된 사고 인식 AI가 작동하게 됩니다!
