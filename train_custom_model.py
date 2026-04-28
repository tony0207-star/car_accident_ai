from ultralytics import YOLO
import argparse
import os

def train_model(data_yaml, epochs=50, batch_size=16, imgsz=640, model_path="yolov8n.pt"):
    """
    맞춤형 데이터셋으로 YOLOv8 모델을 학습(Fine-tuning)합니다.
    """
    print(f"[{model_path}] 모델을 기반으로 학습을 시작합니다.")
    print(f"데이터셋: {data_yaml}, 에폭(Epochs): {epochs}, 배치 사이즈: {batch_size}")
    
    # 모델 로드 (사전 학습된 가중치 사용)
    model = YOLO(model_path)
    
    # 학습 시작
    results = model.train(
        data=data_yaml,        # 데이터셋 YAML 파일 경로 (예: dataset.yaml)
        epochs=epochs,         # 반복 학습 횟수
        imgsz=imgsz,           # 입력 이미지 크기
        batch=batch_size,      # 배치 사이즈
        name="car_accident_custom",  # 저장될 프로젝트 폴더 이름
        patience=20            # 20 에폭 동안 성능 향상이 없으면 조기 종료
    )
    
    print("\n학습이 완료되었습니다!")
    print(f"학습된 모델 가중치는 'runs/detect/car_accident_custom/weights/best.pt' 경로에 저장되었습니다.")
    print("이 모델을 app.py나 분석 스크립트에서 사용하려면 경로를 변경해 주세요.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 맞춤형 모델 학습 스크립트")
    parser.add_argument("--data", type=str, required=True, help="데이터셋 YAML 파일 경로 (예: data.yaml)")
    parser.add_argument("--epochs", type=int, default=50, help="학습 에폭 수 (기본값: 50)")
    parser.add_argument("--batch", type=int, default=16, help="배치 사이즈 (기본값: 16)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="초기 모델 가중치 (기본값: yolov8n.pt)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        print(f"에러: 데이터셋 설정 파일({args.data})을 찾을 수 없습니다!")
        print("README_TRAINING.md를 참고하여 데이터셋을 준비해 주세요.")
    else:
        train_model(
            data_yaml=args.data,
            epochs=args.epochs,
            batch_size=args.batch,
            model_path=args.model
        )
