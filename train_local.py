
from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="models/arena_expansion/yolo_dataset/data.yaml",
        epochs=1,
        imgsz=640,
        batch=4,
        workers=0,
        device="cpu",
        project="runs",
        name="clash_royale_local"
    )

if __name__ == "__main__":
    main()
