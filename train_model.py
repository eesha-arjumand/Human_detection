from ultralytics import YOLO

def main():
    # Load model (you can use yolov8n.pt or yolov8s.pt)
    model = YOLO("yolov8n.pt")

    # Train the model
    model.train(
        data="data.yaml",
        epochs=10,
        imgsz=416,
        batch=8,
        device=0,  # use 0 for GPU, 'cpu' for CPU
        name="train4"
    )

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()  # <- THIS FIXES multiprocessing on Windows
    main()
