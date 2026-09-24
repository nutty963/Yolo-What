from ultralytics import YOLO

# Load a pretrained YOLO26n model
model = YOLO(r"C:\Users\User\Downloads\Yolo\yolo11n.pt")

# Train the model on the COCO8 dataset for 100 epochs
train_results = model.train(
    data=r"C:\Users\User\Downloads\Yolo\datasets\data.yaml",  # Path to dataset configuration file
    epochs=100,  # Number of training epochs
    imgsz=640,  # Image size for training
    device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
    workers=0
)