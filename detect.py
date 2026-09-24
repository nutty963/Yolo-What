from ultralytics import YOLO

model = YOLO(r'C:\Users\User\Downloads\Yolo\runs\detect\train\weights\best.pt')

results =  model(r"C:\Users\User\Downloads\Yolo\cockroch.jpg")
results[0].show()