from ultralytics import YOLO

# 1. Load your model
model = YOLO('runs/train_streetview/yolov10x_640_streetview_v3/weights/best.pt')

# 2. Run validation (verbose=True ensures full table generation)
metrics = model.val(data='path/to/data.yaml', split='test', verbose=True)

# 3. Write results to a text file
with open("accuracy_results.txt", "w") as f:
    f.write("YOLOv10x Accuracy Testing Results\n")
    f.write("-" * 30 + "\n")
    f.write(f"mAP50: {metrics.box.map50:.4f}\n")
    f.write(f"mAP50-95: {metrics.box.map:.4f}\n")
    f.write(f"Precision: {metrics.box.mp:.4f}\n")
    f.write(f"Recall: {metrics.box.mr:.4f}\n")