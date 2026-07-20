from ultralytics import YOLO
import sys

# 1. Load your best model
model = YOLO('runs/train_streetview/yolov10x_640_streetview_v3/weights/best.pt')

# 2. Redirect terminal output to a file
with open('accuracy_results.txt', 'w') as f:
    sys.stdout = f  # This sends all "print" outputs to the file

    # 3. Run validation with 'verbose=True' to get the full table
    model.val(data='dataset_detection/data.yaml', split='test', imgsz=640, verbose=True)

    sys.stdout = sys.__stdout__  # Reset output back to your screen

print("Validation complete! Check 'accuracy_results.txt' for the table.")