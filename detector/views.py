from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse, FileResponse, HttpResponse
from django.conf import settings
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
from collections import Counter
from datetime import datetime
import requests
import json
import os
import csv
import math  # <--- Added for trigonometry

# --- Load Model and API Key ---

# Adjust paths as necessary based on your Django project structure
model_path = os.path.join(settings.BASE_DIR, "runs", "train_streetview", "yolov10x_640_streetview_v3", "weights", "best.pt")
model = YOLO(model_path)

# Get API key from settings.py 
API_KEY = settings.GOOGLE_API_KEY 

# --- Frontend Views ---

def homepage(request):
    """Renders the main homepage."""
    return render(request, "homepage.html")

def scanner(request):
    """Renders the streetview scanner page."""
    # Pass the API key to the template for the Google Maps script tag
    context = {'GOOGLE_API_KEY': API_KEY}
    return render(request, "streetview.html", context)

def data_collection(request):
    """Renders the data collection page."""
    context = {'GOOGLE_API_KEY': API_KEY}
    return render(request, "index.html", context)

# --- Backend API Views ---

@csrf_exempt
def streetview_save(request):
    """Handles saving new images for training data collection."""
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST method is allowed"}, status=405)
        
    data = json.loads(request.body)
    lat, lng = data.get("lat"), data.get("lng")
    heading, pitch, fov = data.get("heading"), data.get("pitch"), data.get("fov")
    label = data.get("label", "Unknown") 

    if not all([lat, lng, heading is not None, pitch is not None, fov, label]):
        return JsonResponse({"error": "Missing required data"}, status=400)

    url = (
        f"https://maps.googleapis.com/maps/api/streetview"
        f"?size=640x640&location={lat},{lng}&heading={heading}&pitch={pitch}&fov={fov}&key={API_KEY}"
    )

    response = requests.get(url)
    if "image" not in response.headers.get("Content-Type", ""):
        return JsonResponse({"error": "Google API did not return an image. Check API key and service activation."}, status=400)
    
    # Save inside a specified dataset folder
    output_dir = os.path.join(settings.BASE_DIR, "dataset_collection", label)
    os.makedirs(output_dir, exist_ok=True)

    filename = f"{label}_{lat}_{lng}_{heading:.0f}.jpg"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, "wb") as f:
        f.write(response.content)

    return JsonResponse({"message": "Saved", "filename": filepath})


@csrf_exempt
def streetview_scan(request):
    """
    Scans the current Street View image using YOLOv10, calculates Height/Distance,
    logs detailed data to CSV, and returns results.
    """
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST method is allowed"}, status=405)
        
    data = json.loads(request.body)
    lat, lng = data.get("lat"), data.get("lng")
    heading = float(data.get("heading", 0))
    pitch = float(data.get("pitch", 0))
    fov = float(data.get("fov", 90))

    if not all([lat, lng]):
        return JsonResponse({"error": "Missing required data"}, status=400)
        
    # Request high-quality Google Street View image
    url = (
        f"https://maps.googleapis.com/maps/api/streetview"
        f"?size=640x640&location={lat},{lng}"
        f"&heading={heading}&pitch={pitch}&fov={fov}&key={API_KEY}"
    )

    response = requests.get(url)
    if "image" not in response.headers.get("Content-Type", ""):
        return JsonResponse({"error": "Google API did not return an image. Check API key and service activation."}, status=400)

    # Prepare image for model prediction
    image = Image.open(BytesIO(response.content))
    scan_dir = os.path.join(settings.MEDIA_ROOT, "scans")
    os.makedirs(scan_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"scan_{timestamp}.jpg"
    raw_path = os.path.join(scan_dir, filename)
    image.save(raw_path)

    # Run YOLOv10 detection
    results = model.predict(raw_path, conf=0.25, imgsz=640, verbose=False, augment=True)

    detections = []
    output_paths = []
    all_labels = [] 

    # --- CONSTANTS FOR MATH (Dong et al., 2025) ---
    CAMERA_HEIGHT = 2.5  # Meters (Standard Street View Car)
    IMAGE_HEIGHT = 640   # Pixels
    V_FOV = fov          # Vertical Field of View

    for i, r in enumerate(results):
        predict_filename = f"pred_{filename}"
        predict_path = os.path.join(scan_dir, predict_filename)
        r.save(filename=predict_path)
        
        # Construct public URL for the image
        output_url = os.path.join(settings.MEDIA_URL, "scans", predict_filename).replace("\\", "/")
        output_paths.append(output_url)

        for box in r.boxes:
            label_name = model.names[int(box.cls[0])] 
            all_labels.append(label_name) 
            
            # --- AUTO-HEIGHT CALCULATION ALGORITHM ---
            # Get Box Coordinates: [x_min, y_min, x_max, y_max]
            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
            
            # 1. Estimate Distance (using the Base/Bottom of box - y_max)
            pixel_diff_base = y_max - (IMAGE_HEIGHT / 2)
            if pixel_diff_base <= 0: pixel_diff_base = 1 # Prevent errors
            
            # Convert pixel distance to degrees and calculate total depression angle
            angle_base_from_center = (pixel_diff_base / IMAGE_HEIGHT) * V_FOV
            total_angle_down = angle_base_from_center - pitch
            
            # Distance = CameraHeight / tan(theta)
            rad_down = math.radians(max(total_angle_down, 0.1)) 
            distance = CAMERA_HEIGHT / math.tan(rad_down)

            # 2. Estimate Height (using the Top of box - y_min)
            pixel_diff_top = (IMAGE_HEIGHT / 2) - y_min
            angle_top_from_center = (pixel_diff_top / IMAGE_HEIGHT) * V_FOV
            total_angle_up = angle_top_from_center + pitch
            
            # Height = Distance * tan(alpha) + CameraHeight
            rad_up = math.radians(total_angle_up)
            height_above_camera = distance * math.tan(rad_up)
            estimated_height = height_above_camera + CAMERA_HEIGHT

            # Reasonable Caps
            if distance > 100: distance = 100 
            if estimated_height > 50: estimated_height = 50 

            detections.append({
                "class": int(box.cls[0]),
                "label": label_name,
                "confidence": float(box.conf[0]),
                "xyxy": box.xyxy[0].tolist(),
                "est_distance": round(distance, 1), # Added
                "est_height": round(estimated_height, 2) # Added
            })

    total_trees = len(detections)
    tree_counts = Counter(all_labels) 

    # --- CSV LOGGING ---
    log_dir = os.path.join(settings.MEDIA_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "treeInventory.csv")
    file_exists = os.path.isfile(log_file_path)
    
    if total_trees > 0:
        try:
            # Column 1: Counts Summary
            counts_str = ", ".join([f"{label}: {count}" for label, count in tree_counts.items()])
            
            # Column 2: Detailed Height/Distance Data
            # Format: "Label (H: 10m, D: 5m) | Label..."
            details_list = []
            for d in detections:
                details_list.append(f"{d['label']} (H:{d['est_height']}m, D:{d['est_distance']}m)")
            details_str = " | ".join(details_list)

            data_row = [
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                lat, lng, total_trees, counts_str, details_str # Added details_str
            ]
            
            with open(log_file_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                # Note: If file exists but has old headers, simply delete the old CSV file to regenerate headers.
                if not file_exists:
                    writer.writerow(["Timestamp", "Latitude", "Longitude", "Total_Trees", "Counts", "Details"])
                writer.writerow(data_row)
        except Exception as e:
            print(f"⚠️ Error writing log: {e}")

    # --- CSV READING ---
    all_logs = []
    if os.path.exists(log_file_path):
        try:
            with open(log_file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                all_logs = list(reader)
                all_logs.reverse() 
        except Exception as e:
            print(f"Error reading log: {e}")

    return JsonResponse({
        "message": "✅ Scan successful",
        "outputs": output_paths,
        "detections": detections,
        "tree_counts": tree_counts,
        "total_trees": total_trees,
        "recent_logs": all_logs 
    })


def download_inventory_csv(request):
    """Handles downloading the complete tree inventory CSV file."""
    log_file_path = os.path.join(settings.MEDIA_ROOT, "logs", "treeInventory.csv")
    if os.path.exists(log_file_path):
        return FileResponse(open(log_file_path, 'rb'), as_attachment=True, filename="treeInventory.csv")
    else:
        return HttpResponse("No CSV file found. Run a scan first.", status=404)