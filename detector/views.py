from django.shortcuts import render
from .models import ScannedTree, CollectedTrainingData  # <--- Updated Import
from .filters import TreeFilter
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse, HttpResponse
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
import cv2
import numpy as np
import math 

# --- Load Model and API Key ---

model_path = os.path.join(settings.BASE_DIR, "runs", "train_streetview", "yolov10b_640__v1", "weights", "best.pt")
try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    model = None

API_KEY = getattr(settings, 'GOOGLE_API_KEY', '')

# --- Helper Functions ---

def calculate_distance_from_width(box_pixel_width, image_width, fov_degrees, real_width_meters):
    if box_pixel_width <= 0: return 0
    focal_length_px = (image_width / 2) / math.tan(math.radians(fov_degrees / 2))
    distance = (real_width_meters * focal_length_px) / box_pixel_width
    return distance

def clean_val(val):
    if val is None or math.isinf(val) or math.isnan(val):
        return 0.0
    return val

# --- Frontend Views ---

def homepage(request):
    return render(request, "homepage.html")

def scanner(request):
    # 1. Start with all trees
    trees = ScannedTree.objects.all().order_by('-created_at')

    # 2. FIX: Handle 'location' manually (Split "lat,lng" string)
    # We make a copy of GET data so we can remove 'location' before passing to TreeFilter
    filter_data = request.GET.copy()
    location_param = filter_data.get('location')

    if location_param:
        try:
            # Split "2.96879,101.51312" into lat and lng
            lat_str, lng_str = location_param.split(',')
            
            # Filter the queryset manually
            trees = trees.filter(
                latitude=float(lat_str), 
                longitude=float(lng_str)
            )
            
            # Remove 'location' from data so TreeFilter doesn't crash trying to use it
            del filter_data['location']
            
        except ValueError:
            # If the location string is formatted badly, just ignore it
            pass

    # 3. Pass the (potentially filtered) queryset and the CLEANED data to TreeFilter
    my_filter = TreeFilter(filter_data, queryset=trees)
    trees = my_filter.qs

    context = {
        'GOOGLE_API_KEY': API_KEY,
        'my_filter': my_filter,
        'trees': trees
    }
    return render(request, "streetview.html", context)

def data_collection(request):
    context = {'GOOGLE_API_KEY': API_KEY}
    return render(request, "index.html", context)

# --- Backend API Views ---

@csrf_exempt
def streetview_save(request):
    """
    Handles saving new images for training data collection.
    Saves to: 1. File System, 2. Database
    """
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST method is allowed"}, status=405)
        
    try:
        data = json.loads(request.body)
        lat, lng = data.get("lat"), data.get("lng")
        heading, pitch, fov = data.get("heading"), data.get("pitch"), data.get("fov")
        label = data.get("label", "Unknown") 

        if not all([lat, lng, heading is not None, pitch is not None, fov, label]):
            return JsonResponse({"error": "Missing required data"}, status=400)

        # 1. Fetch from Google
        url = (
            f"https://maps.googleapis.com/maps/api/streetview"
            f"?size=640x640&location={lat},{lng}&heading={heading}&pitch={pitch}&fov={fov}&key={API_KEY}"
        )

        response = requests.get(url)
        if "image" not in response.headers.get("Content-Type", ""):
            return JsonResponse({"error": "Google API did not return an image. Check API key."}, status=400)
        
        # 2. Save File
        output_dir = os.path.join(settings.BASE_DIR, "dataset_collection", label)
        os.makedirs(output_dir, exist_ok=True)

        filename = f"{label}_{lat}_{lng}_{heading:.0f}.jpg"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, "wb") as f:
            f.write(response.content)

        # 3. Save to Database (NEW)
        CollectedTrainingData.objects.create(
            label=label,
            latitude=lat,
            longitude=lng,
            heading=heading,
            pitch=pitch,
            filename=filename
        )

        return JsonResponse({"message": "Saved", "filename": filename})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)


@csrf_exempt
def streetview_scan(request):
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST method is allowed"}, status=405)
        
    if model is None:
        return JsonResponse({"error": "Model not loaded correctly"}, status=500)

    try:
        data = json.loads(request.body)
        lat, lng = data.get("lat"), data.get("lng")
        heading = float(data.get("heading", 0))
        pitch = float(data.get("pitch", 0))
        fov = float(data.get("fov", 90))

        if not all([lat, lng]):
            return JsonResponse({"error": "Missing coordinates"}, status=400)
            
        url = (
            f"https://maps.googleapis.com/maps/api/streetview"
            f"?size=640x640&location={lat},{lng}"
            f"&heading={heading}&pitch={pitch}&fov={fov}&key={API_KEY}"
        )

        response = requests.get(url)
        if "image" not in response.headers.get("Content-Type", ""):
            return JsonResponse({"error": "Google API did not return an image."}, status=400)

        image = Image.open(BytesIO(response.content))
        scan_dir = os.path.join(settings.MEDIA_ROOT, "scans")
        os.makedirs(scan_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"scan_{timestamp}.jpg"
        raw_path = os.path.join(scan_dir, filename)
        image.save(raw_path)

        results = model.predict(raw_path, conf=0.25, imgsz=640, verbose=False, augment=False)

        detections = []
        output_paths = []
        all_labels = [] 

        CAMERA_HEIGHT = 2.5
        IMAGE_HEIGHT = 640
        IMAGE_WIDTH = 640
        V_FOV = fov
        AVERAGE_CROWN_WIDTH = 5.5 

        for i, r in enumerate(results):
            im_array = r.plot()

            for box in r.boxes:
                label_name = model.names[int(box.cls[0])] 
                conf_score = float(box.conf[0])
                all_labels.append(label_name) 
                
                x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
                
                # Ground Plane
                pixel_diff_base = y_max - (IMAGE_HEIGHT / 2)
                if pixel_diff_base <= 0: pixel_diff_base = 1 
                angle_base_from_center = (pixel_diff_base / IMAGE_HEIGHT) * V_FOV
                total_angle_down = angle_base_from_center - pitch
                rad_down = math.radians(max(total_angle_down, 0.1)) 
                distance_ground = CAMERA_HEIGHT / math.tan(rad_down)

                # Stadia
                box_width_px = x_max - x_min
                distance_width = calculate_distance_from_width(box_width_px, IMAGE_WIDTH, fov, AVERAGE_CROWN_WIDTH)

                if distance_ground > 30 and distance_width < 25:
                    final_distance = distance_width
                    method_used = "Stadia"
                else:
                    final_distance = distance_ground
                    method_used = "Ground"

                if final_distance > 100: final_distance = 100

                # Height
                pixel_diff_top = (IMAGE_HEIGHT / 2) - y_min
                angle_top_from_center = (pixel_diff_top / IMAGE_HEIGHT) * V_FOV
                total_angle_up = angle_top_from_center + pitch
                rad_up = math.radians(total_angle_up)
                
                height_above_camera = final_distance * math.tan(rad_up)
                estimated_height = height_above_camera + CAMERA_HEIGHT
                if estimated_height > 50: estimated_height = 50 

                safe_distance = clean_val(final_distance)
                safe_height = clean_val(estimated_height)

                # Drawing
                text_str = f"H:{safe_height:.1f}m D:{safe_distance:.1f}m"
                font_scale = 0.5; font_thickness = 1; pad = 5
                (w, h), baseline = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
                box_center_y = int((y_min + y_max) / 2)
                text_x = int(x_min) - w - (pad * 2)
                if text_x < 0: text_x = pad 
                text_y = box_center_y + int(h / 2)
                cv2.rectangle(im_array, (text_x - pad, text_y - h - pad), (text_x + w + pad, text_y + baseline + pad), (180, 180, 0), -1) 
                cv2.putText(im_array, text_str, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

                detections.append({
                    "class": int(box.cls[0]),
                    "label": label_name,
                    "confidence": conf_score,
                    "xyxy": box.xyxy[0].tolist(),
                    "est_distance": round(safe_distance, 1),
                    "est_height": round(safe_height, 2),
                    "method": method_used
                })

                ScannedTree.objects.create(
                    species=label_name,
                    confidence=conf_score,
                    est_height=safe_height,
                    est_distance=safe_distance,
                    method=method_used,
                    latitude=lat,
                    longitude=lng,
                    image_path=output_url if 'output_url' in locals() else filename
                )

            predict_filename = f"pred_{filename}"
            predict_path = os.path.join(scan_dir, predict_filename)
            cv2.imwrite(predict_path, im_array)
            output_url = os.path.join(settings.MEDIA_URL, "scans", predict_filename).replace("\\", "/")
            output_paths.append(output_url)

        tree_counts = Counter(all_labels)
        total_trees = len(detections)
        
        recent_logs_qs = ScannedTree.objects.all().order_by('-created_at')[:20]
        recent_logs = list(recent_logs_qs.values())

        return JsonResponse({
            "message": "✅ Scan successful",
            "outputs": output_paths,
            "detections": detections,
            "tree_counts": tree_counts,
            "total_trees": total_trees,
            "recent_logs": recent_logs 
        })
        
    except Exception as e:
        print(f"Server Error: {e}")
        return JsonResponse({"error": str(e)}, status=500)


def download_inventory_csv(request):
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="treeInventory.csv"'
    writer = csv.writer(response)
    writer.writerow(['Timestamp', 'Species', 'Confidence', 'Height (m)', 'Distance (m)', 'Method', 'Lat', 'Lng'])
    
    trees = ScannedTree.objects.all().order_by('-created_at')
    my_filter = TreeFilter(request.GET, queryset=trees)
    trees = my_filter.qs 
    
    for tree in trees:
        writer.writerow([
            tree.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            tree.species,
            f"{tree.confidence:.2f}",
            f"{tree.est_height:.2f}",
            f"{tree.est_distance:.2f}",
            tree.method,
            tree.latitude,
            tree.longitude
        ])
    return response