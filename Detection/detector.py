import torch
from ultralytics import YOLO
import logging
import numpy as np

# Suppress ultralytics logging
logging.getLogger("ultralytics").setLevel(logging.ERROR)

def get_device():
    if torch.cuda.is_available():
        try:
            torch.zeros(1).cuda()
            return "cuda"
        except Exception:
            pass
    return "cpu"

device = get_device()
model = YOLO("yolov8n.pt").to(device)

# Vehicle classes in COCO dataset
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle', 
    5: 'bus',
    7: 'truck'
}

def detect(frame):
    """
    Enhanced detection with better filtering to reduce false positives
    """
    results = model(
        frame,
        imgsz=640,
        conf=0.6,           # Increased from 0.55 for better accuracy
        iou=0.5,            # NMS threshold
        verbose=False,
        device=device,
        classes=list(VEHICLE_CLASSES.keys())  # Only detect vehicles
    )

    detections = []
    frame_h, frame_w = frame.shape[:2]
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Calculate box dimensions
            w, h = x2 - x1, y2 - y1
            area = w * h
            aspect_ratio = w / h if h > 0 else 0
            
            # Enhanced filtering to reduce false positives
            # 1. Minimum size check (adaptive to frame size)
            min_area = (frame_w * frame_h) * 0.001  # 0.1% of frame
            
            # 2. Reasonable aspect ratio for vehicles (0.3 to 4.0)
            # 3. Not too close to frame edges (likely partial detection)
            edge_margin = 5
            
            # 4. Maximum size check (no unreasonably large detections)
            max_area = (frame_w * frame_h) * 0.7  # 70% of frame
            
            if (area > min_area and 
                area < max_area and
                0.3 < aspect_ratio < 4.0 and
                x1 > edge_margin and 
                y1 > edge_margin and
                x2 < frame_w - edge_margin and
                y2 < frame_h - edge_margin):
                
                detections.append([x1, y1, x2, y2, conf, cls])
    
    return detections