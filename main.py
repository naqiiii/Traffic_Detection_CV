import cv2
import os
import csv
from datetime import datetime
import numpy as np

from detector import detect
from Tracking.tracker import track

# ── Enhanced Config ─────────────────────────────────────
CONFIG = {
    'line_y_ratio': 0.5,        # Detection line at 50% height
    'cross_buffer': 8,          # Increased buffer zone
    'max_history': 40,          # More history for better speed calculation
    'pixels_per_meter': 10,     # Calibrate based on your video
    'speed_limit': 60,
    'skip_frames': 1,           # Process every other frame (better balance)
    'resize_width': 640,
    'lanes_split': 3,
    'min_speed_frames': 5,      # Minimum frames to calculate speed
    'colors': {
        'car': (255, 100, 0),
        'motorcycle': (0, 165, 255),
        'bus': (0, 255, 100),
        'truck': (255, 255, 0),
        'default': (200, 200, 200),
        'violation': (0, 0, 255),
        'hud_bg': (30, 30, 30),
        'text': (255, 255, 255),
        'line': (0, 255, 255)
    }
}

# ── Video Setup ─────────────────────────────────────────
cap = cv2.VideoCapture("video.mp4")
if not cap.isOpened():
    raise FileNotFoundError("Cannot open video.mp4")

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25

line_y = int(frame_height * CONFIG['line_y_ratio'])

# ── Video Writer ────────────────────────────────────────
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output.mp4", fourcc, fps, (frame_width, frame_height))

# ── Storage ─────────────────────────────────────────────
vehicle_positions = {}
vehicle_cross_state = {}
vehicle_speeds = {}
vehicle_labels = {}
violated_ids = set()
saved_ids = set()
cross_count = 0

# Lane setup
LANES = {}
lane_w = frame_width // CONFIG['lanes_split']
for i in range(CONFIG['lanes_split']):
    LANES[f'Lane {i+1}'] = (i * lane_w, (i+1) * lane_w)
lane_counts = {lane: 0 for lane in LANES}

# ── Logging ─────────────────────────────────────────────
os.makedirs("violations", exist_ok=True)
log_file = open("traffic_log.csv", "w", newline="")
writer = csv.writer(log_file)
writer.writerow(["timestamp", "track_id", "label", "speed_kmh", "event", "lane"])

# ── Helper Functions ────────────────────────────────────
def draw_text_bg(img, text, pos, font=cv2.FONT_HERSHEY_SIMPLEX, 
                 scale=0.5, color=(255,255,255), thickness=1, bg_color=(0,0,0)):
    """Draw text with background for better visibility"""
    x, y = pos
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x-2, y - h - 5), (x + w + 5, y + 5), bg_color, -1)
    cv2.putText(img, text, (x + 2, y), font, scale, color, thickness, cv2.LINE_AA)

def get_side(y):
    """Determine which side of line the vehicle is on"""
    if y < line_y - CONFIG['cross_buffer']:
        return 'above'
    elif y > line_y + CONFIG['cross_buffer']:
        return 'below'
    return 'on'

def get_lane(cx):
    """Determine which lane the vehicle is in"""
    for lane, (start, end) in LANES.items():
        if start <= cx < end:
            return lane
    return "Unknown"

def estimate_speed(track_id):
    """
    Enhanced speed calculation using linear regression
    for more stable estimates
    """
    pts = vehicle_positions[track_id]
    if len(pts) < CONFIG['min_speed_frames']:
        return 0
    
    # Use last N points for calculation
    recent_pts = pts[-min(15, len(pts)):]
    
    # Calculate distances
    distances = []
    for i in range(1, len(recent_pts)):
        x1, y1 = recent_pts[i-1]
        x2, y2 = recent_pts[i]
        dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        distances.append(dist)
    
    if not distances:
        return 0
    
    # Average pixel distance per frame
    avg_pixel_dist = np.mean(distances)
    
    # Convert to km/h
    meters_per_frame = avg_pixel_dist / CONFIG['pixels_per_meter']
    speed_mps = meters_per_frame * fps
    speed_kmh = speed_mps * 3.6
    
    # Cap unrealistic speeds
    return min(speed_kmh, 200)

def classify_traffic(count):
    """Classify traffic density"""
    if count <= 3:
        return "Light", (0, 255, 100)
    elif count <= 8:
        return "Moderate", (255, 165, 0)
    return "Heavy", (0, 0, 255)

def draw_hud(frame, active_count, avg_speed):
    """Enhanced HUD with more information"""
    overlay = frame.copy()
    panel_w, panel_h = 220, 160
    cv2.rectangle(overlay, (10, 10), (panel_w, panel_h), CONFIG['colors']['hud_bg'], -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    
    # Title
    cv2.putText(frame, "TRAFFIC MONITOR", (20, 30), 
                cv2.FONT_HERSHEY_DUPLEX, 0.5, CONFIG['colors']['text'], 1, cv2.LINE_AA)
    cv2.line(frame, (20, 38), (panel_w - 20, 38), (100,100,100), 1)
    
    # Stats
    cv2.putText(frame, f"Total Crossed: {cross_count}", (20, 58), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    
    cv2.putText(frame, f"Active: {active_count}", (20, 78), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA)
    
    cv2.putText(frame, f"Violations: {len(violated_ids)}", (20, 98), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    
    # Lane counts
    cv2.putText(frame, "Lane Status:", (20, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    
    for i, (lane, count) in enumerate(lane_counts.items()):
        cv2.putText(frame, f"{lane}: {count}", (25, 138 + i * 16), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
    
    # Traffic density indicator
    density, color = classify_traffic(active_count)
    cv2.rectangle(frame, (frame_width - 130, 10), (frame_width - 10, 50), 
                  CONFIG['colors']['hud_bg'], -1)
    cv2.putText(frame, density.upper(), (frame_width - 120, 35), 
                cv2.FONT_HERSHEY_DUPLEX, 0.5, color, 2, cv2.LINE_AA)
    
    # Live indicator (blinking dot)
    import time
    if int(time.time() * 2) % 2 == 0:
        cv2.circle(frame, (frame_width - 20, 65), 5, (0, 0, 255), -1)
    cv2.putText(frame, "REC", (frame_width - 55, 70), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

# ── Main Loop ───────────────────────────────────────────
frame_count = 0
last_tracks = []
last_active_count = 0

print("Starting traffic monitoring system...")
print(f"Detection line at Y={line_y}")
print(f"Processing on: {detect.__globals__['device']}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    
    # Resize for performance
    if CONFIG['resize_width']:
        h, w = frame.shape[:2]
        aspect = h / w
        new_w = CONFIG['resize_width']
        new_h = int(new_w * aspect)
        frame = cv2.resize(frame, (new_w, new_h))
        
        if frame_width != new_w:
            frame_width, frame_height = new_w, new_h
            line_y = int(frame_height * CONFIG['line_y_ratio'])
            lane_w = frame_width // CONFIG['lanes_split']
            LANES.clear()
            for i in range(CONFIG['lanes_split']):
                LANES[f'Lane {i+1}'] = (i * lane_w, (i+1) * lane_w)

    # Process detections periodically
    if frame_count % (CONFIG['skip_frames'] + 1) == 0:
        detections = detect(frame)
        last_tracks = track(detections, frame)
        last_active_count = len(last_tracks)

    # Draw detection line with animation
    line_color = CONFIG['colors']['line']
    cv2.line(frame, (0, line_y), (frame_width, line_y), line_color, 3)
    
    # Add detection zone visualization
    zone_overlay = frame.copy()
    cv2.rectangle(zone_overlay, (0, line_y - CONFIG['cross_buffer']), 
                  (frame_width, line_y + CONFIG['cross_buffer']), 
                  line_color, -1)
    cv2.addWeighted(zone_overlay, 0.15, frame, 0.85, 0, frame)
    
    cv2.putText(frame, "DETECTION ZONE", (frame_width//2 - 80, line_y - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 2, cv2.LINE_AA)

    active_ids_in_frame = set()
    speeds_in_frame = []

    for tr in last_tracks:
        tid = tr.track_id
        
        try:
            cls_id = int(tr.get_det_class())
        except:
            cls_id = 2
        
        labels_map = {2:'car', 3:'motorcycle', 5:'bus', 7:'truck'}
        label = labels_map.get(cls_id, 'vehicle')
        vehicle_labels[tid] = label

        l, t, r, b = map(int, tr.to_ltrb())
        l, t = max(0, l), max(0, t)
        r, b = min(frame_width - 1, r), min(frame_height - 1, b)

        cx, cy = (l + r) // 2, b
        active_ids_in_frame.add(tid)

        # Position history
        vehicle_positions.setdefault(tid, []).append((cx, cy))
        if len(vehicle_positions[tid]) > CONFIG['max_history']:
            vehicle_positions[tid].pop(0)

        # Crossing detection
        if frame_count % (CONFIG['skip_frames'] + 1) == 0:
            side = get_side(cy)
            
            if tid not in vehicle_cross_state:
                vehicle_cross_state[tid] = side

            prev = vehicle_cross_state[tid]
            
            # Detect crossing (top to bottom)
            if prev == 'above' and side == 'below':
                if tid not in violated_ids:
                    violated_ids.add(tid)
                    cross_count += 1
                    lane = get_lane(cx)
                    lane_counts[lane] += 1

                    # Calculate speed at crossing
                    speed = estimate_speed(tid)
                    vehicle_speeds[tid] = speed

                    # Save violation image
                    if tid not in saved_ids:
                        saved_ids.add(tid)
                        margin = 10
                        crop_t = max(0, t - margin)
                        crop_b = min(frame_height, b + margin)
                        crop_l = max(0, l - margin)
                        crop_r = min(frame_width, r + margin)
                        crop = frame[crop_t:crop_b, crop_l:crop_r]
                        
                        if crop.size > 0:
                            ts = datetime.now().strftime("%H%M%S")
                            filename = f"violations/{label}_{tid}_{ts}.jpg"
                            cv2.imwrite(filename, crop)

                    # Log event
                    writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        tid, label, f"{speed:.1f}", "CROSS", lane
                    ])
                    log_file.flush()

            if side != 'on':
                vehicle_cross_state[tid] = side

        # Speed calculation
        if len(vehicle_positions[tid]) >= CONFIG['min_speed_frames']:
            if frame_count % 5 == 0:  # Update every 5 frames
                speed = estimate_speed(tid)
                vehicle_speeds[tid] = speed
        
        speed = vehicle_speeds.get(tid, 0)
        if speed > 0:
            speeds_in_frame.append(speed)

        # Drawing
        color = CONFIG['colors'].get(label, CONFIG['colors']['default'])
        if tid in violated_ids:
            color = CONFIG['colors']['violation']
            thickness = 3
        else:
            thickness = 2

        cv2.rectangle(frame, (l, t), (r, b), color, thickness)
        
        # Label with ID
        label_text = f"{label.upper()} #{tid}"
        draw_text_bg(frame, label_text, (l, t - 10), scale=0.45, 
                     color=(255,255,255), bg_color=color)

        # Speed display
        if speed > 5:  # Only show meaningful speeds
            s_color = (0, 0, 255) if speed > CONFIG['speed_limit'] else (0, 255, 0)
            speed_text = f"{speed:.0f} km/h"
            draw_text_bg(frame, speed_text, (l, b + 20), scale=0.45, 
                        color=s_color, thickness=2)

        # Wrong direction detection
        hist = vehicle_positions[tid]
        if len(hist) >= 15:
            if hist[-1][1] < hist[-15][1] - 20:
                draw_text_bg(frame, "WRONG WAY!", (l, t - 30), scale=0.5, 
                            color=(255, 255, 255), bg_color=(255, 0, 255))

    # Cleanup stale tracks
    if frame_count % 60 == 0:
        stale_ids = set(vehicle_positions.keys()) - active_ids_in_frame
        for sid in stale_ids:
            vehicle_positions.pop(sid, None)
            vehicle_cross_state.pop(sid, None)
            vehicle_speeds.pop(sid, None)
            vehicle_labels.pop(sid, None)

    # Calculate average speed
    avg_speed = np.mean(speeds_in_frame) if speeds_in_frame else 0

    # Draw HUD
    draw_hud(frame, last_active_count, avg_speed)
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    draw_text_bg(frame, timestamp, (frame_width - 180, frame_height - 20), 
                 scale=0.4, color=(200, 200, 200))

    # Write and display
    out.write(frame)
    cv2.imshow("Traffic Monitoring System", frame)

    # Controls
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to exit
        break
    elif key == ord('p'):  # Pause
        cv2.waitKey(0)

print(f"\nProcessing complete!")
print(f"Total vehicles crossed: {cross_count}")
print(f"Violations detected: {len(violated_ids)}")
print(f"Output saved to: output.mp4")

cap.release()
out.release()
log_file.close()
cv2.destroyAllWindows()