from deep_sort_realtime.deepsort_tracker import DeepSort

# Enhanced tracker configuration
tracker = DeepSort(
    max_age=40,              # Increased: Keep tracks longer during occlusion
    n_init=4,                # Increased: Require more frames before confirming (reduces false tracks)
    max_iou_distance=0.7,    # Maximum IoU distance for matching
    max_cosine_distance=0.3, # Appearance feature threshold
    nn_budget=100            # Feature budget per class
)

def track(detections, frame):
    """
    Enhanced tracking with better validation
    Expects detections in format [[x1, y1, x2, y2, conf, cls], ...]
    Returns list of confirmed track objects only.
    """
    if not detections:
        return tracker.update_tracks([], frame=frame)
    
    dets = []
    for d in detections:
        x1, y1, x2, y2, conf, cls = d
        w, h = x2 - x1, y2 - y1
        
        # Additional validation before tracking
        if w > 0 and h > 0:
            # DeepSort expects ([left, top, w, h], confidence, detection_class)
            dets.append(([x1, y1, w, h], conf, cls))
    
    tracks = tracker.update_tracks(dets, frame=frame)
    
    # Return only confirmed tracks to reduce flickering
    return [t for t in tracks if t.is_confirmed()]