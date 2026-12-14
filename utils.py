import time
import math

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

import config

prev_time = 0.0

def calculate_fps():
    global prev_time
    current_time = time.time()
    if prev_time == 0.0:
        prev_time = current_time
        return 30
    dt = current_time - prev_time
    prev_time = current_time
    fps = 1.0 / max(dt, 1e-4)
    return int(round(fps))

def estimate_distance(box, class_id=2, frame_height=720):
    x1, y1, x2, y2 = box
    box_height = max(1, y2 - y1)
    box_width = max(1, x2 - x1)
    
    class_meta = config.CLASS_REAL_HEIGHTS.get(class_id, {"real_height": 1.55, "name": "vehicle"})
    real_height = class_meta["real_height"]
    
    focal_length = config.CAMERA_FOCAL_LENGTH_PX
    
    d_height = (focal_length * real_height) / float(box_height)

    horizon_y = frame_height * config.ROI_TOP_Y_RATIO
    y_contact = float(y2)
    
    dy_from_horizon = max(8.0, y_contact - horizon_y)
    d_ground = (config.CAMERA_MOUNT_HEIGHT_M * focal_length) / dy_from_horizon
    
    fused_distance = (0.65 * d_height) + (0.35 * d_ground)
    
    fused_distance = max(1.5, min(85.0, fused_distance))
    
    return round(float(fused_distance), 1)

def collision_status(distance):
    if distance is None:
        return "UNKNOWN"
    
    if distance <= config.CRITICAL_BRAKE_DISTANCE:
        return "BRAKE"
    elif distance <= config.SAFE_SLOW_DOWN_DISTANCE:
        return "SLOW DOWN"
    else:
        return "SAFE"

def status_color(status):
    if status == "BRAKE" or status == "CRITICAL":
        return config.RED
    elif status == "SLOW DOWN" or status == "CAUTION" or status == "WARNING":
        return config.YELLOW
    elif status == "SAFE":
        return config.GREEN
    else:
        return config.WHITE

def object_center(box):
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return cx, cy

def resize_frame(frame, width=1280):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    ratio = float(width) / float(w)
    height = int(h * ratio)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

def draw_text(img, text, position,
              text_color=(255, 255, 255),
              bg_color=(30, 30, 30),
              scale=0.65,
              thickness=2,
              padding=6):

    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = position

    cv2.rectangle(
        img,
        (x - padding, y - h - padding),
        (x + w + padding, y + baseline + padding),
        bg_color,
        -1
    )
    cv2.putText(
        img,
        text,
        (x, y),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )
    return img
