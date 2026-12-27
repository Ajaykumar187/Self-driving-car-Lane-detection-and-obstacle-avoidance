VIDEO_PATH = "test_video/solidWhiteRight.mp4"

YOLO_MODEL = "yolov8n.pt"

CONFIDENCE_THRESHOLD = 0.45

# COCO Dataset Classes of Interest:
# 0: person
# 1: bicycle
# 2: car
# 3: motorcycle
# 5: bus
# 7: truck
TARGET_CLASSES = [0, 1, 2, 3, 5, 7]

# Distance (m) = (Focal_Length_px * Real_Height_m) / Bounding_Box_Height_px
CLASS_REAL_HEIGHTS = {
    0: {"name": "person", "real_height": 1.70, "real_width": 0.55},
    1: {"name": "bicycle", "real_height": 1.35, "real_width": 0.60},
    2: {"name": "car", "real_height": 1.52, "real_width": 1.80},
    3: {"name": "motorcycle", "real_height": 1.25, "real_width": 0.80},
    5: {"name": "bus", "real_height": 3.20, "real_width": 2.50},
    7: {"name": "truck", "real_height": 3.00, "real_width": 2.45},
}

# f_px = (width / 2) / tan(FOV_horizontal / 2) approx 750-900 px
CAMERA_FOCAL_LENGTH_PX = 820.0
CAMERA_MOUNT_HEIGHT_M = 1.25
CAMERA_PITCH_ANGLE_DEG = 0.0      

CANNY_LOW = 50
CANNY_HIGH = 150
GAUSSIAN_KERNEL = (5, 5)

HOUGH_RHO = 2
HOUGH_THETA = 1
HOUGH_THRESHOLD = 80
MIN_LINE_LENGTH = 40
MAX_LINE_GAP = 120

ROI_TOP_Y_RATIO = 0.60
ROI_TOP_X_LEFT_RATIO = 0.42
ROI_TOP_X_RIGHT_RATIO = 0.58

CRITICAL_BRAKE_DISTANCE = 5.0     # Under 5m -> Immediate BRAKE / STOP alert
SAFE_SLOW_DOWN_DISTANCE = 12.0    # 5m to 12m -> SLOW DOWN / Caution alert
SAFE_CLEAR_DISTANCE = 25.0        # Above 25m -> Clear roadway

LANE_CORRIDOR_WIDTH_PX = 240

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
BLUE = (255, 120, 0)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 255)
DARK_BG = (35, 35, 35)

FONT = 0
