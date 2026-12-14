import sys
import config
from utils import estimate_distance, collision_status, status_color

def test_distance_accuracy():
    print("=" * 65)
    print("TESTING MONOCULAR DISTANCE ESTIMATION ALGORITHM")
    print(f"Camera Focal Length: {config.CAMERA_FOCAL_LENGTH_PX}px | Mount Height: {config.CAMERA_MOUNT_HEIGHT_M}m")
    print("=" * 65)

    test_cases = [
        (2, "Car", (550, 480, 730, 640), "Lead car directly ahead (close - braking range)"),
        (2, "Car", (590, 440, 690, 520), "Medium range car ahead (~15-20m)"),
        (2, "Car", (610, 425, 670, 470), "Distant car cruising ahead (>30m)"),
        (7, "Truck", (200, 360, 420, 600), "Large truck in left lane"),
        (5, "Bus", (850, 340, 1050, 620), "Transit bus in right lane"),
        (0, "Person", (630, 460, 670, 580), "Pedestrian crossing near road"),
        (1, "Bicycle", (620, 470, 660, 550), "Cyclist in travel path")
    ]

    print(f"{'Class':<12} | {'Box (x1,y1,x2,y2)':<22} | {'Height':<6} | {'Distance (m)':<12} | {'Status':<10}")
    print("-" * 72)

    for class_id, label, box, desc in test_cases:
        x1, y1, x2, y2 = box
        h = y2 - y1
        dist = estimate_distance(box, class_id=class_id, frame_height=720)
        status = collision_status(dist)
        print(f"{label:<12} | {str(box):<22} | {h:<6}px | {dist:<12}m | {status:<10}")

    print("=" * 65)
    print("Distance estimation test completed successfully.")

if __name__ == "__main__":
    test_distance_accuracy()
