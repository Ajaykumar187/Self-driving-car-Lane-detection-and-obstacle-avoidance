import config
from utils import estimate_distance, collision_status

# (class_id, label, box, expected distance in m, expected status), frame height 720
CASES = [
    (2, "Car", (550, 480, 730, 640), 6.8, "SLOW DOWN"),
    (2, "Car", (590, 440, 690, 520), 14.2, "SAFE"),
    (2, "Car", (610, 425, 670, 470), 27.4, "SAFE"),
    (7, "Truck", (200, 360, 420, 600), 8.8, "SLOW DOWN"),
    (5, "Bus", (850, 340, 1050, 620), 8.0, "SLOW DOWN"),
    (0, "Person", (630, 460, 670, 580), 10.0, "SLOW DOWN"),
    (1, "Bicycle", (620, 470, 660, 550), 12.0, "SLOW DOWN"),
]


def test_distance_and_status():
    for class_id, label, box, expected_d, expected_status in CASES:
        d = estimate_distance(box, class_id=class_id, frame_height=720)
        status = collision_status(d)
        print(f"{label:<8} {str(box):<22} {d:>5} m  {status}")
        assert abs(d - expected_d) < 0.05, f"{label} {box}: got {d} m, expected {expected_d} m"
        assert status == expected_status, f"{label} {box}: got {status}, expected {expected_status}"


def test_status_boundaries():
    assert collision_status(config.CRITICAL_BRAKE_DISTANCE) == "BRAKE"
    assert collision_status(config.CRITICAL_BRAKE_DISTANCE + 0.1) == "SLOW DOWN"
    assert collision_status(config.SAFE_SLOW_DOWN_DISTANCE) == "SLOW DOWN"
    assert collision_status(config.SAFE_SLOW_DOWN_DISTANCE + 0.1) == "SAFE"
    assert collision_status(None) == "UNKNOWN"


if __name__ == "__main__":
    test_distance_and_status()
    test_status_boundaries()
    print("All tests passed.")
