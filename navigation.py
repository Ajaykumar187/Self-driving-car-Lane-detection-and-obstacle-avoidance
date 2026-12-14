import cv2
import config

def navigation_decision(frame, lane_center, detections):
    height, width = frame.shape[:2]
    vehicle_center = width // 2

    direction = "GO STRAIGHT"
    color = config.GREEN

    if lane_center is not None:
        error = lane_center - vehicle_center

        if error < -35:
            direction = "TURN LEFT"
            color = config.YELLOW
        elif error > 35:
            direction = "TURN RIGHT"
            color = config.YELLOW

    for obj in detections:
        x1, y1, x2, y2 = obj["box"]
        obj_center = (x1 + x2) // 2
        distance = obj["distance"]

        if distance is None:
            continue

        if abs(obj_center - vehicle_center) < 140:
            if distance <= config.CRITICAL_BRAKE_DISTANCE:
                direction = "BRAKE"
                color = config.RED
                break
            elif distance <= config.SAFE_SLOW_DOWN_DISTANCE:
                # Evasive steer recommendation
                if obj_center < vehicle_center:
                    direction = "CHANGE LANE RIGHT"
                    color = (255, 180, 0)
                else:
                    direction = "CHANGE LANE LEFT"
                    color = (255, 180, 0)
                break

    cv2.rectangle(frame, (20, 90), (360, 155), (25, 25, 25), -1)
    cv2.rectangle(frame, (20, 90), (360, 155), (60, 60, 60), 1)

    cv2.putText(
        frame,
        "ADAS Navigation Action",
        (35, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        direction,
        (35, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA
    )

    cx = width // 2
    cy = height - 90

    if direction == "GO STRAIGHT":
        cv2.arrowedLine(frame, (cx, cy), (cx, cy - 70), color, 6, tipLength=0.3)
    elif direction == "TURN LEFT":
        cv2.arrowedLine(frame, (cx, cy), (cx - 80, cy), color, 6, tipLength=0.3)
    elif direction == "TURN RIGHT":
        cv2.arrowedLine(frame, (cx, cy), (cx + 80, cy), color, 6, tipLength=0.3)
    elif direction == "CHANGE LANE LEFT":
        cv2.arrowedLine(frame, (cx, cy), (cx - 90, cy - 50), color, 6, tipLength=0.3)
    elif direction == "CHANGE LANE RIGHT":
        cv2.arrowedLine(frame, (cx, cy), (cx + 90, cy - 50), color, 6, tipLength=0.3)
    elif direction == "BRAKE":
        cv2.rectangle(frame, (cx - 70, cy - 40), (cx + 70, cy + 10), (0, 0, 200), -1)
        cv2.putText(frame, "EMERGENCY STOP", (cx - 65, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    return frame, direction
