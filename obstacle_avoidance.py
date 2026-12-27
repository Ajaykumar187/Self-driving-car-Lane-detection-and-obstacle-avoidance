import cv2
import config
from utils import collision_status, status_color, draw_text

def check_obstacles(frame, detections, lane_center):
    height, width = frame.shape[:2]

    if lane_center is None:
        lane_center = width // 2

    corridor_half_width = config.LANE_CORRIDOR_WIDTH_PX // 2
    left_boundary = max(0, lane_center - corridor_half_width)
    right_boundary = min(width, lane_center + corridor_half_width)

    corridor_overlay = frame.copy()
    cv2.line(corridor_overlay, (left_boundary, int(height * config.ROI_TOP_Y_RATIO)),
             (left_boundary, height), config.BLUE, 2, cv2.LINE_AA)
    cv2.line(corridor_overlay, (right_boundary, int(height * config.ROI_TOP_Y_RATIO)),
             (right_boundary, height), config.BLUE, 2, cv2.LINE_AA)
    frame = cv2.addWeighted(corridor_overlay, 0.7, frame, 0.3, 0)

    overall_status = "SAFE"
    closest_in_lane_distance = 999.0
    hazard_object = None

    for obj in detections:
        x1, y1, x2, y2 = obj["box"]
        cx, cy = obj["center"]
        distance = obj["distance"]
        class_name = obj["class_name"]
        confidence = obj["confidence"]

        is_in_corridor = (x2 >= left_boundary and x1 <= right_boundary)

        if is_in_corridor and distance is not None:
            status = collision_status(distance)
            color = status_color(status)

            if distance < closest_in_lane_distance:
                closest_in_lane_distance = distance
                hazard_object = class_name

            if status == "BRAKE":
                overall_status = "BRAKE"
            elif status == "SLOW DOWN" and overall_status != "BRAKE":
                overall_status = "SLOW DOWN"

            thickness = 3 if status == "SAFE" else 4
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            tag_text = f"{class_name.upper()} {confidence:.2f}"
            dist_text = f"Dist: {distance:.1f} m"
            
            draw_text(frame, tag_text, (x1, max(25, y1 - 28)),
                      text_color=(255, 255, 255), bg_color=(20, 20, 20), scale=0.55, thickness=2)
            draw_text(frame, dist_text, (x1, max(45, y1 - 6)),
                      text_color=color, bg_color=(15, 15, 15), scale=0.60, thickness=2)

        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), config.GREEN, 2)
            
            dist_str = f"{distance:.1f}m" if distance is not None else ""
            label_str = f"{class_name} ({dist_str})" if dist_str else class_name

            draw_text(frame, label_str, (x1, max(20, y1 - 8)),
                      text_color=(220, 255, 220), bg_color=(30, 40, 30), scale=0.50, thickness=1)

    status_bg = status_color(overall_status)
    cv2.rectangle(frame, (20, 20), (280, 75), (25, 25, 25), -1)
    cv2.rectangle(frame, (20, 20), (280, 75), status_bg, 2)

    cv2.putText(
        frame,
        f"STATUS: {overall_status}",
        (35, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        status_bg,
        2,
        cv2.LINE_AA
    )

    if closest_in_lane_distance < 900:
        lead_dist_str = f"Lead Obs: {closest_in_lane_distance:.1f} m"
        cv2.putText(frame, lead_dist_str, (35, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return frame, overall_status
