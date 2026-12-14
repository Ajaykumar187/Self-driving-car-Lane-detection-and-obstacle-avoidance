import cv2
import numpy as np
import config

def canny(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, config.GAUSSIAN_KERNEL, 0)
    edges = cv2.Canny(blur, config.CANNY_LOW, config.CANNY_HIGH)
    return edges

def region_of_interest(edges):
    height, width = edges.shape[:2]

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * config.ROI_TOP_X_RIGHT_RATIO), int(height * config.ROI_TOP_Y_RATIO)),
        (int(width * config.ROI_TOP_X_LEFT_RATIO), int(height * config.ROI_TOP_Y_RATIO))
    ]], np.int32)

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)

def make_points(image, line):
    slope, intercept = line
    height = image.shape[0]

    y1 = height
    y2 = int(height * config.ROI_TOP_Y_RATIO)

    if abs(slope) < 1e-4:
        slope = 1e-4

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return np.array([x1, y1, x2, y2])

def average_lines(image, lines):
    left_fit = []
    right_fit = []

    if lines is None:
        return None

    lines = np.asarray(lines).reshape(-1, 1, 4)
    
    for line in lines:
        for x1, y1, x2, y2 in line:
            if abs(x2 - x1) < 5:
                continue

            fit = np.polyfit((x1, x2), (y1, y2), 1)
            slope = fit[0]
            intercept = fit[1]

            if abs(slope) < 0.35 or abs(slope) > 3.5:
                continue

            if slope < 0:
                left_fit.append((slope, intercept))
            else:
                right_fit.append((slope, intercept))

    lane_lines = []

    if len(left_fit) > 0:
        left_avg = np.average(left_fit, axis=0)
        lane_lines.append(make_points(image, left_avg))

    if len(right_fit) > 0:
        right_avg = np.average(right_fit, axis=0)
        lane_lines.append(make_points(image, right_avg))

    return lane_lines if len(lane_lines) > 0 else None

def draw_lane(frame, lanes):
    output = frame.copy()

    if lanes is None:
        return output, None

    points = []

    for lane in lanes:
        x1, y1, x2, y2 = lane
        points.append((x1, y1))
        points.append((x2, y2))

        cv2.line(
            output,
            (x1, y1),
            (x2, y2),
            config.GREEN,
            6,
            cv2.LINE_AA
        )

    if len(points) == 4:
        corridor_polygon = np.array([
            [
                points[0],  
                points[2], 
                points[3],  
                points[1]
            ]
        ], np.int32)

        overlay = output.copy()
        cv2.fillPoly(overlay, corridor_polygon, (0, 200, 80))

        output = cv2.addWeighted(overlay, 0.30, output, 0.70, 0)

        center_x = int((points[0][0] + points[2][0]) / 2)

        cv2.circle(
            output,
            (center_x, frame.shape[0] - 40),
            7,
            config.RED,
            -1,
            cv2.LINE_AA
        )

        return output, center_x

    if len(points) == 2:
        lane_x = points[0][0]
        lane_center = lane_x + 180 if lane_x < frame.shape[1] // 2 else lane_x - 180
        return output, lane_center

    return output, None

def detect_lane(frame):
    edges = canny(frame)
    roi = region_of_interest(edges)
    lines = cv2.HoughLinesP(
        roi,
        config.HOUGH_RHO,
        np.pi / 180,
        config.HOUGH_THRESHOLD,
        minLineLength=config.MIN_LINE_LENGTH,
        maxLineGap=config.MAX_LINE_GAP
    )
    averaged = average_lines(frame, lines)
    return draw_lane(frame, averaged)
