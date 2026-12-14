import sys
import os
import cv2
import config
from lane_detection import detect_lane
from object_detection import ObjectDetector
from obstacle_avoidance import check_obstacles
from utils import calculate_fps, draw_text, resize_frame
from navigation import navigation_decision

def main():
    video_source = sys.argv[1] if len(sys.argv) > 1 else config.VIDEO_PATH

    print("=" * 70)
    print("SELF-DRIVING CAR ADAS PERCEPTION SYSTEM")
    print("Lane Detection & Obstacle Avoidance with Monocular Distance Estimation")
    print(f"Target Video Source: {video_source}")
    print("=" * 70)

    try:
        detector = ObjectDetector()
    except Exception as e:
        print(f"Warning: Could not initialize YOLO detector: {e}")
        detector = None

    if str(video_source).strip() in ["0", "1"]:
        video_source = int(video_source)

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Unable to open video source: {video_source}")
        print("Tip: Provide a valid video path or use 'python main.py 0' for webcam.")
        return

    is_paused = False

    while True:
        if not is_paused:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("Video stream finished or disconnected. Looping video...")
                if isinstance(video_source, str) and os.path.exists(video_source):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            frame = resize_frame(frame, 1280)

            lane_frame, lane_center = detect_lane(frame)

            if detector is not None:
                detections = detector.detect(lane_frame)
            else:
                detections = []

            output_frame, status = check_obstacles(
                lane_frame,
                detections,
                lane_center
            )

            output_frame, direction = navigation_decision(
                output_frame,
                lane_center,
                detections
            )

            fps = calculate_fps()
            draw_text(
                output_frame,
                f"FPS: {fps} (CPU)",
                (20, 180),
                text_color=(0, 255, 255),
                bg_color=(25, 25, 25),
                scale=0.55
            )

            detected_count = len(detections)
            draw_text(
                output_frame,
                f"Obstacles Tracked: {detected_count}",
                (20, 210),
                text_color=(255, 255, 255),
                bg_color=(25, 25, 25),
                scale=0.50
            )

            cv2.imshow("ADAS Prototype - Lane & Obstacle Avoidance", output_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("User requested exit ('q' key pressed).")
            break
        elif key == ord("p"):
            is_paused = not is_paused
            print(f"Playback {'paused' if is_paused else 'resumed'}.")
        elif key == ord("s"):
            screenshot_path = "adas_screenshot.jpg"
            cv2.imwrite(screenshot_path, output_frame)
            print(f"Saved screenshot: {screenshot_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("ADAS Perception System cleanly terminated.")

if __name__ == "__main__":
    main()
