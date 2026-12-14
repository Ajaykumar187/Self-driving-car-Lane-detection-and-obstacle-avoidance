from ultralytics import YOLO
import config
from utils import estimate_distance, object_center

class ObjectDetector:
    def __init__(self):
        print(f"Loading YOLOv8 model: {config.YOLO_MODEL}...")
        self.model = YOLO(config.YOLO_MODEL)
        print("YOLOv8 Nano ready for inference.")

    def detect(self, frame):
        frame_height, frame_width = frame.shape[:2]
        results = self.model(frame, verbose=False)

        detections = []

        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])

                if confidence < config.CONFIDENCE_THRESHOLD:
                    continue

                class_id = int(box.cls[0])

                if class_id not in config.TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                x1 = max(0, min(frame_width - 1, x1))
                y1 = max(0, min(frame_height - 1, y1))
                x2 = max(0, min(frame_width - 1, x2))
                y2 = max(0, min(frame_height - 1, y2))

                width = x2 - x1
                height = y2 - y1

                distance = estimate_distance((x1, y1, x2, y2), class_id, frame_height)

                cx, cy = object_center((x1, y1, x2, y2))

                detections.append({
                    "class_id": class_id,
                    "class_name": self.model.names.get(class_id, f"obj_{class_id}"),
                    "confidence": round(confidence, 2),
                    "box": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "width": width,
                    "height": height,
                    "distance": distance
                })

        detections.sort(key=lambda d: d["distance"] if d["distance"] is not None else 999)

        return detections
