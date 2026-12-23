"""YOLOv8n on the stills, bus.jpg and every tenth frame: Tables XII-XIV, XX, XXI; Figs. 12, 15, 16."""
import hashlib
import platform
from common import *
import torch
import ultralytics
from ultralytics.utils import ASSETS
from object_detection import ObjectDetector
from obstacle_avoidance import check_obstacles
from navigation import navigation_decision

torch.set_num_threads(2)
items = [("still", n, f) for n, f in stills().items()]
items.append(("bus", "bus", utils.resize_frame(cv2.imread(str(ASSETS / "bus.jpg")))))
for v in VIDEOS:
    items += [(v, f"{v}_{i:04d}", f) for i, f in list(enumerate(video(v)))[::10]]

detector = ObjectDetector()
records, shown = [], {}
for source, name, frame in items:
    lane_frame, centre = lane.detect_lane(frame)
    detections = detector.detect(lane_frame)
    output, status = check_obstacles(lane_frame, detections, centre)
    output, advice = navigation_decision(output, centre, detections)
    c = 640 if centre is None else centre
    corridor = any(d["box"][2] >= c - 120 and d["box"][0] <= c + 120 for d in detections)
    records.append({"source": source, "name": name, "centre": centre, "status": status,
                    "advice": advice, "corridor": corridor, "detections": detections})
    shown[name] = output

sweep = []
for threshold in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
    config.CONFIDENCE_THRESHOLD = threshold
    per_frame = [detector.detect(lane.detect_lane(f)[0]) for s, _, f in items if s != "bus"]
    found = [d for dets in per_frame for d in dets]
    sweep.append({"conf": threshold, "detections": len(found), "frames_with": sum(map(bool, per_frame)),
                  "median_d": float(np.median([d["distance"] for d in found])) if found else None,
                  "within_12": sum(d["distance"] <= 12 for d in found)})


def panel(names, filename, cols):
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 2.9 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        show(ax, shown[name], name)
    figure(fig, filename)


panel(["solidWhiteCurve", "solidWhiteRight", "solidYellowCurve"], "fig12_pipeline", 3)
panel([f"solidWhiteRight_{i:04d}" for i in (0, 100, 200)] +
      [f"solidYellowLeft_{i:04d}" for i in (0, 300, 600)], "fig15_video_samples", 3)
panel(["bus"], "fig16_bus", 1)

weights = Path(detector.model.ckpt_path)
save("detections", {"frames": records, "confidence_sweep": sweep})
save("environment", {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
                     "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                     "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                     "processor": platform.processor() or platform.machine()})
