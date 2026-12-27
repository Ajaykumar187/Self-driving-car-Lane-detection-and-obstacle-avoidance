"""Latency, injected scenarios and decision map: Tables XIX, XXV; Figs. 11, 13, 14."""
import time
from common import *
import torch
from object_detection import ObjectDetector
from obstacle_avoidance import check_obstacles
from navigation import navigation_decision

torch.set_num_threads(2)
yellow = video("solidYellowLeft")
detector = ObjectDetector()


def one(frame):
    t = [time.perf_counter()]
    lane_frame, centre = lane.detect_lane(frame); t.append(time.perf_counter())
    detections = detector.detect(lane_frame); t.append(time.perf_counter())
    output, _ = check_obstacles(lane_frame, detections, centre); t.append(time.perf_counter())
    navigation_decision(output, centre, detections); t.append(time.perf_counter())
    return np.diff(t) * 1000


sample = yellow[::8][:80]
for frame in sample[:5]:
    one(frame)
ms = np.array([one(f) for f in sample])
names = ["Lane detection", "YOLOv8n detect + distance", "Obstacle avoidance + HUD", "Navigation advisory + HUD"]
columns = {**{n: ms[:, i] for i, n in enumerate(names)}, "End-to-end": ms.sum(axis=1)}
latency = [{"stage": n, "mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95))}
           for n, x in columns.items()]
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(names[::-1], [r["mean"] for r in latency[:4]][::-1]); ax.set_xlabel("mean ms")
figure(fig, "fig11_latency")

frame, centre = lane.detect_lane(yellow[300])
boxes = [("car far, in corridor", 2, (-35, 452, 35, 500)), ("car mid, left of centre", 2, (-150, 420, -30, 520)),
         ("car mid, right of centre", 2, (10, 440, 140, 540)), ("car near, in corridor", 2, (-100, 380, 100, 560)),
         ("pedestrian near", 0, (-30, 430, 30, 600)), ("truck beside lane", 7, (250, 330, 450, 560))]
scenarios, panels = [], []


def obj(box, class_id, distance):
    return {"class_id": class_id, "class_name": config.CLASS_REAL_HEIGHTS[class_id]["name"], "confidence": 1.0,
            "box": box, "center": utils.object_center(box), "distance": distance}


for label, class_id, (dx1, y1, dx2, y2) in boxes:
    box = (centre + dx1, y1, centre + dx2, y2)
    d = obj(box, class_id, utils.estimate_distance(box, class_id, 720))
    output, status = check_obstacles(frame.copy(), [d], centre)
    output, advice = navigation_decision(output, centre, [d])
    scenarios.append({"scenario": label, "box": box, "distance": d["distance"], "status": status, "advice": advice})
    panels.append((label, output))
fig, axes = plt.subplots(2, 3, figsize=(15, 6))
for ax, (label, image) in zip(axes.flat, panels):
    show(ax, image, label)
figure(fig, "fig13_injected")

offsets, distances = np.arange(-300, 301, 10), np.arange(2, 30.5, 0.5)
codes = ["GO STRAIGHT", "CHANGE LANE LEFT", "CHANGE LANE RIGHT", "BRAKE"]
grid = np.zeros((len(distances), len(offsets)))
for i, z in enumerate(distances):
    for k, off in enumerate(offsets):
        cx = 640 + int(off)
        d = obj((cx - 40, 440, cx + 40, 520), 2, float(z))
        grid[i, k] = codes.index(navigation_decision(np.zeros((720, 1280, 3), np.uint8), 640, [d])[1])
fig, ax = plt.subplots(figsize=(7, 4))
mesh = ax.pcolormesh(offsets, distances, grid, cmap=plt.get_cmap("viridis", 4), vmin=-0.5, vmax=3.5, shading="auto")
bar = fig.colorbar(mesh, ticks=range(4)); bar.ax.set_yticklabels(codes, fontsize=7)
ax.set_xlabel("lateral offset (px)"); ax.set_ylabel("distance (m)")
figure(fig, "fig14_decision_map")
save("latency_scenarios", {"latency": latency, "fps": 1000 / latency[-1]["mean"], "frames": len(sample),
                           "scenario_lane_centre": centre, "scenarios": scenarios})
