"""Horizon, distance cues and calibration: Tables XV-XVIII, XXII, XXIII; Figs. 9, 10. Needs 03."""
from common import *

records = load("detections")["frames"]
cars = [d for r in records if r["source"] != "bus" for d in r["detections"] if d["class_id"] == 2]
f, hcam, rho = config.CAMERA_FOCAL_LENGTH_PX, config.CAMERA_MOUNT_HEIGHT_M, config.ROI_TOP_Y_RATIO
assumed = 720 * rho


def intersection(frame):
    lines = lane_lines(frame)[1]
    if lines is None or len(lines) != 2:
        return None
    (m1, b1), (m2, b2) = [((y2 - y1) / (x2 - x1), y1 - (y2 - y1) / (x2 - x1) * x1) for x1, y1, x2, y2 in lines]
    return m1 * (b2 - b1) / (m1 - m2) + b1


vanishing = {}
for name in VIDEOS:
    rows = [y for y in map(intersection, video(name)[::2]) if y is not None]
    vanishing[name] = {"frames": len(rows), "median": float(np.median(rows)), "p5": float(np.percentile(rows, 5)),
                       "p95": float(np.percentile(rows, 95)), "ratio": float(np.median(rows) / 720)}
# Section VII uses row 410 as the measured horizon
measured = 410.0


def estimates(horizon, focal=f, height=hcam):
    """Fused distance from the project's estimator with temporary constants."""
    config.CAMERA_FOCAL_LENGTH_PX, config.CAMERA_MOUNT_HEIGHT_M, config.ROI_TOP_Y_RATIO = focal, height, horizon / 720
    out = np.array([utils.estimate_distance(d["box"], 2, 720) for d in cars])
    config.CAMERA_FOCAL_LENGTH_PX, config.CAMERA_MOUNT_HEIGHT_M, config.ROI_TOP_Y_RATIO = f, hcam, rho
    return out


h = np.array([max(1, d["height"]) for d in cars])
bottom = np.array([d["box"][3] for d in cars])
d_height = f * 1.52 / h
d_ground = hcam * f / np.maximum(8, bottom - assumed)
d_ground_measured = hcam * f / np.maximum(8, bottom - measured)
shipped, moved = estimates(assumed), estimates(measured)
cues = {"cars": len(cars), "median_height": np.median(d_height), "median_ground": np.median(d_ground),
        "median_ground_measured": np.median(d_ground_measured), "median_fused": np.median(shipped),
        "median_fused_measured": np.median(moved), "floor_pct": 100 * np.mean(bottom - assumed <= 8),
        "over_50_pct": 100 * np.mean(shipped >= 50), "clamped_85_pct": 100 * np.mean(shipped >= 85),
        "height_min": d_height.min(), "height_max": d_height.max()}
cues = {k: float(v) for k, v in cues.items()}

calibration = []
for label, value, args in [("f (px)", 700, (assumed, 700, hcam)), ("f (px)", 820, (assumed,)),
                           ("f (px)", 940, (assumed, 940, hcam)), ("Hcam (m)", 1.10, (assumed, f, 1.10)),
                           ("Hcam (m)", 1.25, (assumed,)), ("Hcam (m)", 1.40, (assumed, f, 1.40)),
                           ("rho", 0.55, (720 * 0.55,)), ("rho", 0.57, (720 * 0.57,)),
                           ("rho", 0.60, (assumed,)), ("rho", 0.62, (720 * 0.62,))]:
    x = estimates(*args)
    calibration.append({"constant": label, "value": value, "median": float(np.median(x)),
                        "share_12_pct": float(100 * np.mean(x <= 12))})


def simulate(z, true_horizon, h_noise=0.0, y_noise=0.0):
    """Box of a 1.52 m car at depth z, passed to the shipped estimator."""
    height = f * 1.52 / z + h_noise
    y2 = true_horizon + f * hcam / z + y_noise
    return utils.estimate_distance((0, y2 - height, 100, y2), 2, 720)


mismatch = [{"horizon": r, **{str(z): simulate(z, r) for z in (8, 15, 25, 40)}}
            for r in (400, 410, 420, 432, 444)]
rng = np.random.default_rng(0)
noise = []
for z in (8, 15, 25, 40):
    hn, yn = rng.normal(0, 0.05 * f * 1.52 / z, 4000), rng.normal(0, 3, 4000)
    x = np.array([simulate(z, assumed, a, b) for a, b in zip(hn, yn)])
    noise.append({"z": z, "mean": float(x.mean()), "sd": float(x.std()),
                  "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))})

speeds = [{"kmh": v, "per_frame": v / 3.6 / load("latency_scenarios")["fps"], "t12": 12 / (v / 3.6),
           "t5": 5 / (v / 3.6), "braking": (v / 3.6) ** 2 / 14} for v in (30, 50, 80, 100)]

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
bins = np.linspace(0, 90, 31)
a.hist(shipped, bins, alpha=0.6, label="shipped horizon"); a.hist(moved, bins, alpha=0.6, label="row 410")
a.set_xlabel("fused distance (m)"); a.legend()
b.scatter(d_height, d_ground, s=10); b.plot([0, 70], [0, 70], "k--")
b.set_xlabel("height cue (m)"); b.set_ylabel("ground cue (m)")
figure(fig, "fig09_cues")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
z = np.linspace(5, 45, 81)
for r in (400, 410, 420, 432, 444):
    x = np.array([simulate(v, r) for v in z])
    axes[0].plot(z, x, label=str(r)); axes[1].plot(z, 100 * (x - z) / z)
axes[0].plot(z, z, "k--"); axes[0].legend(title="true horizon row", fontsize=7)
axes[0].set_ylabel("fused (m)"); axes[1].set_ylabel("relative error (%)")
axes[2].errorbar([n["z"] for n in noise], [n["mean"] for n in noise], [n["sd"] for n in noise], fmt="o")
axes[2].set_ylabel("mean and SD (m)")
for ax in axes:
    ax.set_xlabel("true distance (m)")
figure(fig, "fig10_analytic")
save("distance", {"vanishing": vanishing, "cues": cues, "calibration": calibration,
                  "mismatch": mismatch, "noise": noise, "speeds": speeds})
