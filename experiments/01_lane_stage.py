"""Lane stage on all frames and stills: Tables III, IV, V, VI; Figs. 2, 3, 6, 8."""
import time
from common import *

out = {"stills": [], "videos": {}}
images = stills()
fig, axes = plt.subplots(2, 3, figsize=(12, 5))
for ax, (name, frame) in zip(axes.flat, images.items()):
    segments, lines = lane_lines(frame)
    drawn, centre = lane.draw_lane(frame, lines)
    out["stills"].append({"image": name, "lines": 0 if lines is None else len(lines), "centre": centre,
                          "error": None if centre is None else centre - 640,
                          "segments": 0 if segments is None else len(segments)})
    show(ax, drawn, f"{name}: xc={centre}")
figure(fig, "fig08_stills")


def timed(frame):
    t = [time.perf_counter()]
    edges = lane.canny(frame); t.append(time.perf_counter())
    roi = lane.region_of_interest(edges); t.append(time.perf_counter())
    segments = cv2.HoughLinesP(roi, config.HOUGH_RHO, np.pi / 180, config.HOUGH_THRESHOLD,
                               minLineLength=config.MIN_LINE_LENGTH, maxLineGap=config.MAX_LINE_GAP)
    t.append(time.perf_counter())
    lines = lane.average_lines(frame, segments); t.append(time.perf_counter())
    lane.draw_lane(frame, lines); t.append(time.perf_counter())
    return np.diff(t) * 1000


stages = ["Gray+Blur+Canny", "ROI mask", "HoughLinesP", "Slope split + polyfit", "Overlay + centre"]
fig2, axes2 = plt.subplots(2, 2, figsize=(11, 5))
for col, name in enumerate(VIDEOS):
    frames = video(name)
    centres, counts = series(frames)
    ms = np.array([timed(f) for f in frames])
    j = jitter(centres)
    error = centres - 640
    out["videos"][name] = {
        "frames": len(frames), "both": int((counts == 2).sum()),
        "centre_mean": np.nanmean(centres), "centre_sd": np.nanstd(centres), "error_mean": np.nanmean(error),
        "jitter_mean": j.mean(), "jitter_p95": np.percentile(j, 95), "jitter_max": j.max(),
        "jumps_over_50": int((j > 50).sum()),
        "left_pct": 100 * np.mean(error < -35), "right_pct": 100 * np.mean(error > 35),
        "straight_pct": 100 * np.mean(~(np.abs(error) > 35)),
        "latency": {s: {"mean": ms[:, i].mean(), "p95": np.percentile(ms[:, i], 95)} for i, s in enumerate(stages)},
        "latency_total": ms.sum(axis=1).mean(),
    }
    axes2[0, col].plot(centres); axes2[0, col].axhline(640, ls="--", c="k"); axes2[0, col].set_title(name)
    axes2[1, col].plot(counts); axes2[1, col].set_ylim(0, 2.5); axes2[1, col].set_xlabel("frame")
axes2[0, 0].set_ylabel("lane centre (px)"); axes2[1, 0].set_ylabel("boundaries")
figure(fig2, "fig02_centre_series")

fig6, ax = plt.subplots(figsize=(8, 3.5))
for i, name in enumerate(VIDEOS):
    ax.bar(np.arange(5) + 0.4 * i, [out["videos"][name]["latency"][s]["mean"] for s in stages], 0.4, label=name)
ax.set_xticks(np.arange(5) + 0.2, stages, fontsize=8); ax.set_ylabel("ms"); ax.legend()
figure(fig6, "fig06_lane_latency")

examples = [images["solidWhiteRight"], images["solidYellowCurve"], images["whiteCarLaneSwitch"]]
fig3, axes3 = plt.subplots(3, 5, figsize=(16, 6))
for row, frame in zip(axes3, examples):
    edges = lane.canny(frame)
    roi = lane.region_of_interest(edges)
    segments, lines = lane_lines(frame)
    raw = frame.copy()
    for x1, y1, x2, y2 in np.asarray([] if segments is None else segments).reshape(-1, 4):
        cv2.line(raw, (int(x1), int(y1)), (int(x2), int(y2)), config.RED, 3)
    for ax, image, title in zip(row, [frame, edges, roi, raw, lane.draw_lane(frame, lines)[0]],
                                ["(a) input", "(b) Canny", "(c) ROI", "(d) Hough", "(e) overlay"]):
        show(ax, image, title)
figure(fig3, "fig03_lane_stages")
for v in out["videos"].values():
    for k, x in v.items():
        if isinstance(x, np.floating):
            v[k] = float(x)
save("lane", out)
