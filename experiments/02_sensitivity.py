"""Sensitivity to the lane constants, every third frame: Tables VII-XI; Figs. 4, 5, 7."""
from common import *

frames = {v: video(v)[::3] for v in VIDEOS}
SWEEPS = {
    "hough_threshold": (("HOUGH_THRESHOLD",), [20, 40, 60, 80, 100, 140, 200], 80),
    "canny": (("CANNY_LOW", "CANNY_HIGH"), [(30, 90), (50, 150), (80, 200), (100, 250), (150, 300)], (50, 150)),
    "roi_ratio": (("ROI_TOP_Y_RATIO",), [0.50, 0.55, 0.60, 0.65, 0.70], 0.60),
    "max_gap": (("MAX_LINE_GAP",), [10, 40, 80, 120, 200], 120),
    "min_length": (("MIN_LINE_LENGTH",), [10, 25, 40, 80, 150], 40),
}
baseline = {v: series(f)[0] for v, f in frames.items()}


def run(settings):
    """Apply constants, measure both videos, restore."""
    old = {k: getattr(config, k) for k in settings}
    for k, value in settings.items():
        setattr(config, k, value)
    out, worst, largest = {}, None, -1.0
    for name, f in frames.items():
        centres, counts = series(f)
        dev = np.abs(centres - baseline[name])
        j = jitter(centres)
        out[name] = {"both": float(np.mean(counts == 2)),
                     "jitter": float(j.mean()) if j.size else None,
                     "dev": float(np.nanmean(dev)) if np.isfinite(dev).any() else None}
        # keep the frame whose centre moved furthest from the shipped result
        filled = np.nan_to_num(dev, nan=-1)
        if filled.max() > largest:
            largest = filled.max()
            frame = f[int(filled.argmax())]
            worst = lane.draw_lane(frame, lane_lines(frame)[1])
    for k, value in old.items():
        setattr(config, k, value)
    return out, worst


tables, failing = {}, []
fig4, axes = plt.subplots(1, 5, figsize=(18, 3.2))
for ax, (table, (keys, values, shipped)) in zip(axes, SWEEPS.items()):
    rows = []
    for value in values:
        parts = value if isinstance(value, tuple) else (value,)
        result, worst = run(dict(zip(keys, parts)))
        rows.append({"value": value, "shipped": value == shipped, **result})
        if worst and min(r["both"] for r in result.values()) < 1:
            failing.append((f"{table}={value}", worst))
        print(table, value, {v: round(r["both"], 2) for v, r in result.items()})
    tables[table] = rows
    x = [str(v) for v in values]
    twin = ax.twinx()
    for name, style in zip(VIDEOS, ("-o", "--s")):
        ax.plot(x, [r[name]["both"] for r in rows], style, label=name)
        twin.plot(x, [r[name]["jitter"] for r in rows], style, c="grey")
    ax.set_title(table); ax.set_ylim(0, 1.05); ax.tick_params(axis="x", labelsize=7)
axes[0].set_ylabel("both-lines rate"); axes[0].legend(fontsize=7)
figure(fig4, "fig04_sweeps")

_, shipped_view = run({})
panels = [("shipped", shipped_view)] + failing
cols = 4
fig5, axes = plt.subplots(int(np.ceil(len(panels) / cols)), cols, figsize=(14, 2.4 * np.ceil(len(panels) / cols)))
for ax in np.ravel(axes):
    ax.axis("off")
for ax, (title, (image, centre)) in zip(np.ravel(axes), panels):
    show(ax, image, f"{title}: xc={centre}")
figure(fig5, "fig05_worst_frames")

ratios, thresholds = [0.50, 0.55, 0.60, 0.65, 0.70], [40, 60, 80, 100, 140]
grid = {v: np.zeros((len(ratios), len(thresholds))) for v in VIDEOS}
for i, ratio in enumerate(ratios):
    for k, threshold in enumerate(thresholds):
        result, _ = run({"ROI_TOP_Y_RATIO": ratio, "HOUGH_THRESHOLD": threshold})
        for v in VIDEOS:
            grid[v][i, k] = result[v]["both"]
fig7, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, v in zip(axes, VIDEOS):
    ax.imshow(grid[v], vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(5), thresholds); ax.set_yticks(range(5), ratios)
    ax.set_xlabel("Hough threshold"); ax.set_ylabel("ROI apex ratio"); ax.set_title(v)
    for (i, k), value in np.ndenumerate(grid[v]):
        ax.text(k, i, f"{value:.2f}", ha="center", va="center", color="black" if value > 0.6 else "white")
figure(fig7, "fig07_grid")
tables["grid"] = {"ratios": ratios, "thresholds": thresholds, **{v: grid[v].tolist() for v in VIDEOS}}
save("sensitivity", tables)
