"""Shared helpers for the six experiment scripts. Project modules are imported unchanged."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import utils
import lane_detection as lane

RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Clone https://github.com/udacity/CarND-LaneLines-P1 here (see README.md)
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "CarND-LaneLines-P1"
VIDEOS = ("solidWhiteRight", "solidYellowLeft")


def video(name):
    cap = cv2.VideoCapture(str(DATA / "test_videos" / f"{name}.mp4"))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(utils.resize_frame(frame))
    cap.release()
    if not frames:
        sys.exit(f"No frames for {name}. Pass the Udacity folder as the first argument.")
    return frames


def stills():
    paths = sorted((DATA / "test_images").glob("*.jpg"))
    if not paths:
        sys.exit("No still images found. Pass the Udacity folder as the first argument.")
    return {p.stem: utils.resize_frame(cv2.imread(str(p))) for p in paths}


def lane_lines(frame):
    """Return (Hough segments, averaged lane lines) using the project's own functions."""
    roi = lane.region_of_interest(lane.canny(frame))
    segments = cv2.HoughLinesP(roi, config.HOUGH_RHO, np.pi / 180, config.HOUGH_THRESHOLD,
                               minLineLength=config.MIN_LINE_LENGTH, maxLineGap=config.MAX_LINE_GAP)
    return segments, lane.average_lines(frame, segments)


def series(frames):
    """Lane centre and number of boundaries for each frame."""
    centres, counts = [], []
    for frame in frames:
        _, lines = lane_lines(frame)
        _, centre = lane.draw_lane(frame, lines)
        centres.append(np.nan if centre is None else float(centre))
        counts.append(0 if lines is None else len(lines))
    return np.array(centres), np.array(counts)


def jitter(centres):
    d = np.abs(np.diff(centres))
    return d[~np.isnan(d)]


def save(name, data):
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(f"saved results/{name}.json")


def load(name):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        sys.exit(f"{path.name} is missing. Run the earlier scripts first.")
    return json.loads(path.read_text())


def figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def show(ax, image, title):
    ax.imshow(image if image.ndim == 2 else image[..., ::-1], cmap="gray")
    ax.set_title(title, fontsize=8)
    ax.axis("off")
