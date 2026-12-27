"""Turn the recorded results into LaTeX macros and table bodies. Needs 01-05."""
from common import *

lane_r, sens, det, lat, dist = (load(n) for n in
                                ("lane", "sensitivity", "detections", "latency_scenarios", "distance"))


def fmt(x, places=1):
    return "--" if x is None else f"{x:.{places}f}" if isinstance(x, float) else str(x).replace("_", r"\_")


def table(name, rows):
    text = "".join(" & ".join(fmt(c) for c in row) + r" \\" + "\n" for row in rows)
    (RESULTS / "tables" / f"{name}.tex").write_text(text)


(RESULTS / "tables").mkdir(exist_ok=True)
V = lane_r["videos"]
table("III", [[s["image"], s["lines"], s["centre"], s["error"], s["segments"]] for s in lane_r["stills"]])
table("IV", [[s] + [V[v]["latency"][s][k] for v in VIDEOS for k in ("mean", "p95")]
             for s in V[VIDEOS[0]]["latency"]])
table("V", [[v, V[v]["left_pct"], V[v]["straight_pct"], V[v]["right_pct"]] for v in VIDEOS])
table("VI", [[v] + [V[v][k] for k in ("frames", "both", "centre_mean", "centre_sd", "jitter_mean",
                                      "jitter_p95", "jitter_max", "jumps_over_50")] for v in VIDEOS])
for roman, key in zip(("VII", "VIII", "IX", "X", "XI"),
                      ("hough_threshold", "canny", "roi_ratio", "max_gap", "min_length")):
    table(roman, [[str(r["value"])] + [c for v in VIDEOS for c in
                  (f'{r[v]["both"]:.2f}', r[v]["jitter"], r[v]["dev"])] for r in sens[key]])

frames = det["frames"]
road = [r for r in frames if r["source"] != "bus"]
everything = [d for r in frames for d in r["detections"]]
by_class = {}
for d in everything:
    by_class.setdefault(d["class_name"], []).append(d["confidence"])
table("XII", [[c, len(x), f"{np.mean(x):.2f}", f"{min(x):.2f}"]
              for c, x in sorted(by_class.items(), key=lambda kv: -len(kv[1]))])
rows = []
for source in ("still",) + VIDEOS:
    r = [x for x in road if x["source"] == source]
    d = [y for x in r for y in x["detections"]]
    rows.append([source, len(r), sum(bool(x["detections"]) for x in r), len(d), len(d) / len(r),
                 float(np.median([y["distance"] for y in d])) if d else None,
                 f'{np.mean([y["confidence"] for y in d]):.2f}' if d else None])
table("XIII", rows)
table("XIV", [[f'{r["conf"]:.2f}', r["detections"], r["frames_with"], r["median_d"], r["within_12"]]
              for r in det["confidence_sweep"]])
table("XV", [[m["horizon"]] + [m[z] for z in ("8", "15", "25", "40")] for m in dist["mismatch"]])
table("XVI", [[v, x["frames"], x["median"], x["p5"], x["p95"], f'{x["ratio"]:.3f}']
              for v, x in dist["vanishing"].items()])
table("XVII", [[k, v] for k, v in dist["cues"].items()])
table("XVIII", [[n["z"], n["mean"], f'{n["sd"]:.2f}', n["p5"], n["p95"]] for n in dist["noise"]])
table("XIX", [[r["stage"], f'{r["mean"]:.2f}', f'{r["median"]:.2f}', f'{r["p95"]:.2f}'] for r in lat["latency"]])
statuses, advice = [r["status"] for r in road], [r["advice"] for r in road]
table("XX", [[k, statuses.count(k)] for k in ("SAFE", "SLOW DOWN", "BRAKE")] +
            [[k, advice.count(k)] for k in ("GO STRAIGHT", "TURN RIGHT", "TURN LEFT",
                                            "CHANGE LANE LEFT", "CHANGE LANE RIGHT", "BRAKE")] +
            [["Corridor detection", sum(r["corridor"] for r in road)]])
table("XXI", [[r["name"], len(r["detections"]),
               " ".join(f'({d["confidence"]:.2f}, {d["distance"]})' for d in r["detections"]) or "--"]
              for r in frames if r["source"] == "still"])
table("XXII", [[c["constant"], f'{c["value"]:g}', c["median"], c["share_12_pct"]] for c in dist["calibration"]])
table("XXIII", [[s["kmh"], f'{s["per_frame"]:.2f}', f'{s["t12"]:.2f}', f'{s["t5"]:.2f}', s["braking"]]
                for s in dist["speeds"]])
table("XXV", [[s["scenario"], str(tuple(s["box"])), s["distance"], s["status"], s["advice"]]
              for s in lat["scenarios"]])

total = float(np.mean([V[v]["latency_total"] for v in VIDEOS]))
macros = {
    "VideoFrames": str(sum(V[v]["frames"] for v in VIDEOS)), "BothFrames": str(sum(V[v]["both"] for v in VIDEOS)),
    "LaneMs": f"{total:.1f}", "LaneFps": f"{1000 / total:.0f}", "PipelineFps": f'{lat["fps"]:.1f}',
    "Detections": str(len(everything)), "CarDetections": f'{dist["cues"]["cars"]:.0f}',
    "GroundMedian": f'{dist["cues"]["median_ground"]:.1f}', "HeightMedian": f'{dist["cues"]["median_height"]:.1f}',
    "FusedMedian": f'{dist["cues"]["median_fused"]:.1f}', "FloorPct": f'{dist["cues"]["floor_pct"]:.0f}',
}
(RESULTS / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
print(macros)
