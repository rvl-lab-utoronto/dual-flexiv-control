"""Compare visible cable centerlines in first frames of replug episodes 0–69.

Registers each view using two nearby tabletop markings, then estimates the
bright cable centerline at image rows 85–200. Reports horizontal image-space
differences from episode 0; this is not calibrated 3D pose or a pass/fail test.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs/replug_first_frame_audit"
SITE = ROOT / "sites/replug-first-frames/dist"
VIEWS = {
    "static_left": {
        "marks": [(743, 377, 788, 407), (888, 375, 934, 411)],
        "search": (720, 840), "crop": (700, 50, 850, 220),
    },
    "static_right": {
        "marks": [(504, 377, 549, 407), (639, 375, 686, 411)],
        "search": (555, 640), "crop": (535, 50, 665, 220),
    },
}


def centerline(gray, x_bounds):
    centers, widths = [], []
    for y in range(85, 201):
        line = gray[y, x_bounds[0]:x_bounds[1]].astype(float)
        threshold = (np.percentile(line, 30) + line.max()) / 2
        hits = np.flatnonzero(line > threshold)
        groups = np.split(hits, np.where(np.diff(hits) > 1)[0] + 1)
        group = max(groups, key=len)
        if not 5 <= len(group) <= 25:
            raise ValueError(f"Unreliable cable segmentation at row {y}")
        centers.append(x_bounds[0] + (group[0] + group[-1]) / 2)
        widths.append(len(group))
    return np.array(centers), np.array(widths)


def main():
    records, curves = [], {}
    all_aligned = {}
    for view, settings in VIEWS.items():
        reference = cv2.imread(str(AUDIT / f"observation.images.{view}/episode_000000.png"), 0)
        reference_curve, _ = centerline(reference, settings["search"])
        curves[view] = []
        for episode in range(70):
            image = cv2.imread(str(AUDIT / f"observation.images.{view}/episode_{episode:06d}.png"))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            shifts, correlations = [], []
            for x0, y0, x1, y1 in settings["marks"]:
                scores = cv2.matchTemplate(gray[y0-40:y1+40, x0-60:x1+60],
                                           reference[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
                _, score, _, position = cv2.minMaxLoc(scores)
                shifts.append((position[0]-60, position[1]-40))
                correlations.append(score)
            dx, dy = np.mean(shifts, axis=0)
            if min(correlations) < 0.8:
                raise ValueError(f"Unreliable table alignment: {episode}, {view}")
            aligned = cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                                     (image.shape[1], image.shape[0]))
            curve, widths = centerline(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), settings["search"])
            difference = curve-reference_curve
            row = {
                "episode_index": episode, "camera": view,
                "table_dx_px": float(dx), "table_dy_px": float(dy),
                "table_min_correlation": float(min(correlations)),
                "cable_rms_horizontal_px": float(np.sqrt(np.mean(difference**2))),
                "cable_max_horizontal_px": float(np.max(np.abs(difference))),
                "upper_segment_mean_dx_px": float(np.mean(difference[:10])),
                "lower_segment_mean_dx_px": float(np.mean(difference[-10:])),
                "cable_median_width_px": float(np.median(widths)),
            }
            records.append(row)
            curves[view].append({"episode": episode, "x": curve.tolist()})
            all_aligned[view, episode] = aligned
            destination = SITE / "assets" / view / f"{episode:03d}-cable.webp"
            Image.fromarray(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)).crop(settings["crop"]).save(destination, lossless=True)
    with (AUDIT / "cable_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    summary = {
        "episodes": [0, 69], "reference_episode": 0, "sample_rows_inclusive": [85, 200],
        "method": "Horizontal cable centerline differences after mean translation from two tabletop marks, independently in each static view.",
        "limits": "Visible segment in initial frames only; no calibrated physical distance, full 3D pose, hidden cable, or within-demo motion verification. Translation cannot fully remove perspective changes. No acceptance tolerance supplied.",
        "regions": VIEWS,
        "views": {},
    }
    for view in VIEWS:
        rows = [r for r in records if r["camera"] == view]
        worst = max(rows, key=lambda r: r["cable_rms_horizontal_px"])
        summary["views"][view] = {
            "max_horizontal_px": max(r["cable_max_horizontal_px"] for r in rows),
            "median_episode_rms_px": float(np.median([r["cable_rms_horizontal_px"] for r in rows])),
            "worst_rms_episode": worst,
            "max_lower_segment_mean_shift_px": max(abs(r["lower_segment_mean_dx_px"]) for r in rows),
        }
    (AUDIT / "cable_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (AUDIT / "cable_centerlines.json").write_text(json.dumps(curves)+"\n")
    data_file = SITE / "data.js"
    demos = json.loads(data_file.read_text().removeprefix("window.DEMOS = ").rstrip(";\n"))
    for demo in demos:
        demo["cable"] = {
            row["camera"]: {"rms": round(row["cable_rms_horizontal_px"], 2),
                             "max": round(row["cable_max_horizontal_px"], 2)}
            for row in records if row["episode_index"] == demo["episode"]
        }
    data_file.write_text("window.DEMOS = "+json.dumps(demos, separators=(",", ":"))+";\n")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    sheet = Image.new("RGB", (5*300, 2*400+50), "#161a20")
    draw = ImageDraw.Draw(sheet)
    for row_index, (view, settings) in enumerate(VIEWS.items()):
        ref_curve = np.array(curves[view][0]["x"])
        for col, episode in enumerate((0, 16, 38, 62, 69)):
            image = all_aligned[view, episode].copy()
            for line, color in [(ref_curve, (255, 255, 0)),
                                (np.array(curves[view][episode]["x"]), (255, 0, 255))]:
                pts = np.array([(round(x), y) for y, x in zip(range(85, 201), line)], np.int32)
                cv2.polylines(image, [pts], False, color, 1, cv2.LINE_AA)
            crop = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).crop(settings["crop"])
            crop = crop.resize((crop.width*2, crop.height*2))
            x, y = col*300, row_index*400
            sheet.paste(crop, (x, y+55))
            measurement = next(r for r in records if r["camera"] == view and r["episode_index"] == episode)
            draw.text((x+8, y+5), f"{view} · Episode {episode:03d}", font=font, fill="white")
            draw.text((x+8, y+29), f"Max difference: {measurement['cable_max_horizontal_px']:.1f} px", font=font, fill="white")
    draw.text((12, 812), "Cyan: episode 000 centerline   |   Magenta: selected episode   |   Table aligned, 2× display scale", font=font, fill="white")
    sheet.save(AUDIT / "cable_comparison.png")
    print(json.dumps(summary["views"], indent=2))


if __name__ == "__main__":
    main()
