"""Check rigid outlet-strip position in first frames of replug episodes 0–69.

Measure image-space translation and rotation of the exposed white strip below
the charger. Register tabletop marks first, independently in both static views.
The flexible cable and black charger are outside the fitted regions.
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
    "static_left": {"marks": [(743, 377, 788, 407), (888, 375, 934, 411)],
                    "strip": (765, 300, 907, 450)},
    "static_right": {"marks": [(504, 377, 549, 407), (639, 375, 686, 411)],
                     "strip": (525, 300, 653, 450)},
}


def main():
    records, aligned_images = [], {}
    for view, regions in VIEWS.items():
        reference = cv2.imread(str(AUDIT / f"observation.images.{view}/episode_000000.png"), 0)
        x0, y0, x1, y1 = regions["strip"]
        template = reference[y0:y1, x0:x1]
        center = np.array([(x1-x0)/2, (y1-y0)/2])
        for episode in range(70):
            image = cv2.imread(str(AUDIT / f"observation.images.{view}/episode_{episode:06d}.png"))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            translations, correlations = [], []
            for a, b, c, d in regions["marks"]:
                scores = cv2.matchTemplate(gray[b-40:d+40, a-60:c+60], reference[b:d, a:c], cv2.TM_CCOEFF_NORMED)
                _, score, _, pos = cv2.minMaxLoc(scores)
                translations.append((pos[0]-60, pos[1]-40)); correlations.append(score)
            dx, dy = np.mean(translations, axis=0)
            if min(correlations) < .8:
                raise ValueError(f"Unreliable table alignment: {view}, {episode}")
            aligned = cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                                     (image.shape[1], image.shape[0]))
            current = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
            correlation, warp = cv2.findTransformECC(
                template, current, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-6), None, 5,
            )
            if correlation < .95:
                raise ValueError(f"Unreliable strip fit: {view}, {episode}, {correlation}")
            shift = warp[:, :2] @ center + warp[:, 2] - center
            record = {
                "episode_index": episode, "camera": view,
                "table_dx_px": float(dx), "table_dy_px": float(dy),
                "table_min_correlation": float(min(correlations)),
                "strip_dx_px": float(shift[0]), "strip_dy_px": float(shift[1]),
                "strip_displacement_px": float(np.linalg.norm(shift)),
                "strip_rotation_deg": float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))),
                "strip_fit_correlation": float(correlation),
            }
            records.append(record); aligned_images[view, episode] = aligned
            Image.fromarray(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)).crop(regions["strip"]).save(
                SITE / "assets" / view / f"{episode:03d}-strip.webp", lossless=True)
    with (AUDIT / "outlet_strip_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    summary = {
        "dataset": "dfc/replug", "episode_range_inclusive": [0, 69], "reference_episode": 0,
        "regions_xyxy": VIEWS,
        "method": "Two tabletop-mark translations averaged per image, then Euclidean ECC fit of exposed rigid outlet-strip body below the charger; displacement is at ROI center.",
        "excluded": ["black charger", "flexible cable"],
        "limits": "First frames only. 2D image-space fit, not calibrated millimeters or full 3D pose. Small residuals include registration, perspective, illumination and compression effects.",
        "views": {},
    }
    for view in VIEWS:
        rows = [r for r in records if r["camera"] == view]
        summary["views"][view] = {
            "max_displacement_px": max(r["strip_displacement_px"] for r in rows),
            "max_abs_rotation_deg": max(abs(r["strip_rotation_deg"]) for r in rows),
            "min_fit_correlation": min(r["strip_fit_correlation"] for r in rows),
        }
    (AUDIT / "outlet_strip_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    data_file = SITE / "data.js"
    demos = json.loads(data_file.read_text().removeprefix("window.DEMOS = ").rstrip(";\n"))
    for demo in demos:
        demo["strip"] = {
            row["camera"]: {"displacement": round(row["strip_displacement_px"], 3),
                             "rotation": round(row["strip_rotation_deg"], 3)}
            for row in records if row["episode_index"] == demo["episode"]
        }
    data_file.write_text("window.DEMOS = "+json.dumps(demos, separators=(",", ":"))+";\n")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    sheet = Image.new("RGB", (5*300, 2*365+45), "#161a20")
    draw = ImageDraw.Draw(sheet)
    for row_index, (view, regions) in enumerate(VIEWS.items()):
        ref = cv2.cvtColor(aligned_images[view, 0], cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = regions["strip"]
        edges = cv2.Canny(ref[y0:y1, x0:x1], 60, 140)
        for col, episode in enumerate((0, 34, 38, 39, 69)):
            image = aligned_images[view, episode][y0:y1, x0:x1].copy()
            image[edges > 0] = (255, 255, 0)
            crop = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            x, y = col*300, row_index*365
            sheet.paste(crop.resize((crop.width*2, crop.height*2)), (x, y+55))
            r = next(r for r in records if r["camera"] == view and r["episode_index"] == episode)
            draw.text((x+8, y+5), f"{view} · Episode {episode:03d}", font=font, fill="white")
            draw.text((x+8, y+29), f"{r['strip_displacement_px']:.2f} px · {r['strip_rotation_deg']:+.2f}°", font=font, fill="white")
    draw.text((12, 742), "Cyan: episode 000 edges. Images aligned to tabletop marks only. Flexible cable and charger excluded.", font=font, fill="white")
    sheet.save(AUDIT / "outlet_strip_comparison.png")
    print(json.dumps(summary["views"], indent=2))


if __name__ == "__main__":
    main()
