"""
TumourB_ROI.py - automatic region of interest around both kidneys (no ground truth used).
The spine is the largest bright structure near the body's centre line; the kidneys lie on both
sides of it. Two boxes, sized as fractions of the body, are placed beside the spine.
main() uses the ground truth only to report how much of the tumour falls inside the ROI.
"""
import cv2
import numpy as np
import pandas as pd

from TumourB_Load_Normalise import ENHANCED_DIR, OUT_DIR, body_mask, load_gt, read_gray, read_manifest

ROI_DIR = OUT_DIR / "03_roi"

BRIGHT_LEVEL = 235                  # grey level treated as bone
SPINE_MAX_DX = 0.12                 # max distance of spine from centre line (fraction of body width)
BOX_INNER, BOX_OUTER = 0.03, 0.47   # box x-range from spine (fraction of body width)
BOX_TOP, BOX_BOTTOM = 0.35, 0.22    # box y-range around top of spine (fraction of body height)


def find_spine(img, body):
    """Spine centroid (x, y), y of its top edge, and body size (W, H)."""
    ys, xs = np.nonzero(body)
    W, H = xs.max() - xs.min(), ys.max() - ys.min()
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2

    bright = ((img >= BRIGHT_LEVEL) & body).astype(np.uint8)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
    best, best_area = None, 0
    for i in range(1, n):
        x, y = centroids[i]
        if abs(x - cx) < SPINE_MAX_DX * W and y > cy - 0.05 * H and stats[i, cv2.CC_STAT_AREA] > best_area:
            best, best_area = i, stats[i, cv2.CC_STAT_AREA]
    if best is None:                       # fallback: typical spine position
        return (cx, cy + 0.15 * H), cy + 0.15 * H, (W, H)
    return tuple(centroids[best]), stats[best, cv2.CC_STAT_TOP], (W, H)


def kidney_roi(img):
    """Dict: mask, boxes [(x0, x1, y0, y1) left, right], spine (x, y), body, size (W, H)."""
    body = body_mask(img)
    (sx, sy), top, (W, H) = find_spine(img, body)
    rows, cols = img.shape
    boxes = []
    for side in (-1, 1):                   # -1 = image left (patient's right)
        x0, x1 = sorted([int(sx + side * BOX_INNER * W), int(sx + side * BOX_OUTER * W)])
        y0, y1 = int(top - BOX_TOP * H), int(top + BOX_BOTTOM * H)
        boxes.append((max(x0, 0), min(x1, cols), max(y0, 0), min(y1, rows)))
    mask = np.zeros(img.shape, bool)
    for x0, x1, y0, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return {"mask": mask, "boxes": boxes, "spine": (sx, sy), "body": body, "size": (W, H)}


def draw_roi(img, roi):
    """ROI boxes in cyan and spine centre in yellow."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x0, x1, y0, y1 in roi["boxes"]:
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 0), 2)
    cv2.circle(out, tuple(int(v) for v in roi["spine"]), 5, (0, 255, 255), -1)
    return out


def main():
    """Find the search boxes on every slice and save a summary and contact sheet."""
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for _, r in read_manifest().iterrows():
        img = read_gray(ENHANCED_DIR / f"{r['name']}.png")
        roi = kidney_roi(img)
        vis = draw_roi(img, roi)
        rec = {"name": r["name"], "set": r["set"], "tumour_slice": r["tumour_slice"],
               "spine_x": round(roi["spine"][0]), "spine_y": round(roi["spine"][1]),
               "box_left": roi["boxes"][0], "box_right": roi["boxes"][1]}
        if r["tumour_slice"] == 1:         # evaluation only
            gt = load_gt(r["name"])
            rec["tumour_inside_roi_%"] = round(100 * (gt & roi["mask"]).sum() / gt.sum(), 1)
            contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, contours, -1, (0, 255, 0), 1)
        rows.append(rec)
        tile = cv2.resize(vis, (256, 256))
        cv2.putText(tile, r["name"][4:], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(tile)

    df = pd.DataFrame(rows)
    df.to_csv(ROI_DIR / "roi_summary.csv", index=False)
    tum = df[df["tumour_slice"] == 1]
    print(tum.groupby("set")["tumour_inside_roi_%"].describe().round(1).to_string())
    print("Slices with less than 90% of the tumour inside the ROI:")
    print(tum.loc[tum["tumour_inside_roi_%"] < 90, ["name", "set", "tumour_inside_roi_%"]].to_string(index=False))

    while len(tiles) % 8:                  # contact sheet, 8 per row
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imwrite(str(ROI_DIR / "roi_contact_sheet.png"), sheet)
    print("Saved ROI summary and contact sheet to", ROI_DIR)


if __name__ == "__main__":
    main()
