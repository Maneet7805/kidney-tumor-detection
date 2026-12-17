"""Tumour B (Stephie): anisotropic diffusion, watershed vs adaptive threshold. No classifier uploaded yet.

Their loader reads the volumes mirrored (patient's right on the image's left), so slices are flipped
into their view before their code runs and flipped back after."""
import csv

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from .common import (DATA, MEMBERS, bar, data, feature_page, hist, img, item, page, phase1_pages, scores, table, grey_table)
import TumourB_Load_Normalise as load
import TumourB_Phase1 as p1
import TumourB_Phase2 as p2
import TumourB_Phase3 as p3
import TumourB_ROI as roi

NAME = "Tumour B (Stephie)"
ORGAN = "tumour"
HOME = MEMBERS / "tumourB"
flip = np.fliplr


def _load(path):
    def read():
        with np.load(path) as d:
            return data(flip(d["original"]), flip(d["kidney"]), flip(d["tumor"]),
                        limits=(float(d["low"]), float(d["high"])))
    return read


def items():
    """Slices cached by extract_tumourB.py, in the order of their list. Missing cases are simply not listed."""
    found = []
    with open(HOME / "TumourB_Selected_Slices.csv", newline="") as f:
        for row in csv.DictReader(f):
            for z in row["slices"].split():
                path = DATA / "tumourB" / f"case_{int(row['case']):05d}_z{int(z):03d}.npz"
                if path.exists():
                    found.append(item(path.stem, row["set"], _load(path)))
    return sorted(found, key=lambda i: i["split"] != "test")


def _grey(d):
    """Their view. Their limits come from the whole patient; for someone else's slice only the slice is known."""
    raw = flip(d["raw"])
    if d.get("limits"):
        low, high = d["limits"]
    else:
        sample = raw[raw > raw.min()]
        low, high = np.percentile(sample[sample > load.threshold_otsu(sample[::7])], (1, 99))
    return load.normalize_image(raw, low, high), low, high


def segment(d):
    return flip(p2.segment(_grey(d)[0]))


def _dice_iou(mask, truth):
    return float(p2.dice(mask, truth)), float(p2.iou(mask, truth))


def pages(d):
    grey, low, high = _grey(d)                        # their view
    truth = None if d["tumor"] is None else flip(d["tumor"])
    kidney = None if d["kidney"] is None else flip(d["kidney"])
    outputs = p1.run_phase1(grey)
    both = truth is not None and kidney is not None
    cnr = lambda x: p1.cnr(x, truth, kidney) if both else None
    psnr = lambda a, b: float(peak_signal_noise_ratio(a, b, data_range=255))
    show = lambda title, a, t=None, m=None: img(title, flip(a), None if t is None else flip(t), None if m is None else flip(m))

    body = roi.find_body(grey)
    out = {"P1-1": page([img("Raw CT slice", d["raw"]), show("Body area", body), show("Grey (0-255)", grey)],
                        [hist("Raw values (red = limits)", d["raw"], (low, high)), hist("After", grey)],
                        tables=[grey_table(d["raw"], grey)],
                        note="" if d.get("limits") else "Not one of Stephie's slices: limits come from this slice only.")}
    pages1 = phase1_pages(flip(grey), d["tumor"] if d["tumor"] is not None and d["tumor"].any() else d["kidney"], {
        "P1-2a": [("Anisotropic diffusion", flip(outputs["Anisotropic diffusion"])), ("Median", flip(outputs["Median filter"]))],
        "P1-2b": [("Histogram equalisation", flip(outputs["Histogram equalization"])), ("CLAHE", flip(outputs["CLAHE"]))],
        "P1-3": [("Butterworth low-pass", flip(outputs["Butterworth low-pass"])), ("Homomorphic", flip(outputs["Homomorphic filter"]))]},
        psnr, lambda x: cnr(flip(x)), lambda x: np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x)))))
    for tab, pair in (("P1-2b", ("Histogram equalization", "CLAHE")), ("P1-3", (None, "Homomorphic filter"))):
        row = pages1[tab]["tables"][0][1][0]          # PSNR row: blank where their code calls it unfair
        for i, name in enumerate(pair, start=2):
            if name and not p1.ALGORITHMS[name][1]:
                row[i] = "-"
    out.update(pages1)
    aniso = outputs["Anisotropic diffusion"]
    names = list(outputs)
    out["P1-4"] = page([show("Original grey", grey), show("Winner: anisotropic diffusion", aniso)],
                       [bar("CNR, this image", names, [cnr(outputs[n]) or 0 for n in names])],
                       tables=[table(["Method", "CNR (this image)"], [[n, cnr(outputs[n])] for n in names])],
                       note="Stephie uploaded no table of averages, so only this image is shown.")

    smooth, soft, found = p2.soft_tissue(grey, aniso)
    edges, pieces = p2.make_pieces(smooth, soft)
    out["P2-1"] = page([show("Input (diffused)", aniso), show("Search window (ROI)", found["roi"]),
                        show("After the fat cut", soft)],
                       [show("Morphological gradient", edges),
                        show("Pieces", np.any([p["mask"] for p in pieces], axis=0) if pieces else np.zeros_like(soft))])
    a, b = p2.segment(grey, aniso), p2.segment_adaptive(grey, aniso)
    out["P2-2"] = page([show("Input", aniso), show("A: watershed", a, truth), show("B: adaptive threshold", b, truth)])
    piece = p2.pick_piece(pieces, grey, found["spine"]) if found["spine"] is not None else None
    out["P2-3"] = page([show("A: chosen piece", piece["mask"] if piece else np.zeros_like(soft)),
                        show("A: after watershed and clean-up", a)], [show("B: final", b)])
    rows = [[name, *scores(m, truth, _dice_iou)] for name, m in (("A (watershed)", a), ("B (adaptive)", b))]
    out["P2-4"] = page([show("A", grey, truth, a), show("B", grey, truth, b), show("Final mask (A)", a)],
                       tables=[table(["This image", "Dice", "IoU"], rows)])

    features = p3.feature_values(grey, a)             # their view, as TumourB_Phase3 does
    out["P3-1"] = feature_page(show("Our mask (red), doctor (green)", grey, truth, a), features, {}, {})
    out["P3-2"] = page(note="Stephie has not uploaded a classifier yet.")
    out["P3-3"] = page(note="Stephie has not uploaded a classifier yet.")
    return out
