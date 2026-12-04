"""Graph-paper-aware OpenCV Box proposals around the frozen ``detector.py`` baseline.

``detector.py`` stays unchanged (the dual-route OCR ledger pins it), and on ordinary pages
its result is returned as is. On graph paper its Box rule outlines every printed cell:
adaptive thresholding joins the grid into one page-wide ink net, every cell becomes a
closed four-corner hole, and specks inside the cells, multiplied by CLAHE, pass the
"holds content" test. When the baseline's own ink mask contains such a regular net, this
module recomputes only the Box proposals, on the page before CLAHE, leaving out the net's
cells and outline and not counting specks as content. Text and Arrow proposals stay the
baseline's.

Measured on 2026-11-20 over 834 labelled diagram images and 163 note pages: the net is
found only on graph-paper pages; hf-0137 goes from 1,007 to 44 boxes and labelled-shape
recall (IoU >= 0.5) from 46.9% to 49.4%; every other page keeps its baseline result.
"""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from . import detector
from .preprocess import correct_perspective, correct_rotation, normalize_brightness

NET_MIN_HOLES = 40   # shape-sized holes inside one ink piece
NET_SAME_SIZE = 0.6  # share of those holes within 20% of the median hole size
SPECK_PX = 50        # ink pieces this small can't outline a 24x18 px hole
GRID_WARNING = "grid_paper_proposals"


def _ink(image: np.ndarray) -> np.ndarray:
    """The ink mask of detector.py's Box rule."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 12)


def _despeckle(binary: np.ndarray, minimum: float) -> np.ndarray:
    """Erase ink pieces (8-connected, like findContours) of fewer than ``minimum`` pixels."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < minimum
    small[0] = False
    out = binary.copy()
    out[small[labels]] = 0
    return out


def _shape_contours(binary: np.ndarray):
    """Contours, their hierarchy, the indices passing detector.py's Box size, corner and
    aspect tests, and the subset also passing its content test (a hole, or a large area)."""
    h, w = binary.shape[:2]
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    shaped: list[int] = []
    kept: list[int] = []
    if hierarchy is None:
        return contours, hierarchy, shaped, kept
    for i, contour in enumerate(contours):
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area < max(100, h * w * 0.00015) or cw < 24 or ch < 18:
            continue
        approx = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if 4 <= len(approx) <= 8 and 0.55 <= cw / max(1, ch) <= 5.0:
            shaped.append(i)
            if hierarchy[0][i][2] >= 0 or area > h * w * 0.0008:
                kept.append(i)
    return contours, hierarchy, shaped, kept


def _regular_nets(contours, hierarchy, shaped: list[int]) -> tuple[set[int], list[dict[str, Any]]]:
    """Ink pieces holding at least NET_MIN_HOLES shape-sized holes, most of them one size
    (graph paper, printed forms). Returns their cell-sized holes and outlines, and a summary."""
    holes_of: dict[int, list[int]] = {}
    for i in shaped:
        parent = int(hierarchy[0][i][3])
        if parent >= 0:
            holes_of.setdefault(parent, []).append(i)
    cells: set[int] = set()
    nets: list[dict[str, Any]] = []
    for parent, holes in holes_of.items():
        if len(holes) < NET_MIN_HOLES:
            continue
        size = np.array([cv2.boundingRect(contours[i])[2:] for i in holes], float)
        mw, mh = np.median(size[:, 0]), np.median(size[:, 1])
        same = (np.abs(size[:, 0] - mw) <= .2 * mw) & (np.abs(size[:, 1] - mh) <= .2 * mh)
        if same.mean() >= NET_SAME_SIZE:
            cells.update(i for i, s in zip(holes, same) if s)
            cells.add(parent)
            nets.append({"holes": len(holes), "cell": [int(mw), int(mh)]})
    return cells, nets


def find_grid(processed: np.ndarray) -> list[dict[str, Any]]:
    """Regular ink nets in the mask detector.py builds from ``processed``; empty if none.

    Specks are erased first. They are never shape-sized and never border or enclose a
    shape-sized contour, so the result is the same, but a noisy 12 MP photo has ~40x fewer
    contours to trace (0.1 s instead of 7 s).
    """
    contours, hierarchy, shaped, _ = _shape_contours(_despeckle(_ink(processed), SPECK_PX))
    return _regular_nets(contours, hierarchy, shaped)[1] if shaped else []


def grid_paper_boxes(geometry: np.ndarray) -> list[list[int]]:
    """Box proposals [x1, y1, x2, y2] for a graph-paper page, from the page before CLAHE.
    Specks under max(50 px, 0.0006% of the page) don't count as content."""
    h, w = geometry.shape[:2]
    binary = _despeckle(_ink(geometry), max(SPECK_PX, h * w * 0.000006))
    contours, hierarchy, shaped, kept = _shape_contours(binary)
    cells = _regular_nets(contours, hierarchy, shaped)[0] if shaped else set()
    boxes = []
    for i in kept:
        if i in cells:
            continue
        x, y, cw, ch = cv2.boundingRect(contours[i])
        boxes.append([max(0, x), max(0, y), min(w, x + cw), min(h, y + ch)])
    return boxes


def analyze_image(image: np.ndarray, model_path: str | None = None,
                  preprocess: bool = True, include_text: bool = True,
                  original: np.ndarray | None = None) -> dict[str, Any]:
    """``detector.analyze_image`` with graph-paper Box proposals.

    With ``preprocess=False`` the caller has already run ``preprocess_image`` on
    ``original`` to get ``image``. ``original`` lets the Box rule see the page before CLAHE;
    without it, or if it does not reproduce ``image``, the baseline result is returned.
    """
    if preprocess:
        geometry = correct_rotation(correct_perspective(image))
        processed = normalize_brightness(geometry)
    else:
        geometry, processed = None, image
    document = detector.analyze_image(processed, model_path=model_path, preprocess=False,
                                      include_text=include_text)
    weights = model_path or os.getenv("RADU_DETECTOR_WEIGHTS")
    if weights and os.path.isfile(weights):
        return document  # a trained detector made these boxes, not the OpenCV rule
    nets = find_grid(processed)
    if not nets:
        return document
    if geometry is None:
        if original is None:
            return document
        geometry = correct_rotation(correct_perspective(original))
        if not np.array_equal(normalize_brightness(geometry), processed):
            return document
    before = sum(element["type"] == "Box" for element in document["elements"])
    boxes = [detector._box(*box, processed, "Box", 0.35, "opencv-proposal")
             for box in grid_paper_boxes(geometry)]
    others = [element for element in document["elements"] if element["type"] != "Box"]
    document["elements"] = detector._assign_ids(others + boxes)
    document["warnings"].append({
        "code": GRID_WARNING,
        "message": f"모눈 격자를 감지해 격자 칸은 도형 후보에서 제외했습니다(OpenCV 후보 {before}개 → {len(boxes)}개). "
                   "격자선에 붙여 그린 도형은 빠졌을 수 있으니 원본과 대조하세요.",
        "grid": nets,
    })
    return document
