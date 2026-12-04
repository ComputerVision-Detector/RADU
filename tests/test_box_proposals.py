import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.cv import box_proposals, detector
from src.cv.preprocess import preprocess_image

SHAPES = [(240, 340, 440, 460), (500, 340, 660, 460)]


def _page(grid: bool) -> np.ndarray:
    """Two drawn boxes on a white label, optionally on 36 px graph paper with specks in its cells."""
    image = np.full((1500, 1500, 3), 255, np.uint8)
    if grid:
        for p in range(0, 1500, 36):
            cv2.line(image, (p, 0), (p, 1499), (150, 150, 150), 2)
            cv2.line(image, (0, p), (1499, p), (150, 150, 150), 2)
        rng = np.random.default_rng(7)
        for x in range(0, 1500, 36):
            for y in range(0, 1500, 36):
                if rng.random() < .7:
                    dx, dy = rng.integers(8, 26, 2)
                    image[y + dy:y + dy + 2, x + dx:x + dx + 2] = 60
        image[300:600, 200:700] = 255
    for x1, y1, x2, y2 in SHAPES:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(image, "A", (x1 + 60, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    return image


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _boxes(document):
    return [element["bbox"] for element in document["elements"] if element["type"] == "Box"]


def _others(document):
    return sorted((element["type"], tuple(element["bbox"])) for element in document["elements"]
                  if element["type"] != "Box")


class BoxProposalTests(unittest.TestCase):
    def test_plain_page_keeps_the_detector_result(self):
        image = _page(grid=False)
        processed = preprocess_image(image)
        baseline = detector.analyze_image(processed, preprocess=False, include_text=True)

        result = box_proposals.analyze_image(processed, preprocess=False, include_text=True, original=image)

        self.assertEqual(result, baseline)

    def test_graph_paper_cells_are_not_box_proposals(self):
        image = _page(grid=True)
        processed = preprocess_image(image)
        baseline = detector.analyze_image(processed, preprocess=False, include_text=True)

        result = box_proposals.analyze_image(processed, preprocess=False, include_text=True, original=image)

        self.assertGreater(len(_boxes(baseline)), 500)
        self.assertLessEqual(len(_boxes(result)), 10)
        for shape in SHAPES:
            self.assertTrue(any(_iou(shape, box) >= .9 for box in _boxes(result)), shape)
        self.assertEqual(_others(result), _others(baseline))
        warning = next(w for w in result["warnings"] if w["code"] == box_proposals.GRID_WARNING)
        self.assertEqual(warning["grid"][0]["cell"], [35, 35])
        self.assertEqual(len({element["id"] for element in result["elements"]}), len(result["elements"]))

    def test_preprocessing_inside_matches_the_split_call(self):
        image = _page(grid=True)

        self.assertEqual(
            box_proposals.analyze_image(image),
            box_proposals.analyze_image(preprocess_image(image), preprocess=False, original=image),
        )

    def test_baseline_is_kept_without_a_matching_original(self):
        image = _page(grid=True)
        processed = preprocess_image(image)
        baseline = detector.analyze_image(processed, preprocess=False)

        self.assertEqual(box_proposals.analyze_image(processed, preprocess=False), baseline)
        self.assertEqual(
            box_proposals.analyze_image(processed, preprocess=False, original=image[::-1].copy()), baseline
        )

    def test_trained_detector_results_are_left_alone(self):
        document = {"elements": [{"id": "box-0001", "type": "Box", "bbox": [0, 0, 5, 5]}], "warnings": []}
        with tempfile.NamedTemporaryFile(suffix=".pt") as weights, patch.dict(
            os.environ, {"RADU_DETECTOR_WEIGHTS": weights.name}
        ), patch.object(detector, "analyze_image", return_value=document), patch.object(
            box_proposals, "find_grid", side_effect=AssertionError("grid rule must not run")
        ):
            result = box_proposals.analyze_image(_page(grid=True), preprocess=False)

        self.assertIs(result, document)


if __name__ == "__main__":
    unittest.main()
