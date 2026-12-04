"""Regression coverage for Paddle result serialization and VL text spotting."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
from unittest.mock import Mock
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark_ocr_candidates.py"
spec = importlib.util.spec_from_file_location("benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class PaddleResult(dict):
    @property
    def json(self):
        return {"res": {"parsing_res_list": [
            {"block_content": "한글", "block_bbox": [10, 20, 60, 40]}
        ]}}


class AnnotationTests(unittest.TestCase):
    def test_spotting_bounds_pixels_preserves_location_tokens_and_input_size(self):
        model = Mock()
        model.predict.return_value = iter([{"res": {"result": "location tokens"}}])
        polygon = [[10, 20], [60, 20], [60, 40], [10, 40]]
        postprocess = Mock(return_value=("한글", {"rec_texts": ["한글"], "rec_polys": [polygon]}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "page.png"
            Image.new("RGB", (768, 1024)).save(path)
            raw = benchmark._predict_vl_spotting(model, path, postprocess)
        options = model.predict.call_args.kwargs
        self.assertEqual(options["max_pixels"], 602_112)
        self.assertTrue(options["use_cache"])
        self.assertFalse(options["skip_special_tokens"])
        postprocess.assert_called_once_with("location tokens", 768, 1024)
        self.assertEqual(benchmark._annotations("paddleocr_vl_1_6", raw, (768, 1024)), [("한글", polygon)])

    def test_dict_subclass_uses_serialized_blocks(self):
        result = PaddleResult(parsing_res_list=[object()])
        self.assertEqual(benchmark._first_prediction_text(result), "한글")
        self.assertEqual(len(benchmark._annotations("paddleocr_vl_1_6", result, (100, 100))), 1)

    def test_spotting_avoids_duplicate_page_and_text(self):
        polygon = [[10, 20], [60, 20], [60, 40], [10, 40]]
        result = {"res": {
            "parsing_res_list": [{"block_content": "한글", "block_bbox": [0, 0, 100, 100]}],
            "spotting_res": {"rec_texts": ["한글"], "rec_polys": [polygon]},
        }}
        self.assertEqual(benchmark._first_prediction_text(result), "한글")
        self.assertEqual(benchmark._annotations("paddleocr_vl_1_6", result, (100, 100)), [("한글", polygon)])

    def test_existing_engines(self):
        raw = {"rec_texts": ["word"], "rec_polys": [[[1, 2], [3, 2], [3, 4], [1, 4]]]}
        self.assertEqual(len(benchmark._annotations("ppocrv6", raw, (100, 100))), 1)
        raw = {"texts": [{"text": "word", "bbox": [100, 200, 300, 400]}]}
        self.assertEqual(benchmark._annotations("qwen", raw, (2000, 1000))[0][1][0], (200, 200))

    def test_empty_spotting_preserves_block_fallback(self):
        raw = {"spotting_res": {"rec_texts": [], "rec_polys": []},
               "parsing_res_list": [{"block_content": "text", "block_bbox": [1, 2, 3, 4]}]}
        self.assertEqual(len(benchmark._annotations("paddleocr_vl_1_6", raw, (100, 100))), 1)


if __name__ == "__main__":
    unittest.main()
