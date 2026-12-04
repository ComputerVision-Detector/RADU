"""Text detection and recognition adapter for the RADU CV pipeline."""
from pathlib import Path
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = Path.home() / ".paddlex/official_models"


class TextRecognizer:
    """Detect text lines with PaddleOCR and prefer the locally fine-tuned recognizer."""

    def __init__(self, gpu: bool = False, checkpoint=None, config=None, use_finetuned=False):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        self.device = "gpu:0" if gpu else "cpu"
        self.checkpoint = Path(checkpoint or ROOT / "data/models/ocr_word_finetuned/best_accuracy")
        self.config = Path(config or ROOT / "src/cv/ocr/custom_rec_korean.yml")

        detector_dir = MODEL_ROOT / "PP-OCRv5_server_det"
        recognizer_dir = MODEL_ROOT / "korean_PP-OCRv5_mobile_rec"
        if not detector_dir.is_dir() or not recognizer_dir.is_dir():
            raise FileNotFoundError(
                "Local PaddleOCR models are missing: expected PP-OCRv5_server_det and "
                "korean_PP-OCRv5_mobile_rec under ~/.paddlex/official_models"
            )
        from paddleocr import PaddleOCR

        self.engine = PaddleOCR(
            text_detection_model_name="PP-OCRv5_server_det",
            text_detection_model_dir=str(detector_dir.resolve()),
            text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
            text_recognition_model_dir=str(recognizer_dir.resolve()),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=self.device,
            enable_mkldnn=False,
        )
        self.fine_tuned = None
        if use_finetuned and not Path(str(self.checkpoint) + ".pdparams").is_file():
            raise FileNotFoundError(f"Fine-tuned OCR checkpoint not found: {self.checkpoint}.pdparams")
        if use_finetuned:
            from .recognition_runtime import RecognitionRuntime

            self.fine_tuned = RecognitionRuntime(self.config, self.checkpoint, self.device)

    @staticmethod
    def _polygon_bounds(polygon, width, height):
        points = np.asarray(polygon, dtype=float).reshape(-1, 2)
        x1 = max(0, int(np.floor(points[:, 0].min())))
        y1 = max(0, int(np.floor(points[:, 1].min())))
        x2 = min(width, int(np.ceil(points[:, 0].max())))
        y2 = min(height, int(np.ceil(points[:, 1].max())))
        return points, x1, y1, x2, y2

    def process(self, image, elements=None):
        """Return schema-compatible text elements, retaining full-page coordinates."""
        if image is None or image.size == 0:
            raise ValueError("OCR 입력 이미지가 비어 있습니다.")
        height, width = image.shape[:2]
        results = self.engine.predict(image)
        text_elements = []
        for item in results or []:
            texts = item.get("rec_texts", [])
            scores = item.get("rec_scores", [])
            polygons = item.get("rec_polys", [])
            for text, score, polygon in zip(texts, scores, polygons):
                points, x1, y1, x2, y2 = self._polygon_bounds(polygon, width, height)
                if x2 <= x1 or y2 <= y1:
                    continue
                recognized, confidence, model_name = str(text), float(score), "korean_PP-OCRv5_mobile_rec"
                if self.fine_tuned is not None:
                    custom_text, custom_score = self.fine_tuned.predict(image[y1:y2, x1:x2].copy())
                    if custom_text.strip():
                        recognized, confidence = custom_text, custom_score
                        model_name = "ocr_word_finetuned"
                text_elements.append({
                    "element_id": f"text_{len(text_elements) + 1:03d}",
                    "class_type": "Text",
                    "bounding_box": {
                        "x": float(x1), "y": float(y1),
                        "width": float(x2 - x1), "height": float(y2 - y1),
                    },
                    "cv_result": {
                        "raw_text": recognized,
                        "confidence_score": round(confidence, 4),
                        "additional_features": {
                            "polygon": points.round(2).tolist(),
                            "recognition_model": model_name,
                        },
                    },
                    "nlp_result": {
                        "corrected_text": None,
                        "sequence_order": None,
                        "additional_features": {},
                    },
                })
        return list(elements or []) + text_elements
