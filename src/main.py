# File location: src/main.py
import json
import os
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

# CV 모듈 임포트
from cv.preprocessing.image_processor import ImageProcessor
from cv.detection.detector import ElementDetector
from cv.ocr.recognizer import TextRecognizer
from cv.relation.spatial_analyzer import SpatialRelationAnalyzer

class HybridOCRPipeline:
    def __init__(self, detection_model_path: str = None, gpu: bool = False, use_finetuned_ocr: bool = False):
        """
        CV 파이프라인의 각 모듈을 초기화합니다.
        """
        self.preprocessor = ImageProcessor(blur_threshold=100.0)
        self.detector = ElementDetector(model_path=detection_model_path, conf_threshold=0.5)
        self.recognizer = TextRecognizer(gpu=gpu, use_finetuned=use_finetuned_ocr)
        self.relation_analyzer = SpatialRelationAnalyzer(
            containment_threshold=0.8,
            connection_distance_threshold=100.0
        )

    def run(self, image_path: str, document_id: str) -> Dict[str, Any]:
        """
        입력 이미지에 대해 전처리, 객체 탐지, OCR, 공간 관계 분석을 순차적으로 실행하여
        CV 결과가 포함된 JSON 형태의 딕셔너리를 반환합니다.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"입력 이미지를 찾을 수 없습니다: {image_path}")

        # 1. 전처리 (Preprocessing)
        prep_result = self.preprocessor.process(image_path)
        
        if prep_result["status"] == "RETAKE_REQUIRED":
            return {
                "document_id": document_id,
                "error": "RETAKE_REQUIRED",
                "message": f"이미지가 너무 흐립니다. (variance: {prep_result['variance']:.2f})"
            }

        processed_image = prep_result["processed_image"]
        img_height, img_width = processed_image.shape[:2]

        # 2. 요소 검출 (Detection)
        elements = self.detector.detect(processed_image)

        # 3. 텍스트 인식 (OCR)
        elements = self.recognizer.process(processed_image, elements)

        # 4. 공간 관계 분석 (Relation Analysis)
        relations = self.relation_analyzer.analyze(elements)

        # 5. 결과 스키마 조립
        result_json = {
            "document_id": document_id,
            "metadata": {
                "image_width": img_width,
                "image_height": img_height,
                "document_type": "flowchart",
                "preprocessing": {
                    "deskew_and_illumination": True,
                    "blur_variance": round(float(prep_result["variance"]), 2),
                },
                "processing_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            },
            "elements": elements,
            "relations": relations
        }

        return result_json

def main():
    parser = argparse.ArgumentParser(description="손그림 순서도 이미지에서 OCR 결과를 추출합니다.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--document-id", default=None)
    parser.add_argument("--detection-model", type=Path, help="Text/Arrow/Box YOLO 체크포인트")
    parser.add_argument("--use-finetuned-ocr", action="store_true",
                        help="검증 점수가 낮은 로컬 OCR 체크포인트를 비교 목적으로 사용")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    pipeline = HybridOCRPipeline(str(args.detection_model) if args.detection_model else None,
                                 gpu=args.device == "gpu", use_finetuned_ocr=args.use_finetuned_ocr)
    result = pipeline.run(str(args.image), args.document_id or args.image.stem)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"RADU CV 결과 저장: {args.output}")


if __name__ == "__main__":
    main()
