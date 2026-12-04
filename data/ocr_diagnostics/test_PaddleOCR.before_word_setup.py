# File location: /home/user/Desktop/HybridOCR/src/cv/ocr/test_official_PaddleOCR.py
# File name: test_official_PaddleOCR.py

from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np

IMAGE_PATH = "IMG_2756.JPG"
OUTPUT_PATH = "ocr_result_official.jpg"

print("=== 공식 PaddleOCR 한국어 모델 테스트 시작 ===")

# 1. 공식 모델 초기화 (커스텀 가중치 배제)
ocr = PaddleOCR(lang="korean", use_textline_orientation=True)

# 2. 이미지 불러오기
image = Image.open(IMAGE_PATH)
image = ImageOps.exif_transpose(image).convert("RGB")
image_np = np.array(image)

# 3. OCR 추론
result = ocr.predict(image_np)

# 4. 폰트 설정 및 시각화 준비
draw = ImageDraw.Draw(image)
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
try:
    font = ImageFont.truetype(font_path, 32)
except IOError:
    font = ImageFont.load_default()
    print("경고: 지정된 경로에 NanumGothic 폰트가 없습니다. 기본 폰트를 사용합니다.")

print("\n[터미널 텍스트 출력 결과]")
if not result or result[0] is None:
    print("인식된 텍스트가 없습니다.")
else:
    for res in result:
        rec_texts = res["rec_texts"]
        rec_scores = res["rec_scores"]
        rec_boxes = res["rec_boxes"]

        for text, score, box in zip(rec_texts, rec_scores, rec_boxes):
            # 터미널에서 한글이 정상적으로 출력되는지 확인
            print(f"텍스트: {text} (신뢰도: {score:.4f})")
            
            x1, y1, x2, y2 = map(int, box)
            draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=4)
            
            label = f"{text} ({score:.2f})"
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            
            label_y = max(0, y1 - text_height - 10)
            
            draw.rectangle(
                [(x1, label_y), (x1 + text_width + 10, label_y + text_height + 10)],
                fill=(0, 255, 0)
            )
            draw.text((x1 + 5, label_y + 3), label, font=font, fill=(0, 0, 0))

image.save(OUTPUT_PATH)
print(f"\nOCR 시각화 결과 저장 완료: {OUTPUT_PATH}")