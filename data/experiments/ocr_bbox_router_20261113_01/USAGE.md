# 선택형 bbox OCR 라우터

서버 `/home/user/Desktop/RADU/data/experiments/ocr_bbox_router_20261113_01` 안의 독립 모듈이다. 기존 웹 기본값/검출/crop/GT/읽기 순서/두 LoRA는 변경하지 않는다. 이 실험의 제한된 도메인 분류기이며 영어·한글·수식 의미를 완전히 분류하는 모델은 아니다. 최종 채택 판단은 REPORT.md를 따른다.

입력 JSON 배열에는 기존 crop당 다음 세 키만 넣는다. `id`는 유일한 원래 순서 식별자이며 분류에 쓰이지 않는다. `crop_sha256`은 파일 바이트의 SHA-256이다. GT/domain/원 OCR/출처 필드는 받지 않는다.

```json
[{"id":"page1-box1","image":"/absolute/existing/crop.png","crop_sha256":"64-character-sha256"}]
```

```sh
cd /home/user/Desktop/RADU/data/experiments/ocr_bbox_router_20261113_01
/home/user/Desktop/RADU/.cache/venvs/ocr-vl-lora/bin/python service.py --jobs /absolute/jobs.json --output /absolute/new-result.json --mode router
```

`--mode parent`로 기존 모델을 고정할 수 있다. 출력 파일이 있으면 덮어쓰지 않는다. 모델/선택/출처 보존 해시와 GPU 여유를 확인한 뒤 실행한다. 다른 신경망 작업이 실행 중이면 시작하지 않는다.

지속 사용은 같은 프로세스에서 한 번 적재한 callable을 쓴다. 모델 선택·실행은 한 요청 전체를 잠가 직렬화하며 adapter가 섞이지 않게 한다.

```python
from service import BboxOCR
ocr = BboxOCR()
outputs, timing = ocr.predict(jobs, mode="router")
baseline, baseline_timing = ocr.predict(jobs, mode="parent")
```

RGB 분류 점수/한글 의심 점수/가로세로비로 고정 policy를 적용하고, parent/diagram별로 묶어 batch1 인식 후 원래 입력 순서를 복원한다. bbox당 OCR 한 번이며 품질 확인 후 모델을 바꾸는 재추론은 없다. 분류용 resize는 OCR 원본 crop에 적용되지 않는다. 원 점수는 OCR 정답 확률이 아니다.

수식은 service의 선택지에 없다. 별도 `formula-protocol.json`과 `formula-predictions.jsonl`은 base의 공식 수식 프롬프트 경로 진단이며 수식 특화 LoRA나 구조 정확도가 검증됐다는 뜻이 아니다.

`comparison.html`은 전체 validation/test·수식 후보를 로컬에서 연다. 기존 이미지 번들과 상대 링크로 공유하는 asset이 있어 인접한 이전 실험 폴더도 필요하다. 본 폴더만 옮기는 경우 bundle-manifest.json의 외부 asset 항목도 함께 제공해야 한다. 데이터/모델 원본은 서버 절대 경로이며 다운로드 번들에 base와 train 이미지를 중복 포함하지 않는다.
