# RADU-research-singleton-v1

목적은 batch 문맥 변화로 생기는 비교 혼입을 줄이는 것이다. 최고 CER을 낸 batch를 고른 규약이 아니다. 검증된 범위는 고정 언어 LoRA의15입력 단독2회와2입력 새 CLI 재실행이며, 모든 입력·공식 base·다른 GPU에서 bitwise 재현을 보증하지 않는다.

- 기존 원본 crop bytes를 사용한다. 밝기 trim·bbox 개선·언어모델 교정·CTC 사전 기반 필터를 적용하지 않는다.
- `models/vision_language/PaddleOCR-VL-1.6` 공식 base와 고정 adapter safetensors SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`를 사용한다. 공식 모델 비교 arm은 adapter를 적용하지 않는다. 모델 선택은 수행하지 않는다.
- processor/tokenizer는 동일 base 파일을 사용한다. 실제 model 구현은 설치된 Transformers PaddleOCRVL이다. environment.json에 실제 class 파일 경로·hash·버전을 기록했다. 로컬 모델 디렉터리의 legacy Python 파일만으로 실행 구현을 추정하지 않는다.
- BF16, SDPA, eval, 전 파라미터 동결, OCR: 프롬프트, left padding, pixels112896~200704, sequence768, greedy, beams1, max_new_tokens128, use_cache=True. EOS/PAD 및 generation defaults는 environment.json과 해시 고정된 base generation_config.json에 따른다. 생성 한도 도달·빈 출력·실패를 기록한다.
- 입력은 `(page_id, region_id)`로 정렬하고 ID 중복을 거부한다. **한 번에1개**, 각 입력마다 seed42를 설정한다. 같은 GT/crop 집합을 공식 base와 선택 LoRA에 넣는다. 각 run 출력은 새 디렉터리다.
- 캐시는 model/adapter/processor/설정/코드/입력 crop 해시와 프로토콜 버전·순서를 묶어 식별한다. 이 CLI는 외부 캐시를 자동 재사용하지 않는다. 과거297/244 batch4·다른 batch 멤버 출력은 이 버전 결과로 재명명하지 않는다.
- 누락/추론 실패는 빈 인식문과 별도 error로 남기고 평가 정답 분모에서 빼지 않는다. 평가는 기존 NFC·공백 병합 및 S/D/I 규칙을 유지한다. include/ignore·영역 유형·IoU 규칙은 인식 결과 확인 전에 GT 정책으로 별도 고정한다.
- 새 실행 환경에서는 출력 확인 전에 정한 대표 singleton을2회 실행하고 tensor/token/출력이 일치하는지 확인한 뒤 본 비교를 시작한다. 실패하면 결과를 보존하고 그 환경에서 재현성이 입증되지 않았다고 기록한다. 좋은 출력이나 seed를 선택하지 않는다.

```bash
# 별도 사람이 승인한 crop row JSON/JSONL이 준비된 뒤 수동 실행.
# row: page_id, region_id, image, crop_sha256, text 등 기존 recognition row 형식.
.cache/venvs/ocr-vl-lora/bin/python -m src.cv.ocr_research_infer \
  --rows /absolute/path/to/frozen-rows.json --arm official --output /new/run/official
.cache/venvs/ocr-vl-lora/bin/python -m src.cv.ocr_research_infer \
  --rows /absolute/path/to/frozen-rows.json --arm selected --output /new/run/selected
```

위 전체 공식/LoRA 비교는 이번 Goal에서 실행하지 않았다. 실행 검증은 기존 crop2개 selected arm에 한정했다. 선택 모델/설정/기존 crop을 유지한 진단이며 CER 개선을 주장하지 않는다. GT 검수 결과도 이 CLI가 자동 승격하지 않는다. 전체 페이지 재평가는 사람이 승인한 동일 GT 버전과 같은 raw500 geometry/순서·동일 범위 정책에서 별도로 구성해야 한다.
