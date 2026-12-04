# 공동 라벨 146장 VLM 학습 실험

이 실험은 페이지 전체 전사 모델의 학습 전후를 비교한다. 기존 Spotting 좌표 출력 또는 OCR 줄 ID 기반 Hybrid 검수 모델의 학습과 구분한다. 운영 모델을 덮어쓰지 않고 별도 LoRA 어댑터를 저장한다.

## 고정 데이터

- 원본 정답: `data/benchmark/shared_labels_20261023/hybridocr-references.json`
- 정답 SHA-256: `ef3992c809a3cc98536ceed47107dee6c68866c529936dab4862ced3d9a400b9`
- 분할: `data/training/shared146_v1/split.json`
- 학습 97장 / 검증 25장 / 최종 평가 24장
- catalog 순서의 5페이지 블록을 동일 그룹으로 묶는다. PNG exact hash 또는 63-bit pHash Hamming 거리 4 이하 유사 이미지는 동일 그룹으로 합친다. seed 20261024로 그룹을 분할했다.
- 실제 필기자/노트 정보는 없다. 전사자를 필기자로 간주하지 않았으며, 블록 경계의 인접 페이지 관련성까지 제거했다고 주장하지 않는다.
- 146장 전체가 앞선 탐색 평가에 사용됐다. 이번 test는 학습 미사용 holdout이며 완전히 미노출 외부 검증 세트가 아니다.

## 학습

PaddleOCR-VL 1.6: BF16 LoRA. Qwen2.5-VL-7B: NF4 double-quantized QLoRA, BF16 compute. 두 모델 모두 vision encoder는 동결하고 언어 디코더의 attention/MLP 선형층에 rank 16/alpha 32/dropout 0.05 어댑터를 적용한다.

3에폭, learning rate 1e-4, batch 1, gradient accumulation 4, AdamW weight decay 0.01, cosine schedule, 약 10% warmup. 원본 이미지와 페이지 전사 정답을 사용한다. prompt/image 토큰은 -100으로 마스킹하고 assistant 정답 토큰만 학습한다. 토큰 길이로 이미지를 잘라내거나 정답을 묵시적으로 절단하지 않는다.

Paddle은 `OCR:` 프롬프트, max pixels 602112. Qwen은 한국어 전사 지시, max pixels 1605632. 각 모델의 학습 전후에는 동일 프롬프트/해상도/정밀도를 사용한다. Qwen 학습 전 기준선도 NF4로 실행해 양자화 변경을 학습 효과와 섞지 않는다.

한 표본 smoke test는 본 학습과 별도 어댑터에 저장한다. 본 학습은 원본 모델에서 새로 시작한다. 세 에폭의 validation token NLL 중 최솟값으로 checkpoint를 선택한다. 최종 test CER로 checkpoint나 하이퍼파라미터를 고르지 않는다.

## 생성 평가 정책 — 최종 평가 실행 전 고정

greedy decoding, do_sample=False, max_new_tokens=3072. 정상 종료 토큰이 없으면 truncated로 기록하고 정상 성공으로 세지 않는다.

주 집계는 고정한 24장 전체를 포함한다. 생성된 원문이 있으면 잘림 여부와 함께 그대로 채점한다. 실행 실패는 빈 출력으로 채점하고 실패 상태와 원인을 공개한다. CER/WER 정규화는 기존 평가와 같은 NFC 및 공백 축약이며 대소문자와 기호를 유지한다. 두 조건이 모두 정상 종료한 성공 쌍 점수와 문서 쌍 bootstrap 구간은 별도로 제공한다.

최종 결과에는 각 모델의 before/after CER, 공백 제외 CER, WER, 완전 일치율, 정상/잘림/실패 수를 공개한다. 주 집계와 성공 쌍 집계의 분모를 구분한다. 146장 전체 기존 Hybrid 수치와 24장 학습 후 수치를 직접 빼지 않는다.

## 실행과 보관

```bash
cd /home/user/Desktop/RADU/HybridOCR
.venv/bin/python -m src.training.finetune_vlm prepare
.venv/bin/python -m src.training.finetune_vlm pipeline
.venv/bin/python -m src.training.training_report
```

실험 폴더 `data/training/shared146_v1/` 아래에 `split.json`, 단계별 `logs/`, 모델별 `training/history.json`, `training/best_adapter/`, `base_test.json`, `tuned_test.json`을 보존한다. history에는 실행 소스 해시, 모델 config 해시, split 해시와 패키지 버전을 기록한다. GPU 단계는 새 프로세스로 순차 실행한다.

구현 근거: [PEFT 양자화 학습](https://huggingface.co/docs/peft/developer_guides/quantization), [Transformers PaddleOCR-VL](https://huggingface.co/docs/transformers/model_doc/paddleocr_vl).
