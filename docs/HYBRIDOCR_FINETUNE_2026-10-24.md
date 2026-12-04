# 두 VLM의 학습 전후 비교

학습 97장 / 검증 25장 / 최종 평가 24장. 총 146장 중 평가 이미지는 학습과 체크포인트 선택에서 제외했다.

**이번 실험은 페이지 전사 학습이다. 기존 Paddle Spotting 좌표 출력 또는 OCR ID 기반 Qwen 검수 파이프라인을 학습한 결과가 아니다.**

## 비교 결과

|모델|학습 전 CER|학습 후 CER|CER 감소(%p)|학습 전 WER|학습 후 WER|
|---|---:|---:|---:|---:|---:|
|PaddleOCR-VL 1.6 · BF16 LoRA|197.39%|87.63%|+109.76|172.23%|89.61%|
|Qwen2.5-VL-7B · NF4 QLoRA|24.26%|17.10%|+7.16|44.25%|38.86%|

주 집계는 고정 평가 24장 전체의 생성 원문을 채점한다. 출력 잘림은 상태를 표시하면서 생성된 원문을 채점하고, 실행 실패는 빈 출력으로 채점한다. 오류율은 낮을수록 좋고 CER 감소량은 양수일 때 개선이다. 삽입·반복으로 오류율은 100%를 넘을 수 있으며 1−CER를 정확도로 환산하지 않는다.

## 현재 결과에 대한 판단

Qwen의 CER는 24.26% → 17.10%로 감소했고, 정상 종료 성공 쌍은 24장이다. 이번 결과는 후속 실험의 근거로 사용하되, 작은 평가 집합이므로 별도 필기자·노트 검증이 필요하다.

Paddle은 출력 잘림이 7건 → 2건으로 변했다. 정상 종료 성공 쌍 17장의 CER는 33.71% → 31.38%이며, 문서 단위 bootstrap 구간에 0이 포함된다. 전체 원문 CER 변화에는 긴 출력·반복의 영향이 있으므로 이를 그대로 일반적인 문자 판독 능력 변화로 해석하지 않는다. 좌표 출력도 학습하지 않았으므로 현재 어댑터로 기존 Spotting 운영 모델을 교체하지 않는다.

## 기존 파이프라인의 동일 24장 참고 점수

이전 실행의 동일 test ID 24장만 추출하면 Paddle Spotting CER 57.12%, 기존 Hybrid(실패 시 원문 fallback) CER 57.80%다. 이 수치는 작업/프롬프트/런타임/정밀도가 다른 참고값이다. 학습 효과는 위 표에서 동일 모델·동일 전사 조건의 before/after 차이로만 판단한다.

## 데이터와 학습 조건

기존 정답은 수정하지 않았다. catalog ID 기준 연속 5페이지 블록을 같은 그룹으로 묶고, exact PNG/63-bit pHash 거리 4 이하 유사 이미지를 같은 그룹으로 합친 뒤 seed 20261024로 그룹을 분할했다. 전사 작업자 이름을 필기자로 간주하지 않았다. 실제 필기자/노트 메타데이터가 없어 필기자 독립 분할은 보장하지 못하며, 블록 경계의 인접 페이지 누출 가능성도 남는다.

학습 시간은 모델 로딩·데이터 인코딩을 제외하고 역전파·에폭별 검증·어댑터 저장에 걸린 시간이다. 세 에폭, learning rate 1e-4, batch 1, gradient accumulation 4, LoRA rank 16/alpha 32/dropout 0.05. 언어 디코더의 attention/MLP 선형층만 학습하고 vision encoder는 동결했다. 정답 assistant 토큰에만 loss를 적용하며 prompt/image 토큰은 -100으로 마스킹했다. 입력·정답을 토큰 길이로 잘라내지 않았다.

Paddle은 BF16 LoRA, Qwen은 NF4 이중 양자화 + BF16 연산 QLoRA다. 모델별 학습 전과 후의 프롬프트·해상도·양자화·greedy decoding 조건은 같다. Paddle은 OCR: 프롬프트와 602,112 max pixels, Qwen은 한국어 전사 지시와 1,605,632 max pixels를 썼다. 최대 출력은 3,072토큰이다. 서로 다른 모델의 절대 점수보다 같은 모델 내 학습 전후를 우선 해석한다.

체크포인트는 25장 검증 세트의 teacher-forced token NLL 최솟값으로 선택했다. 최종 평가 CER는 체크포인트 선택에 사용하지 않았다. 1장 학습 smoke test는 별도 어댑터에 저장하고 본 학습은 원본 모델에서 새로 시작했다.

## PaddleOCR-VL 1.6 · BF16 LoRA

선택 epoch 3, 검증 token NLL 0.6763, 학습 시간 0.7분, Torch peak allocated 3.79 GiB.

에폭별 학습/검증 손실: [{"epoch": 1, "train_loss_page_mean": 0.9290598486502146, "validation_token_nll": 0.7046954698102762}, {"epoch": 2, "train_loss_page_mean": 0.7204086239804927, "validation_token_nll": 0.677419730757417}, {"epoch": 3, "train_loss_page_mean": 0.633780657016125, "validation_token_nll": 0.6762578018371115}]

출력 상태: {"base": {"truncated": 7, "ok": 17}, "tuned": {"ok": 22, "truncated": 2}}

전체 요청 문서 CER 결과: {"improved": 18, "worsened": 6, "unchanged": 0}

두 출력 모두 정상 종료한 성공 쌍 17장.

고정 평가 24장의 CER는 109.76%p 감소했다. 검증 손실과 실제 생성 오류율은 서로 다른 지표이며, 작은 현재 집합의 결과만으로 외부 일반화를 확정하지 않는다.

- 치환 오류 수: 3659 → 2600
- 삭제 오류 수: 982 → 1092
- 삽입 오류 수: 24190 → 9107

악화 폭 상위 및 개선 폭 상위 표본: hf-0122 (-127.10%p), hf-0108 (-41.93%p), hf-0158 (-9.72%p), hf-0105 (+1109.36%p), hf-0018 (+620.43%p), hf-0107 (+583.37%p)

성공 쌍 CER: 33.71% → 31.38%. 문서 쌍 부트스트랩 10,000회(seed 42) CER 감소량 95% 구간 [-0.22, 4.84]%p. 이 구간은 작은 현재 평가 집합의 변동을 설명하며 외부 일반화 보장은 아니다. 동일 페이지 블록 내부의 문서 상관은 이 문서 단위 구간에 반영하지 않았다.

## Qwen2.5-VL-7B · NF4 QLoRA

선택 epoch 2, 검증 token NLL 0.3240, 학습 시간 19.7분, Torch peak allocated 15.28 GiB.

에폭별 학습/검증 손실: [{"epoch": 1, "train_loss_page_mean": 0.3902036908668341, "validation_token_nll": 0.3327349878872941}, {"epoch": 2, "train_loss_page_mean": 0.2713628109813351, "validation_token_nll": 0.3240269682604541}, {"epoch": 3, "train_loss_page_mean": 0.2066979000690518, "validation_token_nll": 0.3282766573742463}]

출력 상태: {"base": {"ok": 24}, "tuned": {"ok": 24}}

전체 요청 문서 CER 결과: {"improved": 19, "worsened": 5, "unchanged": 0}

두 출력 모두 정상 종료한 성공 쌍 24장.

고정 평가 24장의 CER는 7.16%p 감소했다. 검증 손실과 실제 생성 오류율은 서로 다른 지표이며, 작은 현재 집합의 결과만으로 외부 일반화를 확정하지 않는다.

- 치환 오류 수: 890 → 662
- 삭제 오류 수: 727 → 676
- 삽입 오류 수: 1926 → 1159

악화 폭 상위 및 개선 폭 상위 표본: hf-0158 (-10.92%p), hf-0122 (-7.96%p), hf-0159 (-2.29%p), hf-0124 (+40.20%p), hf-0155 (+25.91%p), hf-0016 (+21.72%p)

성공 쌍 CER: 24.26% → 17.10%. 문서 쌍 부트스트랩 10,000회(seed 42) CER 감소량 95% 구간 [2.00, 13.31]%p. 이 구간은 작은 현재 평가 집합의 변동을 설명하며 외부 일반화 보장은 아니다. 동일 페이지 블록 내부의 문서 상관은 이 문서 단위 구간에 반영하지 않았다.

## 해석 한계와 다음 단계

146장 전체를 먼저 본 탐색적 분석 이후 만든 학습 holdout이다. 학습에는 쓰지 않았지만 완전히 미노출 외부 검증 세트로 주장하지 않는다. 테스트 24장은 작고 노트 주제·필체가 편중될 수 있다. 학습률·전사 표현·범위 마스크 등을 변경해 재실험할 때에는 새 외부 holdout 또는 교차 검증이 필요하다.

정답의 LaTeX/유니코드·메모 제외 규칙은 일관되지 않다. 본 실험은 이를 임의 정규화하지 않았다. 같은 페이지의 일부 제외 영역을 좌표 마스크 없이 모델이 모두 구분하기는 어렵다. strict CER/WER에는 제외 영역·표현·읽기 순서 영향이 남는다.

기존 146장 전체의 Paddle 단독/Hybrid 점수와 이번 24장 전사 점수를 직접 빼서 학습 효과로 해석하면 안 된다. 기존 파이프라인과 비교하려면 이번 test ID만 추출해 추가 비교해야 하며, Spotting과 OCR:, BF16과 NF4 등 추론 조건 차이를 별도로 밝혀야 한다.

운영 배포는 하지 않았다. 저장한 학습 어댑터는 페이지 전사용이며 기존 좌표 기반 Hybrid에 그대로 연결할 수 없다. 후속으로 실제 필기자/노트 그룹과 영역 정답을 보완하고, 교정 길이/중복 제한과 줄 crop 기반 학습을 별도 실험한다.

## 재현

```bash
cd /home/user/Desktop/RADU/HybridOCR
.venv/bin/python -m src.training.finetune_vlm prepare
.venv/bin/python -m src.training.finetune_vlm pipeline
```

분할: data/training/shared146_v1/split.json. 학습 어댑터: 같은 폴더의 paddle/training/best_adapter 및 qwen/training/best_adapter. 단계별 로그: logs/. 검증 손실/소스 해시/설정/패키지 버전: 각 training/history.json.

분할 SHA-256: 59d8d3f2fd815a8026335f7d242dec0b0340342c02499b908f43f42030ca495b
정답 SHA-256: ef3992c809a3cc98536ceed47107dee6c68866c529936dab4862ced3d9a400b9

구현 참고: https://huggingface.co/docs/peft/developer_guides/quantization 및 https://huggingface.co/docs/transformers/model_doc/paddleocr_vl .