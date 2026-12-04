# RADU train 혼합 LoRA 추가 학습·평가

2026-11-13 Asia/Seoul. **공개 영문 도식에서 추가 CER 개선을 확인했으나 한글·혼합 test는 회귀했습니다. 범용 교체는 보류하고 기존 운영 LoRA를 유지합니다.** [전체 validation crop·원본 페이지·GT·출력 비교](comparison.html)에서 모든 평가 사례를 검색할 수 있다. 기존 LoRA·GT·RADU 운영 코드/설정은 보존했다.

## 데이터 감사

RADU manifest는 train502(FC-A194/hdBPMN308), validation158(57/101), test184(92/92)페이지다. manifest의 prompt/completion은 도형 구조용이고 명시적으로 문자 전사를 하지 않는 내용이다. 이를 OCR 학습 정답으로 사용하지 않았다. 실제 원본 FC-A category=text의 text와 hdBPMN words XML name을 이미지 파일/상위 split에 맞춰 복구했다. upstream FC-A train/test의 숫자 ID는 split별로 구분했다.

원본 RADU844+기존 OCR163=1007페이지의 파일 SHA/decoded RGB SHA를 대조했다. 페이지 ID·writer group·SHA 교집합은0이며, aspect 차이3% 이내와64bit pHash 거리<=4 기준의 유사 후보도0이었다. 이 자동 기준으로 발견된 누수가 없다는 뜻이며 모든 변형/사전학습 오염/원본 노트 독립성을 입증하지 않는다. 공개 writer group은 실제 filename의 writer ID와 다시 대조한다. 기존 한글 자료의 필자 독립성은 미확인이다.

새 train에서 native 문자 GT는 FC-A1593영역/hdBPMN12674단어였다. FC-A35페이지는 native 문자 주석0개, hdBPMN ex07_writer0017 1페이지는 단어 XML이 없어 학습 정답을 만들지 않았다. 처음 준비는 이 누락 XML을 assert로 중단했고, 같은 실패를 반복하지 않고 원인을 확인해 해당 페이지를 명시적 N/A로 처리했다. 첫 코드/오류는 audit-attempt1에 보존했다. validation의 FC-A12페이지도 문자 GT0개라 일반 CER N/A이며 manifest에서는 유지했다.

이웃 GT의10% 이상을 함께 포함한 crop은 보수적으로 보류했다. 기존386+신규4347=4733개다. 전사 오류가4733개 확정됐다는 의미는 아니다. 정확 RGB crop 중복/전사 충돌은0개, processor sequence768 초과0개, 최대325였다. 평가 분모는 이 학습용 보류와 별개로 유지했다. [보류 목록](held-train.json), [페이지 감사](page-audit.json), [시각 표본32개와 한계](VISUAL_AUDIT.md)를 제공한다. 전수 인간 검수나 GT 완전성을 주장하지 않는다.

최종 학습은 기존 한글·혼합1955 + FC-A1593 + hdBPMN8327 = **11875 crop/573페이지**다. 각 영역의 raw 정답 문자 수는 {'mixed': 36232, 'fc_a': 11067, 'hdbpmn': 47409}다. 원본2341개를 그대로 반복한 실험이 아니라, 감사 후 일부 기존 입력을 보류하고 새9920개와 영역 loss 가중을 함께 적용한 레시피다. 추가 데이터만의 독립 효과를 분리한 ablation은 아니다.

## 실제 학습

기존 parent `data/experiments/ocr_v2_vl_lora/train/best-adapter`의 언어 attention LoRA1253376파라미터만 추가 학습했다. parent SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5` 보존. 새 optimizer로 시작했으며 기존 optimizer trajectory 재개가 아니다.

단일 조건2epoch,23750학습 입력,2970optimizer step이다. 별도 smoke8입력/1step은 본 학습 출발점으로 사용하지 않았다. AdamW lr1e-5/weight_decay.01, batch2/누적4, warmup10→cosine10%, clip1, seed42다. 매epoch 모든 통과 입력을1회 사용하며, per-example assistant completion CE에 영역별 역빈도 가중을 적용했다. 기대 loss 비중은 기존50%/FC-A25%/hdBPMN25%이며 정확한 입력 개수 비율과 다르다. prompt/padding은 마스킹하고 causal shift를1회 적용했다. 짧은 마지막 누적 창도 실제 샘플 수로 나눴다. 영문 token 가중/KL/시각부 LoRA/해상도/검출/행 분리 튜닝은 추가하지 않았다.

각epoch 결과와 adapter/optimizer/RNG를 새 폴더에 저장했다. trainable LoRA 최대 실제 변화 0.00539041, 비학습 parameter digest 동일, fresh base+adapter 재로딩8개 출력 동일을 확인했다. 기존 parent validation244개는 과거 singleton 출력과 전부 일치했고, 새 반복8개도 일치했다.

## validation 선택과 성능

validation은 기존244행 + FC-A457영역 + hdBPMN4038단어 =4739crop이다. 주 선택 분모는 기존244행/5613자, FC-A clean457영역, hdBPMN clean2443단어다. 한글 clean200/위험44, hdBPMN 위험1595개를 포함한 전체 수치를 함께 남겼다.

추론은 BF16/SDPA, OCR:, pixels112896–200704, batch1/left padding, 매입력seed42, greedy1beam, token128이다. 모델 외 입력·전처리·prompt·시간/순서 조건은 같다. 새epoch 후보와parent를 비교해 주 domain별 CER 비회귀/완전 일치 비감소, 한글-only CER+0.5%p 이내, 공개 full CER+0.5%p 이내, 전체 실패/cap0, 공개 domain 하나 이상0.5%p 개선을 모두 요구했다. 통과 후보의3domain CER 산술평균으로 순위만 정하며 이를 전체 CER로 표현하지 않는다. 설정은 신경망 실행 전에 고정했다. [선택 잠금](selection-lock.json), [후보 탈락 사유](selection-explanation.json).

| 범위 | crop | 문자 | parent CER | epoch1 CER | epoch2 CER | 정확 일치 수 |
|---|---:|---:|---:|---:|---:|---|
| validation 한글·혼합 / 행 전체 native GT | 244 | 5613 | 13.17% | 13.15% | 13.13% | parent:53 / epoch1:59 / epoch2:61 |
| validation 한글·혼합 / 행 범위 경고 제외 | 200 | 4385 | 13.25% | 13.07% | 13.04% | parent:49 / epoch1:56 / epoch2:58 |
| validation 한글·혼합 / 행 범위 위험 | 44 | 1228 | 12.87% | 13.44% | 13.44% | parent:4 / epoch1:3 / epoch2:3 |
| validation FC-A / 영역 전체 native GT | 457 | 3196 | 30.38% | 19.52% | 16.68% | parent:177 / epoch1:246 / epoch2:268 |
| validation FC-A / 영역 범위 경고 제외 | 457 | 3196 | 30.38% | 19.52% | 16.68% | parent:177 / epoch1:246 / epoch2:268 |
| validation hdBPMN / 단어 전체 native GT | 4038 | 24533 | 19.27% | 14.24% | 14.11% | parent:2271 / epoch1:2790 / epoch2:2813 |
| validation hdBPMN / 단어 범위 경고 제외 | 2443 | 13844 | 19.33% | 14.35% | 14.16% | parent:1397 / epoch1:1710 / epoch2:1729 |
| validation hdBPMN / 단어 범위 위험 | 1595 | 10689 | 19.19% | 14.11% | 14.04% | parent:874 / epoch1:1080 / epoch2:1084 |

한글-only는 syllabic Hangul을 포함하고 ASCII 영문을 포함하지 않는 기존 validation의 보조 층이다. 주 선택의 기존244 전체와 별개이며 각 후보의 한글-only 분모는 동일하다.

기존244 전체의 epoch2 변화는739→737오류로 단2개 감소다. 한글-only82개/1695자는239→245오류로6개 증가했다. 사전 허용치0.5%p 안에 들어 선택 가능했지만, 한글 자체가 개선됐다는 뜻은 아니다.

| 모델 | 한글-only CER |
|---|---:|
| parent | 14.10% |
| epoch-1 | 14.28% |
| epoch-2 | 14.45% |

서로 다른 단어/영역/행을 합쳐 대량 단어가 전체 평균을 지배하게 만들지 않았다. clean/risk는 생성 결과를 보고 골라낸 것이 아니라 입력 범위로 미리 정했다. NFC/공백 정규화 CER/공백 제외 CER/정확 일치/S·D·I와 모든 출력은 각 validation 폴더에 남긴다. 제공자 전사·대소문자·경계 잡음은 남아 있다.

페이지/필자 그룹 bootstrap5000회 구간은 [validation-paired-analysis.json](validation-paired-analysis.json)에 있다. 공개는 제공자 writer group, 기존 한글은 원본 페이지를 resample했다. 반복 사용 validation이며 독립 확증이나 필자 독립 보장으로 해석하지 않는다.

## 고정 test

- 한글·혼합 / 행: CER 15.34% → 16.09%, 정확 일치 45 → 44
- FC-A / 영역: CER 25.34% → 13.79%, 정확 일치 327 → 449
- hdBPMN / 단어: CER 18.71% → 13.55%, 정확 일치 2303 → 2786

| 범위 | crop | 문자 | parent CER | 선택 후보 CER | 정확 일치 수 |
|---|---:|---:|---:|---:|---|
| test 한글·혼합 / 행 전체 native GT | 235 | 4401 | 15.34% | 16.09% | parent:45 / chosen:44 |
| test 한글·혼합 / 행 범위 경고 제외 | 192 | 3363 | 16.21% | 16.47% | parent:36 / chosen:37 |
| test 한글·혼합 / 행 범위 위험 | 43 | 1038 | 12.52% | 14.84% | parent:9 / chosen:7 |
| test FC-A / 영역 전체 native GT | 693 | 4727 | 25.34% | 13.79% | parent:327 / chosen:449 |
| test FC-A / 영역 범위 경고 제외 | 692 | 4709 | 25.33% | 13.76% | parent:327 / chosen:449 |
| test FC-A / 영역 범위 위험 | 1 | 18 | 27.78% | 22.22% | parent:0 / chosen:0 |
| test hdBPMN / 단어 전체 native GT | 3923 | 23640 | 18.71% | 13.55% | parent:2303 / chosen:2786 |
| test hdBPMN / 단어 범위 경고 제외 | 2746 | 15497 | 18.35% | 12.75% | parent:1644 / chosen:1991 |
| test hdBPMN / 단어 범위 위험 | 1177 | 8143 | 19.40% | 15.08% | parent:659 / chosen:795 |

test가 실행되는 경우도 기존 공개184페이지 native4616crop + 한글235crop, 총4851crop의 인식 비교다. 문자 GT가 없는 공개14페이지를 정상 no_text로 단정하거나 일반 CER에 넣지 않는다. 원본 페이지 검출을 새로 수행하지 않았으므로 full-page end-to-end 개선을 주장하지 않는다. test로 모델을 재선택하거나 추가 튜닝하지 않는다.

이 test는 이전 라운드에서 이미 반복 검토한 탐색 집합이다. train과 평가의 hash/writer group 분리를 확인했지만 독립 확증 test로 표현하지 않는다. [test-paired-analysis.json](test-paired-analysis.json)의 제공자 필자/원본 페이지별 bootstrap5000회에서 이번 CER−parent CER는 FC-A −11.55%p(95%구간 −14.23~−9.26), hdBPMN −5.16%p(−6.71~−3.80), 한글·혼합 +0.75%p(−0.43~+2.01)다. 한글·혼합은 관측 오류가 늘었지만 구간이0을 포함하므로 모집단 수준의 유의한 악화를 입증했다고 말하지 않는다. 범위 경고 제외192행도545→554오류로 증가했으며 전체235행675→708오류와 분모를 섞지 않는다.

## 검증·자원

관련15개 단위/회귀 테스트와 별도 동적계획법 CER 검산, 원본/GT/shared src/base/processor/parent hash, actual RGB crop 재현, 실제 LoRA 갱신/기본 parameter 동결/fresh reload를 검증한다. source-lock는 내용만 저장하지 않고 매neural 단계에서 참조 파일까지 확인했다. 코드 리뷰에서 위험층 실패 누락·잠금 미검사·미완료 학습 선택 경로를 학습 전에 고쳤고 RED→GREEN 기록을 보존했다. 전체 프로젝트 테스트가 통과했다고 주장하지 않는다.

학습 loop/checkpoint 592.69초, 모든 생성 인식 953.55초/23967호출, 실패0다. 학습 receipt 전체 962.72초에는epoch validation/fresh reload가 포함되므로 인식 시간과 중복 합산하지 않는다. processor 길이 검사28.16초, 성공 감사99.87초는 별도이며 초기 중단·개발·보고서·전송을 포함한 전체 작업 시간과 다르다.

Torch peak allocated 3.390GiB / reserved 4.908GiB다. host RAM까지 합한 peak가 아니다. 단계별 MemAvailable/PSI/free disk는 runtime과train.log에 남겼다. 기존 설치 환경과 NVIDIA RTX4090을 사용했고 추가 설치·유료 자원·공유 모델 교체0이다. 로딩 경고(rope/tied-weight 설정)는 원 로그에 보존했고 임의로 설정을 바꾸지 않았다. [자원 합계](resource-summary.json), [최종 검증](verification.json).

## 판단

**새 후보는 공개 영문 도식용으로 보존하고 범용 교체는 보류; 기존 운영 LoRA 유지.** 선택 후보가 없는 경우 이는 이번 데이터 감사·혼합·가중·2epoch 조건의 실패이며 추가 OCR 학습 전체가 불가능하다는 증명은 아니다. 공개 도식과 한글의 개선/회귀를 모두 보여 주고, 좋은 부분만 골라 채택 기준을 바꾸지 않는다. 운영 교체·후속 튜닝·추가 seed 탐색은 자동으로 이어가지 않았다.
