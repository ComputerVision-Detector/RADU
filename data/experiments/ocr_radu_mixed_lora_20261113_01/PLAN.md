# RADU train 혼합 LoRA 검증 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 기존 LoRA·GT·운영 코드를 보존하고, 감사한 기존 train+RADU train으로 추가 학습한 후보를 validation에서 선택하고 기준선과 비교한다.
**Architecture:** 기존 고정 processor/LoRA/단일 입력 추론을 재사용한다. 새 실험 폴더의 감사·학습·평가 코드만 추가한다. 기존 실험과 공유 src/config/환경은 수정하지 않는다.
**Tech Stack:** 기존 RTX4090/PyTorch/Transformers/PEFT, PIL/OpenCV CPU 감사, 기존 Python 가상환경.
**Spec:** 사용자의 2026-11-13 요청 및 아래 고정 프로토콜. 사용자가 기존 제안의 실행을 명시적으로 승인했으므로 추가 승인 없이 범위 안에서 진행한다.

## Global Constraints

- 기존 LoRA adapter SHA256 ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5 보존. 새 output에서만 기존 언어 attention LoRA를 학습한다.
- GT 원문·bbox·원본·분할·검출·전처리·crop/읽기 순서·앱·패키지·드라이버 불변. 학습/평가용 native GT crop의 복사본만 새로 만든다. 예측을 정답으로 쓰지 않는다.
- RADU JSON 구조 completion을 OCR GT로 쓰지 않는다. FC-A category=text의 text와 hdBPMN words XML의 name만 실제 원본 이미지와 연결한다. 두 upstream COCO split의 image/annotation ID는 서로 다른 namespace다.
- 기존 train은 감사 후2341 crop/108페이지의 clean-train을 출발점으로 사용한다. 기존 validation244/제외53 및 test235는 학습에 추가하지 않는다. 제외/유사성 때문에 추가 보류되면 사유를 기록한다.
- 디스크 free8GiB 이상 유지, 새 산출물2GiB 목표. 기존 모델/환경 사용, 설치/다운로드/유료 자원/타인 프로세스 종료/기존 파일 삭제 없음. 다른 neural 작업이 있으면 새 neural 실행은 보류한다.
- 이미 반복 사용한 validation/test의 탐색 비교다. 공개 RADU는 제공된 writer groups를 감사하되 기존 한글 필기의 필자 독립성·사전학습 오염은 보장하지 않는다.

## Review Focus

- 구조 라벨·빈 전사·prediction이 OCR 정답으로 유입되지 않아야 한다.
- 정확/유사 이미지·crop 및 writer group이 train/eval 사이를 넘는 경우 train을 보류하고 평가 분모는 유지해야 한다.
- 전사 충돌, 이웃 GT 포함, 잘린 bbox 등은 학습에서 보류하되 원본 GT는 바꾸지 않는다.
- 학습 loss는 assistant completion만, causal shift 적용. 마지막 짧은 누적 batch의 샘플 분모가 맞아야 한다.
- 모델 선택은 고정 validation만 사용하며 언어/단위가 다른 crop을 대량 단어 분모로 합쳐 성공을 주장하지 않는다.

## 고정 프로토콜

1. train502/validation158/test184페이지와 기존 OCR 페이지를 전후 hash로 묶는다. source SHA/decoded RGB SHA/ID/group 교집합을 확인한다. 전체 페이지의 aspect 유사+64bit pHash 거리<=4를 유사 후보로 보고 train/eval 사이 해당 train 페이지를 보수적으로 보류한다. 같은 template와 실제 중복은 구분해 예시/한계를 공개한다. 같은 train의 유사 후보는 해시가 같지 않으면 자동 합치지 않는다.
2. 실제 문자 native GT를 복구한다. 빈 전사/잘린·무효 bbox/이웃 GT10% 이상 포함은 train에서 보류한다. 정확 crop 중복은 하나만 유지하고 충돌 전사는 보류한다. train/eval 정확 crop 중복은 train에서 보류한다. 같은 단어 문자열만 같다는 이유로 중복이라고 하지 않는다.
3. validation은 기존244와 RADU158페이지의 native GT 전체를 사용한다. 기존244의 scope 위험 및 공개 이웃 중첩은 별도 층을 함께 보고한다. 주 선택은 기존244, 공개 각 dataset의 clean native 단위다. 전체 분모도 숨기지 않는다. test는184페이지의 native4616+기존235로 고정한다.
4. 단일 혼합 학습 조건,2epoch, AdamW lr1e-5/weight_decay.01, batch2/누적4, warmup10step→cosine10%, clip1, seed42. 모든 통과 train 입력을 epoch마다1회 사용한다. 한글·혼합 기존 train50%/FC-A25%/hdBPMN25%의 기대 loss 비중을 위해 domain 크기의 역수로 per-example completion CE를 가중한다(한 batch 안에서 재정규화하지 않음). 다른 loss·adapter·hyperparameter 탐색 없음.
5. BF16/SDPA, OCR:, pixels112896/200704, sequence768, inference batch1/left padding/입력마다seed42, greedy1beam/token128 고정. processor로 학습 입력의 길이를 사전 점검하고 budget 초과는 원문을 자르지 않고 보류한다. 8crop/1step smoke는 별도 adapter에만 쓰고 본 학습 출발점으로 쓰지 않는다.
6. parent와epoch1/2를 같은 validation에 평가한다. 각 주 domain에서 CER 비회귀/정확 일치 비감소, 기존 한글-only CER+0.5%p 이내, 공개 full native CER+0.5%p 이내, 실패/길이 cap0, 새 공개 domain 중 CER0.5%p 이상 개선을 모두 통과한 후보 중3domain CER 산술평균 최소를 선택한다. 미통과시 parent 유지. loss 감소로 채택하지 않는다.
7. 선택된 새 후보가 있으면 hash로 잠근 후 기존 parent와 고정 test4851crop에서 비교한다. test 재선택/추가 튜닝 없음. parent가 선택되면 새 test는 중복 실행하지 않고 실패 후보와 validation 비교를 남긴다. 실제 페이지 검출/행처리 비교는 이번 범위가 아니다.
8. 관련 테스트와 실제 갱신·동결 hash·fresh reload·분모/CER 독립 재계산·원본/앱 hash를 검증한다. 모든 학습·추론 호출과 실패·자원/시간을 기록한다. 성공/실패·오탐/미완료를 포함한 보고서와 검토 가능한 비교 화면을 로컬에도 복사한다.

## Tasks

- [ ] 감사/선택/CE의 RED→GREEN 테스트, audit.py로 전사·분할·중복·입력/가중치 해시 고정.
- [ ] CPU processor 길이 검사와 최종 train/validation manifest·자원 산정 고정. 감사 기준 변경은 neural 전 사유를 남긴다.
- [ ] baseline→smoke→2epoch 추가 학습, epoch별 validation, 동결/실제 변경/fresh reload 검증.
- [ ] validation만으로 선택, 조건부 fixed test, 독립 점수/원본 보존/전체 코드 리뷰.
- [ ] 보고서/비교 화면/해시 묶음 생성과 로컬 검증.

## Ledger

Ruling: 공유 체크아웃에 다수 기존 변경이 있어 새 실험 디렉터리만 격리해 사용한다. 기존 branch/src에는 쓰거나 stage/commit하지 않는다. 잘못되면 실험 코드 분리가 불충분할 수 있어 원본·앱을 전후 hash로 확인한다.
Ruling: 사용자가 앞서 제안한 감사→혼합 추가학습→validation 선택→기준선 비교의 실행을 승인했다. 같은 범위의 단계마다 재승인을 요청하지 않는다.
초기 확인: SSH 재인증 성공. RTX4090 타인 neural 작업 없음, MemAvailable 약41GiB, disk free12.81GiB. RADU manifest502/158/184, ID/파일SHA/writer group 교집합 모두0.
감사 완료: 실제1007페이지의 파일/RGB SHA·pHash 기준 cross-split 중복/유사 후보0. train hdBPMN1페이지는 native word XML 없음으로 제외했다. FC-A 문자 GT 없는 train35/validation12페이지도 OCR 학습/일반 CER에 임의 정답을 만들지 않는다.
감사 완료: 이웃 GT 중첩4733개 보류(기존386/신규4347), exact crop 중복/전사 충돌0. 최종 train mixed1955/FC-A1593/hdBPMN8327=11875. processor 최대sequence325, 길이 보류0. validation4739/test4851의 분모는 고정했다.
Final review: fixed 전체 validation의 위험층 실패/cap도 선택을 막도록 수정 — 회귀 테스트 RED→GREEN. fixed 원본/공유 runtime 파일 hash를 단계마다 실제 검사하고 src 의존성 바인딩 보강 — source drift 테스트 RED→GREEN. fixed 학습의 실제 갱신/동결/fresh-reload 성공 receipt가 없으면 선택 불가 — receipt 테스트 RED→GREEN. 신경망/optimizer 실행 전 수정이며 새 학습 조건을 탐색한 것이 아니다. 관련15개 테스트 통과.
