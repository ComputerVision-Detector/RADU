# RADU 두 경로 OCR 파이프라인 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans task by task.

**Goal:** 기존 LoRA를 보존하고 사용자가 지정한 data/processed/radu 목록의 원본 OCR 전사만으로 영문 도식 후보를 새 학습해 bbox 분류/선택형 RADU OCR 경로로 연결한다.
**Architecture:** PP-OCRv6 detector/crop/순서 유지 → RGB 기반 보수적 분류 → 기존 한국어 중심 parent 또는 새 public-only adapter → 같은 RADU lines/metadata. base 하나+adapter 둘 상주, bbox당 인식 한 번, 순서 복원. 불확실하면 parent. 새 backend만 선택형 추가하고 기존 기본값은 유지.
**Tech Stack:** 기존 Paddle detector 격리 subprocess, Torch/PEFT BF16 SDPA, PIL/NumPy 분류기. 다운로드/설치/유료 서비스 없음.
**Spec:** 2026-11-13 사용자: 기존 약160페이지 LoRA 경로와 data/processed/radu JSON train 경로를 분리하고 bbox classifier를 통해 RADU 파이프라인에 연결. 해당 JSON이 데이터 범위임을 사용자 후속 답변으로 확인.

## 근거와 제한

- 실제 manifest: train502(FC-A194/hdBPMN308), validation158, test184. completion은 도형/관계 GT이고 OCR 전사를 금지하는 구조 추출 지시다. 이를 OCR label로 쓰지 않고 이전에 감사/원본에서 복구한 native 전사를 재검증해 사용한다.
- 사용자 언급40GB와 달리 이 manifest는 전체 raw130GB 또는 별도 UniMER/MathWriting 수식 묶음을 포함하지 않는다. 범위를 임의 확대하지 않는다. 영어와 수식이 섞인 도식의 plain-text OCR 경로이며 LaTeX 구조 특화 모델이라 주장하지 않는다.
- 기존 parent ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5, prior diagram76f06a1600f4fa5994de3f029c3fdbc2f12fd5dcfa743537cc4eed72ac31f690, base/GT/splits/crops/과거결과 보존. 기존 parent는 혼합 자료로 학습돼 순수 한국어 전용이라고 부르지 않는다.
- 새 candidate는 parent에서 새 optimizer로 시작하고 public train9920(FC1593/HD8327)만2epoch/2480step. batch2×accum4, lr1e-5, wd.01, warmup10, clip1, seed42, 두 공개domain loss mass각.5. 기존 한국어 LoRA는 수정하지 않는다.
- 기존 train quarantine/crop/GT 그대로. validation5506(native4739+det767), test9401(native4851+det4550) 고정. 독립 신규 test라고 부르지 않는다. CER N/A는 유지하고 detector 성능이라고 해석하지 않는다.
- 기존 RGB classifier 두 head를 고정 재사용. 새 checkpoint별 validation30정책(threshold .5/.75/.9/.97/.995 × aspect12/None × hangul .01/.05/.2), 기존과 같은 qualifies 규칙. 통과조합중5domain CER평균 최소, tie적은 새adapter선택. checkpoint와policy는 test 전에 잠근다. 둘 다미통과면 parent-only fallback, 새모델 자동채택 없음.
- 핵심 inference OCR:, BF16/SDPA, batch1 left padding, greedy/beam1, 매cropseed42, token128, pixels112896/200704, seq768 고정. formula prompt 자동사용 없음. 코드/문구→수식화와 i=0 누락을 피하려고 공식formula별도진단을 본경로에 합치지 않는다.
- 시간 예상 기존실측기반: 학습8–10분, validation8분, test10분, pipeline기능검증2–5분+I/O/보고. 총20–30분 근사. actual기록. 새아티팩트는 /home/data 전용폴더(여유967GiB), 프로젝트디스크8GiB최소유지, 타인GPU작업/프로세스/기존파일삭제 없음.

## Tasks

- [ ] 1. manifest/reference/native GT·분할·이전파일hash 확인, public-only 학습행과 runtime jobs binding. 실패 테스트: 구조completion배제/manifest밖데이터배제/GT를runtime분류입력으로못보냄.
- [ ] 2. 새public-only training2epoch, 각epoch validation예측, 실제optimizer/frozen base/부모hash/reload 증거. validation만으로 checkpoint+policy선택/잠금.
- [ ] 3. 고정native test 새후보추론+기존출력재사용, 실제검출bbox parent/router freshpaired 시간 및전체N/A 포함평가. 이전route는고정출력replay비교.
- [ ] 4. RADU선택형backend +worker/registration(최소hook), 기존detector/crop/order/RADUline schema유지. CLI/callable과기존backend회귀테스트. 수식은plain OCR 범위/별도미검증표시.
- [ ] 5. 새backend실제page smoke, 수식표현/i=0/일반문자분모별비교, 실패사례/자원/보존검증/보고서·전체사례화면. 코드리뷰.

## Review Focus

- 구조labels를OCR 전사로 오인하거나 manifest외수식소스를 섞지 않는지.
- 새 training이 public-only이고 parent/GT/다른실험frozen파일이 보존되는지.
- runtime classifier는 RGB만 보고 오라우팅·N/A가성능/시간분모에남는지.
- 모델묶음처리후bbox/읽기순서/RADU기존라인schema와기본backend가유지되는지.
- 수식의plain전사정확도와LaTeX구조정확도를구분하고 검증안된formula prompt로자동전환하지않는지.

## Ledger

Ruling: 사용자가 재확인한 processed/radu JSON이 범위이며 '40GB'를 근거로 다른 원본수식소스를 확장하지 않는다. 실제사용가능수와수식구조GT의부재를 보고한다.
Ruling: 새 실험과대용량출력은외장 /home/data 전용디렉터리, dirty shared checkout의기존파일은hash와backup을남기고 선택형backend 최소hook만추가한다. 로컬은기존 feature branch codex/text-bbox-labeling을재사용한다. worktree를새로만들면현재uncommitted 기존LoRA통합코드가빠지므로현체크아웃을유지한다.
