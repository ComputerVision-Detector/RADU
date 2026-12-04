# 한국어 bbox 보호 분류기 개선 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans task by task.

**Goal:** 두 고정 LoRA/GT/검출/crop/순서를 유지하고 기존160여장 train의 한글 포함 전사를 학습한 시각 분류기로 한국어 오라우팅을 줄인다.
**Architecture:** 현재 source/Hangul HOG 라우터는 기준으로 보존한다. 별도 grayscale high-resolution multi-instance CNN(한글 포함)으로 현재 새LoRA 선택 bbox 중 한국어 의심을 parent로 되돌린다. 원래 parent를 새LoRA로 올리는 전환은 없다. OCR 출력 규약을 유지한 별도 callable로 구현하고 공유앱 기본값/기존배포파일을 덮어쓰지 않는다.
**Tech Stack:** 기존 PIL/NumPy/Torch/PEFT/safetensors. 외부 가중치/설치/유료0. classifier만 학습, LoRA optimizer0.
**Spec:** 사용자2026-11-13: 기존LoRA·GT고정,160여장train 활용 한국어bbox분류 개선, validation에서 기준선택 후 test의한국어회귀/영문·수식/실시간비교.

## Global Constraints

- parent ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5, 영문9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05 고정. GT/원본/split/crop/추론seed42·OCR:·BF16 SDPA·greedy·batch1·token128·pixels112896/200704 고정.
- classifier train: 기존 감사 후 train1955개+공개9920=11875. positive는 GT에 한글/Jamo가 하나라도 있는 crop, mixed도positive. 기존자료의validation/test는fit에서제외. 기존train보류386개는불확실GT범위때문에재도입하지않는다. GT를수정하지않고 언어포함label은파생메타만저장.
- CNN1회 seed42/12epoch/AdamW lr.001 wd.0001/batch32/BCE pos_weight=negative/positive. grayscale normalized ink,높이64/폭256/stride192 타일,한bbox타일logit max로MIL. Conv32/64/96/128(k3 stride2)+ReLU,globalmax+mean→linear1. BatchNorm/dropout/외부backbone 없음. 대비/약한blur만trainaug; OCR 입력에는 적용안함. 전체glyph보존, 타일32초과면불확실parent. final12epoch만사용, 구조/seed탐색없음.
- validation5506/test9401동일범위. 두 고정expert출력은정확해시/config 일치시에만replay. 기존모델출력검증겸 실제det4550×현재/개선 두 방식freshpaired 실행. N/A3342유지. native/검출·행/단어/영역을합쳐CER안만듦.
- threshold [.005,.01,.02,.05,.1,.2,.4]7개만validation비교. 한국어GT포함bbox의새expert선택0, mixed전체/한글only CER≤parent·정확일치≥parent; 공개각native clean/all·검출 CER≤현재router+.005 및수식/코드native CER≤현재+.005, 공개개선의90%이상유지. 통과중5영역CER평균최소, tie적은guard, 통과없으면명시적미채택(기존동작유지)으로기록. test전에weights/threshold/code잠금, test후수정없음.
- runtime classifier입력은RGB뿐. GT/경로/id/source/OCR텍스트를특징으로주지않는다. bbox당실제OCR1회. 작은CNN은분류용이며OCR모델인코딩/숫자연산/weights변경없음.
- 기존 currentpipeline/experiments 유지. 새 /home/data 전용폴더. 공유환경/드라이버/타인프로세스/서비스손대지않음. 프로젝트여유8GiB보호. 단순한읽기외신경망시작전최신GPU작업/자원확인.
- 실제한글피해4사례는이미본탐색test. 사례맞춤규칙·test학습·threshold재선택없음. 제공writer/sourcehash 분리 재확인, 독립일반화주장금지. 수식은plain전사만,LaTeX구조미검증.

## Tasks / Interfaces

- [ ] audit.py: 이전현재deployment/source/model/GT/분할hash 확인, trainlabel·합쳐진expertcache·jobs·기존scores 준비. test_protocol.py: 한글/혼합label, train만허용, guard가parent→diagram 승격불가, threshold/fallback 검증.
- [ ] guard_net.py/fit.py: 순수전처리+MIL CNN, classifier12epoch만학습, trainexposure/수치/freeze/직렬화parity. test_guard.py: 타일전체범위/빈bbox거부/overflow보수처리/다중타일max보존.
- [ ] select_policy.py: validation만읽고7threshold의오분류/CER/영문유지율평가, 적합기준/weights/정책잠금. 테스트에는선택코드가접근하지않는다.
- [ ] worker.py: test replay+동일GPU183page paired 현재/개선 realinfer, independentadapterstate/I/O/분류/CNN/GPU peak·RAM PSI. 순서/출력고정cache동일 검증.
- [ ] radu_guard.py/page_worker.py: 현재와같은det/crop/RADUline규약의별도callable. 실제4page current/improved fullpipeline ABBA, Text/관계전달/기존배포hash보존, GPU작업종료.
- [ ] analyze/report/verify/browser: 한국어포함/한글only/영문·수식각분모와성능, misroute오류,bootstrap/실측범위, 의심사례원본비교와fullpage결과. 읽기전용리뷰/로컬bundle해시.

## Review Focus

- 160장전체를train으로오인하거나 영어혼합을무조건한글positive로두지않는지.
- 타일별약한label 대신bbox전체MIL을사용하고 crop일부만보고빠진한글을negative로만들지않는지.
- 새guard는현재parent를diagram으로올리지않고 영문이득손실을숨기지않는지.
- validation기준에만사용하고 이미본test의어휘/파일명을규칙으로쓰지않는지.
- 모든classifier/load/전처리/I/O포함실측, expert/GT/N/A/원래순서/공유코드해시보존.

## Ledger

Ruling: 사용자승인범위는분류개선·비교이며 현재배포파일은baseline으로보존한다. 개선모듈은동일OCR계약의별도버전이며 기존앱기본값은바꾸지않는다.
Ruling: 원래train1955중한글포함을positive로삼고영문555+공개자료를negative로사용한다. 기존한글보조HOG는이미이label을썼지만해상도/색스타일shortcut한계가있어고해상도grayscale MIL CNN을추가한다. 현재2LoRA출력을다시학습하지않는다.
