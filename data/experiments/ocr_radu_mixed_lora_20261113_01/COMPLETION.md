# 실행 완료 기록

원래 PLAN.md는 신경망 실행 전 잠금 대상이므로 체크박스를 사후 수정하지 않고 완료 증거를 별도 기록한다.

- [x] SSH 재인증, AGENTS/환경/GPU/디스크/기존 변경 확인.
- [x] 구조 JSON과 실제 OCR 전사 구분, native 원문/좌표 복구, 페이지·crop·필자 그룹 누수/중복/충돌 감사.
- [x] native GT 누락1페이지 명시적 제외, 이웃 GT4733crop 보류. 원문/원본/분할 수정0.
- [x] train11875/validation4739/test4851 입력과 학습/추론/선택 기준 잠금. processor 길이검사 최대325, 초과0.
- [x] 기존 parent baseline4739 및 과거244/반복8 재현.
- [x] 별도 smoke8입력/1step 실제 갱신·기본 동결·재로딩 확인.
- [x] 본 학습2epoch/2970step/23750입력, checkpoint/optimizer/RNG 보존, 비학습 parameter digest 불변·fresh reload 확인.
- [x] validation만으로epoch2 선택, SHA256 76f06a1600f4fa5994de3f029c3fdbc2f12fd5dcfa743537cc4eed72ac31f690 고정.
- [x] 고정 test4851crop에서 기존/새 모델 비교, test로 재선택/추가 학습 없음.
- [x] 원본14286파일 hash,21465GT·RGB,23919독립 점수, 관련15테스트와 브라우저 검증.
- [x] 전체9590사례 비교 화면과 보고서·새 학습 산출물 보존.

판단: 공개 영문 도식의 native OCR CER는 추가 개선됐다. 한글·혼합 test는 관측 CER가15.34→16.09%로 증가해 범용 운영 교체는 보류한다. 기존 운영 LoRA/GT/코드 불변이며 새 후보는 별도 보존한다. 이 test는 반복 검토된 탐색 자료이고 페이지 end-to-end/독립 일반화 검증이 아니다.
