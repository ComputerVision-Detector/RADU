# 읽기 전용 코드·측정 보고서 리뷰

별도 reviewer가 학습 전에 감사/학습/선택 코드를 검토하고, 학습 후 실제 validation/test·보고서 수치를 확인했다. reviewer는 파일 수정·신경망 호출·추가 학습을 하지 않았다.

학습 전 Important3건을 모두 수정했다.

1. 공개 validation 위험층의 실패/cap이 clean 선택 지표에 가려질 수 있던 경로를 막았다. 전체 domain의 실패/cap을 전달하며 회귀 테스트 RED→GREEN.
2. source-lock 파일의 hash만 검사하고 참조한 파일을 검사하지 않던 경로를 고쳤다. 모든 공유 runtime src 의존성을 추가 바인딩하고 neural 단계마다 원본/base/processor/parent/코드를 실제 검사한다. 변경된 참조 파일을 거절하는 테스트 RED→GREEN.
3. epoch 결과만 있으면 실제 갱신/기본 동결/fresh reload 검증 실패 후에도 선택할 수 있던 경로를 막았다. 완료 receipt·step·실제 갱신·동결·8개 재로딩 성공이 필수이며 선택 잠금에 포함했다. 회귀 테스트 RED→GREEN.

총15개 관련 테스트 통과. pre-neural-lock-amendment.json은 이 실행 보호 보강을 기록하며 데이터/학습 레시피 변경이나 hyperparameter 탐색이 아니다.

실측 리뷰는 validation14217개를 별도 DP로 재계산하고 ID/분모/오류/정확 일치/실패0을 대조했다. 공개 test의 FC-A693 annotation namespace와 XML stem 유일성도 확인했다. 최종 보고서는 한글·혼합 validation2오류 감소와 한글-only6오류 증가를 명시한다.

최종 test에서 기존→새 CER는 한글·혼합15.34→16.09%, FC-A25.34→13.79%, hdBPMN18.71→13.55%다. reviewer는 전 영역 개선·전체 페이지 개선·새 데이터만의 인과 효과를 주장하지 않음을 확인했다. 전체9590사례,23967생성 호출(48sentinel/reload 포함)과23919독립 점수의 단위도 일치했다.

남은 Important blocker는 없다. test 재사용/탐색 성격과 bootstrap 링크·혼합 변화의95%구간이0을 포함함을 본문에 보강했다. 통계적으로 모집단 악화를 확증했다고 표현하지 않는다. 모델 선택을 바꾸거나 재학습하지 않았고 기존 운영 LoRA를 유지한다.
