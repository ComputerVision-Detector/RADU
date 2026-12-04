# 읽기 전용 리뷰

별도 reviewer가 코드·학습·선택·최종 결과를 읽기 전용으로 검토했다. 파일 수정과 NN/GPU/browser 실행은 하지 않았다.

- Train11875와 heldout 사이 source/crop 교집합0, train-only hardness, 실제50/25/25 계수 합을 확인했다.
- 직전 spatial 구조·전체 초기 가중치가 같고 LoRA step0임을 확인했다. 선택 잠금이 test scoring보다 먼저였다.
- 최종13,650출력/방식별4550, 오류0/limit0/중복0/원래 순서, route/text parity4550개씩을 원자료로 재집계했다. Runtime549페이지 기록의 방식별 논리 adapter상태가 유지됐다.
- Report의 한국어 오류·GT proxy FP·고정수식 CER·hot 시간/비율·4페이지 합이 JSON과 일치했다. N/A3342 유지와 strict 미채택 해석을 확인했다. 중요한 수치·해석 오류는 없었다.

## 작은 계획 표기 차이

계획의 threshold0 표현이 모호했다. 구현은 positive 최소점수가0일 때 동적 후보로0을 포함한다. 이번에는 양수여서 독립적인0은 평가하지 않았다. 실제 후보 목록과 잠금을 그대로 보존했고 test 후 재선정하지 않았다. 전부 보호하는0은 수식·영문 오보호 조건을 통과할 후보가 아니다. 이 사실을 REPORT에도 기록했다.

Metadata의 candidate_policy는 새 후보 설명이다. previous 모드가 실제 사용하는 정책은 previous-policy.json이며 worker의 mode별 코드와 고정 해시로 확인했다. Mode와 실제 적용 정책을 혼동하지 않도록 USAGE에 설명했다.
