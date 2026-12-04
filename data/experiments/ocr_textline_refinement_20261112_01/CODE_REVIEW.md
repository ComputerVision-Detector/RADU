# 독립 검토

2026-11-13. 읽기 전용 별도 검토자가 설계·코드·validation/test 9698개 사례·점수·잠금값·보고서를 검토했다. 결과를 무효화할 치명/중요 오류는 발견되지 않았다.

모든 method 점수의 별도 Levenshtein/NFC+공백 정규화 재계산에서 불일치0, corpus의 GT·scope·bbox·입력hash 등 필드변경0, 이전 A/B/C 출력·점수 변경0이었다. 같은 입력hash의 다른 출력 충돌0, validation/test crop hash 및 page중복0이었다. GT·리뷰·인식 출력이 행 후보에 들어가는 경로는 발견되지 않았다. 접근 가능한 선택/추론/helper 잠금값이 일치했다.

i=0은 내용 복구지만 공백 차이가 남아 완전 일치가 아니고, until in time은 one_text_level fallback으로 미해결이라는 해석을 확인했다. A/NEW 길이한도0, 이전 B5/C1 한도 도달은 점수에 포함돼 있었다. metadata 교정은 OLD_B/C 개입 수0→772 두 필드만 바뀌었으며 점수에는 영향이 없었다.

설명 보강: clean validation의 실제 개입은1개/24자뿐이고, 전체 validation297개는993→1034오류로 악화됐다. 이 수치를 보고서/HTML 표에 직접 추가했고, 사전 고정한 scope 위험69개의325→367악화도 명시했다. clean의1문자 개선을 validation 전반의 개선으로 표현하지 않는다.

향후 재사용 시 보강할 경미한 한계: evaluate.py의 자동 adopt 조건은 clean mixed CER/exact/CI/failures를 검사하지만 공개 도식 회귀나 의미상 새 누락을 직접 거절하는 조건은 없다. 이번 adopt=false와 운영 미적용 결정에는 영향이 없다. 잠근 선택/추론/평가 코드를 test 후 고치지 않았고, 다음 실험에서 일반 배포 판정기로 재사용한다면 별도 의미/공개 도식 gate를 먼저 보강해야 한다.
