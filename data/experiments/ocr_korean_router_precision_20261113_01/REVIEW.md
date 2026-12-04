# 읽기 전용 최종 리뷰

별도 reviewer가 코드·학습 분할·hardness 가중치·정책 잠금·최종 결과를 읽기 전용으로 확인했다. 파일 수정과 NN/GPU 계산은 실행하지 않았다.

- 사용한 crop26,782개가 원본 source lock과 일치했다. Train/validation/test의 source_sha와 crop_sha 교집합이0이고, train11,875개의 hardness 규칙과 class 내 정규화가 일치했다.
- 이전 CNN 코드·가중치·정책·validation/test 점수가 byte 단위로 같았다. 런타임 job에 GT/source/OCR 특징이 없음을 확인했다.
- 선별 범위 분리는 기존 strict 채택 조건을 완화하지 않았다. 최종 selection lock이 새 test 점수 계산과 추론보다 먼저 작성됐다.
- Fresh13,650개, 방식별4550개, 오류0·중복0·원래 순서, 고정 정책의 경로/출력 일치를 확인했다. Batch 구성에 따른 작은 부동소수점 차이는 점수 자체의 exact 일치 대신 route parity로 검증했다.
- 보고서의 CER·정확 일치·언어 분모와 hot/fullpage 시간 합이 원자료와 일치했다. FC-A·검출·수식 악화, validation 미채택을 숨기지 않았으며 중요한 오류를 발견하지 못했다.
- 검출 한국어 GT는 validation0/test2개뿐이라는 해석 한계를 보고서에 명시했다. 한국어 성과의 주된 근거는 native168개다.

확인하지 않은 일반화나 모델 인식 성능 개선을 추정하지 않았다. 기존 LoRA의 원래 한국어 오류를 이번 분류기 개선으로 해결했다고 표현하지 않는다.
