# 구현·평가 검토 기록

읽기 전용 별도 리뷰에서 Critical/Important 미해결0으로 확인했다. 리뷰어는 코드·산출물 검토만 수행했고 신경망 실행이나 파일 수정은 하지 않았다.

수정한 사항:

1. 요청 시간에서 누락됐던 JSON 직렬화/쓰기/flush를 포함하고 I/O와 request wall을 별도 기록했다.
2. paired AB/BA 실행의 물리 adapter 상태가 다른 방식의 다음 요청 비용에 영향을 주지 않도록 두 방식의 논리 상태를 따로 복원했다. 원래 bbox 순서 회복과 상태 연결 회귀 테스트를 통과했다.
3. 보고서 초안의 검출 평가 분모를 원행에서 다시 집계했다. 실제 GT가능1208/N/A3342이며 원행·GT는 바꾸지 않았다. 최종 보고서/검증은 실제 집계에서 분모를 유도한다.
4. Markdown 표의 영역 label에 포함된 구분자 `|`를 표시용 `/`로 바꿨다.

확인한 사항: runtime RGB 외 특징 차단, train/eval 원본·제공 writer 그룹 분리, 선택 기준의 test 전 고정, GT가능·두 expert 오류수 상이 집합의 선택 오류 분모, N/A·동률 처리, 모델 resident 출력 parity, cold 출력 일치, 수식 plain GT와 구조 정확도 구분, 기존 앱 설정/기본 경로 불변.

최종 브라우저/asset 검증과 원본·모델 보존 증거는 browser-verification.json / verification.json / local-verification.json에 별도로 남긴다.
