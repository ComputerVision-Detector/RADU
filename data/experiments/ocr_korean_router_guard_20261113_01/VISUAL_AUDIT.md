# 비교 화면 확인

Headless Chrome으로 다음을 검사하고 생성한 PNG 4장을 직접 확인했다.

- Test 9,401개, validation 포함 14,907개 전체 검색·50개 단위 페이지 이동.
- 원본·고정 bbox·실제 crop·GT와 고정 LoRA/현재 라우터/보호 후보 출력 3개.
- 검출 CER N/A 3,342개와 분기 변경으로 악화된 사례 필터.
- 수식·코드 전사 별도 진단 365개, 구조 정답 부재 표시.
- 실제 RADU 4페이지의 처리 후 이미지, bbox와 현재/후보 출력 전환.
- Desktop·mobile 가로 넘침 없음, JavaScript 예외 없음, 이미지 로드 성공.

browser-verification.json의 21개 검사가 통과했다. comparison-overview.png, comparison-case.png, comparison-formula.png, pipeline-case.png에서 제목·기준선 라벨·분모·출력·crop·overlay가 읽히고 비교 대상이 구분됨을 확인했다. 이미지 assets는 인접한 기존 실험의 고정 파일을 재사용한다.
