# 비교 화면 확인

Headless Chrome23개 검사와 PNG4장 직접 확인을 마쳤다.

- Test9401/validation포함14907개 전체 검색과50개 단위 페이지 이동.
- 원본·bbox·crop·GT 및 고정parent/현재/직전/새 출력4개.
- GT 파생 Korean/English/math-code 층 필터, N/A3342, 악화·개선·오보호 사례 검색.
- 고정수식·코드365개 별도 진단과 구조GT 부재 표시.
- 실제4페이지×3라우터 처리 이미지·bbox·OCR→Text 전환.
- Desktop/mobile 가로 넘침 없음, JavaScript 예외 없음, 이미지 로드 성공.

comparison-overview.png, comparison-case.png, comparison-formula.png, pipeline-case.png에서 라벨·분모·GT proxy 표시와 출력·crop·overlay가 구분되고 읽힘을 확인했다. 이미지 assets는 인접 기존 실험의 고정 파일을 재사용한다.
