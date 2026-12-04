# 비교 화면 검증

Headless Chrome22개 검사와 PNG4장 직접 확인을 마쳤다.

- Test9401개, validation포함14907개 전체 검색·50개 페이지 이동·빈 결과 처리.
- 원본·고정bbox·실제crop·GT와 고정 기존 LoRA/현재/이전/새 출력4개를 함께 표시.
- N/A3342개와 이전 후보보다 악화된 사례 필터, 수식·코드365개 별도 진단.
- 실제4페이지·라우터3종 전환, 각 처리 이미지·bbox와 OCR→Text 결과.
- Desktop/mobile 가로 넘침 없음, JavaScript 예외 없음, 이미지 로드 성공.

comparison-overview.png, comparison-case.png, comparison-formula.png, pipeline-case.png에서 기준선·후보 라벨, 분모, crop, 원본 overlay와 출력이 구분되고 읽힘을 확인했다. 이미지 assets는 인접 기존 실험의 고정 파일을 재사용한다.
