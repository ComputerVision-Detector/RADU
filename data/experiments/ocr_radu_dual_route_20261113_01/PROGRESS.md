# 완료 기록

- manifest 범위 확인: 사용자 지정 processed/radu만 사용, 외부 수식 소스 추가0.
- 새 public-only continuation:9920crop,2epoch,2480optimizerstep,19840trainingforward,base/parent 보존,reload8일치.
- validation60조합 중52개 통과,epoch2+고정정책 선택 후 test 잠금.
- 새 native test4851개와 검출4550개×2방식 fresh 추론, counterfactual/cold 진단 완료.
- 선택형 engine paddleocrvl16routed 추가:새 모듈2개/기존hook4개,기존엔진·기본값 유지.
- 실제4페이지의 기존/새 full RADU 실행8회, bbox/순서/Text/관계 전달 확인.
- 테스트44개, 모델·입력·GT 해시 및 독립 점수·브라우저 검증 통과.
- 최종판단:영문 도식 개선,한국어 소폭 회귀.새 경로는실험용,범용기본전환보류.수식구조미검증.

학습/선택 기준으로 고정한 PLAN.md는 실행 후 수정하지 않았다. 완료 상태와 판정은 이 파일과 REPORT.md에 남긴다.
