# 검토와 수정 기록

별도 읽기 전용 리뷰에서 계획·학습/분류 코드·설치4hook/2모듈·완료 산출물을 확인했다. 최종 Critical/Important 미해결0.

test 전에 수정한 두 실제 회귀(테스트 RED→GREEN):

1. validation 무통과 시 policy만 parent-only로 만들고 지표는 실패한 후보의 값을 표시하던 문제. baseline 지표/새 선택0으로 기록하고 진단 후보를 별도로 보존했다.
2. 세 번째 bbox 실패가 결과 반환 전 중단돼 기록되지 않던 문제. 예외 결과를 실패 저널에 먼저 저장한 뒤 중단한다.

또한 이전 evaluate select CLI는 새 binding과 다른 policy를 덮어쓸 수 있어 CLI에서 차단했다. 선택은 choose_model.py만 담당한다. 수정 전 코드·training-lock·수정 내역·회귀시험은 pre-selection-review/와 review-red.log/review-green.log에 보존했다. 실제 train.py/학습 입력·하이퍼파라미터·품질 기준은 바뀌지 않았고 optimizer 추가 실행0이다.

원래 training source lock은 runtime에서 새 선택 adapter 두 파일이 추가되기 전의 바이트 SHA와 정확히 같게 별도 보존했다. 복구 근거와 동일 해시는 pre-selection-review/training-source-reconstruction.json에 있다. 실제 학습 원본과 현재 runtime 모델 binding을 구분한다.

확인한 증거: source29483개·4종 lock·설치6파일·수정 전4파일 백업 해시 일치, 테스트27+기존 backend13+encoder4=44개 통과, 실제4페이지 baseline/router의 bbox순서 일치와 Text/관계 전달, hot·전체page 시간의 범위 구분, N/A/한글 회귀/탐색 test·수식 구조 미검증 표시.

시각 화면·외부 이미지 bundle의 로컬 완결성은 browser-verification.json/local-verification.json에 별도로 기록한다. ResourceWarning과 기존 Starlette/Paddle 환경 경고가 로그에 남아 있지만 테스트 실패는 없었다. 공유 패키지는 변경하지 않았다.
