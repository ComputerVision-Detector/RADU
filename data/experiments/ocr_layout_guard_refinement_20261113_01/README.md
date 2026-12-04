# 결과 열기

comparison.html을 브라우저로 열면 assets의 원 crop·후보 overlay·실제 모델 입력과 A/직전 V1/이번 출력을 비교할 수 있다. REPORT.md가 전체 해석이다. 실패 사례와 개별 개선을 함께 제시했다. GT·LoRA·RADU 운영 코드는 변경하지 않았다.

selection-lock.json은 validation 선택 후의 동결, test-lock.json은 test 추론 전의 동결이다. validation-round1은 탈락한 첫 validation 구현/입력/결과다. 최종 방식은 layout.py의 layout-guard-v2이며 test 결과를 보고 수정하지 않았다.

모든 case 결과와 점수·분모·해시·자원·검증 기록을 포함한다. 참조 경로는 실행 서버 /home/user/Desktop/RADU 기준이다. assets/validation-gt/validation-det/variants의 영상은 묶음에 포함하지만 전체 원본 페이지·기존 모델/패키지/이전 실험은 중복 복사하지 않는다. 이 폴더는 오프라인 검토용 묶음이며 Mac에서 신경망 재실행 가능한 독립 설치본은 아니다.

bundle-manifest.json으로 다운로드한 파일의 SHA-256을 확인한다. local-verification.json은 전송 후 manifest·HTML 자산 참조 검증이다. verification.json은 서버에서의 원본 보존·동결·픽셀·독립 CER·브라우저 검증이다.
