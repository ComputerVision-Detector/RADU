# 완료 기록

2026-11-14 Asia/Seoul. 이번 실험을 완료했다. Test 결과에 맞춘 재학습·threshold 변경·후보 재선택은 하지 않는다.

- 기존 두 OCR LoRA/GT/검출/crop/순서/추론 설정과 기존 앱·배포를 보존했다. LoRA step0, GT수정0.
- Train11875개를 Korean1400/English9193/math-code1282로 파생하고 계수 합50/25/25를 실제 검사했다. 각 epoch에 모든train을 한 번씩 사용했다.
- 직전 spatial CNN 전체 state로 시작했고 구조·전처리를 유지했다. 24epochs/8928classifier steps, 8/16/24checkpoint를 validation으로 비교했다. Fit은 한 번이다.
- Epoch8/threshold9.762993024734341e-07을 test 전에 고정했다. Validation math FP4→4, English120→129와 수식 CER budget 실패로 strict adoptionFalse다.
- Test Korean native168개는 이전처럼0개 영문 오분기를 유지했다. 수식·코드 proxy FP는 native9→8/detected4→2로 감소했다. English FP는 native77→80/detected40→34다.
- 고정 수식218개 CER는 current22.45/previous22.76/new22.61%. Detected FC-A14.69/14.90/14.69%, detected hdBPMN10.12/10.30/10.40%다. 전 영역 동시 개선은 아니다.
- Native4851개는 고정 expert 출력 재사용, detected4550개×3방식은 새 OCR13650회. 오류/limit0, 원래 순서·route/text parity4550개씩 확인했다. 실제4페이지×3방식 bbox/순서/Text 계약이 같았다.
- 적재 후4550bbox 요청 시간은188.25/189.28/188.84초다. 작은 시간 차이를 속도 개선으로 일반화하지 않는다.
- 테스트18개와 브라우저23개, source29773/fit18/selection36/pipeline3개 해시 검증이 통과했다. 생성한 PNG4장을 직접 확인했다.

## 결정과 한계

Ruling: previous는 직전 precision 실험의 spatial CNN이다. 더 오래된 guard를 새 실험 baseline으로 바꾸지 않았다.

Ruling: 전사 기반 학습 층은 semantic 수식 GT가 아닌 proxy다. Korean을 우선하고 hyphen/코드 키워드 등의 경계 가능성을 공개했다. 원본 GT를 수정하지 않았다.

Ruling: 유효GT가 없는 detected3342개를 negative로 보지 않는다. 호출/시간 분모에는 포함하고 언어/CER는 N/A다. 검출 한국어GT는test2개뿐이며 주요 한국어 근거는native168개다.

Ruling: test 일부 개선으로 validation 실패를 뒤집지 않는다. 공유 운영은 current를 유지하고 새 callable의new모드는 연구용 진단으로 남긴다. 다음 가설은 언어 label과 실제 expert 오류 차이를 구분하는 라우팅 목표이며 아직 검증하지 않았다.

## 실패 보존

새 파생 strata 파일을 이전 실험에서 복사하려던 준비 경로 오류로 최초 audit이 중단됐다. NN은 시작 전이었다. 실제 파일 준비 통합 시험을 RED→GREEN으로 고치고 source 보존 검사를 통과한 뒤 한 번만 fit했다. audit-initial-failure.log/audit-test-red.log에 보존했다.
