# 시각 검토와 한계

2026-11-13. 모델/GT/선택 기준을 바꾸지 않은 사후 진단이다. 사람의 전수 검수나 수식 구조 GT 구축을 대신하지 않는다.

## 비교 화면 QA

브라우저에서 전체 test9401·validation5506개를 검색/페이지 이동할 수 있고, 기존 GT 원문·세 조건 출력·실제 crop·원본 페이지의 고정 bbox가 함께 보이는 것을 확인했다. CER N/A3342개 필터, 더 나쁜 expert 선택 필터, 별도 수식46개 탭을 검증했다. desktop1440px/mobile390px에서 페이지 폭 넘침과 JS 예외가 없었다. 표 자체는 가로 스크롤한다.

- [전체 점수 화면](comparison-overview.png)
- [한글·혼합 bbox 화면](comparison-case.png): `hf-0008-line-0007`, position / RoPE 계산. parent를 선택해 추가 LoRA의 Role 오독을 피했다. 대소문자 차이에 따른 기존 GT 오류는 그대로 남는다.
- [수식 경로 화면](comparison-formula.png): `fc_a:writer6_14b / gt-161022`. crop의 작은 부호와 도형 경계가 함께 있고 두 base 경로 모두 출력에서 음수 부호를 놓쳤다. 구조 GT가 없는 상태에서 수식 프롬프트가 해결했다고 판단할 수 없다.

## 수식 입력·출력 대조 18개

사전 선택한 root/fraction 후보12개를 모두, `i=0 swapped=false` 두 개를 모두, 일반문자/코드 진단4개(`yes`, `sum=sum+i`, `T=B`, `update weights`)를 추가로 화면 대조했다. 46개 전체 원출력은 JSON/viewer에 있으며 이18개를 전수 의미 정확도로 일반화하지 않는다. [정확한 표본 목록](visual-sample-manifest.json).

- [표본1](visual/formula-1.png): Δ=b²−4ac와 두 근의 공식은 OCR:에서도 이미 LaTeX 형태로 나오는 사례가 있다. `writer17_14b / gt-54023`의 근호가 두 경로에서 N으로 잘못 표현된다.
- [표본2](visual/formula-2.png): `writer12_14b / gt-15028`에서는 수식 경로가 Output의 일부를 subscript처럼 표현한다. `writer12_7 / gt-114003`의 눈에 보이는 i=0은 OCR:에 있지만 수식 경로에서 빠졌다. `writer25_7 / gt-79001`에서는 수식 경로가 두 행을 array로 남겼다. 두 행 처리의 일관성을 확인하지 못했다.
- [표본3](visual/formula-3.png): `writer13_14 / gt-86007`은 formula가 Δ를 읽지만 끝 문자는 e로 바뀐다. `writer30_14 / gt-109007`은 두 경로 모두 식의 큰 구조를 표현한다. wrapper/공백 차이만으로 품질 향상이라 세지 않는다.
- [표본4](visual/formula-4.png): `writer6_14b / gt-161026`에서 두 경로 모두 Output과 분자의 표현이 크게 흔들린다. 일반 단어 yes가 수식 경로에서 y=5로 바뀌고, 코드 sum이 sin처럼 바뀌는 사례가 있다.
- [표본5](visual/formula-5.png): T가 Γ로 바뀌며, update weights의 일부가 수식 첨자/함수 형태로 나온다. 문자·코드 영역을 기호 포함만으로 수식에 보내면 추가 오류를 만들 수 있다.

본 비교는 base OCR: cap128 대 공식 Formula Recognition: cap512, 같은 낮은 pixel budget이다. prompt만의 효과나 수식 특화 LoRA 성능 비교가 아니다. 실행 성공46/46, 예외·cap0과 수식 구조 정확도는 구분한다. 이번에는 수식 경로를 bbox 라우터에 자동 연결하지 않는다.

## 라우팅 실패의 해석

한글-only test 오류415/2563은 유지했다. 한글·혼합 전체의 유일한 피해 전환은 영문 약어 `├ RoPE`를 parent의 `- Rope`에서 diagram의 `to Role`로 바꿔 오류3→4가 된 경우다. 이를 제외하거나 이 사례를 보고 threshold를 바꾸지 않았다. 공개 도식에서도 더 나쁜 expert 선택과 개선을 놓친 bbox가 남아 있다. 전체 목록과 분모는 REPORT.md/paired-analysis.json에 있다.

분류기는 source 스타일과 한글 의심도를 학습했으므로 최적 OCR expert의 정답을 직접 학습한 것은 아니다. 다음 검증은 짧은 영문 약어·기호·한글 혼합의 경계 사례와 실제 수식/코드 구분이 핵심이다. 기존 GT/두 LoRA를 이 관찰에 맞춰 수정하지 않았다.
