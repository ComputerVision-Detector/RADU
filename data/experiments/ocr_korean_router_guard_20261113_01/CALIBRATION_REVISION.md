# Validation 단계의 한 번의 보수적 보정

초기7개 threshold는 OCR·영문/수식 유지 조건은 통과했지만, 모든 threshold에서 GT에 한글이 있는2개 validation bbox를 새 expert로 보냈다. CNN 점수는0.001386과0.004827이었다. 해당 두 건은 숫자/작은 한글 제목과 혼합 문구이며 이를 GT에서 제외하지 않았다.

test CNN 점수·새 routing/OCR 결과를 확인하기 전에, validation에서 **현재 router가 diagram으로 보낸 한글GT 양성들의 최소 CNN 확률×0.5**를 추가 threshold 하나로 평가한다. factor0.5는 float/batch 미세차이의 여유를 두는 결정이며 test 어휘/파일명/출력을 사용하지 않는다. 기존7개와 이1개의8개 비교에서 종료한다. 이 하나도 비용 조건을 통과하지 못하면 미채택으로 남긴다.

classifier 재학습·LoRA 학습·GT 수정0. 초기7개 정책/실패선택·코드는 validation-grid-initial/에 보존했다. 이 보정은 validation 탐색이며 확증 검정이나 사전 고정8개였다고 표현하지 않는다.
