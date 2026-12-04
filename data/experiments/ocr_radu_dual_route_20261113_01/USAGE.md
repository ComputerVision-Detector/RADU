# RADU 두 경로 OCR 사용

워크스테이션 `/home/user/Desktop/RADU`에 선택형 engine `paddleocrvl16routed`를 추가했다. 기존 엔진/기본값은 유지했다. 웹의 “한국어·영문 도식 라우팅 · 실험용 (GPU)”와 GPU0을 선택한다. 이미 실행 중인 오래된 backend는 새 선택지를 인식하려면 그 서버의 reload가 필요하다. 다른 서비스나 서버를 자동 종료/재시작하지 않았다.

```python
import cv2
from src.cv.ocr_engine import recognize
image = cv2.imread('/absolute/path/to/page.png')
text, details = recognize(image, 'paddleocrvl16routed', device='gpu:0')
```

반환값은 기존 `(text, {lines, metadata, ...})`다. 각 line의 bbox/id/순서는 기존 규약을 유지하고 `ocr_route`에 parent/diagram을 추가한다. `route_score`는 분류 점수이며 OCR 정답 신뢰도가 아니다. `confidence`는 None이다. metadata에는 두 adapter 해시, validation 채택 여부, 정책, 경로별 수, 분류·전환·추론 시간이 들어 있다.

기존 PP-OCRv6 검출·crop·정렬 뒤 RGB만 보고 bbox마다 한 모델을 선택한다. 불확실하면 기존 한국어 중심 LoRA로 돌아간다. 새 경로의 추가 학습은 사용자가 지정한 processed/radu manifest에 연결된 public native 전사9920개만 사용했다. 수식·코드도 plain-text OCR 대상이며 LaTeX 구조 정답으로 검증된 경로는 아니다.

새 모델·분류기·정책·코드는 배포 binding으로 고정돼 있다. validation 채택 실패일 때는 parent-only로 고정된다. 정책 파일이나 checkpoint를 손으로 바꾸면 해시 검증에서 중단한다. 새 선택을 원하면 별도 검증과 binding 갱신이 필요하다.

모델은 페이지마다 격리 worker에서 적재하며 한 페이지의 bbox들은 두 adapter를 상주시켜 처리한다. 보고서의 hot bbox 시간은 이미 적재한 경우이고 실제 웹 요청에는 detector/프로세스/적재 비용도 있다. pipeline-smoke.json의4페이지 기존/새 전체 wall은 그 비용까지 포함한다.

실험 실제 경로 `/home/data/ocr_radu_dual_route_20261113_01`, 프로젝트 링크 `data/experiments/ocr_radu_dual_route_20261113_01`. 보고서는 Mac의 같은 이름 폴더에 내려받았다. comparison.html은 인접 이전 실험의 immutable 이미지 assets를 상대 링크로 재사용하므로 폴더 하나만 옮기려면 bundle-manifest.json의 external_assets도 함께 옮겨야 한다. 서버에서 viewer를 열 때는 프로젝트 링크 경로를 사용한다.

실험 재검증은 `choose_model.py`가 validation 선택을 담당한다. `evaluate.py`는 validation/test 점수 계산만 허용하며 이전 select CLI는 막았다. 이미 완료한 학습·평가 stage는 파일을 덮어쓰지 않으므로 같은 폴더에서 재실행하지 않는다.
