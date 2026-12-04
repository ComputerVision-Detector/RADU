# 한국어 보호 후보 사용

기존 운영 라우터와 두 LoRA·GT는 유지했다. 새 CNN은 train만으로 학습했고 validation의 엄격한 채택 기준을 통과하지 못했다. `guard-policy.json`은 disabled이고 기본 callable은 기존 라우터 결과를 그대로 반환한다. 보고서의 개선 후보를 재현하려면 **diagnostic=True**를 명시한다. 이것은 자동 운영 교체가 아니다.

서버 프로젝트 `/home/user/Desktop/RADU`에서 기존 `.venv`를 사용한다.

```python
import sys, cv2
sys.path.insert(0, '/home/data/ocr_korean_router_guard_20261113_01')
from radu_guard import recognize_guarded
image = cv2.imread('/absolute/path/to/image.png')
text, details = recognize_guarded(image, 'gpu:0', diagnostic=True)
```

`diagnostic=False` 또는 생략 시 기존 두 경로 라우터를 사용한다. 결과는 기존 `(text, details)`이고 `lines`의 bbox/id/순서와 `confidence=None` 규약을 유지한다. 진단 경로의 metadata에 CNN·정책·시간·미채택 상태가 들어 있다. 분류 점수를 OCR 신뢰도로 쓰지 않는다.

서버 실험 실제 경로 `/home/data/ocr_korean_router_guard_20261113_01`, 프로젝트 링크 `data/experiments/ocr_korean_router_guard_20261113_01`이다. GPU0만 사용하고 다른 GPU 작업이 있으면 새 실행을 보류한다. 외부 가중치/설치/유료 서비스가 필요 없다.

서버에서 HTML은 프로젝트 링크 경로로 열고, Mac에서는 내려받은 폴더의 comparison.html / pipeline-comparison.html을 연다. 인접 이전 실험의 이미지 assets를 상대 링크로 재사용하므로 이 폴더 하나만 옮기려면 bundle-manifest.json의 external_assets도 함께 제공해야 한다.

완료한 fit/score/benchmark stage를 같은 폴더에서 재실행하지 않는다. threshold를 test 결과에 맞춰 수정하면 이 보고서의 평가와 달라진다. 엄격한 validation 실패와 진단 비교를 구분하는 CALIBRATION_REVISION.md / selection.json / diagnostic-policy.json / guard-policy.json을 보존한다.
