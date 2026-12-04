# 세 방식 비교 callable

공유 운영 앱은 변경하지 않았다. 서버 실험 폴더 `/home/data/ocr_korean_router_balanced_20261114_01`에 구현한 진단용 callable이다. 기본 호출은 현재 라우터다.

```python
import sys, cv2
sys.path.insert(0, '/home/data/ocr_korean_router_balanced_20261114_01')
from radu_guard import recognize_comparison
image = cv2.imread('/absolute/path/to/image.png')
text, details = recognize_comparison(image, 'gpu:0', mode='new')
```

mode는 current(현재 라우터), previous(직전 spatial CNN 후보), new(이번 균형 학습 후보)다. 기본값은 current이며 이전·새 후보는 연구용 진단이다. 결과는 기존 `(text, details)` 형식과 lines의 bbox/id/원래 순서, confidence=None 계약을 유지한다. CNN 점수는 OCR 정답 확률이 아니다.

Validation의 엄격한 채택 여부는 guard-policy.json, 실제 비교 후보는 diagnostic-policy.json이다. 미채택 후보를 자동 운영 교체하지 않는다. 기존 두 OCR LoRA와 GT·검출·crop·읽기 순서는 고정했다.

서버의 프로젝트 링크 `/home/user/Desktop/RADU/data/experiments/ocr_korean_router_balanced_20261114_01` 경로로 comparison.html을 열 수 있다. Mac에서는 내려받은 폴더의 HTML을 연다. 인접 이전 실험의 이미지 assets를 재사용하므로 폴더를 옮길 때 bundle-manifest.json의 external_assets도 함께 제공해야 한다.

fit/score/benchmark를 완료된 폴더에서 다시 실행하지 않는다. Test 결과에 맞춰 threshold를 바꾸면 이 평가와 달라진다. 사용 시 기존 GPU 작업과 자원을 먼저 확인하고 타인 작업·공유 환경은 변경하지 않는다.

Metadata의 candidate_policy는 새 후보에 대한 설명이다. 실제 적용은 comparison_mode에 따라 current=기존 HOG policy.json, previous=previous-policy.json, new=diagnostic-policy.json을 사용한다.
