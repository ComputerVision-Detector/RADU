# RADU 발표용 시연 영상 (2026-12-05)

| 파일 | 내용 |
|---|---|
| `RADU_시연영상_TTS.mp4` | 아래 영상과 같은 화면에 한국어 AI 내레이션을 입힌 버전 (AAC 48kHz, -16 LUFS) |
| `내레이션_대본.md` | 내레이션 문장과 영상 속 시작 시각 |
| `RADU_시연영상.mp4` | 1920×1080 · 30fps · H.264 · 3분 36초 · 하단 자막 포함 · 소리 없음 |
| `RADU_시연영상_자막없음.mp4` | 같은 영상, 자막만 뺀 버전(발표자가 직접 설명할 때) |
| `RADU_시연영상_자막.srt` | 자막 텍스트·시간 (편집용) |
| `tools/` | 다시 만드는 스크립트와 입력 이미지·분석 결과 |

## 구성

| 시간 | 장면 |
|---|---|
| 0:00 | 타이틀 |
| 0:05 | 본편 · 영어 손그림 순서도 (`writer017_fc_009b.png`) |
| 0:08 | ① 사진 올리기 |
| 0:15 | ② 분석 모델 선택 · 연결된 LoRA 모델 4개 |
| 0:41 | ③ 이미지 분석 (8배속, 실제 23.8초) |
| 0:46 | ④ OCR 기준 결과 |
| 0:51 | ⑤ RADU 복원 · 작업 순서 1→5 |
| 1:04 | ⑥ 검수·편집 ('U' 오인식 삭제, '시작'·'끝' 라벨, 도형 이동) |
| 1:41 | ⑦ 결과 JSON |
| 1:54 | ⑧ 내보내기 (미리보기, SVG) |
| 2:11 | 예시 2 · 한국어 손글씨 순서도 (hf-0137 일부, 8배속 실제 32.5초) |
| 3:07 | 추가 기능 · Qwen 도식 LoRA 모델 비교 페이지 |
| 3:31 | 마무리 |

## 만든 방식

- 화면은 실행 중인 RADU 웹(100.116.246.125:8860)의 실제 페이지입니다. 헤드리스 Chrome을 2배 해상도로 캡처했습니다.
- 분석 결과는 2026-12-05에 자동 모드(`paddleocrvl16routed` + Qwen3-VL LoRA 도식)로 GPU에서 실제 실행한 결과입니다(`tools/runs/`). 녹화할 때는 이 결과를 웹에 그대로 돌려주었습니다. 서버에는 아무것도 저장하지 않았고, 편집 중 자동 저장 요청도 녹화 도구가 가로챘습니다.
- 화면에 표시한 분석 시간(23.8초, 32.5초)은 위 실행에서 측정한 값입니다.
- 모델 비교 장면은 서버에 저장된 비교 결과(`82f75f57…`, hf-0160)를 연 화면입니다.

## 다시 만들기

```bash
V=/home/user/Desktop/RADU/.cache/venvs/demo-video/bin/python   # Playwright·Pillow 설치된 환경
cd tools
$V record.py main && $V record.py korean && $V record.py compare   # 8860 서버가 떠 있어야 함
$V cards.py
$V compose.py plan_final.json ../RADU_시연영상.mp4 --srt ../RADU_시연영상_자막.srt
$V compose.py plan_final.json ../RADU_시연영상_자막없음.mp4 --no-captions
```

자막·확대 위치·속도는 `record.py`의 `R.cap`, `R.cam`, `R.speed`에서 바꿉니다. 원본 프레임은 `/home/data/claude-demo-work`(`RADU_DEMO_WORK`)에 저장됩니다.

## 내레이션 (TTS)

- OpenAI `gpt-4o-mini-tts-2025-12-15`, 목소리 `marin`으로 27문장을 만들었습니다. 영어 용어(LoRA, Qwen3-VL, JSON 등)는 발음을 위해 한글로 적었습니다.
- 문장마다 `gpt-4o-transcribe`로 다시 받아써서 원문과 맞는 녹음만 썼습니다. 맞지 않으면 최대 4번(‘라두’가 들어간 문장은 8번) 다시 만들었습니다.
- 영상 스트림은 `RADU_시연영상.mp4`를 그대로 복사했습니다(MD5 동일). 각 문장은 해당 자막이 뜬 뒤 시작하고, 다음 장면으로는 최대 1.5초까지만 이어집니다.
- 다시 만들기: 대본은 `tools/narration.json`에서 고칩니다. 키는 `~/.config/radu-demo/openai_key` 또는 `OPENAI_API_KEY`에 둡니다.

```bash
cd tools
$V tts.py --model gpt-4o-mini-tts-2025-12-15 --voice marin   # 바뀐 문장만 다시 생성
$V narrate.py --plan-only                                    # 장면 길이에 맞는지 확인
$V narrate.py                                                # 믹스 → ../RADU_시연영상_TTS.mp4, ../내레이션_대본.md
```
