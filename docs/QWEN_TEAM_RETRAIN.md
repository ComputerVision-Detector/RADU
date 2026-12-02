# 팀 도식 Qwen LoRA 학습과 평가

워크스테이션 RADU의 기존 학습 환경을 사용한다. 모든 새 산출물은 실험 디렉터리에 보관한다. 기존 어댑터·웹 서비스와 별도로 실행한다. 아래 명령은 새 학습 코드가 있는 체크아웃에서 실행하며, `RUN`은 새 실험 디렉터리, `RADU`는 기존 워크스테이션 저장소의 절대경로다.

```sh
export HF_HOME="$RADU/.cache/huggingface"
export HF_HUB_OFFLINE=1
PY="$RADU/.cache/venvs/train/bin/python"
PUBLIC="$RADU/data/processed/radu_final"
```

## 정답과 분할

`pages.jsonl`에는 원본 페이지와 SHA-256, 노트·도안 그룹, 원본 ID, 노출 이력과 근거를 기록한다. 기존 OCR 전사·줄 순서는 참고 정보로만 유지한다. 독립 평가에는 이력이 확인된 미노출 그룹을 예약한다. 기존 자료를 재사용하는 내부 실험은 사전에 고정한 그룹 배정 목록을 명시한다. 이미지를 그룹·픽셀로 교차 검사한다.

```sh
"$PY" -m src.training.team_data reserve --catalog "$RUN/team/pages.workstation.jsonl" --output-dir "$RUN/team/reservation"
# 기존 팀 자료의 내부 비교를 선택한 경우에는 위 명령 대신 다음을 사용한다.
"$PY" -m src.training.team_data reserve --scope reused_internal \
  --provisional-split "$RUN/team/provisional_review_split.jsonl" --evaluation-cohort "$RUN/team/evaluation_cohort.json" \
  --catalog "$RUN/team/pages.workstation.jsonl" --output-dir "$RUN/team/reservation"
```

검수자는 각 페이지를 원본 크기로 확인해 노드·화살표·방향 연결 정답을 완성한다. 페이지 전체를 확인한 음성 예제에만 빈 그래프를 기록한다. 검수 대기 초안은 reviews 파일에 남겨도 학습에 포함되지 않는다. `build`는 세 분할에 검수가 끝난 방향 연결 정답이 있는지 검사한다.

```sh
"$PY" -m src.training.team_data build --reservation "$RUN/team/reservation" \
  --reviews "$RUN/team/review_batch/intake.jsonl" --output-dir "$RUN/team/reviewed"
```

## GPU 실행

공개 단계는 예약된 팀 자료를 모두 제외한다. 16개 출처에서 에포크마다 도식 12,800건, 수식 9,600건, 표 9,600건을 뽑고 세 에포크의 표본 순서를 디스크에 고정한다. 공개 단계의 어댑터 세 개를 전체 공개 validation에서 평가해 도식용과 수식·표용을 고른다.

```sh
"$PY" -m src.training.retrain public --public-data "$PUBLIC" \
  --reservation "$RUN/team/reservation/reservation.json" --output "$RUN/public"
"$PY" scripts/run_team_qwen.py public --prepared "$RUN/public" --evaluation "$RUN/evaluation"
```

팀 단계는 선택한 공개 도식 어댑터와 새 optimizer에서 시작한다. 에포크마다 팀 train 페이지를 한 번씩 쓰고 그 절반 수의 공개 도식 페이지를 더한다. 홀수면 공개 표본 수를 올림한다. 정상 체크포인트가 있는 상태에서 같은 실행 명령을 다시 호출하면 학습을 재개한다.

```sh
"$PY" -m src.training.retrain team --public-data "$PUBLIC" \
  --reservation "$RUN/team/reservation/reservation.json" --team-data "$RUN/team/reviewed" \
  --public-selection "$RUN/evaluation/public-selection.json" --output "$RUN/team-fit"
"$PY" scripts/run_team_qwen.py team --prepared "$RUN/team-fit" --evaluation "$RUN/evaluation" \
  --team-data "$RUN/team/reviewed" --legacy-diagram "$RADU/models/radu/qwen3-vl-4b-lora-final/checkpoint-6000"
```

## 최종 평가

검증으로 선택한 모델과 데이터 해시를 고정한 뒤 `"$PY" -m src.training.team_evaluation test --output "$RUN/evaluation"`을 실행한다. 기존 자료로 분할한 내부 비교에는 `--internal`을 명시한다. 두 결과는 별도 이름과 평가 범위로 기록한다. 중간에 멈추면 같은 명령에서 완료한 입력을 재사용한다. 완료된 학습의 `training/completion.json`에서 실제 스텝·에포크·표본 제시 횟수와 최종 어댑터 SHA를 확인할 수 있다.
