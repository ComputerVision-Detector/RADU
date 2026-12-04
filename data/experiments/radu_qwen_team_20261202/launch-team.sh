#!/usr/bin/env bash
set -euo pipefail
umask 077
RUN=/home/data/radu_qwen_team_20261202
RADU=/home/user/Desktop/RADU
PY="$RADU/.cache/venvs/train/bin/python"
export HF_HOME="$RADU/.cache/huggingface" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
cd "$RUN/code"
exec 9>"$RUN/.team-chain.lock"
flock -n 9 || exit 0
trap 'code=$?; echo "$code" > "$RUN/team-exit-code"' EXIT
echo "waiting for public validation"
public_pid=$(cat "$RUN/public-job.pid")
until [[ -s "$RUN/evaluation/public-selection.json" ]]; do
    if [[ -e "$RUN/public-exit-code" ]] || ! kill -0 "$public_pid" 2>/dev/null; then
        [[ -s "$RUN/evaluation/public-selection.json" ]] && break
        echo "public validation exited before writing its selection" >&2
        exit 1
    fi
    sleep 30
done
if [[ ! -s "$RUN/team-fit/config.json" ]]; then
    "$PY" -u -m src.training.retrain team --public-data "$RADU/data/processed/radu_final" \
        --reservation "$RUN/team/reservation/reservation.json" --team-data "$RUN/team/reviewed" \
        --public-selection "$RUN/evaluation/public-selection.json" --output "$RUN/team-fit"
fi
"$PY" -u scripts/run_team_qwen.py team --prepared "$RUN/team-fit" --evaluation "$RUN/evaluation" \
    --team-data "$RUN/team/reviewed" --legacy-diagram "$RADU/models/radu/qwen3-vl-4b-lora-final/checkpoint-6000"
"$PY" -u -m src.training.team_evaluation test --output "$RUN/evaluation" --internal
