#!/usr/bin/env bash
set -eu
umask 077
RUN=/home/data/radu_qwen_team_20261202
RADU=/home/user/Desktop/RADU
PY="$RADU/.cache/venvs/train/bin/python"
export HF_HOME="$RADU/.cache/huggingface" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
cd "$RUN/code"
trap 'echo "$?" > "$RUN/public-exit-code"' EXIT
for attempt in $(seq 1 90); do
    [ ! -f "$RUN/team/reservation/reservation.sha256" ] || break
    sleep 2
done
test -s "$RUN/team/reservation/reservation.sha256"
if [ ! -f "$RUN/public/config.json" ]; then
    "$PY" -u -m src.training.retrain public --public-data "$RADU/data/processed/radu_final" \
          --reservation "$RUN/team/reservation/reservation.json" --output "$RUN/public" > "$RUN/public-prepare.log"
fi
exec 3>"$RUN/public-training.pid"
echo $$ >&3
"$PY" -u scripts/run_team_qwen.py public --prepared "$RUN/public" --evaluation "$RUN/evaluation"
