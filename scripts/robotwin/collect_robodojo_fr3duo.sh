#!/usr/bin/env bash
# RoboDojo tasks with the fr3-duo in RoboTwin 2.0: RoboTwin's own collect_data.sh, one task after another.
# Config demo_robodojo_fr3duo (written by the `embodiment` setup phase): 20 demos per task, object poses and
# models random per seed, domain randomization off (table surface, background, light, head camera fixed).
# Output: <DATA_ROOT>/demo_robodojo_fr3duo/<task>/fr3_duo/ (save_path set by build_fr3_duo_embodiment --save-path).
#   bash entry-VLA/scripts/robotwin/collect_robodojo_fr3duo.sh [task ...]   # run inside tmux train_VLA_tony
#   CONFIG=demo_single_fr3duo TASK_TIMEOUT=1800 bash ... <20 tasks>        # 1 demo per task, bounded seed search
set -uo pipefail

WS=${WS:-$HOME/ws_tony}
EV=${EV:-$WS/entry-VLA}
RT=${RT:-$EV/ext/RoboTwin}
GPU=${GPU:-1}
CONFIG=${CONFIG:-demo_robodojo_fr3duo}
DATA_ROOT=${DATA_ROOT:-$EV/data/raw/robotwin}
LOGS=${LOGS:-$EV/logs/robotwin}
TASK_TIMEOUT=${TASK_TIMEOUT:-0}   # s per task (0 = none); collect_data.py retries seeds until episode_num succeed
TASKS=("$@")
[ ${#TASKS[@]} -gt 0 ] || TASKS=(hanging_mug blocks_ranking_rgb place_dual_shoes)
export PATH=${CONDA:-$HOME/miniconda3}/envs/${ENV_NAME:-robotwin}/bin:$PATH   # python + ffmpeg of the env

mkdir -p "$LOGS"
cd "$RT"
for t in "${TASKS[@]}"; do
  echo "=== $t start $(date)"
  timeout "$TASK_TIMEOUT" bash collect_data.sh "$t" "$CONFIG" "$GPU" > "$LOGS/${CONFIG}_$t.log" 2>&1
  rc=$?
  rm -rf "$DATA_ROOT/$CONFIG/$t"/*/.cache   # collect_data.sh only cleans ./data/...
  echo "=== $t exit $rc $(date)"
done
echo ALL_DONE
