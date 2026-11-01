#!/usr/bin/env bash
# Soft-gripper single-arm RLBench demos (scene configs/scene/rlbench_single_soft.yaml): for each "<task> <variation>"
# line of TASK_LIST (default docs/select_single.md, lines before "----"), one episode per seed SEED_FROM..SEED_TO,
# JOBS processes at once. Finished episodes (low_dim_obs.pkl present) are skipped, so the script can be re-run.
#   raw: RAW_ROOT/<task>/variation<V>/seed<S>/episodes/episode0   status: RAW_ROOT/status.tsv   logs: LOG_DIR
#
# Server (tmux train_VLA_tony; CoppeliaSim renders on the X display's GPU):
#   DISPLAY=:1 XAUTHORITY=... JOBS=8 bash scripts/data_gen/run_rlbench_soft_single.sh
# Env overrides: TASK_LIST, SEED_FROM (1), SEED_TO (20), JOBS (4), GEN_TIMEOUT (900 s), RAW_ROOT, LOG_DIR, SIM_PY,
# CONFIG, COPPELIASIM_ROOT. DRY_RUN=1 runs each task's --dry-run only.
set -uo pipefail
TASK_LIST=${TASK_LIST:-docs/select_single.md}
SEED_FROM=${SEED_FROM:-1}; SEED_TO=${SEED_TO:-20}; JOBS=${JOBS:-4}; GEN_TIMEOUT=${GEN_TIMEOUT:-900}
RAW_ROOT=${RAW_ROOT:-data/raw/rlbench_single_soft}
LOG_DIR=${LOG_DIR:-logs/rlbench_single_soft}
CONFIG=${CONFIG:-configs/scene/rlbench_single_soft.yaml}
for p in "$HOME/miniconda3/envs/peract2/bin/python" "$HOME/anaconda3/envs/peract2/bin/python"; do
  [ -x "$p" ] && { SIM_PY=${SIM_PY:-$p}; break; }
done
SIM_PY=${SIM_PY:?peract2 python not found; set SIM_PY}
for d in "$HOME/ws_tony/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04" "$HOME/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"; do
  [ -d "$d" ] && { export COPPELIASIM_ROOT=${COPPELIASIM_ROOT:-$d}; break; }
done
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$COPPELIASIM_ROOT QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$RAW_ROOT" "$LOG_DIR"
export STATUS=$RAW_ROOT/status.tsv RAW_ROOT LOG_DIR SIM_PY CONFIG GEN_TIMEOUT
mapfile -t LINES < <(sed -n '/^----/q;p' "$TASK_LIST" | awk 'NF >= 2 {print $1, $2}')
echo "== ${#LINES[@]} tasks, seeds $SEED_FROM..$SEED_TO, jobs $JOBS, $(date)"
if [ "${DRY_RUN:-0}" = "1" ]; then
  for line in "${LINES[@]}"; do read -r task var <<< "$line"
    "$SIM_PY" scripts/data_gen/rlbench_soft_single_generate.py --task "$task" --variation "$var" --seed 0 \
      --save_path "$RAW_ROOT" --config "$CONFIG" --dry-run || exit 1
  done; exit 0
fi
trap 'echo "interrupted"; kill 0; exit 130' INT TERM

run_one() {   # task variation seed
  local task=$1 var=$2 seed=$3
  local ep=$RAW_ROOT/$task/variation$var/seed$seed/episodes/episode0
  [ -f "$ep/low_dim_obs.pkl" ] && return 0
  rm -rf "$ep"   # partial episode from an interrupted run
  timeout --kill-after=30 "$GEN_TIMEOUT" nice -n 10 "$SIM_PY" scripts/data_gen/rlbench_soft_single_generate.py \
    --task "$task" --variation "$var" --seed "$seed" --episodes 1 --save_path "$RAW_ROOT" --config "$CONFIG" \
    > "$LOG_DIR/${task}_v${var}_seed${seed}.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -f "$ep/low_dim_obs.pkl" ]; then
    echo -e "$task\t$var\t$seed\tok" >> "$STATUS"; echo "ok     $task v$var seed$seed"
  else
    rm -rf "$ep"
    echo -e "$task\t$var\t$seed\tfailed_$rc" >> "$STATUS"; echo "FAILED $task v$var seed$seed ($rc)"
  fi
}
export -f run_one

for line in "${LINES[@]}"; do
  read -r task var <<< "$line"
  for seed in $(seq "$SEED_FROM" "$SEED_TO"); do echo "$task $var $seed"; done
done | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _

echo "== per task (episodes on disk):"
for line in "${LINES[@]}"; do read -r task var <<< "$line"
  echo "$task $(ls -d "$RAW_ROOT/$task/variation$var"/seed*/episodes/episode0/low_dim_obs.pkl 2>/dev/null | wc -l)"
done
echo "ALL_DONE $(date)"
