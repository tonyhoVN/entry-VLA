#!/usr/bin/env bash
# One collection loop of several running in parallel: first 1 demo for each of its tasks (CONFIG_ONE, episode_num 1),
# then, once every loop has finished that pass, the full config (CONFIG_ALL) for the same tasks. Both passes go
# through collect_robodojo_fr3duo.sh into DATASET; the full pass resumes from the first pass (RoboTwin continues the
# seed search after seed.txt and skips episodes whose HDF5 exists). Tasks that already have a demo skip pass 1.
#   NAME=A LOOPS=3 bash scripts/robotwin/collect_one_then_all.sh task1 task2 ...     # one tmux window per loop
set -uo pipefail

EV=${EV:-$HOME/ws_tony/entry-VLA}
NAME=${NAME:?loop name, e.g. A}
LOOPS=${LOOPS:?number of parallel loops}
DATASET=${DATASET:-demo_robodojo_fr3duo_soft}
CONFIG_ONE=${CONFIG_ONE:-demo_single_fr3duo_soft}
CONFIG_ALL=${CONFIG_ALL:-demo_robodojo_fr3duo_soft}
TIMEOUT_ONE=${TIMEOUT_ONE:-1800}
TIMEOUT_ALL=${TIMEOUT_ALL:-3600}
DATA_ROOT=${DATA_ROOT:-$EV/data/raw/robotwin}
LOGS=${LOGS:-$EV/logs/robotwin}
TASKS=("$@")
[ ${#TASKS[@]} -gt 0 ] || { echo "no tasks"; exit 2; }
COLLECT="$EV/scripts/robotwin/collect_robodojo_fr3duo.sh"

todo=()
for t in "${TASKS[@]}"; do
  ls "$DATA_ROOT/$DATASET/$t"/*/data/*.hdf5 >/dev/null 2>&1 && continue
  [ -d "$DATA_ROOT/$DATASET/$t" ] && [ -z "$(cat "$DATA_ROOT/$DATASET/$t"/*/seed.txt 2>/dev/null)" ] \
    && rm -rf "${DATA_ROOT:?}/$DATASET/$t"   # empty leftover: pass 1 must be able to move its folder here
  todo+=("$t")
done
echo "### pass 1 ($CONFIG_ONE): ${todo[*]:-none} $(date)"
[ ${#todo[@]} -gt 0 ] && CONFIG=$CONFIG_ONE DATASET=$DATASET TASK_TIMEOUT=$TIMEOUT_ONE bash "$COLLECT" "${todo[@]}"
echo "PASS1_DONE"
until [ "$(grep -l PASS1_DONE "$LOGS"/one_then_all_*.log 2>/dev/null | wc -l)" -ge "$LOOPS" ]; do sleep 30; done
echo "### pass 2 ($CONFIG_ALL): ${TASKS[*]} $(date)"
CONFIG=$CONFIG_ALL DATASET=$DATASET TASK_TIMEOUT=$TIMEOUT_ALL bash "$COLLECT" "${TASKS[@]}"
