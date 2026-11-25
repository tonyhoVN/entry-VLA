#!/usr/bin/env bash
# RoboTwin closed-loop test of the realcam bare SmolVLA (the checkpoint of ros_deploy/config/
# bare_vla_realcam50_place_mug_cardbox.yaml) in its own scene, fr3-duo-soft-realcam (2026-11-24, user-requested).
# Set: OOD upright = fresh seeds 100-104 (collection seeds were 1-50), stock place_mug_cardbox (no 45 deg tilt),
# 2 trials each = 10 trials. Same protocol as the earlier bare rounds (scripts/deploy/run_robotwin_bare.py): ready
# pose start, LABELLED ORACLE arm (mug side), generic instruction, 8 of 16 waypoints per query, 600 steps, success =
# simulator predicate at the end. Policy server and simulator both on GPU $GPU (default 0). Server, entry-VLA root:
#
#   bash scripts/smolvla/deploy_bare_realcam.sh                 # CK=..., SEEDS=100-104, TRIALS=2, OUT=... to change
#   DRY=1 bash scripts/smolvla/deploy_bare_realcam.sh           # deploy config + scene list only (no server, no sim)
#   SIDE=left CK=... bash scripts/smolvla/deploy_bare_realcam.sh
#       # left-only scenes (2026-11-25): the task config of the 30 left demos (obj_side left, so every fresh seed puts
#       # the mug left of the box and the oracle arm is always left); set name bare_ood_upright_left; fresh seeds must
#       # avoid both the 50 mixed demos' and the 30 left demos' collection seeds
#   INSTRUCTION="Pick up the mug and place inside the cardbox" ... bash scripts/smolvla/deploy_bare_realcam.sh
#       # the text sent to the policy (default: run_robotwin_bare.py's "Put the mug in the rectangular box."); the
#       # fixed-instruction models are tested with their one training instruction (2026-11-25)
#
# Outputs: $OUT/<scene>_t<k>.json + .mp4, summary.json; server log $OUT/server.log. Writes $OUT/done or $OUT/failed.
set -uo pipefail
INSTRUCTION=${INSTRUCTION:-}; GPU=${GPU:-0}; PORT=${PORT:-6160}; SEEDS=${SEEDS:-100-104}; TRIALS=${TRIALS:-2}; DRY=${DRY:-0}
CK=${CK:-runs/smolvla/bare_vla/realcam50_s10000_gscont/checkpoint_010000}
# Stage 5 round 13 (continues the round numbering of runs/deploy/mug_cardbox/): one folder per model, as round 12
SIDE=${SIDE:-}; SFX=${SIDE:+_$SIDE}
OUT=${OUT:-runs/deploy/mug_cardbox/round13_bare_realcam/$(basename "$(dirname "$CK")")/bare_ood_upright$SFX}
PY=~/miniconda3/envs/smolvla/bin/python; RTPY=~/miniconda3/envs/robotwin/bin/python
RAWR=data/raw/robotwin; EMB=place_mug_cardbox/fr3_duo_soft_realcam
# scene: the task config the demos were collected in (box_y_shift, obj_in_head_view; + obj_side for SIDE=left)
# (the left_n30 config gives the same scenes as left_n50: only episode_num differs, the test uses fresh seeds)
if [ -z "$SIDE" ]; then TASK_CFG=demo_robodojo_fr3duo_soft_realcam; else TASK_CFG=demo_custom_fr3duo_soft_realcam${SFX}_n30; fi
SEED_FILE=$RAWR/demo_custom_fr3duo_soft_realcam_n50/$EMB/seed.txt
# every realcam collection (n50 mixed, left_n30, left_n50, ...): a test seed must be none of their seeds
SEED_FILES=$(ls $RAWR/demo_custom_fr3duo_soft_realcam*/$EMB/seed.txt 2>/dev/null)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT"; rm -f "$OUT/done" "$OUT/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$OUT/failed"; [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null; exit 1; }

# 1) refuse seeds the demos were collected with (the predicate and policy would see a training scene)
for s in $(seq ${SEEDS%-*} ${SEEDS#*-}); do for f in $SEED_FILES; do
  [ -f "$f" ] && grep -qw "$s" "$f" && fail "seed $s is a collection seed ($f)"; done; done

# 2) deploy overrides: realcam scene + its seed file, world-frame checkpoint with continuous gripper state
POL=(robotwin.task=place_mug_cardbox robotwin.task_config=$TASK_CFG robotwin.seed_file=$SEED_FILE
     robotwin.policy.kind=smolvla robotwin.policy.checkpoint=$CK robotwin.policy.frame=world
     robotwin.policy.gripper_state=continuous robotwin.policy.port=$PORT)
run_sim() { env CUDA_VISIBLE_DEVICES=$GPU PATH=$(dirname $RTPY):$PATH $RTPY scripts/deploy/run_robotwin_bare.py \
  --out "$OUT" --seeds "$SEEDS" --trials "$TRIALS" ${INSTRUCTION:+--instruction "$INSTRUCTION"} "$@" "${POL[@]}"; }
run_sim --dry-run > "$OUT/dryrun.log" 2>&1 || fail "dry-run (see $OUT/dryrun.log)"
tail -2 "$OUT/dryrun.log"
[ "$DRY" = 1 ] && exit 0

# 3) policy server on the same GPU, wait until it listens (model load ~1 min)
$PY scripts/smolvla/smolvla_policy_server.py --checkpoint "$CK" --device cuda:$GPU --port $PORT --frame world \
  --gripper-state continuous > "$OUT/server.log" 2>&1 & SPID=$!
for _ in $(seq 120); do grep -q "listening on $PORT" "$OUT/server.log" && break
  kill -0 $SPID 2>/dev/null || fail "server exited (see $OUT/server.log)"; sleep 5; done
grep -q "listening on $PORT" "$OUT/server.log" || fail "server not listening after 10 min"

# 4) the trials, then stop the server
run_sim > "$OUT/deploy.log" 2>&1 || fail "deploy (see $OUT/deploy.log)"
kill $SPID 2>/dev/null
grep -o '"successes": [0-9]*' "$OUT/summary.json" | head -1
date > "$OUT/done"
