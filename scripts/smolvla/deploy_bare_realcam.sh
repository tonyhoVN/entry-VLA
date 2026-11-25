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
#
# Outputs: $OUT/<scene>_t<k>.json + .mp4, summary.json; server log $OUT/server.log. Writes $OUT/done or $OUT/failed.
set -uo pipefail
GPU=${GPU:-0}; PORT=${PORT:-6160}; SEEDS=${SEEDS:-100-104}; TRIALS=${TRIALS:-2}; DRY=${DRY:-0}
CK=${CK:-runs/smolvla/bare_vla/realcam50_s10000_gscont/checkpoint_010000}
# Stage 5 round 13 (continues the round numbering of runs/deploy/mug_cardbox/): one folder per model, as round 12
OUT=${OUT:-runs/deploy/mug_cardbox/round13_bare_realcam/$(basename "$(dirname "$CK")")/bare_ood_upright}
PY=~/miniconda3/envs/smolvla/bin/python; RTPY=~/miniconda3/envs/robotwin/bin/python
TASK_CFG=demo_robodojo_fr3duo_soft_realcam    # the scene the 50 demos were collected in (box_y_shift, obj_in_head_view)
SEED_FILE=data/raw/robotwin/demo_custom_fr3duo_soft_realcam_n50/place_mug_cardbox/fr3_duo_soft_realcam/seed.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT"; rm -f "$OUT/done" "$OUT/failed"
fail() { echo "FAILED: $* $(date)" | tee -a "$OUT/failed"; [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null; exit 1; }

# 1) refuse seeds the demos were collected with (the predicate and policy would see a training scene)
for s in $(seq ${SEEDS%-*} ${SEEDS#*-}); do grep -qw "$s" "$SEED_FILE" && fail "seed $s is a collection seed"; done

# 2) deploy overrides: realcam scene + its seed file, world-frame checkpoint with continuous gripper state
POL=(robotwin.task=place_mug_cardbox robotwin.task_config=$TASK_CFG robotwin.seed_file=$SEED_FILE
     robotwin.policy.kind=smolvla robotwin.policy.checkpoint=$CK robotwin.policy.frame=world
     robotwin.policy.gripper_state=continuous robotwin.policy.port=$PORT)
run_sim() { env CUDA_VISIBLE_DEVICES=$GPU PATH=$(dirname $RTPY):$PATH $RTPY scripts/deploy/run_robotwin_bare.py \
  --out "$OUT" --seeds "$SEEDS" --trials "$TRIALS" "$@" "${POL[@]}"; }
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
