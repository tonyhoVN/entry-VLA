#!/usr/bin/env bash
# pi0.5 counterpart of the multi-task X-VLA rollouts (runs/multitask_rollouts): same tasks, seeds, recorded
# scenes, contact splits and the SAME predicted entries (entry_prediction.json of each X-VLA rollout), same
# executor settings (synchronous, EXEC_STEPS waypoints per chunk, MAX_QUERIES). Only the phase-2 policy changes.
# One pi0.5 server is started for all rollouts.
# Run from the repo root (server):  CKPT=runs/pi05/checkpoints/.../<step> bash scripts/pi05/run_pi05_rollouts.sh
# Env: CKPT (required), XVLA_ROLLOUTS (runs/multitask_rollouts), OUT (runs/pi05_rollouts), PORT (6012), GPU (1),
#   EXEC_STEPS (10), MAX_QUERIES (60), VIDEO_RES (empty = policy-image tiles), OPENPI_PY, SIM_PY.
set -uo pipefail
: "${CKPT:?set CKPT to a pi0.5 checkpoint step dir}"
XVLA_ROLLOUTS=${XVLA_ROLLOUTS:-runs/multitask_rollouts}; OUT=${OUT:-runs/pi05_rollouts}; PORT=${PORT:-6012}; GPU=${GPU:-1}
EXEC_STEPS=${EXEC_STEPS:-10}; MAX_QUERIES=${MAX_QUERIES:-60}
OPENPI_PY=${OPENPI_PY:-$HOME/ws_tony/openpi/.venv/bin/python}
SIM_PY=${SIM_PY:-$HOME/miniconda3/envs/peract2/bin/python}
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
export COPPELIASIM_ROOT=${COPPELIASIM_ROOT:-$HOME/ws_tony/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$COPPELIASIM_ROOT QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export PATH=$HOME/miniconda3/envs/entryproc/bin:$PATH        # ffmpeg
mkdir -p "$OUT"; LOG=$OUT/progress.log; : > "$LOG"

CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 "$OPENPI_PY" scripts/pi05/pi05_policy_server.py \
  --ckpt "$CKPT" --port "$PORT" > "$OUT/server.log" 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
for _ in $(seq 1 300); do grep -q "server ready" "$OUT/server.log" && break; kill -0 $SPID 2>/dev/null || break; sleep 2; done
grep -q "server ready" "$OUT/server.log" || { echo "server did not start"; tail "$OUT/server.log"; exit 1; }

for d in "$XVLA_ROLLOUTS"/*/seed*_predicted_entry; do
  [ -f "$d/entry_prediction.json" ] || continue
  TASK=$(basename "$(dirname "$d")"); SEED=$(basename "$d" | sed 's/^seed\([0-9]*\)_.*/\1/')
  EP=$(python3 -c "import json;print(json.load(open('$d/rollout.json'))['episode'])" 2>/dev/null) || continue
  VAR=$(basename "$(dirname "$(dirname "$(dirname "$EP")")")")
  CONTACT=data/entry_process/xvla_rollout/$TASK/$VAR/seed$SEED/episode0/contact/contact.json
  O=$OUT/$TASK/seed${SEED}_predicted_entry; mkdir -p "$O"; cp "$d/entry_prediction.json" "$O/"
  "$SIM_PY" scripts/xvla/rollout_xvla_rlbench.py --task "$TASK" --episode "$EP" --contact "$CONTACT" \
    --entry-json "$O/entry_prediction.json" --port "$PORT" --exec-steps "$EXEC_STEPS" --max-queries "$MAX_QUERIES" \
    ${VIDEO_RES:+--video-res "$VIDEO_RES"} --out "$O" > "$O/rollout.log" 2>&1
  echo "$TASK $SEED $(grep -o '"success": [a-z]*' "$O/rollout.json" 2>/dev/null | tail -1)" >> "$LOG"
done

python3 - "$XVLA_ROLLOUTS" "$OUT" <<'PY' | tee "$OUT/comparison.txt"
import glob, json, os, sys
xr, pr = sys.argv[1:3]
def load(root):
    out = {}
    for f in glob.glob(f"{root}/*/seed*_predicted_entry/rollout.json"):
        r = json.load(open(f)); out[(f.split("/")[-3], f.split("/")[-2])] = bool(r.get("success"))
    return out
x, p = load(xr), load(pr)
keys = sorted(set(x) & set(p))
tasks = sorted({k[0] for k in keys})
print(f"{'task':32s} {'X-VLA':>7s} {'pi0.5':>7s}")
for t in tasks:
    ks = [k for k in keys if k[0] == t]
    print(f"{t:32s} {sum(x[k] for k in ks):>3d}/{len(ks):<3d} {sum(p[k] for k in ks):>3d}/{len(ks):<3d}")
print(f"{'TOTAL (same entries, paired)':32s} {sum(x[k] for k in keys):>3d}/{len(keys):<3d} {sum(p[k] for k in keys):>3d}/{len(keys):<3d}")
both = sum(x[k] and p[k] for k in keys); xo = sum(x[k] and not p[k] for k in keys); po = sum(p[k] and not x[k] for k in keys)
print(f"paired: both {both}, X-VLA only {xo}, pi0.5 only {po}")
PY
echo PI05_ROLLOUTS_DONE >> "$LOG"
