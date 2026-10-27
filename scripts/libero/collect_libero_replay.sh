#!/usr/bin/env bash
# LIBERO demos for entry-VLA: official human teleop demos (HF yifengzhu-hf/LIBERO-datasets, 50 per task, stock single
# Panda), replayed in sim one demo per task with OpenVLA's regenerate_libero_dataset.py (256x256 agentview + wrist RGB,
# no-op actions dropped, failed replays dropped), run through regenerate_libero_dataset_lite.py so OpenVLA's model
# package (prismatic, dlimp) is not imported. LIBERO's own scripts/create_dataset.py needs raw recordings (data.attrs
# env/env_info), which the release files lack. Run inside tmux train_VLA_tony on the server:
#   bash entry-VLA/scripts/libero/collect_libero_replay.sh env        # conda env libero (py3.8, robosuite 1.4.0) + deps
#   bash entry-VLA/scripts/libero/collect_libero_replay.sh download   # official libero_10 + libero_goal (~20 GB)
#   bash entry-VLA/scripts/libero/collect_libero_replay.sh replay     # demo DEMO (default 0) of each task, both suites
#   bash entry-VLA/scripts/libero/collect_libero_replay.sh fill       # tasks whose replay failed: official demo 1, 2, ..
# Output: data/raw/libero/official/<suite>/<task>_demo.hdf5 (untouched downloads),
#         data/raw/libero/replay/<suite>/<task>_demo.hdf5 + <suite>_metainfo.json; done marker ALL_DONE in
#         logs/libero/collect_libero.log.
set -euo pipefail

WS=${WS:-$HOME/ws_tony}
EV=${EV:-$WS/entry-VLA}
LIBERO=${LIBERO:-$EV/ext/LIBERO}      # github.com/Lifelong-Robot-Learning/LIBERO
OPENVLA=${OPENVLA:-$EV/ext/openvla}   # github.com/openvla/openvla (only experiments/robot/libero is used)
ENV_NAME=${ENV_NAME:-libero}
CONDA=${CONDA:-$HOME/miniconda3}
PY=$CONDA/envs/$ENV_NAME/bin/python
GPU=${GPU:-1}
DEMO=${DEMO:-0}
SUITES=(${SUITES:-libero_10 libero_goal})
RAW=$EV/data/raw/libero
LOGS=$EV/logs/libero
mkdir -p "$LOGS"

# LIBERO reads its paths from $LIBERO_CONFIG_PATH/config.yaml (asks interactively if missing)
export LIBERO_CONFIG_PATH=$EV/ext/libero_config
mkdir -p "$LIBERO_CONFIG_PATH"
B=$LIBERO/libero/libero
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $RAW/official
assets: $B/assets
EOF

OUT=${OUT:-$RAW/replay}   # replay target (fill writes attempts under data/libero_cache)
case "${1:?usage: collect_libero_replay.sh env|download|replay|fill}" in
env)
  source "$CONDA/etc/profile.d/conda.sh"
  [ -x "$PY" ] || conda create -y -q -n "$ENV_NAME" python=3.8.13
  # LIBERO requirements.txt pins (training-only packages skipped); OpenVLA is only read, not installed
  $PY -m pip install -q robosuite==1.4.0 bddl==1.0.1 easydict==1.9 numpy==1.22.4 opencv-python==4.6.0.66 \
    gym==0.25.2 future==0.18.2 matplotlib==3.5.3 cloudpickle==2.1.0 termcolor h5py pyyaml tqdm imageio \
    huggingface_hub torch
  $PY -m pip install -q --no-deps -e "$LIBERO"
  ;;
download)
  for s in "${SUITES[@]}"; do   # LIBERO's own HF downloader (libero_10 alone is not a choice in its CLI)
    $PY -c "from libero.libero.utils.download_utils import download_from_huggingface as d; \
d('$s', '$RAW/official', check_overwrite=False)"
  done
  ;;
replay)
  export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU   # robosuite: must be listed in CUDA_VISIBLE_DEVICES
  cd "$OPENVLA"
  for s in "${SUITES[@]}"; do
    one=$EV/data/libero_cache/official_demo$DEMO/$s;   # derived copies, not raw
    mkdir -p "$one" "$OUT"
    for f in "$RAW/official/$s"/*_demo.hdf5; do   # copy of demo_$DEMO only, kept as demo_0 (the script loops over all)
      $PY -c "import h5py,sys; s=h5py.File(sys.argv[1],'r'); d=h5py.File(sys.argv[2],'w'); g=d.create_group('data'); \
[g.attrs.__setitem__(k,v) for k,v in s['data'].attrs.items()]; s.copy('data/demo_$DEMO', g, name='demo_0')" \
        "$f" "$one/$(basename "$f")"
    done
    echo "=== $s start $(date)" | tee -a "$LOGS/collect_libero.log"
    rc=0   # "y": the script asks before overwriting an existing target dir
    echo y | $PY "$EV/scripts/libero/regenerate_libero_dataset_lite.py" --libero_task_suite "$s" \
      --libero_raw_data_dir "$one" --libero_target_dir "$OUT/$s" > "$LOGS/replay_$s${TAG:-}.log" 2>&1 || rc=$?
    cp -f "experiments/robot/libero/${s}_metainfo.json" "$OUT/" 2>/dev/null || true   # per-demo success, init state
    for f in "$OUT/$s"/*_demo.hdf5; do   # the regenerate script writes no attrs: keep the official ones
      $PY -c "import h5py,sys; s=h5py.File(sys.argv[1],'r'); d=h5py.File(sys.argv[2],'a'); \
[d['data'].attrs.__setitem__(k,v) for k,v in s['data'].attrs.items() if k not in ('num_demos','total')]; \
[d['data/'+e].attrs.__setitem__(k,v) for e in d['data'] for k,v in s['data/'+e].attrs.items() if k!='num_samples']; \
d['data'].attrs['replay_source']='openvla regenerate_libero_dataset.py (256x256, no-ops dropped) of official demo_$DEMO'" \
        "$one/$(basename "$f")" "$f"
    done
    echo "=== $s exit $rc $(date)" | tee -a "$LOGS/collect_libero.log"
  done
  [ -n "${TAG:-}" ] || echo ALL_DONE | tee -a "$LOGS/collect_libero.log"
  ;;
fill)   # failed replays leave an empty data group; replace them with the first official demo that replays successfully
  empty() { $PY -c "import h5py,sys; [print(f) for f in sys.argv[1:] if not len(h5py.File(f,'r')['data'])]" "$RAW/replay"/*/*_demo.hdf5; }
  for k in $(seq 1 "${MAX_DEMO:-10}"); do
    todo=$(empty); [ -n "$todo" ] || break
    echo "=== fill demo $k for $(echo "$todo" | wc -l) tasks $(date)" | tee -a "$LOGS/collect_libero.log"
    try=$EV/data/libero_cache/replay_demo$k
    DEMO=$k OUT=$try TAG=_demo$k bash "$0" replay
    for f in $todo; do
      g=$try/$(basename "$(dirname "$f")")/$(basename "$f")
      if [ -n "$($PY -c "import h5py,sys; print(len(h5py.File(sys.argv[1],'r')['data']) or '')" "$g")" ]; then
        cp -f "$g" "$f"; echo "filled $(basename "$f") with official demo_$k" | tee -a "$LOGS/collect_libero.log"; fi
    done
  done
  echo "unfilled: $(empty | wc -l)" | tee -a "$LOGS/collect_libero.log"
  echo ALL_DONE | tee -a "$LOGS/collect_libero.log"
  ;;
esac
