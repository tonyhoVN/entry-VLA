#!/usr/bin/env bash
# Entry-pose Method 1 (centroid frame, stage 4 model) and Method 2 (F2G object frame) on the place_mug_cardbox demos
# recollected 2026-11-04, seeds 0-2 each, one GPU. Run from the repo root (tmux, any shell; envs are called directly):
#   bash scripts/entry_model/run_d1104_methods.sh [GPU] [STAGES]     GPU default 1; STAGES default "render m1 m2"
# render: frame-0 RGB-D of the 20 episodes (robotwin env); m1: cache + VLM features + 3 trainings;
# m2: F2G pose/feature + object-frame copy + 3 trainings (needs m1's cache).
set -euo pipefail
GPU=${1:-1}; STAGES=${2:-render m1 m2}
M1=configs/entry_model/robotwin_place_mug_cardbox_d1104.yaml
M2=configs/entry_model/robotwin_place_mug_cardbox_d1104_objf.yaml
PY=~/miniconda3/envs/entrytrain/bin/python
RT=~/miniconda3/envs/robotwin/bin/python
L=logs/entry_model; OUT=runs/entry_diffusion/d1104_compare
mkdir -p $L $OUT
has() { [[ " $STAGES " == *" $1 "* ]]; }
if has render; then
  for i in $(seq 0 19); do CUDA_VISIBLE_DEVICES=$GPU timeout 600 $RT scripts/entry_model/render_robotwin_frame0_rgbd.py \
      --config $M1 --episode $i 2>&1 | tail -1; done | tee $L/d1104_render_frame0.log
fi
if has m1; then
  $PY scripts/entry_model/build_robotwin_entry_cache.py --config $M1 --device cuda:$GPU 2>&1 | tee $L/d1104_m1_cache.log
  $PY scripts/entry_model/embed_vlm_features.py --config $M1 --device cuda:$GPU 2>&1 | tee $L/d1104_m1_embed.log
  for s in 0 1 2; do
    out=$OUT/method1_seed$s; [ $s = 0 ] && out=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104
    $PY scripts/entry_model/train_entry_diffusion.py --config $M1 --device cuda:$GPU --seed $s --out $out \
        2>&1 | tee $L/d1104_m1_train_seed$s.log
  done
fi
if has m2; then
  $PY scripts/entry_model/embed_f2g_features.py --config $M2 --device cuda:$GPU 2>&1 | tee $L/d1104_m2_f2g.log
  $PY scripts/entry_model/build_object_frame_cache.py --config $M2 2>&1 | tee $L/d1104_m2_objframe.log
  for s in 0 1 2; do
    out=$OUT/method2_seed$s; [ $s = 0 ] && out=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf
    $PY scripts/entry_model/train_entry_diffusion.py --config $M2 --device cuda:$GPU --seed $s --out $out \
        2>&1 | tee $L/d1104_m2_train_seed$s.log
  done
fi
echo "done: $STAGES"
