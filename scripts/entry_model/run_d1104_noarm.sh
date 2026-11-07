#!/usr/bin/env bash
# Entry-pose Method 2 (F2G object frame) on the d1104 demos with the arm NOT named in the model text, seeds 0-2, one
# GPU. Only the text changes vs run_d1104_methods.sh m2 (cache re-templated, same F2G poses / clouds / split).
# Run from the repo root (tmux):  bash scripts/entry_model/run_d1104_noarm.sh [GPU]     GPU default 1
set -euo pipefail
GPU=${1:-1}
M1=configs/entry_model/robotwin_place_mug_cardbox_d1104_noarm.yaml
M2=configs/entry_model/robotwin_place_mug_cardbox_d1104_objf_noarm.yaml
PY=~/miniconda3/envs/entrytrain/bin/python
L=logs/entry_model; OUT=runs/entry_diffusion/d1104_noarm_compare
mkdir -p $L $OUT
# 1. no-arm text caches: Method 1 (kept for later runs) and Method 2 (trained below)
$PY scripts/entry_model/retemplate_entry_cache.py --config $M1 --device cuda:$GPU 2>&1 | tee $L/d1104_noarm_m1_cache.log
$PY scripts/entry_model/retemplate_entry_cache.py --config $M2 --device cuda:$GPU 2>&1 | tee $L/d1104_noarm_m2_cache.log
# 2. Method 2 trainings; seed 0 goes to the deployable path in the config
for s in 0 1 2; do
  out=$OUT/method2_seed$s; [ $s = 0 ] && out=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_noarm
  $PY scripts/entry_model/train_entry_diffusion.py --config $M2 --device cuda:$GPU --seed $s --out $out \
      2>&1 | tee $L/d1104_noarm_m2_train_seed$s.log
done
# 3. comparison with the arm-text Method 2 runs and the baselines, per arm
$PY scripts/entry_model/compare_entry_reports.py \
    --run "M2 arm text=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf,runs/entry_diffusion/d1104_compare/method2_seed1,runs/entry_diffusion/d1104_compare/method2_seed2" \
    --run "M2 no arm=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_noarm,$OUT/method2_seed1,$OUT/method2_seed2" \
    --out $OUT/compare.json 2>&1 | tee $L/d1104_noarm_compare.log
echo done
