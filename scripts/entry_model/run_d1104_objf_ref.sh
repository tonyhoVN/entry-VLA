#!/usr/bin/env bash
# Entry Method 2 (F2G object frame) on the d1104 demos with the box pose corrected to the object cloud, seeds 0-2.
# Same F2G cache, split and settings as run_d1104_methods.sh m2; only the object frame of the box changes.
# Run from the repo root (tmux):  bash scripts/entry_model/run_d1104_objf_ref.sh [GPU]     GPU default 1
set -euo pipefail
GPU=${1:-1}
C=configs/entry_model/robotwin_place_mug_cardbox_d1104_objf_ref.yaml
PY=~/miniconda3/envs/entrytrain/bin/python
L=logs/entry_model; OUT=runs/entry_diffusion/d1104_objf_ref_compare
mkdir -p $L $OUT
# 1. object-frame cache with the cloud-fitted box pose, and how well the cloud fits the box before / after
$PY scripts/entry_model/build_object_frame_cache.py --config $C 2>&1 | tee $L/d1104_objf_ref_cache.log
$PY scripts/entry_model/check_box_fit.py --cache data/entry_train/robotwin_place_mug_cardbox_d1104_objf_ref 2>&1 | tee $L/d1104_objf_ref_fit.log
# 2. three seeds; seed 0 to the deployable path in the config
for s in 0 1 2; do
  out=$OUT/method2_seed$s; [ $s = 0 ] && out=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_ref
  $PY scripts/entry_model/train_entry_diffusion.py --config $C --device cuda:$GPU --seed $s --out $out \
      2>&1 | tee $L/d1104_objf_ref_train_seed$s.log
done
# 3. against Method 2 with raw F2G poses, Method 1 and the baselines, per arm
$PY scripts/entry_model/compare_entry_reports.py \
    --run "M2 raw F2G=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf,runs/entry_diffusion/d1104_compare/method2_seed1,runs/entry_diffusion/d1104_compare/method2_seed2" \
    --run "M2 corrected=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_ref,$OUT/method2_seed1,$OUT/method2_seed2" \
    --run "M1 centroid=runs/entry_diffusion/robotwin_place_mug_cardbox_d1104,runs/entry_diffusion/d1104_compare/method1_seed1,runs/entry_diffusion/d1104_compare/method1_seed2" \
    --out $OUT/compare.json 2>&1 | tee $L/d1104_objf_ref_compare.log
echo done
