#!/usr/bin/env bash
# Object-frame entry model with the F2G encoder as shape feature: object-frame F2G input vs camera-frame F2G input
# (both: object-frame targets, text, no crops/centroid), seeds 0-2. Needs the _objf cache (run_objframe_compare.sh).
#   bash scripts/entry_model/run_objframe_f2g_compare.sh [DEVICE]          (default cuda:1; entrytrain env, repo root)
set -euo pipefail
DEV=${1:-cuda:1}
C=configs/entry_model/robotwin_place_mug_cardbox_objf_f2g.yaml
OUT=runs/entry_diffusion/objf_compare
mkdir -p logs/entry_model "$OUT"
python scripts/entry_model/embed_f2g_features.py --config $C --device $DEV 2>&1 | tee logs/entry_model/objf_f2g_embed.log
for s in 0 1 2; do
  python scripts/entry_model/train_entry_diffusion.py --config $C --device $DEV --seed $s \
      --out $OUT/objf_f2gobj_seed$s 2>&1 | tee logs/entry_model/train_objf_f2gobj_seed$s.log
  python scripts/entry_model/train_entry_diffusion.py --config $C --cache data/entry_train/robotwin_place_mug_cardbox_s2gt_objf \
      --device $DEV --seed $s --out $OUT/objf_f2gcam_seed$s 2>&1 | tee logs/entry_model/train_objf_f2gcam_seed$s.log
done
echo "done: $OUT"
