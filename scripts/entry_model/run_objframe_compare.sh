#!/usr/bin/env bash
# F2G object-frame entry model vs the centroid frame with the same inputs (text + point cloud), seeds 0-2, one GPU.
# Needs the F2G cache (embed_f2g_features.py). Run from the repo root inside the entrytrain env:
#   bash scripts/entry_model/run_objframe_compare.sh [DEVICE]          (default cuda:1)
set -euo pipefail
DEV=${1:-cuda:1}
OBJ=configs/entry_model/robotwin_place_mug_cardbox_objf.yaml
BASE=configs/entry_model/robotwin_place_mug_cardbox.yaml
OUT=runs/entry_diffusion/objf_compare
mkdir -p logs/entry_model "$OUT"
python scripts/entry_model/build_object_frame_cache.py --config $OBJ 2>&1 | tee logs/entry_model/objf_cache.log
for s in 0 1 2; do
  python scripts/entry_model/train_entry_diffusion.py --config $OBJ --device $DEV --seed $s \
      --out $OUT/objf_textcloud_seed$s 2>&1 | tee logs/entry_model/train_objf_textcloud_seed$s.log
  python scripts/entry_model/train_entry_diffusion.py --config $BASE --no-vision --no-centroid --device $DEV --seed $s \
      --out $OUT/centroid_textcloud_seed$s 2>&1 | tee logs/entry_model/train_centroid_textcloud_seed$s.log
done
echo "done: $OUT"
