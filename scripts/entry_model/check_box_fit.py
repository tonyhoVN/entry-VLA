#!/usr/bin/env python3
"""How well the F2G box holds the detected object cloud, per entry object, raw F2G pose vs cloud-corrected pose.

Reads an object-frame cache built with build_object_frame_cache.py --refine-yaw. For each sample: the fraction of
merged-cloud points inside the box (F2G pose + F2G size, and corrected pose + fitted size, 5 mm tolerance) and the
yaw correction. Read-only.

  python scripts/entry_model/check_box_fit.py --cache data/entry_train/robotwin_place_mug_cardbox_d1104_objf_ref
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def inside(P_W, T_WO, size, tol=0.005):
    """Fraction of world points inside the box (T_WO, size) grown by tol."""
    from entry_vla.data.object_frame import points_to_object
    p = points_to_object(T_WO, P_W)
    return float((np.abs(p) <= np.asarray(size) / 2 + tol).all(1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    index = json.load(open(os.path.join(a.cache, "index.json")))
    rows = {}
    for e in index["episodes"]:
        z = np.load(os.path.join(a.cache, e["file"]))
        if "T_WO_f2g" not in z.files:
            raise SystemExit(f"{a.cache} was built without --refine-yaw")
        # the cloud back in the world frame (it is stored in the corrected object frame)
        T = z["T_WO"].astype(float)
        P_W = z["obj_points"][:, :3].astype(float) @ T[:3, :3].T + T[:3, 3]
        raw = inside(P_W, z["T_WO_f2g"].astype(float), z["f2g_size_m"])
        cor = inside(P_W, T, z["obj_size_m"])
        rows.setdefault(e["object_role"], []).append((raw, cor, float(z["yaw_correction_deg"]), bool(z["yaw_refine_applied"])))
    for role, v in rows.items():
        v = np.array(v, float)
        print(f"{role:7s} n={len(v)} corrected {int(v[:, 3].sum())}: cloud inside box raw F2G {v[:, 0].mean():.2f} "
              f"(min {v[:, 0].min():.2f}) -> corrected {v[:, 1].mean():.2f} (min {v[:, 1].min():.2f}); "
              f"yaw change {v[:, 2].min():+.0f}..{v[:, 2].max():+.0f} deg")


if __name__ == "__main__":
    main()
