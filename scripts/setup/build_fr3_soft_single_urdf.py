#!/usr/bin/env python3
"""Write the single-arm soft-gripper FR3 URDF (one arm of the duo URDF, prefix removed).

  python3 scripts/setup/build_fr3_soft_single_urdf.py                       # right arm of prismatic_fr3_duo_soft.urdf
  python3 scripts/setup/build_fr3_soft_single_urdf.py --dry-run             # print link/joint counts, write nothing
Mesh URIs stay ``package://...`` (resolved by the scene's ``mesh_roots``).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from entry_vla.sim.rlbench_soft import REPO, single_arm_urdf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duo-urdf", default=os.path.join(REPO, "configs/robots/prismatic_fr3_duo_soft.urdf"))
    ap.add_argument("--arm", choices=["right", "left"], default="right")
    ap.add_argument("--out", default=os.path.join(REPO, "configs/robots/fr3_soft_single.urdf"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    tree = single_arm_urdf(a.duo_urdf, a.arm)
    r = tree.getroot()
    print(f"{len(r.findall('link'))} links, {len(r.findall('joint'))} joints from the {a.arm} arm of {a.duo_urdf}")
    if a.dry_run:
        return
    tree.write(a.out, encoding="unicode", xml_declaration=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
