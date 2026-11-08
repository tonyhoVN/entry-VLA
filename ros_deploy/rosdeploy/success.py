"""Ground-truth success of one place_mug_cardbox episode in Isaac Sim, from the simulator's own object pose.

Same rule as RoboTwin's place_cup_cardbox.check_success (src/entry_vla/sim/robotwin/tasks/place_cup_cardbox.py):
  * the mug bottom (model_data functional point 1) lies inside the box body in x-y with a 3 cm margin,
  * it is within 3 cm of the box floor height,
  * the mug is upright: its model +y axis has a world z component > 0.9,
  * both grippers are open.
Inputs, all from the episode folder: the layout record of run_simulation.py --layout-out (box pose and scale in the
Isaac world), the mug pose log of --object-log (PhysX body pose = mug model frame, quaternion xyzw), and the
grippers' measured openings at the end of the episode. The box body bounds are RoboTwin's (URDF units, box root
frame, scaled by the layout's box scale). Nothing here feeds the policy or the entry model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# 037_box/426 body bounds in its URDF root frame (RoboTwin place_cup_cardbox.BOX_BODY_MIN / MAX)
BOX_BODY_MIN = np.array([-0.513, -0.693, -0.189])
BOX_BODY_MAX = np.array([0.474, 0.699, 0.260])
INSIDE_MARGIN_M, FLOOR_TOL_M, UPRIGHT_MIN = 0.03, 0.03, 0.9


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return quat_wxyz_to_R([w, x, y, z])


def read_pose_log(path) -> List[Dict]:
    """Rows {"t", "p", "q_xyzw"} of an --object-log JSONL file (a truncated last line is skipped)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def mug_bottom_model(model_data_json) -> np.ndarray:
    """Functional point 1 (the bottom) of a RoboTwin mug in its model frame, metres (model_data scale applied)."""
    d = json.loads(Path(model_data_json).read_text())
    fm = np.asarray(d["functional_matrix"][1], float)
    return fm[:3, 3] * np.asarray(d["scale"], float)


def evaluate(layout: Dict, poses: Sequence[Dict], bottom_model: np.ndarray, openings: Dict[str, Optional[float]],
             open_min_m: float) -> Dict:
    """Success and its parts at the last logged pose; also the highest rise of the mug bottom while upright over the
    episode (a diagnostic: > 5 cm means the mug was lifted at some point) and whether it ends on its side."""
    if not poses:
        return {"success": False, "reason": "no object pose logged"}
    box = layout["world"]["cardbox_037_box"]
    R_WB, t_WB = quat_wxyz_to_R(box["quat_wxyz"]), np.asarray(box["xyz"], float)
    lo, hi = BOX_BODY_MIN * float(box["scale"]), BOX_BODY_MAX * float(box["scale"])

    def bottom_W(row):
        return np.asarray(row["p"], float) + quat_xyzw_to_R(row["q_xyzw"]) @ bottom_model

    b0, b_end = bottom_W(poses[0]), bottom_W(poses[-1])
    p_B = R_WB.T @ (b_end - t_WB)                       # mug bottom in the box root frame
    inside_xy = bool(np.all(p_B[:2] > lo[:2] + INSIDE_MARGIN_M) and np.all(p_B[:2] < hi[:2] - INSIDE_MARGIN_M))
    on_floor = bool(abs(p_B[2] - lo[2]) < FLOOR_TOL_M)
    up_z = float((quat_xyzw_to_R(poses[-1]["q_xyzw"]) @ np.array([0.0, 1.0, 0.0]))[2])
    upright = up_z > UPRIGHT_MIN
    grippers_open = all(w is not None and w >= open_min_m for w in openings.values())
    # rise of the bottom while the mug is upright: a mug knocked onto its side also raises its bottom point (by about
    # its radius), so only upright samples count as a lift
    ups = [float((quat_xyzw_to_R(r["q_xyzw"]) @ np.array([0.0, 1.0, 0.0]))[2]) for r in poses]
    rise = max(float(bottom_W(r)[2] - b0[2]) if u > UPRIGHT_MIN else 0.0 for r, u in zip(poses, ups))
    return {"success": bool(inside_xy and on_floor and upright and grippers_open),
            "inside_xy": inside_xy, "on_floor": on_floor, "upright": bool(upright), "grippers_open": grippers_open,
            "bottom_in_box_frame_m": p_B.round(4).tolist(), "box_body_lo_hi_m": [lo.round(4).tolist(), hi.round(4).tolist()],
            "up_axis_z": round(up_z, 3), "openings_m": openings, "open_min_m": open_min_m,
            "max_bottom_rise_m": round(rise, 4), "lifted": rise > 0.05, "tipped": up_z < 0.5,
            "displacement_xy_m": round(float(np.linalg.norm(b_end[:2] - b0[:2])), 4),
            "t_last_s": poses[-1]["t"], "n_poses": len(poses)}
