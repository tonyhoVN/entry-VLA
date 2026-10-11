"""DualRLBench: the PerAct2 bimanual RLBench fork with the two Pandas re-mounted
as the ``prismatic_fr3_duo`` robot (one base block on a rail, arms at +-0.1 m
rolled -+45 deg), FR3 joint limits and a duo home pose.

Runs in the ``peract2`` env (CPython 3.8, CoppeliaSim 4.1). Scene id
``dual_rlbench_fr3duo_v1``; it is a separately named custom scene, not the stock
PerAct2 layout, so stock PerAct2 demonstrations do not transfer to it.

What is modelled from the URDF: mount transforms, slider position (static, not
actuated), FR3 joint limits, base block / rail as render-only primitives.
What is NOT: FR3 link meshes, masses and inertias (the arms are RLBench's Panda
models; the kinematic chain is identical, ``layout.check_chain``), and the
URDF's TCP (RLBench waypoints target each arm's ``Panda_<side>Arm_tip`` dummy;
the measured tip-vs-URDF-TCP offset is reported by ``apply_duo_layout``).
"""

from __future__ import annotations

import logging
from os.path import join
from typing import Dict, Optional, Sequence

import numpy as np

from .layout import ARMS, DuoFrankaLayout, base_box_and_rail

SCENE_ID = "dual_rlbench_fr3duo_v1"
DEFAULT_HOME_TCP = {"right": (-0.05, -0.25, 1.15), "left": (-0.05, 0.25, 1.15)}
_ARM_NAME = {"right": "Panda_rightArm", "left": "Panda_leftArm"}
# RLBench's Panda model reads joint 4 offset from the Franka DH angle: q_DH = q_sim + offset.
# Least-squares fit of joint axes vs geometry.franka MDH over 6 random configs of the stock
# PerAct2 scene: 0.0697 rad on joint 4, all others 0, residual 1.3e-4 m RMS.
RLBENCH_PANDA_Q_OFFSET = np.array([0.0, 0.0, 0.0, 0.0698, 0.0, 0.0, 0.0])


def sim_to_dh(q_sim) -> np.ndarray:
    return np.asarray(q_sim, dtype=np.float64) + RLBENCH_PANDA_Q_OFFSET


def dh_to_sim(q_dh) -> np.ndarray:
    return np.asarray(q_dh, dtype=np.float64) - RLBENCH_PANDA_Q_OFFSET


def _apply_matrix(obj, T: np.ndarray) -> None:
    obj.set_matrix(np.asarray(T, dtype=np.float64))


def apply_duo_layout(pyrep, arms: Dict[str, object], layout: DuoFrankaLayout,
                     home_tcp: Optional[Dict[str, Sequence[float]]] = None) -> Dict[str, object]:
    """Move both arm trees to the URDF mounts, set FR3 limits and the home pose.

    Each arm's tree root (``Panda_<side>Arm``, the link0 shape) is moved so its
    joint1 frame lands at ``T_W_link0 @ Tz(0.333)`` (URDF joint1 origin); the
    shape-vs-joint1 offset of the Panda model is preserved. The returned report
    compares every simulated joint origin with the URDF/MDH forward kinematics.
    """
    from pyrep.const import PrimitiveShape
    from pyrep.objects.shape import Shape

    from ...geometry.transforms import invert_T, make_T

    home_tcp = home_tcp or DEFAULT_HOME_TCP
    report: Dict[str, object] = {"scene_id": SCENE_ID, "layout": layout.as_dict(), "arms": {}}
    for side in ARMS:
        arm = arms[side]
        root = Shape(_ARM_NAME[side])
        j1 = arm.joints[0]
        T_W_root, T_W_j1 = root.get_matrix(), j1.get_matrix()
        T_W_j1_new = layout.T_W_link0(side) @ make_T(p=[0.0, 0.0, 0.333])
        _apply_matrix(root, T_W_j1_new @ invert_T(T_W_j1) @ T_W_root)

        lo, hi = (dh_to_sim(x) for x in layout.q_limits(side))   # URDF FR3 limits, sim convention
        arm.set_joint_intervals([False] * 7, [[float(a), float(b - a)] for a, b in zip(lo, hi)])
        q_home = layout.home_q(side, home_tcp[side])                  # DH / URDF convention
        arm.set_joint_positions(dh_to_sim(q_home).tolist(), disable_dynamics=True)
        arm.set_joint_target_positions(dh_to_sim(q_home).tolist())

        frames = layout.arm_model(side).link_frames(sim_to_dh(arm.get_joint_positions()))
        axis_err, axis_ang = [], []
        for jt, F in zip(arm.joints, frames[:7]):   # joint frames may sit anywhere along their axis
            M, a = jt.get_matrix(), F[:3, 2]
            d = M[:3, 3] - F[:3, 3]
            axis_err.append(float(np.linalg.norm(d - (d @ a) * a)))
            axis_ang.append(float(np.arccos(np.clip(abs(M[:3, 2] @ a), -1.0, 1.0))))
        T_W_tip = arm.get_tip().get_matrix()
        T_flange_tip = invert_T(frames[7]) @ T_W_tip
        report["arms"][side] = {
            "q_home_dh": q_home.tolist(), "q_home_sim": dh_to_sim(q_home).tolist(), "home_tcp_W": list(home_tcp[side]),
            "q_offset_dh_minus_sim": RLBENCH_PANDA_Q_OFFSET.tolist(),
            "joint_axis_err_m": float(max(axis_err)), "joint_axis_err_rad": float(max(axis_ang)),
            "T_flange_rlbench_tip": T_flange_tip.tolist(),
            "tip_vs_urdf_tcp_pos_m": float(np.linalg.norm(T_W_tip[:3, 3] - frames[8][:3, 3])),
        }

    for g in base_box_and_rail(layout):
        kind = PrimitiveShape.CUBOID if g["kind"] == "cuboid" else PrimitiveShape.CYLINDER
        s = Shape.create(kind, g["size"], color=g["rgba"][:3], static=True, respondable=False)
        s.set_name(g["name"])
        _apply_matrix(s, g["T_W"])
        # Render-only: link0 sits inside the URDF's visual base block, so a collidable
        # block would report a permanent arm collision.
        s.set_collidable(False)
        s.set_measurable(False)
        s.set_detectable(False)
    pyrep.step()
    return report


def make_environment(action_mode, obs_config, layout: DuoFrankaLayout,
                     home_tcp: Optional[Dict[str, Sequence[float]]] = None, headless: bool = True, **kwargs):
    """Build a ``DualRLBenchEnvironment`` (imports RLBench lazily)."""
    from rlbench.backend.const import BIMANUAL_TTT_FILE
    from rlbench.backend.robot import BimanualRobot
    from rlbench.backend.scene import Scene
    from rlbench.environment import DIR_PATH, Environment

    class DualRLBenchEnvironment(Environment):
        scene_id = SCENE_ID

        def __init__(self):
            super().__init__(action_mode, obs_config=obs_config, headless=headless, robot_setup="dual_panda",
                             **kwargs)
            self.layout = layout
            self.home_tcp = home_tcp
            self.layout_report = None

        def launch(self):
            # Mirrors rlbench.Environment.launch for dual_panda, plus the duo layout BEFORE
            # Scene() records the initial robot configuration trees.
            if self._pyrep is not None:
                raise RuntimeError("Already called launch!")
            from pyrep import PyRep
            from pyrep.robots.arms.dual_panda import PandaLeft, PandaRight
            from pyrep.robots.end_effectors.dual_panda_gripper import PandaGripperLeft, PandaGripperRight

            self._pyrep = PyRep()
            self._pyrep.launch(join(DIR_PATH, BIMANUAL_TTT_FILE), headless=self._headless)
            right_arm, left_arm = PandaRight(), PandaLeft()
            self.layout_report = apply_duo_layout(self._pyrep, {"right": right_arm, "left": left_arm},
                                                  self.layout, self.home_tcp)
            logging.info("duo layout axis err (m): %s", {a: round(r["joint_axis_err_m"], 6)
                                            for a, r in self.layout_report["arms"].items()})
            self._robot = BimanualRobot(right_arm, PandaGripperRight(), left_arm, PandaGripperLeft())
            if self._randomize_every is not None:
                raise NotImplementedError("domain randomization is not wired for DualRLBench")
            self._scene = Scene(self._pyrep, self._robot, self._obs_config, self._robot_setup)
            self._action_mode.arm_action_mode.set_control_mode(self._robot)

    return DualRLBenchEnvironment()
