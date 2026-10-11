"""DualRLBench tasks: single-arm RLBench tasks executed by one duo arm.

The stock task ``.ttm`` (waypoints, success conditions) is reused unchanged.
Every stock waypoint is mapped to the acting arm. The other arm gets one hold
waypoint at its own tip: the fork's bimanual executor needs a waypoint per arm,
and repeats an arm's last waypoint while the other arm is still moving.
"""

from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

HOLD_WAYPOINT_NOTE = "idle arm holds its home tip pose (planned zero-length path each segment)"


def _make_single_arm_task(stock_module: str, stock_class: str, acting: str):
    import importlib

    from pyrep.objects.dummy import Dummy
    from pyrep.objects.object import Object
    from rlbench.backend.task import BimanualTask

    stock = getattr(importlib.import_module(stock_module), stock_class)
    idle = "left" if acting == "right" else "right"
    tip_name = {"right": "Panda_rightArm_tip", "left": "Panda_leftArm_tip"}

    class SingleArmDuoTask(BimanualTask):
        acting_arm = acting
        idle_arm = idle

        def __init__(self, pyrep, robot, name: str = None):
            # name selects the stock .ttm (task_ttms/<name>.ttm)
            super().__init__(pyrep, robot, name or stock_module.rsplit(".", 1)[-1])

        def init_task(self) -> None:
            stock.init_task(self)
            n = 0
            while Object.exists(f"waypoint{n}"):
                n += 1
            self._n_stock_waypoints = n
            self._hold_name = f"waypoint{n}"
            hold = Dummy.create(size=0.01)
            hold.set_name(self._hold_name)
            hold.set_parent(self.get_base())   # removed with the task model on unload
            self.waypoint_mapping = defaultdict(lambda: acting)
            self.waypoint_mapping[self._hold_name] = idle

        def init_episode(self, index: int) -> List[str]:
            descriptions = stock.init_episode(self, index)
            tip = Dummy(tip_name[idle])
            hold = Dummy(self._hold_name)
            hold.set_position([0.0, 0.0, 0.0], relative_to=tip)
            hold.set_orientation([0.0, 0.0, 0.0], relative_to=tip)
            return descriptions

        def variation_count(self) -> int:
            return stock.variation_count(self)

        def base_rotation_bounds(self) -> Tuple[List[float], List[float]]:
            return stock.base_rotation_bounds(self)

        def boundary_root(self):
            return stock.boundary_root(self)

    SingleArmDuoTask.__name__ = f"{acting.capitalize()}{stock_class}"
    return SingleArmDuoTask


def right_close_microwave():
    """``close_microwave`` (stock RLBench) executed by the right duo arm."""
    return _make_single_arm_task("rlbench.tasks.close_microwave", "CloseMicrowave", "right")


TASKS = {"right_close_microwave": right_close_microwave}


def get_task_class(name: str):
    if name not in TASKS:
        raise ValueError(f"unknown DualRLBench task {name!r}; known: {sorted(TASKS)}")
    return TASKS[name]()
