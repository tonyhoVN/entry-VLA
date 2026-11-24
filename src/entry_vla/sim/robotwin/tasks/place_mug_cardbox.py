"""RoboTwin 2.0 task place_mug_cardbox: one arm picks up a mug and puts it inside an open cardboard box.

place_cup_cardbox (linked next to this file into <RoboTwin>/envs/) with the cup replaced by RoboTwin's 039_mug,
models 0-9 and the same random handle yaw as hanging_mug. Mugs are 11-13 cm tall with up to ~18 cm footprint incl.
the handle (model_data extents x scale), so the carton is larger: scale drawn per seed from [0.20, 0.25]
(19.7-24.7 x 27.8-34.8 x 9.0-11.2 cm; until 2026-11-03 fixed 0.22), box centre x in [-0.10, 0.10], y in
[-0.18, 0.02] (2026-11-04; was x +-0.04, y -0.12..-0.06), mug centre >= 0.10 m beyond the box edge (|x| <= 0.32) on a
side with room. Grasp: RoboTwin picks among the mug's 6 annotated side grasps, from a fully open gripper
(no pre-close, as hanging_mug). Functional point 1 = mug bottom.
"""

from .place_cup_cardbox import *


class place_mug_cardbox(place_cup_cardbox):
    BOX_SCALE_RANGE = (0.20, 0.25)
    BOX_XLIM = [-0.10, 0.10]
    BOX_YLIM = [-0.18, 0.02]
    OBJ_XLIM = None                           # box edge + 0.10 (mug half-footprint <= 0.09) .. 0.32
    BOTTOM_FP = 1
    LIFT = 0.15                               # walls 0.090-0.112 m

    def load_object(self, xlim):
        mug_id = np.random.choice(range(10))
        obj = rand_create_actor(
            self,
            xlim=xlim,
            ylim=self.obj_ylim,                 # OBJ_YLIM [-0.2, 0.05] + box_y_shift, or the drawn y (load_actors)
            modelname="039_mug",
            rotate_rand=True,
            rotate_lim=[0, 1.57, 0],
            qpos=[0.707, 0.707, 0, 0],
            convex=True,
            model_id=mug_id,
        )
        return obj, f"039_mug/base{mug_id}"

    def grasp_kwargs(self, arm_tag):
        return {"pre_grasp_dis": 0.05}   # as hanging_mug
