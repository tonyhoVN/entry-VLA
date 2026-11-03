"""RoboTwin 2.0 task place_mug_cardbox: one arm picks up a mug and puts it inside an open cardboard box.

place_cup_cardbox (linked next to this file into <RoboTwin>/envs/) with the cup replaced by RoboTwin's 039_mug,
models 0-9 and the same random handle yaw as hanging_mug. Mugs are 11-13 cm tall with up to ~18 cm footprint incl.
the handle (model_data extents x scale), so the carton is larger (scale 0.22: 21.7 x 30.6 x 9.9 cm) and the mug starts
further out. Grasp: RoboTwin picks among the mug's 6 annotated side grasps. Functional point 1 = mug bottom.
"""

from .place_cup_cardbox import *


class place_mug_cardbox(place_cup_cardbox):
    BOX_SCALE = 0.22
    OBJ_XLIM = [[0.24, 0.3], [-0.3, -0.24]]   # box half-width 0.109 + mug half-footprint <= 0.09 + margin
    BOTTOM_FP = 1
    LIFT = 0.15                               # walls 0.099 m

    def load_object(self, xlim):
        mug_id = np.random.choice(range(10))
        obj = rand_create_actor(
            self,
            xlim=xlim,
            ylim=[-0.2, 0.05],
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
