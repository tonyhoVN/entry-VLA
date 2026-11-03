"""RoboTwin 2.0 task place_cup_plasticbox: one arm picks up a cup and puts it inside an open plastic box.

Not part of the entry_vla package: this file is linked into <RoboTwin>/envs/ by
`scripts/robotwin/setup_robotwin_server.sh tasks` and imported there by RoboTwin's collect_data.py (relative imports
below are RoboTwin's). Objects come from RoboTwin's asset set: 021_cup (model 0, the cup with annotated rim grasps
used by place_empty_cup) and 062_plasticbox (models 3/5, the boxes used by place_cans_plasticbox).

Layout (world frame, m): the box sits near the table centre with its long side along y; the cup is on the left or
right side (random per seed) and that side's arm does the task. Expert: rim grasp as in place_empty_cup, lift, move
the cup's bottom (functional point 0) 2 cm above the box floor centre (mean of the box's two functional points), open,
retreat up. Success: cup bottom inside the box footprint and near its floor, cup upright, both grippers open.
"""

from ._base_task import Base_Task
from .utils import *
import sapien


class place_cup_plasticbox(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.plasticbox_id = np.random.choice([3, 5], 1)[0]
        self.plasticbox = rand_create_actor(
            self,
            xlim=[-0.03, 0.03],
            ylim=[-0.12, -0.04],
            modelname="062_plasticbox",
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
            model_id=self.plasticbox_id,
        )
        self.plasticbox.set_mass(0.5)   # heavier than place_cans_plasticbox's 0.05 so a brushing pad does not shove it

        # Box half-width along x is ~0.078 and the cup radius ~0.044: |x| >= 0.18 keeps >= 3 cm between them.
        tag = np.random.randint(0, 2)
        cup_xlim = [[0.18, 0.3], [-0.3, -0.18]]
        self.cup_id = 0
        self.cup = rand_create_actor(
            self,
            xlim=cup_xlim[tag],
            ylim=[-0.2, 0.05],
            modelname="021_cup",
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
            model_id=self.cup_id,
        )

        self.add_prohibit_area(self.cup, padding=0.05)
        self.add_prohibit_area(self.plasticbox, padding=0.05)
        self.delay(2)

    def box_floor_center(self):
        """World [x, y, z, qw, qx, qy, qz] of the box floor centre (mean of its two functional points)."""
        fp0 = np.array(self.plasticbox.get_functional_point(0))
        fp1 = np.array(self.plasticbox.get_functional_point(1))
        return np.concatenate([(fp0[:3] + fp1[:3]) / 2, fp0[3:]]).tolist()

    def play_once(self):
        cup_pose = self.cup.get_pose().p
        arm_tag = ArmTag("right" if cup_pose[0] > 0 else "left")

        # Pre-shape the gripper, then grasp the rim as in place_empty_cup
        self.move(self.close_gripper(arm_tag, pos=0.6))
        self.move(
            self.grasp_actor(
                self.cup,
                arm_tag,
                pre_grasp_dis=0.1,
                contact_point_id=[0, 2][int(arm_tag == "left")],
            ))
        # Lift well above the box walls (~0.075 m) before moving over the box
        self.move(self.move_by_displacement(arm_tag, z=0.12, move_axis="world"))

        # get_place_pose turns the cup so its functional-point z axis matches the target's; the box frame's z is not
        # the cup's, which asked the planner to tip the cup (no plan, seed 0). Target = box floor xyz + the cup's
        # current orientation, so the cup is translated only.
        target_pose = self.box_floor_center()[:3] + list(self.cup.get_functional_point(0)[3:])
        self.move(
            self.place_actor(
                self.cup,
                arm_tag,
                target_pose=target_pose,
                functional_point_id=0,
                constrain="free",   # keep the hand orientation ("auto" aligned to the box frame: no plan, seed 0)
                pre_dis=0.1,
                dis=0.02,
            ))
        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis="world"))

        self.info["info"] = {
            "{A}": f"021_cup/base{self.cup_id}",
            "{B}": f"062_plasticbox/base{self.plasticbox_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        cup_bottom = np.array(self.cup.get_functional_point(0, "pose").p)
        floor = np.array(self.box_floor_center()[:3])
        inside_xy = np.linalg.norm(cup_bottom[:2] - floor[:2]) < 0.05
        on_floor = abs(cup_bottom[2] - floor[2]) < 0.03
        cup_up = self.cup.get_pose().to_transformation_matrix()[:3, :3] @ np.array([0.0, 1.0, 0.0])   # model +y = up
        upright = cup_up[2] > 0.9
        return bool(inside_xy and on_floor and upright and self.is_left_gripper_open()
                    and self.is_right_gripper_open())
