"""RoboTwin 2.0 task place_cup_cardbox: one arm picks up a cup and puts it inside an open cardboard box.

Not part of the entry_vla package: linked into <RoboTwin>/envs/ by `scripts/robotwin/setup_robotwin_server.sh tasks`
(relative imports below are RoboTwin's). Same expert as place_cup_plasticbox, with the box replaced by RoboTwin's
cardboard box 037_box (PartNet-Mobility "Box" 426, articulated: body + two top flaps).

Box geometry (URDF units, root frame z up, measured from the collision shapes in SAPIEN): body x [-0.513, 0.474],
y [-0.693, 0.699], z [-0.189, 0.260]; the two flaps (0.26 long) hinge on the top edges at x ~ +-0.5. Flap qpos 0 =
lying flat outward, ~1.4 = hanging down the outer walls, ~-1.57 = upright, ~-3.1 = folded in (closed).
RoboTwin's create_sapien_urdf_obj always takes the asset's scale 0.05 (a 7 cm box, smaller than the 8.8 cm cup), so the
box is loaded here at BOX_SCALE (17.8 x 25.0 x 8.1 cm), root fixed (an articulated carton of 0.01 kg links would be
shoved by the pads), flaps hanging down (open box).
Subclasses (place_mug_cardbox) swap the object through BOX_SCALE, OBJ_XLIM, load_object(), grasp_kwargs() and
BOTTOM_FP (the object's functional point at its bottom).
Both arms start every episode at the fr3 "ready" joints (READY_JOINTS, the same as configs/deploy.yaml
robotwin.backend.ready_joints), set at reset before the objects load and before the first recorded frame, instead of
the embodiment homestate (hands hovering over the table, in the head view and in the way of the objects).
"""

from ._base_task import Base_Task
from .utils import *
from .utils.actor_utils import ArticulationActor
import sapien

BOX_BODY_MIN = np.array([-0.513, -0.693, -0.189])   # URDF units, root frame
BOX_BODY_MAX = np.array([0.474, 0.699, 0.260])
FLAPS_OPEN = [1.4, 1.4]                             # hanging down the outer walls
READY_JOINTS = [0.0, -0.785398, 0.0, -2.35619, 0.0, 1.5708, 0.785398]   # fr3 "ready", rad, both arms


def filter_sides(sides, side):
    """x ranges [[lo, hi], ...] of the object kept for side (None = all). World x > 0 is the right arm's side, the
    same rule play_once uses to pick the arm; a range counts as left when its centre is at x < 0."""
    if side is None:
        return [list(x) for x in sides]
    keep = [list(x) for x in sides if ((x[0] + x[1]) / 2 > 0) == (side == "right")]
    if not keep:
        raise RuntimeError(f"no object x range on the {side} side (ranges {sides})")
    return keep


class place_cup_cardbox(Base_Task):
    BOX_SCALE = 0.18
    BOX_SCALE_RANGE = None                  # (lo, hi): box scale drawn uniformly per seed instead of BOX_SCALE
    BOX_XLIM = [-0.03, 0.03]
    BOX_YLIM = [-0.12, -0.06]
    OBJ_XLIM = [[0.2, 0.3], [-0.3, -0.2]]   # right / left side of the box; None = from the box edge (OBJ_CLEARANCE)
    OBJ_CLEARANCE = 0.1                     # m, box body edge -> object centre, when OBJ_XLIM is None
    OBJ_XMAX = 0.32                         # m, |x| limit of the object centre, when OBJ_XLIM is None
    OBJ_MIN_RANGE = 0.02                    # m, a side needs at least this x range for the object, when OBJ_XLIM is None
    OBJ_YLIM = [-0.2, 0.05]                 # m, y range of the object centre (shifted by box_y_shift)
    # Head-view check (task-config key obj_in_head_view): the object is treated as an upright box of half-size
    # OBJ_VIEW_HALF (horizontal, incl. a handle in any yaw) and height OBJ_VIEW_HEIGHT standing at its centre; all 8
    # corners must project VIEW_MARGIN_PX inside the head-camera image.
    OBJ_VIEW_HALF = 0.09                    # m (mug: footprint up to ~0.18 incl. handle)
    OBJ_VIEW_HEIGHT = 0.13                  # m (mug: 0.11-0.13 tall)
    VIEW_MARGIN_PX = 8
    VIEW_TRIES = 500                        # position draws before giving up on a seed
    BOTTOM_FP = 0
    LIFT = 0.12                             # m, world z, before moving over the box

    def setup_demo(self, **kwags):
        # Optional task-config keys (defaults keep the stock scenes and their random draws unchanged):
        #   box_y_shift (m, world +y = away from the robots): shifts the box range BOX_YLIM and the object range
        #     OBJ_YLIM by the same amount (the realcam config sets it so the layout sits mid-table as on the real table)
        #   obj_in_head_view (bool): draw the object position until the whole object is inside the head-camera image
        #   obj_side ("left" | "right" | null): keep only that side of the box for the object, so the expert (object
        #     side -> arm, see play_once) always uses that arm (left-arm-only data and tests, 2026-11-25)
        self.box_y_shift = float(kwags.pop("box_y_shift", 0.0) or 0.0)
        self.obj_in_head_view = bool(kwags.pop("obj_in_head_view", False))
        self.obj_side = kwags.pop("obj_side", None) or None
        if self.obj_side not in (None, "left", "right"):
            raise ValueError(f"obj_side must be left, right or null, got {self.obj_side!r}")
        super()._init_task_env_(**kwags)

    def start_at_ready(self):
        """Put both arms at READY_JOINTS (set, not driven: this is the reset state, nothing is recorded yet) and make
        it the arms' home (drive targets, homestate, RoboTwin's origin pose used by back_to_origin)."""
        robot = self.robot
        for arm in ("left", "right"):
            entity = getattr(robot, f"{arm}_entity")
            joints = getattr(robot, f"{arm}_arm_joints")
            active = entity.get_active_joints()
            q = entity.get_qpos()
            for j, v in zip(joints, READY_JOINTS):
                q[active.index(j)] = v
                j.set_drive_target(v)
            entity.set_qpos(q)
            entity.set_qvel(np.zeros_like(q))
            setattr(robot, f"{arm}_homestate", list(READY_JOINTS))
        robot.set_origin_endpose()

    def load_cardbox(self, xlim, ylim):
        pose = rand_pose(xlim=xlim, ylim=ylim, zlim=[0.741 - BOX_BODY_MIN[2] * self.box_scale], rotate_rand=False,
                         qpos=[1, 0, 0, 0])
        loader = self.scene.create_urdf_loader()
        loader.scale = self.box_scale
        loader.fix_root_link = True
        loader.load_multiple_collisions_from_file = True
        art = loader.load_multiple("assets/objects/037_box/426/mobility.urdf")[0][0]
        art.set_pose(pose)
        art.set_name("037_box")
        box = ArticulationActor(art, {"scale": self.box_scale, "extents": (BOX_BODY_MAX - BOX_BODY_MIN).tolist()})
        box.set_qpos(np.array(FLAPS_OPEN))
        return box

    def load_object(self, xlim):
        """Create the object to put in the box; returns (actor, info string "<model>/base<id>")."""
        obj = rand_create_actor(
            self,
            xlim=xlim,
            ylim=self.obj_ylim,                 # set by load_actors (OBJ_YLIM + box_y_shift, or the drawn y)
            modelname="021_cup",
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
            model_id=0,
        )
        return obj, "021_cup/base0"

    def grasp_kwargs(self, arm_tag):
        return {"pre_grasp_dis": 0.1, "contact_point_id": [0, 2][int(arm_tag == "left")]}   # rim, as place_empty_cup

    def load_actors(self):
        self.start_at_ready()
        # Body along x: half-width 0.089 (+ ~0.01 hanging flap); cup radius ~0.044 -> |x| >= 0.2 keeps >= 5 cm apart.
        self.box_scale = (float(np.random.uniform(*self.BOX_SCALE_RANGE)) if self.BOX_SCALE_RANGE else self.BOX_SCALE)
        # Box and object y ranges, both shifted by the task config's box_y_shift (0 unless set; see setup_demo)
        shift = getattr(self, "box_y_shift", 0.0)
        ylim = [y + shift for y in self.BOX_YLIM]
        obj_ylim = [y + shift for y in self.OBJ_YLIM]
        self.cardbox = self.load_cardbox(xlim=self.BOX_XLIM, ylim=ylim)
        if self.OBJ_XLIM is None:
            # Object on a random side of the box that leaves room for it (a box near one end has room on one side only)
            lo, hi = self.box_body_world()
            sides = [[hi[0] + self.OBJ_CLEARANCE, self.OBJ_XMAX], [-self.OBJ_XMAX, lo[0] - self.OBJ_CLEARANCE]]
            sides = [x for x in sides if x[1] - x[0] >= self.OBJ_MIN_RANGE]
        else:
            sides = self.OBJ_XLIM
        # Optional one-sided scenes (task-config obj_side): drop the other side's x range
        sides = filter_sides(sides, getattr(self, "obj_side", None))
        if getattr(self, "obj_in_head_view", False):
            # Draw (side, x, y) here and pass the point to load_object, so the object is always fully visible
            x, y = self.draw_obj_in_head_view(sides, obj_ylim)
            xlim, self.obj_ylim = [x, x], [y, y]
        else:
            # Stock draw (same random calls as before this option existed): side here, x and y in load_object
            xlim = sides[np.random.randint(0, len(sides))]
            self.obj_ylim = obj_ylim
        self.cup, self.obj_name = self.load_object(xlim)

        self.add_prohibit_area(self.cup, padding=0.05)
        lo, hi = self.box_body_world()
        self.prohibited_area.append([lo[0] - 0.05, lo[1] - 0.05, hi[0] + 0.05, hi[1] + 0.05])
        self.delay(2)

    def head_view_ok(self, x, y):
        """True if the object box at centre (x, y) on the table projects fully inside the head image (with margin)."""
        cam = self.cameras.static_camera_list[self.cameras.head_camera_id]
        K = np.asarray(cam.get_intrinsic_matrix(), np.float64)       # OpenCV intrinsics (3x3)
        E = np.asarray(cam.get_extrinsic_matrix(), np.float64)       # world -> OpenCV camera (3x4)
        w, h, m, r = cam.width, cam.height, self.VIEW_MARGIN_PX, self.OBJ_VIEW_HALF
        # 8 corners of the conservative object box: table surface (0.741) up to OBJ_VIEW_HEIGHT
        P = np.array([[x + dx, y + dy, z, 1.0] for dx in (-r, r) for dy in (-r, r)
                      for z in (0.741, 0.741 + self.OBJ_VIEW_HEIGHT)])
        c = P @ E.T                                                   # camera coordinates, z forward
        if np.any(c[:, 2] <= 0.05):                                   # behind / at the camera: not visible
            return False
        uv = (c @ K.T)[:, :2] / c[:, 2:3]                             # pinhole projection to pixels
        return bool(np.all(uv[:, 0] >= m) and np.all(uv[:, 0] <= w - m)
                    and np.all(uv[:, 1] >= m) and np.all(uv[:, 1] <= h - m))

    def draw_obj_in_head_view(self, sides, ylim):
        """Rejection sampling: uniform side, x in that side's range, y in ylim, until head_view_ok."""
        for _ in range(self.VIEW_TRIES):
            xlim = sides[np.random.randint(0, len(sides))]
            x, y = np.random.uniform(*xlim), np.random.uniform(*ylim)
            if self.head_view_ok(x, y):
                return float(x), float(y)
        raise RuntimeError(f"no object position inside the head view after {self.VIEW_TRIES} draws "
                           f"(sides {sides}, y {ylim})")

    def box_body_world(self):
        """World AABB corners (min, max) of the box body (root is fixed and z-up, so translation only)."""
        p = self.cardbox.get_pose().p
        return p + BOX_BODY_MIN * self.box_scale, p + BOX_BODY_MAX * self.box_scale

    def box_floor_center(self):
        """World [x, y, z] of the box's inner floor centre (bottom + 1 cm floor allowance)."""
        lo, hi = self.box_body_world()
        return [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.01]

    def play_once(self):
        cup_pose = self.cup.get_pose().p
        arm_tag = ArmTag("right" if cup_pose[0] > 0 else "left")

        # No gripper pre-close before the grasp (removed 2026-11-04; was close_gripper(pos=0.6) from place_empty_cup)
        self.move(self.grasp_actor(self.cup, arm_tag, **self.grasp_kwargs(arm_tag)))
        # Lift well above the box walls (0.081 m at scale 0.18) before moving over the box
        self.move(self.move_by_displacement(arm_tag, z=self.LIFT, move_axis="world"))

        # Target orientation = the cup's current one, so get_place_pose only translates the cup
        # (see place_cup_plasticbox: a box-frame target tips the cup and no plan is found)
        target_pose = self.box_floor_center() + list(self.cup.get_functional_point(self.BOTTOM_FP)[3:])
        self.move(
            self.place_actor(
                self.cup,
                arm_tag,
                target_pose=target_pose,
                functional_point_id=self.BOTTOM_FP,
                constrain="free",
                pre_dis=0.1,
                dis=0.02,
            ))
        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis="world"))

        self.info["info"] = {
            "{A}": self.obj_name,
            "{B}": "037_box/base0",
            "{a}": str(arm_tag),
        }
        self.info["box_scale"] = self.box_scale   # saved per episode in scene_info.json
        return self.info

    def check_success(self):
        cup_bottom = np.array(self.cup.get_functional_point(self.BOTTOM_FP, "pose").p)
        lo, hi = self.box_body_world()
        inside_xy = bool(np.all(cup_bottom[:2] > lo[:2] + 0.03) and np.all(cup_bottom[:2] < hi[:2] - 0.03))
        on_floor = abs(cup_bottom[2] - lo[2]) < 0.03
        cup_up = self.cup.get_pose().to_transformation_matrix()[:3, :3] @ np.array([0.0, 1.0, 0.0])   # model +y = up
        upright = cup_up[2] > 0.9
        return bool(inside_xy and on_floor and upright and self.is_left_gripper_open()
                    and self.is_right_gripper_open())
