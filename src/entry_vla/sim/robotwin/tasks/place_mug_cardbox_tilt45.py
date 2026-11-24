"""RoboTwin 2.0 task place_mug_cardbox_tilt45: place_mug_cardbox with the mug leaning 45 deg, top away from the box.

Test-scene variant for deployment only (no scripted expert: play_once is not supported). Same layout draw as
place_mug_cardbox (box, mug model, mug position and yaw for a seed), then:
  * the mug is rotated 45 deg about its bottom centre, about the horizontal axis that tips its top away from the box
    (d = the unit x direction from the box centre to the mug);
  * it rests in a static cradle so it cannot fall over or slide: a ramp plate under its side, rising away from the box
    at 45 deg, and a stop plate under its bottom face. Both plates are static boxes (grey), so they are obstacles in
    the scene and appear in the cameras and point clouds like any other object.
Before the tilt the upright mug is turned about its vertical axis until its handle lies along world y (yaw sweep of
the collision AABB, which also gives the body radius and height), so the handle lies beside the ramp, not under it.
LEAN_YAW_DEG (0 here) turns the lean direction, handle and cradle together about the vertical axis through the bottom
centre: d = Rz(+-LEAN_YAW_DEG) (away-from-box x direction), the sign mirrored for mugs left of the box so both sides
lean the same way relative to the robot (positive = towards world +y, away from the robot; -90 = rim towards the
robot). With a turned lean whose direction is mostly along y, the handle (then along x) is turned to point away from
the box. Subclass: place_mug_cardbox_tilt45_rim2robot. After placement the scene settles for SETTLE_STEPS physics steps. tilt_info records
the settled tilt and the AABB gaps between the mug, the cradle and the box. Success check: unchanged (mug upright
inside the box).
Linked into <RoboTwin>/envs/ by scripts/robotwin/setup_robotwin_server.sh tasks.
"""

from .place_mug_cardbox import *
import transforms3d as t3d


class place_mug_cardbox_tilt45(place_mug_cardbox):
    TILT_DEG = 45.0
    CLEARANCE = 0.002            # m, gap between the mug and each cradle plate before settling
    PLATE_T = 0.006              # m, plate half-thickness
    SETTLE_STEPS = 500           # physics steps (4 ms each) after placement
    LEAN_YAW_DEG = 0.0           # lean direction turned from "away from the box" (see the module docstring)
    OBJ_VIEW_HALF = 0.13         # m, head-view check: the 45 deg lean moves the rim ~0.085 m out (0.18 left no room)

    def play_once(self):
        raise NotImplementedError("place_mug_cardbox_tilt45 is a deployment test scene; it has no scripted expert")

    def _aabb(self):
        comp = self.cup.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        lo, hi = comp.compute_global_aabb_tight()
        return np.asarray(lo, np.float64), np.asarray(hi, np.float64)

    def _yaw_about(self, T_WA, B, deg):
        """T_WA turned by ``deg`` about the vertical axis through the bottom centre B."""
        Rz = t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(deg))
        T = np.eye(4)
        T[:3, :3] = Rz @ T_WA[:3, :3]
        T[:3, 3] = B + Rz @ (T_WA[:3, 3] - B)
        return T

    def _set(self, T):
        self.cup.actor.set_pose(sapien.Pose(T[:3, 3], t3d.quaternions.mat2quat(T[:3, :3])))

    def handle_along_y(self, T_WA, B):
        """Upright mug: sweep the yaw in 5 deg steps; where the smaller horizontal AABB extent is smallest the handle
        lies along a world axis and that extent is the body diameter. Returns (pose with the handle along world y,
        body radius, body height, yaw applied in deg)."""
        best = None
        for deg in range(0, 180, 5):
            self._set(self._yaw_about(T_WA, B, deg))
            lo, hi = self._aabb()
            ext = hi - lo
            if best is None or min(ext[0], ext[1]) < best[0]:
                best = (float(min(ext[0], ext[1])), deg, int(np.argmax(ext[:2])), float(ext[2]))
        width, deg, handle_axis, h = best
        deg = deg + (90 if handle_axis == 0 else 0)                                # handle along x -> turn to y
        return self._yaw_about(T_WA, B, deg), 0.5 * width, h, deg

    def load_object(self, xlim):
        obj, name = super().load_object(xlim)
        self.cup = obj
        self.delay(2)
        T0 = obj.get_pose().to_transformation_matrix()
        B = np.array(obj.get_functional_point(self.BOTTOM_FP, "pose").p, np.float64)     # bottom centre, world
        T_WA, r, h, yaw_deg = self.handle_along_y(T0, B)
        box_lo, box_hi = (np.asarray(x, np.float64) for x in self.box_body_world())
        box_c = (box_lo + box_hi) / 2
        side = np.sign(B[0] - box_c[0]) or 1.0
        lean_yaw = side * self.LEAN_YAW_DEG                                         # mirrored: same turn per side
        z = np.array([0.0, 0.0, 1.0])
        Rz = t3d.axangles.axangle2mat(z, np.deg2rad(lean_yaw))
        d = Rz @ np.array([side, 0.0, 0.0])                                         # lean direction (horizontal)
        if lean_yaw:
            T_WA = self._yaw_about(T_WA, B, lean_yaw)                               # handle stays perpendicular to d
            self._set(T_WA)
            lo, hi = self._aabb()                                                   # the handle side sticks out more
            if np.sign((lo[0] + hi[0]) / 2 - B[0]) == -side and abs(d[1]) > 0.5:    # handle points at the box: flip
                T_WA = self._yaw_about(T_WA, B, 180.0)
                yaw_deg += 180
        self._set(T_WA)
        a = np.deg2rad(self.TILT_DEG)
        R_tilt = t3d.axangles.axangle2mat(np.cross(z, d), a)                        # takes +z toward +d
        u = R_tilt @ z                                                              # tilted up axis
        n = np.cos(a) * d - np.sin(a) * z                                           # side normal, down / away
        # the lowest bottom-rim point (B + r n after the tilt) sits CLEARANCE above the table
        table_z = float(B[2])
        Bp = B.copy()
        Bp[2] = table_z + self.CLEARANCE - (r * n)[2]
        T = np.eye(4)
        T[:3, :3] = R_tilt @ T_WA[:3, :3]
        T[:3, 3] = Bp + R_tilt @ (T_WA[:3, 3] - B)
        obj.actor.set_pose(sapien.Pose(T[:3, 3], t3d.quaternions.mat2quat(T[:3, :3])))
        comp = obj.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        comp.set_linear_velocity([0, 0, 0])
        comp.set_angular_velocity([0, 0, 0])

        y = np.cross(u, n)                                                          # plate frames: columns
        grey = (0.55, 0.55, 0.55)
        ramp_len = 0.5 * (h + 0.04)
        ramp_c = Bp + (r + self.CLEARANCE + self.PLATE_T) * n + 0.5 * h * u
        stop_c = Bp - (self.CLEARANCE + self.PLATE_T) * u + 0.5 * r * n
        self.cradle, plate_aabbs = [], []
        for nm, c, R, half in (("tilt_ramp", ramp_c, np.stack([u, y, n], 1), [ramp_len, r + 0.02, self.PLATE_T]),
                               ("tilt_stop", stop_c, np.stack([n, y, u], 1), [r + 0.01, r + 0.02, self.PLATE_T])):
            if np.linalg.det(R) < 0:
                R[:, 1] *= -1
            self.cradle.append(create_box(self.scene, sapien.Pose(c, t3d.quaternions.mat2quat(R)), half_size=half,
                                          color=grey, is_static=True, name=nm))
            ext = np.abs(R) @ np.asarray(half, np.float64)                          # world AABB half-extent of the plate
            plate_aabbs.append((c - ext, c + ext))
        for _ in range(self.SETTLE_STEPS):
            self.scene.step()
        Ts = obj.get_pose().to_transformation_matrix()
        up_now = Ts[:3, :3] @ np.linalg.inv(T_WA[:3, :3]) @ z
        gap = lambda a, b: float(np.max(np.maximum(b[0] - a[1], a[0] - b[1])))      # noqa: E731  > 0: AABBs apart
        mug_aabb = self._aabb()
        self.tilt_info = {"tilt_deg_set": self.TILT_DEG, "handle_yaw_added_deg": yaw_deg, "body_radius_m": round(r, 4), "body_height_m": round(h, 4),
                          "lean_yaw_deg": float(lean_yaw), "lean_dir_world": np.round(d, 4).tolist(),
                          "away_from_box": [side, 0.0, 0.0], "bottom_world_m": np.round(Bp, 4).tolist(),
                          "aabb_gap_mug_box_m": round(gap(mug_aabb, (box_lo, box_hi)), 4),
                          "aabb_gap_cradle_box_m": round(min(gap(p, (box_lo, box_hi)) for p in plate_aabbs), 4),
                          "tilt_deg_after_settle": round(float(np.degrees(np.arccos(np.clip(up_now @ z, -1, 1)))), 2),
                          "mug_xyz_after_settle_m": np.round(Ts[:3, 3], 4).tolist()}
        return obj, name
