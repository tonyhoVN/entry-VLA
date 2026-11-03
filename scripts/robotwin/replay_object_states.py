#!/usr/bin/env python3
"""Replay one collected RoboTwin episode and record the simulator state its demo HDF5 does not store.

The episode is re-created exactly as RoboTwin's own collection phase does it (scripts/collect_data.py: same config,
seed from seed.txt, stored joint paths from _traj_data, need_plan=False), but nothing is rendered or saved by
RoboTwin. ``_take_picture`` is replaced on the env instance, so the recorder fires exactly where RoboTwin saved a
frame: replay frame i == pkl frame i == mp4 frame i == HDF5 frame i (the HDF5 drops the last frame).

Recorded per frame (states.npz + states.json in --out; diagnostics/oracle data, never predictor input):
  sim_step / sim_time_s           physics steps since setup (timestep from the scene)
  arm_pose/<arm>                  env.get_arm_pose(arm), the pose RoboTwin writes as ee_poses (xyz + quat wxyz, world)
  tcp_pose/<arm>                  robot.get_<arm>_tcp_pose() (gripper centre, xyz + quat wxyz, world)
  gripper_cmd/<arm>               normalised gripper drive target in [0, 1] (1 = open), as in the HDF5
  finger_qpos/<arm>               measured finger joint positions (m), the opening actually reached
  link_pose/<name>, actor_pose/<name>   world poses (xyz + quat wxyz) of gripper links and of every actor, incl. the
                                  links of non-robot articulated objects ('<object>/<link>': pot, lid, door, lever)
  contacts                         per frame: [body0, body1, n_points, sum |impulse| (N s), min separation (m)]
  --wrist-depth: depth/<arm> (T, H/s, W/s) uint16 mm of each wrist camera (0 = no surface), K/<arm> (scaled to the
                                  stored size), T_WC/<arm> (T, 4, 4) camera -> world, OpenCV axes (x right, y down, z fwd)
Geometry (once): surface points sampled on the collision shapes of each gripper link and actor, in that body's frame.

  python scripts/robotwin/replay_object_states.py --robotwin-root ext/RoboTwin --task hanging_mug \\
      --config demo_robodojo_fr3duo --episode 0 \\
      --out data/entry_process/robotwin_states/hanging_mug/episode_0000000
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time

import numpy as np

QUAT_ORDER = "wxyz"


def pose7(p):
    """sapien.Pose or list -> [x, y, z, qw, qx, qy, qz]"""
    if hasattr(p, "p"):
        return [*map(float, p.p), *map(float, p.q)]
    return [float(v) for v in p]


def _mat(pose):
    return np.asarray(pose.to_transformation_matrix(), float)


def _sample_triangles(V, F, spacing, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.ceil(area / spacing ** 2)).astype(int)
    idx = np.repeat(np.arange(len(F)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
    return np.concatenate([V, pts])


def shape_points(shape, spacing, rng):
    """Surface points of one PhysX collision shape in its body frame (None for planes / unknown shapes)."""
    if hasattr(shape, "get_vertices"):
        V = np.asarray(shape.get_vertices(), float) * np.asarray(getattr(shape, "get_scale", lambda: [1, 1, 1])(), float)
        F = np.asarray(shape.get_triangles(), int).reshape(-1, 3) if hasattr(shape, "get_triangles") else None
        P = _sample_triangles(V, F, spacing, rng) if F is not None and len(F) else V
    elif hasattr(shape, "get_half_size"):
        h = np.asarray(shape.get_half_size(), float)
        g = [np.linspace(-v, v, max(2, int(np.ceil(2 * v / spacing)) + 1)) for v in h]
        X, Y, Z = np.meshgrid(*g, indexing="ij")
        P = np.stack([X, Y, Z], -1).reshape(-1, 3)
        P = P[np.any(np.isclose(np.abs(P), h, atol=1e-9), axis=1)]  # faces only
    elif hasattr(shape, "get_radius"):
        r = float(shape.get_radius())
        hl = float(shape.get_half_length()) if hasattr(shape, "get_half_length") else 0.0
        n = max(16, int(4 * np.pi * r * r / spacing ** 2))
        k = np.arange(n) + 0.5
        phi, th = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
        S = r * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
        P = S if hl == 0 else np.concatenate([S + [hl, 0, 0], S - [hl, 0, 0]])  # PhysX capsule axis = x
    else:
        return None
    T = _mat(shape.get_local_pose())
    return P @ T[:3, :3].T + T[:3, 3]


def body_points(component, spacing, rng):
    pts = [shape_points(s, spacing, rng) for s in component.get_collision_shapes()]
    pts = [p for p in pts if p is not None and len(p)]
    return np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 3), np.float32)


class Recorder:
    def __init__(self, env, gripper_link_re, spacing, skip_geometry=r"^(ground|wall)$", depth_stride=0):
        import sapien
        self.env, self.spacing, self.rng = env, spacing, np.random.default_rng(0)
        self.steps, self.frames = 0, []
        self.depth_stride, self.depth, self.K = depth_stride, {"left": [], "right": []}, {}
        robot = env.robot
        ents = {id(robot.left_entity): robot.left_entity, id(robot.right_entity): robot.right_entity}
        self.links = {l.get_name(): l for e in ents.values() for l in e.get_links()
                      if re.match(gripper_link_re, l.get_name())}
        if not self.links:
            raise RuntimeError(f"no robot link matches {gripper_link_re!r}")
        self.finger_joints = {}
        for arm, ent in (("left", robot.left_entity), ("right", robot.right_entity)):
            names = [j.get_name() for j in ent.get_active_joints()]
            self.finger_joints[arm] = (ent, [i for i, n in enumerate(names) if n.startswith(f"{arm}_") and "finger" in n],
                                       [n for n in names if n.startswith(f"{arm}_") and "finger" in n])
        self.actors = [a for a in env.scene.get_all_actors() if a.get_name()]
        self.robot_names = set(l.get_name() for e in ents.values() for l in e.get_links())
        # links of non-robot articulated objects (pot, laptop lid, microwave door, switch lever) are recorded like
        # actors: id '<object>/<link>', pose, contacts, geometry
        self.art_links = [(art, l) for art in env.scene.get_all_articulations()
                          if not any(l.get_name() in self.robot_names for l in art.get_links()) for l in art.get_links()]
        self.uid, self.actor_info = self._unique_names(env)
        self.geometry = {n: body_points(l, spacing, self.rng) for n, l in self.links.items()}
        for a in self.actors:
            if re.match(skip_geometry, a.get_name()):
                continue
            comp = a.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
            if comp is not None:
                self.geometry[self.uid[a.per_scene_id]] = body_points(comp, spacing, self.rng)
        for _, l in self.art_links:
            self.geometry[self.uid[l.entity.per_scene_id]] = body_points(l, spacing, self.rng)
        self.dt = float(env.scene.get_timestep())
        scene, rec = env.scene, self
        step = scene.step

        def counted_step(*a, **k):
            rec.steps += 1
            return step(*a, **k)
        try:
            scene.step = counted_step
        except (AttributeError, TypeError) as e:
            raise RuntimeError("cannot wrap scene.step to count physics steps") from e

    def _unique_names(self, env):
        """Actor ids that stay unique when entity names repeat (three 'box', two '041_shoe'): the task attribute that
        holds the actor (block1, left_shoe, ...), else the entity name, with '#k' for remaining duplicates. Also the
        render base colour when the actor has one (diagnostic metadata for matching object descriptions)."""
        attr = {}
        for k, v in vars(env).items():
            ent = getattr(v, "actor", None)
            if ent is not None and hasattr(ent, "per_scene_id") and not k.startswith("_"):
                attr.setdefault(ent.per_scene_id, k)
        uid, info, seen = {}, {}, {}
        for a in self.actors:
            name = attr.get(a.per_scene_id) or a.get_name()
            if name in seen:
                seen[name] += 1
                name = f"{name}#{seen[name]}"
            else:
                seen[name] = 0
            uid[a.per_scene_id] = name
            color = None
            try:
                import sapien
                rb = a.find_component_by_type(sapien.render.RenderBodyComponent)
                color = [round(float(c), 3) for c in rb.render_shapes[0].material.base_color]
            except Exception:
                pass
            info[name] = {"entity_name": a.get_name(), "task_attribute": attr.get(a.per_scene_id), "base_color": color}
        art_attr = {}
        for k, v in vars(env).items():
            art = getattr(v, "articulation", None)
            if art is not None and not k.startswith("_"):
                art_attr.setdefault(art.get_name(), k)
        for art, l in self.art_links:
            name = f"{art_attr.get(art.get_name()) or art.get_name()}/{l.get_name()}"
            if name in seen:
                seen[name] += 1
                name = f"{name}#{seen[name]}"
            else:
                seen[name] = 0
            uid[l.entity.per_scene_id] = name
            info[name] = {"entity_name": l.get_name(), "task_attribute": art_attr.get(art.get_name()),
                          "articulation": art.get_name(), "base_color": None}
        return uid, info

    def capture(self):
        env, robot = self.env, self.env.robot
        f = {"sim_step": self.steps, "arm_pose": {}, "tcp_pose": {}, "gripper_cmd": {}, "finger_qpos": {}}
        for arm in ("left", "right"):
            f["arm_pose"][arm] = pose7(env.get_arm_pose(arm))
            f["tcp_pose"][arm] = pose7(getattr(robot, f"get_{arm}_tcp_pose")())
            f["gripper_cmd"][arm] = float(getattr(robot, f"get_{arm}_gripper_val")())
            ent, idx, _ = self.finger_joints[arm]
            f["finger_qpos"][arm] = [float(v) for v in np.asarray(ent.get_qpos())[idx]]
        f["link_pose"] = {n: pose7(l.get_pose()) for n, l in self.links.items()}
        f["actor_pose"] = {self.uid[a.per_scene_id]: pose7(a.get_pose()) for a in self.actors}
        f["actor_pose"].update({self.uid[l.entity.per_scene_id]: pose7(l.get_pose()) for _, l in self.art_links})
        contacts = []
        for c in env.scene.get_contacts():
            n0, n1 = (self.uid.get(b.entity.per_scene_id, b.entity.name) for b in c.bodies)
            if n0 in self.robot_names and n1 in self.robot_names:
                continue
            pts = list(c.points)
            if not pts:
                continue
            contacts.append([n0, n1, len(pts), float(sum(np.linalg.norm(p.impulse) for p in pts)),
                             float(min(p.separation for p in pts))])
        f["contacts"] = contacts
        if self.depth_stride:
            self._wrist_depth(f)
        self.frames.append(f)

    def _wrist_depth(self, f):
        """Render both wrist cameras at the current state (as RoboTwin's get_obs does) and keep their depth."""
        env, s = self.env, self.depth_stride
        env._update_render()  # wrist cameras follow the camera links, renderer synced
        f["T_WC"] = {}
        flip = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL camera axes -> OpenCV
        for arm in ("left", "right"):
            cam = getattr(env.cameras, f"{arm}_camera")
            cam.take_picture()
            z = -np.asarray(cam.get_picture("Position"))[..., 2]
            alpha = np.asarray(cam.get_picture("Color"))[..., 3]
            z = np.where(alpha > 0, z, 0.0)[::s, ::s]
            self.depth[arm].append(np.clip(np.round(z * 1000.0), 0, 65535).astype(np.uint16))
            f["T_WC"][arm] = (np.asarray(cam.get_model_matrix(), float) @ flip).tolist()
            if arm not in self.K:
                K = np.asarray(cam.get_intrinsic_matrix(), float).copy()
                K[:2] /= s
                self.K[arm] = K

    def save(self, out, meta):
        os.makedirs(out, exist_ok=True)
        F = self.frames
        arr = {"sim_step": np.array([f["sim_step"] for f in F]),
               "sim_time_s": np.array([f["sim_step"] for f in F]) * self.dt}
        for key in ("arm_pose", "tcp_pose", "gripper_cmd", "finger_qpos", "link_pose", "actor_pose"):
            for name in F[0][key]:
                arr[f"{key}/{name}"] = np.asarray([f[key][name] for f in F], np.float64)
        for name, p in self.geometry.items():
            arr[f"geometry/{name}"] = p
        np.savez_compressed(os.path.join(out, "states.npz"), **arr)
        if self.depth_stride:  # separate file: large, and only the observation-only (real-world-like) signals use it
            np.savez_compressed(os.path.join(out, "wrist_depth.npz"),
                                **{f"depth/{a}": np.stack(v) for a, v in self.depth.items()},
                                **{f"K/{a}": k for a, k in self.K.items()},
                                **{f"T_WC/{a}": np.asarray([f["T_WC"][a] for f in F]) for a in self.depth},
                                depth_units=np.array("mm, uint16, 0 = no surface"))
        with open(os.path.join(out, "states.json"), "w") as fh:
            json.dump({**meta, "num_frames": len(F), "timestep_s": self.dt, "quat_order": QUAT_ORDER,
                       "gripper_links": sorted(self.links),
                       "actors": [self.uid[a.per_scene_id] for a in self.actors]
                       + [self.uid[l.entity.per_scene_id] for _, l in self.art_links],
                       "actor_info": self.actor_info,
                       "finger_joints": {a: v[2] for a, v in self.finger_joints.items()},
                       "geometry_points": {n: len(p) for n, p in self.geometry.items()},
                       "contacts": [f["contacts"] for f in F]}, fh)


def replay(env, args, a):
    if a.save_path:  # dataset moved after collection (e.g. collect_robodojo_fr3duo.sh DATASET=...)
        args["save_path"] = a.save_path
    with open(os.path.join(args["save_path"], "seed.txt")) as fh:
        seeds = [int(s) for s in fh.read().split()]
    seed = seeds[a.episode]
    instr = os.path.join(args["save_path"], "instruction", f"episode_{a.episode:07d}.json")
    if os.path.exists(instr):
        with open(instr) as fh:
            s2 = json.load(fh).get("seed")
        if s2 is not None and int(s2) != seed:
            raise SystemExit(f"seed.txt gives {seed} but {instr} says {s2}")
    args.update(need_plan=False, render_freq=0, save_data=False)
    env.setup_demo(now_ep_num=a.episode, seed=seed, **args)
    traj = env.load_tran_data(a.episode)
    args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
    env.set_path_lst(args)
    rec = Recorder(env, a.gripper_links, a.point_spacing, a.skip_geometry, a.wrist_depth)
    env._take_picture = rec.capture
    t0 = time.time()
    info = env.play_once()
    success = bool(env.check_success())
    meta = {"task": a.task, "config": a.config, "episode": a.episode, "seed": seed, "success": success,
            "scene_info": info, "save_path": args["save_path"], "wall_time_s": round(time.time() - t0, 2),
            "note": "oracle simulator state from a replay of the stored joint paths; diagnostics only"}
    rec.save(a.out, meta)
    env.close_env()
    print(json.dumps({k: meta[k] for k in ("seed", "success", "wall_time_s")} | {"frames": len(rec.frames)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robotwin-root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", required=True, help="RoboTwin task config name, e.g. demo_robodojo_fr3duo")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gripper-links", default=r"^(left|right)_fr3_(hand|leftfinger|rightfinger)$",
                    help="regex of robot links that form the gripper geometry")
    ap.add_argument("--point-spacing", type=float, default=0.004, help="surface sampling spacing (m)")
    ap.add_argument("--skip-geometry", default=r"^(ground|wall)$", help="regex of actors whose geometry is not sampled")
    ap.add_argument("--wrist-depth", type=int, default=0, metavar="STRIDE",
                    help="also save wrist-camera depth every STRIDE pixels (wrist_depth.npz); 0 = off")
    ap.add_argument("--save-path", default=None,
                    help="episode folder (seed.txt, _traj_data, instruction) if not <config save_path>/<config>/<task>/"
                         "<embodiment>, e.g. data/raw/robotwin/demo_custom_fr3duo_soft/<task>/fr3_duo_soft")
    ap.add_argument("--dry-run", action="store_true", help="check paths only; no simulator")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    a.save_path = os.path.abspath(a.save_path) if a.save_path else None
    root = os.path.abspath(a.robotwin_root)
    cd_path = os.path.join(root, "scripts", "collect_data.py")
    if not os.path.isfile(cd_path):
        raise SystemExit(f"not found: {cd_path}")
    if a.dry_run:
        print(json.dumps({"collect_data": cd_path, "out": a.out, "task": a.task, "episode": a.episode,
                          "save_path": a.save_path}))
        return
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", cd_path)
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: replay(env, args, a)
    cd.main(task_name=a.task, task_config=a.config)


if __name__ == "__main__":
    main()
