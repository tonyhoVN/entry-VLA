#!/usr/bin/env python3
"""Replay one LIBERO demonstration (stored flattened MuJoCo states) and record the physical signals the skill-library
Stage 2 reads (same layout as scripts/robotwin/replay_object_states.py, read by
scripts/phase_split/event_phase_split.py signals_from_states), plus higher-resolution camera renders.

LIBERO has one Panda; it is recorded as arm 'right' (states.json "arms": ["right"]). Run in the LIBERO env.
No physics is stepped: every frame is set from the recorded state (set_state_from_flattened + forward), so contacts
and poses are exactly those of the demonstration.

Output in --out:
  states.npz   sim_time_s (T,), tcp_pose/right, link_pose/<link>, actor_pose/<actor> (T, 7: xyz + quat wxyz, world),
               finger_qpos/right (T, 2: opening of each finger, m), gripper_cmd/right (T,: 1 = open, 0 = closed, from
               the recorded action), geometry/<name> (N, 3 points in the body frame), K/<cam> (3, 3),
               T_WC/<cam> (T, 4, 4, OpenCV camera frame)
  states.json  backend 'libero', arms, actors, actor_info, gripper_links, contacts per frame
               [body0, body1, n_points, sum |normal force| * dt (N s), min distance (m)], instruction, source
  agentview.mp4, eye_in_hand.mp4   renders (--size px, image rows top-down)

  python scripts/libero/replay_libero_states.py --hdf5 data/raw/libero/replay/libero_10/<task>_demo.hdf5 \\
      --demo demo_0 --out data/entry_process/libero_states/libero_10/<task>/demo_0 [--size 512] [--max-frames 10]
"""

import argparse
import json
import os
import time

import numpy as np

CAMS = {"agentview": "agentview", "eye_in_hand": "robot0_eye_in_hand"}
QUAT_ORDER = "wxyz"


def mat_to_quat_wxyz(R):
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def pose7(p, R):
    return np.concatenate([np.asarray(p, float), mat_to_quat_wxyz(R)])


def quat_wxyz_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def geom_points(model, g, n_prim=6):
    """Points on geom g in its BODY frame: mesh vertices, or a grid on a primitive's bounding box."""
    import mujoco
    gt = int(model.geom_type[g])
    if gt == mujoco.mjtGeom.mjGEOM_MESH:
        m = int(model.geom_dataid[g])
        a, n = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
        P = np.asarray(model.mesh_vert[a:a + n], float)
        if len(P) > 400:
            P = P[np.linspace(0, len(P) - 1, 400).astype(int)]
    else:
        s = np.asarray(model.geom_size[g], float)
        if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
            h = np.array([s[0]] * 3)
        elif gt in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            h = np.array([s[0], s[0], s[1] + (s[0] if gt == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
        elif gt == mujoco.mjtGeom.mjGEOM_BOX:
            h = s[:3]
        else:  # plane / hfield: not an object surface
            return np.zeros((0, 3))
        u = np.linspace(-1, 1, n_prim)
        G = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
        G = G[(np.abs(G) == 1).any(1)]  # surface of the box
        P = G * h
    R = quat_wxyz_to_mat(model.geom_quat[g])
    return P @ R.T + model.geom_pos[g]


def fix_model_xml(xml, assets_dir):
    """Point the mesh / texture files of a stored demo model XML (paths of the collecting machine) to this install:
    '.../assets/<rest>' -> <LIBERO assets>/<rest>, '.../robosuite/<rest>' -> <installed robosuite>/<rest>."""
    import xml.etree.ElementTree as ET
    import robosuite
    rs_dir = os.path.dirname(robosuite.__file__)
    root = ET.fromstring(xml)
    for el in root.iter():
        p = el.get("file")
        if el.tag not in ("mesh", "texture") or not p:
            continue
        parts = p.split("/")
        if "robosuite" in parts:
            i = max(k for k, v in enumerate(parts) if v == "robosuite")
            el.set("file", os.path.join(rs_dir, *parts[i + 1:]))
        elif "assets" in parts:
            i = max(k for k, v in enumerate(parts) if v == "assets")
            el.set("file", os.path.normpath(os.path.join(assets_dir, *parts[i + 1:])))
    return ET.tostring(root, encoding="unicode")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--demo", default="demo_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512, help="render size (px) of both cameras")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all (checks: <= 10)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--model", choices=("auto", "xml", "bddl"), default="auto",
                    help="scene model: the demo's stored model_file (xml) or the env built from the bddl file; auto = "
                         "bddl for re-generated files (data attr replay_source: OpenVLA regenerate_libero_dataset.py "
                         "builds the env from the bddl and only copies model_file from the official file), else xml")
    a = ap.parse_args()

    import h5py
    import mujoco
    from libero.libero import get_libero_path
    from libero.libero.envs import TASK_MAPPING

    t0 = time.time()
    f = h5py.File(a.hdf5, "r")
    D = f["data"]
    env_args = json.loads(D.attrs["env_args"])
    problem = json.loads(D.attrs["problem_info"])
    kw = dict(env_args["env_kwargs"])
    bddl = D.attrs["bddl_file_name"]
    if not os.path.exists(bddl):  # paths stored relative to the LIBERO repo of the collecting machine
        bddl = os.path.join(get_libero_path("bddl_files"), bddl.split("bddl_files/")[-1])
    kw.update(bddl_file_name=bddl, has_renderer=False, has_offscreen_renderer=True, ignore_done=True,
              use_camera_obs=False, camera_depths=False, camera_heights=a.size, camera_widths=a.size)
    env = TASK_MAPPING[problem["problem_name"]](**kw)
    env.reset()
    ep = D[a.demo]
    states = ep["states"][()]
    actions = ep["actions"][()]
    xml = ep.attrs.get("model_file")
    use_xml = a.model == "xml" or (a.model == "auto" and "replay_source" not in D.attrs)
    if xml is not None and use_xml:
        env.reset_from_xml_string(fix_model_xml(xml, get_libero_path("assets")))
    env.sim.reset()
    sim = env.sim
    m, d = sim.model._model, sim.data._data  # raw mujoco structs (robosuite MjSim wrappers)
    T = len(states) if not a.max_frames else min(a.max_frames, len(states))
    dt = 1.0 / float(kw.get("control_freq", 20))
    name = lambda kind, i: mujoco.mj_id2name(m, kind, i) or f"{kind}_{i}"  # noqa: E731
    bname = lambda i: name(mujoco.mjtObj.mjOBJ_BODY, i)  # noqa: E731

    # ---- body -> actor: objects / fixtures (moving parts with their own hinge / slide joint are '<obj>/<body>'),
    # gripper links, the table, everything else 'arena' (ignored)
    parent = m.body_parentid
    owner = {}
    objs = {**getattr(env, "fixtures_dict", {}), **getattr(env, "objects_dict", {})}
    for oname, obj in objs.items():
        rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj.root_body)
        if rid >= 0:
            owner[rid] = oname
    jointed = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,
                                                                                mujoco.mjtJoint.mjJNT_SLIDE)}
    actor_of = {}
    for b in range(1, m.nbody):
        n = bname(b)
        if n.startswith("robot0_") or n.startswith("gripper0_") or n.startswith("mount0_"):
            continue
        c, link = b, None
        while c > 0 and c not in owner:
            if c in jointed and link is None:
                link = c
            c = int(parent[c])
        if c > 0:
            actor_of[b] = owner[c] if link is None else f"{owner[c]}/{bname(link)}"
        else:
            actor_of[b] = "table" if "table" in n.lower() else "arena"
    finger = {"gripper0_leftfinger": "leftfinger", "gripper0_finger_joint1_tip": "leftfinger",
              "gripper0_rightfinger": "rightfinger", "gripper0_finger_joint2_tip": "rightfinger"}
    link_of = {}
    for b in range(1, m.nbody):
        n = bname(b)
        if n in finger:
            link_of[b] = finger[n]
        elif n.startswith("gripper0_") or n == "robot0_right_hand":
            link_of[b] = "hand"
    links = ["hand", "leftfinger", "rightfinger"]
    link_root = {"hand": "robot0_right_hand", "leftfinger": "gripper0_leftfinger", "rightfinger": "gripper0_rightfinger"}
    link_root_id = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, v) for k, v in link_root.items()}
    actors = sorted(set(actor_of.values()))
    actor_root = {}
    for b, nme in sorted(actor_of.items()):  # first (outermost) body of each actor is its frame
        actor_root.setdefault(nme, b)
    label = {b: actor_of.get(b) or link_of.get(b) for b in range(m.nbody)}

    sim.set_state_from_flattened(states[0])
    sim.forward()

    def body_T(b):
        Tm = np.eye(4)
        Tm[:3, :3], Tm[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        return Tm

    def points_in(owner_map, key, root):  # geometry of every geom whose body belongs to `key`, in root's frame
        Tr_inv = np.linalg.inv(body_T(root))
        P = []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if owner_map.get(b) != key:
                continue
            p = geom_points(m, g)
            if len(p):
                Tb = Tr_inv @ body_T(b)
                P.append(p @ Tb[:3, :3].T + Tb[:3, 3])
        return np.concatenate(P).astype(np.float32) if P else np.zeros((0, 3), np.float32)
    geometry = {k: points_in(actor_of, k, actor_root[k]) for k in actors}
    geometry.update({k: points_in(link_of, k, link_root_id[k]) for k in links})

    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    fj = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ("gripper0_finger_joint1",
                                                                       "gripper0_finger_joint2")]
    cam_ids = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, v) for k, v in CAMS.items()}
    K = {}
    for k, c in cam_ids.items():
        fy = 0.5 * a.size / np.tan(np.radians(m.cam_fovy[c]) / 2)
        K[k] = np.array([[fy, 0, a.size / 2], [0, fy, a.size / 2], [0, 0, 1]])
    flip = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (OpenGL: -z forward, y up) -> OpenCV (z forward, y down)

    rec = {"tcp_pose/right": [], "finger_qpos/right": [], **{f"link_pose/{k}": [] for k in links},
           **{f"actor_pose/{k}": [] for k in actors}, **{f"T_WC/{k}": [] for k in CAMS}}
    contacts, frames = [], {k: [] for k in CAMS}
    force = np.zeros(6)
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        rec["tcp_pose/right"].append(pose7(d.site_xpos[site], d.site_xmat[site].reshape(3, 3)))
        rec["finger_qpos/right"].append([abs(float(d.qpos[m.jnt_qposadr[j]])) for j in fj])
        for k in links:
            b = link_root_id[k]
            rec[f"link_pose/{k}"].append(pose7(d.xpos[b], d.xmat[b].reshape(3, 3)))
        for k in actors:
            b = actor_root[k]
            rec[f"actor_pose/{k}"].append(pose7(d.xpos[b], d.xmat[b].reshape(3, 3)))
        for k, c in cam_ids.items():
            Tc = np.eye(4)
            Tc[:3, :3], Tc[:3, 3] = d.cam_xmat[c].reshape(3, 3) @ flip, d.cam_xpos[c]
            rec[f"T_WC/{k}"].append(Tc)
        pairs = {}
        for i in range(d.ncon):
            con = d.contact[i]
            n0, n1 = label.get(int(m.geom_bodyid[con.geom1])), label.get(int(m.geom_bodyid[con.geom2]))
            if n0 is None or n1 is None or n0 == n1:
                continue
            mujoco.mj_contactForce(m, d, i, force)
            key = tuple(sorted((n0, n1)))
            p = pairs.setdefault(key, [0, 0.0, np.inf])
            p[0] += 1
            p[1] += abs(float(force[0])) * dt
            p[2] = min(p[2], float(con.dist))
        contacts.append([[k[0], k[1], v[0], v[1], v[2]] for k, v in pairs.items()])
        if not a.no_video:
            for k, v in CAMS.items():
                frames[k].append(np.ascontiguousarray(sim.render(camera_name=v, width=a.size, height=a.size)[::-1]))

    os.makedirs(a.out, exist_ok=True)
    arr = {k: np.asarray(v, np.float32) for k, v in rec.items()}
    arr["sim_time_s"] = np.arange(T) * dt
    cmd = np.asarray(actions[:T, -1], float)  # LIBERO: -1 open, +1 close
    cmd = np.concatenate([cmd, np.full(T - len(cmd), cmd[-1] if len(cmd) else -1.0)])  # actions may be 1 shorter
    arr["gripper_cmd/right"] = np.clip((1 - cmd) / 2, 0, 1).astype(np.float32)
    arr.update({f"geometry/{k}": v for k, v in geometry.items()})
    arr.update({f"K/{k}": v for k, v in K.items()})
    np.savez_compressed(os.path.join(a.out, "states.npz"), **arr)
    info = {k: {"entity_name": getattr(objs.get(k.split("/")[0]), "category_name", None) or k.split("/")[0],
                "task_attribute": k.replace("/", " "), "base_color": None} for k in actors}
    meta = {"backend": "libero", "arms": ["right"], "source": os.path.abspath(a.hdf5), "demo": a.demo,
            "scene_model": "model_file" if (xml is not None and use_xml) else "bddl",
            "instruction": problem.get("language_instruction"), "problem_name": problem["problem_name"],
            "bddl_file": bddl, "num_frames": T, "timestep_s": dt, "quat_order": QUAT_ORDER, "actors": actors,
            "actor_info": info, "gripper_links": {"right": links}, "cameras": CAMS, "render_size": a.size,
            "contacts_note": "[body0, body1, n_points, sum |normal force| * dt (N s), min distance (m)]",
            "success": bool(env._check_success()), "wall_time_s": round(time.time() - t0, 1), "contacts": contacts}
    with open(os.path.join(a.out, "states.json"), "w") as fh:
        json.dump(meta, fh)
    if not a.no_video:
        import cv2  # the LIBERO env has OpenCV, not imageio; mp4v is re-encoded by make_libero_arm_video.py
        for k, fr in frames.items():
            vw = cv2.VideoWriter(os.path.join(a.out, f"{k}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / dt,
                                 (fr[0].shape[1], fr[0].shape[0]))
            for im in fr:
                vw.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            vw.release()
    env.close()
    print(json.dumps({"out": a.out, "frames": T, "actors": actors, "success": meta["success"],
                      "wall_time_s": meta["wall_time_s"]}))


if __name__ == "__main__":
    main()
