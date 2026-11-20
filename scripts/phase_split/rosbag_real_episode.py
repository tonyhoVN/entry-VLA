#!/usr/bin/env python3
"""One real dual-Franka teleoperation rosbag -> inputs of the skill decomposition (skill_segment.py / skill_refine.py).

Run with ROS 2 Humble sourced (rosbag2_py, rclpy; system python3):
  source /opt/ros/humble/setup.bash
  python3 scripts/phase_split/rosbag_real_episode.py \\
      --bag data/raw/real_dual_arm/rosbag2_2026_11_17-15_26_37 \\
      --out data/entry_process/real_dual_arm/rosbag2_2026_11_17-15_26_37 --arm-masks

Outputs in --out (frame i of every file = EGO colour frame i):
  views/arm_<arm>.mp4 (+ .json)   EGO | that arm's WRIST camera, camera context in the sidecar (Stage 1 / 3 input)
  views/wrist_<arm>.mp4, views/ego.mp4
  signals/signals.npz + .json     generic Stage 2 signal cache (event_phase_split.signals_from_cache):
                                  tcp/<arm> = FK of the duo URDF (W = rail_link), aperture/<arm>, gripper_cmd/<arm>,
                                  contact/<arm>/unknown/<arm> = tactile sensor (1 contact, 0 none),
                                  distance/<arm>/unknown/<arm> = wrist-depth gap ahead of the fingers (NaN = unseen)
  episode.npz + episode.json      aligned proprioception, tactile, calibration (K, T_WC per frame), provenance and
                                  what is measured vs assumed (an arm without joint topics: ready pose)
Data are left in the bag; wrist depth is reduced to the gap signal (not stored as images).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(REPO, "src"), HERE, os.path.join(REPO, "scripts", "robotwin")]
from entry_vla.data import rosbag_real as rr  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(REPO, "configs", "real_dual_arm.yaml")
EVENT_CONFIG = os.path.join(REPO, "configs", "event_segment.yaml")
MASK_CONFIG = os.path.join(REPO, "configs", "arm_masks.yaml")


def topic_list(cfg):
    """Every topic named in the config (flattened)."""
    out = []
    for k, v in cfg["topics"].items():
        if k == "ego_depth":   # only rosbag_real_frames.py needs it (frame-0 cloud); not loaded here
            continue
        out += list(v.values()) if isinstance(v, dict) else [v]
    return out


def secs(msgs):
    return np.array([t for t, _ in msgs], float) * 1e-9


def caption(img, text):
    import cv2
    cv2.rectangle(img, (0, 0), (9 * len(text) + 10, 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def resize_h(img, h):
    import cv2
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, help="rosbag2 folder (metadata.yaml + .db3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--arm-masks", action="store_true", help="tint each arm in the videos (configs/arm_masks.yaml "
                                                            "real_fr3duo_soft; needs the franka_description meshes)")
    ap.add_argument("--max-frames", type=int, default=None, help="only the first N EGO frames (quick checks)")
    ap.add_argument("--dry-run", action="store_true", help="validate the config and list topics; no bag read")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    ecfg = load_config(EVENT_CONFIG, [])
    if a.dry_run:
        print(json.dumps({"bag": a.bag, "out": a.out, "topics": topic_list(cfg), "robot": cfg["robot"]}, indent=1))
        return
    import cv2
    from entry_vla.perception.video_segment import _ClipWriter, shutil_which_ffmpeg
    from make_multiview_video import arm_context
    from wrist_contact_signals import roi_gap

    # 1) read every configured topic (missing topics are simply absent from the dict)
    bag, types = rr.read_bag(a.bag, topic_list(cfg))
    tp, rc = cfg["topics"], cfg["robot"]
    ego = bag[tp["ego_rgb"]]
    if a.max_frames:
        ego = ego[:a.max_frames]
    t = secs(ego)                                # time base (s, bag receive time)
    T = len(t)
    t0 = t[0]
    avail = {}                                   # what each arm's signals come from (measured / assumed)

    # 2) proprioception per arm on the EGO time base
    q, fingers, aperture, cmd, tactile, dropped = {}, {}, {}, {}, {}, {}
    for arm in rr.ARMS:
        names = [rc["joint_names"].format(arm=arm, k=k) for k in range(1, 8)]
        js = bag.get(tp["joints"][arm], [])
        if js:
            qs = np.stack([rr.reorder(m.name, m.position, names) for _, m in js])
            q[arm] = rr.interp_rows(secs(js), qs, t)
            avail[f"joints/{arm}"] = f"measured ({tp['joints'][arm]}, linear interpolation)"
        else:  # no topic for this arm: it stayed in its ready pose
            q[arm] = np.tile(np.asarray(rc["ready_q"], float), (T, 1))
            avail[f"joints/{arm}"] = "assumed: SRDF ready pose (no joint-state topic in the bag)"
        gr = bag.get(tp["gripper"][arm], [])
        fnames = [n.format(arm=arm) for n in rc["finger_joints"]]
        if gr:
            fq = np.stack([rr.reorder(m.name, m.position, fnames) for _, m in gr])
            fingers[arm] = rr.zoh(secs(gr), fq, t, default=fq[0, 0])
            aperture[arm] = np.clip(fingers[arm].sum(1) / rc["finger_max_opening_m"], 0, 1)
            avail[f"aperture/{arm}"] = f"measured ({tp['gripper'][arm]}, zero-order hold)"
        else:
            fingers[arm] = np.full((T, len(fnames)), rc["ready_aperture"] * rc["finger_max_opening_m"] / len(fnames))
            aperture[arm] = np.full(T, float(rc["ready_aperture"]))
            avail[f"aperture/{arm}"] = "assumed: open (no gripper topic in the bag)"
        gc = bag.get(tp["gripper_cmd"][arm], [])
        if gc:
            cmd[arm] = np.clip(rr.zoh(secs(gc), [m.data for _, m in gc], t, default=gc[0][1].data), 0, 1)
            avail[f"gripper_cmd/{arm}"] = f"recorded ({tp['gripper_cmd'][arm]})"
        tc = bag.get(tp["tactile"][arm], [])
        if tc:
            ts = secs(tc)
            flag, dropped[arm] = rr.debounce(ts, np.array([m.data for _, m in tc]), cfg["contact"]["tactile_min_s"])
            tactile[arm] = rr.zoh(ts, flag.astype(float), t, default=0.0)
            avail[f"contact/{arm}"] = f"measured tactile ({tp['tactile'][arm]}), runs < {cfg['contact']['tactile_min_s']} s dropped"
        else:
            tactile[arm] = np.full(T, np.nan)
            avail[f"contact/{arm}"] = "unavailable (NaN)"

    # 3) forward kinematics (W = rail_link of the duo URDF): TCP, flange (link8), right link0 (ego mount)
    kin = rr.DuoKinematics(os.path.join(REPO, rc["urdf"]), arm_joint=rc["arm_joint"], finger_joints=rc["finger_joints"],
                           slider=("base_slider_joint", float(rc["slider_m"])))
    links = [kin.fk({arm: q[arm][i] for arm in rr.ARMS}, {arm: fingers[arm][i] for arm in rr.ARMS}) for i in range(T)]
    tcp = {arm: np.stack([L[rc["tcp_link"].format(arm=arm)] for L in links]) for arm in rr.ARMS}

    # 4) camera calibration: static TF from the bag; K from camera_info (first message)
    st = rr.static_transforms(bag.get(tp["tf_static"], []))
    fr = cfg["frames"]
    K = {"ego": np.array(bag[tp["ego_info"]][0][1].k, float).reshape(3, 3)}
    T_WC = {"ego": np.stack([L[fr["ego_parent"]] @ st[(fr["ego_parent"], fr["ego_frame"])] for L in links])}
    for arm in rr.ARMS:
        par = fr["wrist_parent"].format(arm=arm)
        K[arm] = np.array(bag[tp["wrist_info"][arm]][0][1].k, float).reshape(3, 3)
        T_WC[arm] = np.stack([L[par] @ st[(par, fr["wrist_frame"][arm])] for L in links])

    # 5) gap ahead of the fingers from wrist depth (uint16 mm, aligned to colour), as in wrist_contact_signals.py
    rcfg = {**ecfg["wrist_depth"], **cfg["wrist_depth"]}
    gap, calib = {}, {}
    for arm in rr.ARMS:
        L0 = links[0]
        T_tcp0 = L0[rc["tcp_link"].format(arm=arm)]
        T_EC = np.linalg.inv(tcp[arm][0]) @ T_WC[arm][0]          # camera -> TCP (rigid, from the static TF)
        inv0 = np.linalg.inv(T_tcp0)
        at = {n: (inv0 @ L0[f"{arm}_fr3_{n}"][:, 3])[:3] for n in ("hand", "leftfinger", "rightfinger")}
        approach = -at["hand"] / np.linalg.norm(at["hand"])        # hand -> TCP
        closing = at["leftfinger"] - at["rightfinger"]
        closing -= (closing @ approach) * approach
        closing /= np.linalg.norm(closing)
        side = np.cross(approach, closing)
        side *= np.sign(side @ T_EC[:3, 3])                       # towards the camera
        axes = np.stack([approach, closing, side])
        calib[arm] = {"T_EC": np.round(T_EC, 5).tolist(), "axes_in_tcp": np.round(axes, 5).tolist()}
        dm = bag.get(tp["wrist_depth"][arm], [])
        if not dm:
            gap[arm] = np.full(T, np.nan)
            avail[f"distance/{arm}"] = "unavailable (no wrist depth)"
            continue
        k = rr.nearest_index(secs(dm), t)
        D = np.stack([rr.image_array(dm[i][1]) for i in k])
        if D.dtype != np.uint16:                                   # 32FC1 metres -> mm (roi_gap expects mm)
            D = np.nan_to_num(D * 1000.0).astype(np.uint16)
        gap[arm] = roi_gap(D, K[arm], T_EC, axes, fingers[arm].sum(1), rcfg)
        avail[f"distance/{arm}"] = f"wrist depth ROI gap ({tp['wrist_depth'][arm]}, nearest frame)"
        del D

    # 6) Stage 2 signal cache: one anonymous object per arm (as wrist_contact_signals.py)
    sig = {"t": t - t0}
    for arm in rr.ARMS:
        sig[f"tcp/{arm}"] = tcp[arm]
        sig[f"aperture/{arm}"] = aperture[arm]
        if arm in cmd:
            sig[f"gripper_cmd/{arm}"] = cmd[arm]
        for obj_arm in rr.ARMS:
            o = f"unknown/{obj_arm}"
            sig[f"distance/{arm}/{o}"] = gap[arm] if obj_arm == arm else np.full(T, np.nan)
            sig[f"contact/{arm}/{o}"] = tactile[arm] if obj_arm == arm else np.full(T, np.nan)
    for obj_arm in rr.ARMS:
        sig[f"object_pos/unknown/{obj_arm}"] = np.full((T, 3), np.nan)
    os.makedirs(os.path.join(a.out, "signals"), exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "signals", "signals.npz"), **sig)
    dt = float(np.median(np.diff(t)))
    smeta = {"format": "entry_vla.stage2_signals/1", "source": "real_rosbag_tactile", "bag": os.path.abspath(a.bag),
             "frames": T, "dt_s": dt, "time": "bag receive time of the EGO colour frames (s from the first)",
             "objects": [f"unknown/{x}" for x in rr.ARMS], "object_names": {f"unknown/{x}": "object" for x in rr.ARMS},
             "closed_empty_aperture": None,  # soft pads close fully on the object: closure width says nothing
             "availability": avail, "tactile_dropped_runs": dropped, "wrist_depth": rcfg, "calibration": calib,
             "note": "real robot: tactile contact + FK TCP (duo URDF, W = rail_link) + measured gripper width + wrist "
                     "depth gap; no object poses or identities"}
    with open(os.path.join(a.out, "signals", "signals.json"), "w") as f:
        json.dump(smeta, f, indent=1)

    # 7) episode file: aligned fields + calibration + provenance
    ep = {"t": t - t0, "t_bag_ns": np.array([x for x, _ in ego], np.int64), "K/ego": K["ego"], "T_WC/ego": T_WC["ego"]}
    for arm in rr.ARMS:
        ep.update({f"q/{arm}": q[arm], f"fingers/{arm}": fingers[arm], f"tcp/{arm}": tcp[arm],
                   f"aperture/{arm}": aperture[arm], f"tactile/{arm}": tactile[arm], f"gap/{arm}": gap[arm],
                   f"K/wrist_{arm}": K[arm], f"T_WC/wrist_{arm}": T_WC[arm]})
        if arm in cmd:
            ep[f"gripper_cmd/{arm}"] = cmd[arm]
    np.savez_compressed(os.path.join(a.out, "episode.npz"), **ep)

    # 8) videos: EGO | WRIST per arm (optionally tinted), wrist alone, ego alone; frame i == EGO frame i
    tint = None
    if a.arm_masks:
        import yaml
        from entry_vla.perception.arm_masks import ArmTint, scale_K
        mcfg = yaml.safe_load(open(MASK_CONFIG))
        sec = mcfg["real_fr3duo_soft"]
        sec["package_dirs"] = [os.path.expanduser(p) for p in sec.get("package_dirs", [])]
        tint = ArmTint(mcfg, "real_fr3duo_soft", np.eye(4), REPO)
        names = mcfg["color_names"]
    vdir = os.path.join(a.out, "views")
    os.makedirs(vdir, exist_ok=True)
    ff, fps, h = shutil_which_ffmpeg(), 1.0 / dt, cfg["video"]["height"]
    wr_idx = {arm: rr.nearest_index(secs(bag[tp["wrist_rgb"][arm]]), t) for arm in rr.ARMS if bag.get(tp["wrist_rgb"][arm])}

    def panel(img, Kc, T, cam_links, name):
        img = resize_h(img, h)
        if tint is not None:  # K rescaled to the panel size; masks from the URDF links of this frame
            Ks = scale_K(Kc, img.shape[1] / Kfull[name][0], img.shape[0] / Kfull[name][1])
            img, _ = tint.apply(img, cam_links, Ks, T)
        return caption(np.ascontiguousarray(img), name.upper() if name == "ego" else "WRIST")

    Kfull = {"ego": (ego[0][1].width, ego[0][1].height)}
    for arm in wr_idx:
        m0 = bag[tp["wrist_rgb"][arm]][0][1]
        Kfull[f"wrist_{arm}"] = (m0.width, m0.height)
    # where each arm's TCP is in the EGO image (column fraction, frame 0): tells the VLM which arm is which
    cols = {}
    for arm in rr.ARMS:
        p = np.linalg.inv(T_WC["ego"][0]) @ np.r_[tcp[arm][0][:3, 3], 1.0]
        cols[arm] = float((K["ego"] @ p[:3])[0] / p[2] / Kfull["ego"][0]) if p[2] > 0 else None
    writers = {}
    for i in range(T):
        L = {k: v for k, v in links[i].items()} if tint is not None else None
        eimg = panel(rr.image_array(ego[i][1]), K["ego"], T_WC["ego"][i], L, "ego")
        frames = {"ego": eimg}
        for arm, k in wr_idx.items():
            w = panel(rr.image_array(bag[tp["wrist_rgb"][arm]][k[i]][1]), K[arm], T_WC[arm][i], L, f"wrist_{arm}")
            frames[f"wrist_{arm}"] = w
            frames[f"arm_{arm}"] = np.concatenate([eimg, w], 1)
        for name, img in frames.items():
            if name not in writers:
                writers[name] = _ClipWriter(os.path.join(vdir, f"{name}.mp4"), fps, (img.shape[1], img.shape[0]), ff, "h264")
            writers[name].write(np.ascontiguousarray(img))
    for w in writers.values():
        w.close()
    for arm in wr_idx:
        other = "left" if arm == "right" else "right"
        side = None
        if cols.get(arm) is not None and cols.get(other) is not None and abs(cols[arm] - cols[other]) > 0.03:
            side = ("the arm you annotate is to the " + ("left" if cols[arm] < cols[other] else "right")
                    + " of the other arm")
        for kind, wrist_only in (("arm", False), ("wrist", True)):
            path = os.path.join(vdir, f"{kind}_{arm}.mp4")
            meta = {"video": os.path.abspath(path), "bag": os.path.abspath(a.bag), "frames": T, "fps": fps, "arm": arm,
                    "views": [f"wrist_{arm}"] if wrist_only else ["ego", f"wrist_{arm}"],
                    "frame_map": "video frame i == EGO colour frame i == signal frame i",
                    "ego_tcp_column_fraction": cols,
                    "arm_masks": tint.describe() if tint else None,
                    "camera_context": arm_context(None if wrist_only else side, wrist_only, cfg["video"]["fixed_name"],
                                                  tint=(names[arm], names[other]) if tint else None)}
            with open(os.path.splitext(path)[0] + ".json", "w") as f:
                json.dump(meta, f, indent=1)

    # 9) provenance + a short summary on stdout
    emeta = {"format": "entry_vla.real_episode/1", "bag": os.path.abspath(a.bag), "frames": T, "fps": fps,
             "duration_s": float(t[-1] - t0), "world_frame": "rail_link of " + rc["urdf"] + " (slider fixed)",
             "quaternion_order_in_bag": "xyzw (ROS)", "tcp_link": rc["tcp_link"], "availability": avail,
             "topics_present": sorted(bag), "topics_missing": sorted(set(topic_list(cfg)) - set(bag)),
             "calibration": {"ego": {"parent": fr["ego_parent"], "T_parent_cam": st[(fr["ego_parent"], fr["ego_frame"])].round(6).tolist()},
                             **{arm: calib[arm] for arm in rr.ARMS}},
             "split": None, "instruction": None, "provenance": "teleoperation (gello), real robot"}
    with open(os.path.join(a.out, "episode.json"), "w") as f:
        json.dump(emeta, f, indent=1)
    runs = {arm: [(round(float(t[s] - t0), 2), round(float(t[e] - t0), 2)) for s, e in rr.true_runs(tactile[arm] > 0.5)]
            for arm in rr.ARMS}
    print(json.dumps({"out": a.out, "frames": T, "fps": round(fps, 2), "tactile_runs_s": runs,
                      "tactile_dropped": dropped, "ego_tcp_columns": cols,
                      "tcp_travel_m": {arm: round(float(np.ptp(tcp[arm][:, :3, 3], 0).max()), 3) for arm in rr.ARMS},
                      "gap_m_min": {arm: (None if np.isnan(gap[arm]).all() else round(float(np.nanmin(gap[arm])), 3))
                                    for arm in rr.ARMS}}, indent=1))


if __name__ == "__main__":
    main()
