#!/usr/bin/env python3
"""Build the RoboTwin 2.0 embodiment ``fr3-duo`` from the prismatic_fr3_duo URDF; optionally register it.

Writes <robotwin_root>/assets/embodiments/fr3-duo/:
  fr3_duo.urdf (slider fixed, no mimic tags, relative meshes, left/right_camera links), fr3_duo.srdf,
  config.yml, curobo_{left,right}_tmp.yml (+ resolved curobo_{left,right}.yml), collision_fr3_{left,right}.yml,
  meshes/ (only the referenced franka_description meshes), build_report.json
--register also edits RoboTwin's env_cfg/task_config: _embodiment_config.yml (+fr3-duo), _camera_config.yml
(+wrist camera type) and writes demo_clean_fr3duo.yml (demo_clean with embodiment [fr3-duo]) and
demo_smoke_fr3duo.yml (the same with episode_num 1).

No SAPIEN/cuRobo needed; nothing is simulated. Run in any env with numpy/scipy/pyyaml (e.g. entryvla):
  python scripts/robotwin/build_fr3_duo_embodiment.py --robotwin-root ext/RoboTwin --register
  python scripts/robotwin/build_fr3_duo_embodiment.py --robotwin-root ext/RoboTwin --dry-run
"""

import argparse
import json
import os
import shutil
import sys
import zipfile

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.sim.dual_rlbench.layout import ARMS, DuoFrankaLayout, WristCameraSpec  # noqa: E402
from entry_vla.sim.robotwin import fr3_duo as F  # noqa: E402

PANDA_SPHERES_IN_ZIP = "embodiments/franka-panda/collision_franka.yml"


def load_panda_spheres(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return yaml.safe_load(z.read(PANDA_SPHERES_IN_ZIP))
    with open(path) as f:
        return yaml.safe_load(f)


def dump(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None, width=120)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(REPO, "configs/robotwin/fr3_duo.yaml"))
    p.add_argument("--robotwin-root", required=True, help="RoboTwin checkout (contains envs/, env_cfg/)")
    p.add_argument("--register", action="store_true", help="add fr3-duo to RoboTwin's task configs")
    p.add_argument("--no-meshes", action="store_true", help="skip copying meshes (structure-only build)")
    p.add_argument("--save-path", default="./data",
                   help="save_path of demo_robodojo_fr3duo.yml (RoboTwin appends <config>/<task>/<embodiment>)")
    p.add_argument("--dry-run", action="store_true", help="validate and print a summary; write nothing")
    for k in ("urdf", "srdf", "mesh_root", "panda_collision_spheres"):
        p.add_argument("--" + k.replace("_", "-"), help=f"override config '{k}' (input path)")
    a = p.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for k in ("urdf", "srdf", "mesh_root", "panda_collision_spheres"):
        if getattr(a, k) is not None:
            cfg[k] = os.path.abspath(os.path.expanduser(getattr(a, k)))
    rt = os.path.abspath(os.path.expanduser(a.robotwin_root))
    if not os.path.isdir(os.path.join(rt, "envs", "robot")):
        sys.exit(f"{rt} does not look like a RoboTwin checkout (no envs/robot)")
    name = cfg.get("name", F.EMBODIMENT_NAME)
    out = os.path.join(rt, "assets", "embodiments", name)

    src_urdf = F.expand(cfg["urdf"], REPO)
    layout = DuoFrankaLayout.from_urdf(src_urdf, rail_xyz=(0.0, 0.0, 0.0), slider=float(cfg.get("slider", 0.0)))
    with open(F.expand(cfg["wrist_camera_from"], REPO)) as f:
        wc = (yaml.safe_load(f) or {}).get("wrist_camera")
    spec = WristCameraSpec(**wc) if wc else None
    urdf_text, meshes = F.build_urdf(src_urdf, layout, spec, float(cfg.get("slider", 0.0)))
    q_home = F.home_q(layout, cfg["home_tcp_root"])
    emb = F.embodiment_config(cfg, q_home)
    spheres_tmp = {arm: f"${{ASSETS_PATH}}/assets/embodiments/{name}/collision_fr3_{arm}.yml" for arm in ARMS}
    urdf_tmp = f"${{ASSETS_PATH}}/assets/embodiments/{name}/fr3_duo.urdf"
    curobo = {arm: F.curobo_config(arm, q_home[arm], spheres_tmp[arm], urdf_tmp) for arm in ARMS}
    F.check_names(urdf_text, emb, curobo)
    links, _ = F.urdf_link_joint_names(urdf_text)
    cam_type = F.camera_type_entry(spec) if spec is not None else None
    report = {"embodiment": name, "out": out, "source_urdf": src_urdf, "source_urdf_sha256": layout.urdf_sha256,
              "robotwin_commit": "ea8b21121ebb3cd201ff5b3fe361944ac94eda3f (code read for field semantics)",
              "home_q": q_home, "robot_pose_xyz_wxyz": cfg["robot_pose"], "meshes": len(meshes),
              "wrist_camera_type": {cfg["wrist_camera_type"]: cam_type},
              "T_tcp_camera_sapien": {arm: F.T_tcp_camera_sapien(layout, arm, spec).tolist() for arm in ARMS}
              if spec is not None else None}
    if a.dry_run:
        print(json.dumps({k: v for k, v in report.items() if k != "T_tcp_camera_sapien"}, indent=1))
        return

    mesh_root = F.expand(cfg["mesh_root"], REPO)
    if not a.no_meshes:
        missing = [m for m in meshes if not os.path.isfile(os.path.join(mesh_root, m))]
        if missing:
            sys.exit(f"meshes missing under {mesh_root}: {missing[:5]}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "fr3_duo.urdf"), "w") as f:
        f.write('<?xml version="1.0" ?>\n' + urdf_text + "\n")
    with open(os.path.join(out, "fr3_duo.srdf"), "w") as f:
        f.write('<?xml version="1.0" ?>\n' + F.clean_srdf(F.expand(cfg["srdf"], REPO), links) + "\n")
    dump(os.path.join(out, "config.yml"), emb)
    panda = load_panda_spheres(F.expand(cfg["panda_collision_spheres"], REPO))
    assets_root = rt
    for arm in ARMS:
        dump(os.path.join(out, f"collision_fr3_{arm}.yml"), F.collision_spheres(panda, arm))
        tmp = os.path.join(out, f"curobo_{arm}_tmp.yml")
        dump(tmp, curobo[arm])
        with open(tmp) as f:   # what RoboTwin's update_embodiment_config_path.py produces
            resolved = F.substitute_assets_path(f.read(), assets_root)
        with open(os.path.join(out, f"curobo_{arm}.yml"), "w") as f:
            f.write(resolved)
    if not a.no_meshes:
        for m in meshes:
            dst = os.path.join(out, F.MESH_DIR, m)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(mesh_root, m), dst)
    with open(os.path.join(out, "build_report.json"), "w") as f:
        json.dump(report, f, indent=1)

    if a.register:
        tc = os.path.join(rt, "env_cfg", "task_config")
        reg_path = os.path.join(tc, "_embodiment_config.yml")
        with open(reg_path) as f:
            reg = yaml.safe_load(f) or {}
        reg[name] = {"file_path": f"./assets/embodiments/{name}/"}
        dump(reg_path, reg)
        if cam_type is not None:
            cam_path = os.path.join(tc, "_camera_config.yml")
            with open(cam_path) as f:
                cams = yaml.safe_load(f) or {}
            cams[cfg["wrist_camera_type"]] = cam_type
            dump(cam_path, cams)
        with open(os.path.join(tc, "demo_clean.yml")) as f:
            demo = yaml.safe_load(f)
        demo["embodiment"] = [name]
        if cam_type is not None:
            demo.setdefault("camera", {})["wrist_camera_type"] = cfg["wrist_camera_type"]
        dump(os.path.join(tc, "demo_clean_fr3duo.yml"), demo)
        smoke = dict(demo, episode_num=1)   # bounded first collection run
        dump(os.path.join(tc, "demo_smoke_fr3duo.yml"), smoke)
        # RoboDojo-task collection: 20 demos, object poses/models random per seed, table + background fixed
        fixed = {"random_background": False, "cluttered_table": False, "clean_background_rate": 1,
                 "random_head_camera_dis": 0, "random_table_height": 0, "random_light": False,
                 "crazy_random_light_rate": 0}
        robodojo = dict(demo, episode_num=20, domain_randomization=fixed, save_path=a.save_path)
        dump(os.path.join(tc, "demo_robodojo_fr3duo.yml"), robodojo)
        dump(os.path.join(tc, "demo_single_fr3duo.yml"), dict(robodojo, episode_num=1))   # 1 demo per task
        print(f"registered {name} in {tc} (+ demo_clean_fr3duo.yml, demo_smoke_fr3duo.yml, demo_robodojo_fr3duo.yml, "
              f"demo_single_fr3duo.yml)")
    print(f"wrote {out}: {len(meshes)} meshes, home_q {np.round(q_home['left'], 3).tolist()} / "
          f"{np.round(q_home['right'], 3).tolist()}")


if __name__ == "__main__":
    main()
