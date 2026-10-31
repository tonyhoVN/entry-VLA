#!/usr/bin/env python3
"""Browser GUI to adjust RoboTwin's egocentric (head) camera extrinsics and render it live, for one task scene.

Left panel: the head-camera image rendered by RoboTwin itself (same scene, shader and lights as the demos).
Right panel: x, y, z (m, world) and roll, pitch, yaw (deg), episode (scene = seed.txt[k] of the task config, i.e. the
same objects as demo k), camera type (_camera_config.yml), Reset, Save. Convention (entry_vla.sim.robotwin.camera_pose):
camera frame x = forward, y = left, z = up; R_W_cam = Rz(yaw) Ry(pitch) Rx(roll); pitch > 0 looks down. The panel
shows the matching static_camera_list entry (position / forward / left, paste into configs/robotwin/<emb>.yaml) and
T_WC in OpenCV axes. Save writes both to --out/<task>_ep<k>.yaml plus the PNG. The scene is the initial state after
setup_demo (no motion). Nothing in the dataset or the embodiment is changed.

Run in the robotwin env from the entry-VLA root (server, tmux train_VLA_tony, GPU 1):
  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/head_camera_gui.py --port 8765
then on your machine:  ssh -N -L 8765:localhost:8765 hierlab@10.153.9.189   and open http://localhost:8765
  ... --task place_dual_shoes --task-config demo_robodojo_fr3duo  # other task / embodiment config
  ... --dry-run          # resolve configs, seeds and the current head-camera pose; no simulator
"""

import argparse
import base64
import importlib.util
import io
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from entry_vla.sim.robotwin.camera_pose import (camera_info, camera_info_to_xyz_rpy, opencv_T_WC,  # noqa: E402
                                                sapien_T)

FIELDS = (("x", -1.5, 1.5, 0.005), ("y", -1.5, 1.5, 0.005), ("z", 0.3, 2.5, 0.005),
          ("roll", -180, 180, 0.5), ("pitch", -90, 90, 0.5), ("yaw", -180, 180, 0.5))


def resolve(root, task, task_config, seed_file=None):
    """Task config, head-camera entry, camera types and seeds, read the way collect_data.py does."""
    cfg_dir = os.path.join(root, "env_cfg", "task_config")
    with open(os.path.join(cfg_dir, f"{task_config}.yml")) as f:
        args = yaml.safe_load(f)
    emb = args["embodiment"]
    if len(emb) != 1:
        raise SystemExit(f"only single-embodiment configs are supported, got {emb}")
    with open(os.path.join(cfg_dir, "_embodiment_config.yml")) as f:
        emb_file = yaml.safe_load(f)[emb[0]]["file_path"]
    with open(os.path.join(root, emb_file, "config.yml")) as f:
        emb_cfg = yaml.safe_load(f)
    head = [c for c in emb_cfg["static_camera_list"] if c["name"] == "head_camera"]
    if not head:
        raise SystemExit(f"{emb[0]} has no head_camera in static_camera_list")
    with open(os.path.join(cfg_dir, "_camera_config.yml")) as f:
        cam_types = yaml.safe_load(f)
    seed_file_default = os.path.join(args["save_path"], task_config, task,
                             "".join(c if c.isalnum() or c == "_" else "_" for c in emb[0]).lower(), "seed.txt")
    seed_file = seed_file or seed_file_default
    seeds = [int(s) for s in open(seed_file).read().split()] if os.path.isfile(seed_file) else []
    return {"head": head[0], "head_type": args["camera"]["head_camera_type"], "cam_types": cam_types,
            "seed_file": seed_file, "seeds": seeds, "embodiment": emb[0]}


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Head Camera Extrinsics</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--fg:#222;--mute:#666;--line:#ddd;--acc:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#18181a;--panel:#232326;--fg:#e8e8e8;--mute:#999;--line:#3a3a3e;--acc:#ff8a80}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
main{display:flex;gap:16px;padding:16px;align-items:flex-start;flex-wrap:wrap}
#view{flex:1 1 640px;min-width:320px}
#view img{width:100%;image-rendering:auto;border:1px solid var(--line);background:#000;display:block}
#status{color:var(--mute);margin-top:6px;font-size:12px}
aside{flex:0 0 360px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
h2{font-size:15px;margin:0 0 10px}
.row{display:grid;grid-template-columns:48px 1fr 84px;gap:8px;align-items:center;margin:6px 0}
.row input[type=number]{width:100%;box-sizing:border-box}
label.sel{display:flex;justify-content:space-between;align-items:center;margin:8px 0}
button{margin:10px 6px 0 0;padding:6px 12px}
pre{background:var(--bg);border:1px solid var(--line);padding:8px;font-size:12px;overflow:auto;white-space:pre}
.unit{color:var(--mute);font-size:12px}
</style></head><body><main>
<section id="view"><img id="img" alt="head camera render"><div id="status">loading...</div></section>
<aside><h2>Head camera extrinsics <span class="unit">(world; m, deg)</span></h2>
<div id="rows"></div>
<label class="sel">Episode (scene seed) <select id="ep"></select></label>
<label class="sel">Camera type <select id="type"></select></label>
<button id="reset">Reset</button><button id="save">Save</button>
<p class="unit">Frame: x forward, y left, z up. R = Rz(yaw) Ry(pitch) Rx(roll); pitch &gt; 0 looks down.</p>
<h2>static_camera_list entry</h2><pre id="yaml"></pre>
<h2>T_WC (OpenCV: x right, y down, z forward)</h2><pre id="twc"></pre>
</aside></main>
<script>
const INIT = __INIT__;
const F = INIT.fields, rows = document.getElementById('rows');
const state = Object.assign({}, INIT.pose, {ep: INIT.ep, type: INIT.type});
for (const [k, lo, hi, st] of F) {
  rows.insertAdjacentHTML('beforeend', `<div class="row"><b>${k}</b>
    <input type="range" id="r_${k}" min="${lo}" max="${hi}" step="${st}">
    <input type="number" id="n_${k}" step="${st}"></div>`);
}
const ep = document.getElementById('ep'), type = document.getElementById('type');
INIT.seeds.forEach((s, i) => ep.add(new Option(`${i}  (seed ${s})`, i)));
INIT.types.forEach(t => type.add(new Option(t + (t === INIT.type ? '  (dataset)' : ''), t)));
function show() {
  for (const [k] of F) { document.getElementById('r_'+k).value = state[k]; document.getElementById('n_'+k).value = state[k]; }
  ep.value = state.ep; type.value = state.type;
}
let busy = false, dirty = false;
function query() { return new URLSearchParams(Object.fromEntries(Object.entries(state).map(([k, v]) => [k, String(v)]))); }
async function render() {
  if (busy) { dirty = true; return; }
  busy = true; dirty = false;
  document.getElementById('status').textContent = 'rendering...';
  try {
    const r = await (await fetch('/render?' + query())).json();
    if (r.error) throw new Error(r.error);
    document.getElementById('img').src = 'data:image/png;base64,' + r.png;
    document.getElementById('yaml').textContent = r.yaml;
    document.getElementById('twc').textContent = r.T_WC;
    document.getElementById('status').textContent = `${r.w}x${r.h}, fovy ${r.fovy} deg, ${r.ms} ms`;
  } catch (e) { document.getElementById('status').textContent = 'error: ' + e.message; }
  busy = false;
  if (dirty) render();
}
for (const [k] of F) {
  for (const p of ['r_', 'n_']) document.getElementById(p+k).addEventListener('input', e => {
    const v = parseFloat(e.target.value); if (isNaN(v)) return;
    state[k] = v; show(); render();
  });
}
ep.onchange = () => { state.ep = +ep.value; render(); };
type.onchange = () => { state.type = type.value; render(); };
document.getElementById('reset').onclick = () => { Object.assign(state, INIT.pose); show(); render(); };
document.getElementById('save').onclick = async () => {
  const r = await (await fetch('/save?' + query(), {method: 'POST'})).json();
  document.getElementById('status').textContent = r.error ? 'error: ' + r.error : 'saved ' + r.path;
};
show(); render();
</script></body></html>"""


def serve(env, args, a, info):
    from PIL import Image
    import sapien

    seeds = info["seeds"]
    xyz0, rpy0 = camera_info_to_xyz_rpy(info["head"])
    pose0 = {k: round(float(v), 4) for k, v in zip(("x", "y", "z", "roll", "pitch", "yaw"), [*xyz0, *rpy0])}
    scene = {"ep": None, "cams": {}}

    def load(ep):
        if scene["ep"] == ep:
            return
        if scene["ep"] is not None:
            env.close_env()
        t = time.time()
        env.setup_demo(now_ep_num=ep, seed=seeds[ep], **args)
        scene.update(ep=ep, cams={})
        print(f"episode {ep} (seed {seeds[ep]}) set up in {time.time() - t:.1f} s", flush=True)

    def camera(ctype):
        if ctype not in scene["cams"]:
            if ctype == info["head_type"]:            # RoboTwin's own head camera
                cams = env.cameras
                scene["cams"][ctype] = cams.static_camera_list[cams.head_camera_id]
            else:
                c = info["cam_types"][ctype]
                scene["cams"][ctype] = env.scene.add_camera(name=f"gui_{ctype}", width=c["w"], height=c["h"],
                                                            fovy=np.deg2rad(c["fovy"]), near=0.1, far=100)
        return scene["cams"][ctype]

    def parse(qs):
        q = {k: v[0] for k, v in parse_qs(qs).items()}
        pose = {k: float(q[k]) for k, *_ in FIELDS}
        ep, ctype = int(q["ep"]), q["type"]
        if not 0 <= ep < len(seeds):
            raise ValueError(f"episode {ep} not in seed.txt (0..{len(seeds) - 1})")
        if ctype not in info["cam_types"]:
            raise ValueError(f"unknown camera type {ctype}")
        return pose, ep, ctype

    def render(pose, ep, ctype):
        t = time.time()
        load(ep)
        xyz, rpy = [pose[k] for k in "xyz"], [pose[k] for k in ("roll", "pitch", "yaw")]
        cam = camera(ctype)
        cam.entity.set_pose(sapien.Pose(sapien_T(xyz, rpy)))
        env._update_render()
        cam.take_picture()
        rgb = (cam.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)
        entry = camera_info("head_camera", xyz, rpy)
        T = opencv_T_WC(xyz, rpy)
        c = info["cam_types"][ctype]
        out = {"rgb": rgb, "entry": entry, "T_WC": T, "ms": int(1000 * (time.time() - t)),
               "w": c["w"], "h": c["h"], "fovy": round(float(c["fovy"]), 2)}
        return out

    def png(rgb):
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()

    init = {"fields": FIELDS, "pose": pose0, "ep": a.episode, "seeds": seeds, "type": info["head_type"],
            "types": list(info["cam_types"])}
    page = PAGE.replace("__INIT__", json.dumps(init)).encode()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, ctype="application/json"):
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def handle_req(self, save):
            u = urlparse(self.path)
            if u.path == "/" and not save:
                return self.reply(page, "text/html; charset=utf-8")
            if u.path not in ("/render", "/save"):
                self.send_error(404)
                return
            try:
                r = render(*parse(u.query))
                if not save:
                    return self.reply({"png": base64.b64encode(png(r["rgb"])).decode(), "ms": r["ms"],
                                       "yaml": yaml.safe_dump({"static_camera_list": [r["entry"]]},
                                                              default_flow_style=None, sort_keys=False),
                                       "T_WC": np.array2string(r["T_WC"], precision=4, suppress_small=True),
                                       "w": r["w"], "h": r["h"], "fovy": r["fovy"]})
                pose, ep, ctype = parse(u.query)
                os.makedirs(a.out, exist_ok=True)
                stem = os.path.join(a.out, f"{args['task_name']}_ep{ep}")
                rec = {"task": args["task_name"], "task_config": args["task_config"],
                       "embodiment": info["embodiment"], "episode": ep, "seed": seeds[ep], "camera_type": ctype,
                       "xyz_m": [pose[k] for k in "xyz"], "rpy_deg": [pose[k] for k in ("roll", "pitch", "yaw")],
                       "rpy_convention": "R_W_cam = Rz(yaw) Ry(pitch) Rx(roll); camera x forward, y left, z up",
                       "static_camera_list": [r["entry"]],
                       "T_WC_opencv": np.round(r["T_WC"], 6).tolist()}
                with open(stem + ".yaml", "w") as f:
                    yaml.safe_dump(rec, f, default_flow_style=None, sort_keys=False)
                with open(stem + ".png", "wb") as f:
                    f.write(png(r["rgb"]))
                print("saved", stem + ".yaml", flush=True)
                self.reply({"path": stem + ".yaml"})
            except Exception as e:                       # report to the page; keep serving
                self.reply({"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            self.handle_req(False)

        def do_POST(self):
            self.handle_req(True)

        def log_message(self, *_):
            pass

    load(a.episode)
    # Single-threaded: every render runs on the thread that owns the SAPIEN scene.
    srv = HTTPServer((a.host, a.port), Handler)
    print(f"serving http://{a.host}:{a.port}  (local: ssh -N -L {a.port}:localhost:{a.port} <server>)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        env.close_env(clear_cache=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="place_dual_shoes")
    ap.add_argument("--task-config", default="demo_robodojo_fr3duo_soft", help="RoboTwin env_cfg/task_config name")
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--episode", type=int, default=0, help="initial scene: seed.txt[episode]")
    ap.add_argument("--seed-file", default=None, help="scene seeds (default: the task config's seed.txt)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default="runs/head_camera_gui")
    ap.add_argument("--dry-run", action="store_true", help="resolve configs and seeds only; no simulator")
    a = ap.parse_args()
    root = os.path.abspath(a.robotwin_root)
    a.out = os.path.abspath(a.out)
    info = resolve(root, a.task, a.task_config, a.seed_file and os.path.abspath(a.seed_file))
    if not info["seeds"]:
        raise SystemExit(f"no seeds in {info['seed_file']}: collect the task first")
    if not 0 <= a.episode < len(info["seeds"]):
        ap.error(f"--episode must be in 0..{len(info['seeds']) - 1}")
    if info["head_type"] not in info["cam_types"]:
        raise SystemExit(f"head camera type {info['head_type']} not in _camera_config.yml")
    xyz, rpy = camera_info_to_xyz_rpy(info["head"])
    print(f"{a.task} / {a.task_config} ({info['embodiment']}): {len(info['seeds'])} seeds in {info['seed_file']}")
    print(f"head camera ({info['head_type']}): {info['head']}")
    print(f"  -> xyz {np.round(xyz, 4).tolist()} m, roll/pitch/yaw {np.round(rpy, 3).tolist()} deg")
    if a.dry_run:
        print("dry run: configs and seeds resolved; no simulator")
        return

    os.chdir(root)                                   # RoboTwin resolves assets and configs from its root
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", os.path.join(root, "scripts",
                                                                                        "collect_data.py"))
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: serve(env, args, a, info)
    cd.main(task_name=a.task, task_config=a.task_config)


if __name__ == "__main__":
    main()
