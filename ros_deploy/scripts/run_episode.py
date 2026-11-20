#!/usr/bin/env python3
"""One place_mug_cardbox episode without the notebook: the notebook's stages in order, every outcome recorded.

connect -> observe -> frame0 -> for S1 then S2: predict_entry -> plan_entry -> prepare_entry -> run_skill
(entry motion + config execution.vla_calls policy queries) -> end_vla -> lift. The episode stops at the first planning
failure, safety stop or exception (recorded as its failure category); it does not retry. At the end, both arms hold,
the scene settles for --final-settle-s and the grippers' openings are measured. Writes <out>/episode.json next to
the session's stage records. Success is judged afterwards from the simulator's object pose (run_batch.py).

Needs the simulator, `ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py` and the SmolVLA server
(through the ssh tunnel), in a shell with ros_deploy/env/ros_env.sh sourced:
  python3 ros_deploy/scripts/run_episode.py --out runs/ros_deploy/batch_x/seed_000/session --seed 0
  python3 ros_deploy/scripts/run_episode.py --dry-run     # config only
"""

import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))     # ros_deploy/scripts
PKG = os.path.dirname(HERE)                           # ros_deploy: rosdeploy/, config/
sys.path[:0] = [PKG, os.path.join(PKG, "..", "src")]

from rosdeploy.session import DeploySession, _jsonable, load_config  # noqa: E402


def save_entry_plot(s, sid: str, pl: dict, out: str):
    """The notebook's plot_entry figure -> <out>/entry_<sid>.png (the planned candidate red, rank 0 if none planned).
    A plotting error is recorded instead of stopping the episode."""
    try:
        import matplotlib
        matplotlib.use("Agg")                              # headless: no display needed
        import matplotlib.pyplot as plt
        rank = s.plan_cand["rank"] if pl.get("planned") and getattr(s, "plan_cand", None) else 0
        fig = s.plot_entry(chosen_rank=rank)
        path = os.path.join(out, f"entry_{sid}.png")
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        return path
    except Exception as ex:                               # noqa: BLE001
        return f"plot failed: {type(ex).__name__}: {ex}"


def run(a) -> dict:
    ep = {"scene_seed": a.seed, "config": a.config, "stages": [], "failure": None, "error": None,
          "t_wall_start": time.time()}
    s = DeploySession(a.config, a.out)
    out_json = os.path.join(a.out, "episode.json")

    def stage(name, fn, *args, **kw):
        # every stage: wall time, node (sim) time at its end, and a short summary go into episode.json
        t0, tn0 = time.time(), (s.io.now() if s.io else None)
        r = fn(*args, **kw)
        ep["stages"].append({"stage": name, "wall_s": round(time.time() - t0, 2), "node_t_start": tn0,
                             "node_t_end": s.io.now() if s.io else None})
        json.dump(_jsonable(ep), open(out_json, "w"), indent=1)
        return r

    try:
        stage("connect", s.connect)
        # start of the deployment, in ROS time (sim /clock under Isaac) and wall-clock time
        ep["ros_t_start"], ep["wall_t_start_connected"] = s.io.now(), time.time()
        stage("observe", s.observe)
        stage("frame0", s.frame0)
        for idx in range(len(s.cfg["skills"])):
            sid = s.cfg["skills"][idx]["id"]
            ent = stage(f"entry_{sid}", s.predict_entry, idx)
            ep[f"arm_{sid}"] = ent["arm"]
            pl = stage(f"plan_{sid}", s.plan_entry)
            ep[f"plan_tried_{sid}"] = len(pl["tried"])
            ep[f"entry_plot_{sid}"] = save_entry_plot(s, sid, pl, a.out)
            if not pl["planned"]:
                ep["failure"] = f"plan_{sid}"              # no candidate planned (all rejected; in plan_<sid>.json)
                break
            stage(f"prepare_{sid}", s.prepare_entry)
            r = stage(f"run_{sid}", s.run_skill)
            ep[f"run_{sid}"] = {k: r.get(k) for k in ("entry_err_at_first_query_m", "starved_s_total", "n_calls")}
            stage(f"end_vla_{sid}", s.end_vla)
            if r.get("safety_stop"):
                ep["failure"] = f"safety_{sid}"
                ep["safety_stop"] = r["safety_stop"]
                break
            lf = stage(f"lift_{sid}", s.lift)
            ep[f"lift_{sid}"] = {"planned": lf.get("planned"), "safety_stop": lf.get("safety_stop")}
            ep[f"opening_after_{sid}_m"] = s.io.opening(s.arm)
    except BaseException as ex:                           # recorded; the batch goes on with the next seed
        ep["failure"] = ep["failure"] or "exception"
        ep["error"] = f"{type(ex).__name__}: {ex}"
        ep["traceback"] = traceback.format_exc()
    finally:
        try:
            if s.io is not None:
                if s.worker is not None:
                    s.stop()                               # empty queue, both arms hold their measured pose
                s.io.sleep(a.final_settle_s)               # the mug comes to rest before the final pose is read
                ep["final_node_t"] = s.io.now()
                ep["ros_t_end"] = ep["final_node_t"]       # ROS time at the end of the deployment (after settling)
                if ep.get("ros_t_start") is not None:
                    ep["ros_duration_s"] = round(ep["ros_t_end"] - ep["ros_t_start"], 3)
                ep["final_openings_m"] = {k: s.io.opening(k) for k in ("left", "right")}
        except BaseException as ex:
            ep["final_error"] = repr(ex)
        ep["wall_s"] = round(time.time() - ep["t_wall_start"], 1)
        # end of the deployment: wall-clock timestamp (local ISO), wall and ROS durations, and their ratio
        ep["wall_t_end"] = time.time()
        ep["wall_t_end_iso"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ep["wall_t_end"]))
        if ep.get("wall_t_start_connected") is not None:
            ep["wall_duration_s"] = round(ep["wall_t_end"] - ep["wall_t_start_connected"], 1)
            if ep.get("ros_duration_s"):
                ep["real_time_factor"] = round(ep["ros_duration_s"] / ep["wall_duration_s"], 3)
        json.dump(_jsonable(ep), open(out_json, "w"), indent=1)
        s.close()
    return ep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(PKG, "config", "isaac_place_mug_cardbox.yaml"))
    ap.add_argument("--out", default=None, help="session folder (default <out_root>/<timestamp>)")
    ap.add_argument("--seed", type=int, default=0, help="scene seed of the running simulator (recorded only)")
    ap.add_argument("--final-settle-s", type=float, default=2.0, help="hold before the final measurement (<= 10)")
    ap.add_argument("--dry-run", action="store_true", help="validate the config only")
    a = ap.parse_args()
    if not 0 <= a.final_settle_s <= 10:
        raise SystemExit("--final-settle-s in [0, 10]")
    cfg = load_config(a.config)
    if a.dry_run:
        print(json.dumps({"skills": [k["id"] for k in cfg["skills"]], "vla_calls": cfg["execution"]["vla_calls"],
                          "entry_mode": cfg["entry"]["mode"]}, indent=1))
        return 0
    ep = run(a)
    print(json.dumps({k: ep.get(k) for k in ("scene_seed", "failure", "error", "final_openings_m",
                                         "ros_t_start", "ros_t_end", "ros_duration_s",
                                         "wall_t_end_iso", "wall_duration_s", "real_time_factor", "wall_s")}), flush=True)
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
    # skip interpreter teardown: Humble's moveit_py segfaults when its MoveItCpp object is destroyed
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)
