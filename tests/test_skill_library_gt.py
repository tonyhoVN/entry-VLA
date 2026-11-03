import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "robotwin"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import make_multiview_video as mv  # noqa: E402
import skill_refine as sr  # noqa: E402


def test_mask_section_picks_soft_embodiment_from_path():
    soft = "data/raw/robotwin/demo_robodojo_fr3duo_soft/hanging_mug/fr3_duo_soft/data/episode_0000000.hdf5"
    rigid = "data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/data/episode_0000000.hdf5"
    assert mv.mask_section(soft) == "robotwin_fr3duo_soft"
    assert mv.mask_section(rigid) == "robotwin"
    assert mv.mask_section(soft, "robotwin") == "robotwin"


def test_soft_config_section_exists():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "arm_masks.yaml")))
    s = cfg["robotwin_fr3duo_soft"]
    assert "fr3-duo-soft" in s["urdf"] and "fr3-duo-soft" in s["embodiment_config"]


def test_task_title_names_soft_namespace():
    t = sr.task_title("data/entry_process/fr3duo_soft/skill_library_s2gt/handover_block/episode_0000003/qwen38_skill_v1")
    assert t.startswith("handover_block  (episode_0000003)") and "simulator contacts" in t and "fr3-duo-soft" in t
    assert "soft" not in sr.task_title("data/entry_process/skill_library_s2gt/a/episode_0000000/x")


def test_plot_wrist_contact_writes_png(tmp_path):
    import numpy as np
    import plot_wrist_contact as pw
    t = np.linspace(0, 2, 50)
    est = {"left": (t > 1).astype(int), "right": np.zeros(50, int)}
    gt = {"left": (t > 1.1).astype(int), "right": np.zeros(50, int)}
    gap = np.where(t < 1.5, np.clip(0.2 - 0.2 * t, 0, None), np.nan)
    sig = {"left": {"gap": gap, "opening": np.clip(2 - t, 0, 1) * 0.08, "max_opening": 0.08,
                    "cmd": (t < 0.9).astype(float), "grasp": t > 1.2},
           "right": {"gap": np.full(50, np.nan), "opening": np.full(50, 0.08), "max_opening": 0.08, "cmd": None,
                     "grasp": np.zeros(50, bool)}}
    lib = {"arm_timelines": {"left": [{"skill": "S1", "phase": "travel", "executor": "motion_planner",
                                       "start_frame": 0, "end_frame": 19},
                                      {"skill": "S1", "phase": "grasp", "executor": "vla", "start_frame": 20,
                                       "end_frame": 49}]},
           "skills": [{"id": "S1", "skill": "pick_up", "arm": "left", "object": "cup", "entry": {"frame": 20}}]}
    out = tmp_path / "f.png"
    pw.plot(sig, est, gt, [("simulator", lib), ("estimate", None)], {"d_near": 0.003, "d_far": 0.015},
            "synthetic", str(out), t=t)
    assert pw.skill_spans(lib, "left") == [("S1", "S1 pick_up: cup", 0, 49)] and pw.skill_spans(lib, "right") == []
    assert pw.entries(lib, "left") == [20] and pw.entries(lib, "right") == []
    assert out.stat().st_size > 1000


def test_gt_runner_wrist_branch_dry_run():
    import subprocess
    r = subprocess.run(["bash", "-n", os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split",
                                                   "run_skill_library_gt.sh")], capture_output=True)
    assert r.returncode == 0, r.stderr


def _fake_dataset(root, dataset, task, eps):
    raw = root / "data" / "raw" / "robotwin" / dataset / task / "fr3_duo_soft"
    for sub in ("data", "instruction"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    for i in eps:
        for p in (raw / "data" / f"episode_{i:07d}.hdf5", raw / "instruction" / f"episode_{i:07d}.json"):
            p.write_text("{}")
            os.utime(p, (0, 0))  # old file: not "still being written"
    return raw


def test_gt_runner_dataset_and_task_filter_dry_run(tmp_path):
    import subprocess
    script = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split",
                                          "run_skill_library_gt.sh"))
    _fake_dataset(tmp_path, "demo_custom_fr3duo_soft", "place_mug_cardbox", [0, 1])
    _fake_dataset(tmp_path, "demo_custom_fr3duo_soft", "place_cup_cardbox", [0])
    env = {**os.environ, "DRY": "1", "WRIST": "1", "DATASET": "demo_custom_fr3duo_soft", "TASKS": "place_mug_cardbox",
           "EPS": "0 1 2", "PY": "/bin/true"}
    r = subprocess.run(["bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "2 episodes to do: data/raw/robotwin/demo_custom_fr3duo_soft (config demo_robodojo_fr3duo_soft)" in r.stdout
    assert "place_cup_cardbox" not in r.stdout
    assert "compare -> logs/phase_split/wrist_contact_compare_fr3duo_soft_place_mug_cardbox" in r.stdout
    env.pop("TASKS")  # all tasks of the dataset, comparison name unchanged
    r = subprocess.run(["bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "3 episodes to do" in r.stdout and "compare -> logs/phase_split/wrist_contact_compare_fr3duo_soft\n" in r.stdout


def test_compare_select_libs_task_filter(tmp_path):
    import compare_contact_estimate as cce
    for t in ("place_mug_cardbox", "hanging_mug"):
        d = tmp_path / t / "episode_0000000" / "tagx"
        d.mkdir(parents=True)
        (d / "skill_library.json").write_text("{}")
    assert len(cce.select_libs(str(tmp_path), "tagx")) == 2
    got = cce.select_libs(str(tmp_path), "tagx", ["place_mug_cardbox"])
    assert len(got) == 1 and "place_mug_cardbox" in got[0]


def test_replay_save_path_dry_run(tmp_path):
    import subprocess
    (tmp_path / "rt" / "scripts").mkdir(parents=True)
    (tmp_path / "rt" / "scripts" / "collect_data.py").write_text("")
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "robotwin", "replay_object_states.py")
    r = subprocess.run([sys.executable, script, "--robotwin-root", str(tmp_path / "rt"), "--task", "t", "--config", "c",
                        "--episode", "0", "--out", str(tmp_path / "o"), "--save-path", str(tmp_path / "raw"),
                        "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert str(tmp_path / "raw") in r.stdout
