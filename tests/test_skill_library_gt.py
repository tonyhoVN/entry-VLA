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
    opening = {"left": np.clip(2 - t, 0, 1), "right": np.ones(50)}
    cmd = {"left": (t < 0.9).astype(float), "right": None}
    lib = {"arm_timelines": {"left": [{"skill": "S1", "phase": "travel", "executor": "motion_planner",
                                       "start_frame": 0, "end_frame": 19},
                                      {"skill": "S1", "phase": "grasp", "executor": "vla", "start_frame": 20,
                                       "end_frame": 49}]},
           "skills": [{"id": "S1", "skill": "pick_up", "claims": {"left": {"start_frame": 0, "end_frame": 40}}}]}
    out = tmp_path / "f.png"
    pw.plot(est, est, opening, cmd, [("simulator contacts", lib), ("estimated contacts", None)], "synthetic", str(out))
    assert pw.stage1_claims(lib, "left") == [("S1", "pick_up", 0, 40)] and pw.stage1_claims(lib, "right") == []
    assert out.stat().st_size > 1000


def test_gt_runner_wrist_branch_dry_run():
    import subprocess
    r = subprocess.run(["bash", "-n", os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split",
                                                   "run_skill_library_gt.sh")], capture_output=True)
    assert r.returncode == 0, r.stderr
