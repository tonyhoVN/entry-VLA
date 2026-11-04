#!/usr/bin/env python3
"""Deployment: compose library skills from a user instruction (Stage 0 task graph) and execute them.

  plan      instruction -> task graph (language model; needs the model server, scripts/phase_split/serve_vlm.sh),
            selects the matching library skills and writes task_graph.json + task_graph.mmd (Mermaid FSM).
  run-mock  executes a task graph on the MOCK kinematic backend with an oracle entry pose (12 cm above each bar
            handle), the linear planner, the mock oracle policy and an oracle monitor. Pipeline check only: no policy,
            entry model or monitor result. Without --graph it uses the mock task's one-skill graph (no model call).

  python scripts/deploy/compose_and_execute.py plan --instruction "pick up the mug and hang it on the rack" \\
      --out runs/deploy/hanging_mug/plan
  python scripts/deploy/compose_and_execute.py run-mock --out runs/deploy/mock_lift --seed 0
  python scripts/deploy/compose_and_execute.py plan --instruction "..." --out /tmp/x --dry-run   # config + prompt only
"""

import argparse
import json
import logging
import os
import sys

HERE = os.path.dirname(__file__)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.deploy import task_graph as tg  # noqa: E402
from entry_vla.perception import skill_decompose as sd  # noqa: E402
from entry_vla.perception import video_segment as vs  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(REPO, "configs", "deploy.yaml")
BACKEND_CONFIG = os.path.join(REPO, "configs", "video_segment.yaml")
MOCK_GRAPH = {"skills": [{"id": "S1", "skill": "pick_up", "arm": "both", "object": "bar",
                          "vla_instruction": "lift the bar with both hands",
                          "success_condition": "the bar is lifted above the table by both grippers"}]}


def check_config(cfg):
    errs = []
    if cfg["plan"]["backend"] not in vs.BACKENDS or cfg["monitor"]["backend"] not in vs.BACKENDS:
        errs.append(f"plan/monitor backend must be one of {sorted(vs.BACKENDS)}")
    if not set(cfg["arms"]) <= set(sd.ARMS) or not cfg["arms"]:
        errs.append(f"arms must be a non-empty subset of {sd.ARMS}")
    if cfg["planner"]["name"] != "linear_cartesian":
        errs.append(f"planner {cfg['planner']['name']!r} is not implemented (only linear_cartesian)")
    if cfg["sim"]["backend"] != "mock":
        errs.append(f"sim backend {cfg['sim']['backend']!r} is not wired for deployment yet (only mock)")
    ex = cfg["execution"]
    if not (1 <= ex["n_action_steps"] <= 64 and 1 <= ex["max_total_steps"] <= 20000):
        errs.append("execution.n_action_steps must be in [1, 64] and max_total_steps in [1, 20000]")
    if not 1 <= cfg["sim"]["max_episodes"] <= 100:
        errs.append("sim.max_episodes must be in [1, 100]")
    if errs:
        raise SystemExit("config errors:\n- " + "\n- ".join(errs))


def model_backend(cfg, section, base_url=None, **extra):
    name = cfg[section]["backend"]
    opts = dict(load_config(BACKEND_CONFIG, []).get("backends", {}).get(name, {}))
    if base_url:
        opts["base_url"] = base_url
    return vs.make_backend(name, **{**opts, **extra})


def library_index(cfg):
    g = cfg["library"]["glob"]
    return tg.SkillLibraryIndex.from_glob(g if os.path.isabs(g) else os.path.join(REPO, g))


def plan_catalog(a, cfg, index):
    """Library list for library-grounded planning (plan.skill_source=library), or None (free planning)."""
    if cfg["plan"].get("skill_source", "free") != "library":
        return None
    task = a.task or cfg["plan"].get("library_task")
    if not task:
        raise SystemExit("plan.skill_source=library needs --task (a skill-library task folder, e.g. place_dual_shoes)")
    cat = tg.library_catalog(index, task, int(cfg["plan"].get("catalog_min_accepted", 1)))
    if not cat:
        raise SystemExit(f"no library skills for task {task!r} under {cfg['library']['glob']!r}")
    return cat


def cmd_plan(a, cfg):
    lib = cfg["library"]
    index = library_index(cfg)
    if a.dry_run:
        robot = sd.TWO_ARMS if len(cfg["arms"]) == 2 else sd.ONE_ARM
        cat = plan_catalog(a, cfg, index) if index.records else None
        if cfg["plan"].get("skill_source", "free") == "library" and cat is None:
            print(f"(no library records match {lib['glob']!r} here; the library list is built on the server)")
        print(tg.LIBRARY_GRAPH_PROMPT.format(robot=robot, catalog=tg.catalog_text(cat), instruction=a.instruction)
              if cat else tg.GRAPH_PROMPT.format(robot=robot, skills=sd._skill_list(), instruction=a.instruction))
        print(f"dry run: config valid; library glob {lib['glob']!r} ({len(index.records)} records); no model call")
        return
    if not index.records:
        raise SystemExit(f"no skill-library records match {lib['glob']!r} (run from the server checkout)")
    catalog = plan_catalog(a, cfg, index)
    be = model_backend(cfg, "plan", a.base_url, **cfg["plan"].get("generation", {}))
    graph = tg.plan_graph(a.instruction, be, cfg["plan"]["retries"], tuple(cfg["arms"]),
                          name_side=bool(cfg["plan"].get("arm_from_object_name", False)), catalog=catalog)
    tg.attach_library(graph, index, lib["require_support"], timeout_factor=lib["timeout_factor"],
                      min_s=lib["min_timeout_s"], max_s=lib["max_timeout_s"])
    graph.metadata["library"] = {"glob": lib["glob"], "records": len(index.records),
                                 "task": a.task or cfg["plan"].get("library_task")}
    write_graph(graph, a.out)


def write_graph(graph, out):
    os.makedirs(out, exist_ok=True)
    json.dump(graph.to_dict(), open(os.path.join(out, "task_graph.json"), "w"), indent=1)
    open(os.path.join(out, "task_graph.mmd"), "w").write(graph.to_mermaid() + "\n")
    for n in graph.nodes:
        print(f"{n['id']:>4} {'+'.join(n['arms']):<10} {n['skill']:<9} {n['object']:<30} after {n['depends_on']}"
              + (f"  | library {n['library_skill']}" if n.get("library_skill") else "")
              + f"  | VLA: {n['vla_instruction']!r}  | done when: {n['success_condition']}")
    print(f"wrote {out}/task_graph.json, task_graph.mmd")


def cmd_run_mock(a, cfg):
    from entry_vla.deploy.components import BimanualPolicyArm, LinearCartesianPlanner, OracleEntryPredictor
    from entry_vla.deploy.monitor import OracleMonitor
    from entry_vla.deploy.runtime import ExecConfig, Scheduler
    from entry_vla.policies.base import MockOraclePolicy
    from entry_vla.sim.mock import MockBackend

    if a.graph:
        graph = tg.TaskGraph.from_dict(json.load(open(a.graph)))
    else:
        graph = tg.plan_graph("lift the bar with both hands", vs.CallableBackend(lambda t: json.dumps(MOCK_GRAPH)))
    ex = ExecConfig(**cfg["execution"])
    pl = cfg["planner"]
    if a.dry_run:
        print(f"dry run: config valid; graph {[n['id'] for n in graph.nodes]}; exec {ex}; no backend created")
        return

    def above_handles(obs, node):
        return {arm: MockBackend.downward_pose(obs.oracle["handles"][arm] + [0, 0, 0.12]) for arm in node["arms"]}, {}

    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    os.makedirs(a.out, exist_ok=True)
    write_graph(graph, a.out)
    for ep in range(cfg["sim"]["max_episodes"]):
        seed = a.seed + ep
        sched = Scheduler(graph, OracleEntryPredictor(above_handles, "above_handle_12cm"),
                          LinearCartesianPlanner(pl["max_step_m"], pl["max_step_rad"]),
                          BimanualPolicyArm(MockOraclePolicy()), lambda: OracleMonitor(ex.success_key), ex)
        out = sched.run(be, be.reset(seed=seed))
        out.update({"seed": seed, "backend": "mock", "labels": ["mock backend", "oracle entry", "oracle monitor",
                                                                 "mock oracle policy (not a VLA)"]})
        path = os.path.join(a.out, f"episode_seed{seed}.json")
        json.dump(out, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"seed {seed}: {out['terminated_by']}, {out['steps']} steps, task predicate "
              f"{out['task_success_predicate']['value']} -> {path}")
    be.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="instruction -> task graph (language model)")
    p.add_argument("--instruction", required=True)
    p.add_argument("--base-url", default=None, help="model server URL (default from configs/video_segment.yaml)")
    p.add_argument("--task", default=None, help="skill-library task folder for plan.skill_source=library "
                                                 "(default: plan.library_task)")
    r = sub.add_parser("run-mock", help="execute a graph on the MOCK backend with oracle components")
    r.add_argument("--graph", default=None, help="task_graph.json (default: the mock task's one-skill graph)")
    r.add_argument("--seed", type=int, default=None, help="first episode seed (default: config seed)")
    for s in (p, r):
        s.add_argument("--config", default=DEFAULT_CONFIG)
        s.add_argument("--out", required=True)
        s.add_argument("--dry-run", action="store_true", help="validate the config only (no model, no backend)")
        s.add_argument("overrides", nargs="*", help="dotted key=value config overrides")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.overrides)
    if a.cmd == "run-mock":
        cfg["sim"]["backend"] = "mock"
        a.seed = cfg["seed"] if a.seed is None else a.seed
    check_config(cfg)
    {"plan": cmd_plan, "run-mock": cmd_run_mock}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
