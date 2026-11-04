# Deployment: composing library skills from a user instruction

## What this is for

Data curation (`docs/skill_library_decomposition.md`) cuts demonstrations into a library of **skills**. A skill is one
arm (or both arms) doing one action on one object. Each skill has a **VLA phase**, which starts at an **entry pose**.

At deployment, a user gives a new instruction, for example "pick up the mug, hand it to the other arm and hang it on
the rack". The robot must:

1. turn the instruction into skills from the library, decide which arm does each one, and decide which skills must
   wait for others (**Stage 0**);
2. execute the skills one after another on each arm, and at the same time on the two arms when they are independent;
3. inside every skill: predict the entry pose, move there with a motion planner, then hand control to the frozen VLA;
4. decide when each skill has finished, using a video-reasoning model that watches the cameras (**monitor**).

Retrying a failed skill is not part of this version. A failed skill ends the episode.

All code lives in `src/entry_vla/deploy/`:

| File | Content |
|---|---|
| `task_graph.py` | Stage 0: prompt, validation, dependencies, arm allocation, library selection, per-arm state machines |
| `components.py` | Interfaces for the three per-skill parts: entry predictor, motion planner, VLA (one arm) |
| `monitor.py` | Video-reasoning termination monitor, and an oracle monitor for tests |
| `runtime.py` | One skill's execution (`SkillRun`) and the two-arm scheduler (`Scheduler`) |

The command-line tool is `scripts/deploy/compose_and_execute.py`, its settings are in `configs/deploy.yaml`, and the
tests are in `tests/test_deploy.py`.

## Overview

| Step | Uses | Input | Output |
|---|---|---|---|
| Stage 0: task graph | language model (text only) + list of library skills | user instruction | steps, each a library skill (skill name and VLA instruction from the library), with arm, object, dependencies, success and failure conditions |
| Library selection | skill-library records | task graph | for every skill: matching library skills and a VLA time budget |
| Execution | entry model, planner, VLA, monitor, simulator | task graph + live observations | per skill, a **motion** record (entry pose, planner, arrival error) and a **manipulation** record (VLA instruction, VLA steps, gripper at the end, outcome) |

**Library-grounded planning (`plan.skill_source: library`, default).** The model does not invent skill names or VLA
commands. The prompt lists the skills the library can execute for the task (`library_catalog`: one entry per skill
name and object, e.g. `L2: pick_up | left shoe | e.g. "pick up the left dark shoe with grooves on sole"`), and the
model picks one entry per step (`library_skill`). The step's skill name and VLA instruction are copied from that entry.
The model still names the object and target as the instruction does ("left shoe", "box"), the arm when the
instruction names one, the dependencies and the termination conditions. A pick that plan validation inserts is bound to
the library entry of the object it was inserted for. With `plan.skill_source: free` the model writes skills and
commands itself, as described below.

## Stage 0: the task graph

**Input.** The user instruction.

**Output.** `task_graph.json`: a list of skill nodes, plus one **finite-state machine per arm** (`fsm`), plus a
diagram (`task_graph.mmd`, Mermaid format).

**How.**

The language model gets the same skill vocabulary and rules as the data-curation plan (pick_up, place, hang, push,
open, handover, ...; see the Stage 0 table in `docs/skill_library_decomposition.md`). Using the same vocabulary is
what makes the plan composable from the library. For every skill the model also writes:

- `depends_on`: the earlier skills that must have finished first, because the task needs it ("then", "after", open
  the drawer before putting something in it);
- `success_condition`: one sentence describing the end state a camera sees when the skill has succeeded, for example
  "the mug is held in the gripper above the table". It describes the scene, not the motion;
- `failure_condition`: one sentence describing what a camera sees when the skill has failed, for example "the mug
  fell".

The answer is then checked and completed:

1. **Plan rules** (shared with data curation, `skill_decompose.validate_plan`): unknown skill names are rejected, a
   missing pick-up before a place is inserted, and tool use is recognised.
2. **Dependency ids.** An inserted pick-up shifts the skill ids, so the model's ids are mapped to the new ones. A
   dependency on an unknown or later skill is dropped, with a warning.
3. **Object dependencies.** A skill on an object always waits for the previous skill on the same object, whatever arm
   does it. For example, the hang waits for the handover, and the handover waits for the pick-up.
4. **Arm allocation** (`allocate_arms`). Each skill gets a concrete arm:
   - the arm named in the instruction, if any;
   - otherwise the arm that holds the object, because an object stays with the arm that picked it up until it is
     placed or handed over;
   - a handover uses both arms. The holder is the **giver**, the other arm is the **taker**, and afterwards the taker
     holds the object;
   - a free skill goes to the side of the workspace where the object is, when perception provides it (`side_of`).
     Otherwise it goes to the arm with fewer skills so far.
5. **Missing conditions** are filled in from a template for the skill type, for example "the mug rests on the table
   and the gripper has let go of it". The source of each condition (`llm` or `template`) is stored.

If the answer cannot be used, the model gets the errors and one more try (as in data curation).

**Which model.** The default is Qwen3.8-27B on the local server (`plan.backend: qwen38` in `configs/deploy.yaml`).
Any backend in `configs/video_segment.yaml` can be chosen instead. That now includes the hosted DeepSeek-V4.1-Flash
(`plan.backend=deepseek`; the key is read from `$DEEPSEEK_API_KEY` and never stored in a file). DeepSeek has only been
tried on data-curation Stages 0–1 (four RoboTwin episodes), not on deployment plans.

**Known risk: two objects with the same name.** In data curation, DeepSeek planned "put both shoes in the box" as two
pick-ups and two places of the same "dark shoe", with no arm. Qwen3.8 named them "left shoe" and "right shoe". With one
name, rule 3 (object dependencies) would chain the second shoe behind the first. Arm allocation would then give
both shoes to the arm that holds "the shoe", so the parallel task becomes a serial one-arm task. Stage 0 does not yet
check that objects acted on in parallel have distinct names.

**State machines.** Each arm executes its skills in plan order. For every arm and skill, `fsm` lists:

- the previous state (`after`);
- the other-arm skills it waits for (`wait_for`);
- the arm it must start with, for a two-arm skill (`sync_with`);
- the next state on success.

Every failure leads to the state `failed`.

**Why there is no deadlock.** Dependencies only point to earlier skills, and each arm runs its skills in plan order.
So the lowest-numbered unfinished skill never waits for anything unfinished, and it can always start once its arms
are free.

## Library selection

`SkillLibraryIndex` reads every `skill_library.json` from data curation. It keeps the skills that have a VLA phase and
a physical event. For each graph node, `select` finds the library skills with the same skill name, and among those the
ones with a matching object word. It stores:

- how many library skills match, and how many of them are `accepted`;
- three example records;
- the median and 90th-percentile duration of their VLA phases.

The VLA time budget of the node is 2 × the 90th percentile, clipped to 5–60 s (`configs/deploy.yaml`, `library`).

If a planned skill never occurs in the library, the VLA was never trained on it. The tool then stops with an error,
or records a warning when `library.require_support` is false.

## Execution

### One skill (`SkillRun`)

A skill has two phases. The **motion phase** (entry, transit, settle, flush) brings the arm(s) from wherever the
previous skill ended to the entry pose; the **manipulation phase** (vla) runs the frozen VLA. After the VLA, the arm
goes straight into the motion phase of its next skill. The record stores the two phases as `motion` and
`manipulation`, each with its start and end step, and every stage carries its phase.

| Stage | What happens | Who commands the arm |
|---|---|---|
| entry | The entry predictor proposes the entry pose for each arm of the skill. The gripper keeps its current command, i.e. the last command of the arm's previous VLA phase (or the state at the episode start). The motion phase never opens or closes the gripper: whether the arm holds something is decided by the VLA phase before it, not by the library. | — |
| transit | The motion planner's waypoints move the arm(s) to the entry. | motion planner |
| settle | The arm holds the entry until it has arrived (1 cm, 0.05 rad) and stopped for 3 steps; at most 30 steps. A two-arm skill waits until **both** arms have settled. | motion planner |
| flush | The measured pose is commanded once, so no old target stays queued. | motion planner |
| vla | The policy history is reset. The VLA then runs on the skill's VLA instruction (per arm), executing 8 waypoints per query. The monitor is asked at a fixed rate whether the skill has succeeded or failed. | VLA |
| done | Success, or failure with a reason: `entry:error`, `planning:<arm>:...`, `transit:not_arrived`, `monitor:failure` or `vla:timeout`. | — |

Only one owner commands an arm at a time. Every hand-over of control is logged (`arbiter_log`).

### Both arms (`Scheduler`)

Both arms share one control loop and one simulator step. At every step the scheduler:

1. **starts** each skill that is next for each of its arms, whose arms are free, and whose dependencies have
   succeeded. Independent skills of the two arms therefore start in the same step and run in parallel;
2. **collects commands** from the running skills. An arm without a skill holds its last pose and gripper command, so
   an object in the hand stays held between skills;
3. **steps** the simulator once with the combined two-arm command, then passes the new observation to every running
   skill.

The episode ends when:

- all skills have succeeded;
- a skill fails (`skill_failed:<id>:<reason>`);
- the step budget is used up;
- the simulator ends the episode.

Skills that were running at that moment are recorded as interrupted. Skills that never started are listed in
`not_started`.

### The termination monitor (`VideoMonitor`)

**Input.** The latest frames from the ego / exo cameras and the wrist camera of each arm in the skill, plus the
skill's instruction and its success and failure conditions.

**How.**
- The monitor keeps the last 4 frames of each camera, spread over the last 2 s.
- Every 1 s of simulated time during the VLA phase, it asks the vision-language model for
  `{"status": "in_progress" | "success" | "failure", "evidence": ...}`.
- The prompt asks it to judge only the end state already visible in the latest frames, not one that is about to
  happen.
- **Debouncing.** A status counts only after 2 consecutive identical answers. One optimistic answer therefore does
  not end a skill, at the cost of about one extra query period.
- An unusable answer counts as `in_progress`.
- A missing camera is an error, never silently skipped.

In simulation the query blocks the control loop: simulated time stops while the model answers. Each answer's wall
latency is recorded. On a real robot the query would run beside the controller; this is not implemented.

`OracleMonitor` reads the simulator's success flag instead. It exists only for pipeline tests and labelled
diagnostics, and its result is never reported as a monitor result.

### What is measured

- **Task success** is read from the simulator's task predicate at the end (`task_success_predicate`). It is used only
  as a label. Neither the monitor nor any policy reads it.
- A run is a success only if the predicate holds. `all_skills_succeeded` only says that the monitor accepted every
  skill. The two can disagree, and that disagreement measures the monitor.
- Every record names its components (`components`), including whether the entry predictor or the monitor is an
  oracle.

## Running it

```bash
# Stage 0 only (model server running: scripts/phase_split/serve_vlm.sh serve qwen38_27b); on the server checkout,
# where the skill libraries are
python scripts/deploy/compose_and_execute.py plan \
    --instruction "pick up the mug, hand it to the other arm and hang it on the rack" --out runs/deploy/plan_mug

# pipeline check on the MOCK backend (oracle entry, oracle monitor, mock policy)
python scripts/deploy/compose_and_execute.py run-mock --out runs/deploy/mock_lift --seed 0

# --dry-run on either: check the config (and print the Stage 0 prompt); no model, no simulator
```

Outputs:
- `task_graph.json`: nodes, `fsm` and metadata with all model attempts;
- `task_graph.mmd`: the state-machine diagram;
- for `run-mock`, `episode_seed<k>.json` per episode.

## Running it in RoboTwin (fr3-duo)

`scripts/deploy/run_robotwin_deploy.py` (launcher `run_robotwin_deploy.sh`) executes a task graph in RoboTwin 2.0
with the components below. One episode is one demo scene: RoboTwin's own setup with the demo's seed, so the objects
and their poses are those of demo episode k.

| Part | What is used | File |
|---|---|---|
| Simulator | RoboTwin task env built by RoboTwin's `collect_data.py` with the demo config (`demo_robodojo_fr3duo`) | `src/entry_vla/sim/robotwin/deploy_backend.py` |
| Entry pose | **Labelled oracle, temporary.** The matching skill's TCP in the demo of the same scene, at the frame where the demo arm **stops before it picks up or places** (`robotwin.entry.frame_rule: pre_contact_stop`, see below). Stand-in until the entry model is trained. | `src/entry_vla/deploy/dataset_entry.py` |
| Transit | RoboTwin's cuRobo planner (the demos' planner). Its collision world is the table only, and each arm ignores the other. The planned joint path runs over several control steps (0.06 s each, one video frame each). It runs `held_time_scale` = 2 times slower when the gripper is closed, so a held object is carried more gently. | `deploy_backend.py` (`RoboTwinCuroboPlanner`) |
| VLA | pi0.5 one-arm skill policy, LoRA. Inputs: the arm's wrist RGB, the head RGB, the TCP in the entry frame and the prompt "left arm: ...". Output: 16 targets 0.06 s apart; 8 are executed per query. | `src/entry_vla/deploy/pi05_skill_client.py`, `scripts/pi05/pi05_policy_server.py` |
| Termination | Video monitor (Qwen3.8-27B): head camera plus the skill arm's wrist camera | `src/entry_vla/deploy/monitor.py` |

**Which demo frame gives the entry.** The scripted demos move above the object, stop, approach, stop again and then
close (pick) or open (place) the gripper. The entry is the first of these two stops: the pose above the object (pick)
or above the box (place), where the robot would hand over to the VLA. A stop is a run of at least 2 frames with TCP
speed below 1.5 mm per frame (0.025 m/s), searched from the start of the skill's last motion-planner phase up to the
first change of the gripper command. In demo 0 of place_dual_shoes this gives frame 29 for both picks, 119 for the
left place and 194 for the right place. The older rule (`first_vla_frame`: the first frame of the demo skill's VLA
phase, as in the pi0.5 skill export) gives 30, 30, 99 and 170. For both picks the two rules give the same pose. For
the places, frames 99 and 170 are in the middle of the carry, with the arm moving at about 24 mm per frame. A skill
with no such stop falls back to the first VLA frame and is marked `first_vla_frame:fallback` in the record.

**Ready pose and lifts.** Every episode starts by driving both arms in joint space to the fr3 "ready" configuration
(`robotwin.backend.ready_joints`). An arm whose skills are done lifts 10 cm and returns to the same joint
configuration; with `retreat_at_end` this includes the arm of the last skill. After a pick, the arm lifts the object
10 cm straight up (`execution.lift_after_grasp_m`) before its next skill, as the demonstrations do.

**Annotated video.** For every episode, `episode_<k>_annotated.mp4` (written by
`scripts/deploy/annotate_deploy_video.py` from `episode_<k>.json`, the mosaic `episode_<k>.mp4` and the per-frame
camera poses in `episode_<k>_cams.npz`) has a header line per arm: the phase (MOTION, MANIPULATION, WAIT, PARK or
IDLE), the stage (entry, transit, settle, flush, vla), the skill with its library id and the demo frame of its entry.
On every view, the entry pose of each arm's current skill is drawn as a TCP frame (x red, y green, z blue, 6 cm long):
thick during the motion phase, thin during manipulation.

**Matching a plan skill to the demo.** For each arm, the k-th skill of a kind (grasp, place, ...) in the plan takes
the k-th skill of that kind in the demo. Kinds are used rather than names because curation sometimes names the same
event differently (in two hanging_mug demos the hang is called "place" or "insert"). Demo skills of a kind the plan
does not use, such as a "rotate", are skipped.

**Which arm, per scene.** The plan is made once, so it fixes one arm for skills that either arm could do (arm "any").
In single-arm tasks the demo uses the arm on the object's side (place_empty_cup: right when the cup starts on the right,
left otherwise). With `robotwin.arm_allocation: scene_demo`, if the plan's arm has no matching demo skill in a scene,
all "any" skills move to the other arm, provided that arm then has a demo skill for every one of them. This comes from
the same demo as the oracle entry and carries the same label. The default, `plan`, keeps the plan's arms.

**Timing.** One control step is 15 physics steps (0.06 s), the spacing of the training frames. A VLA waypoint (a move
under 5 cm and 0.35 rad) is planned by cuRobo and executed in exactly one control step. A transit runs at cuRobo's own
timing.

**Parking (fixed rule, not learned).** An arm with no skills left lifts 10 cm and returns to its start pose while the
other arm continues. This is what the RoboTwin demos do after the hand-off placement. Without it, the left gripper
would stay just above the mug the right arm must grasp.

**Waiting for the retract (fixed rule, `wait_for_retract_same_object`).** Two skills of different arms that share
an object or a target, such as the same mug or the same box, never overlap. The table does not count. The skill that
comes later in the plan waits until the other arm has finished its skill. If that arm has no skills left, it also waits
until the arm has parked. The plan order decides which arm goes first, not which pick happens to finish first.
- In hanging_mug, the right arm starts its pick only after the left arm has placed the mug and returned home.
- In place_dual_shoes, both arms pick at the same time. The right arm places its shoe in the box only after the left
  arm has placed its shoe and returned home, as in the demonstrations.

This rule keeps the two arms apart, because the planner's collision world does not include the other arm.

**Plan clean-up for object names and arms.**
- Object names: a trailing "on the table" does not change which object is meant. A place of "left shoe" therefore
  continues the pick of "left shoe on the table" and takes its name, instead of getting a second pick.
- Arm choice (`plan.arm_from_object_name`): no object detector is used yet. A skill whose arm is free ("any") and whose
  object description names one side ("left shoe") goes to that arm. An arm named in the instruction, or the arm
  already holding the object, takes precedence.

**VLA instruction per scene (`robotwin.vla_instruction: scene_library`, default).** The library entry chosen in
Stage 0 carries an example command from one demonstration, which may describe other objects (another shoe model).
In RoboTwin each scene has its own demonstration, so the VLA gets, per arm, the command of the demo skill that also
gives the entry pose (`DatasetEntryPredictor.instructions`), e.g. "place the left dark shoe with grooves on sole in
the smooth bright orange box" in scene 0. This is the command the pi0.5 skill policy was trained on for that scene. It
comes from the same privileged demonstration as the oracle entry and is labelled with it. `plan` uses the graph's
command instead.

**Open-loop mode (temporary diagnostic, `vla_open_loop_steps` = N).** The video monitor is switched off. Each VLA
phase runs exactly N control steps (N = 100 is 6 s). The arm then goes on to its next skill. Skill outcomes are
recorded as unjudged. With `continue_on_failure`, a planning or arrival failure does not stop the plan either. This
mode tests the policy and the hand-offs without the monitor's errors. It is not a closed-loop result.

**Labels.**
- Task success is RoboTwin's `check_success()` at the end of the episode.
- Per skill, `summarize_deploy.py` also reports a simulator check, for diagnostics only: for a grasp, the object
  touches the arm and has risen more than 2 cm; for a place, the arm has let go.
- Neither label is visible to the runtime.

**Caveats.**
- The scenes are pi0.5 training scenes, so this is not a generalisation result.
- The entry poses are privileged.
- The instruction is fixed: "glossy beige" describes the mug of demo 0 only. The other scenes contain one mug of
  another colour or shape.

## Status and what is not implemented yet

**Checked.**
- 10 offline tests with mocked model answers:
  - graph ids, dependencies and arm allocation, including a handover;
  - monitor debouncing;
  - parallel and ordered scheduling;
  - VLA timeout;
  - a mock end-to-end two-arm lift.
- One `run-mock` episode: all skills accepted, task predicate true.

All of these use the MOCK backend and oracle parts. They test the pipeline only, not any model.

**Not implemented yet**, needed before the first simulator run:

1. **RoboTwin backend adapter.** RoboTwin is not a `SimBackend` yet. Deployment needs `reset`, `step` with absolute
   TCP targets for both arms, the head and wrist cameras, and the task's success check.
2. **Planner adapter.** A collision-aware planner (RoboTwin's cuRobo) behind `ArmPlanner`. The included straight-line
   planner checks no collisions.
3. **One-arm VLA client.** An `ArmPolicy` that talks to a pi0.5 server running the skill checkpoint. That server does
   not exist yet. The checkpoint is trained and must be fed exactly as it was trained:
   - **Training:** pi0.5 + LoRA on the VLA phases of the RoboTwin skill libraries, one arm per sample. It finished
     10,000 steps on 2026-10-28; checkpoints are saved at steps 2000–8000 and 9999.
   - **Images:** RGB only, from the head camera and that arm's wrist camera.
   - **Prompt:** `"<arm> arm: <vla_instruction>"`.
   - **State:** 10 numbers: TCP position, TCP rotation (6D), gripper closedness.
   - **Actions:** a chunk of 16 steps, each the next TCP pose plus a gripper command.
   - **Frame:** all poses are in the **entry frame**, the TCP pose at the start of the VLA phase. The client must
     convert actions back to absolute TCP targets with the entry pose that `ArmPolicy.act` already receives.
   - **Not evaluated yet.** An offline check exists (`scripts/pi05/eval_pi05_skill_offline.py`). It measures
     prediction error against recorded actions on the held-out RoboTwin episodes 18–19, not task success, and it has
     not been run.
4. **Entry model wiring.** A `CallableEntryPredictor` that builds the diffusion model's inputs from observations only:
   - the object point cloud from detection masks, with views merged, not filtered;
   - ego / exo crops;
   - the skill's instruction.

   Until then, entry poses can only come from labelled oracles.
5. **Re-execution after a failed skill.**
6. **A Stage 0 check for parallel objects with the same name** (see "Known risk" above).

## place_mug_cardbox with predicted entry poses (TASK.md stage 5; prepared, not run)

**Goal.** One arm picks up a mug and puts it into a cardboard box (RoboTwin 2.0, fr3-duo-soft). The motion planner
brings the arm to an entry pose predicted by the entry-pose model; the SmolVLA skill fine-tune does the manipulation.
No vision-language model judges the skills. Config `configs/deploy_place_mug_cardbox.yaml`.

| Part | What is used | Not used |
|---|---|---|
| Plan | Stage 0 (Qwen3.8, text only) on the place_mug_cardbox library: pick_up mug -> place mug in box | — |
| Arm | side of the mug's frame-0 cloud centroid (world x > 0 -> right arm; the task's expert uses the same rule) | the demo's arm |
| Entry (main) | entry-pose diffusion on the **live frame-0 RGB-D** of the trial (head + both wrists, simulator depth), ranked candidates | the demo of the scene |
| Validation | each candidate in rank order is planned by RoboTwin's cuRobo (IK + trajectory, table-only collision world); the first that plans is used | — |
| VLA | SmolVLA, 1000-step fine-tune, wrist + head RGB, state and actions in the frame of the measured TCP at the handoff | — |
| Termination | gripper-event rule on the measured finger opening (grasp: closed and still, not empty; place: opened and still), else the library time budget | VLM monitor, simulator state |
| Label | RoboTwin `check_success()` at the end | — |

**Frame 0.** RoboTwin re-creates the scene from its seed. The backend takes the RGB-D picture right after the reset,
before the arms move to the ready pose. The arms are then at the same start pose as in demo frame 0, which is the frame
the entry model is trained on. Check on test episode 11: the live frame-0 RGB differs from the recorded demo frame 0 by
0.8 (head) and 1.1 (wrists) grey levels on average, about JPEG noise; against another scene (episode 13) it differs by
10.2 (head).

**Handoff.** At the entry the arm must stop (1 cm, 0.05 rad, joints still for 3 steps), the measured pose is commanded
once (flush), the policy history is reset, and the measured TCP becomes the SmolVLA frame. The first query's state is
therefore the identity pose; the client records this.

**Comparisons (labelled).** Same plan, policy, planner, controller, termination, scenes and seeds:
- `robotwin.entry.source=dataset`: LABELLED ORACLE, the Stage 2 entry of the same scene's demo (`frame_rule: library_entry`,
  the label the entry model is trained on). Demo episodes only.
- `robotwin.entry.source=nearest_demo`: baseline, the entry of the training demo whose frame-0 object centroid is
  nearest (same perception), applied relative to the query object.

**Denominator.** Every started trial counts: errors, entry failures, skills whose candidates were all rejected by the
planner, arrival failures and time-outs are failures. `metrics.md` / `summary.json` report success with the Wilson 95 %
interval, per-seed outcomes, time per trial including failures, latency (VLA query, entry selection) and failure
categories (`src/entry_vla/evaluation/deploy_metrics.py`).

**Scenes.** Held-out test demo episodes 11, 13, 17 (seeds 12, 14, 19) and fresh seeds outside the 23 collection seeds
0-22 (the run script refuses collection seeds). Val episodes 14, 16, 18 are only for checking the gripper-event
thresholds. Fresh seeds are not pre-screened: in collection, 3 of 23 seeds had no expert solution.

**Caveats.**
- The VLA instruction is the plan's library command, the same text for every scene ("pick up the medium beige mug");
  the scene's mug may look different. The scene's own demo caption (`vla_instruction: scene_library`) is privileged.
- Entry latency includes model loading: the predictor runs as a separate process per skill (Qwen3-VL + SAM 2.1 +
  diffusion), because it lives in another env.
- Physics is deterministic, so repeated trials of one scene differ only by the policy's and the predictor's noise seeds.

**Commands** (server, `~/ws_tony/entry-VLA`, tmux `train_VLA_tony`; after the entry model is trained):

```bash
# 1. Stage 0 plan (Qwen3.8 server already running in window qwen38_srv)
~/miniconda3/envs/robotwin/bin/python scripts/deploy/compose_and_execute.py plan --config configs/deploy_place_mug_cardbox.yaml \
    --task place_mug_cardbox --instruction "Pick up the mug and put it in the box" --out runs/deploy/mug_cardbox/0_plan
# 2. SmolVLA server (own window, foreground)
GPU=1 bash scripts/deploy/run_robotwin_deploy.sh smolvla 2>&1 | tee runs/deploy/mug_cardbox/logs/smolvla_server_mug.log
# 3. main run: predicted entries; test episodes, then fresh seeds
G=runs/deploy/mug_cardbox/0_plan/task_graph.json; C=configs/deploy_place_mug_cardbox.yaml
R="CUDA_VISIBLE_DEVICES=1 PATH=$HOME/miniconda3/envs/robotwin/bin:$PATH $HOME/miniconda3/envs/robotwin/bin/python scripts/deploy/run_robotwin_deploy.py"
eval $R --graph $G --config $C --out runs/deploy/mug_cardbox/mug_pred_test   robotwin.trials_per_scene=3 2>&1 | tee runs/deploy/mug_cardbox/logs/mug_pred_test.log
eval $R --graph $G --config $C --out runs/deploy/mug_cardbox/mug_pred_fresh  --seeds 100-119 2>&1 | tee runs/deploy/mug_cardbox/logs/mug_pred_fresh.log
# 4. labelled comparisons, same scenes and seeds
eval $R --graph $G --config $C --out runs/deploy/mug_cardbox/mug_gt_test     robotwin.trials_per_scene=3 robotwin.entry.source=dataset
eval $R --graph $G --config $C --out runs/deploy/mug_cardbox/mug_nd_test     robotwin.trials_per_scene=3 robotwin.entry.source=nearest_demo
eval $R --graph $G --config $C --out runs/deploy/mug_cardbox/mug_nd_fresh    --seeds 100-119 robotwin.entry.source=nearest_demo
# 5. summaries (success with Wilson CI, per seed, time incl. failures, latency, failure categories)
for d in runs/deploy/mug_cardbox/mug_{pred,gt,nd}_test runs/deploy/mug_cardbox/mug_{pred,nd}_fresh; do python3 scripts/deploy/summarize_deploy.py $d; done
# every run command takes --dry-run first; --smoke-steps 5 repeats the reset check
```
