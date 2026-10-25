# Skill-library decomposition of bimanual demonstrations

Goal: cut each demonstration into **core skills** (one arm, one object, one skill, including the motion that leads to
it) and split each skill into **phases with an executor**, so that

- the VLA is trained only on the contact-rich parts (grasp-lift, place-release, push / open / press ...), each starting
  from an *entry pose*;
- the motion planner handles free travel, carrying a held object and retreat;
- at inference a planner looks up skills in the library and composes them for a new long-horizon instruction.

## Pipeline at a glance

| Stage | Input | Output | Entry point (CLI) | Core function |
|---|---|---|---|---|
| 0 Plan | instruction text | ordered skill plan (JSON) | `scripts/phase_split/skill_segment.py` | `skill_decompose.plan_skills` |
| 1 Segment | plan + one tinted video per arm | per-arm skill intervals, tiled (coarse JSON) | `scripts/phase_split/skill_segment.py` | `skill_decompose.segment_arm`, `merge_arms` |
| 2 Ground + phases | coarse JSON + simulator signals | grounded skills with phases and entry poses | `scripts/phase_split/skill_refine.py` | `skill_decompose.refine_skills` |
| 3 Check | grounded skills + the same videos | per-skill verdict and label | `scripts/phase_split/skill_refine.py --verify` | `segment_verify.verify_items` |
| Review | `skill_library.json` | QA images for human / agent review | `scripts/phase_split/skill_qa_pack.py` | `main` |

Runner for all stages: `scripts/phase_split/run_skill_library.sh <robotwin|rlbench> <task> ...` (needs the VLM server:
`GPU=1 scripts/phase_split/serve_vlm.sh serve qwen38_27b`). Config: `configs/skill_library.yaml`. Tests:
`tests/test_skill_decompose.py`. Library module: `src/entry_vla/perception/skill_decompose.py` (all functions below
without a path are in this file).

Data flow:

```
instruction ─► Stage 0 ─► plan ─┐
arm_left.mp4, arm_right.mp4 ────┴► Stage 1 ─► skill_coarse/<task>/<ep>/<tag>.json
states/ or signals/ ─────────────────────────┬► Stage 2 ─► Stage 3 ─► skill_library/<task>/<ep>/<tag>/skill_library.json
skill_coarse JSON ───────────────────────────┘
```

## Stage 0: skill plan (language model, text only)

**Input**
- The instruction: `--instruction "..."` or `--instruction-json` (RoboTwin: first `seen` instruction).
- The VLM backend (`--backend`, `--base-url`): connection options from `configs/video_segment.yaml`
  (`backends.<name>`), Stage 0 overrides under `plan` in `configs/skill_library.yaml`.

**Output** (the `plan` field of the coarse JSON): `{"skills": [...]}`. Each skill has:
- `id` (`s0`, `s1`, ...), `skill`, `kind` (grasp / place / contact)
- `arm` (`left` / `right` / `any`), `object`, `target` (optional)
- `vla_instruction` (e.g. "pick up the red block")

**How it works.** The instruction is turned into an ordered list of core skills from a fixed vocabulary:

| kind | skills | phase template (executor) |
|---|---|---|
| grasp | pick_up | travel (motion planner) -> grasp (VLA: final approach, close, lift) |
| place | place, hang, insert, stack | carry (motion planner, holding) -> place (VLA: lower, release) -> retreat (motion planner) |
| contact | push, pull, press, open, close, rotate, slide, wipe, flip | travel (MP) -> manipulate (VLA) -> retreat (MP) |

Each plan skill has an arm only when the instruction names one ("any" otherwise), an object, an optional target and a
short VLA instruction ("pick up the red block"). A place without an earlier pick_up of the same object gets one
inserted. Opening / closing a lid or door is one skill even when the gripper grasps a handle (avoids the earlier
over-segmentation of open_box into pick_up + open + place).

**Code to read**
| What | Where |
|---|---|
| Skill vocabulary (skill → kind) and prompt | `SKILLS`, `PLAN_PROMPT`, `_skill_list` |
| Model call and retry | `plan_skills(instruction, backend, retries)` |
| Schema checks, kind lookup, inserting a missing pick_up | `validate_plan` |
| Phase template and executor per phase name | `EXECUTOR` |
| CLI wiring (backend set-up, `--plan-only`, `--dry-run`) | `scripts/phase_split/skill_segment.py: main` |

## Stage 1: per-arm skill segmentation (video-language model)

**Input**
- The Stage 0 plan.
- One video per arm (`--arm-video left=.../arm_left.mp4 --arm-video right=.../arm_right.mp4`): the fixed (ego /
  front) view with both arms tinted, next to that arm's wrist camera.
- Each video's sidecar `arm_<arm>.json`, with `camera_context` and `arm_masks.color_names`.
- How the videos are made:
  - RoboTwin: `scripts/robotwin/make_multiview_video.py --arm-masks`.
  - RLBench: `MASKS=1 scripts/phase_split/run_decomposition_rlbench.sh`.
  - Arm colours: `configs/arm_masks.yaml`.

**Output**: `data/entry_process/skill_coarse/<task>/<episode>/<tag>.json` (`format: entry_vla.skill_coarse/1`), with:
- `instruction`, `plan`, `arm_videos`, `contexts`, `num_video_frames`
- `per_arm[arm]`: the model's timeline and, per plan skill, whether this arm performs it, with start / end time
- `skills`: the merged list. Each skill has `claims` (per arm), `stage1_arm`, `stage1_arm_source` and the tiled
  `stage1_start_frame` / `stage1_end_frame`.

**How it works.** One query per arm runs on that arm's video. The camera context says which colour is the annotated
arm. The model writes a timeline, then, for every plan skill, whether *this* arm performs it and its start / end time:
- A skill starts when the arm starts moving toward the object.
- pick_up ends when the object is lifted.
- place ends after release and moving away.

Arm assignment uses the instruction's arm, else the only arm that claims the skill. When both arms or neither claim
it, Stage 2 decides. Each arm's skills are then **tiled** over the video in plan order by `tile`:
- boundaries are midpoints between consecutive answers;
- missing boundaries are interpolated;
- boundaries are made monotonic.

So the skills are contiguous, ordered and cover the arm's timeline.

**Code to read**
| What | Where |
|---|---|
| Prompt | `SEGMENT_PROMPT`, `plan_text` (plan rendered for the prompt) |
| Frame sampling + model call per arm | `segment_arm(video, skills, backend, context, sample_fps, max_frames, max_side, retries)` |
| Answer parsing / clamping to the video length | `validate_arm_answer` |
| Arm assignment + per-arm tiling | `merge_arms(skills, per_arm, num_frames)` → `tile(intervals, lo, hi)` |
| Video backends, frame probing | `src/entry_vla/perception/video_segment.py: make_backend, probe_video` |

## Stage 2: grounding and phases (physical events)

**Input**
- The coarse JSON. Stage 2 recomputes `skills` from the saved per-arm answers with `merge_arms`; there is no model
  call.
- Simulator signals:
  - RoboTwin replay: `--states <dir>` (`states.npz` / `states.json`).
  - Signal cache, e.g. DualRLBench: `--signals <dir>` (`signals.npz` / `signals.json` from
    `scripts/phase_split/extract_rlbench_signals.py`): per arm, TCP pose (T, 4, 4), gripper aperture, and per object its
    position, gripper-object distance and contact.
- Event-labeller parameters (`configs/event_segment.yaml`) and the `refine` section of `configs/skill_library.yaml`.

**Output** (written by Stage 3 into `skill_library.json`): per grounded skill, as a list of fields:
- **Grounding:**
  - `status`: `grounded` / `arm_resolved` / `arm_corrected` / `no_physical_event`
  - `arm` (final); `event` (the matched physical event); `object_actor`; `confidence`
- **Boundaries:** `start_frame` / `end_frame` (re-tiled) and the matching times.
- **Phases:** `phases` = `[{phase, executor, start/end frame, start/end time, start_tcp / end_tcp {pos, quat_wxyz},
  holding_start / holding_end}]`
- **Entry pose:** `entry` = `{frame, time_s, tcp}` and `entry_rule`.
- **Flags:** `ends_at_episode_end`, `incomplete`, `overlaps_skill`, `order_inversion_with`.

Also returned for the whole episode:
- `events`: all physical events;
- `unexplained_events`: contacts no plan skill matched;
- `arm_timelines`: per-frame phase per arm, including `idle` / `reposition`.

**How it works**

1. **Physical events.** The event labeller (`event_segment.label_arm_multi`, docs/event_base_segment.md) gives each
   arm's interactions. `physical_events` turns each interaction into:
   - a `contact` event (the whole interaction);
   - when the gripper closed on the object, also a `grasp` event (grasp .. end of lift) and a `place` event
     (place .. release).
2. **Matching.** `match_skills` matches plan skills one-to-one to events of their kind (Hungarian assignment). The
   cost (`_cost`) is:
   - the distance to the Stage 1 interval;
   - plus arm terms and an object term (`event_segment.match_object` maps the skill's object text to a simulator
     actor);
   - plus a penalty for 1-2 frame events.

   Skills that must be matched together are grouped by `skill_units`. Unmatched skills keep their Stage 1 tile with
   status `no_physical_event`. When two matched events overlap on one arm, `refine_skills` keeps the grasp / place
   match (else the earlier skill), and the other skill loses its event.
3. **Re-tiling.** Each arm's grounded skills are re-tiled at physical boundaries (in `refine_skills`):
   - pick_up -> place of the same object: cut right after the lift;
   - otherwise: cut after the retreat.

   The first skill starts at frame 0 and the last ends at the last frame.
4. **Phases.** `skill_phases` builds the phases from the template.
   - **VLA entry** (`choose_entry`; the rule used is recorded as `entry_rule`): the last pause of the arm
     (speed < 2 cm/s, from `tcp_speed`) in the 0.3-2.5 s before the physical event. The pause must come after the
     arm moved within the skill, and within 15 cm of the event position (planners stop at the pre-grasp /
     pre-place pose).
   - Without such a pause, the entry is the earlier of the final slowdown start and 0.75 s before the event.
   - Grasp / contact entries are also kept before the last frame >= 3 cm from the object (detected contact can lag).
   - For contact skills, the entry is kept before any gripper closing still running at that point
     (`event_segment.gripper_events`).
   - **VLA end:** a pick_up's VLA phase lasts until the gripper rose 4 cm; a place's includes the finger opening.
   - **Still periods:** still runs (>= 0.4 s below 2 cm/s, `_runs`, `_split_still`) inside motion-planner phases
     become `wait` / `hold` / `rest`, with executor none.
   - **Episode end:** a remainder <= 0.75 s at the episode end, in which the arm moves < 3 cm, is folded into the VLA
     phase and flagged `ends_at_episode_end`.
   - **Poses:** every phase stores its start / end TCP pose (world, quaternion wxyz) and holding_start / _end. The
     motion-planner goal is the end pose; the VLA entry pose is the start of the VLA phase.
5. **Timelines.** `arm_timeline` covers every frame of both arms (skill phases, else `idle` / `reposition`).

**Code to read**
| What | Where |
|---|---|
| Loading signals | `scripts/phase_split/event_phase_split.py: signals_from_states, signals_from_cache` |
| Per-arm interactions (approach / contact / holding / retreat labels) | `src/entry_vla/perception/event_segment.py: label_arm_multi` (`EventParams`, `ArmSignals`) |
| Object text → simulator actor | `event_segment.match_object` |
| Interactions → contact / grasp / place events | `physical_events` |
| Skill ↔ event assignment | `match_skills` → `_cost`, `skill_units` |
| Whole Stage 2 (conflicts, re-tiling, lift end, poses) | `refine_skills(merged, arms_res, arm_signals, actor_of, ..., distances)` |
| VLA entry rule | `choose_entry` (+ `tcp_speed`) |
| Phase list per skill, still runs, episode-end folding | `skill_phases` (+ `_split_still`, `_runs`) |
| Per-frame arm timeline | `arm_timeline` |
| CLI wiring and media (timeline.png, contact_sheet.png, clips) | `scripts/phase_split/skill_refine.py: main, timeline, contact_sheet, write_clips, frame_phase` |

## Stage 3: check (video-language model)

**Input**
- The Stage 2 skills that have a VLA phase. For each, `skill_refine.py: main` builds a verify item: arm, action,
  object, frames, and `other_arm_busy`.
- The same tinted per-arm videos and camera contexts.
- `verify` options in `configs/skill_library.yaml`: `pad_s`, `max_frames`, `max_side`, `accept_min_confidence`.

**Output**
- Per skill:
  - `stage3`: `{status, controls_accepted, describe, describe_supports}`
  - `stage3_support`: `claim` / `describe` / `none`
  - `label`: `accepted` / `needs_review` / `no_physical_event` (`grounded` without `--verify`)
- `verification.json`: the full model answers.

**How it works.** Each grounded skill (its whole tile) is shown to the model on the same tinted per-arm videos, together
with controls:
- the claim itself;
- a contrast action;
- the same action on the other arm.

Support counts as:
- `claim`: the claim was verified;
- `describe`: the model's own free description of that arm names the skill or an equivalent verb (`EQUIVALENT`, e.g.
  push for close), with no false control accepted.

Labels:
- `accepted`: grounded + supported + event confidence >= 0.8 + not `incomplete`.
- `needs_review`: grounded otherwise.
- `no_physical_event`: Stage 1 only.

**Code to read**
| What | Where |
|---|---|
| Claim / control queries and statuses | `src/entry_vla/perception/segment_verify.py: verify_items` |
| Verb equivalences for `describe` support | `EQUIVALENT` |
| Label rule | `scripts/phase_split/skill_refine.py: main` (the loop after `verify_items`) |

## Review (Claude agents, 2026-10-25, 13 episodes)

**Input**: `skill_library.json`, through `scripts/phase_split/skill_qa_pack.py --library <json> --out <dir>`.

**Output**: a QA pack in that directory:
- overview grids;
- a contact sheet;
- ±6-frame strips at every phase boundary (helper `grid`).

**Findings.** There were three review rounds by parallel Claude agents.
- **Plans and arms:** correct in all 13 tasks. In hanging_mug the generated instruction names the wrong arm, and
  Stage 2 moved the second pick and the hang to the right arm.
- **Labels:** every `accepted` skill was confirmed correct. All `needs_review` skills are real skills, i.e. Stage 3
  false negatives.
- **Fixes driven by the reviews:** entry rule (pause / slowdown / standoff / closing), lift-based grasp end, still
  holds, episode-end folding, idle-arm timelines, describe support.

## Library record (skill_library.json)

Final output: `data/entry_process/skill_library/<task>/<episode>/<tag>/`. It contains:
- `skill_library.json` (`format: entry_vla.skill_library/1`);
- `verification.json` (with `--verify`);
- `timeline.png`;
- `contact_sheet.png` (per skill: start | VLA entry | VLA end | end);
- `skill_clips/<id>_<skill>.mp4` (with per-frame phase labels).

| Field | Content |
|---|---|
| `skills[]` | id, skill, kind, arm, object (+ matched `object_actor`), target, vla_instruction, status, start / end frame and time, `phases[]` {phase, executor, start / end frame, time, TCP pose, holding}, `entry` {frame, time, TCP}, Stage 1 `claims`, `stage3` verdict, `label` |
| `plan` | the Stage 0 skills |
| `physical_events`, `unexplained_events` | all events / contact events no skill matched |
| `arm_timelines` | per-arm, per-frame phase |
| `executors` | what motion_planner / vla / none cover |
| `arm_colors`, `signals`, `num_frames`, `frame_map` | video colour per arm, signal source, frame count, data-frame = video-frame note |

How the library feeds the VLA: `skills[].entry.tcp` is the entry pose (motion-planner goal), and the VLA phase
(`executor == "vla"`) frames are the training segment, with `vla_instruction` as its language.

## Limitations

- The physical signals are simulator-privileged (replay contacts / RLBench masks): annotation tooling, not deployable.
- One episode per task so far; no ground-truth skill boundaries, so accuracy is judged by review (QA packs).
- A plan skill the demo never performs stays `no_physical_event`; a physical interaction the plan does not mention is
  reported in `unexplained_events`, not added.
