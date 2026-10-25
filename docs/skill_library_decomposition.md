# Skill-library decomposition of bimanual demonstrations

Goal: cut each demonstration into **core skills** (one arm, one object, one skill, including the motion that leads to
it) and split each skill into **phases with an executor**, so that

- the VLA is trained only on the contact-rich parts (grasp-lift, place-release, push / open / press ...), each starting
  from an *entry pose*;
- the motion planner handles free travel, carrying a held object and retreat;
- at inference a planner looks up skills in the library and composes them for a new long-horizon instruction.

Library code is in `src/entry_vla/perception/skill_decompose.py` (below: `sd.`). Function names are the stable
reference; line numbers are as of commit e40ba22 (functions added later are named without lines).

## Pipeline at a glance

| Stage | Model / signal | Input | Output | Entry point |
|---|---|---|---|---|
| prep | URDF + joints + cameras | demo (RoboTwin HDF5 / DualRLBench episode) | tinted per-arm videos `arm_<arm>.mp4` (+ sidecar `.json`) | `scripts/robotwin/make_multiview_video.py --arm-masks`, `scripts/phase_split/make_rlbench_arm_videos.py --arm-masks` |
| prep | simulator state | demo | physical signals (`states.npz` / `signals.npz`) | `scripts/robotwin/replay_object_states.py`, `scripts/phase_split/extract_rlbench_signals.py` |
| 0 | Qwen, text only | instruction | ordered skill plan | `scripts/phase_split/skill_segment.py` |
| 1 | Qwen, video | plan + `arm_left.mp4`, `arm_right.mp4` | per-arm skill times, merged + tiled skills | `scripts/phase_split/skill_segment.py` |
| 2 | physical events | Stage 1 JSON + physical signals | grounded skills, phases with executor and poses, arm timelines | `scripts/phase_split/skill_refine.py` |
| 3 | Qwen, video | grounded skills + `arm_<arm>.mp4` | per-skill verdict, final label | `scripts/phase_split/skill_refine.py --verify` |
| QA | Claude agents / humans | Stage 2-3 output | review pack images | `scripts/phase_split/skill_qa_pack.py` |

Runner for all stages: `scripts/phase_split/run_skill_library.sh robotwin|rlbench <tasks>`. Config:
`configs/skill_library.yaml` (backend options from `configs/video_segment.yaml`, Stage 2 event parameters from
`configs/event_segment.yaml`, tint settings from `configs/arm_masks.yaml`). Tests: `tests/test_skill_decompose.py`.

Output locations (server, `data/entry_process/`), example hanging_mug episode 0:

| What | Path |
|---|---|
| Stage 1 input videos | `robotwin_views_masked/hanging_mug/episode_0000000/arm_left.mp4`, `arm_right.mp4` (DualRLBench: `rlbench_views_masked/<task>/episode0/`) |
| Physical signals | `robotwin_states/hanging_mug/episode_0000000/` (DualRLBench: `rlbench_signals/<task>/episode0/`) |
| Stages 0 + 1 | `skill_coarse/hanging_mug/episode_0000000/qwen38_skill_v1.json` |
| Stages 2 + 3 | `skill_library/hanging_mug/episode_0000000/qwen38_skill_v1/` (`skill_library.json`, `verification.json`, `skill_clips/`, `contact_sheet.png`, `timeline.png`) |
| Review pack | `skill_qa/hanging_mug/` |

## Preparation: tinted per-arm videos

**Input.** RoboTwin: demo HDF5 (`vision/cam_*` RGB + per-frame K and OpenGL extrinsics, `state/<arm>_arm_joint_states`,
`state/<arm>_ee_joint_states`), the fr3-duo URDF and its `robot_pose`. DualRLBench: episode folder (`front_rgb`,
`wrist_<arm>_rgb`) plus `kinematics.npz` from `scripts/phase_split/export_rlbench_kinematics.py` (joints, fingers, K,
T_WC, optional depth) and `duo_layout.json` (rail pose).

**Output.** Per arm, `arm_<arm>.mp4`: fixed view (HEAD / FRONT) | that arm's WRIST camera, both arms tinted (left
magenta, right yellow; hand / fingers / wrist camera untinted), plus `arm_<arm>.json` whose `camera_context` tells the
model which colour is the annotated arm. Also `wrist_<arm>.mp4` (wrist only).

**Code.**
- URDF kinematics and geometry: `src/entry_vla/geometry/urdf.py` (`Urdf.fk`, `Urdf.geometry`, `load_geometry`).
- Mask rendering (painter's algorithm, untinted occluders): `src/entry_vla/perception/arm_masks.py` `ArmMaskRenderer.render`
  (line 34); blend and outline: `overlay` (104); config-driven wrapper, joint mapping, TCP check: `ArmTint` (149).
- RoboTwin adapter: `scripts/robotwin/make_multiview_video.py` `robotwin_tint` (66); camera text: `arm_context` (47),
  `tint_text` (41).
- DualRLBench adapter: `scripts/phase_split/make_rlbench_arm_videos.py` `rlbench_tint` (52).

## Stage 0: skill plan (language model, text only)

**Input.** The task instruction (RoboTwin: first `seen` entry of `instruction/<episode>.json`; DualRLBench: first entry
of `signals.json` `instructions`).

**Output.** `plan.skills` in the Stage 1 JSON: an ordered list of
`{id, skill, kind, arm (left | right | any), object, target, vla_instruction}`.

**Method.** The model picks skills from a fixed vocabulary; each skill's kind decides its physical event and phase
template:

| kind | skills | phase template (executor) |
|---|---|---|
| grasp | pick_up | travel (motion planner) -> grasp (VLA: final approach, close, lift) |
| place | place, hang, insert, stack | carry (motion planner, holding) -> place (VLA: lower, release) -> retreat (motion planner) |
| contact | push, pull, press, open, close, rotate, slide, wipe, flip | travel (motion planner) -> manipulate (VLA) -> retreat (motion planner) |
| handover | handover (both arms) | giver: place template (release into the other hand); receiver: grasp template |
| held | a contact skill on an object already in the gripper (tool use) | carry (motion planner) -> manipulate (VLA) -> carry |

`arm` is `left` / `right` only when the instruction names the arm, `both` when the step needs both arms on the same
object at once (lift a pot by its two handles, carry a tray), else `any`. Passing an object between the arms is a
`handover` skill (always `both`). A place without an earlier pick_up (or handover) of the same object gets one
inserted. Opening / closing a lid or door is one skill even when the gripper grasps a handle.

**Code** (`sd.`).
- Vocabulary and executors: `SKILLS` (35), `EXECUTOR` (58).
- Prompt: `PLAN_PROMPT` (64).
- Model call with retries: `plan_skills` (129).
- Validation, inserted pick_ups, arm inheritance, ids: `validate_plan` (89).
- CLI: `scripts/phase_split/skill_segment.py` `main` (31); `--plan-only` stops here.

## Stage 1: per-arm skill segmentation (video-language model)

**Input.** The plan, and per arm its tinted video `arm_<arm>.mp4` with the `camera_context` from its sidecar. Frames
are sampled at 3 fps (at most 64, longer side 960 px), each preceded by its real timestamp.

**Output.** In `skill_coarse/<task>/<episode>/qwen38_skill_v1.json`:
- `per_arm.<arm>`: the model's timeline; per plan skill `performed`, `start_time` / `end_time` (+ nearest frames),
  `evidence`; `unplanned`; raw answers in `metadata.attempts`.
- `skills`: the plan skills with `claims` (per arm), `stage1_arm`, `stage1_arm_source`, and the tiled
  `stage1_start_frame` / `stage1_end_frame`.

**Method.**
- One query per arm. The model writes a timeline, then says for every plan skill whether *this* arm performs it and
  when. A skill starts when the arm starts moving toward the object; pick_up ends when the object is lifted; place ends
  after release and moving away.
- Arm assignment: the only arm that claims the skill, even against the instruction (generated instructions often name
  the wrong arm); the instruction's arm when both or neither claim it; else open (Stage 2 decides). A `both` skill
  (and a handover) becomes one record per arm, ids `S2.left` / `S2.right`, with `parent` = `S2` and `dual` = true.
- Tiling: each arm's skills cover its timeline in plan order. Inner boundaries are midpoints between consecutive
  answers, interpolated when missing, then made non-decreasing.

**Code** (`sd.`).
- Prompt: `SEGMENT_PROMPT` (155), plan rendering `plan_text` (185).
- Model call: `segment_arm` (229); answer validation: `validate_arm_answer` (194).
- Arm assignment, dual expansion and tiling: `merge_arms`, `tile` (264).

## Stage 2: grounding and phases (physical events)

**Input.** The Stage 1 JSON and the physical signals:
- RoboTwin: replay of the stored joint path (`replay_object_states.py`): PhysX contacts, actor poses (incl. the links
  of articulated objects: pot, laptop lid, microwave door, switch lever), finger joints, commanded gripper,
  gripper / object geometry, sim time. Candidate objects move > 1 cm or turn > 10 deg; if nothing moves, all
  non-support objects. Grasps are also detected on the gripper command (wide objects barely change the measured
  opening). An arm that never touches an object but comes within 6 mm gets proximity contact (RoboTwin "press" tasks
  succeed by proximity).
- DualRLBench: `extract_rlbench_signals.py`: object point-cloud centroids from RGB-D + masks, hand-object distance,
  finger touch-force contact, aperture.

**Output.** `skill_library.json` (one record per skill, see the last section), `timeline.png`, `contact_sheet.png`,
`skill_clips/<id>_<skill>.mp4` (phase and executor written on every frame).

**Method.**
1. **Physical events.** The event labeller (docs/event_base_segment.md) labels each arm's frames: approach / grasp /
   lift / transport / place / release / retreat / push / touch. Each interaction (one object) yields a `contact` event
   (whole interaction), plus a `grasp` event (grasp .. end of lift) and a `place` event (place .. release) when the
   gripper closed on the object.
2. **Grounding.** Records are grouped into units (`skill_units`), matched by a dynamic program in plan order that
   keeps each arm's events ordered and non-overlapping (single-arm units on different arms may run at the same time):
   - `pickplace`: a pick_up and its following place of the same object, matched to ONE grasp interaction;
   - `dual` / `dual_pickplace`: a `both` skill takes one event per arm on the same object, starting within 2 s of
     each other or overlapping (a dual pick + place takes one grasp interaction per arm);
   - `handover`: the giver's place event and the receiver's grasp event on the same object (either arm can give);
   - `single`: any event of the skill's kind.
   Cost: distance to the Stage 1 interval, arm terms, an object term, a penalty for 1-2 frame events. Unmatched
   records keep status `no_physical_event`.
   **Physical dual detection** (`promote_dual`): a single-arm skill whose event overlaps an unused event of the same
   kind on the other arm, on the same object, becomes a dual skill (partner record with status `physical_partner`,
   `dual_source` = physical): e.g. a joint lift that the plan gave to one arm.
   **Physical handovers** (`detect_handovers`): one arm's release (place event) while the other arm has closed on the
   same object, the giver having held it alone first and the receiver keeping it after the release. These events are
   reserved for handover skills (no pick_up / place may take them); handovers the plan lacks are added as dual skills
   `H1`, `H2`, ... (`dual_source` = physical). The giver's VLA phase starts when the receiver starts closing (the wait
   before is a hold); the receiver's ends at the giver's release.
   **Held (tool-use) skills**: a contact skill on an object an earlier pick_up still holds (`assign_kinds`: beat with
   a hammer, stamp a seal, shake a bottle) has kind `held` and grounds on the stretch between lift and release,
   narrowed to the held object's contact with a target when observed; rotate / flip need measured object rotation. A
   pick_up, its held skills and its place stay one unit (one interaction).
   **Second pass**: records the ordered pass left out take unused, non-overlapping events of their kind with a cost
   without Stage 1 times (demos may do steps in another order than the instruction); flagged `out_of_plan_order`.
3. **Re-tiling.** Each arm's grounded skills are cut at physical boundaries: pick_up -> place of the same object right
   after the lift; otherwise after the retreat. First skill from frame 0, last to the last frame.
4. **Phases.** From the kind's template:
   - VLA entry: the last pause (speed < 2 cm/s) in the 0.3-2.5 s before the event, after the arm moved within the skill
     and within 15 cm of the event position (planners stop at the pre-grasp / pre-place pose). Without one: the
     earlier of the final slowdown start and 0.75 s before the event. Grasp / contact entries stay before the last
     frame >= 3 cm from the object; contact entries also before a gripper closing still running at the entry.
     The rule used is stored in `entry_rule`.
   - VLA end: pick_up until the gripper rose 4 cm; place includes the finger opening; contact at the end of contact.
   - Still runs (>= 0.4 s below 2 cm/s) inside motion-planner phases become `wait` / `hold` / `rest` (executor none).
   - A remainder <= 0.75 s at the episode end in which the arm moves < 3 cm is folded into the VLA phase and flagged
     `ends_at_episode_end`. A place still holding at that point is flagged `incomplete`.
   - Every phase stores start / end TCP pose (world, quaternion wxyz) and `holding_start` / `holding_end`. The
     motion-planner goal is the phase's end pose; the VLA entry pose is the start of the VLA phase.
5. **Arm timelines.** Every frame of both arms: skill phases, else `idle` (still) or `reposition` (moving without an
   object interaction).
6. **Single vs dual-arm phases** (`coordination`). Per frame, an arm is *active* when it is in contact with or holds an
   object. Labels: `single` (only this arm active), `dual_same_object` (both arms on the same object: joint lift /
   carry, the handover moment), `dual_parallel` (both arms on different objects at once), `none`. Every phase and
   timeline segment gets its majority `coordination` and `dual_fraction`; each skill its VLA phase's coordination;
   the episode gets `coordination_segments` (runs of single_left / single_right / dual_same_object / dual_parallel).
   `bimanual_skills` lists every dual skill once: members, roles (handover giver / receiver), entry pose per arm,
   frames, coordination, and a group label (accepted only if every member is).

**Code.**
- Signal loading: `scripts/phase_split/event_phase_split.py` `signals_from_states` (86), `signals_from_cache` (137).
- Event labelling: `src/entry_vla/perception/event_segment.py` `label_arm_multi` (354), `_object_interactions` (253),
  `gripper_events` (140); skill object -> actor: `match_object` (579).
- Events per interaction: `sd.physical_events` (331).
- Grounding: `sd.skill_units`, `sd.match_skills`, cost `sd._cost`; physical dual detection `sd.promote_dual`.
- Single vs dual-arm labels: `sd.coordination`; bimanual groups at the end of `sd.refine_skills`.
- Re-tiling, lift end, phases, poses, flags: `sd.refine_skills` (624).
- Entry pose: `sd.choose_entry` (492), speed `sd.tcp_speed` (482).
- Phase template and episode-end folding: `sd.skill_phases` (560); still holds `sd._split_still` (535).
- Arm timelines: `sd.arm_timeline` (600).
- CLI, outputs and media: `scripts/phase_split/skill_refine.py` `main` (141), `write_clips` (48),
  `contact_sheet` (74), `timeline` (111).

## Stage 3: check (video-language model)

**Input.** Each grounded skill's arm, skill, object and whole tile, and the same tinted per-arm videos and camera
contexts as Stage 1.

**Output.** `verification.json` (every question and raw answer) and, per skill in `skill_library.json`: `stage3`
(`status`, `controls_accepted`, `describe`, `describe_supports`), `stage3_support` (claim | describe | none) and the
final `label`.

**Method.**
- Questions on the skill's clip (padded 0.25 s, at most 16 frames): a free description of this arm and of the other
  arm; the claim "The arm carrying the WRIST camera <verb> the <object>." (yes / no / unclear); false-claim controls
  (the contrasting action, and the same claim on the other arm's video when that arm is free).
- Support: `claim` = claim yes and no control yes; `describe` = the model's own description of this arm names the
  skill or an equivalent verb (e.g. push for close) with no control accepted.
- Label: `accepted` = grounded + supported + event confidence >= 0.8 + not `incomplete`; `needs_review` = grounded
  otherwise; `no_physical_event` = Stage 1 only.

**Code.**
- Questions and verdicts: `src/entry_vla/perception/segment_verify.py` `verify_items` (132), prompts
  `DESCRIBE_ARM_PROMPT` (60) and `CLAIM_PROMPT` (52), claim text `claim_text` (70).
- Equivalent verbs: `sd.EQUIVALENT` (53).
- Items, support and labels: `scripts/phase_split/skill_refine.py` `main` (141), the `if a.verify:` block and the
  label loop after it.

## How to read timeline.png

`timeline.png` (written by `skill_refine.py` `timeline`) shows one episode on a frame axis: one panel per arm, left arm
on top, right arm below. Each panel has two bands.

- **Top thin band: what physically happens** (Stage 2 event labeller, before any skill logic).
  - Light grey: the gripper is not touching an object (idle, moving, approaching, retreating).
  - Dark grey: the gripper interacts with an object (from first contact / grasp until release).
- **Narrow strip under it: bimanual coordination** (drawn in both panels): purple = both arms on the same object
  (joint lift, handover), green = both arms on different objects at the same time; empty = single-arm or idle.
- **Lower tall band: the skill phases** (the final segmentation).
  - Black vertical line + label (e.g. "S1 pick_up"): where a skill starts. A skill runs until the next line, or the end.
  - Colours show the phase and who executes it:

| Colour | Phase | Executor |
|---|---|---|
| light blue | travel (empty gripper to the object) | motion planner |
| yellow | carry (moving with the object held) | motion planner |
| steel blue | retreat (moving away after release / contact) | motion planner |
| orange | grasp (final approach, close, lift) | VLA |
| green | place (lower, release) | VLA |
| red | manipulate (push / press / open / close ...) | VLA |
| light grey | wait (still, empty gripper, before moving on) | none |
| medium grey | hold (still, object held) | none |
| almost white | rest (still until the episode ends) | none |

An arm without skills has no lower band; its idle / reposition frames are in `skill_library.json` `arm_timelines`.

### Example: hanging_mug episode 0 (374 frames, 0.06 s per frame, about 22 s)

![hanging_mug timeline](figures/hanging_mug_ep0_timeline.png)

Left arm (top panel): **S1 pick_up the mug, then S3 place it on the table.**

- travel 0-20: the arm moves to the pre-grasp pose (motion planner).
- grasp 21-67: VLA from the pre-grasp pause; the top band turns dark grey at about frame 41, when the fingers
  actually touch the mug, so the VLA starts about 1.2 s before contact.
- S3 starts at 68, once the mug is 4 cm up: carry 68-97 (motion planner) to above the table.
- place 98-135: VLA lowers and releases; the dark grey ends at about 128 (release), and the phase includes the
  finger opening until 135.
- retreat 136-177, then rest 178-373: the left arm is done and stays still.

Right arm (bottom panel): **S4 pick_up the mug from the table, then S5 hang it on the rack.**

- wait 0-153: still while the left arm works.
- travel 154-174, grasp 175-234: the second pick; contact (dark grey) starts at about 198.
- S5 starts at 235: carry 235-259, a short hold 260-266 (arm still with the mug), carry 267-318 to the rack.
- place 319-362: VLA hangs the mug; the dark grey ends at 362 (release); retreat 363-373 until the end.

Not shown: the plan's S2 "rotate" (from the instruction) has no physical event, so it has no phases. The instruction
said "left arm" for every step; the figure shows the second pick and the hang on the right arm, as in the video.

## Review pack (QA)

**Input.** `skill_library.json` and the per-arm videos.

**Output.** `skill_qa/<task>/`: `overview_<arm>.png` (16 frames per arm), `contact_sheet.png`, `boundaries.png`
(frames b-6, b-3, b, b+3, b+6 at every phase start), `summary.json` (skills, phases, flags, arm timelines).

**Code.** `scripts/phase_split/skill_qa_pack.py` `main` (34).

## Library record (skill_library.json)

Top level: `instruction`, `plan`, `skills`, `arm_timelines`, `unexplained_events`, `physical_events`, `arm_colors`,
`stage3` (summary), `executors`, `signals` (source metadata).

Per skill: `id`, `skill`, `kind`, `arm`, `object`, `object_actor`, `target`, `vla_instruction`, `status` (grounded |
arm_corrected | arm_resolved | no_physical_event), `start_frame` / `end_frame` and times, `phases` [{`phase`,
`executor`, start / end frame, time, TCP pose, `holding_start`, `holding_end`}], `entry` {frame, time, TCP},
`entry_rule`, `ends_at_episode_end`, `incomplete`, `event` (the matched physical event), `claims` (Stage 1),
`stage3`, `stage3_support`, `label`, `confidence`.

## Review (Claude agents, 2026-10-25, 13 episodes)

Three review rounds by parallel Claude agents on the QA packs. Plans and arm assignments were correct in all 13 tasks
(hanging_mug: the generated instruction names the wrong arm; Stage 2 moved the second pick and the hang to the right
arm). Every `accepted` skill was confirmed correct by the reviewers; all `needs_review` skills are real skills (Stage 3
false negatives). Fixes driven by the reviews: entry rule (pause / slowdown / standoff / closing), lift-based grasp
end, still holds, episode-end folding, idle-arm timelines, describe support.

## Limitations

- The physical signals are simulator-privileged (replay contacts / RLBench masks): annotation tooling, not deployable.
- One episode per task so far; no ground-truth skill boundaries, so accuracy is judged by review (QA packs).
- A plan skill the demo never performs stays `no_physical_event`; a physical interaction the plan does not mention is
  reported in `unexplained_events`, not added.
- Stage 3 misses real skills often; treat `needs_review` as "probably fine, check by eye".
