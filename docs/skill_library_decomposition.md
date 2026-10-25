# Skill-library decomposition of bimanual demonstrations

Goal: cut each demonstration into **core skills** (one arm, one object, one skill, including the motion that leads to
it) and split each skill into **phases with an executor**, so that

- the VLA is trained only on the contact-rich parts (grasp-lift, place-release, push / open / press ...), each starting
  from an *entry pose*;
- the motion planner handles free travel, carrying a held object and retreat;
- at inference a planner looks up skills in the library and composes them for a new long-horizon instruction.

Code: `src/entry_vla/perception/skill_decompose.py`; CLIs `scripts/phase_split/skill_segment.py` (Stages 0-1),
`scripts/phase_split/skill_refine.py` (Stages 2-3), runner `scripts/phase_split/run_skill_library.sh`, review pack
`scripts/phase_split/skill_qa_pack.py`; config `configs/skill_library.yaml`; tests `tests/test_skill_decompose.py`.

## Stage 0: skill plan (language model, text only)

The instruction is turned into an ordered list of core skills from a fixed vocabulary:

| kind | skills | phase template (executor) |
|---|---|---|
| grasp | pick_up | travel (motion planner) -> grasp (VLA: final approach, close, lift) |
| place | place, hang, insert, stack | carry (motion planner, holding) -> place (VLA: lower, release) -> retreat (motion planner) |
| contact | push, pull, press, open, close, rotate, slide, wipe, flip | travel (MP) -> manipulate (VLA) -> retreat (MP) |

Each plan skill has an arm only when the instruction names one ("any" otherwise), an object, an optional target and a
short VLA instruction ("pick up the red block"). A place without an earlier pick_up of the same object gets one
inserted. Opening / closing a lid or door is one skill even when the gripper grasps a handle (avoids the earlier
over-segmentation of open_box into pick_up + open + place).

## Stage 1: per-arm skill segmentation (video-language model)

One query per arm on that arm's video: the fixed (ego / front) view with both arms tinted by colour (URDF masks,
`configs/arm_masks.yaml`; hand and gripper untinted) next to that arm's wrist camera. The camera context says which
colour is the annotated arm. The model writes a timeline, then for every plan skill whether *this* arm performs it and
its start / end time (a skill starts when the arm starts moving toward the object; pick_up ends when the object is
lifted; place ends after release and moving away). Arm assignment: the instruction's arm, else the only arm that claims
the skill; when both or neither claim it, Stage 2 decides. Each arm's skills are **tiled** over the video in plan order
(`tile`: boundaries = midpoints between consecutive answers, interpolated when missing, made monotonic), so the
skills are contiguous, ordered and cover the arm's timeline.

## Stage 2: grounding and phases (physical events)

The event labeller (`event_segment.label_arm_multi`, docs/event_base_segment.md) gives each arm's interactions. From
each interaction: a `contact` event (whole interaction), and when the gripper closed on the object a `grasp` event
(grasp .. end of lift) and a `place` event (place .. release). Plan skills are matched one-to-one to events of their
kind (Hungarian; cost = distance to the Stage 1 interval + arm terms + object term + a penalty for 1-2 frame events;
unmatched skills keep their Stage 1 tile with status `no_physical_event`). Each arm's grounded skills are re-tiled at
physical boundaries: pick_up -> place of the same object cut right after the lift; otherwise after the retreat. The
first skill starts at frame 0, the last ends at the last frame.

Phases come from the template. The **VLA entry** (`choose_entry`, rule recorded as `entry_rule`) is the last pause
of the arm (speed < 2 cm/s) in the 0.3-2.5 s before the physical event, after the arm moved within the skill and
within 15 cm of the event position (planners stop at the pre-grasp / pre-place pose); without such a pause, the
earlier of the final slowdown start and 0.75 s before the event. Grasp / contact entries are also kept before the
last frame >= 3 cm from the object (detected contact can lag) and, for contact skills, before a gripper closing still
running at the entry. A pick_up's VLA phase lasts until the gripper rose 4 cm; a place's includes the finger opening.
Still runs (>= 0.4 s below 2 cm/s) inside motion-planner phases become `wait` / `hold` / `rest` (executor none). A
remainder <= 0.75 s at the episode end in which the arm moves < 3 cm is folded into the VLA phase and flagged
`ends_at_episode_end`. Every phase stores start / end TCP pose (world, quaternion wxyz) and holding_start / _end: the
motion-planner goal is the end pose, the VLA entry pose is the start of the VLA phase. `arm_timelines` covers every
frame of both arms (skill phases, else `idle` / `reposition`).

## Stage 3: check (video-language model)

Each grounded skill (its whole tile) is shown to the model on the same tinted per-arm videos (claim, contrast-action
and other-arm controls, `segment_verify.verify_items`). Support: `claim` (claim verified) or `describe` (the model's own
free description of that arm names the skill or an equivalent verb, `EQUIVALENT`, e.g. push for close) with no false
control accepted. Label: `accepted` = grounded + supported + event confidence >= 0.8 + not `incomplete`;
`needs_review` = grounded otherwise; `no_physical_event` = Stage 1 only.

## Review (Claude agents, 2026-10-25, 13 episodes)

Three review rounds by parallel Claude agents on QA packs (`skill_qa_pack.py`: overview grids, contact sheet,
+-6-frame strips at every phase boundary). Plans and arm assignments were correct in all 13 tasks (hanging_mug: the
generated instruction names the wrong arm; Stage 2 moved the second pick and the hang to the right arm). Every
`accepted` skill was confirmed correct by the reviewers; all `needs_review` skills are real skills (Stage 3 false
negatives). Fixes driven by the reviews: entry rule (pause / slowdown / standoff / closing), lift-based grasp end,
still holds, episode-end folding, idle-arm timelines, describe support.

## Library record (skill_library.json)

Per skill: id, skill, kind, arm, object (+ matched actor), target, vla_instruction, status, start / end frame and time,
phases [{phase, executor, start / end frame, time, TCP pose, holding}], entry {frame, time, TCP}, Stage 1 claims,
Stage 3 verdict, label. Also the plan, unexplained physical events and the arm colours.

## Limitations

- The physical signals are simulator-privileged (replay contacts / RLBench masks): annotation tooling, not deployable.
- One episode per task so far; no ground-truth skill boundaries, so accuracy is judged by review (QA packs).
- A plan skill the demo never performs stays `no_physical_event`; a physical interaction the plan does not mention is
  reported in `unexplained_events`, not added.
