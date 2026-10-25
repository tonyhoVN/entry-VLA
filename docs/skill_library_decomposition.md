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

Phases come from the template; the VLA phase starts `pre_frames` (5) before the physical event (the entry pose).
Leading / trailing stillness of a motion phase of at least `min_rest_s` becomes `wait` (empty gripper), `hold`
(holding) or `rest` (executor none). After a pick_up that is not followed by a place, the remaining time is `hold`
(still) or `carry` (moving). Every phase stores start / end TCP pose (world, quaternion wxyz): the motion-planner goal
is the end pose, the VLA entry pose is the start pose of the VLA phase.

## Stage 3: check (video-language model)

Each grounded skill's VLA phase is shown to the model on the same tinted per-arm videos (claim, contrast-action and
other-arm controls, `segment_verify.verify_items`). Label: `accepted` = grounded + verified + event confidence >= 0.8;
`needs_review` = grounded otherwise; `no_physical_event` = Stage 1 only.

## Library record (skill_library.json)

Per skill: id, skill, kind, arm, object (+ matched actor), target, vla_instruction, status, start / end frame and time,
phases [{phase, executor, start / end frame, time, TCP pose, holding}], entry {frame, time, TCP}, Stage 1 claims,
Stage 3 verdict, label. Also the plan, unexplained physical events and the arm colours.

## Limitations

- The physical signals are simulator-privileged (replay contacts / RLBench masks): annotation tooling, not deployable.
- One episode per task so far; no ground-truth skill boundaries, so accuracy is judged by review (QA packs).
- A plan skill the demo never performs stays `no_physical_event`; a physical interaction the plan does not mention is
  reported in `unexplained_events`, not added.
