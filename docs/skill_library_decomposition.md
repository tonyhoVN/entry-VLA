# Splitting two-arm demonstrations into a library of skills

## What this is for

We want to cut each robot demonstration into short, reusable **skills**. A skill is one arm doing one action on one
object, for example "pick up the mug" or "push the box". The skill also includes the free motion that leads to the
action.

Each skill is then cut into **phases**, and each phase says **which policy controls the arm**:

- **VLA** (the learned vision-language-action policy): only the parts where the gripper touches the object, such as
  grasp and lift, lower and release, or push / open / press. Each VLA part starts from an **entry pose**: the pose
  where control passes from the planner to the VLA.
- **Motion planner**: moving with an empty gripper, carrying an object that is already held, and moving away after
  the action.
- **Nobody**: the arm stands still (waiting, holding, or resting at the end).

The resulting library has two uses. During training, the VLA learns only from the VLA parts. At test time, a
planner reads a new long instruction, picks matching skills from the library, and chains them.

All main logic lives in `src/entry_vla/perception/skill_decompose.py`. Below, `sd.` means a function in that file.
We name functions instead of line numbers, because line numbers change with every edit.

## Overview

The method has a preparation step and four stages. Stages 0, 1 and 3 ask a vision-language model (Qwen). Stage 2 uses
no model: it reads what physically happened in the simulator.

| Step | What it uses | Input | Output | Script to run |
|---|---|---|---|---|
| Prep A | robot model (URDF), joint angles, camera poses | one demonstration | one video per arm, with the two arms coloured differently | `scripts/robotwin/make_multiview_video.py --arm-masks` (RoboTwin), `scripts/phase_split/make_rlbench_arm_videos.py --arm-masks` (DualRLBench) |
| Prep B | simulator state | one demonstration | contacts, object poses, gripper opening per frame | `scripts/robotwin/replay_object_states.py` (RoboTwin), `scripts/phase_split/extract_rlbench_signals.py` (DualRLBench) |
| Stage 0 | Qwen, text only | the task instruction | an ordered list of skills (the plan) | `scripts/phase_split/skill_segment.py` |
| Stage 1 | Qwen, video | the plan + the two arm videos | a rough start and end time for each skill, and which arm does it | `scripts/phase_split/skill_segment.py` |
| Stage 2 | simulator signals | Stage 1 result + Prep B signals | exact skill boundaries, phases, who controls each phase, poses | `scripts/phase_split/skill_refine.py` |
| Stage 3 | Qwen, video | Stage 2 skills + the arm videos | a yes / no check of each skill and a final label | `scripts/phase_split/skill_refine.py --verify` |
| Review | Claude agents or people | Stage 2 and 3 output | pictures for checking by eye | `scripts/phase_split/skill_qa_pack.py` |

- **One command for all steps:** `scripts/phase_split/run_skill_library.sh robotwin|rlbench <tasks>` (one episode,
  `EP`). For many RoboTwin episodes: `scripts/phase_split/run_skill_library_batch.sh <tasks>` with `EPS=all`. It can
  wait for a data collection to finish (`WAIT_LOG`), starts the model server, sends `JOBS` episodes to it at once,
  skips finished episodes, and prints a label count per task (`scripts/phase_split/skill_library_summary.py`).
- **Settings:** `configs/skill_library.yaml`. Model server settings are in `configs/video_segment.yaml`, contact and
  grasp detection in `configs/event_segment.yaml`, and arm colours in `configs/arm_masks.yaml`.
- **Tests:** `tests/test_skill_decompose.py`.

Where the files are written (on the server, under `data/entry_process/`), using hanging_mug episode 0 as the example:

| What | Path |
|---|---|
| Arm videos (Stage 1 input) | `robotwin_views_masked/hanging_mug/episode_0000000/arm_left.mp4`, `arm_right.mp4` (DualRLBench: `rlbench_views_masked/<task>/episode0/`) |
| Simulator signals | `robotwin_states/hanging_mug/episode_0000000/` (DualRLBench: `rlbench_signals/<task>/episode0/`) |
| Stages 0 and 1 | `skill_coarse/hanging_mug/episode_0000000/qwen38_skill_v1.json` |
| Stages 2 and 3 | `skill_library/hanging_mug/episode_0000000/qwen38_skill_v1/`: `skill_library.json`, `verification.json`, `skill_clips/`, `contact_sheet.png`, `timeline.png` |
| Review pictures | `skill_qa/hanging_mug/` |

## Preparation A: one coloured video per arm

**Why.** The two arms look the same. Without help, the video model often mixes them up. We therefore paint each arm in
its own see-through colour: **left arm magenta, right arm yellow**. The hand, fingers and wrist camera are not
painted, so the model can still see the grasp clearly.

**Input.**
- RoboTwin: the demonstration file (HDF5) with camera images, camera intrinsics and poses for every frame, arm joint
  angles and finger joint angles; the robot model file (fr3-duo URDF) and the robot base pose.
- DualRLBench: the episode folder (front camera and the two wrist cameras), plus `kinematics.npz` written by
  `scripts/phase_split/export_rlbench_kinematics.py` (joint angles, finger values, camera intrinsics and poses, and depth
  if present), plus `duo_layout.json` (where the arms' rail sits).

**Output.** For each arm, a video `arm_<arm>.mp4`. Each frame puts the fixed camera (HEAD or FRONT) next to **that
arm's own wrist camera**. A small file `arm_<arm>.json` sits next to the video. Its `camera_context` text tells the
model which colour is the arm being asked about. We also write `wrist_<arm>.mp4` (wrist camera only).

**How.** From the joint angles we compute where every arm link is (forward kinematics). We then project the link
shapes into the camera image and fill them with colour, drawing far parts first and near parts last. When depth is
available, parts hidden behind objects are not painted.

**Code.**
- Robot model, link poses and link shapes: `src/entry_vla/geometry/urdf.py` (`Urdf.fk`, `Urdf.geometry`,
  `load_geometry`).
- Drawing the masks: `src/entry_vla/perception/arm_masks.py`, `ArmMaskRenderer.render`. Blending the colour into the
  image: `overlay`. Reading settings, mapping joints, and checking that the computed gripper position matches the
  recorded one: `ArmTint`.
- RoboTwin version: `scripts/robotwin/make_multiview_video.py`, `robotwin_tint`. Camera text: `arm_context`,
  `tint_text`.
- DualRLBench version: `scripts/phase_split/make_rlbench_arm_videos.py`, `rlbench_tint`.

## Stage 0: make a plan from the instruction (text only)

**Input.** The task instruction. RoboTwin: the first `seen` entry of `instruction/<episode>.json`. DualRLBench: the
first entry of `instructions` in `signals.json`.

**Output.** `plan.skills` in the Stage 1 file: an ordered list of skills. Each entry has an id, the skill name, its
type, the arm, the object, the target, and a short instruction for the VLA.

**How.** The model may only use skill names from a fixed list. Each skill name belongs to a **type**. The type decides
two things: which physical evidence Stage 2 looks for, and which phases the skill gets.

| Type | Skill names | Phases (who controls them) |
|---|---|---|
| grasp | pick_up | move to the object (planner) → grasp: last approach, close, lift (VLA) |
| place | place, hang, insert, stack | carry the object (planner) → place: lower, release (VLA) → move away (planner) |
| contact | push, pull, press, open, close, rotate, slide, wipe, flip | move to the object (planner) → act on it (VLA) → move away (planner) |
| handover | handover (needs both arms) | giving arm: like place (release into the other hand); taking arm: like grasp |
| held | a contact skill done with an object already in the hand, i.e. tool use | carry (planner) → act with the tool (VLA) → carry (planner) |

Rules for the arm field:
- `left` or `right` only when the instruction names the arm.
- `both` when the step needs both arms on the same object at the same time, such as lifting a pot by its two handles.
- `any` otherwise.

Other rules:
- Passing an object from one arm to the other is always a `handover` skill, done by both arms.
- If a place step has no earlier pick-up (or handover) of the same object, a pick-up is added before it.
- Opening or closing a lid or door counts as one skill, even when the gripper grasps a handle to do it.
- Using a held object as a tool: the object is the tool and the target is what it acts on, for example press, object
  "hammer", target "block".

**Code** (`sd.`).
- List of skill names and who controls each phase: `SKILLS`, `EXECUTOR`.
- The question sent to the model: `PLAN_PROMPT`.
- Calling the model, with retries: `plan_skills`.
- Checking the answer, adding missing pick-ups, giving ids: `validate_plan`. Setting the type `held` for tool use:
  `assign_kinds`.
- Command line: `scripts/phase_split/skill_segment.py`, `main`. The flag `--plan-only` stops after this stage.

## Stage 1: rough timing per arm (video model)

**Input.** The plan from Stage 0, and for each arm its coloured video and camera text. We send 3 frames per second (at
most 64 frames, longer side 960 px), each labelled with its real time.

**Output.** The file `skill_coarse/<task>/<episode>/qwen38_skill_v1.json`, which contains:
- `per_arm.<arm>`: the model's answer for that arm. For every plan skill it says whether this arm did it, with start
  and end time and the visual reason. Actions the plan does not mention are listed under `unplanned`. Raw answers are
  kept in `metadata.attempts`.
- `skills`: the plan skills with the arm chosen and a rough start and end frame.

**How.**
- **One question per arm.** The model first describes what this arm does over time. It then says, for every plan
  skill, whether this arm does it and when. A skill starts when the arm starts moving toward the object. A pick-up ends
  when the object is lifted. A place ends after the release and the move away.
- **Choosing the arm.**
  - If only one arm says it did the skill, that arm gets it, even when the instruction names the other arm. Generated
    instructions often name the wrong arm.
  - If both arms or neither say so, we use the arm named in the instruction.
  - If the instruction names no arm either, Stage 2 decides.
- **Two-arm skills.** A `both` skill or a handover becomes one record per arm, for example `S2.left` and `S2.right`.
  Both records point back to `S2` (field `parent`) and are marked `dual`.
- **No gaps.** For each arm, the skills must cover the whole video in plan order. A boundary between two skills is put
  halfway between the model's end of one skill and its start of the next. Missing times are filled in, and boundaries
  are kept in time order.

**Code** (`sd.`).
- The question sent to the model: `SEGMENT_PROMPT`. Writing the plan into the question: `plan_text`.
- Calling the model: `segment_arm`. Checking its answer: `validate_arm_answer`.
- Choosing the arm, splitting two-arm skills, covering the video without gaps: `merge_arms`, `tile`.

## Stage 2: exact boundaries and phases (simulator signals, no model)

The video model's times are rough and sometimes wrong. Stage 2 fixes them using what physically happened in the
simulator: when the fingers touched an object, closed on it, lifted it and let go.

**Input.** The Stage 1 file and the simulator signals.
- **RoboTwin.** We replay the recorded joint motion in the simulator and record, for every frame:
  - contacts between gripper and objects;
  - object poses, including moving parts of objects such as the pot, laptop lid, microwave door and switch lever;
  - finger joint values and the commanded gripper value;
  - object shapes and the time.

  Rules for what counts:
  - An object is a candidate if it moves more than 1 cm or turns more than 10°. If no object moves, every object
    except the table is a candidate.
  - Grasps are also read from the gripper command. Wide objects (bottles, bread) barely change the measured finger
    opening.
  - If an arm never touches an object but comes within 6 mm of it, we count that as a touch. Some RoboTwin "press"
    tasks succeed without real contact. The same 6 mm rule holds between a held object and a target: the hammer
    stops about 4 mm above the block.
  - Objects of the same kind are told apart by size. For example, of three blocks the biggest also answers to "large",
    the smallest to "small" and the other to "medium" (from each object's shape, when sizes differ by at least 10 %).
- **DualRLBench.** `extract_rlbench_signals.py` gives each object's centre (from depth and object masks), the
  hand-to-object distance, finger contact force and finger opening.

**Output.**
- `skill_library.json`: one record per skill (see the last section).
- `timeline.png`: a picture of the result (see "How to read timeline.png").
- `contact_sheet.png`: one row of frames per skill.
- `skill_clips/<id>_<skill>.mp4`: one clip per skill, with the phase and its controller written on every frame.

**How.**

1. **Find physical events.** A labeller (see `docs/event_base_segment.md`) marks each arm's frames as approach, grasp,
   lift, carry, place, release, move away, push or touch. Each time an arm handles one object, we create:
   - a **contact** event covering the whole time the arm handles it;
   - if the gripper closed on the object, also a **grasp** event (from closing until the lift ends) and a **place**
     event (from lowering until release).

2. **Match plan skills to events.**
   - **Groups.** Some skills must be matched together:
     - **pick-and-place**: a pick-up and the place of the same object that follows it share one grasp event;
     - **two-arm skill**: needs one event per arm on the same object, starting within 2 s of each other or overlapping;
     - **handover**: needs the giving arm's place event and the taking arm's grasp event on the same object;
     - **single**: any one event of the skill's type.
   - **Search.** We search for the lowest-cost matching (dynamic programming). The search keeps the plan order and
     never lets one arm's events overlap. Skills on different arms may happen at the same time.
   - **Cost.** The cost grows with:
     - the distance from Stage 1's rough time;
     - using an arm that Stage 1 or the instruction did not choose;
     - the wrong object;
     - events only 1–2 frames long;
     - a place that ends on the wrong kind of surface: "put it on the table" should end with the object only on the
       table, and "hang it on the rack" should end with the object touching the rack.
   - **No match.** A skill with no matching event keeps the status `no_physical_event`.
   - **Two-arm skills the plan missed** (`sd.promote_dual`). The plan may give a skill to one arm while the other arm
     also handles the same object at the same time, as in a joint lift. Such a skill becomes a two-arm skill. The extra
     record has status `physical_partner` and `dual_source` = physical.
   - **Handovers found from physics** (`sd.detect_handovers`). We call it a handover when all of these hold:
     - one arm releases an object while the other arm has already closed on it;
     - the giving arm held it alone before;
     - the taking arm keeps it after the release.

     Handover events are kept for handover skills only. A handover that the plan lacks is added as a new two-arm skill
     `H1`, `H2`, …. Timing:
     - for the giving arm, the VLA phase starts when the other arm starts to close (before that it is just holding);
     - for the taking arm, the VLA phase ends when the giving arm lets go.
   - **Tool use** (type `held`). Examples are hitting with a hammer, stamping with a seal or shaking a bottle. The
     skill is matched to the time between lifting and releasing the tool. When the tool touches a target, it is
     narrowed to that contact. Rotate and flip also need the object to really turn. The pick-up, its tool-use skills
     and its place stay one group.
     - A strike moves down like a place, so the labeller may call it "place". If the tool touches no target before
       that stretch, the contact is searched up to the end of the interaction. Such a late contact may be used by a
       tool-use skill, but not by rotate / flip and not before a planned place (it would be the place itself).
     - The plan may name the target instead of the tool ("beat the block with the hammer"). A contact skill whose
       command names a held object after "with" is treated as tool use with that object (`sd.assign_kinds`).
   - **Steps done out of order.** Demonstrations sometimes do steps in a different order than the instruction. Skills
     that the ordered search could not match get a second chance. This second pass ignores Stage 1's times and takes
     free events of the right type. Such skills are marked `out_of_plan_order`.

3. **Set skill boundaries.** For each arm, a pick-up followed by a place of the same object is cut right after the
   lift. Other skills end after the arm moves away. The first skill starts at frame 0 and the last one ends at the last
   frame.

4. **Cut each skill into phases**, following the table in Stage 0.
   - **Where the VLA starts (entry pose).** Motion planners usually stop briefly at a "ready" pose just before
     grasping or placing. We use this stop.
     - **Pause rule.** The entry is the last pause (speed below 2 cm/s) found 0.3–2.5 s before the event. The arm must
       have moved before the pause, and the pause must be within 15 cm of where the event happens.
     - **Fallback rule.** If there is no such pause, the entry is the earlier of two times: when the arm starts its
       final slow-down, and 0.75 s before the event.
     - **Grasp and contact.** The entry must also come before the gripper gets closer than 3 cm to the object. For a
       contact skill, it must also come before any gripper closing that is under way.
     - The rule used is saved in `entry_rule`.
   - **Where the VLA ends.**
     - pick-up: when the gripper has risen 4 cm;
     - place: after the fingers have opened;
     - contact: when contact ends.
   - **Standing still.** If the arm stays still (below 2 cm/s) for at least 0.4 s inside a planner phase, that time
     becomes `wait` (empty gripper), `hold` (object in hand) or `rest` (until the end). Nobody controls these.
   - **End of the episode.** A last piece of at most 0.75 s, in which the arm moves less than 3 cm, is added to the VLA
     phase and marked `ends_at_episode_end`. If the gripper still holds the object at that point, the place is marked
     `incomplete`.
   - **Poses.** Every phase stores:
     - the gripper tip pose at its start and end (world frame, quaternion order w, x, y, z);
     - whether an object is held at its start and end.

     The planner's goal is the phase's end pose. The VLA entry pose is the start of the VLA phase.

5. **Fill every frame of both arms.** Frames outside any skill are `idle` (arm still) or `reposition` (arm moving
   without handling an object).

6. **One arm or two arms.** In a frame, an arm is *busy* when it touches or holds an object. Each frame gets one label:

   | Label | Meaning |
   |---|---|
   | `single` | only this arm is busy |
   | `dual_same_object` | both arms are on the same object, e.g. a joint lift or carry, or the moment of a handover |
   | `dual_parallel` | both arms are busy at once, on different objects |
   | `none` | no arm is busy |

   What gets these labels:
   - every phase gets the most common label in it and the share of two-arm frames;
   - every skill gets the label of its VLA phase;
   - the episode gets a list of stretches, under `coordination_segments`.

   `bimanual_skills` lists each two-arm skill once. It gives:
   - the arms taking part and their roles (giver or taker for a handover);
   - each arm's entry pose and the frames;
   - the coordination label;
   - one label for the group, which is `accepted` only if both arms' records are.

**Code.**
- Loading the signals: `scripts/phase_split/event_phase_split.py`, `signals_from_states` (RoboTwin),
  `signals_from_cache` (DualRLBench).
- Labelling frames and finding contacts: `src/entry_vla/perception/event_segment.py`, `label_arm_multi`,
  `_object_interactions`, `gripper_events`. Matching the plan's object name to a simulator object: `match_object`.
- Building events: `sd.physical_events`.
- Matching skills to events: `sd.skill_units`, `sd.match_skills`, cost `sd._cost`. Two-arm skills the plan missed:
  `sd.promote_dual`. Handovers: `sd.detect_handovers`.
- One arm or two arms: `sd.coordination`. Two-arm groups: the end of `sd.refine_skills`.
- Boundaries, lift end, phases, poses, flags: `sd.refine_skills`.
- Entry pose: `sd.choose_entry`. Gripper speed: `sd.tcp_speed`.
- Phase layout and end-of-episode rule: `sd.skill_phases`. Standing still: `sd._split_still`.
- Labels for every frame: `sd.arm_timeline`.
- Command line, files and pictures: `scripts/phase_split/skill_refine.py`, `main`, `write_clips`, `contact_sheet`,
  `timeline`.

## Stage 3: check each skill (video model)

**Input.** For each matched skill: its arm, skill name, object and time span, plus the same coloured arm videos and
camera text as Stage 1.

**Output.** `verification.json` holds every question and raw answer. For each skill, `skill_library.json` also stores:
- `stage3`: the check result;
- `stage3_support`: what supported the skill, one of `claim`, `describe` or `none`;
- `label`: the final label.

**How.**
- **The clip.** The model sees the skill's clip, extended by 0.25 s on each side, at most 16 frames.
- **Three questions.**
  1. Describe what this arm does, and what the other arm does.
  2. Answer yes / no / unclear to a statement such as "The arm carrying the WRIST camera picks up the mug."
  3. Answer the same kind of question for things that should be false: the opposite action, or the same statement
     about the other arm when that arm is free. These catch a model that says "yes" to everything.
- **Support.**
  - `claim`: the model says yes to the statement and no to every false statement.
  - `describe`: the model's own description of this arm names the skill or a word with the same meaning (for example,
    "push" for "close"), and it rejects every false statement.
- **Final label.**
  - `accepted`: matched to a physical event, supported, event confidence at least 0.8, and not `incomplete`.
  - `needs_review`: matched to a physical event, but not all of the above.
  - `no_physical_event`: only Stage 1 found it.

**Code.**
- Questions and answers: `src/entry_vla/perception/segment_verify.py`, `verify_items`. Question texts:
  `DESCRIBE_ARM_PROMPT`, `CLAIM_PROMPT`. Statement text: `claim_text`.
- Words with the same meaning: `sd.EQUIVALENT`.
- Building the questions, deciding support and labels: `scripts/phase_split/skill_refine.py`, `main` (the
  `if a.verify:` block and the label loop after it).

## How to read timeline.png

`timeline.png` (drawn by `timeline` in `skill_refine.py`) shows one episode from left (first frame) to right (last
frame). The left arm is in the top panel and the right arm in the bottom panel. Each panel has three rows.

- **Top thin row: what physically happens**, straight from the simulator, before any skill logic.
  - Light grey: the gripper does not touch an object (still, moving, approaching or moving away).
  - Dark grey: the gripper handles an object, from first touch or grasp until release.
- **Narrow strip below it: two-arm work**, drawn in both panels.
  - Purple: both arms on the same object (joint lift, handover).
  - Green: both arms busy with different objects at the same time.
  - Empty: one arm or none.
- **Tall bottom row: the skill phases**, which are the final result.
  - A black vertical line with a label such as "S1 pick_up" marks where a skill starts. The skill lasts until the next
    line or the end.
  - The colour gives the phase and who controls it:

| Colour | Phase | Controlled by |
|---|---|---|
| light blue | travel: empty gripper moves to the object | motion planner |
| yellow | carry: moves with the object in hand | motion planner |
| steel blue | retreat: moves away after release or contact | motion planner |
| orange | grasp: last approach, close, lift | VLA |
| green | place: lower, release | VLA |
| red | manipulate: push, press, open, close, … | VLA |
| light grey | wait: still, empty gripper | nobody |
| medium grey | hold: still, object in hand | nobody |
| almost white | rest: still until the episode ends | nobody |

An arm with no skills has no bottom row. Its still and moving frames are listed in `arm_timelines` in
`skill_library.json`.

### Example: hanging_mug, episode 0 (374 frames, 0.06 s per frame, about 22 s)

![hanging_mug timeline](figures/hanging_mug_ep0_timeline.png)

**Left arm (top panel): S1 picks up the mug, then S3 puts it down on the table.**

- Frames 0–20, travel: the arm moves to the ready pose above the mug (planner).
- Frames 21–67, grasp: the VLA takes over at the pause in the ready pose. The top row turns dark grey at about frame
  41, when the fingers touch the mug. So the VLA starts about 1.2 s before contact.
- Frame 68: S3 starts, once the mug is 4 cm up. Frames 68–97, carry: the planner moves the mug above the table.
- Frames 98–135, place: the VLA lowers and releases the mug. The dark grey ends at about frame 128 (release). The
  phase also includes the fingers opening, until frame 135.
- Frames 136–177, retreat. Frames 178–373, rest: the left arm is done and stays still.

**Right arm (bottom panel): S4 picks the mug up from the table, then S5 hangs it on the rack.**

- Frames 0–153, wait: the right arm stays still while the left arm works.
- Frames 154–174, travel. Frames 175–234, grasp: the second pick-up. Contact (dark grey) starts at about frame 198.
- Frame 235: S5 starts. Frames 235–259, carry. Frames 260–266, a short hold (arm still with the mug in hand). Frames
  267–318, carry to the rack.
- Frames 319–362, place: the VLA hangs the mug. The dark grey ends at frame 362 (release). Frames 363–373, retreat
  until the end.

**What the picture does not show.**
- The plan's step S2 "rotate" came from the instruction. It has no physical event in this run, so it has no phases.
  In later runs it is matched to measured rotation of the mug; a reviewer was unsure about this.
- The instruction says "left arm" for every step. The picture puts the second pick-up and the hang on the right arm,
  which is what the video shows.

## Review pictures

**Input.** `skill_library.json` and the arm videos.

**Output.** In `skill_qa/<task>/`:
- `overview_<arm>.png`: 16 evenly spaced frames of each arm's video;
- `contact_sheet.png`: one row of frames per skill;
- `boundaries.png`: frames b−6, b−3, b, b+3 and b+6 around every phase start b;
- `summary.json`: skills, phases, flags and per-frame labels.

**Code.** `scripts/phase_split/skill_qa_pack.py`, `main`.

## What a library record contains (skill_library.json)

**Top level.**
- `instruction`, `plan`, `skills`;
- `arm_timelines` (labels for every frame), `bimanual_skills`, `coordination_segments`;
- `unexplained_events` (physical events no skill used), `physical_events`;
- `arm_colors`, `stage3` (summary), `executors`, `signals` (where the signals came from).

**Per skill.**
- **What:** `id`, `skill`, `kind` (type), `arm`, `object`, `object_actor` (simulator object), `target`,
  `vla_instruction`.
- **Status:** `status`, one of:
  - `grounded`: matched to a physical event;
  - `arm_corrected`: matched, with the arm changed from the instruction;
  - `arm_resolved`: matched, with the arm chosen in Stage 2;
  - `no_physical_event`: not matched.
- **When:** `start_frame` / `end_frame` and times.
- **Phases:** a list, each with the phase name, who controls it, start and end frame and time, gripper tip pose, and
  `holding_start` / `holding_end`.
- **Entry pose:** `entry` (frame, time, gripper tip pose) and `entry_rule`.
- **Flags:** `ends_at_episode_end`, `incomplete`, `out_of_plan_order`.
- **Two-arm fields:** `parent`, `dual`, `dual_source`, `role`, `coordination`.
- **Evidence:** `event` (the matched physical event), `claims` (Stage 1 answers), `stage3`, `stage3_support`, `label`,
  `confidence`.

## LIBERO demonstrations (one arm)

LIBERO uses one Panda arm. The pipeline treats it as the arm called "right" and runs the same stages with that arm
only.

- **Replay** (`scripts/libero/replay_libero_states.py`, run in the LIBERO env). LIBERO stores the full MuJoCo state of
  every frame. We set each stored state (no physics is stepped) and record the same signals as for RoboTwin:
  - contacts between gripper parts and objects, and between objects;
  - the pose of every object, with moving parts (drawers, doors, stove knobs) as separate objects;
  - finger openings, the gripper command from the recorded action, and the gripper tip pose.

  Both cameras are re-rendered at 512 px, because LIBERO's saved images are only 128 px. The stored model file names
  asset paths of the machine that recorded the demo, so they are rewritten to the local install first.
- **Video** (`scripts/libero/make_libero_arm_video.py`): AGENTVIEW next to WRIST. There is no colour overlay, since
  there is only one arm, and the camera text says so.
- **Stages 0–3**: the plan prompt says the robot has one arm, and every skill goes to it. Stage 2, the timeline and
  the Stage 3 check use only the arms that exist.
- **Run**: `scripts/phase_split/run_skill_library.sh libero <suite>/<task>`. For a whole collection:
  `scripts/phase_split/run_skill_library_libero_batch.sh`, which can wait for `ALL_DONE` in the collection log.
  Outputs are under `<suite>__<task>/demo_0/`.

## Review by Claude agents (2026-10-25, 13 episodes)

Several Claude agents checked the review pictures in parallel, over three rounds.

- **Plans and arms:** correct in all 13 tasks. In hanging_mug the generated instruction names the wrong arm; Stage 2
  moved the second pick-up and the hang to the right arm.
- **Labels:** the reviewers confirmed every `accepted` skill. All `needs_review` skills were real skills that Stage 3
  failed to confirm.
- **Changes made because of the reviews:**
  - the entry rules (pause, slow-down, 3 cm distance, closing gripper);
  - ending a grasp at a 4 cm lift;
  - still holds;
  - the end-of-episode rule;
  - labels for frames where an arm has no skill;
  - support from the model's own description.

## Limitations

- **Annotation only.** Stage 2 uses simulator-only information (contacts from replay, RLBench object masks). It is a
  labelling tool and cannot run on the real robot.
- **No ground truth.** So far there is one episode per task, and no hand-labelled skill boundaries. Accuracy is judged
  by review only.
- **Plan and demo disagree.** A plan skill that the demonstration never performs stays `no_physical_event`. A physical
  action that the plan does not mention is listed in `unexplained_events`; it is not turned into a skill. The one
  exception is handovers, which are added as `H1`, `H2`, ….
- **Stage 3 is weak.** It often fails to confirm real skills. Read `needs_review` as "probably right, check by eye".
