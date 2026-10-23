# Stage 2: event-based fine decomposition

Stage 1 (`docs/Video_language_segment.md`) gives coarse, object-centric actions from a video-language model:
what happened, to which object, by which arm, at roughly what time. Its arm assignment and its step list often
follow the instruction rather than the video (hanging_mug, below). Stage 2 uses physical interaction signals to
place exact boundaries, check the coarse claims, and split each demo into executable primitives and into the two
phases the entry-pose method needs: free-space **transit** (planner) and **manipulation** (VLA).

Code: `src/entry_vla/perception/event_segment.py` (library), `scripts/phase_split/event_phase_split.py` (RoboTwin
CLI), `scripts/robotwin/replay_object_states.py` (simulator signals), `configs/event_segment.yaml`,
`tests/test_event_segment.py`.

## 1. Outputs

Per arm, every frame gets one primitive. Each primitive belongs to one phase.

| Primitive | Phase | Meaning |
|---|---|---|
| `idle` | transit | arm still, before its first or after its last interaction |
| `approach` | transit | free motion toward the next interaction |
| `retreat` | transit | free motion away after an interaction |
| `grasp` | manipulation | closing near the object, through contact, until lift-off |
| `lift` | manipulation | held object leaves its support, until it rose `lift_height` |
| `transport` | manipulation | held object carried (contact stays on) |
| `place` | manipulation | held object within `place_radius` of where it is released |
| `release` | manipulation | gripper opening until the fingers lose the object |
| `push` / `touch` | manipulation | contact without a closed grasp; object moves / does not |
| `unknown` | unknown | the evidence is too weak to decide (never filled in) |

Phase naming: the earlier contact split called the free phase "transition". It is `transit` here because
`transport` (carrying a held object) is a manipulation primitive. One entry frame per manipulation run:
`entry = max(previous manipulation end + 1, manipulation onset − pre_frames)`, as in
`scripts/phase_split/contact_phase_split.py`.

Each segment carries `confidence` in [0, 1], its `candidate` label (before the unknown cut), and the evidence used
(contact, gripper and object sources; rigid-attachment and rotation fractions). The refined Stage 1 actions carry the
matched arm, frames, shift from the coarse times, the primitives they cover, the object's end state, and a status
(`refined`, `arm_corrected`, `unverified`, `unsupported_action`). Interactions no coarse action explains, and
intervals where two arms manipulate at once, are listed separately.

## 2. Signals

Only signals supported by the observations are computed. The availability of each is recorded per run.

| Signal | Definition | RoboTwin replay | RoboTwin HDF5 only | Real robot |
|---|---|---|---|---|
| `distance(t)` | min distance between the posed gripper geometry (hand + both fingers, surface points of their collision shapes) and the target object's surface, **not** TCP-to-object-centre | yes (collision meshes + poses) | no | needs object pose + model, or a depth cloud of the object |
| `contact(t)` | gripper–object contact probability | PhysX contact pairs (oracle) | no | estimated (force/tactile/vision), hence noisy |
| `gripper_event(t)` | closing / opening runs of the aperture | measured finger joints | commanded value only | measured width |
| `relative_motion(t)` | object position in the TCP frame over ±`window` frames: rigid if drift < `rigid_dp`; sliding = contact + object moving + not rigid | yes | no | with object tracking |
| `object_state(t)` | supported (object–support contact), on target (object–other static object, not support), held, free moving, resting elsewhere, rotating | yes | no | only states the sensors observe |

Sources have reliability caps (`EventParams.cap`): simulator contact 1.0, estimated contact or distance-derived
contact 0.8, measured gripper 1.0, commanded gripper 0.7, object pose 1.0, TCP as a proxy for the held object 0.5.

**Distance → contact.** Without a contact signal: p = clip((d_far − d)/(d_far − d_near), 0, 1), with
d_near = 3 mm and d_far = 15 mm. A contact signal takes precedence where it is defined. NaN means missing; it is
never interpolated.

**Hysteresis and persistence.** Contact, closure and object support are Schmitt triggers. A trigger switches on at
the first of `persist_on` consecutive frames with p ≥ `on`, and off at the first of `persist_off` frames with
p ≤ `off`. Defaults: 0.6 / 0.4 / 2 / 2. NaN frames never switch. A one-frame contact dropout during hanging
(frame 343 in hanging_mug) is bridged.

**Gripper events.** Closing and opening are runs of per-frame aperture change beyond `grip_vel`, with gaps
≤ 2 frames bridged (recorders repeat frames). A run counts if its total change is ≥ `open_delta`. Events are
detected on the aperture itself, not inside the contact window. In the hanging_mug replay the fingers close before
they touch (frames 44–50, contact from 51) and finish opening after they lose contact.

**Holding** = contact ∧ closed ∧ (measured aperture > empty closure + `empty_margin`). The last term
distinguishes closing on the object from closing on nothing. It needs a measured width; with a commanded gripper it
is assumed, at lower confidence.

## 3. Labelling, per arm and target object

For each contact interval [c0, c1]:

1. No holding inside: `push` if the object moves (pose available), else `touch`. A push without closure never
   becomes a grasp (test 3).
2. Holding from h0 to h1:
   - The grasp starts at the closing run that ends within `event_gap` frames before c0. The gripper must be within
     `grasp_zone` of the object when that run starts. Otherwise the grasp starts at c0, with no closure evidence.
   - The release starts at the first opening after the gripper's minimum, and ends at max(c1, end of that opening).
   - Inside the held part:
     - lift-off = first held frame off support (support contact off, or object z > grasp z + `lift_dz`);
     - lift = until the rise reaches `lift_height`;
     - place = the final stretch within `place_radius` of the release position;
     - transport = between lift and place.

   Contact stays on throughout, so grasp, lift and transport are separated by object state, not by contact
   (test 2).
3. Free runs between interactions are split at the frame farthest from the object (else farthest from both contact
   positions): `retreat` before the split, `approach` after it. Still frames at the start or end become `idle`.

Without object pose, the TCP stands in for the held object (`ee_proxy`, cap 0.5). Without contact and distance, the
interaction structure cannot be decided, and those segments come out `unknown`.

**Confidence.** A segment's confidence is the minimum, over the evidence it needs, of:
- contact: mean |2p − 1| × cap;
- gripper:
  - for grasp and release, the size of the closing or opening change (change / 0.5, capped) × cap;
  - for held segments, how clearly closed the gripper is;
- object: the source cap.

Below `unknown_conf` (0.3) the label becomes `unknown`. A real contact estimate hovering near 0.5 or missing yields
unknown or low confidence, never a confident grasp (test 4).

## 4. Refining Stage 1

Stage 1 order is more reliable than its times or arms. Refinement is an order-preserving alignment, solved by
dynamic programming over coarse actions × candidate spans.

- **Candidate spans** per action type, on any arm:
  - `pick_up` = grasp…lift;
  - `place` / `hang` / `insert` / `stack` = transport…release;
  - `lift`;
  - `push`-like = the contact interval;
  - `rotate` = held frames inside a rotation episode, i.e. sustained rotation with net change ≥ `rot_net` (15°).
- **Order and reuse.** Spans are ordered by midpoint, so nested spans such as a rotation inside a transport keep
  their place. Each span is used at most once.
- **Costs, in frames:**
  - mean boundary distance to the coarse interval;
  - + `arm_cost` (60) for another arm than stated;
  - + `type_cost` (60) for a `place` ending on a target, or a `hang` / `insert` ending on the support;
  - skipping a coarse action costs max(`skip_cost`, T/2) and leaves it `unverified` with its coarse times.
- **Coherence.** Adjacent same-arm actions share event boundaries (pick-up ends at the lift end, place starts at the
  next frame; test 5). Same-arm overlaps are kept and reported.
- **Concurrent arms.** Arms are labelled independently; concurrent manipulation is listed as cooperative overlap and
  never merged (test 6).
- **Frames.** Stage 1 frames are nearest-PTS mp4 frames. For RoboTwin, replay frame i = pkl frame i = mp4 frame i
  = HDF5 frame i (the HDF5 drops the last frame); the CLI refuses to align if the counts disagree.

## 5. Time bases (RoboTwin)

RoboTwin saves a frame at the start of each motion, every `save_freq` = 15 physics steps of 1/250 s (0.06 s), and at
the end. Frames are therefore irregular and sometimes repeated. The HDF5's `frequency = 15` is `save_freq`, not Hz.
The mp4 is written at a fixed 30 fps, so video seconds ≠ sim seconds: hanging_mug episode 0 is 12.47 s of video and
20.2 s of sim. Stage 2 reports frames, sim time (from the replay's step counter) and video time.

## 6. Signals for RoboTwin demos

The demo HDF5 has TCP poses, the commanded gripper and RGB only. `replay_object_states.py` re-creates the episode
exactly as RoboTwin's collection phase does: same config, seed from `seed.txt`, stored joint paths, no planning, no
rendering. It records at every point RoboTwin saved a frame: sim time, TCP poses, measured finger joints, gripper and
actor poses, PhysX contact pairs (impulse, separation), and surface points of the gripper links' and actors'
collision shapes.

These are oracle simulator signals, for annotation and diagnostics only, never predictor inputs. hanging_mug
episode 0 (seed 4): 374 frames, replayed TCP poses match the HDF5 to 6e-5 mm, gripper values exactly, and the replay
succeeds.

## 7. Acceptance tests

`tests/test_event_segment.py`, synthetic signals with known frames:

| # | Requirement | Test |
|---|---|---|
| 1 | approach → grasp → lift → transport → place → release ordered, non-empty | `test_1_pick_place_ordered_nonempty_segments` |
| 2 | grasp vs transport distinguished while contact stays on | `test_2_transport_distinct_while_contact_stays_on` |
| 3 | push without closure is not a grasp | `test_3_push_without_closure_is_not_grasp` |
| 4 | missing / noisy contact → unknown or low confidence | `test_4_noisy_or_missing_contact_is_not_certain` |
| 5 | shifted coarse times corrected; adjacent actions coherent | `test_5_shifted_coarse_times_snap_to_events_and_stay_coherent` |
| 6 | concurrent arms: independent segments, overlap kept | `test_6_two_arms_concurrent_keep_independent_segments_and_overlap` |

Also covered: wrong-arm correction and unexplained interactions, hysteresis, commanded-gripper confidence cap,
geometry (not origin) distance, closing before contact and opening after it, and order alignment of a left-only
Stage 1 answer on a two-arm demo.

## 8. hanging_mug episode 0 (replay signals)

Fine segments, identical for every Stage 1 input (frames; all confidence 1.0):

- **Left arm:** approach 1–40, grasp 41–61, lift 62–66, transport 67–102, place 103–116 (mug ends supported, middle
  of the table), release 117–127, retreat 128–178, idle to the end.
- **Right arm:** idle 0–152, approach 153–197, grasp 198–221, lift 222–228, transport 229–327, place 328–338 (mug
  ends on the rack), release 339–362, retreat 363–372.

The arms never manipulate at the same time.

Refinement of the Stage 1 answers (coarse frames → refined):

| Stage 1 answer | Result |
|---|---|
| Qwen3.8-27B frames, corrected instruction | pick_up L 0–120 → 41–66; place L 120–195 → 67–127 (supported); pick_up R 210–270 → 198–228; hang R 270–373 → 229–362 (on target); nothing unexplained |
| Qwen3-VL-4B, corrected instruction | same spans; its place (150–180) is matched despite a 50+ frame shift |
| Qwen3.8 / Cosmos 3 frames, original instruction (all left arm, with a rotate) | pick_up and place refined on the left; `rotate` unverified (the mug turns ≤ 3° while the left arm holds it); hang → right arm (`arm_corrected`); the right pick-up reported as unexplained |
| Qwen3-VL-4B, original instruction | rotate → the right arm's real rotation (~90°, frames 221–313, `arm_corrected`); its place then stays unverified (order kept); ambiguous answer, flagged |
| HDF5 only (no replay) | still frames `idle`, every moving frame `unknown` (confidence 0): the commanded gripper and TCP alone do not decide any interaction; all coarse actions `unverified` |

These are agreement checks on one simulated episode, not task success. The thresholds were set from synthetic cases
and checked on this one episode.

## 9. Limitations and next steps

- Real robots: contact must be estimated, and object pose and geometry come from perception, so distance inherits
  depth and mask errors. Real depth is unconfirmed. The pipeline lowers confidence instead of guessing, but the
  caps (0.8 / 0.7 / 0.5) are assumptions to calibrate.
- `place_radius`, `lift_height` and `rot_net` are geometric heuristics. Tasks with long final approaches (insertion)
  may want object-to-target distance instead.
- Supports and targets come from actor names (`table` is the support; other non-ignored actors are targets).
  Articulated objects (drawers) need joint-state signals, which are not implemented.
- One object per arm per run. Multi-object tasks need per-action objects from Stage 1 mapped to actors.
- More episodes and tasks (blocks_ranking_rgb, place_dual_shoes) are needed before using the entry frames for
  training.

## 10. Commands

```
# 1. simulator signals for one RoboTwin episode (server, robotwin env, ~2 s of simulation)
python scripts/robotwin/replay_object_states.py --robotwin-root ext/RoboTwin --task hanging_mug \
    --config demo_robodojo_fr3duo --episode 0 --out data/entry_process/robotwin_states/hanging_mug/episode_0000000
# 2. Stage 2 on a Stage 1 result (robotwin env: numpy, scipy, h5py, matplotlib, cv2)
python scripts/phase_split/event_phase_split.py \
    --coarse data/entry_process/robotwin_coarse/hanging_mug/episode_0000000/qwen38_27b_frames_instr2.json \
    --states data/entry_process/robotwin_states/hanging_mug/episode_0000000 \
    --out data/entry_process/robotwin_fine/hanging_mug/episode_0000000/qwen38_27b_frames_instr2 --clips
```

Outputs: `event_segments.json`, `signals.csv`, `signals.png` (distance, contact, support/target, aperture, labels,
coarse vs refined spans), `fine_clips/` (one labelled mp4 per fine segment) and `refined_clips/` (one per refined
Stage 1 action).
