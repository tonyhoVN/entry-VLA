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

## 3. Phase-split algorithm

`label_arm(arm, object, params)` in `event_segment.py` runs once per arm, against that arm's target object. Every
frame first gets exactly one primitive. The phases follow from the primitives, and the entry frames from the phases.
The arm's segments never depend on the other arm or on Stage 1; Stage 1 is used only afterwards, in section 4.

### 3.0 Notation

| Symbol | Meaning |
|---|---|
| t = 0 … T−1 | data frames; [a, b] includes both ends, [a, b) excludes b |
| p_c(t) | gripper–object contact probability (step 1) |
| d(t) | gripper geometry ↔ object surface distance (m) |
| g(t) | normalised aperture, 1 = open; g_empty = aperture of an empty full closure |
| x_O(t), R_O(t) | object position / rotation (world); x_E(t), R_E(t) TCP pose |
| C, G, H | binary contact, closed, holding states (step 2) |
| S, A | object on its support (table), object on a target (rack) |
| Δ_w f(t) | ‖f(t+w) − f(t−w)‖ with indices clamped to [0, T−1], w = `window` = 2 |

Default parameter values are in `configs/event_segment.yaml`; names below are the `EventParams` fields.

### 3.1 Step 1: per-frame evidence

Contact probability, in priority order:
1. the contact signal where defined (simulator flag 0/1, or a real estimate);
2. else, where the distance is defined, `p_c = clip((d_far − d) / (d_far − d_near), 0, 1)`
   (d_near = 3 mm, d_far = 15 mm);
3. else NaN.

Each frame also gets an evidence strength `m_c(t) = |2 p_c − 1| × cap(source)`, with NaN counted as 0. So a
certain "no contact" counts as much as a certain contact, and a value near 0.5 counts as nothing.

Gripper strength: `m_g(t) = clip(2 |2 g − 1|, 0, 1) × cap(gripper source)`.

`cap(source)` is a fixed reliability ceiling for each kind of evidence source (`EventParams.cap`). It is the most
that source can contribute to a confidence, however clear its signal. The values are set by hand, not calibrated:

| Source | cap | Why |
|---|---|---|
| `sim_contact` | 1.0 | simulator contact pairs are exact |
| `estimated_contact` | 0.8 | real force / tactile / vision estimate |
| `distance` | 0.8 | point-sampled geometry; contact inferred from proximity |
| `none` | 0.0 | no contact evidence at all |
| `measured_gripper` | 1.0 | finger joints / width as reached |
| `commanded_gripper` | 0.7 | drive target only: cannot tell closing on the object from closing on nothing |
| `object_pose` | 1.0 | tracked object pose |
| `ee_proxy` | 0.5 | TCP standing in for the held object |
| `no_object` | 0.3 | no object information |

The first factor of m_c and m_g says how clear the signal is at that frame. The cap says how far that source can be
trusted.

### 3.2 Step 2: binary states

Every probability is turned into a state with a Schmitt trigger plus persistence. The state switches on at the
first of `n_on` consecutive frames with p ≥ `on`, and off at the first of `n_off` consecutive frames with p ≤ `off`;
otherwise it keeps its value. NaN frames never cause a switch.

| State | Input | on / off | n_on / n_off |
|---|---|---|---|
| C contact | p_c | 0.6 / 0.4 | 2 / 2 |
| G closed | 1 − g | 1 − 0.45 / 1 − 0.55 (closed when g ≤ 0.45, open again when g ≥ 0.55) | 1 / 1 |
| S supported | object–support contact | 0.6 / 0.4 | 2 / 2 |
| A on target | object–target contact | 0.6 / 0.4 | 2 / 2 |

Derived states:
- **On object** = g > g_empty + `empty_margin`: the closed fingers are blocked by the object, not closed on
  nothing. This needs a measured aperture; with a commanded gripper it is assumed true.
- **Holding** H = C ∧ G ∧ on-object.
- **Moving** M = Δ_w x_O > `move_eps` (3 mm), with object pose only.
- **Rigid** = Δ_w (R_Eᵀ (x_O − x_E)) < `rigid_dp` (5 mm), i.e. the object is still in the TCP frame. This is
  reported as evidence only. `rigid_dr` is not used yet.
- **Rotation episodes:** frames where the windowed angle between R_O(t−w) and R_O(t+w) exceeds `rot_eps`
  (0.05 rad). Runs separated by ≤ `event_gap` frames are merged. A run is kept only if the object turns by
  ≥ `rot_net` (15°) from its orientation at the run start.

### 3.3 Step 3: gripper events

Gripper events come from the aperture alone, independently of contact.
1. Let dg(t) = g(t+1) − g(t). A frame is closing where dg < −`grip_vel` (0.005), and opening where
   dg > `grip_vel`.
2. Runs separated by ≤ 2 frames are merged. Recorders repeat frames, which gives dg = 0 inside a real motion.
3. A run counts only if its total change is ≥ `open_delta` (0.05).
4. A run [a, b] is reported with a = first frame showing the change and b = first frame at the new level.

### 3.4 Step 4: interactions

For each contact run [c0, c1] of C, in time order. `prev_end` is the last frame of the previous interaction, −1 at
the start.

**4a. Non-prehensile.** H is never true inside [c0, c1].
- Label [c0, c1] `push` if the object moves anywhere inside (M), else `touch`.
- Without object pose it is always `touch`, and its confidence is limited by the object cap.
- A closed gripper is required for every grasp label, so a push can never become a grasp (test 3).

**4b. Prehensile.** H holds on frames h0 … h1 inside [c0, c1].
- **Full closure:** k_min = argmin of g over [h0, h1], the frame where the fingers are fully closed on the object.
- **Grasp start s0.** Start from s0 = c0. Every closing run [a, b] that satisfies all of the following moves s0 to
  min(s0, a):
  - a ≤ c0 + 1 (the run starts before or at contact);
  - b ≥ c0 − `event_gap` (it ends at most 10 frames before contact);
  - a > prev_end (it does not belong to the previous interaction);
  - d(a − 1) ≤ `grasp_zone` (5 cm) when the distance is known.

  The fingers usually close before they touch. A closing that starts far from the object, such as pre-shaping
  during transit, is not part of the grasp.
- **Release.**
  - The opening run is the first [a, b] with k_min < a ≤ c1 + `event_gap`.
  - Release onset r = min(a, h1 + 1); interaction end e0 = max(c1, b), because the fingers often still touch the
    object after they finish opening.
  - With no opening run: r = h1 + 1 and e0 = c1.
- **Labels:** [s0, r) = `grasp` and [r, e0] = `release`. Frames [s0, e0] are marked as interaction, and
  prev_end = e0.

### 3.5 Step 5: the held part (inside [c0, r))

The held part is split by the object's state, not by contact, which stays on throughout (test 2). Here z is the
object height, or the TCP height when there is no object pose (the `ee_proxy` case, cap 0.5).

1. **Lift-off** l0 = the first frame in [c0, r) with H true and off support.
   - Off support means S false when a support signal exists; otherwise z(t) > z(c0) + `lift_dz` (1 cm).
   - With no lift-off, the whole held part stays `grasp`: the object was grasped and released without leaving its
     support.
2. **Lift end** l1 = the first frame in [l0, r) with z(t) − z(c0) ≥ `lift_height` (3 cm); l1 = r if the object
   never rises that much.
3. **Place start.** x_rel = x_O(r − 1), the object's position just before release. Walking backwards from r − 1,
   extend the stretch while ‖x_O(t) − x_rel‖ ≤ `place_radius` (5 cm). p0 is the first frame of that final
   stretch, never earlier than l1.
4. **Labels:** [l0, l1) = `lift`, [l1, p0) = `transport`, [p0, r) = `place`. Frames [s0, l0) keep `grasp`.

Place therefore ends at release onset, and its end state (supported, on target, unknown) is read from S and A just
after the interaction. This is what separates `place` from `hang` in section 4.

### 3.6 Step 6: free motion (frames not in any interaction)

Each maximal run [s, e] of non-interaction frames is classified by its neighbours:

| Interaction before | Interaction after | Label |
|---|---|---|
| yes | yes | `retreat` on [s, k), `approach` on [k, e] |
| no | yes | `approach` |
| yes | no | `retreat` |
| no | no | `approach` (undecided; it falls to `unknown` in step 7 because it has no contact evidence) |

The split k is the frame of maximum distance to the object. Without a distance, k is the frame farthest from both
contact positions, i.e. the maximum of min(‖x_E(t) − x_E(s−1)‖, ‖x_E(t) − x_E(e+1)‖).

Still frames (Δ_w x_E < `idle_eps`, 2 mm) at the start of a run with no interaction before it, and at the end of a
run with no interaction after it, become `idle`. Idle needs no contact evidence, because a still TCP is observed
directly.

### 3.7 Step 7: confidence and `unknown`

Consecutive equal labels form segments. A segment's confidence is the minimum of the evidence terms its label
needs:

| Label | Evidence terms |
|---|---|
| idle | none (confidence 1) |
| approach, retreat, touch | contact: mean of m_c over the segment |
| grasp, release | contact; gripper = clip(Δg / (2 · `open_delta`), 0, 1) × cap(gripper), where Δg is the total change of the closing (grasp) or opening (release) events that start inside the segment |
| lift, transport, place | contact; gripper = mean of m_g; object = cap(object source) |
| push | contact; object |

A segment with confidence < `unknown_conf` (0.3) is relabelled `unknown`; its original label is kept as
`candidate`. Consequences:
- Missing contact gives m_c = 0, so approach, grasp etc. become unknown.
- A real estimate hovering near 0.5 gives m_c ≈ 0, with the same result (test 4).
- A closed gripper that arrives at the object without a nearby closing has Δg ≈ 0, so its grasp becomes unknown.

### 3.8 Step 8: phases and entry frames

- Each label maps to a phase: idle, approach and retreat → `transit`; grasp through touch → `manipulation`;
  unknown → `unknown`.
- Each maximal manipulation run [m0, m1] is one manipulation episode, the VLA's part. Its entry frame is
  `max(previous m1 + 1, m0 − pre_frames)` with `pre_frames` = 5, as in the earlier contact split.
- The transit before m0 is the planner's part.

### 3.9 Pseudocode

```
label_arm(arm, obj):
    p_c, m_c   = contact_evidence(arm)                      # 3.1
    C, G       = hyst(p_c), hyst(1 - g)                     # 3.2
    H          = C & G & (g > g_empty + empty_margin)
    S, A, M    = hyst(support), hyst(target), moving(x_O)
    closing, opening = gripper_events(g)                    # 3.3
    labels = unknown; prev_end = -1
    for [c0, c1] in runs(C):                                # 3.4
        if not any(H[c0..c1]): labels[c0..c1] = push if any(M[c0..c1]) else touch; continue
        h0, h1 = first/last H in [c0, c1];  kmin = argmin g[h0..h1]
        s0 = min(c0, start of closing runs near c0, after prev_end, within grasp_zone)
        r, e0 = release onset / end from the first opening after kmin
        labels[s0, r) = grasp;  labels[r, e0] = release;  prev_end = e0
        l0 = first held frame off support in [c0, r)        # 3.5
        if l0: l1 = first frame rising lift_height;  p0 = start of final stretch within place_radius
               labels[l0, l1) = lift; labels[l1, p0) = transport; labels[p0, r) = place
    for free run [s, e]:                                    # 3.6
        approach / retreat / split at max distance; still edge frames = idle
    segments = runs(labels); confidence = min(evidence terms); < unknown_conf -> unknown   # 3.7
    phases, entries = transit/manipulation runs, entry = max(prev_end + 1, onset - pre_frames)  # 3.8
```

### 3.10 Edge cases

- **Overlapping interactions of one arm:** grasp starts never reach back into the previous interaction (a > prev_end).
- **Contact flicker:** dropouts shorter than `persist_off` frames are bridged by the hysteresis (frame 343 below).
- **Repeated frames** (zero time step) are handled by working in frames and bridging ≤ 2-frame gaps in gripper events.
- **Several objects:** one target object per call. Contacts with other objects do not count as gripper contact.
- **Two arms** are labelled independently. Concurrent manipulation is reported as an overlap (section 4), never
  merged.

### 3.11 Worked example: hanging_mug episode 0, left arm

Replay signals; times are sim seconds. Each row lists the evidence that set the boundary:

| Step | Evidence | Result |
|---|---|---|
| 3.3 | closing run [41, 52]; opening run [117, 127] | |
| 3.2 | C = [51, 117] (fingers touch the handle at 51, 2.70 s); H = [51, 117] | |
| 3.4 | d(40) = 4.1 mm ≤ 5 cm and the closing ends after contact → s0 = 41 | grasp starts at 41 (2.10 s) |
| 3.5 | S off from 62 | lift-off 62 (3.24 s) |
| 3.5 | z(c0) = 0.7399 m; z(66) = 0.7693 (+2.9 cm), z(67) = 0.7800 (+4.0 cm) | lift = 62–66, transport from 67 |
| 3.5 | ‖x_O(t) − x_O(116)‖: 5.16 cm at 102, 4.66 cm at 103 | place = 103–116 |
| 3.4 | opening starts 117 (k_min < 117); contact ends 117; opening ends 127 | release = 117–127 (6.10–6.70 s) |
| 3.6 | no later left-arm interaction; TCP still from 179 | retreat = 128–178, idle = 179–373 |
| 3.8 | manipulation run [41, 127] | entry frame 36 (1.92 s) |

The right arm follows the same steps:
- closing [198, 209], contact from 208 (d = 4.5 mm when closing starts) → grasp from 198;
- support off at 222 → lift 222–228;
- the final stretch within 5 cm of the release position → place 328–338 (the mug already touches the rack, A from
  327, so its end state is on target);
- opening [339, 350] → release 339–362. The fingers still touch the hung mug until 362, and the one-frame contact
  dropout at 343 is bridged;
- entry frame 193.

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
- **Recurrence.**
  - Notation: coarse actions a_1 … a_n in Stage 1 order; candidate spans σ_1 … σ_m sorted by midpoint.
  - D[i][j] = least cost with the first i actions decided and spans < j consumed. D[0][0] = 0.
  - Skip: D[i+1][j] ← D[i][j] + skip.
  - Match: D[i+1][k+1] ← D[i][j] + cost(a_i, σ_k) for every k ≥ j where σ_k is compatible with a_i's type.
  - The answer is min_j D[n][j], traced back to the matches. Spans that no action takes stay available to the
    unexplained list.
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
