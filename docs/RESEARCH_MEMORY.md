# Research memory: current methodology (as of 2026-12-05)

These are the user's final decisions, and the project follows them. Each method is tagged with one status:

| Tag | Meaning |
|---|---|
| **CURRENT** | Used in the main pipeline now (real robot, `place_mug_cardbox`, left arm) |
| **TESTING** | Being explored; not in the main pipeline |
| **BASELINE** | Kept only as a comparison |
| **NOT USED** | Tried and dropped, or replaced; the code is kept |

**Idea in one line.** A demonstration is split into atomic skills. Each skill has a free-motion phase, done by
model-based control (MoveIt), and a manipulation phase, done by a VLA. The *entry pose* is where the planner hands over
to the VLA. At deployment, a learned model predicts the entry pose from the first RGB-D frame. MoveIt drives the arm
there, and a skill VLA trained only on the manipulation phases does the contact part.

**Scope.** Real teleop demos of `place_mug_cardbox` on the dual Franka FR3 with soft finger pads: 24 demos, 15 Hz,
left arm only. The skills are S1 = pick up the mug and S2 = insert the mug into the cardbox. The RoboTwin
`fr3-duo-soft(-realcam)` scene is used for simulation checks. The RLBench single-arm work, with pi0.5 split vs. full
trajectory, is earlier and inactive.

---

# 1. Decompose skills (offline, from demonstrations)

## 1.1 Interaction signal (when the gripper starts touching or handling the object)

| Setting | Signals | Status |
|---|---|---|
| Real robot | Tactile contact sensor (Bool; runs < 0.1 s dropped) + gripper motion + wrist-depth proximity (ROI gap, optional) + TCP trajectory | **CURRENT** |
| Simulation | Simulator contact + gripper motion + wrist-depth proximity + TCP trajectory | **CURRENT** (sim data) |

When both contact and distance are available, contact has priority. Distance only fills frames without a contact
reading; the two are not averaged. Code: `src/entry_vla/perception/event_segment.py`.

## 1.2 Multi-stage decomposition

| Stage | Input → output | Status |
|---|---|---|
| 0 | Language instruction → ordered atomic skills (VLM: local Qwen3.8-27B) | **CURRENT**. The real plan is "pick up mug → insert mug into cardbox" in 10/10 bags. A hand-written plan (`skill_plan_manual.py`) is the fallback when no VLM is served. |
| 1 | Video + skill list → rough time window of each skill, per arm (Qwen3.8) | **CURRENT**. On the real bags both arms claim both skills; Stage 2 resolves the arm from physics. |
| 2 | Interaction signal + EE motion → motion primitives (free motion / contact). Dynamic programming assigns the primitives to the skills and keeps the lowest-cost assignment. Then each skill's start and end are trimmed, and it is split into a free-motion phase and a manipulation phase. The split point is the transition keyframe; the entry pose is selected from it (§2). | **CURRENT** (no model, physics signals only) |
| 3 | Refined segments → VLM check of each skill clip | **NOT USED** for now (code exists: `segment_verify.py`) |

Code: `src/entry_vla/perception/skill_decompose.py`. Docs: `docs/skill_library_decomposition.md` and
`docs/event_base_segment.md`.

## 1.3 Training data for each atomic skill

- The skill VLA is trained only on the manipulation phase, from the entry frame to the skill end. Poses are expressed
  in the **entry frame**: the TCP pose at the entry becomes the identity. Inputs are the wrist and head cameras.
- Gripper (real data): continuous state and continuous action (closedness in [0, 1]). The soft pads open to
  0.0774 m. The binary state with a direction action is used only for the d1104 simulation checkpoints.
- Instruction: **CURRENT** = the arm name is a prefix, `"<left|right> arm: <instruction>"` (`arm_prompt: true`, stored
  in the checkpoint's `entry_vla_contract.json`). This holds for the current real skill SmolVLA and the real bare
  SmolVLA. The server and client read the flag and build the prompt to match. **NOT USED**: the no-arm prompt
  (`arm_prompt: false`, only the 2026-11-07 RoboTwin d1104 checkpoints).
- One fixed instruction text per skill rather than varied phrasings (**CURRENT** for new runs). In simulation, the
  bare SmolVLA trained on one fixed prompt placed the mug in 10/10 trials, against 2/10 with varied prompts. Each model
  was tested with a different instruction, so the two numbers are not a controlled comparison.
- **CURRENT**: entry-radius augmentation. Stage 2 is rerun with 5 entry radii per demo, drawn from U[6, 15] cm
  (`real_entry_radius_aug.py`). The VLA then sees starts at several distances from contact, not only at 10 cm.

---

# 2. Entry pose

## 2.1 How the entry pose is selected (training labels)

1. **Heuristic contact radius (CURRENT).** Entry = the first frame of the last uninterrupted stretch before the
   interaction in which the TCP stays within **10 cm** of its position at the contact frame. For a grasp the
   contact frame is the first tactile contact; for a place it is the release. The entry is never later than the
   event start. Config: `refine.entry_mode: contact_radius`, `contact_radius_m: 0.10`. The manipulation phase is then
   re-expressed relative to this pose.
2. **Rule-based standoff (NOT USED on real data).** The original `entry_mode: rules`, which uses a wrist-depth
   standoff. On the real bag it put the entry 2 s before contact, so it was replaced by rule 1.
3. **Optimization (TESTING, not implemented in the repo).** Pick the entry time t that minimizes a selection cost:
   - Trajectory term L(t) = Σᵢ R_tᵀ(pᵢ − p_t): how much the remaining trajectory resembles a fixed motion relative to
     the entry.
   - Dispersion term D(t) = Σ R₀ᵀ(p_t − p₀): how spread out the entry is relative to the object.
   - t* = argmin over t of the combined cost (L + D). How the two terms are weighted is not decided yet.

## 2.2 Model that predicts the entry pose (deployment)

Conditional diffusion over a 6D gripper pose (`docs/ENTRY_POSE_DIFFUSION.md`). Inputs come from frame 0 only:
- the object point cloud from detection masks (Qwen3-VL box + SAM 2.1; views merged, not filtered);
- the instruction text (frozen Qwen3-VL);
- an image crop of the object box.

K = 16 samples are drawn and ranked; the medoid is used.

| Method | Pose frame and inputs | Status |
|---|---|---|
| **Method 1** | Position relative to the object-cloud centroid, rotation in world axes. PointNet++ on the merged cloud + head crop + text + world centroid. | **CURRENT** (real deploy: `real_place_mug_cardbox_q38r10_s10000/best.pt`; a 24-demo retrain exists) |
| **Method 2** | Full pose relative to the object pose estimated by F2G (box yaw refit to the cloud). PointNet++ on the object-frame cloud + text. | **NOT USED**. Offline rotation error is about 2× Method 1's. In RoboTwin round 6: 9/29 trials vs 23/29 for Method 1. |
| Nearest demo entry | Copy the entry of the most similar demo | **BASELINE** |

Known limits: about 6 validation/test samples per split, so the offline pose errors are noisy. The real deploy
temporarily sends the head camera only (`send_cameras: [head]`), which is an input shift from training.

---

# 3. Policies

| Policy | Trained on | Status |
|---|---|---|
| **Skill SmolVLA** | Manipulation phases, entry frame, 24 real demos with radius augmentation, 20k steps (`place_mug_cardbox_real24_q38craug_..._s20000`) | **CURRENT** (real deploy) |
| Skill pi0.5 LoRA | Same decomposition data (10 cm entry), 24 real demos, 10k steps | **TESTING** (offline only; deploy prepared with `--entry-relative`) |
| Bare SmolVLA | Whole demos, world frame, one policy for the whole task (`bare_vla/real24_s10000_gscont`) | **BASELINE** |
| Bare pi0.5 LoRA | Whole demos, world frame (`pi05_bare_real/real24_s10000_lora`; a 10-demo version also exists) | **BASELINE** |
| X-VLA, pi0.5 full fine-tune on RLBench | RLBench split vs. full trajectory | **NOT USED** (earlier phase) |

---

# 4. Deployment

## 4.1 Skill composition: from instruction to a per-arm state machine

The skills are composed from the skill library in four steps (`docs/deployment_skill_composition.md`,
`src/entry_vla/deploy/task_graph.py`):

1. **LLM task graph (Stage 0).** Qwen3.8 reads the user instruction and a catalog of the skills the library can
   execute. For each step it picks one library skill; the skill name and VLA instruction are copied from the library,
   not invented. It also writes the object, the dependencies (`depends_on`), and success and failure conditions.
   The plan is then validated, for example by inserting a missing pick-up before a place.
2. **Library selection.** Each step is matched to library records with the same skill and object, which gives a VLA
   time budget. A skill that never occurs in the library stops the run.
3. **Arm assignment** (`allocate_arms`), in this order:
   - the arm named in the instruction;
   - else the arm already holding the object;
   - a handover uses both arms (giver and taker);
   - else the arm on the object's side of the workspace, or the arm with fewer skills so far.
4. **State machine.** One finite-state machine per arm (`fsm` in `task_graph.json`). Each state records its previous
   state, the other-arm skills it waits for, the arm it must start together with (two-arm skills), and the next state
   on success; every failure leads to `failed`. A Mermaid diagram (`task_graph.mmd`) is drawn from it. Dependencies
   only point to earlier skills, so there is no deadlock.

Then the **Scheduler** executes the graph by following each arm's state machine. Each skill runs as in §4.2.

| Where | Status |
|---|---|
| RoboTwin deploy (`src/entry_vla/deploy/runtime.py`) | **CURRENT**: the full chain above, with a `VideoMonitor` deciding success or failure of each skill |
| Real robot (`ros_deploy/`) | **NOT YET**: no task graph or state machine. A fixed task file lists S1 (pick up), then S2 (place), on the left arm, and they run in that order. |

## 4.2 One skill at execution (real robot, `ros_deploy/`)

For each skill:
1. **Entry prediction:** frame-0 RGB-D goes to the persistent entry-model server (port 6040, loaded once), which
   returns ranked candidate entry poses.
2. **Free motion:** MoveIt plans to the entry pose (IK seeded with the current joints, then a joint goal). The plan
   is resampled and sent through the Cartesian controller's action queue.
3. **Handoff:** `settle`. The arm stops, the queue is flushed and the policy history is reset, following CLAUDE.md.
   The `continuous` handoff, with no stop, exists but is not used in the current real config.
4. **Manipulation:** the skill SmolVLA (port 6030) works in the entry frame. It is queried a fixed 6 times per skill,
   and the first 8 of each 16-step chunk are executed.

Not yet in place on the real robot: a termination check (it uses a fixed query budget; the `VideoMonitor` runs only
in RoboTwin).

## 4.3 Bare-VLA baseline

One policy runs the whole task from the start pose. It has no entry model, no skills and no MoveIt, and it runs open
loop for a fixed number of queries. Guide: `ros_deploy/docs/deploy_bare_vla.md`.

## 4.4 Evaluation rules

- Report success with seeds, trial counts and Wilson intervals. Planner failures stay in the denominator.
- Report RoboTwin and real-robot results separately.
- Use the same frozen policy and controller when comparing entry selectors.
- Expert replay is not VLA evidence.
