# Implementation status

Last updated: 2026-10-05. Consult this file before exploring the repo again.

## Milestones

| | Code | Verified by agent | Pending (user-run) |
|---|---|---|---|
| M0 | `sim/{contracts,base,registry,duobench,peract2,mock,validate}.py`, `cli/smoke.py` | offline adapter tests with fake native payloads; smoke on the **mock** backend; dry-runs | live DuoBench and PerAct2 smoke (one reset + ≤5 steps) |
| M1 | `data/{episode,duobench_raw,duobench_replay,lerobot_v3,peract2_raw,alignment,splits,synthetic}.py`, `cli/data_cmds.py` | synthetic fixtures; a fake PerAct2 episode dir; a fake DuoBench parquet; **10 real DuoBench raw rows** (alignment only, see below) | `duobench-frames`, `inspect --handeye`, export, replay-render, live alignment check |
| M2 | `data/{segmentation,overlays}.py`, `sim/preparation.py`, `policies/{base,cartesian_chunk,smolvla_adapter,train_smolvla,service}.py`, `evaluation/{selectors,trials,metrics,failures,factory}.py`, `cli/policy_cmds.py` | mock-only: annotation, preparation, trials, policy service round trip, SmolVLA frame and chunk consistency (numpy) | policy-dataset, train-smolvla, serve-policy, canonical rollouts |
| M3 | `models/{entry_proposal,text,train_entry}.py`, `data/entry_dataset.py`, `cli/model_cmds.py` | tiny random-weight CPU forward pass (torch 2.5.1, `xvla` env); loss and decoding unit tests | tiny-overfit and full training; eval-entry |
| M4 | `evaluation/{probes,compare}.py`, `models/{scorer,train_scorer}.py`, `cli/eval_cmds.py` | mock-only probe records, scorer arrays, matched comparison | collect-probes, train-scorer, compare on simulators |
| M5 | `sim/{custom_scene,moveit_planner}.py`, `configs/scene/`, `configs/ablation/`, `scripts/entry_model/ablation_args.py` | tilted-mount geometry/gravity tests; sequential arrival order on mock; every ablation condition applies as overrides | building the custom RCS scene, MoveIt runs, the ablations |

No experimental milestone has been validated, and no benchmark results exist.

## Commands actually executed

- 2026-10-05: created conda env `entryvla` (`envs/train/environment.yml`): Python 3.12, torch 2.11.0+cu128
  (CUDA available on the RTX 4090), lerobot[smolvla,dataset] 0.6.1, transformers 5.5.4, numpy 2.2.6,
  entry-vla installed editable with extras test,train,io,viz. `pip check` reports no conflicts. In that env:
  `pytest`: **92 passed, 8 skipped**; `entry-vla check-models` works; `train-smolvla --dry-run` finds
  lerobot and torch. No weights were downloaded and no GPU workload was run.

- `python3 -m pytest -q` (system Python 3.10, numpy 1.21, no torch/pyarrow): **87 passed, 10 skipped**
  (skipped: torch, pyarrow and opt-in simulator tests).
- `PYTHONPATH=<scratch pytest shim> ~/anaconda3/envs/xvla/bin/python -m pytest -q -p no:cacheprovider -p no:anyio`
  (torch 2.5.1, numpy 1.26, pyarrow 20): **92 passed, 8 skipped** (skipped: opt-in simulator tests).
  The shim is a scratch directory of symlinks to the system pytest packages; nothing was installed.
- `--dry-run` for all 18 subcommands. All exit 0 except `train-scorer`, which reports the placeholder
  probe file as missing (expected).
- `entry-vla check-models` (one CPU forward pass with random weights, 0 optimizer steps).
- One inspection of 10 rows from a DuoBench raw parquet sample (`carry_pot/sim`, one episode, image
  columns stripped by the research fetch):
  - frame spacing 33.4 ms, i.e. about 30 Hz;
  - `action[k] == env_action[k-1]` for 9 of 9 pairs, and never equal to the same-row action;
  - `info.gripper_width == obs.gripper` (normalised, not metres);
  - `env_action.tquat` is not in the frame of `obs.tquat`.
- Upstream source was read through the web at the pins listed in `docs/PLAN.md`. Nothing was
  installed or downloaded into the project, and no simulator was started.

## Decisions

The rationale is in `docs/PLAN.md`.
- DuoBench W is the MuJoCo world. `T_world_shared` is required, and `inspect --handeye` validates it.
- RCS `set_replay_state` is used for RGB-D re-render and diagnostic restore. It restores joint-level
  state only, so the replay is validated on every frame.
- SmolVLA chunks are re-encoded from `target.abs` in a custom loop that adds gradient accumulation.
  Running plain `lerobot-train` on these datasets is wrong.
- The simulator planner is `entry_vla.jointspace_ik_interp/v2` (via-point retries, sequential arrival
  order). It is not MoveIt.
- The PerAct2 adapter uses `BimanualMoveArmThenGripper(EndEffectorPoseViaPlanning, Discrete)`, which
  also plans internally.
- Simulator and training envs are separated. They exchange episode files, LeRobot datasets, JSONL
  records and the localhost policy service.

## Blockers and unverified items

- No simulator stack, CoppeliaSim, lerobot, ROS 2 or MoveIt is installed. Every simulator and
  training path is unexecuted.
- To fill in: RCS Franka-hand gripper config type; MuJoCo site names for oracle object points;
  FR3-vs-Panda DH equivalence and the Robotiq TCP offset for the planner arm models.
- To check on first user run: lerobot call details flagged UNVERIFIED in `policies/train_smolvla.py`;
  the moveit_py API version.
- RCS restore covers joint-level state only. Contacts, controller targets and task bookkeeping are
  not guaranteed, which matters for mid-grasp restoration (`tests/test_sim_integration.py`).
- The PerAct2 time axis assumes a 0.05 s step.

## Pending user-run commands (in order)

1. Create the simulator envs (`envs/duobench/README.md`, `envs/peract2/README.md`). The training env `entryvla` already exists.
2. `entry-vla smoke --config configs/smoke.yaml backend=duobench --out runs/smoke_duobench`, and the same with `backend=peract2` under `xvfb-run -a`.
3. Download one DuoBench parquet and one PerAct2 val squashfs (commands are in the env READMEs).
4. `entry-vla duobench-frames --config configs/export.yaml --allow-asset-import`, then `entry-vla inspect --config configs/export.yaml --handeye`.
5. `entry-vla export ...`, `entry-vla replay-render ... --max-episodes 1`, `entry-vla check-alignment --live backend=duobench`.
6. `entry-vla split`, `entry-vla annotate --overlays` (review the overlays, then add manual overrides).
7. `entry-vla policy-dataset`, `entry-vla train-smolvla` (check `--dry-run` first), `entry-vla serve-policy`, `entry-vla rollout`.
8. `entry-vla train-entry train.tiny_overfit=true train.steps=300`, then full training and `eval-entry`.
9. `entry-vla collect-probes`, `entry-vla train-scorer`, `entry-vla compare`, then the ablations.
10. `pytest --run-sim -m sim` once the backends are installed.

## CodeGraph

Indexed with `codegraph sync .` after each milestone commit and before handoff. The index covers
source, configs and docs only; `data/`, `runs/`, `.codegraph/` and the envs are excluded or empty.

## VLABench backend (contact phase split), 2026-10-09
- Source: `ext/VLABench` @ cf588fe (OpenMOSS/VLABench), `ext/rrt-algorithms` @ 14e4796 (editable; the
  non-editable git install lacks subpackages). Assets (12 GB, Google Drive via `scripts/download_assets.py`)
  extracted into `ext/VLABench/VLABench/assets`.
- Env `vlabench` (py3.10): mujoco 3.2.2, dm_control 1.0.22, gym 0.26.2, gymnasium 0.29.1, open3d 0.18.0,
  numpy 1.25.0, h5py 3.11.0, scipy 1.14.0, mediapy 1.2.0, openai (import only); lerobot/tensorflow skipped.
  `pip install -e ext/VLABench --no-deps`. `entryvla` env got h5py for the split.
- `scripts/data_gen/vlabench_generator.py`: one expert demo per process -> `data/raw/vlabench/<task>/seed<S>/episodes/episode<N>/data.hdf5`
  (RGB, metric depth, geom-id segmentation, K, T_WC OpenCV, TCP T_W, MuJoCo finger/robot contacts, skill ends).
  4 cameras at 480 px: right, left, forward (static) + Franka wrist cam (moving, excluded from the split).
- `scripts/phase_split/contact_phase_split_vlabench.py`, `scripts/phase_split/run_vlabench_contact.sh` (timeout + retries per demo).
- Short (2-skill) tasks: select_fruit, select_chemistry_tube, select_poker, select_book, select_mahjong.
  Ran 1 seed-42 episode each (all succeeded first try); splits in `data/entry_process/vlabench_short5_seed42`.
  Geometric onset vs MuJoCo first robot contact: 0 to -3 frames.
- Known: depth/segmentation renders disagree on silhouette edges -> edge pixels dropped (3x3 single-id window).

## Single-arm entry-pose model (RLBench contact split), 2026-10-10
- `src/entry_vla/data/rlbench_entry.py`, `scripts/entry_model/build_rlbench_entry_cache.py`: samples = free-phase frames
  (stride 5, <=12/episode) -> TCP pose at contact split (contact onset - 10). Exo-camera fused cloud (no masks),
  instruction (hashing encoder), TCP pose + gripper + joints. Split by seed: 15-17 val, 18-20 test.
- `src/entry_vla/models/single_entry.py`, `scripts/entry_model/train_single_entry.py`: PointNet-lite K=4 relaxed WTA;
  rotation error symmetric under pi about TCP z (parallel gripper).
- Run v1 (local data, 5 tasks, 92 eps; 5 skipped with undefined split; 10k steps, best val step 3250, 108 s on 4090):
  val top-1 0.084 m / 0.20 rad (task-mean baseline 0.171 m / 0.32 rad); test 0.063 m / 0.16 rad (baseline 0.144 / 0.38).
  Offline agreement with demo entry poses only; no downstream policy success measured.

## Conditional entry-pose diffusion (RLBench), 2026-10-10
- Cache `scripts/entry_model/build_entry_diffusion_cache.py` (oracle contact object = nearest non-structure mask id at frame 0
  to TCP at contact onset; skipped if > 0.15 m), `scripts/entry_model/embed_vlm_features.py` (frozen Qwen3-VL-4B, last
  hidden state mean: bare instruction tokens / crop image tokens), `scripts/entry_model/train_entry_diffusion.py`.
- Model `src/entry_vla/models/entry_diffusion.py` (+ `pointnet2.py`): pose [p_C/0.2, rot6d], cosine DDPM 100
  steps, FiLM MLP, CFG dropout 0.1, DDIM 25 steps, 16 samples, medoid selection. Centroid c also conditioned.
- Local data: 63/14/10 episodes (10 skipped). 20k steps, ~10 min each on the 4090. Medoid val / test errors:
  full 4.2 cm 0.24 rad / 7.2 cm 0.23 rad; no-vision 3.7 / 5.2 cm (0.24 / 0.18 rad); no-text 4.1 / 7.2 cm;
  task-mean baseline 7.6 cm 0.40 rad / 9.9 cm 0.35 rad. close_fridge test ~27 cm (whole-fridge object).
  Offline demo agreement only; tiny splits.

## X-VLA fine-tune on RLBench manipulation phase (server smoke test), 2026-10-10
- Code: `scripts/xvla/{export_xvla_manip,xvla_rlbench,finetune_xvla_rlbench,eval_xvla_offline}.py`,
  `scripts/setup/setup_xvla_server.sh`. X-VLA @ 6bc2513 unmodified (domain registered at runtime, id 11).
  Server env `xvla`: torch 2.7.1+cu128 (Blackwell), transformers 4.51.3. Base `2toINF/X-VLA-Pt`.
- close_microwave: frames split_frame..end, views front/overhead/wrist, 17 train / 3 val episodes (seeds 18-20).
  3000 iters, batch 16, freeze 500, lr 1e-4 (VLM/soft prompts x0.1), bf16, GPU 1, ~23 min, ~50 GB.
- Offline val (89 samples, 30-step chunks over 1 s): ckpt-3000 pos 2.2 cm, rot 0.031 rad (ckpt-1000: 2.7 cm,
  0.033 rad); hold-pose baseline 8.6 cm / 0.17 rad averaged over the chunk but only 0.56 cm at step 1
  (model 1.75 cm at step 1: near-term offset). Gripper constant in this task. No closed-loop rollout yet.
- Two-phase rollout (`scripts/xvla/run_xvla_rollout.sh`): close_microwave seed 3625 (not in training), scene
  restored from its demo, PyRep planner to the oracle entry (contact split frame; 0.8 mm reach error), then
  X-VLA ckpt-3000: success after 5 queries / 62 sim steps, 0 IK failures, ~0.14 s per query. One episode only.

## DualRLBench (duo-Franka RLBench), 2026-10-11
- `src/entry_vla/sim/dual_rlbench/{layout,environment,tasks}.py`, `configs/scene/dual_rlbench.yaml`,
  `configs/robots/prismatic_fr3_duo.urdf` (copy of dual_manipulation_isaac_sim xacro output, sha256 0e008e2d...),
  `scripts/data_gen/dual_rlbench_generate.py`, `tests/test_dual_rlbench_layout.py` (7 offline tests, pass in entryvla + peract2).
- PerAct2 bimanual scene; both Panda trees re-mounted at the URDF mounts (base on rail at world (-0.20, 0, 0.767),
  arms +-0.1 m y rolled -+45 deg), FR3 joint limits, top-down home TCPs solved by IK. Slider static. Base block/rail
  are render-only (link0 sits inside the URDF's visual block). Arm meshes/inertias are still RLBench Panda (same chain).
- Found: RLBench's Panda model reads joint 4 offset from Franka DH: q_DH = q_sim + 0.0698 (fit 0.0697, stock scene
  too; residual 0.13 mm). Limits/home are converted; joint_positions saved by RLBench stay in sim convention.
  After the fix sim joint axes match the URDF chain to 0.6 mm / 3e-4 rad. RLBench tip = flange +0.110 m, yaw 180 deg
  vs URDF TCP (+0.1034 m).
- `right_close_microwave`: stock ttm/waypoints mapped to the right arm; left arm holds its tip. One local headless
  demo, seed 0: success, 78 frames, 26 infeasible placement checks before a reachable one (right-arm reach is
  marginal at this mount); left tip drift 0.6 mm. Scripted waypoint+planner demo, not teleoperation.
- Reach fix (slider stays fixed at 0; IK/planning are per-arm 7-DoF, base->arm): waypoint1 (door push) is always at
  y ~ +0.17..+0.31. Offline IK, 20 placements: rail x -0.40 5%, -0.20 60%, -0.10 70% (block would overlap spawn
  area); FR3 vs Panda limits not the cause. Default rail x now -0.20 (block just behind table edge -0.075).
  Sim, seed 0: 3/3 episodes succeeded first attempt (68-75 frames, 7-11 s); 11 feasibility checks, 5 unreachable,
  2 robot-collision placements.
- Pending user-run: more episodes, e.g. `scripts/data_gen/dual_rlbench_generate.py --task right_close_microwave
  --out data/raw/dual_rlbench --episodes 20 --seed 0` (peract2 env, COPPELIASIM_ROOT set).

## Scripts reorganised (2026-10-11)
`scripts/` is grouped by stage: `setup/`, `data_gen/`, `phase_split/`, `entry_model/`, `visualization/`, `xvla/`
(index: `scripts/README.md`). Paths in docs/tests were rewritten. `src` path inserts now go two levels up.
Verified: `--help` of 16 moved Python scripts, `bash -n` of all shell scripts, pytest 127 passed / 8 skipped.
The server checkout still has the old layout until it pulls this commit.
- Contact split for bimanual episodes: `scripts/phase_split/contact_phase_split.py --arm right|left` (acting arm's
  TCP/touch/joint forces; video uses wrist_<arm>). DualRLBench right_close_microwave seed 0 ep0 ->
  `data/entry_process/dual_rlbench_seed0/right_close_microwave/variation0/episode0/contact`: onset 40, door motion
  41, split 35. Single-arm output unchanged (close_box seed20 curve CSV identical to the previous script).
- Scene v2 (`dual_rlbench_fr3duo_v2`), 2026-10-11: hand-eye wrist cameras from the user's ee_link->camera_optical
  extrinsics (xyz 0.0005 0.082615 -0.15276, rpy -0.785398 0 3.141593, OpenCV). ee_link (user): x = finger
  direction, y = flange<->fingertip, origin TCP. Literal y (toward fingertip) looks back at the arm for every
  origin/sign; adopted y = fingertip->flange, x = +TCP y (camera on the hand face away from the robot base,
  looking back toward the robot; user correction) -> camera 8.3 cm from TCP toward the flange, 15.3 cm off the
  hand face; then optical_roll_deg 180 (user): image upside down, fingertips at the bottom. Nominal D435i K (616.67, 640x480). Recorded extrinsics/K match the spec exactly.
  White background: walls/roof RGB pixels painted white by mask id at save (the OpenGL3 sensor render halves
  diffuse colour and ignores emission; no per-sensor background colour in CoppeliaSim 4.1). Depth/masks unchanged.
  Episode seed 0: `data/raw/dual_rlbench_v2/...`, success, 75 frames; video `runs/dual_rlbench/right_close_microwave_v2_ep0.mp4`;
  contact split `data/entry_process/dual_rlbench_v2_seed0/...`: onset 40, split 35 (same as v1).
- Scene v3 (`dual_rlbench_fr3duo_v3`), 2026-10-22: wrist camera from the user's URDF joint
  flange_to_camera_color_optical (tool0 -> camera_color_optical_frame, xyz 0.0005 0.109028 0.063277, rpy
  -0.785398 0 3.141593); tool0 = fr3_hand rotated -90 deg about z (user) -> config `parent: hand` + Rz(-90) axes, no
  extra roll. Same orientation as v2 (incl. its 180 deg roll); camera 10.9 cm off the hand face, 4.0 cm behind the
  TCP. Shared by RoboTwin (`wrist_camera_from`). Checked: 1 episode seed 0 success (75 frames,
  `data/raw/dual_rlbench_v3`, `runs/dual_rlbench/wrist_camera_frames_v3.png`); server fr3-duo embodiment rebuilt,
  SAPIEN smoke camera link error 8e-8 m.

## pi0.5 vs X-VLA, multi-task (2026-10-13)
pi0.5 (openpi pi05_base, full fine-tune, 20k steps, bs 32, 3 views + 10-D TCP state, no joint state;
`scripts/pi05/`). Offline val (seeds 18-20): best = last step, 3.0 cm / 0.073 rad / grip 98.1%
(hold-pose 6.3 cm / 0.18 rad). Rollouts paired with X-VLA (same 73 seeds, scenes, predicted entries, sync exec 10,
max 60 queries): pi0.5 16/73 vs X-VLA 8/73 (both 2, X-VLA only 6, pi0.5 only 14). push_button 5/5 vs 0/5;
open_microwave 0/5 vs 2/5. Results: server runs/pi05_rollouts/comparison.txt.

## Phase-split vs full-trajectory training (pi0.5 LoRA, ~10k steps, 2026-10-14)
Split model (10 epochs = 10,053 steps, manipulation phase only) behind the planner vs full-trajectory model
(step 10,000 of a 10-epoch / 19,080-step run) as a VLA-only policy from frame 0; same 72 paired seeds.
Success: split + exact entry 35/72 (49%), split + predicted entry 13/72 (18%), full trajectory 12/72 (17%).
Paired: exact vs full 25 split-only / 2 full-only (exact McNemar p ~ 1e-5); predicted vs full 10 / 9 (no difference).
Server: runs/pi05_lora_split_vs_full10k/comparison.{md,json}.
Full-trajectory checkpoint 16,000 (VLA only): 23/72 (32%). Paired vs split+exact 17 split-only / 5 full-only
(McNemar p = 0.017); vs split+predicted 7 / 17 (p = 0.064, full-trajectory ahead). Latency of the 16k batch
(69 ms) is not comparable: it ran after training ended, the other batches while GPU 1 was training.

## Cross-embodiment: single-arm pi0.5 on the DualRLBench right arm (2026-10-15)
`scripts/xvla/rollout_dual_rlbench.py`: single-arm split-phase pi0.5 (full FT, step 19999) drives the right arm of the
FR3 duo (±45° roll mounts) on 10 new right_close_microwave scenes; exact entry from the dual demo's contact split;
policy sees front/overhead/wrist_right RGB + right TCP pose only (no joints), IK on the duo arm.
Results: stock wrist camera 10/10, D435i hand-eye wrist camera 8/10, hold-at-entry control (`hold_policy_server.py`) 0/10.
Only one task is registered in DualRLBench; server: runs/dual_pi05/.

## Training-seed check (seeds 1-5 per task, 75 episodes, pi0.5 LoRA ~10k, 2026-10-15)
split + exact 43/75 (57%), split + predicted 35/75 (47%), full trajectory (VLA only) 9/75 (12%).
Predicted-entry error: median 0.6 cm on training seeds (74/75 within 5 cm) vs 4.9 cm on unseen seeds (36/72):
the entry predictor fits training scenes but does not generalise; the split VLA itself generalises (57% -> 49%).
Server: runs/trainseed_comparison_10k/.
10 tasks on the DualRLBench right arm (10 new scenes each, exact entry, single-arm split-phase pi0.5 full FT):
stock wrist 54/100, D435i wrist 46/100, hold control 0/100. Per task (stock/d435i): microwave 10/8, push_button 10/9,
pick_up_cup 9/9, close_box 7/6, close_fridge 7/7, basketball 4/2, open_box 4/1, press_switch 3/3, open_microwave 0/1,
put_plate 0/0. open_drawer cannot be placed in the bimanual workspace (replaced by put_plate). Server: runs/dual_pi05_tasks/.

## 1000-sim-step budget comparison (pi0.5 LoRA 10k, 2026-10-15)
- Termination: success latch or 1000 sim steps incl. planner (MAX_QUERIES=1000). Split ckpt lora_split/10000 (not 10053), full lora_full/10000. 147 paired scenes (75 seen seeds 1-5, 72 unseen 1001-1005).
- Success: split+exact 86/147 (59%, CI 50-66); split+predicted 53/147 (36%, 29-44); full trajectory 23/147 (16%, 11-22). Seen/unseen: exact 45/75, 41/72; predicted 37/75, 16/72; full 11/75, 12/72.
- Successful episodes, mean total sim steps (planner+policy): exact 210, predicted 235, full 341; mean policy queries 14.9 / 13.0 / 25.4.
- "query_budget" endings (18/27/31) are IK lockups: >9000 IK failures, no sim steps, 1000 queries used; failures either way.

## Cross-embodiment table, single-arm column at 10 rollouts/task
- runs/rollouts_pi05_oracle (seeds 1001-1005) + runs/rollouts_pi05_oracle_extra (seeds 1006-1013; scenes with no contact split_frame replaced). pi0.5 full FT 19999, exact entry, 60 queries: 72/100 (CI 63-80) vs duo stock 54/100, D435i 46/100.

## 16k LoRA comparison (unseen seeds 1001-1005, 60-query cap, 72 paired)
- split lora_split/15999 exact 40/72 (56%, CI 44-66); predicted 13/72 (18%, 11-28); full lora_full/16000 23/72 (32%, 22-43).
- vs 10k: exact 35->40, predicted 13->13, full 12->23. Successful episodes, mean sim steps: 139 / 235 / 288. Output: runs/pi05_lora_split_vs_full_16k.

## pi0.5 + wrist depth (pi0_depth.Pi0Depth), LoRA 10k vs RGB-only LoRA 10k (2026-10-17)
- lora_split_depth/10000 (dataset local/rlbench_manip_all_depth_train, same episodes, 10 epochs, batch 32) vs lora_split/10000; exact entry, 1000 sim-step budget, same 147 scenes.
- Success: depth 76/147 (52%) vs RGB 86/147 (59%); seen 41/75 vs 45/75, unseen 35/72 vs 41/72. Paired: 3 depth-only, 13 RGB-only successes (exact McNemar p ~ 0.02). Losses mainly press_switch (3/10 vs 8/10) and push_button (7/10 vs 10/10).
- Training loss tracked the RGB run (0.088 -> 0.005 by step 2k). Output: runs/depth_vs_rgb_10k_{seen,unseen}.

## RoboTwin 2.0 embodiment `fr3-duo` (2026-10-20)
- Code: `src/entry_vla/sim/robotwin/fr3_duo.py`, `scripts/robotwin/{build_fr3_duo_embodiment,smoke_fr3_duo_sapien}.py`,
  `configs/robotwin/fr3_duo.yaml`, `tests/test_robotwin_fr3_duo.py` (9 offline tests; pass in entryvla + peract2).
- Field semantics read from RoboTwin @ ea8b211 (shallow clone in git-ignored `ext/RoboTwin`, not installed):
  one URDF, `dual_arm: True`; robot_pose = root pose [xyz, wxyz]; wrist cams = SAPIEN cameras at links
  left/right_camera (x fwd, y left, z up); cuRobo goals only translated by frame_bias -> cuRobo base_link = rail_link
  (bias 0). Pins (RoboTwin requirements): sapien 3.0.0b1, mplib 0.2.1, cuRobo v0.7.8.
- Export: slider -> fixed joint (user: always fixed), mimic tags removed (RoboTwin drives finger2 from config),
  relative meshes (19 copied from the local franka_description), wrist camera links from the DualRLBench wrist spec
  (user ee_link extrinsics, far hand face, 180 deg roll), D435i camera type 640x480 fovy 42.53 deg, SRDF reduced to
  disable_collisions (SAPIEN loader + mplib read it). delta/global matrices, gripper_bias/scale inherited from
  franka-panda (identical hand joint) - SAPIEN-unverified. cuRobo spheres = franka-panda spheres renamed per arm
  (right finger rotated pi); Panda geometry approximates FR3; each arm's planner ignores the other arm (as aloha).
- robot_pose rail (0, -0.475, 0.755), yaw +90 deg: offline top-down IK over x +-0.35, y -0.25..0.15, z 0.78:
  15/15 per arm (y -0.65 like franka-panda: 12/15). Homestate: top-down TCP 0.35 m ahead, +-0.25 m lateral.
- Not run: no SAPIEN/cuRobo locally. Only RoboTwin's standard head_camera is configured (ego/exo not mapped:
  their camera.yaml rotation convention is unconfirmed). Planner table cuboid uses RoboTwin's built-in placement.
- User-run (RoboTwin env): `bash scripts/_install.sh`, `bash scripts/_download_assets.sh` (RoboTwin root);
  `python <entryVLA>/scripts/robotwin/build_fr3_duo_embodiment.py --robotwin-root <RoboTwin> --register`;
  `python <entryVLA>/scripts/robotwin/smoke_fr3_duo_sapien.py --robotwin-root <RoboTwin> --render --out /tmp/fr3duo_smoke`;
  `bash collect_data.sh beat_block_hammer demo_smoke_fr3duo 0` (1 episode).
- Server (2026-10-21, hierlab-ThinkStation-P8; reached at 10.153.9.189 while 10.155.28.154 timed out): env `robotwin`
  via `scripts/robotwin/setup_robotwin_server.sh` (torch 2.7.1+cu128, setuptools<70, cuRobo v0.7.8 sm_120 with conda
  CUDA 12.8, warp-lang 1.9.1, conda ffmpeg). SAPIEN smoke: FK err 1.6e-7 m; inherited delta/global matrices give the
  TCP on the hand approach axis at 0.08 m (verified); camera links exact.
- hanging_mug, 1 demo (demo_smoke_fr3duo, GPU 1): RoboTwin expert failed seeds 0-3 (no exception), succeeded seed 4;
  359 frames at 15 Hz, head + 2 wrist cams (640x480, K fx 616.7), HDF5 + mp4 in RoboTwin/data/demo_smoke_fr3duo/.
  Left arm picks/places the mug, right arm hangs it. Images are speckled: SAPIEN's OIDN denoiser errors on Blackwell
  ("unsupported device type: CUDA"), so ray-traced frames are undenoised. beat_block_hammer run earlier failed only
  because of the warp version (fixed since).

## Depth adapter (Pi0DepthAdapter) vs RGB-only, both at 16k (2026-10-21)
- Adapter warm-started from lora_split/10000, +6000 LoRA steps on the RGB run's 16k LR curve (lora_split_depthadapter/5999); RGB = lora_split/15999. Exact entry, 1000 sim steps, 147 paired scenes.
- Success: adapter 83/147 (56%, CI 48-64) vs RGB 79/147 (54%, CI 46-61); seen 45/75 vs 44/75, unseen 38/72 vs 35/72. Paired: 8 adapter-only, 4 RGB-only (exact McNemar p ~ 0.39, not significant).
- Gains on open_microwave (5/10 vs 2/10) and open_drawer / pick_up_cup; RGB@16k under this budget (79/147) is below RGB@10k (86/147).
- Fix 170e5e4: adapter runs in float32 (openpi serves bf16 weights). Depth-off ablation stopped at the user's request. Output: runs/adapter_vs_rgb_16k_2way_{seen,unseen}.

## DeFM depth encoder (Pi0DepthDeFM) vs RGB-only at 16k (2026-10-29)
- Result (exact entry, 1000 sim steps, 147 paired scenes):

  | Model | Success | 95% CI | Seen | Unseen |
  |---|---|---|---|---|
  | DeFM | 83/147 (56%) | 48–64 | 45/75 | 38/72 |
  | RGB | 79/147 (54%) | 46–61 | 44/75 | 35/72 |
  | Depth adapter | 83/147 (56%) | 48–64 | 45/75 | 38/72 |

  - Paired DeFM vs RGB: 11 DeFM-only, 7 RGB-only (exact McNemar p ≈ 0.48). DeFM vs adapter: 9 vs 9 (p = 1.0).
  - Neither difference is significant.
  - DeFM gains most on open_microwave (7/10 vs RGB 2/10) and loses on press_switch (4/10 vs 6/10).
- Training: lora_split_defm/5999, 5.6 h on GPU 1, logged loss 0.0009 → 0.0009 (0.0015 at step 1000), no NaN or OOM. Output: runs/defm_vs_rgb_16k_{seen,unseen}, runs/defm_adapter_rgb_16k_{seen,unseen}.
- docs/new_idea.md: the wrist depth is embedded by DeFM (github.com/leggedrobotics/defm @ 4849a36, Apache-2.0; ViT-S/14, chosen by the user), a depth foundation model pretrained on ~60M depth images. It replaces the from-scratch conv encoder of the depth adapter; the rest is unchanged: zero-gated residual on the wrist RGB tokens, depth dropout 0.25, 2 mm Z noise, warm start from lora_split/10000, +6000 LoRA steps on the 16k LR curve.
- DeFM is frozen and ported to JAX (scripts/pi05/defm_jax.py). Its input is DeFM's metric 3-channel encoding of the same [0.05, 0.5] m wrist depth, and it outputs 16 x 16 x 384 tokens on the SigLIP wrist grid. A trainable MLP (384 -> 1024 -> 2048) then applies the zero-init gate. Serving casts all weights to bf16 (as openpi does for SigLIP); training uses float32.
- Checks:
  - parity with the torch model on the pretrained weights: max token difference 1.7e-5 at token std 1.48;
  - 6 tests in tests/test_pi05_depth.py pass;
  - dummy-Gemma CPU smoke: gate 0 leaves the actions unchanged, gate > 0 changes them, the fusion gets gradients and the ViT gets none.
- Server: weights in data/pi05/defm/defm_vit_s14.npz; pipeline logs/defm_pipeline.sh (tmux window defm) trains lora_split_defm, then runs exact-entry, 1000-sim-step rollouts on the 147 paired scenes. (finished).

## DeFM + 10-state TCP history (training, 2026-10-30)
- Requested by the user: DeFM wrist depth (as above) plus a stack of the last 10 measured TCP states, LoRA, 16k steps.
- State: 10 x 10-D TCP (xyz, rot6d, gripper; absolute world frame, as the current state), 30 Hz, oldest first, current last; before the episode start it repeats the entry pose. All 100 numbers are discretised into the prompt (pi0.5 style), so max_token_len is 448 (worst case measured: 422 tokens).
- Differences from the DeFM run above: fresh from pi05_base (not warm-started), one cosine over 16k steps (batch 32). RGB lora_split/15999 was 10k + a resume to 16k, so the schedules are not identical.
- Training: LeRobot delta_timestamps on "state" (pi05_rlbench.install_state_history; openpi checkout unmodified). Serving: pi05_policy_server stacks the request's "tcp_history" (rollout --send-tcp-history / PI05_HIST=1: the measured TCP after each executed waypoint since the handoff, history reset at the handoff). Rollout history is per executed waypoint, not wall-clock 30 Hz.
- Checks: 8 tests in tests/test_pi05_depth.py pass (CPU); on the real dataset the history equals parquet rows t-9..t with entry padding; --dry-run OK. Rollouts not run.
- Server: logs/hist10_train.sh (tmux window hist10) -> runs/pi05_lora/checkpoints/pi05_rlbench_manip_hist10/lora_split_defm_hist10; own norm stats (100-D state). Training finished (16k, 4.1 s/step).
- Validation at step 10000 (user request; servers on GPU 0; exact entry, 1000 sim steps, 147 paired scenes; logs/hist10_eval10k.sh):

  | Model | Success | Seen | Unseen |
  |---|---|---|---|
  | RGB lora_split/10000 | 86/147 (59%) | 45/75 | 41/72 |
  | DeFM @16k | 83/147 (56%) | 45/75 | 38/72 |
  | DeFM + 10-state history @10k | 61/147 (41%) | 33/75 | 28/72 |

  - Paired vs RGB@10k: 2 history-only, 27 RGB-only (exact McNemar p < 0.001); vs DeFM@16k: 2 vs 24 (p < 0.001).
  - Largest losses: open_box 4/10 (RGB 10/10), press_switch 4/10 (8/10), open_microwave 1/10 (RGB 4, DeFM 7).
  - Failures end at the 1000-query cap twice as often as RGB (40 vs 18) with about twice the IK failures: the arm stalls. Hypothesis (unverified): with a stationary history the policy keeps predicting no motion (copycat / causal confusion). The 16k checkpoint is not evaluated.
  - Output: runs/steps1000_defmhist10k_{seen,unseen}, runs/defmhist10k_vs_rgb10k_defm16k_{seen,unseen}.
- Evaluation at step 15999 (GPU 1, same protocol; logs/hist10_eval16k.sh): 68/147 (46%; seen 39/75, unseen 29/72) vs RGB@16k 79/147 and DeFM@16k 83/147.
  - Paired: vs RGB@16k 6 vs 17 (p = 0.035); vs DeFM@16k 6 vs 21 (p = 0.006); vs its own 10k 14 vs 7 (p = 0.19).
  - Still behind on open_box (2/10 vs RGB 9, DeFM 10) and open_microwave (3/10 vs DeFM 7); ahead only on press_switch (7/10 vs 6 and 4).
  - Failures still hit the 1000-query cap twice as often (37 vs 19 for RGB and DeFM): the stall pattern remains.
  - Output: runs/steps1000_defmhist16k_{seen,unseen}, runs/defmhist16k_vs_rgb16k_defm16k_{seen,unseen}.

## RoboDojo (read-only look, 2026-10-21)
- RoboDojo @ f57e163 (shallow clone in git-ignored ext/RoboDojo): Isaac Sim benchmark, eval-only (task rewards/scores,
  no scripted experts), robots ARX X5 (+ a Franka "support" arm config). HF dataset RoboDojo-Benchmark/RoboDojo has
  data/{RoboDojo, RoboDojo_depth, *_lerobot_v21/v30_video, RoboDojo_real, demo}; all sim data on dual arx_x5.
- Downloaded 1 episode: data/raw/robodojo/hang_mugs/arx_x5/data/episode_0000000.hdf5 (sha256 99518ec8...,
  hang_mugs has 100 eps / 49 GB) + its 3 preview mp4s. 512 frames at 25 Hz, 6-DoF arms + 1-D gripper, state/action
  joint + ee pose (+ delta ee), head + 2 wrist cams 640x480 JPEG, K fx 288.1, per-frame extrinsics. Images are clean
  (Isaac RTX); layout is the RoboTwin-style HDF5 with small key differences (extrinsic_matrix, single K, float64,
  `instruction`). Not usable as FR3-duo demos (different arm, 6 vs 7 DoF, gripper, cameras).
- Denoiser fix (2026-10-21): SAPIEN 3.0.0b1 bundles OIDN 2.0.1 whose CUDA module has cubins for sm_70/75/80/90 only
  and no PTX -> on Blackwell (sm_120) OIDN fails and RoboTwin's ray-traced frames (32 spp) stay undenoised.
  `scripts/robotwin/swap_sapien_oidn.sh` (setup phase `oidn`) installs official OIDN 2.3.3 (cubins incl. sm_100/120)
  into sapien/oidn_library via the 2.0.1 file names SAPIEN preloads; original kept in oidn_library.orig_2.0.1
  (`swap_sapien_oidn.sh restore`). Smoke render (`--rt`): grain (median |img - blur7|) head 0.74 -> 0.07, wrist
  1.06 -> 0.04; denoiser on/off were identical before. hanging_mug seed 4 re-collected: 0 OIDN errors, episode grain
  3.0-4.1 -> 0.13-0.23; 418 frames vs 359 before (cuRobo planning is not run-to-run deterministic).
  Old noisy demo kept at RoboTwin/data/demo_smoke_fr3duo/hanging_mug_oidn201.

## RoboDojo tasks with the fr3-duo in RoboTwin (collection running, 2026-10-22)
- Server layout: all entryVLA code, configs and inputs live in `~/ws_tony/entry-VLA` (scripts/robotwin, src sim/robotwin,
  configs/robotwin; git-ignored ext/fr3_duo_inputs = SRDF, franka_description meshes, Panda spheres). The separate
  entryVLA_robotwin copy and ad-hoc ~/ws_tony scripts were removed; old logs moved to entry-VLA/logs/robotwin.
- `scripts/robotwin/collect_robodojo_fr3duo.sh` runs RoboTwin's own `collect_data.sh` per task (hanging_mug,
  blocks_ranking_rgb, place_dual_shoes) with `demo_robodojo_fr3duo.yml` (20 demos, domain randomization off: table
  texture/height, background, light, head camera fixed). Object poses random per seed; mug and shoe models are drawn
  from 10 variants each by the task code; blocks_ranking_rgb has fixed R/G/B cubes (pose-only variation).
- Output: `entry-VLA/data/raw/robotwin/demo_robodojo_fr3duo/<task>/fr3_duo/` (RoboTwin HDF5 + mp4), logs
  `entry-VLA/logs/robotwin/demo_robodojo_fr3duo_<task>.log`. tmux train_VLA_tony window `robodojo`, GPU 1.
- Done 2026-10-22: 20/20 demos per task, 0 tracebacks. Expert seed search: hanging_mug 20/111 seeds, blocks_ranking_rgb
  20/20, place_dual_shoes 20/51 (rejections incl. "unstable objects: 041_shoe"). Sizes 689/750/767 MB.
  Instructions: RoboTwin's predefined templates (description/task_instruction) + per-model object descriptions,
  filled offline per seed (no API calls at collection).
- Server ext/ (2026-10-22), as in the local checkout: RoboTwin moved to `entry-VLA/ext/RoboTwin` (editable cuRobo
  .pth/direct_url repointed, `update_embodiment_config_path.py` + embodiment phase rerun; smoke render and cuRobo
  MotionGen warmup OK), RoboDojo @ f57e163 at `ext/RoboDojo` (setup phase `robodojo`), OIDN 2.3.3 at `ext/oidn`.

## Coarse video-language segmentation, Stage 1 (2026-10-22)
- Spec `docs/Video_language_segment.md`. Code `src/entry_vla/perception/video_segment.py` (`segment_video`), `vlm_client.py`
  (vLLM HTTP helpers moved out of `cosmos_phase_split.py`), `Qwen3VLGrounder.generate()`; CLI
  `scripts/phase_split/video_language_segment.py`, config `configs/video_segment.yaml`, `tests/test_video_segment.py` (mocked).
- Backends: `cosmos3`/`vllm` (OpenAI-compatible server, frames or video mode), `qwen3vl` (transformers, HF cache only,
  frames mode). Frames mode = frames nearest to 2 fps targets on real per-frame PTS (PyAV, else OpenCV POS_MSEC;
  OpenCV 4.5.4 reports 0 ms for all frames -> refused), each preceded by `t=<s>s`. Prompt `coarse_v1` = spec prompt +
  appended timing / vocabulary / enum block. Validation: action vocabulary, arm/result enums, types, times in
  [0, duration] (±0.25 s clipped), start <= end, distinct IDs, known starts non-decreasing; overlaps/gaps kept;
  1 format-correction retry. Derived `approx_*_frame` = nearest real frame.
- Times are on the mp4 timebase: RoboTwin writes mp4s at a fixed 30 fps, so video seconds need not equal sim seconds.
- Default output is beside the video, i.e. inside `data/raw` for RoboTwin demos: pass `--output` under `data/entry_process`.
- Tests: 23 passed (entryvla); system Python 22 passed, 1 skipped. Full suite 164 passed, 10 skipped.
- Server check (files copied into the dirty server tree, not pulled): Qwen3-VL-4B, `cosmos3` env, GPU 1, hanging_mug
  ep 0 (374 frames, 12.47 s at 30 fps, 26 frames sent): valid on attempt 0, 14.7 s, 4 actions pick_up/rotate/place/hang.
  Not checked against the video: all four claim the left arm and "success", and the boundaries are back-to-back,
  while the earlier hanging_mug demo had the right arm hanging. Output
  `data/entry_process/robotwin_coarse/hanging_mug/episode_0000000/qwen3vl_4b.json`.
- Clips: `write_action_clips` / CLI `--clips` or `--clips-from <result.json>` cut one mp4 per action from the frames whose
  real timestamps lie in [start, end] (source frame rate, H.264 via ffmpeg else OpenCV mp4v, burned-in id/action/arm/
  object/interval/t/frame label, `index.json`); unknown-time actions are skipped. Server ffmpeg: robotwin env only.
  hanging_mug ep 0 clips in `.../episode_0000000/qwen3vl_4b_clips/`. Stills contradict the Qwen answer: at 5.5 s
  ("rotate") the mug stands alone on the table; at 7.5 s an arm from the other side grasps it.
- Serving: `scripts/phase_split/serve_vlm.sh serve cosmos3|qwen38_27b` (env cosmos3, GPU 1, :8000, image limit 64) in a
  tmux window; `download qwen38_27b`. Backend `qwen38` = vLLM + card instruct sampling, thinking off (`extra_body`).
- Cosmos3-Nano, hanging_mug ep 0 (2026-10-22): frames mode valid on attempt 0 (32 s, 2938 prompt tokens), 4 actions on a
  3 s grid, all left arm, all "success". Video mode failed validation twice (`place_down` not in vocabulary, even after the
  correction message): `cosmos3_video.failed.json`. Server stopped afterwards.
- Demo content (1 fps head-camera stills, rough): image-left arm grasps the mug 0-3 s, rotates and sets it down by ~5 s;
  image-right arm grasps it ~6-8 s and hangs it ~8-12.5 s. Qwen3-VL-4B and Cosmos3 both miss the second arm and mirror the
  instruction's verbs.
- Qwen/Qwen3.8-27B (bf16, 55.6 GB, `Qwen3_5ForConditionalGeneration`) downloaded to the server HF cache (1 h 38 min).
  vLLM 0.21 serve needs `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer top-k JIT, no nvcc) and `--max-num-seqs 16` (hybrid
  model: default 1024 > 654 Mamba cache blocks); both in serve_vlm.sh. Ready in ~140 s on GPU 1.
- hanging_mug ep 0, second instruction "Use your left arm to pick the mug, place it in the middle, then use right hand to
  pickup and hang it onto the rack." (2026-10-23; outputs `*_instr2.json` + clips): Qwen3.8 frames 4 actions left pick
  0-4 / place 4-6.5 / right pick 7-9 / right hang 9-12.4 (closest to the stills); Qwen3.8 video merges right pick into hang;
  Qwen3-VL-4B same 4-step structure; Cosmos3 video 3 actions (pick, "lift", right hang), Cosmos3 frames rejected twice
  (`place_in_middle`, `hang_onto_rack`). With the original instruction every model reported left arm only + "rotate".
  Same video, structure follows the instruction: arm assignment and step list are largely instruction-driven, not
  video-grounded. observed_result is "success" in every answer. Video mode uses ~1.7k prompt tokens vs ~3k for 26 frames.

## Event-based fine decomposition, Stage 2 (2026-10-23)
- Method `docs/event_base_segment.md`. Code `src/entry_vla/perception/event_segment.py`, CLI
  `scripts/phase_split/event_phase_split.py`, config `configs/event_segment.yaml`, simulator signals
  `scripts/robotwin/replay_object_states.py`; tests `tests/test_event_segment.py` (13, synthetic; the 6 acceptance tests).
- Primitives idle/approach/grasp/lift/transport/place/release/retreat/push/touch/unknown; phases `transit` (= earlier
  "transition") and `manipulation`; entry = onset - pre_frames. Stage 1 actions refined by order-preserving DP alignment.
- RoboTwin HDF5 lacks object pose, contact, depth, sim time; gripper value is the drive command. Replay (seed + stored joint
  paths, collect_data.main with a replaced run(), `_take_picture` hooked): hanging_mug ep 0, 374 frames, success, TCP
  match to HDF5 6e-5 mm. HDF5 `frequency=15` is save_freq (0.06 s steps, repeated frames); mp4 30 fps (12.47 s video vs
  20.2 s sim). Frame i identical across replay / mp4 / HDF5 (HDF5 drops the last).
- Found in the replay: fingers close before contact and finish opening after it -> gripper events detected on the
  aperture itself; the left arm never rotates the mug (<= 3 deg), the right arm turns it ~90 deg while carrying.
- hanging_mug ep 0 outputs `data/entry_process/robotwin_fine/hanging_mug/episode_0000000/<stage1 run>/` (server), 7 Stage 1
  inputs + HDF5-only. Results table in the method doc section 8. Thresholds set on synthetic cases, checked on this one
  episode only; no other episode or task run yet.
- Tests: 179 passed, 10 skipped (entryvla).

## Qwen-only three-stage decomposition, 3 tasks (2026-10-23)
- Pipeline `scripts/phase_split/run_decomposition.sh` (MODE=per_arm default): per-arm videos
  (`scripts/robotwin/make_multiview_video.py --arm`, context from calibration) -> Stage 1 `coarse_v2_arm`
  (`segment_video_per_arm`) -> replay -> Stage 2 `label_arm_multi` -> Stage 3 `verify_segments_vlm.py`
  (`perception/segment_verify.py`: describe, claim, false-claim controls) -> `annotation.json` with benchmark labels.
- Stage 2 changes: several objects per arm, closed state from gripper events (wide objects), event-based gripper
  evidence, object-aware spans/end states, alignment by min-cost assignment (order DP swapped simultaneous arms),
  side words dropped from actor tokens, place may end on a target. Replay: unique actor ids + render colours.
- Episode 0 of hanging_mug / blocks_ranking_rgb / place_dual_shoes, Qwen3.8-27B (GPU 1, server stopped after):
  results table in docs/event_base_segment.md 11.5 (Stage 3 verified 4/14 physically grounded steps, rejected 8/8
  Stage-1-only steps, accepted 0/33 false controls). Outputs under data/entry_process/robotwin_{views,states,coarse,fine}
  on the server; final verification in `<fine>/qwen38_27b_v2arm/verify_wrist/`.
- Tests: 188 passed, 10 skipped (entryvla).

## Three-stage decomposition on DualRLBench, episode0 of 10 tasks (2026-10-23)
- Inputs from `data/raw/dual_rlbench_eval` (scene dual_rlbench_fr3duo_v2; right_open_drawer has no frames):
  `scripts/phase_split/extract_rlbench_signals.py` (peract2 env; object clouds from 4 exo RGB-D + masks, hand-object
  distance, touch-force contact; robot ids = per-episode detection + scene union
  `data/entry_process/rlbench_signals/robot_ids_dual_rlbench_fr3duo_v2.json`), `make_rlbench_arm_videos.py`
  (FRONT+WRIST, wrist-only, 20 fps), runner `scripts/phase_split/run_decomposition_rlbench.sh`.
- Stage 2 fixes from these tasks: no place without a release (pick_up_cup ends holding), `move` for an arm with no
  interaction, contact with a gripper closed beforehand = push/touch (push_button), push-like actions span the whole
  interaction. Stage 3: default clip padding for non-pick/place actions (crash fix).
- Results (Qwen3.8-27B): Stage 2 placed the right-arm action(s) in all 10 tasks; Stage 1 added a copy for the idle left
  arm in 9/10 tasks (11 actions) - all unverified by Stage 2 and rejected by Stage 3 (dropped). Stage 3 verified 2/15
  physically grounded steps (basketball pick_up, press_switch); false controls accepted 1/46. Outputs:
  data/entry_process/rlbench_{signals,views,coarse,fine}/<task>/episode0 on the server.

## Per-arm URDF tints on decomposition videos (2026-10-23)
- `src/entry_vla/geometry/urdf.py` (URDF tree, FK incl. mimic, primitive/mesh geometry), `src/entry_vla/perception/arm_masks.py`
  (painter's-algorithm mask render from link meshes + K/T_WC, optional depth occlusion, overlay, TCP residual check;
  hand / fingers / wrist camera are untinted occluders, `untinted_links`),
  `configs/arm_masks.yaml` (left magenta, right yellow, alpha 0.35, collision meshes), `tests/test_arm_masks.py` (9 offline tests).
- RoboTwin: `make_multiview_video.py --arm-masks` (fr3-duo URDF at the embodiment `robot_pose`, HDF5 joints, per-frame
  OpenGL extrinsics). Recorded ee pose = hand + (0,0,-0.04) in the hand frame; FK residual ~2 mm median (2 tasks).
- DualRLBench: `export_rlbench_kinematics.py` (peract2 env; joints, fingers, TCP, K/T_WC, `--depth`) then
  `make_rlbench_arm_videos.py --arm-masks --kinematics <dir>` (prismatic_fr3_duo URDF at duo_layout `T_W_rail`, joint 4
  +0.0698). put_plate ep0 residual 2 mm; RLBench arm meshes are Panda, the tint uses FR3 collision meshes.
- Camera contexts name the colours (per-arm: "the arm you annotate is tinted X"). Runners: `MASKS=1` writes
  `*_views_masked/` and TAG suffix `_masked`. pytest 184 passed / 17 skipped (system python3).
- Tinted re-run (Qwen3.8-27B on GPU 0, 2026-10-24; 3 RoboTwin + 10 DualRLBench ep0, `qwen38_27b_v2arm_masked`) vs plain:
  grounded steps verified by Stage 3 RoboTwin 2/15 (plain 0/14; both place_dual_shoes picks accepted), DualRLBench 4/17
  (plain 2/15); false controls accepted 0/31 and 0/49 (plain 3/36, 1/46). Stage 1 claims without physical support
  RoboTwin 5 (plain 10), DualRLBench 10 (plain 11): Qwen still gives the idle left arm actions in all 10 DualRLBench
  tasks (2 now arm-corrected to the right arm by Stage 2). One episode per task; no seeds/variance.

## Entry-relative pi0.5 (RGB only) vs absolute, LoRA 10k (2026-10-24)
- lora_split_rel/10000 (state + actions in the handoff TCP frame, dataset local/rlbench_manip_all_rel_train) vs lora_split/10000; exact entry, 1000 sim steps, 147 paired scenes.
- Success: relative 68/147 (46%, CI 38-54) vs absolute 86/147 (59%); seen 36/75 vs 45/75, unseen 32/72 vs 41/72. Paired: 19 absolute-only, 1 relative-only (exact McNemar p ~ 4e-5).
- Losses on press_switch (3/10 vs 8/10), open_drawer (1/10 vs 5/10), open_microwave, put_plate; equal on basketball, open_box, pick_up_cup, push_button.
- Point-cloud variant (lora_split_rel_pc) resumed from step 8000 after its training was killed at 9370; evaluation pending.
- Point-cloud variant (lora_split_rel_pc/10000, entry-relative + wrist point-cloud tokens 0.07-0.2 m read only by the actions): 73/147 (50%); seen 37/75, unseen 36/72. vs relative RGB 68/147: 13 pc-only, 8 rel-only (p ~ 0.38); vs absolute 86/147: 18 abs-only, 5 pc-only (p ~ 0.01). Output: runs/rel_vs_abs_10k_3way_{seen,unseen}.

## Skill-library decomposition (2026-10-25)
- `src/entry_vla/perception/skill_decompose.py`, `scripts/phase_split/{skill_segment,skill_refine,skill_qa_pack}.py`,
  `run_skill_library.sh`, `configs/skill_library.yaml`, `docs/skill_library_decomposition.md`, `tests/test_skill_decompose.py` (14).
- Stage 0 Qwen text plan of core skills -> Stage 1 per-arm skill segmentation on tinted ego + wrist video, tiled in plan
  order -> Stage 2 ordered DP grounding (pick+place units on one grasp interaction), phases motion_planner / vla / none,
  entry from planner pauses -> Stage 3 Qwen check (claim or own-description support).
- Run on 13 ep0 tasks (Qwen3.8-27B, GPU 1): 26 grounded skills, 17 accepted, 9 needs_review, 1 no_physical_event
  (hanging_mug "rotate", correctly absent). Claude review (3 rounds, 4/4/3 agents): plans + arms right in 13/13; all
  accepted labels correct; needs_review all real (Stage 3 false negatives). Round-3 grades: 5 good, 7 acceptable, 1 poor
  (shoes place entries; fixed after, not re-reviewed). Known: shoes S4 entry marginal; Stage 3 unreliable as a filter;
  Stage 1 still invents claims for the idle arm (Stage 2 overrides). Outputs `data/entry_process/skill_library/<task>/<ep>/qwen38_skill_v1/`.
- pytest 199 passed / 17 skipped (system python3).
- 20 more RoboTwin tasks, 1 demo each (2026-10-25, config demo_single_fr3duo, TASK_TIMEOUT 1800 s, GPU 1 shared with a
  pi05 training run): all 20 succeeded, merged into the same `demo_robodojo_fr3duo/` folder (23 tasks, 2.8 GB).
  Seeds needed: handover_block 28, put_bottles_dustbin 12, shake_bottle 6, beat_block_hammer 3, pick_dual_bottles 2,
  the other 15 tasks 1. Expert replay only (no policy evidence).

## Skill library on 20 RoboDojo fr3-duo tasks + single / dual-arm phases (2026-10-25)
- 20 single-demo tasks (`demo_single_fr3duo`, moved to `data/raw/robotwin/demo_robodojo_fr3duo/<task>/`) decomposed
  by `scripts/phase_split/run_skill_library_batch.sh` (waits for collection ALL_DONE, replay + tinted videos, Qwen on
  GPU 0 because a pi05 policy server held GPU 1). Final: 58 plan skills + 2 detected handovers, all grounded; 35/58
  plan skills accepted.
- New in Stage 2: dual skills (plan arm `both`, handover), physical dual / handover detection, per-phase coordination
  (single / dual_same_object / dual_parallel), held (tool-use) skills, second pass for out-of-order steps, commanded-
  gripper grasps, articulation links + proximity contact in the replay signals.
- Claude review of 6 tasks (before the handover fixes): pick_dual_bottles, beat_block_hammer good; blocks_ranking_size,
  lift_pot acceptable; handover_block, put_bottles_dustbin poor -> handover detection / timing added and re-run (not
  re-reviewed). Known: lift_pot's final lift (88-95) is a carry with holding=false; hanging_mug "rotate" grounded on
  measured rotation (reviewer doubted it). pytest 206 passed / 17 skipped.
- 2026-10-26, 20 demos per task (collection `logs/robotwin/collect_20x20_fr3duo.log`, same folder, episodes appended):
  batch now takes `EPS=all JOBS=6 GPU=auto`, skips finished episodes, prints `skill_library_summary.py`. Fixes from
  episodes 1-5: tool named after "with" -> held skill; strike searched to the interaction end (extended held, not for
  rotate / before a place); object-target contact within 6 mm; place cost checks table vs named target; size words
  (large / medium / small); wrong object > skip and charged per record. Stage-2-only re-check of 78 episodes: only
  blocks_ranking_size changed (now correct in 6/6). pytest 210 passed / 17 skipped.
- Done 2026-10-26: 460 episodes (23 tasks x 20), 1508 skills: 913 accepted, 500 needs_review, 95 no_physical_event; 93
  two-arm skills, 62 handovers. Summary `logs/phase_split/skill_library_summary_qwen38_skill_v1.txt`. A Stage 1 answer
  that leaves out a skill now means "not performed" (4 episodes had failed on it).
- Claude review of episode 7 of all 23 tasks: good 8, acceptable 8, poor 7 (open_microwave, stamp_seal,
  place_burger_fries, handover_block, put_bottles_dustbin, blocks_ranking_size, stack_bowls_three). Main open issues:
  Stage 3 labels unreliable both ways (wrong skills accepted on describe-only support, correct ones needs_review); grasp
  interactions the plan lacks are dropped (burger_fries left box, failed handover re-pick); same-description objects
  mis-assigned (bottles, identical bowls); Stage 0 merges / splits skills (burger+fries, microwave pull+open, laptop
  "lift" -> pick_up, "stack" for side-by-side); place entry often right after the lift (fixed_lead).

- LIBERO (2026-10-26): one-arm support (Panda = arm 'right'): `scripts/libero/replay_libero_states.py` (LIBERO env,
  private `LIBERO_CONFIG_PATH=data/entry_process/libero_cfg`), `scripts/libero/make_libero_arm_video.py`, libero branch
  of `run_skill_library.sh`, `run_skill_library_libero_batch.sh`. Checked end to end on the official libero_goal
  open_the_middle_drawer demo_0 (replay success, S1 open grounded on the middle drawer, VLA 70-131). Batch run on the
  20 replayed demos (`WAIT_AFTER=unfilled:` waits for the fill phase's ALL_DONE): 55 skills, 41 accepted,
  9 needs_review, 5 no_physical_event (`logs/phase_split/skill_library_summary_libero_qwen38_skill_v1.txt`).
  Not reviewed by eye yet. Open issues: Stage 0 adds "open drawer / microwave door" steps in KITCHEN_SCENE4/6 with
  no matching contact (the scene likely starts open); LIVING_ROOM_SCENE5 matches "white mug" to the white-yellow mug,
  leaving porcelain_mug_1 unexplained; LIVING_ROOM_SCENE6 has no place event for the pudding; Stage 3 calls presses
  and pushes "place".

## Entry-relative + point cloud at 16k vs absolute RGB at 16k (2026-10-25)
- lora_split_rel_pc resumed 10053 -> 16000 (--resume --steps 16000, as lora_split); compared at 15999 with lora_split/15999. Exact entry, 1000 sim steps, 147 paired scenes.
- Success: rel+pc 70/147 (48%, CI 40-56) vs absolute RGB 79/147 (54%); seen 38/75 vs 44/75, unseen 32/72 vs 35/72. Paired: 17 absolute-only, 8 rel+pc-only (exact McNemar p ~ 0.11).
- rel+pc did not gain from 10k -> 16k (73 -> 70/147); absolute RGB also fell (86 -> 79/147). Output: runs/relpc_vs_abs_16k_{seen,unseen}.
- Topped up to 20 demos each (2026-10-26, same 20 tasks, resumed from seed.txt; existing episode 0 kept): all 20 tasks
  20/20, 0 tracebacks, no timeouts. Dataset now 23 tasks x 20 demos = 460 demos, 15 GB. Seeds tried for 20 successes:
  pick_dual_bottles 978, handover_block 833, put_bottles_dustbin 354, turn_switch 105, beat_block_hammer 82, the rest
  20-42 (the fr3-duo expert rarely solves the first four; their demos come from a narrow subset of object placements).

## LIBERO demos: 20 tasks, 1 replayed demo each (2026-10-26)
- Source: official LIBERO human teleop demos (single stock Panda, HF `yifengzhu-hf/LIBERO-datasets`), suites LIBERO-10 and LIBERO-Goal, kept untouched in `data/raw/libero/official/`.
- Replay: OpenVLA's `regenerate_libero_dataset.py`, run unchanged through `scripts/libero/regenerate_libero_dataset_lite.py` (supplies its two LIBERO helpers so OpenVLA's model package is not imported). The script restores the demo's first sim state, replays its actions, saves 256×256 agentview + wrist RGB, drops no-op actions and keeps only replays that reach the goal.
- Result: `data/raw/libero/replay/<suite>/<task>_demo.hdf5`, one `demo_0` per task (1.5 GB), official attrs copied in. Demo 0 replayed successfully for 15 of 20 tasks. The `fill` phase used official demo 1 for 4 tasks and demo 2 for one (`put_the_wine_bottle_on_the_rack`). `data.attrs['replay_source']` records the official demo used.
- Commands: `bash scripts/libero/collect_libero_replay.sh env|download|replay|fill` (server, tmux `train_VLA_tony`, GPU 1).

## Observation-only contact estimate vs simulator contacts, RoboTwin fr3-duo (2026-10-27)
- Question: can Stage 2 find contacts and entries without simulator contacts, using only what a real robot has?
  Estimate = wrist depth camera (centre-strip ROI, points between the fingers, gap ahead of the fingertips; fixed
  hand-eye calibration) + gripper state (commanded closed but stalled open = holding something). No object poses or
  identities: one anonymous object per arm. Code: `scripts/phase_split/wrist_contact_signals.py`, config
  `wrist_depth:` in `configs/event_segment.yaml`; ground truth = the same Stage 2 on simulator contacts.
- Run: `bash scripts/phase_split/run_wrist_contact_batch.sh` (server, GPU 1), 23 tasks x 20 episodes, 0 failures.
  Both libraries from the same Stage 1 output, current code, no Stage 3. Tuned on dev episodes 0-1; reported on
  eval episodes 2-19 (414 episodes). Table: `logs/phase_split/wrist_contact_compare.txt` (+ `.json` per episode).
- Eval result (estimate vs simulator): contact-frame IoU 0.82; 96% of simulator interactions found, 87% of estimated
  ones real; median onset 8 frames late (the camera sees the object before the pads touch it, and the grasp test
  needs the closed gripper to stall). Of 1266 skills grounded on simulator contacts, 1162 (92%) are also grounded on
  the estimate, with the same arm in 92%. Entry: median 4 frames / 1.6 cm from the simulator entry, 53% within 2 cm,
  p90 19.6 cm (the tail is wrong-skill or wrong-arm matches).
- Fails: presses/pushes with a closed gripper (click_bell 0/17 grounded, turn_switch and beat_block_hammer partly):
  the closed fingers leave no space between them in the ROI and nothing stalls, so there is no evidence. Fix to try:
  a fixed-width slab in front of the closed fingertips. blocks_ranking_size: right arm vs left arm swapped in ~40%
  of skills (entry error 147 frames); not diagnosed yet. Anonymous objects mean Stage 2 cannot tell two blocks apart.
- Media for checking by eye (2026-10-27): `WHICH=s2gt|wrist bash scripts/phase_split/run_compare_media.sh` added
  timeline.png (title names the contact source), contact_sheet.png and skill_clips/ to all 460 libraries of both
  `skill_library_s2gt` and `skill_library_wrist`, same layout per task/episode; 0 failures, libraries unchanged.

## Single-arm pi0.5 dataset from the skill libraries, wrist + head RGB (2026-10-28)
- `scripts/pi05/export_pi05_skill_lerobot.py`: one LeRobot episode per manipulation (VLA) phase of each RoboTwin skill
  record (simulator-contact libraries `data/entry_process/skill_library`), the skill arm's wrist RGB only, TCP state and
  derived next-TCP actions in the entry-pose frame (arm-agnostic until arm allocation exists), skill vla_instruction as
  prompt, native 0.06 s steps. Split by episode: val = episodes 18-19. Segments over 300 frames dropped (expert
  retries in open_microwave / shake_bottle / open_laptop); needs_review skills kept (physically grounded).
- Exported on the server: `data/pi05/local/robotwin_skill_wrist_train` 1240 segments / 60508 frames, `_val` 143 / 6790,
  plus `*_segments.json` indexes. `train_pi05.py --cameras wrist --config-name ...` masks the other image slots.
- Tests: `tests/test_pi05_skill_export.py` (5 offline + 1 openpi, passed on the server). Training handed to the
  "entryVLA" session (LoRA, suggested horizon 16, 10k steps); not run from here.

## RoboTwin skill pi0.5, wrist RGB only (STOPPED 2026-10-28: spec error, not a result)
- Requested by the user via the skill-export session; dataset local/robotwin_skill_wrist_train (1240 segments, 60508 frames; entry-frame state/actions; export scripts/pi05/export_pi05_skill_lerobot.py, commit a0c076f).
- Run: train_pi05.py --config-name pi05_robotwin_skill_wrist --cameras wrist --lora --action-horizon 16 (~1 s at 0.06 s/step) --steps 10000 --batch-size 32 --save-interval 2000, GPU 1, XLA mem fraction 0.6 (another job holds ~6 GB). tmux window skill_wrist, log logs/pi05_skill_wrist_lora.log, checkpoints runs/pi05/checkpoints/pi05_robotwin_skill_wrist/skill_wrist_lora.
- Started cleanly (norm stats computed, loss 0.13 -> 0.11 by step 100), then stopped at step 309 with no checkpoint: the spec is wrist + egocentric (head) RGB, not wrist only ("RGB only" meant no depth). Replacement: dataset local/robotwin_skill_wristhead_{train,val} with --cameras wrist,head (command pending from the export session).

## Deployment: skill composition and execution (2026-10-28)
- Method `docs/deployment_skill_composition.md`. Code `src/entry_vla/deploy/{task_graph,components,monitor,runtime}.py`,
  CLI `scripts/deploy/compose_and_execute.py` (`plan`, `run-mock`, `--dry-run`), config `configs/deploy.yaml`,
  tests `tests/test_deploy.py` (10, mocked model answers + MOCK backend).
- Stage 0: same skill vocabulary / plan rules as data curation, plus model-written `depends_on`, success and failure
  conditions (template fallback); object dependencies; arm allocation (instruction > holding arm > object side >
  balance; handover giver / taker); one FSM per arm; library selection sets the VLA time budget (2 x p90, 5-60 s).
- Runtime: per skill entry -> planner transit -> settle (two-arm skills hand over together) -> flush -> VLA + video
  monitor (2 consecutive answers) or timeout; scheduler runs independent arms in parallel; a failed skill ends the
  episode (no re-execution yet). Task success = simulator predicate, labelling only.
- Verified: pytest 242 passed / 12 skipped (entryvla); CLI --help, both dry runs, `run-mock` seed 0 (mock + oracle
  entry + oracle monitor: all skills accepted, 43 steps). No model server, simulator or VLA was run.
- Not implemented: RoboTwin SimBackend adapter, cuRobo ArmPlanner, one-arm pi0.5 skill server + ArmPolicy client,
  observation-only entry-diffusion predictor, re-execution. Pending user-run: `compose_and_execute.py plan` on the
  server (model server up) to check real Stage 0 graphs.
- Spec corrected (2026-10-28): cameras = skill arm's wrist + egocentric head RGB (no depth); the wrist-only run was
  stopped at step 309. Re-export `--cameras wrist,head` (default) with arm-prefixed prompts ("right arm: ..."; the head
  view shows both arms): `data/pi05/local/robotwin_skill_wristhead_train` 1240 / 60508 frames (5.3 GB), `_val` 143 /
  6790. Training config `pi05_robotwin_skill_wristhead` / `skill_wristhead_lora` handed to the "entryVLA" session.
  The wrist-only exports `robotwin_skill_wrist_*` (3.1 GB) are superseded.

## RoboTwin skill pi0.5, wrist + head RGB (trained 2026-10-28)
- Dataset local/robotwin_skill_wristhead_train (1240 segments, 60508 frames; same segments/split as the wrist-only export; head -> base_0_rgb, wrist -> left_wrist_0_rgb, right_wrist_0_rgb masked; arm-prefixed prompts; code commit 20c38c9).
- Run: train_pi05.py --config-name pi05_robotwin_skill_wristhead --cameras wrist,head --lora --action-horizon 16 --steps 10000 --batch-size 32 --save-interval 2000, GPU 1, XLA mem fraction 0.6. tmux window skill_wristhead, log logs/pi05_skill_wristhead_lora.log, checkpoints runs/pi05/checkpoints/pi05_robotwin_skill_wristhead/skill_wristhead_lora.
- First 100 steps: 3.9 s/step (~11 h), loss 0.13 -> 0.12; 59 GB on GPU 1 = the 0.6 XLA preallocation (not a profiled peak). Finished 10000 steps in 12.9 h, final logged loss 0.0034; checkpoints 2000-8000 and 9999. Not evaluated: needs the offline val adapter and a RoboTwin rollout server.
- Offline val eval (2026-10-28): `scripts/pi05/eval_pi05_skill_offline.py` (H-step chunk error on the val LeRobot set,
  per task / skill / arm / coordination, hold-pose baseline). Checked on the server: tests, --dry-run (143 segments,
  1415 samples at stride 5), val loading. Not run on any checkpoint yet. Wrist-only exports deleted.

## Stage 0 + 1 with a hosted model: DeepSeek V4.1-Flash, one episode (2026-10-28)
- **What:** new backend `deepseek` (`video_segment.BACKENDS`, `configs/video_segment.yaml`): DeepSeek's OpenAI-compatible API, model `deepseek-flash` (text + images, no video input, so frames mode only). The key is read from `$DEEPSEEK_API_KEY` and is never stored in a config or the repo. `vlm_client.post` takes an optional key.
- **Media for Stage 1 alone:** `scripts/phase_split/coarse_media.py` writes one clip per skill, a labelled full video per arm and a timeline comparing several coarse JSONs. No Stage 2 is needed.
- **Run (one episode, hanging_mug episode 0, server):** `skill_segment.py --backend deepseek` → `skill_coarse/hanging_mug/episode_0000000/deepseek_skill_v1.json`; media in `skill_coarse_media/hanging_mug/episode_0000000/deepseek_skill_v1/`.
- **Arm assignment vs the simulator-contact library (s2gt):**
  - The instruction says "left arm", but in the demo the left arm picks up and sets down the mug, and the right arm picks it up again and hangs it.
  - DeepSeek gives pick up / set down to the left arm and pick up / hang to the right arm, which matches s2gt. Its only arm error is the rotation: it gives it to the left arm, while s2gt puts it on the right.
  - Qwen3.8-27B follows the instruction and gives everything to the left arm.
- **Three more tasks (episode 0 each):**
  - *lift_pot* (both arms lift one pot): matches s2gt (both arms pick up together).
  - *handover_block*: arms match s2gt. The handover boundary is earlier than the s2gt contact (right arm receives at frame 130–170; s2gt hands off at frame 220).
  - *place_dual_shoes* (parallel): the per-arm answers are physically right (each arm picks up one shoe and places it), but the Stage 0 plan did not name the shoes apart. It gave two identical "pick up shoe" and two "place shoe" skills with arm "any", and both arms claimed S1 and S3. Stage 1 merging therefore assigned no skill to either arm. Qwen3.8's plan named them "left shoe" and "right shoe". Open fix: a plan rule that names parallel duplicates by side, or merging two arms' claims of one "any" skill as a per-arm pair.
  - The first handover run failed because reasoning used up the 16384-token cap and the JSON answer was cut off. The cap is now 65536.
- **Caveat:** single episodes, not an evaluation. Stage 2/3 were not run on the DeepSeek output.
- **Tests:** `tests/test_coarse_media.py` (3 passed; mocked, no API call).

## RoboTwin demos with the soft-gripper URDF, fr3-duo-soft (v2, 2026-11-01)
- **Embodiment:** `fr3-duo-soft` (`configs/robotwin/fr3_duo_soft.yaml`), built from the user's updated `prismatic_fr3_duo.urdf` (copied to `configs/robots/prismatic_fr3_duo_soft.urdf`). Red wedge-shaped soft pads and a D405 mount on both hands; arms, base and table as `fr3-duo`.
  - TCP 0.195 m below the hand, `gripper_bias` 0.1716; home TCP z 0.2914 so the hand starts where fr3-duo's does. cuRobo spheres: 5 per pad, 3 for the camera mount.
  - **Build fixes.** (1) mplib rejects scaled collision meshes, so the pad STL is written as a unit-scale copy. (2) SAPIEN skips contacts only between a link and its direct parent; the pads sit on their own fixed links, so they collided with the hand and jammed the fingers at ≤ 0.016 m opening. `merge_collision_into_parent` moves the pad collisions onto the finger links (visuals stay on the pad links, which remain in `fix_gripper_name`). Found with `scripts/robotwin/diagnose_seed.py`.
  - Cameras (recollected 2026-11-01, user: head D435, wrist D405, all 640×480; nominal pinhole intrinsics, not calibrated): head D435 (fx 616.67) at the GUI pose xyz (-0.03, -0.45, 1.6), roll/pitch/yaw (0, 64, 90) deg; wrists D405 (fx 390) at the calibrated fr3-duo pose (matches the D405 link). The earlier D435i-wrist / 320×240-head dataset was deleted by the user.
- **Data:** `data/raw/robotwin/demo_robodojo_fr3duo_soft/<task>/fr3_duo_soft/` on the server: 22 of 23 RoboDojo tasks × 20 demos = 440 episodes, 25 GB. Checked on all 440 HDF5 files: equal frame counts across the three cameras, state and actions (61–1897 frames, median 230); stored shape and decoded first/last JPEGs are 640×480; fx 616.67 (head) and 390 (wrists); instructions present. Expert replay only.
  - Seeds tried for 20 demos: handover_block 462, hanging_mug 243, turn_switch 105, move_can_pot 87, lift_pot 48, the others 20–37.
  - Timeouts resumed with `TASK_TIMEOUT=14400` (seed.txt kept): `put_bottles_dustbin` (9 seeds in the first 2 h) and `hanging_mug` (14 demos) both reached 20/20.
  - `pick_dual_bottles`: 0 seeds in 561 tries. Diagnosed seeds 0 and 1: fingers close to 0 m and the bottle is pushed out of the grasp (seed 0: thrown off the table). Rigid long pads vs. a tapered bottle; unresolved, needs a modelling decision (softer gripper drive, shorter pad collision).
  - `hanging_mug` instruction templates without rotation phrases (rotate / turn / flip / spin / twist; the planner only re-places the mug, 2026-11-01): `configs/robotwin/task_instruction/hanging_mug.json`, copied over RoboTwin's `description/task_instruction/hanging_mug.json` (local and server) before the 640×480 recollection reached the task. Reapply after a RoboTwin re-checkout: `cp configs/robotwin/task_instruction/*.json ext/RoboTwin/description/task_instruction/`.
  - The rigid `demo_robodojo_fr3duo/hanging_mug` (20 eps) got the same instructions without re-simulating: `scripts/robotwin/regenerate_instructions.py` repeats RoboTwin's seeded draw (checked first: with the original templates it reproduces all 20 stored JSONs and HDF5 strings exactly) and rewrites `instruction/*.json` and the HDF5 `instructions`; old text in `instruction_backup_with_rotate/`. Skill libraries made earlier from the old instruction are not regenerated.
  - Data from the jammed-finger build is in `data/raw/robotwin/_invalid_jammed_fingers_20261031/` (do not use).
- **Commands (server, tmux `train_VLA_tony`, GPU 1):** `EMB=fr3_duo_soft bash scripts/robotwin/setup_robotwin_server.sh embodiment`, then `CONFIG=demo_robodojo_fr3duo_soft DATASET=demo_robodojo_fr3duo_soft TASK_TIMEOUT=7200 bash scripts/robotwin/collect_robodojo_fr3duo.sh <tasks>` (resumes from `seed.txt`). One-seed diagnosis: `CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/diagnose_seed.py --task <task> --seed <s>`.
- **Tests:** `tests/test_robotwin_fr3_duo.py` (soft variant, merged pad collisions, scaled STL, GUI camera), `tests/test_robotwin_camera_pose.py`; offline, 15 pass.

## RoboTwin deployment of the hanging_mug task graph, 10 training scenes (2026-10-29)
- **Code** (commit 7223cad + follow-up):
  - `sim/robotwin/deploy_backend.py`: cuRobo per TCP target; a VLA-sized move runs in one 0.06 s step.
  - `deploy/dataset_entry.py`: LABELLED ORACLE entries, matched by arm, skill kind and order.
  - `deploy/pi05_skill_client.py`, plus named cameras in `scripts/pi05/pi05_policy_server.py`.
  - Runtime: parking of finished arms; simulator diagnostics in skill records.
  - Scripts: `scripts/deploy/{run_robotwin_deploy.py,.sh,summarize_deploy.py}`. Method:
    `docs/deployment_skill_composition.md`.
- **Run** (server, GPU 0 temporarily, servers stopped after):
  - Episodes 0-9 of `demo_robodojo_fr3duo/hanging_mug`, demo seeds; all are pi0.5 training scenes.
  - Graph: `runs/deploy/hanging_mug/ep0/task_graph.json`, user instruction fixed for all scenes: left pick_up →
    left place → right pick_up → right hang.
  - pi0.5 skill_wristhead_lora/9999; monitor Qwen3.8-27B.
  - Output: `runs/deploy/hanging_mug/robotwin/` (`episode_k.json`/`.mp4`, `summary.md`); log
    `runs/deploy/hanging_mug/logs/robotwin_hanging_mug_10eps.log`.
- **Result: task success 0/10.**
  - Runtime: S1 accepted by the monitor 2/10, and 8 runs hit the VLA time budget (6.7 s). S2 hit its budget (6.1 s)
    2/2. S3 and S4 never started.
  - Simulator check (diagnostic only): S1 grasped and lifted (> 2 cm) in 9/10; in the 10th it was grasped, and the
    monitor accepted before the lift. S2 set the mug down and opened the gripper in 2/2.
- **Main blockers are termination, not the policy:**
  - The 2 × p90 library budget is too short for this policy (first close 1.4-3.9 s after the handoff) plus 2
    consecutive monitor answers.
  - The monitor said "not lifted yet" for 4.5-8.5 cm lifts.
  - After the release, open fingers still around the mug are read as "still holding" (the VLA phase ends at the
    release; the demos retreat with the planner).
  - The fixed "glossy beige" instruction: in episodes 2 and 8 the monitor answered that the mug held was green, not
    beige.
- **Tests:** `tests/test_deploy.py` 14 offline (4 new). Full suite 250 passed / 15 skipped (entryvla).

## RoboTwin hanging_mug, open loop with the retract wait, episode 0 (2026-10-29)
- **Code:**
  - `deploy/runtime.py` `ExecConfig` has three new options:
    - `wait_for_retract_same_object`: the next skill on the object the other arm last handled waits until that arm
      has parked. It is on by default in `configs/deploy.yaml`.
    - `vla_open_loop_steps`: N VLA control steps per skill, no monitor, outcome unjudged (success = None).
    - `continue_on_failure`: the plan runs to its end.
  - `monitor.NoMonitor`.
  - The driver skips the VLM in open loop and labels the run. `summarize_deploy.py` reports unjudged skills.
  - Tests: `tests/test_deploy.py` has 16 tests (2 new). The full suite gives 252 passed / 15 skipped.
- **Run** (server, GPU 0 temporarily, pi0.5 server stopped after): `GPU=0 EPISODES=0
  OUT=runs/deploy/hanging_mug/robotwin_openloop bash scripts/deploy/run_robotwin_deploy.sh policy|run
  execution.vla_open_loop_steps=100 execution.continue_on_failure=true`. Log: `logs/deploy/robotwin_openloop_ep0.log`.
- **Result, episode 0 (seed 4): task success no.** Simulator check (diagnostic only):
  - S1 left pick: grasped, mug +6.3 cm.
  - S2 left place: mug set down on the table, gripper open.
  - Left park: lift then home, both arrived. S3 waited for it.
  - S3 right pick: grasped, mug +9.3 cm.
  - S4 right hang: transit not arrived (7.3 cm / 0.21 rad short after 30 settle steps, with cuRobo's plan "ok"). The
    cause was not determined. A candidate is the held mug or the arm meeting the rack, which is not in cuRobo's
    table-only world.

## RoboTwin place_dual_shoes, open loop, episode 0 (2026-10-29)
- **Instruction:** "Pick up 2 shoes on table left and right, place the left shoes to the box and right shoes to the
  box". Graph: `runs/deploy/place_dual_shoes/ep0/` (json, mmd, png).
  - Plan: left pick → left place; right pick → right place. The two picks run in parallel and the box is the shared
    target.
  - The first plan had 6 skills and swapped arms, caused by our post-processing, not the model. Fixed with:
    - `skill_decompose.plan_object_key`: a trailing "on the table" does not change the object;
    - `task_graph.side_from_name` (`plan.arm_from_object_name`).
- **Runtime rule widened:** a skill waits while another arm runs, is due to run (earlier in the plan) or is parking
  after a skill that shares an object or target with it. The table does not count.
- **Tests:** `tests/test_deploy.py` 17. The full suite gives 253 passed / 15 skipped.
- **Run** (server, GPU 0 temporarily, servers stopped after):
  - `GPU=0 EPISODES=0 GRAPH=runs/deploy/place_dual_shoes/ep0/task_graph.json
    OUT=runs/deploy/place_dual_shoes/robotwin_openloop bash scripts/deploy/run_robotwin_deploy.sh run
    robotwin.task=place_dual_shoes execution.vla_open_loop_steps=100 execution.continue_on_failure=true`.
  - The run before the plan-order fix (the right arm placed first) is kept as `..._openloop_firstcome`.
- **Result, episode 0 (seed 1): task success no.** Simulator state and frames, diagnostic only:
  - Both picks grasped and lifted their shoe (+6-7 cm).
  - Left place: the shoe left the gripper while it was being lowered into the box and ended on the floor (about 1.2 m
    away). The cause was not determined.
  - Right place (after the left arm parked): the shoe is inside the box in the frames and the gripper is open.
  - The summary's place check (object lowered > 2 cm) does not fit this task: the shoe is carried at about the height
    it rests at in the box.

## Research progress report (2026-10-29)
- Created the [Google Slides report for October 27–29](https://docs.google.com/presentation/d/10leatQkCSu5RCq7lvEvj0EE2_bMP_VAbNTRa7nIGWg8/edit) in the requested HIER Lab Research folder, using this file (`docs/IMPLEMENTATION.md` does not exist).
- Read existing server summaries and downloaded existing media. Checked all 13 native slide previews and confirmed the Drive parent folder. Result tables remain editable.
- No code changes, training, evaluation, simulator runs or tests for this reporting task. Research blockers and pending experiments above remain unchanged.

## RGB + DeFM architecture diagrams (2026-10-30)
- Added editable architecture and attention-mask pages in `docs/figures/vla_rgb_defm/`, with offline SVG/PNG previews and source notes. DeFM adds a gated residual to wrist RGB tokens; the mask therefore has no separate depth-token block.
- Verified against local fusion/inference code and server openpi suffix/mask functions. Draw.io structural validation: no errors or warnings. Native draw.io rendering unavailable; previews use an offline XML-geometry renderer. No model/simulator runs or code tests.

## Prefix image/text attention heatmaps (2026-10-30)
- Added `scripts/visualization/pi05_image_text_attention.py`: image-query/instruction-key and reverse prefix attention, per-word spatial maps, per-layer arrays, bounded requests, dry-run and offline replot. State/control/padding tokens are excluded from the instruction selection.
- Captured one existing `open_microwave/unseen_seed1001` observation for RGB, point-map adapter and DeFM (one prefix forward each, GPU 1, conda/openpi environment in `train_VLA_tony`, each inference command limited to 60 s). Outputs: server/local `runs/attention_image_text/`; reviewed comparison figures and provenance in `docs/figures/pi05_image_text/`.
- Verified three offline tests, CLI help, saved-array dry-run and local figure rendering. No training, simulator execution or outcome evaluation. Attention remains a descriptive diagnostic.
- Visualization restyled to match `runs/attention_open_microwave/seen_seed1.png`: reuse the original `overlay()` (cubic interpolation, jet, 50% opacity), four camera/depth columns and per-row 99th-percentile scaling. Replotted existing `unseen_seed1001` arrays only; no new inference. Updated figures are local and on the server under `runs/attention_image_text/reference_style/`. Three offline tests pass; rendered figures inspected.

## Entry-pose process diagram (2026-10-30)
- Added `docs/figures/entry_pose_pipeline/entry_pose_pipeline.drawio`, SVG/PNG previews and embedded real image panels: command → Qwen3-VL/SAM segmentation → geometry/visual/language conditioning → conditional diffusion entry pose. Uses one matched saved close_microwave scene (seed 4242), with predicted/reference dots labelled and quaternion order explicit.
- Verified source prediction values, all four embedded PNG assets and structural validation (no errors/warnings); inspected the offline preview. No model/simulator runs or code tests. Sources and native-renderer limitation are recorded beside the diagram.

## Deployment: library-grounded plan, motion + manipulation phases (2026-10-30)
- **Plan** (`task_graph.library_catalog`, `plan_graph(catalog=...)`, `plan.skill_source: library`, `--task`): the
  model picks every step from the task's library skills (one entry per skill name and object); the skill name and VLA
  instruction come from the library entry. place_dual_shoes offers 5 entries (pick_up / place for each shoe, insert
  right shoe).
- **VLA instruction per scene** (`robotwin.vla_instruction: scene_library`): per arm, the command of the demo skill
  that gives the oracle entry (same LABELLED ORACLE demo). Scene 0: "place the left dark shoe with grooves on sole in
  the smooth bright orange box".
- **Execution:** each skill = motion phase (entry, cuRobo transit, settle, flush) + manipulation phase (VLA); records
  store `motion` and `manipulation`. The motion phase keeps the gripper command of the arm's previous VLA phase (no
  opening before a pick). Return home and the shared-object wait are unchanged.
- `summarize_deploy.py`: per-episode table of both phases per skill, waits and returns home.
- **Tests:** `tests/test_deploy.py` 19; full suite 259 passed / 16 skipped. Server dry runs: plan prompt with the
  library list (1475 records, no model call); deploy dry run for episodes 0-1 (entries and per-scene instructions).
- **Run (2026-10-31, server GPU 1, servers stopped after):** instruction "Pick up 2 shoes left and right, place the
  left shoes to the box then right shoes to the box".
  - Plan (`runs/deploy/place_dual_shoes/lib/`): 4 library skills, no retries or warnings: L2 left pick, L1 right pick,
    L3 left place, L4 right place; arms from the object names. The model did not link the right place to the left
    place ("then"); the shared-box wait still ordered them (S4 waited steps 104-212).
  - Episode 0 open loop (`runs/deploy/place_dual_shoes/lib_openloop/`, seed 1, 100 VLA steps, oracle entry): **task
    success no**. Simulator state and frames, diagnostic only:
    - Both picks grasped and lifted their shoe (+6-7 cm).
    - The left shoe left the gripper during the transit to the place entry (steps 105-106), with the gripper still
      commanded closed. The frames show the held shoe at the box rim; cuRobo's collision world has neither the box
      nor the held shoe. The VLA place then started with an empty gripper and the shoe ended on the table ~0.4 m away.
    - Right place: the shoe was released into the box and rests tilted against the box wall.

## Deployment: entry at the demo's pre-contact stop, annotated video (2026-10-31)
- `dataset_entry.pre_contact_stop` and `robotwin.entry.frame_rule: pre_contact_stop` (default): the entry is the demo
  TCP at the stop before the arm picks up or places (the first of the last two stops before the gripper command
  changes). The record keeps `frame_rule` and `vla_frame`. place_dual_shoes demo 0: frames 29 / 29 / 119 / 194 (old
  rule 30 / 30 / 99 / 170; the old place frames were mid-carry). Checked on demos 0, 5 and 12: picks give the stop
  above the shoe, places the stop above the box.
- `scripts/deploy/annotate_deploy_video.py`; the runner writes `episode_<k>_cams.npz` (per-frame step, K, T_WC) and
  `episode_<k>_annotated.mp4` (per-arm phase / stage / skill header, entry pose drawn on all views).
- Tests: `tests/test_deploy.py` 21 (frame rule on a synthetic scripted trajectory; annotator stage mapping and render);
  full suite 265 passed / 16 skipped.
- **Run (server GPU 1, servers stopped after)**, same plan (`runs/deploy/place_dual_shoes/lib/`), episode 0, seed 1,
  open loop with 100 VLA steps, LABELLED ORACLE entry: `runs/deploy/place_dual_shoes/lib_stopentry/`. **Task success:
  no.** Diagnostics only:
  - Both picks lifted their shoe by about 6 cm.
  - Arrival errors at the entry poses were 0.3 to 0.5 cm.
  - Both shoes were lost in the transit to the place entry:
    - The left shoe dropped back onto the table near its start during transit 105-106. The left place then ran with
      an empty gripper.
    - The right shoe was thrown off the table during transit 211-212, after the shared-box wait.
  - So the new place entry did not fix the carry. The hold during the cuRobo carry, a whole path in one control step,
    is the failure point in both runs.

## Deployment: chunked cuRobo transit, slower carry (2026-10-31)
- `RoboTwinDeployBackend`: a stored cuRobo path (transit or park leg) now runs `steps_per_action` physics steps per
  control step: one observation and one video frame each, instead of the whole path inside one step.
  `backend_info.path_remaining` reports what is left. A path that starts with the gripper closed is resampled
  `robotwin.backend.held_time_scale` (2.0) times slower: same geometry, lower speeds.
- `runtime.SkillRun` stays in transit until `path_remaining` is 0 and only then settles, so settling no longer counts
  transit time. ParkRun waits the same way. Settle is now recorded at the step it first commands.
- The video sink also stores the per-frame TCP and the actor positions (`episode_<k>_cams.npz`, labelling only).
- Tests: 22 in `tests/test_deploy.py`, including the new `test_transit_waits_for_the_backend_path`; full suite 267
  passed / 16 skipped.
- **Run** `runs/deploy/place_dual_shoes/slowcarry_vla20/`: episode 0, seed 1, open loop with **20** VLA steps
  (user's choice), LABELLED ORACLE entry. **Task success: no.** The carry was not tested:
  - The picks never closed the gripper. At the step-47 query the policy planned to close 6 (right) and 11 (left)
    actions ahead. Only 8 actions run per query, and the phase ended at step 51.
  - Both shoes stayed on the table. The places ran with empty grippers.
  - The demo closes about 18 frames after the pre-contact stop and needs 12 more frames to close fully, so a pick
    needs roughly 35 or more VLA steps.
- **Run** `runs/deploy/place_dual_shoes/slowcarry_vla40/`: same setup with **40** VLA steps. **Task success: no.**
  Per-frame shoe pose in the TCP frame (diagnostic only):
  - Both picks closed on the shoe with the demo's grasp: shoe at (0.060, 0.00, -0.031) m in the TCP frame, demo
    (0.061, 0.00, -0.027). The right shoe stayed fixed in the hand through its 238-step wait.
  - The picks ended before the lift. The shoe was <= 1 cm above the table. The demo lifts about 14 cm (frames 69-87)
    before it moves sideways.
  - Both shoes slipped out early in the 2x-slowed cuRobo carry: left at steps 89-93, right at 336-342. At that point
    the TCP sped up to 0.25-0.37 m/s and had rotated 0.4-0.8 rad. The shoe was flung sideways, away from the box, so a
    box collision is unlikely.
  - Next fix (not done): a straight vertical lift before a carry when the gripper is closed, as in the demo's carry
    phase, and/or more pick VLA steps, so that the policy's own lift runs.
- **Run** `runs/deploy/place_dual_shoes/slowcarry_vla50/`: same setup with **50** VLA steps. **Task success: no.**
  - Both grasps held through the pick. The left shoe rose 1.8 cm and the right shoe was not lifted, so the policy's
    lift is still short at 50 steps.
  - The left shoe slipped 15-19 steps into the carry, at a low speed (0.08-0.14 m/s). The TCP had risen only 1-2 cm
    and turned 0.14-0.25 rad. The shoe fell back to the table at its start position.
  - The right shoe held for 32 steps (2.1 cm up, 0.9 rad turned) and slipped when cuRobo sped up to 0.31 m/s at
    step 376.
  - Both places ran empty. More VLA steps alone do not fix the carry; the vertical lift before the carry is still
    the open fix.

## Deployment: ready pose, lift after a pick (2026-10-31)
- `robotwin.backend.ready_joints`: the fr3 "ready" configuration (0, -0.785, 0, -2.356, 0, 1.571, 0.785) for both
  arms. After reset the arms drive there in joint space (cosine profile, <= 0.6 rad/s, no collision check), recorded as
  `ready_at_start`. A park goal equal to the ready TCP is reached by the same joint-space move, so parked arms return
  to the ready joints. `execution.retreat_at_end`: the arm of the last skill also parks before the episode ends.
- `execution.lift_after_grasp_m: 0.10`: after a pick the arm lifts 10 cm (cuRobo, slowed 2x because the gripper is
  closed) before its next skill can start. It is recorded in `parks` with kind `lift_after_grasp`, and the annotated
  video shows READY / LIFT / PARK.
- Tests: 24 in `tests/test_deploy.py`; full suite 269 passed / 16 skipped.
- **Run** `runs/deploy/place_dual_shoes/ready_lift_vla50/`: episode 0, seed 1, 50 VLA steps, LABELLED ORACLE entry.
  **Task success: no.** The ready start (33 steps, 0.013 rad error), both lifts and both final retreats worked.
  - Left shoe: lifted to z 0.78 m and carried to the place entry with no slip. At the hand-off it hung at an angle
    across the box's right rim. As the place VLA lowered it, it caught the rim and was knocked out, then fell off the
    table. The gripper stayed commanded closed throughout.
  - Right shoe: lifted and held through its wait. cuRobo carried it only 10 cm above the pick height, and the hanging
    shoe hit the box's right rim (steps 573-579) and was knocked out. cuRobo's world has no box or held object.
  - Open fixes: carry at a safe height or add the box and the held object to cuRobo's world; an object-centred place
    entry (align the held shoe with the demo's shoe pose rather than copying the demo TCP).
- **10 more scenes** (same settings, GPU 0 for this run only): `runs/deploy/place_dual_shoes/ready_lift_vla50_x10{A,B}/`,
  scenes 1, 4, 5, 7, 8, 9, 11, 12 (policy train scenes) and 18, 19 (policy val), one trial each, LABELLED ORACLE entry.
  Only 11 of 20 scenes have both arms' skills in the skill library. Scenes 2, 3, 6, 10, 13-16 lack one arm's entry, so
  the launcher rejects them. **Task success: 0/10.** Per shoe (my in-box-footprint check, not the task predicate): 9/20
  lifted, 4/20 ended in the box.
  - Picks (11/20 not lifted): the hand-off was accurate (TCP within 2-8 mm of the entry). But each re-query
    (every 8 steps) predicted the close about 9-13 steps ahead, so the closing kept being pushed back past the 8
    executed actions. Partial grasps also happened (gripper closed on nothing in scenes 11 L and 19 R).
  - Lifted shoes lost: 2 during the place VLA (the rim, as in episode 0), 1 during the cuRobo carry, 1 during a
    retract wait, 1 ended on the table.
  - Candidate fixes: run the pick until the gripper closes (not a fixed step count), or commit to the chunk once it
    predicts a close; plus the carry and place fixes above.

## Deployment: place_empty_cup, 14 scenes (2026-11-03)
- New option `robotwin.arm_allocation: scene_demo` (`run_robotwin_deploy.py`: `swap_free_arms`, `scene_entries`):
  when the plan's arm has no demo skill in a scene, skills the plan left to either arm move to the other arm if that
  arm has a demo skill for each. LABELLED ORACLE (same demo as the entry). Default `plan`. Test added; full suite 282
  passed / 16 skipped.
- Plan `runs/deploy/place_empty_cup/lib/` (Qwen3.8-27B, library skills): "Pick up the empty cup and place it on the
  coaster" -> S1 pick_up, S2 place, both arm "any", allocated right.
- Scenes: 14 of 20 have demo pick + place skills; 3, 6, 9, 10, 12, 14 are "slide the cup" demos, labelled as one slide
  skill, so no entry. 8 scenes use the right arm, 6 the left (moved by scene_demo).
- **Run** (server GPU 0, two runners; ready pose, 10 cm lift, 50 VLA steps open loop, LABELLED ORACLE entry, one
  trial per scene): `runs/deploy/place_empty_cup/ready_lift_vla50_{A,B}/`. **Task success (simulator predicate):
  14/14**, including val scenes 18 and 19 (12 are policy training scenes). Every pick closed at VLA step 19-21 and
  lifted the cup 10-15 cm; final cup-coaster distance 2-28 mm. About 1 min per episode.
- Contrast with place_dual_shoes (0/10): same pipeline, so the shoe failures are task-specific (grasp closure on the
  shoe, carry over the box rim), not the ready / lift / transit machinery.

## Skill training-set videos (2026-10-31)
- `scripts/visualization/pi05_skill_dataset_video.py`: renders the segments of `robotwin_skill_wristhead_{train,val}` as stored
  (head | skill-arm wrist, prompt, label, gripper state/command); one mp4 per segment + one per demo episode. Read-only.
- Run for place_dual_shoes episodes 0-2 (server + local `runs/visualization/pi05_skill_dataset/place_dual_shoes/`).
  Finding: episode 2 has only the right arm's pick_up + insert (both needs_review): the instruction names one shoe
  ("both the red shoe"), so the Stage 0 plan left out the left arm's shoe and its skills are missing from training.

## Head-camera extrinsics GUI, RoboTwin (2026-10-31)
- `scripts/robotwin/head_camera_gui.py`: browser page served from the robotwin env. Left: RoboTwin's own head-camera render of a task scene (default place_dual_shoes, `demo_robodojo_fr3duo_soft`, scene = `seed.txt[k]`, initial state, no motion). Right: x/y/z (m, world) and roll/pitch/yaw (deg) sliders, episode, camera type, Reset, Save (YAML + PNG in `runs/head_camera_gui/`). It shows the `static_camera_list` entry to paste into `configs/robotwin/<emb>.yaml` and T_WC in OpenCV axes.
- Convention (`src/entry_vla/sim/robotwin/camera_pose.py`): camera x forward, y left, z up (RoboTwin's forward/left); R = Rz(yaw) Ry(pitch) Rx(roll); pitch > 0 looks down. Current head camera = xyz (-0.032, -0.45, 1.35), rpy (0, 53.13, 90).
- Checked on the server: dry run; one scene setup (15 s) and two renders (D435 320×240 matches the dataset view; 0.04–0.4 s per render). Tests: `tests/test_robotwin_camera_pose.py` (3 passed, offline).
- Run: `CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/head_camera_gui.py --port 8765` (tmux window `head_cam_gui`), then locally `ssh -N -L 8765:localhost:8765 hierlab@10.153.9.189` and open http://localhost:8765.

## Ground-truth skill decomposition for the soft-finger demos, fr3-duo-soft (2026-11-01)
- **What:** `scripts/phase_split/run_skill_library_gt.sh` builds the simulator-contact library (same method as the rigid `skill_library_s2gt`: Stage 0+1, then Stage 2 on simulator contacts, no Stage 3) for any RoboTwin config. Default `demo_robodojo_fr3duo_soft`. Outputs go under `data/entry_process/fr3duo_soft/{robotwin_states,robotwin_views_masked,skill_coarse,skill_library_s2gt}/<task>/<episode>`, kept apart from the rigid outputs. It skips episodes still being collected and steps whose output already exists.
- **Soft-specific parts:**
  - Arm-tint videos: new `robotwin_fr3duo_soft` section in `configs/arm_masks.yaml` (soft URDF), picked automatically from the `fr3_duo_soft` folder in the HDF5 path.
  - TCP check offset fitted at +0.0516 m along the hand axis (2–5 mm median error).
  - Timeline titles name the embodiment.
  - Contacts, link names and Stage 2 settings are unchanged, because the pad collisions are merged onto the finger links and the finger range is still 0–0.04 m.
- **Checked on one episode** (handover_block episode 0, Stage 1 by DeepSeek because no Qwen3.8 server was running; replay on GPU 0 because the collection uses GPU 1): the pipeline ran end to end in 4.5 min.
  - The ground truth shows that the demo has **no handover**. The left gripper closes empty (measured opening 0); one left finger only nudged the block, frames 26–65. The right arm picks the block up from the table (frame 155) and places it.
  - RoboTwin's task check passed anyway, because it only checks that the block ends on the pad. The commanded gripper in the HDF5 cannot show this; only the replay's measured fingers and contacts can.
  - The red block is the same colour as the red pads in the wrist images.
- **Not run:** the batch over all soft episodes. It needs a Stage 1 model (Qwen3.8 server, or `BACKEND=deepseek`) and should wait for the recollection to finish.
- **Tests:** `tests/test_skill_library_gt.py` (3, offline).

## Single-arm RLBench with the soft gripper and D435 / D405 cameras (2026-11-01)
- **Scene** `rlbench_single_fr3soft_v1` (`src/entry_vla/sim/rlbench_soft.py`, `configs/scene/rlbench_single_soft.yaml`). It starts from RLBench's single-arm Panda scene (stock base and tasks) and adds the hand of the new single-arm URDF `configs/robots/fr3_soft_single.urdf` at launch. That URDF is the right arm of `prismatic_fr3_duo_soft.urdf` with the prefix removed; it is built by `scripts/setup/build_fr3_soft_single_urdf.py`. This is a separately named custom scene: stock RLBench demos do not transfer to it.
  - **Soft pads:**
    - The red pad mesh is rendered on each finger.
    - Its convex hull is a dynamic contact shape on the finger's touch sensor, replacing RLBench's fingertip contact. This is the same hull RoboTwin collides with.
    - Pad mass and inertia come from the hull volume at 350 kg/m³, about 50 g per pad. RLBench's fingertip mass (0.2 g) let the pads pass through objects: the fingers closed to 0 on a fixed 4 cm box. With the new mass they stop at 3.8 cm.
  - **TCP:** RLBench's tip moves from 0.110 m to 0.195 m from the flange (the URDF `fr3_hand_tcp`; tip orientation unchanged). The tip is the IK and waypoint frame and the saved `gripper_pose`. The grasp proximity sensor and the attach point move with it, so task waypoints now place the pads, not the stock fingertips, on the object.
  - **Camera mount and D405 body:** visual only. They are not physical and not in the planner's collision checks.
  - **Cameras, 640×480, nominal intrinsics (not calibrated, as RoboTwin fr3-duo-soft):**

    | Camera | Model | fx (px) | Pose |
    |---|---|---|---|
    | ego | D435 | 616.67 | eye (-0.45, 0.35, 2.05) looking at (0.35, 0, 0.75) |
    | exo | D435 | 616.67 | stock RLBench front camera pose |
    | wrist | D405 | 390 | user's hand-eye mount, same as DualRLBench v3 / RoboTwin |

    - The ego pose is my choice: behind the base, to the arm's left, where the duo's head camera sits relative to its right arm. Views straight behind the base were mostly hidden by the arm.
    - The stock sensors are renamed `cam_ego` / `cam_exo`.
  - **Not modelled:** FR3 link meshes and inertias (RLBench's Panda, same chain), pad compliance. The Panda's flange is fitted from its joints: 0.6 mm position error, 4e-4 rad joint-axis error.
- **Data:**
  - Generator: `scripts/data_gen/rlbench_soft_single_generate.py`, with the same episode layout as `rlbench_single_generator.py`. Cameras are `ego`, `exo` and `wrist`, each with RGB, packed depth and mask PNGs. Each episode also has `scene_report.json` (pads, tip shift, camera K and poses).
  - Runner: `scripts/data_gen/run_rlbench_soft_single.sh` collects the 15 tasks in `docs/select_single.md`, seeds 1–20, one episode each, into `data/raw/rlbench_single_soft/`.
  - Demos are scripted waypoints plus motion planning (expert replay), not teleoperation.
- **Checked:**
  - Locally: pick_up_cup seed 1 succeeds (87 frames). The pads pinch the cup wall with the fingers at 3.7 mm and about 18 N of touch force.
  - On the server: close_box seed 1 succeeds (185 frames, all images 640×480).
  - Tests: `tests/test_rlbench_soft.py`, 6 offline. They check the URDF, the TCP, the wrist mount (equal to the DualRLBench one), look-at, the STL hull and the config.
- **Server run (2026-11-01):** tmux window `rlb_soft`, log `logs/rlbench_single_soft.log`, `JOBS=8`. Rendering is moved to GPU 0 with PRIME offload, since GPU 1 is busy:
  `DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority __NV_PRIME_RENDER_OFFLOAD=1 __NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G0 __GLX_VENDOR_LIBRARY_NAME=nvidia JOBS=8 bash scripts/data_gen/run_rlbench_soft_single.sh`
  The script can be re-run: it skips finished episodes.
- **Result (finished 18:19):** 200 of 300 episodes, 47 GB.
  - 10 tasks have 20 of 20: basketball_in_hoop, close_box, close_fridge, close_microwave, open_microwave, pick_up_cup, push_button, pour_from_cup_to_cup, put_plate_in_colored_dish_rack, wipe_desk.
  - 5 tasks have 0 of 20: insert_onto_square_peg, open_box, press_switch, open_drawer, put_knife_in_knife_block.
  - In those 5, every attempt fails one of two ways. RLBench's IK check says a waypoint is unreachable ("Can't reach waypoint"), or the planner finds no path to waypoint 0 or 1.
  - Likely cause: the 8.5 cm longer TCP puts the wrist further from the waypoints than the stock Panda tip. This is not verified per task.
  - Open decision (user): move the robot base closer for these tasks, accept the 10 tasks, or keep the stock tip for them.


- 2026-11-03: Added `docs/figures/pi05_defm_integration/`: editable DeFM–Pi0.5 integration diagram with PNG/SVG previews and provenance. Shows frozen depth features, trainable zero-gated residual fusion into wrist RGB tokens, prefix caching and action flow. XML validation passed (0 errors/warnings); offline preview visually checked. Native draw.io unavailable; no runtime/model changes or inference.

## Custom RoboTwin task place_cup_plasticbox, fr3-duo-soft (2026-11-03)
- **Task:** one arm picks up a cup and puts it inside an open plastic box. Source `src/entry_vla/sim/robotwin/tasks/place_cup_plasticbox.py` (RoboTwin task class, not an entry_vla module), templates `configs/robotwin/task_instruction/place_cup_plasticbox.json` (16 seen / 5 unseen, hand-written). `setup_robotwin_server.sh tasks` symlinks both into `ext/RoboTwin`.
- **Objects (RoboTwin assets):** `021_cup` model 0 (rim grasps, as `place_empty_cup`), `062_plasticbox` models 3/5 (as `place_cans_plasticbox`, mass set to 0.5 kg). Box near the table centre, cup on a random side; that side's arm acts.
- **Expert:** pre-shape gripper, rim grasp, lift 0.12 m, place the cup bottom 2 cm above the box floor centre, open, lift. Success = cup bottom within 5 cm (xy) and 3 cm (z) of the floor centre, cup upright, both grippers open.
- **Fix found:** RoboTwin's `get_place_pose` aligns the cup's functional-point z axis to the target's. With the box frame as target this tipped the cup and every seed failed planning (0 of ~940 seeds in the first 30 min run). Target is now box floor xyz + the cup's current orientation.
- **Checked (server, GPU 1):** `diagnose_seed.py` seed 0: plan and `check_success` pass, cup centred 1 mm from the box centre; the box was pushed ~1 cm. Expert replay only.
- **Collection:** `CONFIG=demo_single_fr3duo_soft DATASET=demo_custom_fr3duo_soft TASK_TIMEOUT=1800 bash scripts/robotwin/collect_robodojo_fr3duo.sh place_cup_plasticbox`, output `data/raw/robotwin/demo_custom_fr3duo_soft/place_cup_plasticbox/fr3_duo_soft/`.
- **Recorded (server, 2026-11-03):** 1 demo, seed 0 (first seed tried), 40 s. Left arm, 176 frames, head + 2 wrist cameras, joint + EE state/action, 30 MB. Last video frame checked: cup upright inside the box. Instructions filled from the templates.
- **Cardboard-box variant `place_cup_cardbox` (2026-11-03):** same expert, box = RoboTwin `037_box` (PartNet-Mobility carton 426: body + two top flaps). RoboTwin's URDF loader forces the asset scale 0.05 (7 cm box < 8.8 cm cup), so the task loads it at scale 0.18 (17.8 x 25.0 x 8.1 cm), root fixed, flaps hanging down outside (qpos 1.4). Body extents measured from SAPIEN collision shapes. Success = cup bottom inside the body footprint (3 cm margin), within 3 cm of the box bottom, upright, grippers open. Seed 0: diagnostic pass, then 1 demo recorded (right arm, 164 frames, 27 MB) in `data/raw/robotwin/demo_custom_fr3duo_soft/place_cup_cardbox/fr3_duo_soft/`; last frame checked, cup upright in the box. Fixed root is a simplification (the carton cannot slide).
- **Mug variant `place_mug_cardbox` (2026-11-03):** subclass of `place_cup_cardbox` (now parameterised by BOX_SCALE, OBJ_XLIM, BOTTOM_FP, LIFT, `load_object`, `grasp_kwargs`). Object = RoboTwin `039_mug` models 0-9 with hanging_mug's random handle yaw; grasp = RoboTwin's choice among the 6 annotated side grasps; bottom = functional point 1. Carton at scale 0.22 (21.7 x 30.6 x 9.9 cm), lift 0.15 m. Seed 0: diagnostic pass (cup task re-checked after the refactor: still passes), then 1 demo (mug model 1, right arm, 173 frames, 30 MB) in `data/raw/robotwin/demo_custom_fr3duo_soft/place_mug_cardbox/fr3_duo_soft/`; last frame checked, mug upright in the box.
- **place_mug_cardbox, 20 demos (v3, 2026-11-04; replaces v1 and v2, both deleted at the user's request):** user-approved Stage 1 of TASK.md only.
  - Scene: box scale per seed from [0.20, 0.25] (19.7-24.7 x 27.8-34.8 x 9.0-11.2 cm, saved as `box_scale` in scene_info.json), box centre x [-0.10, 0.10], y [-0.18, 0.02]; mug model 0-9 with random handle yaw, on a random side of the box that leaves room (centre >= 0.10 m beyond the box edge, |x| <= 0.32, y [-0.2, 0.05]).
  - Start: both arms at the fr3 ready joints (0, -0.785, 0, -2.356, 0, 1.571, 0.785), the same as `configs/deploy.yaml` `ready_joints`; set at reset before the objects load (not a recorded motion) and used as RoboTwin's home. TCPs start at (+-0.40, -0.17, 1.16) m, ~42 cm above the table: the head view shows box and mug unoccluded; the wrist cameras face each other and the rail, not the table. Applies to both cardbox tasks.
  - Grasp starts from a fully open gripper (the place_empty_cup pre-close is removed from both cardbox tasks).
  - Checked first: `diagnose_seed.py` mug seeds 0-2 and cup seed 0 pass.
  - Result: 20 successes in 21 seeds (seed 10 failed). Drawn: mug models 0, 2-8, box scale 0.201-0.249, right arm 14 / left 6. 139-209 frames (median 157.5), equal across state, action and the 3 cameras; joints at frame 0 equal the ready joints (max error < 1e-4 rad); gripper open at frame 0, first close = the grasp (frames 37-50); 100 instructions each; 551 MB. Success = RoboTwin `check_success`; expert replay only. Config `demo_robodojo_fr3duo_soft`, GPU 1, 7.5 min.
  - Path `data/raw/robotwin/demo_custom_fr3duo_soft/place_mug_cardbox/fr3_duo_soft/`. Stale, kept: `place_mug_cardbox_fixedscale022_v0` and the 1-demo `place_cup_cardbox` (homestate start, pre-close). `place_cup_plasticbox` is unchanged.
- **Isaac Sim rebuild of both cardbox tasks (2026-11-05):** separate project `~/Projects/cup_cardbox_isaac_sim` (own git, commit 11e7359; derived from `dual_manipulation_isaac_sim`, same ROS interface). Robot = `configs/robots/prismatic_fr3_duo_soft.urdf` unchanged; RoboTwin 021_cup / 039_mug meshes (GLB → OBJ) and the 037_box URDF unchanged; same layout ranges, robot/table geometry and head/wrist cameras as RoboTwin. A seed gives the same distribution, not RoboTwin's scene for that seed. Checked: 10 offline unit tests; two headless Isaac runs (≤ 5 steps) on a stand-in tabletop: robot imports as one articulation, ready TCPs = URDF FK, fingers open, box scale applied and flaps hang at 1.4 rad, cup upright on the table. Not run: `env/build_scene.py` (loads the table and grid room from the Isaac asset server) and the full `scripts/run_simulation.py` with ROS.
- **ROS 2 deployment of place_mug_cardbox (2026-11-06, `ros_deploy/`, TASK.md; details in `ros_deploy/README.md`):**
  - **Pipeline (since 2026-11-07):** only `<arm>_cartesian_controller` moves the arms, activated for both arms at connect and never switched. One action queue (hand_tcp target in rail_link + gripper command) is popped every `step_dt_s` = 0.06 s (sim time) in both phases (`rosdeploy/action_queue.py`). Free motion: entry model on the live frame-0 RGB-D (ssh) → MoveIt plan only → cubic Hermite resampling of the joint trajectory at 0.06 s → URDF FK → queue. VLA phase: SmolVLA, 20 queries × first 8 of 16 waypoints queued unchanged with their gripper commands (MoveIt `<arm>_hand` open/close when the command flips). Lift and `ready` (both arms at once) use the same queue. A notebook runs one stage per cell (`ros_deploy/notebooks/`). No handoff stop (since 2026-11-07, `execution.handoff: continuous`): a QueueWorker thread pops from connect to close, the SmolVLA client connects at connect, the policy is reset in `prepare_entry` and the entry frame is the commanded entry pose; each query starts when `prefetch_steps` = 5 steps of motion remain; every chunk (the first too) is time-aligned to its observation, starts at the commanded target with its velocity and replaces what is queued from waypoint k = steps run during the query; `starved_s` = time with an empty queue. Since 2026-11-07 the worker sends every `control_dt_s` = 2 ms (500 Hz; on Isaac points due within one 5 ms /clock step are merged): MoveIt plans are cubic-resampled at 2 ms + FK, VLA waypoints (`step_dt_s` 0.06 s) are interpolated (cubic position, slerp rotation); step limits stay per step_dt and are scaled by elapsed time on every sent point. `handoff: settle` keeps CLAUDE.md's stop/settle/flush/reset protocol; results must state the mode. The earlier design (MoveIt execution on `<arm>_arm_controller`, switch at the handoff) is what the live results below measured; the queue design is **not yet run live**.
  - **MoveIt:** `moveit.backend: moveit_py` (default; MoveIt Python API, MoveItCpp in process) or `action` (move_group actions). Pose goals = IK seeded with the current joints → joint goal (OMPL pose sampling changed the joints by up to 2.45 rad for the current pose). Humble workarounds: pre-declared `/clock` QoS parameters (start-up abort with sim time), no MoveItPy destruction (segfault).
  - **Models (since 2026-11-07):** entry model: the last checkpoint (user choice) of Method 2 on d1104 without the arm name, `robotwin_place_mug_cardbox_d1104_objf_noarm_full/last.pt` (6000 steps, no early stop, trained 2026-11-07 in 117 s on cuda:1; offline agreement on 6 val / 6 test queries: last val medoid 8.2 cm / 0.48 rad, test 5.3 cm / 0.97 rad, vs best.pt (step 1500) val 7.1 / 0.51, test 5.3 / 0.98 and nearest demo val 6.9 / 0.88, test 7.0 / 0.80; the K samples nearly collapse (val spread 8 mm; 0.7 mm on one Isaac frame-0 capture, so the 8 ranked candidates are near duplicates); one prediction on a saved Isaac frame (`runs/ros_deploy_tmp/S1_right_frame0.npz`) ran in 8.1 s; the trainer now writes last.pt and reports its metrics) and SmolVLA `place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0/checkpoint_005000` (binary gripper state, direction action, `arm_prompt: false`; last checkpoint, no val selection). The ros_deploy client formats the prompt from the server's `arm_prompt`. Policy server started on the GPU server and its metadata checked; first live Isaac batch below (ROS deploy, 20 seeds, 2026-11-08). Previous pair: `..._s2gt/best.pt` + `place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000`.
  - **Frames:** RoboTwin TCP = 0.1716 m below the hand, x = approach, measured from demo 0 and tested to 0.2 mm. Since 2026-11-07 the ROS / Isaac hand_tcp is also at 0.1716 (dual_arm_ws `tcp_xyz`, was 0.195), so `T_HANDTCP_RTTCP` is a pure rotation; the RoboTwin TCP given to the models is unchanged (0 µm over 42 poses); RoboTwin's URDF keeps 0.195 (its wrist cameras hang on it). RoboTwin world ↔ rail_link through RoboTwin's robot_pose. **TCP source:** TF (same data age as FK, lookup 0.14 vs 0.62 ms).
  - **Installed (listed in the README):** `ros-humble-moveit-py` 2.5.10 now by apt (the user; the earlier user-local copy is removed; shell: `source ros_deploy/env/ros_env.sh`); `matplotlib-inline` pinned to 0.1.6 for the system matplotlib 3.5.1. Jupyter kernel `ros2-humble-deploy` (`ros_deploy/env/install_ros_kernel.sh`) sources `ros_env.sh`, so the notebook runs from the VS Code snap. Tests need `-p no:anyio` (Jupyter's anyio plugin vs system pytest 6).
  - **Live on Isaac (headless, mug seed 0) + simulation.launch.py + SmolVLA server, 2026-11-06:** motion check on both arms (MoveIt 4/4, gripper 0.000/0.070 m, Cartesian hold drift ≤ 3 mm after the user's `use_gravity: false`); one full notebook episode. S1 grasped the mug by the rim, lifted it, then the mug slipped (one episode, not a success rate); S2 ran without the mug. Then (cup_cardbox_isaac_sim 3a289a5) contact friction raised: objects 1.0/0.8, finger pads 1.5/1.2 combine max (was 0.5 everywhere); cup/mug mass 70 g (1da3463; density gave 97–425 g); USD bindings checked offline, not yet run live. Since 2026-11-07 (cup_cardbox_isaac_sim 12a940f): the mug and the soft pads collide through SDF colliders (the mug's visual surface instead of RoboTwin's convex parts; the pads' mesh instead of one hull), with torsional friction, mug solver 32/4 iterations, and the SimReady table's dynamic body made kinematic. `--object-collision convex` restores RoboTwin's parts; results must state which. Checked: SDF contacts work in the CPU PhysX scene (slab drop) and the full scene steps 5 times; grasp success and real-time factor not yet run. Newton was assessed and not adopted: Isaac 6.0.1's Newton lacks gravity compensation and joint friction, which the `direct_force_g_compensation` mode needs. Afterwards fixed and checked live: per-arm `ready`, lift timeout (Isaac-only tolerance overrides), safety stop recorded instead of raised, numpy-2 server replies.
  - **Open (outside this folder):** wrist joint 6 oscillates 0.12–0.16 rad under the JTC (60 Hz physics, effort PD over ROS), giving 5–20 mm arrival errors; the mug renders black in Isaac (the instruction says beige); SRDF `open` = 0.07 m vs 0.08 m in training; the inactive-controller spawner died once at launch.
  - **Tests:** `python3 -m pytest -p no:anyio tests/test_ros_deploy.py` (26 offline tests, pass; plus 500 Hz: waypoint interpolation on time / start velocity / slerp / gripper placement, scaled path check, merging of due points after a clock jump, time-consistent fake policy followed without jump or reversal; the queue tests cover cubic resampling, MoveIt msg parsing, FK vs URDF, worker ticks with gripper commands and gap counting, chunk replacement, safety stop that blocks until seen, worker failures reported instead of hanging, and a threaded fake-policy run of the continuous loop: 0 starved ticks with prefetch 5 > latency, gaps with prefetch 0). Pending user check: `python3 ros_deploy/scripts/check_deploy.py --ros --motion --arm left` (and `--arm right`) on Isaac.

## Entry-pose diffusion for RoboTwin place_mug_cardbox, prep (2026-11-03)
- Method and file list: `docs/ENTRY_POSE_DIFFUSION.md` §9. New: `data/robotwin_entry.py` (skill-library reader: entry =
  `library_entries` frame, `pre_contact_stop`; frame-0 Qwen3-VL + SAM cloud, head + both wrists merged unfiltered;
  crops head + skill wrist; text "<arm> arm: <instruction>"; exo declared unavailable; two-arm skills skipped),
  `evaluation/entry_pose_eval.py` (medoid, min-over-K, spread, nearest-demo and group-mean baselines),
  `utils/cli_config.py` (YAML section -> argparse defaults, unknown keys raise), scripts
  `render_robotwin_frame0_rgbd.py` / `build_robotwin_entry_cache.py` / `predict_robotwin_entry.py`, config
  `configs/entry_model/robotwin_place_mug_cardbox.yaml` (val eps 14/16/18, test 11/13/17 = one left-arm episode each, train 4 L / 10 R; task config demo_robodojo_fr3duo_soft; cuda:1, bf16, batch 32).
- Changed: `train_entry_diffusion.py` (`--config`, groups, shared metrics; **bug fix: `best.pt` used to be saved on
  non-improving evaluations**, so earlier RLBench `report.json` numbers came from the wrong checkpoint),
  `embed_vlm_features.py` (`--config`, `--dry-run`). Metric keys: `best_of_S_*` -> `min_over_K_*`, `per_task` -> `per_group`.
- Verified locally: `tests/test_robotwin_entry.py` 9 passed (synthetic library/states/RGB-D, fake detector); full suite
  291 passed / 16 skipped (entryvla); `--dry-run` and `--help` of all five scripts. Not run: the frame-0 render (needs
  the RoboTwin env), detection, VLM features, training, prediction.
- Blocked on: 20 demos (entryvla-bd), Stage 2 s2gt library + `states.npz` for place_mug_cardbox. Server commands in
  `docs/ENTRY_POSE_DIFFUSION.md` §9. The deployment backend has no live depth yet (`live_depth=False`), needed to run the predictor
  in the loop.
- Server (2026-11-03): the entry-model files above were rsynced into `~/ws_tony/entry-VLA` (new `scripts/entry_model/`;
  the old flat `scripts/*entry_diffusion*.py` copies are untouched; the `src` modules they import match local). Server
  dry runs of render (episode 19 -> seed 22), cache and train pass; 0 samples until the Stage 2 mug library exists.
  The `entrytrain` env has no pytest, so the unit tests were run locally only. GPU 1 at check: 76.8 / 97.9 GB used.

## place_mug_cardbox segmentation, both Stage 2 libraries (2026-11-03, user-approved Stage 2 of TASK.md)
- **Run (server, GPU 1, tmux `mug_seg`, 22 min):** `WRIST=1 DATASET=demo_custom_fr3duo_soft TASKS=place_mug_cardbox WRIST_OVERRIDES=wrist_depth.tip_m=0.013 bash scripts/phase_split/run_skill_library_gt.sh`. Stage 1 = local Qwen3.8 (`qwen38_skill_v1`); both libraries come from the same Stage 0+1 output; no Stage 3. Log `logs/phase_split/gt_place_mug_cardbox.log`.
- **Runner change:** `DATASET` (raw folder, default CONFIG) because the demos were moved to `demo_custom_fr3duo_soft` after collection; the replay gets the folder with the new `replay_object_states.py --save-path`. With `TASKS` set, the comparison covers only those tasks (`compare_contact_estimate.py --tasks`) and is written to `wrist_contact_compare_<NS>_<tasks>`, so the all-task soft table is not overwritten. Tests: `tests/test_skill_library_gt.py` 8 passed (server, offline).
- **tip_m = 0.013 m** for the soft pads, chosen by the tip check on dev episodes 0-1 of the 19 other soft tasks (`logs/phase_split/tip_check_soft_*.log`: IoU 0.825 vs 0.799 at 0.033, precision 0.986 vs 0.973, recall 0.924 vs 0.946). No place_mug_cardbox episode was used for tuning.
- **Outputs** under `data/entry_process/fr3duo_soft/`, per `<library>/place_mug_cardbox/episode_XXXXXXX/qwen38_skill_v1/skill_library.json`: `skill_library_s2gt` (simulator contacts) and `skill_library_wrist` (wrist-depth + gripper estimate). Entry frame and TCP pose: `skills[i].entry`; VLA phases: `arm_timelines[arm]` entries with `executor == "vla"`. Figures `wrist_signals/place_mug_cardbox/<ep>/contact_gripper.png`.
- **Estimate vs simulator** (`logs/phase_split/wrist_contact_compare_fr3duo_soft_place_mug_cardbox.txt`), eval episodes 2-19 (18 episodes, 36 skills): contact IoU 0.83, interaction recall 1.00, precision 1.00, median onset 15 frames late; 34/36 skills grounded in both (2 only in the simulator library, both in episode 8), same arm 100%; entry median 3 frames / 0.5 cm, p90 2.9 cm, 74% within 2 cm. Dev episodes 0-1: IoU 0.81, 4/4 skills, entry 2 frames / 0.6 cm.
- **Library check (20 episodes):** all replays reproduce success. In both libraries every episode has pick up -> place on the scene_info arm (right 14, left 6), grounded, entry inside the skill and at the VLA-phase start, pick entry 34-52 before place entry 113-141; entry TCP 3-7 cm (xy) from the mug centre for pick and 6-11 cm from the box centre for place. Exceptions:
  - Episode 8, wrist library: both skills `no_physical_event`. The estimated contact is correct (right arm, frames 73-152), but Stage 1 gave arm "any" for both skills and anonymous estimated objects cannot be matched to the named mug, so the event stays unexplained. The simulator library resolves it by object identity (right arm). Fix to try: when only one arm has a physical event in the skill window, assign it.
  - Episodes 15 and 17, both libraries: Stage 1 named the second skill `insert` instead of `place` (arm and entry fine). Downstream stages should map insert -> place for this task or drop these skills.
- Labels (2026-11-03, after Stage 2 commit 3c1af67): frame rule `library_entry` (Stage 2 `skills[i].entry` = first VLA
  frame; TCP re-read from states.npz, must match the stored TCP within 2 mm); labels include `grounded` (s2gt has no
  Stage 3). Server dry run on the real s2gt library: 40 samples (20 eps x pick_up + place), 0 skipped; train 28 / val 6
  / test 6; episodes 15 and 17 name the place "insert" (kind place) and are grouped as place. Frame-0 renders not run yet.
- **Run (2026-11-03, user-approved stage 4; server GPU 1, tmux `entry_s4`):** frame-0 RGB-D render of all 20
  episodes (re-render vs HDF5 frame 0: mean abs diff 0.75-1.15 intensity levels per camera), cache, Qwen3-VL features,
  training, one prediction. Logs `logs/entry_model/{render_frame0,cache,embed,train}_place_mug_cardbox.log`.
- **Detection fix (commit 5a63dfd, user-chosen):** at frame 0 the wrist cameras mostly return the box for "mug", so
  the merged mug clouds were 0.4-0.5 m wide. Cross-view check: a camera whose 3D mask centroid lies > 5 cm outside the
  head cloud's axis-aligned box is rejected (points and crop); kept views are merged unfiltered. Result: box (place)
  keeps all 3 cameras in 20/20; mug (pick_up) loses the opposite wrist in 20/20 and the skill wrist in 8/20 (kept
  0.0 m, rejected >= 0.147 m); mug clouds now 0.07-0.14 m. 0 samples skipped. Logged in `index.json detection_failures`.
- **Result (offline pose agreement, not task success; K = 16; 6 val + 6 test samples, so very uncertain):** best.pt =
  step 750 (val medoid pos + 0.1 rot), early stop at 2750. Test: medoid 5.0 cm / 0.44 rad, min-over-K 4.0 cm /
  0.25 rad; nearest demo 7.5 cm / 0.55 rad; task mean 5.9 cm / 0.52 rad. Val: medoid 7.7 cm / 0.47 rad, min-over-K
  5.9 cm / 0.40 rad; nearest demo 9.7 cm / 0.68 rad; task mean 6.8 cm / 0.56 rad (medoid position worse than task mean
  on val). Sample spread shrinks with training (4.7 cm at step 250 -> 0.7-0.9 cm after 1500), so later checkpoints
  approach collapse; best.pt has 2.6 cm (val) / 3.2 cm (test).
- Checkpoint `runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt` (+ report.json, train_log.jsonl), cache
  `data/entry_train/robotwin_place_mug_cardbox_s2gt` (paths unchanged for stage 5). Prediction check, held-out ep 17
  pick_up (left): `runs/entry_pred/mug_ep17_S1.json`, 1039-point cloud identical to the cache, top candidate 7.8 cm
  from the label, 5.3 s.
- **Qwen3.8 detector variant (2026-11-04, user-approved; commit a5e93ae):** `--detector qwen38_sam` sends frame-0
  images to the Qwen3.8-27B vLLM server (GPU 1, HTTP); SAM, features, training and prediction on GPU 0 (config
  `robotwin_place_mug_cardbox_q38.yaml`). Cache `data/entry_train/robotwin_place_mug_cardbox_s2gt_q38`, run
  `runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt_q38` (best.pt step 750); the 4B cache and best.pt are unchanged.
  4B latency from a detection-only rerun in `..._s2gt_4b_timing` (identical clouds). Result: same accuracy within noise
  (test medoid 5.3 vs 5.0 cm), Qwen3.8 1.8 s vs 2.0 s per call, more wrong wrist detections (all rejected). Table in
  `docs/ENTRY_POSE_DIFFUSION.md` §9. predict reads the detector and feature model from the checkpoint's cache index, so
  stage 5 can use either checkpoint (`--device` sets the GPU).
- **F2G-Pose shape feature (2026-11-04, user-requested):** `models/f2g_embed.py` wraps the frozen F2G-Pose model
  (arXiv 2610.31623; code Apache-2.0, weights HF J3rr1/F2G-Pose + RADIO v2.5-L, SHA-256 checked, on the server in
  git-ignored `ext/F2G-Pose`, `ext/RADIO` @ fbd19ec). Pure-torch PointNet++ ops replace the CUDA extension (same FPS
  rule; unit-tested against a reference). `EntryDiffusionConfig.point_encoder` = pointnet | f2g | both; the trainer and
  predict support it, and old checkpoints load unchanged. Cache copy `data/entry_train/robotwin_place_mug_cardbox_s2gt_f2g`
  (head view, 40/40 embedded, 0.14 s each), deployable run `runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt_f2g`,
  seeds in `runs/entry_diffusion/f2g_compare/`. Result over 3 seeds: no gain (test medoid 5.7 vs 5.4 cm, rotation
  0.49 vs 0.44 rad; val 7.4 vs 7.6 cm). Table in `docs/ENTRY_POSE_DIFFUSION.md` §9. `timm` 1.0.22 and `einops` 0.8.1
  were pip-installed (--no-deps) into the server `entrytrain` env. The Qwen3.8 server was stopped at 12:50 (idle) to
  free GPU 1; restart: `GPU=1 GPU_MEM_UTIL=0.75 bash scripts/phase_split/serve_vlm.sh serve qwen38_27b`.
- **F2G object-pose frame (2026-11-05, user-requested):** `data/object_frame.py` (`T_WO = T_WC · T_CO(F2G)`, to/from
  object frame), `scripts/entry_model/build_object_frame_cache.py` (copy `..._s2gt_objf`: cloud and entry pose, position
  and rotation, relative to the F2G pose; originals kept), config `robotwin_place_mug_cardbox_objf.yaml` (text + PointNet++
  cloud, no crops/centroid), runner `scripts/entry_model/run_objframe_compare.sh`. `ranked_candidates(..., T_WO=)` and
  predict map object-frame samples back to the world (predict not run end to end). Result, 3 seeds on GPU 1: rotation
  worse (val 0.91 vs 0.44 rad, test 0.63 vs 0.51), position equal (test 5.8 vs 5.3 cm) against the centroid-frame
  control with the same inputs; demo grasps do not follow F2G's mug yaw. Runs in `runs/entry_diffusion/objf_compare/`.
  Table in `docs/ENTRY_POSE_DIFFUSION.md` §9. Tests: 36 passed (`tests/test_robotwin_entry.py`, `tests/test_deploy_stage5.py`).
- **F2G encoder on object-frame points (2026-11-05, user-requested):** `F2GEmbedder.embed(..., T_CO=)` returns
  `feature_object` (same points/pixels, xyz in the F2G object frame); `embed_f2g_features.py --frame object`; cache
  `..._s2gt_objf_f2g`, config `robotwin_place_mug_cardbox_objf_f2g.yaml`, runner `run_objframe_f2g_compare.sh`;
  predict re-encodes in the object frame when the cache index says `geo.frame: object` (not run end to end). Result,
  3 seeds: no gain; object-frame rotation stays 0.80-0.91 rad (val) for every shape input vs 0.44 in the centroid frame.
- **Entry Methods 1 and 2 on the 2026-11-04 demos (2026-11-05, user-requested):** old frame-0 renders moved to
  `data/entry_process/fr3duo_soft_stale_mug_demos_1103/robotwin_frame0_rgbd/` (the 6 old caches' `index.json` frame0
  updated), 20 episodes re-rendered. Configs `robotwin_place_mug_cardbox_d1104{,_objf}.yaml`, runner
  `scripts/entry_model/run_d1104_methods.sh`. Deployable seed-0 checkpoints `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104{,_objf}/best.pt`
  (stage 5 still points to the old ones), seeds 1-2 in `runs/entry_diffusion/d1104_compare/`. Result (3 seeds): Method 1
  val 7.8 cm / 0.44 rad, test 6.2 cm / 0.52; Method 2 val 7.8 / 0.79, test 5.6 / 0.82; neither beats the nearest-demo
  or mean-entry baselines. Box wrist views rejected in 30/40 samples (head-only box clouds). Table in
  `docs/ENTRY_POSE_DIFFUSION.md` §9.
- **F2G box yaw correction (2026-11-05, user-requested):** `object_frame.refine_yaw_with_cloud` (+ `min_area_rect`,
  `drop_stray_points`), `build_object_frame_cache.py --refine-yaw [--refine-roles target]`, predict applies it when the
  index says so, figure draws raw and corrected boxes (`runs/figures/f2g_object_frame/ep00_S2_right_corrected.png`).
  Old-demo cache `..._s2gt_objf_ref`: 20/20 boxes turned −84..−94 deg, mugs unchanged. Not retrained. Unit tests on
  synthetic boxes (swapped, aligned, partial L-shaped view, stray points, round footprint).
- **Open: gripper symmetry axis.** RoboTwin's approach axis is hand x, but `entry_pose_eval.RZ_PI` (metrics, target
  canonicalisation) assumes z. No training target was flipped (checked, 0/40 in three runs); the reported symmetric
  rotation errors use the wrong symmetry. Not fixed (awaiting the user).

## place_mug_cardbox SmolVLA, Stage 3 of TASK.md (2026-11-03, user-approved): dataset, 1000-step fine-tune, offline eval
- **Exporter change:** `scripts/pi05/export_pi05_skill_lerobot.py` gains `--split test` / `--test-eps` (val and test must not overlap) and `--skill-alias` (index rename, here `insert=place` for episodes 15 and 17; their prompts still say "insert ..."). Tests `tests/test_pi05_skill_export.py`.
- **Dataset (server, `data/smolvla/local/place_mug_cardbox_skill_wristhead_{train,val,test}` + `*_segments.json`, LeRobot v2.1 from lerobot 0.1.0 in the openpi venv):** s2gt library, labels `grounded`, one segment per VLA phase (grasp of pick_up, place of place), starting at the skill entry frame. Same episode split as the stage 4 entry model (val 14/16/18, test 11/13/17).
  - train 14 episodes, 28 segments, 1250 frames (right 20 / left 8); val 6 segments, 262 frames (right 4 / left 2); test 6 segments, 257 frames (right 4 / left 2). Lengths 34-57 frames, nothing dropped.
  - Checked on the parquet: `actions[k][:9] == state[k+1][:9]` exactly, last step holds, `state[0]` = identity in every segment.
- **Env:** new server conda env `smolvla` (Python 3.12, torch 2.11.0+cu128, lerobot 0.6.1, transformers 5.5.4, entry-vla editable without deps); weights `lerobot/smolvla_base` and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` in `~/.cache/huggingface`. Commands: `envs/train/setup_smolvla_server.sh env|weights`. No existing env touched.
- **Trainer:** `scripts/smolvla/train_smolvla_skill.py` (+ `src/entry_vla/policies/smolvla_skill.py`, config `configs/train/smolvla_place_mug_cardbox.yaml`). Reads the v2.1 parquet directly (no format conversion); chunk = actions[k:k+H] of the same segment, past-end steps masked; state/action mean-std from the train split only, inside the saved SmolVLA pre/post-processors. Base weights verified loaded (all 500 tensors matched by name and shape; the 378 frozen tensors equal the base). Saved config.json stores device `cuda` (lerobot 0.6.1 rejects `cuda:N` when re-parsing; loaders call `torch.cuda.set_device`); the two checkpoints of this run were patched the same way after the fact.
- **Run:** H = 16, batch 8 x accum 4 (effective 32), AdamW lr 1e-4, warmup 100 + cosine to 2.5e-6, bf16 autocast, frozen vision encoder, expert + state projection trained (99.9 M params), seed 0, cuda:1, 1000 steps in 5.5 min. Torch peak 2.72 GB allocated / 2.83 GB reserved (about +3.6 GB on nvidia-smi next to Qwen). tmux `smolvla_mug`, log `logs/smolvla/train_place_mug_cardbox_h16_s1000_seed0.log`, run `runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_{000500,001000}`.
  - Flow-matching loss: step 1 3.45; mean over steps 1-100 1.39, 401-500 0.128, 901-1000 0.089 (last 0.064).
- **Offline eval** (`scripts/smolvla/eval_smolvla_skill_offline.py`, every frame, seeded noise, 10 denoising steps; `checkpoint_001000/offline_eval.json`), errors over valid steps of the 16-step chunk in the entry frame:
  - val: position 8.9 mm mean (median 5.2), rotation 1.15 deg, gripper accuracy 0.927; first step 4.1 mm. Hold-pose baseline: 14.5 mm, 0.56 deg, 0.684.
  - test: position 10.1 mm (median 8.1), rotation 2.43 deg, gripper 0.913; first step 6.1 mm. Hold-pose: 14.6 mm, 0.61 deg, 0.677.
  - The model beats hold-pose on position over the chunk and on gripper, but not on rotation (worst: test pick_up 3.3 deg). 6 held-out segments per split: small samples, no task success measured (stage 5).
- **Deploy contract:** cameras `observation.images.wrist` (skill arm) + `observation.images.head`, RGB 240x320, float [0, 1] CHW; `observation.state` (10) = measured TCP [xyz, rot6d (R[:, :2] row-major), closedness = 1 - opening / 0.08 m] in the frame of the measured TCP at the planner-to-VLA handoff (identity at step 0); task "<left|right> arm: <instruction>"; output (16, 10) absolute next-TCP targets in that frame + gripper command (> 0.5 = close), 0.06 s per step; world = `pi05_rlbench.from_entry_frame(entry, a)`. Load with `SmolVLAPolicy.from_pretrained(ckpt)` + `make_pre_post_processors(cfg, pretrained_path=ckpt)`.

## place_mug_cardbox SmolVLA, world frame + pre-entry frames (2026-11-04, user-approved 1000-step retrain)
- **Why:** Tony asked for absolute (world-frame) state/actions instead of the entry frame, and for demonstrations that begin a little before the entry so a slightly wrong entry pose is still in-distribution.
- **Exporter:** `--pre-entry-frames K` (default 0 = unchanged): segments start K frames before the entry, clamped at the start of the phase just before the entry (the planner transit), at the end of the same arm's previous VLA run + 1, and at frame 0. Those rows keep the recorded gripper command: open before the grasp, closed while carrying before the place. In `--frame entry` the reference stays the entry TCP. The index stores `frame`, `pre_entry_frames`, and per segment `entry_frame`, `pre_entry_frames`, `pre_entry_phase`; `--min/--max-frames` act on the entry..end length.
- **Frame contract:** the trainer reads `frame` from the export index (and refuses an index without one or a val split in another frame), then writes it to `train_config.json` and to `entry_vla_contract.json` in each checkpoint. `smolvla_io.resolve_checkpoint_frame` reads the contract, then `train_config.json`, then the train export index (so the old run resolves to `entry`). The policy server reports `frame` in `info`; `--frame` must agree. The client takes `robotwin.policy.frame` and the server frame (they must agree, one is required). A server without frame metadata is treated as legacy entry-frame and labelled so. In world frame: state = tcp10(T_WE), targets = T_from10(a).
- **Data (server, `data/smolvla/local/place_mug_cardbox_skill_wristhead_world_pre10_{train,val,test}`):** same split and segments as the entry-frame export (28 / 6 / 6). Frames 1530 / 322 / 317 = old + 10 per segment (280 / 60 / 60 pre-entry rows), none clamped: the transit before the grasp is 10-20 frames (median 14), before the place 31-42. Checked: `actions[k][:9] == state[k+1][:9]`, state = world TCP of states.npz.
- **Run:** `configs/train/smolvla_place_mug_cardbox_world_pre10.yaml` (hyperparameters identical to the entry-frame run), cuda:1, 1000 steps in 6.3 min, torch peak 2.72 GB allocated / 2.83 GB reserved. Loss: step 1 3.30; mean over steps 1-100 1.22, 401-500 0.133, 901-1000 0.084. Run `runs/smolvla/place_mug_cardbox_wristhead_world_pre10_h16_s1000_seed0/checkpoint_{000500,001000}`; pipeline `logs/smolvla/world_pre10_pipeline.sh`.
- **Offline eval** (model / hold-pose; position and rotation errors are invariant to the frame, so the two runs compare directly; "from entry" = the old protocol):

  | split | rows | old entry-frame | new world+pre10 |
  |---|---|---|---|
  | val, from entry | 262 | 8.9 / 14.5 mm, 1.15 / 0.56 deg, grip 0.93 | 20.5 / 14.5 mm, 10.9 / 0.56 deg, grip 0.82 |
  | test, from entry | 257 | 10.1 / 14.6 mm, 2.43 / 0.61 deg, grip 0.91 | 24.8 / 14.6 mm, 10.3 / 0.61 deg, grip 0.88 |
  | val, all (incl. pre-entry) | 322 | - | 24.9 / 24.5 mm, 11.8 / 1.52 deg, grip 0.86 |
  | test, all | 317 | - | 28.6 / 25.3 mm, 11.6 / 1.68 deg, grip 0.90 |

  - Re-running the old checkpoint with the new eval script reproduces its stored numbers exactly.
  - The world-frame model is worse than hold-pose on position and rotation. The data was checked, so this is not a data bug. In the world frame the action std is about 9x larger for x (0.19 vs 0.022 m) and 14-35x larger on two rot6d dims, because left and right arms have very different absolute orientations. The same normalized flow error then becomes a much larger metric error.
  - World frame and pre-entry rows are confounded in this one run; the next ablation is entry frame + pre10 (same exporter, `--frame entry --pre-entry-frames 10`).
  - Offline chunk error is not task success.
- **Deploy:** to use the new checkpoint, set `robotwin.policy.checkpoint: runs/smolvla/place_mug_cardbox_wristhead_world_pre10_h16_s1000_seed0/checkpoint_001000` and `robotwin.policy.frame: world`, and start the server with the same `SMOLVLA_CKPT`. The deploy-side files (client, server, `run_robotwin_deploy.py`, deploy config) were not synced to the server, because stage 5 runs were in progress there; sync them first. Not run in the simulator.
- **Tests:** local suite 328 passed / 16 skipped (synthetic fixtures: pre-entry clamping, entry reference with pre-entry rows, world-frame client contract, frame resolution and mismatch errors).

## place_mug_cardbox SmolVLA ablation: entry frame + pre-entry frames (2026-11-04, user-approved)
- **Question:** does the drop of the world+pre10 run come from the world frame or from the pre-entry rows?
  - Same exporter with `--frame entry --pre-entry-frames 10`; config `configs/train/smolvla_place_mug_cardbox_entry_pre10.yaml` (identical hyperparameters).
  - Data `data/smolvla/local/place_mug_cardbox_skill_wristhead_entry_pre10_{train,val,test}`: 28 / 6 / 6 segments, 1530 / 322 / 317 frames, 10 pre-entry frames per segment.
  - Run `runs/smolvla/place_mug_cardbox_wristhead_entry_pre10_h16_s1000_seed0/checkpoint_001000`: 5.5 min, peak 2.72 / 2.83 GB, mean loss over steps 901-1000 0.086. Pipeline `logs/smolvla/entry_pre10_pipeline.sh`.
- **Offline eval** (model; pos mm / rot deg / gripper accuracy; hold-pose from entry 14.5 / 0.56 / 0.68 val, 14.6 / 0.61 / 0.68 test):

  | rows | old entry | world + pre10 | entry + pre10 |
  |---|---|---|---|
  | val, from entry | 8.9 / 1.15 / 0.93 | 20.5 / 10.9 / 0.82 | 10.7 / 1.46 / 0.92 |
  | test, from entry | 10.1 / 2.43 / 0.91 | 24.8 / 10.3 / 0.88 | 11.1 / 2.84 / 0.87 |
  | val, all incl. pre-entry | 14.5 / 1.53 / 0.93 | 24.9 / 11.8 / 0.86 | 12.0 / 1.46 / 0.94 |
  | test, all incl. pre-entry | 16.4 / 2.72 / 0.92 | 28.6 / 11.6 / 0.90 | 12.5 / 2.76 / 0.90 |

  - The "all" rows of the old checkpoint come from evaluating it on the entry+pre10 splits (`logs/smolvla/offline_eval_old_on_entry_pre10.json`); its from-entry rows reproduce the stored numbers.
  - **Conclusion:** most of the drop comes from the world frame. Pre-entry rows cost a little on the from-entry protocol (+1.8 mm, +0.3 deg on val) and help on states before the entry (val all 12.0 vs 14.5 mm).
  - Round 2 choice by val from-entry: the old entry-frame checkpoint. Test agrees. Offline chunk error is not task success.
- **Deploy side synced to the server** (client, policy server, `run_robotwin_deploy.py`, deploy config). `smolvla_policy_server.py --dry-run` resolves the frame of all three checkpoints: old = entry (from its train export index), world_pre10 = world, entry_pre10 = entry (from `entry_vla_contract.json`). No deploy run.

## place_mug_cardbox deployment with predicted entries, Stage 5 of TASK.md (2026-11-03): prepared; round 1 run 2026-11-04 (below)
- Method, labels and caveats: `docs/deployment_skill_composition.md`, last section. Config `configs/deploy_place_mug_cardbox.yaml`.
- **Changed:** `sim/robotwin/deploy_backend.py` (`live_rgbd_at_reset`, default off: frame-0 RGB-D of head + both wrists before the ready move, depth mm -> float32 m + valid mask, K, T_WC; entry-model frame-0 format; `capture_rgbd`, `save_frame0`), `deploy/components.py` + `runtime.py` (ranked `EntryProposal.candidates`; the first the planner accepts is used; `candidates_tried`, `planning:<arm>:all_N_candidates_rejected`), `deploy/monitor.py` (`GripperEventMonitor`, no VLM), `deploy/dataset_entry.py` (`frame_rule: library_entry`), `deploy/task_graph.py` (catalog with `catalog_min_accepted: 0` no longer crashes), `scripts/deploy/run_robotwin_deploy.py` (`entry.source` dataset|predicted|nearest_demo, `arm_allocation: perceived_side`, `policy.kind: smolvla`, `termination: gripper_event`, `--seeds` fresh scenes, `trials_per_scene`, `--smoke-steps`, `metrics.md`), `summarize_deploy.py` (trial files, metrics), `run_robotwin_deploy.sh smolvla`.
- **New:** `deploy/smolvla_skill_client.py` + `deploy/smolvla_io.py`, `scripts/smolvla/smolvla_policy_server.py` (smolvla env), `deploy/entry_selectors.py` (predictor via its CLI in the entrytrain env; nearest-demo from the cache's train split; perceived side), `evaluation/deploy_metrics.py` (Wilson CI, failure categories), `tests/test_deploy_stage5.py`.
- **Verified:** local suite 316 passed / 16 skipped (mocked: MOCK backend, fake transports / predictor). Server dry runs of all three entry sources on test episodes and on fresh seeds 100-119 (collection seeds refused); SmolVLA server `--dry-run`; Stage 0 plan `--dry-run` (catalog L1 pick_up, L2 place, L3 insert). **Sim (server, GPU 1):** 1 reset + 5 hold steps of test episode 11 (seed 12): live RGB-D of 3 cameras 480 x 640, all depth valid, head 0.37-1.51 m; RGB vs recorded demo frame 0: 0.8 / 1.1 / 1.1 grey levels (other scene: 10.2 head). SmolVLA `--self-test`: one forward pass on that frame, (16, 10) finite, 0.56 s. No policy rollout, no entry prediction, no success numbers.
- **Blocker:** entry model not trained (`runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt`, cache `data/entry_train/robotwin_place_mug_cardbox_s2gt` missing); predicted, nearest-demo and perceived-side runs need it. Gripper-event thresholds are from demo openings, not tuned. GPU 1 had ~21 GB free (Qwen server); predictor child + SmolVLA + sim memory not profiled (GPU 0 was idle).
- **Pending user commands:** `docs/deployment_skill_composition.md` (this section) and the hand-off report; order: plan -> SmolVLA server -> predicted run -> dataset and nearest_demo comparisons -> summaries.

## Stage 5 round 1 (2026-11-04, user-approved): place_mug_cardbox, 4 entry selectors, 96 trials
- **Setup.** Plan `mug_cardbox/0_plan` (Qwen3.8, text only): S1 pick_up mug (L1), then S2 insert into the
  box (L3).
  - Every trial: frozen SmolVLA `place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000` (entry frame), the
    gripper-event rule (no VLM), `arm_allocation: perceived_side`, arrival tolerance 10 mm / 0.05 rad.
  - Every started trial counts in the denominator.
  - GPU 0 = local robot computer: simulator, 2-3 SmolVLA servers, entry predictor. GPU 1 = server: the Qwen3.8 vLLM,
    called only by the q38 detector. Recorded in every trial's labels (`robotwin.compute`).
- **Code (f0f86fb):** compute block, predictor `server_s` / `server_calls`, latency split local / server in
  `evaluation/deploy_metrics.py`, test; full suite 320 passed / 16 skipped. `scripts/deploy/run_stage5_chain.sh` runs
  several deploy runs against one SmolVLA server.
  - It fixes my first chain script, which put the port override before `--seeds`; argparse rejects overrides split
    around an option. The fresh-seed runs of nearest_demo and q38 stopped on it and were rerun in full (no trial lost).
- **Results** (simulator predicate, Wilson 95 %; test = held-out episodes 11/13/17 x 3 trials, fresh = seeds 100-119 x 1):

  | Entry selector | Test | Fresh | All |
  |---|---|---|---|
  | dataset (LABELLED ORACLE) | 4/9 [0.19, 0.73] | - | 4/9 |
  | predicted (Qwen3-VL-4B detector) | 1/9 [0.02, 0.43] | 9/20 [0.26, 0.66] | 10/29 [0.20, 0.53] |
  | predicted_q38 (Qwen3.8 detector) | 0/9 [0.00, 0.30] | 5/20 [0.11, 0.47] | 5/29 [0.08, 0.35] |
  | nearest_demo (baseline) | 1/9 [0.02, 0.43] | 9/20 [0.26, 0.66] | 10/29 [0.20, 0.53] |

- **Failures** (task predicate false / termination rule failure / transit not arrived / VLA timeout):
  - oracle 2/0/3/0;
  - predicted 17/2/0/0;
  - q38 19/5/0/0;
  - nearest_demo 12/2/4/1.
  - No candidate was ever rejected by the planner.
  - The oracle's 3 transit failures are all on scene 11: the arm settles 10.5 mm from the place entry while holding the
    mug. The tolerance was kept at 10 mm, because changing it on test scenes would be tuning on test.
- **Latency.** Local: VLA query 0.24-0.32 s mean (p95 <= 0.53 s); entry selection 6.6-9.2 s mean per skill (child process
  with model loading). Server: q38 detector HTTP 5.0-6.0 s mean per entry.
- **Diagnosis (one trial each, not an evaluation):**
  - Scene 13, predicted vs oracle entry: pick 4.6 cm / 51 deg apart, place 8.4 cm / 96 deg apart.
  - The q38 predictor's top place entry on the same frame is within 0.5 cm of the 4B one, so the error looks like the
    diffusion model's, not the detector's.
  - Scene 11 predicted trial 0: the mug leaves the gripper near the end of the place transit, then falls during the
    place. The box is not logged as an actor, so whether it hit the box is unconfirmed.
- **Outputs:** `runs/deploy/mug_cardbox/` (README with the tables, runs `1_`..`7_`, logs, `_dryrun`, `_smoke`), on the
  server and copied locally. All place_mug_cardbox deploy outputs live there (renamed from `stage5_place_mug_cardbox`
  2026-11-04; the old `runs/deploy/mug_*` links were removed). Episode JSONs keep the paths they were written under.
- **Round 2:** done, see the next section.

## Stage 5 round 2 (2026-11-04, user-approved): entry + pre10 SmolVLA, same 96 trials
- **Setup.**
  - Only the policy changed: `place_mug_cardbox_wristhead_entry_pre10_h16_s1000_seed0/checkpoint_001000`.
  - Overrides: `robotwin.policy.checkpoint=<that> robotwin.policy.frame=entry`.
  - The world + pre10 model was dropped because it is worse offline.
  - Same scenes, seeds, plan, `perceived_side`, 10 mm tolerance, controller and selectors as round 1.
- **Checks before the trials:**
  - Server `--dry-run`: frame = entry, from `entry_vla_contract.json`.
  - Server `--self-test` on a round 1 frame 0: (16, 10), finite, 0.55 s.
  - Deploy `--dry-run` passed.
  - One hand-off check trial: the first VLA step is 3.6-3.9 mm / 0.5-0.7 deg, a normal step, so no jump at the hand-off.
- **Runs:** 3 chains (`run_stage5_chain.sh`, launcher `round2/logs/launch_v2.sh`), 3 SmolVLA servers on GPU 0 (ports
  6040-6042), 10:33-11:37. All runs ended rc=0.
- **Results** (round 1 -> round 2):

  | Entry selector | Test | Fresh | All |
  |---|---|---|---|
  | dataset (LABELLED ORACLE) | 4/9 -> 0/9 [0.00, 0.30] | - | 4/9 -> 0/9 |
  | predicted (4B) | 1/9 -> 0/9 | 9/20 -> 4/20 [0.08, 0.42] | 10/29 -> 4/29 [0.05, 0.31] |
  | predicted_q38 | 0/9 -> 0/9 | 5/20 -> 6/20 [0.15, 0.52] | 5/29 -> 6/29 [0.10, 0.38] |
  | nearest_demo | 1/9 -> 0/9 | 9/20 -> 6/20 [0.15, 0.52] | 10/29 -> 6/29 [0.10, 0.38] |

  All selectors together: 29/96 [0.22, 0.40] -> 16/96 [0.11, 0.25].
- **Failures** (task predicate false / termination rule failure / transit not arrived / VLA timeout):
  - oracle 0/0/3/6;
  - predicted 11/0/0/14;
  - q38 10/1/0/12;
  - nearest_demo 10/2/0/11.
  - No candidate was ever rejected by the planner.
- **Diagnosis:**
  - All 43 VLA timeouts (round 1: 1) are in S1, the pick. The gripper is mostly still open while touching the mug.
  - Oracle scene 17 trial 1: the new policy predicts the close at chunk index >= 10 in every query. Only 8 actions run
    per query, so the close is pushed back each time and never executed.
  - The old policy on the same entry brings the close into the executed 8 within 2 queries.
  - This is a policy timing failure, not an entry error, since the oracle entry fails the same way.
  - Hypothesis, not tested: the pre-entry rows teach "close is ~10 frames away" near the entry.
  - Untested checks: offline close timing on from-entry segments; executing all 16 actions per chunk.
- **Latency.**
  - Local: VLA query 0.25-0.34 s mean (p95 <= 0.53 s); entry selection 6.2-8.8 s mean (p95 <= 16 s).
  - Server: q38 detector HTTP 5.0 s mean (p95 5.2 s).
- **Outputs:** `runs/deploy/mug_cardbox/round2/` (runs `0_handoff_check`, `1_`..`7_` as round 1, logs) and
  the README round 2 section, on the server and copied locally.
  SmolVLA servers stopped; Qwen3.8 on GPU 1 untouched.

## Stage 5 round 3 (2026-11-04, user-approved): lift 0.30 m, 3 SmolVLA checkpoints, predicted entry, 87 trials
- **Changes.**
  - `execution.lift_after_grasp_m` 0.10 -> 0.30 in `configs/deploy_place_mug_cardbox.yaml` (commit d1b062c, user
    decision after rounds 1-2).
  - Selector: predicted (4B) only.
  - Checkpoints: original (entry frame), entry_pre10 (entry frame), world_pre10 (world frame).
  - The server's SmolVLA client, policy server, `smolvla_io.py` and deploy config were synced to the repo (binary
    gripper commits). All three checkpoints resolve as continuous gripper state.
- **Cleanup (user request):** all .mp4 / .npz of rounds 1-2 deleted on the server and locally (1.2 GB -> 8 MB each).
  Kept: README, metrics, summaries, trial JSONs, logs, 0_plan.
- **Checks before the trials:**
  - Server `--dry-run` for each checkpoint.
  - Deploy `--dry-run` x 3.
  - Local `tests/test_deploy_stage5.py tests/test_deploy.py`: 44 passed.
  - One world_pre10 check trial (`0_check_wpre10`): the first VLA step jumped 58 mm / 14 deg, then "closed on nothing".
- **Results** (Wilson 95 %; test 11/13/17 x 3 + fresh 100-119):

  | Policy | Test | Fresh | All (0.30 m) | All at 0.10 m |
  |---|---|---|---|---|
  | original | 2/9 | 13/20 | 15/29 [0.34, 0.69] | 10/29 (r1) |
  | entry_pre10 | 3/9 | 8/20 | 11/29 [0.23, 0.56] | 4/29 (r2) |
  | world_pre10 | 2/9 | 2/20 | 4/29 [0.05, 0.31] | - |

- **Failures** (predicate false / termination rule / transit / VLA timeout):
  - original 10/4/0/0;
  - entry_pre10 5/1/0/12;
  - world_pre10 14/10/0/1.
  - No planner rejections; all 59 lifts arrived.
- **Hand-off, first VLA step:** world_pre10 median 37 mm / 10 deg (p90 18 cm, max 27 cm); relative policies median
  2.4 mm.
  - Read as an absolute policy pulling toward its training-state mean (scene 11 hand-off near the edge of the train
    range in y), not a frame bug. Not proven.
- **Confound:** client/server code changed between rounds as well as the lift. It should not affect these checkpoints.
- **Outputs:** `runs/deploy/mug_cardbox/round3_lift30/` with the README round 3 section; on the server, and locally
  without .npz. Logs and helpers (`r3_common.sh`, `r3_handoff.py`) are in `round3_lift30/logs/`. SmolVLA servers
  stopped.

## Stage 5 round 4 (2026-11-05, user-requested): F2G object-frame entry model in deployment, 29 trials
- **Setup.**
  - Entry model: `objf_compare/objf_f2gobj_seed0/best.pt` (chosen by val among 3 seeds), config
    `robotwin_place_mug_cardbox_objf_f2g.yaml`, cache `..._s2gt_objf_f2g`, all as `robotwin.entry_model.*` overrides.
  - Everything else as round 3 `orig`: original SmolVLA, lift 0.30 m, predicted entry, test 11/13/17 x 3 + fresh
    100-119.
  - Launcher `round4_objf_f2g/logs/r4_launch.sh`: 2 chains, SmolVLA ports 6060/6061.
- **Checks before the trials:**
  - First end-to-end run of the object-frame predict, on a round 3 scene 11 frame: pick and insert.
  - Top candidates were 1.8 cm (pick) and 4 cm (place) from the current model's; the mug's F2G pose was 1.6 cm from
    its centroid.
  - Deploy `--dry-run` passed; deploy-side files identical to the server.
- **Results:**

  | Entry model | Test | Fresh | All |
  |---|---|---|---|
  | current, round 3 | 2/9 | 13/20 | 15/29 [0.34, 0.69] |
  | F2G object frame | 0/9 | 8/20 | 8/29 [0.15, 0.46] |

  - Failures (predicate / termination / transit / timeout): 17/4/0/0, vs 10/4/0/0 for the current model.
  - No planner rejections.
  - Same fresh seeds: both succeed 5, new only 3, current only 8. Sign test p = 0.23 (not significant).
  - The drop is consistent with the offline rotation result (val 0.76 vs 0.47 rad).
- **Latency (local):** entry selection 7.5-7.8 s mean, including F2G-Pose.
- **Outputs:** `runs/deploy/mug_cardbox/round4_objf_f2g/` plus the README round 4 section; on the server, and
  locally without .npz. SmolVLA servers stopped.

## Stage 5 round 5 (2026-11-05, user-requested): tilted-mug test scene, both entry models, 3 + 3 trials
- **New task** `place_mug_cardbox_tilt45` (commit cab214a, deploy only; `play_once` raises).
  - Base layout of place_mug_cardbox.
  - Handle turned to world y by a yaw sweep of the collision AABB, which also gives the body radius and height.
  - Mug tilted 45 deg about its bottom, top away from the box.
  - Static cradle: ramp plate plus stop plate, then 500 settle steps.
  - Instruction json copied from place_mug_cardbox. Linked on the server (`ext/RoboTwin/envs`,
    `description/task_instruction`).
- **Scene check:** `scripts/robotwin/check_tilt_scene.py` (seed 105, sim, 1 reset): settled tilt 44.9 deg, 0 drift
  over 500 steps; images in `round5_tilt45/scene_check/`.
- **Deploy:** seed 105, `trials_per_scene=3`, `robotwin.task=place_mug_cardbox_tilt45`, original SmolVLA, lift 0.30 m,
  predicted entry; launcher `round5_tilt45/logs/r5_launch.sh`.
- **Results:** current model 1/3, F2G object frame 2/3. Both models were 1/1 on the upright seed 105. Every failure is
  "closed on nothing" at the pick.
- **Pick entry:** current model stays straight down (1.5-2.6 deg); F2G object frame tilts 27-28 deg toward the mug
  axis (upright: 1.5 deg). 3 trials each, so anecdotal.
- **Outputs:** `runs/deploy/mug_cardbox/round5_tilt45/` plus the README round 5 section; on the server, and locally
  without .npz. SmolVLA servers stopped.
- **HD stills (2026-11-05, user request):** `scripts/robotwin/render_scene_hd.py`: reset of a task seed, one
  1920x1080 camera at the head-camera pose, an overview from across the table and a mug close-up. Rendered seed 105
  tilted and upright into `round5_tilt45/render_hd/<task>_s105/{head,overview,closeup}.png` (+ views.json), on the server
  and locally.
- **Better deployment video (2026-11-05, user request):** new options in the deploy config, all off by default:
  - `robotwin.video_tile` (mosaic tile; `[640, 480]` = native).
  - `video_crf` (H.264 via ffmpeg, `utils/video_writer.py`).
  - `video_hd` (extra 1920x1080 scene camera, `sim/robotwin/hd_camera.py`; visualisation only), giving
    `<k>_hd.mp4` and `_hd_annotated.mp4`.
  - The annotator scales text and lines with the frame height (capped at 2.5x); `annotate_deploy_video.py --hd --crf`.
  - Trial 0 of both entry models re-run on the tilted scene with 640x480 tiles, CRF 18 and HD video
    (`round5_tilt45/hq_video/`). Same outcomes as the originals: current S1 "closed on nothing", F2G success; 320 vs
    316 frames, so not bit-identical.
  - Tests: `tests/test_video_quality.py` plus the deploy tests, 47 passed.
  - Same HD recording for the upright seed 104, trial 0 of both entry models (`mug_cardbox/hq_video_seed104/`).
    F2G succeeds as in round 4. Current fails as in round 3, but now with both skills done and the mug not in the box,
    where the original trial ended with "skill judged failed".

## SmolVLA binary gripper state and direction gripper action (2026-11-04)

- **State:** the gripper slot (index 9) of the SmolVLA state is binary. It is 1 (closed) when the measured opening is
  more than 0.5 mm below the max opening (opening < 0.0795 m of 0.08 m), else 0 (open).
- **Action:** the gripper slot of the targets is the direction the fingers move from step k to k + 1. Inward
  (closing by > 0.1 mm per 0.06 s step) gives 1 = close; outward gives 0 = open. Below that deadband the previous
  command holds, so a held grasp stays "close". A segment's first row starts from its binary state. This replaces
  the demo's recorded gripper command, which can lead the finger motion.
- **No re-export needed:** the trainer derives both from the export's continuous closedness c = 1 - opening / 0.08,
  consecutive rows of one segment (`smolvla_io.direction_gripper_command`, `smolvla_skill.apply_gripper_state`).
  New exports also record `finger_max_opening` in the index, checked against `--gripper-max-opening-m`.
- **Contract:** `train_smolvla_skill.py --gripper-state binary|continuous` (default binary), `--closed-margin-m 0.0005`,
  `--gripper-action direction|commanded` (default direction), `--gripper-motion-eps-m 0.0001`,
  `--gripper-max-opening-m 0.08`. These go to `train_config.json` and `entry_vla_contract.json`.
  `smolvla_io.resolve_checkpoint_gripper_state` reads the state mode back; checkpoints without it are legacy
  continuous. The policy server reports `gripper_state` in `info` (`--gripper-state` must agree); the client takes
  `robotwin.policy.gripper_state` and the server value (must agree). The offline eval converts state and target
  actions as the checkpoint was trained (legacy: continuous + commanded). The client and server need no action-mode
  setting: the output gripper is thresholded at 0.5 as before.
- **Configs:** the three finished train configs pin `gripper_state: continuous`, `gripper_action: commanded`, and the
  deploy config pins `gripper_state: continuous` (its checkpoint is the first run). New
  `configs/train/smolvla_place_mug_cardbox_world_pre10_bingrip.yaml`: world_pre10 data, binary state, direction
  action, run dir `..._world_pre10_bingrip_h16_s1000_seed0`.
- **Unverified on real data:** the 0.5 mm margin assumes the sim reports the open gripper within 0.5 mm of 0.08 m,
  and the 0.1 mm deadband assumes still fingers jitter less than that. Check `state_gripper_closed_fraction` and
  `action_gripper_close_fraction` in the trainer's `--dry-run` report before training.
- **Changed:** `deploy/smolvla_io.py`, `deploy/smolvla_skill_client.py`, `policies/smolvla_skill.py`,
  `scripts/smolvla/{train_smolvla_skill,eval_smolvla_skill_offline,smolvla_policy_server}.py`,
  `scripts/pi05/export_pi05_skill_lerobot.py` (index field only), `scripts/deploy/run_robotwin_deploy.py`, tests.
- **Verified (local, synthetic fixtures / fake transports):** `pytest tests` 334 passed, 16 skipped (entryvla env).
  Not run: training, server, offline eval and deploy with a binary checkpoint.
- **Pending user commands (server, entry-VLA root, after syncing these files):**
  `~/miniconda3/envs/smolvla/bin/python scripts/smolvla/train_smolvla_skill.py --config configs/train/smolvla_place_mug_cardbox_world_pre10_bingrip.yaml --dry-run`,
  then the same without `--dry-run`, then `eval_smolvla_skill_offline.py` with that config and
  `--checkpoint runs/smolvla/place_mug_cardbox_wristhead_world_pre10_bingrip_h16_s1000_seed0/checkpoint_001000`. To deploy it,
  set `robotwin.policy.checkpoint` to that checkpoint, `frame: world`, `gripper_state: binary`.

- 2026-11-04: Added native method tables to Project Note, tab `t.4re5n6deb27a`: stages, event fusion, phase templates and all 15 skill names. Document ID `1wEjgzkl4x8bAMeRYQwtCPS6mS_A8Pr002V-5YQiFx5Y`. Verified all 181 cell values, preserved other tabs, and visually checked PDF pages with repeating table headers. Explained shared event families, wrist-only limitations and the existing soft-hand tip-offset mismatch. No code/config changes or inference.

- 2026-11-05: Rewrote Project Note method tab (`t.4re5n6deb27a`, document `1wEjgzkl4x8bAMeRYQwtCPS6mS_A8Pr002V-5YQiFx5Y`) for paper explanation: all 15 skills with illustrative binary C/H/M/R/S/T/V/B evidence and examples, event-based inter-skill transitions, and within-skill MP/VLA phases. Explicitly separates semantic names from event families and missing observations from No. Verified 206 table cells, other tabs preserved (excluding expiring image URLs), and rendered PDF pages. No code/config/runtime changes.

- 2026-11-05: Updated Project Note method tab with a five-family summary before skill identification; inserted a family column and grouped all 15 evidence rows by Grasp, Place, Contact, Held and Handover. Family is conditional on the shown example. Verified exact cell values, original paragraph text/other tables/tabs preserved, and PDF layout.

## place_mug_cardbox SmolVLA on the 2026-11-04 demo set, binary/direction gripper (2026-11-05, user-requested)
- **Why:** the mug demos were re-collected on 11-04 17:58 (arms start at the ready joints, gripper fully open). The
  states, Stage 2 libraries, SmolVLA exports and entry-model caches on the server were all built from the deleted
  11-03 set.
- **Segmentation (server, GPU 1, 15 min, tmux `mug_seg_d1104`):** `DATASET=demo_custom_fr3duo_soft TASKS=place_mug_cardbox
  bash scripts/phase_split/run_skill_library_gt.sh` (Qwen3.8 Stage 1, s2gt Stage 2 only, no wrist library). 20/20
  libraries: pick_up -> place on the scene arm, all grounded (episodes with "insert" mapped to place). The old outputs
  were moved (not deleted) to `data/entry_process/fr3duo_soft_stale_mug_demos_1103/`.
- **Entry labels changed:** same arm per episode, but pick entries are earlier (frames 17-34 vs 34-45), the object-
  relative entry TCP differs per episode by median 3.7 cm / 8 deg (pick) and 1.2 cm / 1.4 deg (place), and the pick
  entry gripper is open 8.0 cm (was pre-closed to 5.3 cm). The entry-pose model and its caches
  (`data/entry_train/robotwin_place_mug_cardbox_s2gt*`, frame-0 renders) still use the old set and need rebuilding.
- **Data:** `scripts/smolvla/run_export_train_eval.sh` (new launcher: export -> dry-run -> train -> eval),
  `data/smolvla/local/place_mug_cardbox_d1104_skill_wristhead_{train,val,test}`: 28 / 6 / 6 segments, 1244 / 251 / 245
  frames, entry frame, no pre-entry rows, split val 14/16/18, test 11/13/17 (each has a left-arm episode).
- **Run:** `configs/train/smolvla_place_mug_cardbox_d1104_bingrip.yaml`, 1000 steps, 6.2 min, peak 2.72 / 2.83 GB, mean
  loss 1.37 (steps 1-100), 0.105 (401-500), 0.077 (901-1000). Checkpoint
  `runs/smolvla/place_mug_cardbox_d1104_wristhead_bingrip_h16_s1000_seed0/checkpoint_001000` (contract: entry, binary,
  direction). Logs `logs/smolvla/place_mug_cardbox_d1104_skill_wristhead/`.
- **Offline eval (pose agreement on held-out demos, not task success; labels as trained):** val pos 1.31 cm, rot 2.2 deg,
  gripper acc 0.69 (hold-pose baseline 1.36 cm, 0.7 deg, 0.57); test pos 0.97 cm, rot 1.1 deg, gripper 0.79 (hold
  1.23 cm, 0.6 deg, 0.48). Not comparable with earlier runs (other demos, other gripper labels).
- **Gripper label caveats found in the real data:** before every grasp the fingers sit at 73.5 mm for some frames
  (below 79.5 mm), so the binary state reads "closed" while the gripper is still open. In 4/14 train picks the
  direction rule emits a short close-then-open pulse before the real close. In 3/14 train place segments the
  fingers end at 75.6-78.1 mm after release, so the state stays "closed" to the end. Open question for the user:
  a larger closed margin (e.g. 10 mm) and/or a minimum travel for the direction rule.
- **Not done:** deploy with this checkpoint (set `robotwin.policy.checkpoint` to it, `frame: entry`,
  `gripper_state: binary`); entry-model rebuild on the new demos.

## Stage 5 round 6 (2026-11-05, user-requested): d1104 SmolVLA, entry Method 1 vs Method 2, ID and OOD, 58 trials
- **Setup.**
  - Policy `place_mug_cardbox_d1104_wristhead_bingrip_h16_s1000_seed0` (`frame=entry`, `gripper_state=binary`).
  - Method 1 = `d1104_compare/method1_seed2` (centroid frame); Method 2 = `d1104_compare/method2_seed1` (F2G object
    frame, PointNet++). Seeds chosen by val (pos + 0.1 rot).
  - Lift 0.30 m, predicted entry. Launcher `round6_d1104/logs/r6_launch.sh` (3 chains, ports 6100-6102).
- **Sets:**
  - ID: test episodes 11/13/17 x 3.
  - OOD upright: fresh seeds 100-104 x 2.
  - OOD tilt: same seeds x 2, `place_mug_cardbox_tilt45`; all 5 seeds checked at 44.5-45.0 deg, 0 drift.
- **Checks before the trials:**
  - Both predictors end to end on an upright and a tilted frame. On the tilted frame: M1 2.6 deg, M2 32.5 deg tilt.
  - 4 deploy dry-runs.
  - First live trials: hand-off first step 2-4 mm; the gripper closes by the 2nd query.
- **Results:**

  | Set | Method 1 | Method 2 |
  |---|---|---|
  | ID | 6/9 | 0/9 |
  | OOD upright | 9/10 | 3/10 |
  | OOD tilt | 8/10 | 6/10 |
  | all | 23/29 [0.62, 0.90] | 9/29 [0.17, 0.49] |

  - Failures (predicate / termination / transit / timeout): M1 2/4/0/0, M2 8/10/0/2.
- **Diagnosis:**
  - M2 pick entries are about 2x further from the mug horizontally (4.2-4.6 vs 2.2-2.8 cm upright); 6/7 of its
    upright failures are picks.
  - ID scenes 11/13: M2's place entry is rotated 21-36 deg from M1's, and the mug is not in the box.
  - Scene 17 fails at the pick for both.
  - Tilt: M2 follows the mug (median 37 deg), M1 stays vertical but still succeeds 8/10.
- **Outputs:** `runs/deploy/mug_cardbox/round6_d1104/` plus the README round 6 section; on the server, and locally
  without .npz. SmolVLA servers stopped.

## Stage 5 round 7 (2026-11-05, user-requested): mug leaning 45° with its rim towards the robot, 20 trials
- **New scene.** `place_mug_cardbox_tilt45` gained `LEAN_YAW_DEG`. It turns the lean, handle and support plates
  about the mug's bottom; the turn is mirrored per side, and 0 keeps the old scene (seed 100 re-checked: identical).
  With a turned lean the handle points away from the box, and `tilt_info` records the bounding-box gaps to the box.
  The new task `place_mug_cardbox_tilt45_rim2robot` uses −90°, so the rim faces the robot. It is linked on the server.
  A 135° variant was tried and dropped: on seeds 100, 102 and 103 the mug or its plates hit the box.
- **Scene check.** Seeds 100–104: the mug settles at 44.6–45.0° with no drift. It clears the box by ≥ 3.4 cm, and
  the support plates by ≥ 1.6 cm. Stills: `runs/robotwin_diag/tilt45_rim2robot/`.
- **Run.** Seeds 100–104 × 2 trials, otherwise as round 6 (d1104 SmolVLA, Method 1 seed 2 vs Method 2 seed 1).
  - Method 1: 6/10 [0.31, 0.83]. Method 2: 1/10 [0.02, 0.40].
  - Method 1 keeps a vertical grasp (46° off the mug axis) that pinches the rim.
  - Method 2 tilts 29° (median), towards the robot in 8 of 10 trials, the opposite way to the mug axis.
  - Details: `runs/deploy/mug_cardbox/README.md` round 7. Outputs: `runs/deploy/mug_cardbox/round7_tilt45_rim2robot/`
    (local copy without .npz). Servers stopped.
- **Figure (seed 103, trial 0, pick).** Made with `scripts/visualization/plot_deploy_entry_f2g.py`. Inputs: the trial's
  frame 0 and the saved predictions; the saved cloud and F2G pose are rebuilt exactly. F2G puts the mug's up axis 27° from
  vertical (the mug leans 45°) and its size at 0.157 × 0.041 × 0.149 m. Output:
  `runs/figures/f2g_object_frame/tilt45_rim2robot_s103_t0_S1_left.png`.

## SmolVLA without the arm name in the prompt, 5000 steps (2026-11-07, user-requested)
- **Change:** the task text is the bare instruction ("pick up the medium beige mug"), not "right arm: ...". The
  checkpoint contract stores `arm_prompt` (`entry_vla_contract.json`, `train_config.json`); checkpoints without it
  are legacy = prefixed. `smolvla_io.format_task / normalize_task / resolve_checkpoint_arm_prompt`; the trainer accepts
  `--no-arm-prompt` exports (refused before) and requires val in the same format; the policy server reports
  `arm_prompt` in `info` and strips a stale "<arm> arm: " prefix for `arm_prompt=false` checkpoints (so
  `ros_deploy/rosdeploy/vla.py`, which still sends the prefix, gets the trained format); the RoboTwin client formats
  from the server's `arm_prompt`.
- **Run:** `configs/train/smolvla_place_mug_cardbox_d1104_noarm_s5000.yaml` = d1104_bingrip (entry frame, binary /
  direction gripper, same split and hyperparameters) with 5000 steps, save every 1000. Data
  `data/smolvla/local/place_mug_cardbox_d1104_noarm_skill_wristhead_{train,val,test}` (28 / 6 / 6 segments, 1244 /
  251 / 245 frames, as the prefixed export). Server tmux `smolvla_noarm`, log `logs/smolvla/d1104_noarm_s5000_pipeline.log`,
  run `runs/smolvla/place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0`.
- **Done:** 5000 steps in 28.6 min (cuda:1), peak 2.72 / 2.83 GB; mean loss 1.36 (steps 1-100), 0.097 (901-1000),
  0.036 (2901-3000), 0.017 (4901-5000). Contract of `checkpoint_005000`: entry, `arm_prompt: false`, binary, direction.
- **Offline eval of checkpoint_005000 (pose agreement on held-out demos, not task success), vs the 1000-step prefixed
  run:** val pos 1.47 vs 1.31 cm, rot 1.90 vs 2.16 deg, gripper acc 0.79 vs 0.69; test pos 1.03 vs 0.97 cm, rot 1.22
  vs 1.14 deg, gripper 0.79 vs 0.79 (hold-pose baseline val 1.36 cm / 0.72 deg, test 1.23 cm / 0.60 deg). Prompt and
  step count changed together, so the difference cannot be assigned to either; intermediate checkpoints
  (1000-4000) not evaluated. Not deployed.
- **Tests:** local 27 passed / 7 skipped (pandas fixtures), server smolvla env `tests/test_smolvla_skill.py` 14 passed.
- **Entry model (same request):** Method 2 retrain without the arm in the text is assigned to the Entry Pose
  estimation session.

## Entry Method 2 without the arm in the text (2026-11-07, orchestrator-requested)
- **Change.** The model text template is now read from the checkpoint (`text_template`, falling back to the cache
  index for older checkpoints) by `predict_robotwin_entry.py`; the deploy selector adds no prefix and records the
  template. `retemplate_entry_cache.py` copies a cache with a new template and re-embeds only the text, so the run
  differs from d1104 Method 2 in the text alone ("pick up the medium beige mug" vs "left arm: pick up ...").
  Configs `robotwin_place_mug_cardbox_d1104{,_objf}_noarm.yaml`, runner `run_d1104_noarm.sh`, per-arm comparison
  `compare_entry_reports.py`. Caches `..._d1104_noarm` (built, not trained) and `..._d1104_objf_noarm`.
- **Result (3 seeds, medoid, position m / rotation rad).** Val: arm text 0.078/0.79, no arm 0.075/0.51. Test: arm
  text 0.056/0.82, no arm 0.052/0.97. Per arm, the left rotation error falls on val (0.80 -> 0.37, 2 episodes) but
  rises on test (0.90 -> 1.33, 1 episode); right is unchanged (val 0.78 -> 0.81, test 0.79 -> 0.80). Baselines in
  the same object frame (they know the arm through their group): nearest demo val 0.069/0.88, test 0.070/0.80;
  mean entry val 0.069/1.12, test 0.060/0.69. With 1-2 left episodes per split the per-arm effect is not resolved.
- **Outputs.** `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_noarm/` (seed 0, deployable),
  `runs/entry_diffusion/d1104_noarm_compare/` (seeds 1-2, `compare.json`). Not deployed.
- **Tests.** 39 passed (`tests/test_robotwin_entry.py`, `tests/test_deploy_stage5.py`), including template round
  trip, checkpoint precedence and re-templating on synthetic caches. Predict dry-run checked for both templates.

## Stage 5 round 8 (2026-11-07, user-requested): no arm name in either model's instruction, 29 trials
- **Setup:** as round 6 (lift 0.30 m, predicted entry, same three sets), Method 2 only (user). Entry
  `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_noarm/best.pt` (seed 0, best val pos + 0.1 rot);
  SmolVLA `place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0/checkpoint_005000`. Checked in trial
  outputs: entry `model_text` = bare instruction, client `arm_prompt: false`. Launcher
  `runs/deploy/mug_cardbox/round8_noarm/logs/r8_launch.sh` (3 chains, ports 6110-6112, GPU 0).
- **Results (vs round 6 Method 2 / Method 1):** ID 0/9 (0/9, 6/9); OOD upright 2/10 (3/10, 9/10); OOD tilt 5/10
  (6/10, 8/10); all 7/29 [0.12, 0.42] (9/29, 23/29). Failures: task predicate false 19, termination 3.
- **Diagnosis (oracle, diagnostics only):** pick entries closer to the mug (horizontal median 2.6 cm vs 4.2-4.6 in
  round 6), pick failures 3 vs 12; most failures now finish all skills with the mug not in the box (place side).
  Tilt: entry follows the mug lean (37.6 deg), 9.9 cm horizontal. Entry text and SmolVLA (prompt + 5000 steps)
  changed together, so effects are not separable.
- **Outputs:** `runs/deploy/mug_cardbox/round8_noarm/` on the server; servers stopped.

## ROS deploy in Isaac Sim, 20 scene seeds (2026-11-08, user-requested)

- **Setup:** `ros_deploy/scripts/run_batch.py --config ros_deploy/config/batch_isaac_mug.yaml`. Scene seeds 0-19 (`run_simulation.py --task mug --seed N`, headless), one at a time; per seed Isaac -> MoveIt / ros2_control -> egocentric recorder -> `run_episode.py` (notebook stages S1 then S2: entry prediction over ssh, MoveIt entry, handoff `settle`, 40 SmolVLA queries x 8 steps, lift) -> all stopped. Models: entry `..._objf_noarm_full/last.pt`, SmolVLA `place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0/checkpoint_005000`; policy and entry seeds fixed at 0. Isaac working copy as found (user's uncommitted config / layout / URDF friction edits; SDF mug and pad colliders, kinematic table).
- **Success (ground truth, sim):** RoboTwin's place_cup_cardbox rule on the PhysX mug pose (`run_simulation.py --object-log`, `rosdeploy/success.py`): bottom inside the box body (3 cm margin), within 3 cm of the floor, upright (model +y z > 0.9), both grippers open (>= 0.064 m).
- **Result:** 0/20 (Wilson 95 % [0, 0.16]). No episode lifted the mug while upright; it ended on its side in 6/20. Failure categories: 11 safety stop at the first S1 policy query (first waypoint 6-27 cm from the arm; the arm was 5-55 cm short of the entry pose: the MoveIt entry path swept the gripper into the mug and knocked it over, seen in the head video of seed 3; MoveIt has no mug / box collision objects); 7 S1 grasp missed (gripper closed on nothing, opening 0.0 after S1, mug untouched or nudged); 1 knocked over during S1 then S2 ran; 1 S2 entry path rejected (a point at z 0.701 m, workspace max 0.70 m, after the 0.30 m S1 lift). Mean 98 s wall per seed incl. simulator start (24 s).
- **Records:** `runs/ros_deploy/batch_20261108_mug20/` (`summary.md`, `results.jsonl`, per seed `egocentric.mp4` at sim speed, `success.json`, `session/` stage records, logs). `--rescore` re-scores from the files.
- **Pending / ideas:** planning-scene collision objects for the mug and box (or an approach waypoint above the entry pose) before judging the policy; workspace z limit vs the lift height; empty `~/Projects/cup_cardbox_isaac_sim/runs/` left by the first seed-0 try (delete by hand).

- 2026-11-10: Created 14-slide live PI report for Nov 5–10, 2026 (`artifact_5k9xEZTIoW7c_ioqchzC3LtUpPLNIP4c`). Covers d1104 entry comparisons, harder tilt diagnostics, no-arm runs, ROS/Isaac integration, the 0/20 batch, paper method and proposed next tests. Sources in speaker notes, native result tables, saved scene/diagnostic images. Rendered and inspected all 14 slides; corrected image sources and enlarged the F2G panels. Kept nominal controller capability separate from the Nov 8 batch settings (5 ms, settle). No training or rollouts run.

## Entry Method 2 with the box pose fitted to the cloud (2026-11-11, user-requested)
- **What.** Method 2 (F2G object frame, d1104 demos, arm in text) retrained on an object frame whose place-target
  (box) pose is corrected by `object_frame.refine_yaw_with_cloud`: yaw about F2G's up axis, centre and size re-fitted
  so the merged cloud lies in the box. Mugs keep F2G's pose (their yaw comes from the handle). Config
  `robotwin_place_mug_cardbox_d1104_objf_ref.yaml`, runner `run_d1104_objf_ref.sh`, fit check `check_box_fit.py`.
- **Fit.** Box: cloud points inside the box 0.43 (min 0.23) with the raw F2G pose -> 1.00 corrected; all 20 turned
  by -84 to -90 deg. Mugs: 0.98 inside, unchanged.
- **Result (3 seeds, medoid, m / rad).** Val 0.078/0.79 -> 0.077/0.77; test 0.056/0.82 -> 0.057/0.89. Place samples,
  the only ones the correction changes: val 0.115/0.48 -> 0.104/0.54, test 0.061/0.53 -> 0.064/0.55, i.e. no clear
  change. Rotation error is dominated by the pick (1.0-1.2 rad), whose frame is untouched. Method 1 stays better on
  rotation (val 0.44, test 0.52). Outputs `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_ref/` (seed 0)
  and `runs/entry_diffusion/d1104_objf_ref_compare/`. Not deployed; deploy with `--refine-pose auto`.
- **Final model on all demos (2026-11-11, user-requested).** `train_entry_diffusion.py --all-data` trains on
  train + val + test (40 samples), with no validation and no early stop, and saves the final weights as both
  `last.pt` and `best.pt`. Method 2 corrected, 3000 steps, seed 0:
  `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_ref_alldata/`. There is no held-out measure. Fit on its
  own training demos: 2 mm / 0.04 rad, sample spread 5 mm, so it reproduces the demos almost exactly.
  A 1000-step version (`..._objf_ref_alldata_1k/`) fits them less tightly: 5 mm / 0.07 rad, sample spread 16 mm.

## Stage 5 round 9 (2026-11-13, user-requested): bare-VLA baseline on the round 6/8 sets, 29 trials
- **Policy:** one SmolVLA trained on whole d1104 demos (export `--full-episode --frame world`, 14 train episodes,
  binary gripper, arm prompt, 5000 steps; `configs/train/smolvla_place_mug_cardbox_d1104_bare_world.yaml`).
  Offline: val 5.95 cm / 12.8 deg (hold-pose 5.08 cm / 3.7 deg), test 4.51 cm / 12.9 deg.
- **Deploy:** `scripts/deploy/run_robotwin_bare.py`. From the ready pose the VLA drives one arm for 600 steps (36 s;
  demos 145-210), 8 of 16 steps per query; no entry, planner or monitor. Arm = LABELLED ORACLE mug side. Fixed
  instruction from train episode 4. Success = simulator predicate at the end. Launcher
  `runs/deploy/mug_cardbox/round9_bare/logs/r9_launch.sh`.
- **Results:** ID 0/9, OOD upright 0/10, OOD tilt 0/10; all 0/29 [0, 0.12]. Predicate never true at any step.
  Decomposed on the same trials: round 6 Method 1 23/29, Method 2 9/29; round 8 7/29.
- **Failures:** the mug is untouched in 21/29 trials (final pose = initial). It is moved in 8 (all 6 of episodes 13 and
  17, plus seed 102 trials). It is lifted 4-8 cm in 3 (episode 13 t1, episode 17 t1/t2) but never put in the box.
- **Outputs:** `runs/deploy/mug_cardbox/round9_bare/` on the server (per-trial json + mp4, summary.json). Servers stopped.

## Stage 5 round 10 (2026-11-17, user-requested): round 6 Method 2, full 16-step chunks, 29 trials
- **Change:** only `execution.n_action_steps=16` (was 8). The runtime executes the whole predicted chunk, then waits
  for the next query (synchronous, no blending). Confirmed in the trial records (queries every 16 steps).
- **Same as round 6 Method 2:** entry `d1104_compare/method2_seed1` and SmolVLA `d1104_wristhead_bingrip_h16_s1000`,
  both with the arm name in the text; same sets, seeds, lift and termination. Launcher
  `runs/deploy/mug_cardbox/round10_m2_full16/logs/r10_launch.sh` (ports 6130-6132, GPU 0).
- **Results (round 10 vs round 6 Method 2):** ID 0/9 (0/9), OOD upright 2/10 (3/10), OOD tilt 6/10 (6/10);
  all 8/29 [0.15, 0.46] (9/29). Failures: all skills done but mug not in the box 11 (8), S1 judged failed 7 (10),
  S1 timeout 3 (2). No measurable change from executing full chunks.
- **Outputs:** `runs/deploy/mug_cardbox/round10_m2_full16/` on the server. Servers stopped.

## Stage 5 round 11 (2026-11-18, user-requested): bare VLA trained 20k steps, round 9 sets, 29 trials
- **Change:** only the training length: 20000 steps instead of 5000 (same export, data, settings, seed;
  `configs/train/smolvla_place_mug_cardbox_d1104_bare_world_s20000.yaml`, 116 min on cuda:1). Offline (vs 5k):
  val 6.47 cm / 11.8 deg / gripper 0.80 (5.95 / 12.8 / 0.80), test 4.91 cm / 13.0 deg / 0.75 (4.51 / 12.9 / 0.74).
- **Deploy:** identical to round 9 (oracle arm, 600 steps, 8 of 16 steps per query). Policy servers on cuda:1, ports
  6140-6142; launcher `runs/deploy/mug_cardbox/round11_bare_s20000/logs/r11_launch.sh`.
- **Results:** ID 0/9, OOD upright 0/10, OOD tilt 0/10; all 0/29 [0, 0.12], same as round 9. Predicate never true at
  any step. ID: mug moved in 5/9, lifted 4-9 cm in 3, knocked off the table in 1 (round 9: 5 moved, 3 lifted). OOD
  upright and tilt: mug untouched in 20/20 (round 9: 19/20). Longer training does not help the bare baseline.
- **Outputs:** `runs/deploy/mug_cardbox/round11_bare_s20000/` (local copy without the camera npz). Servers stopped.

## Stage 5 round 12 (2026-11-19, user-requested): bare-VLA data scaling, 15/30/45 demos, 29 trials each
- **Demos:** `data/raw/robotwin/demo_custom_fr3duo_soft_n51/place_mug_cardbox/` = the 20 d1104 demos (copied) + 31 new
  (seeds 22-52, all succeeded first try; same task code and config, `episode_num: 51`). Segmentation (Qwen3.8 + s2gt)
  in `data/entry_process/fr3duo_soft_n51` (episodes 0-19 linked to the d1104 outputs). Val 14/16/18, test 11/13/17 as
  before; train = the first 15 / 30 / 45 other episodes (nested, `export --max-train-eps`).
- **Training:** SmolVLA, same settings as rounds 9/11 (whole demos, world frame, arm prompt + each demo's own
  instruction, binary/direction gripper); `configs/train/bare_vla/mug51_n{15,30,45}_s{20000,40000,60000}.yaml`, 176 /
  294 / 433 min (two runs shared cuda:1). Pipeline `scripts/smolvla/run_bare_scaling.sh`. All bare runs + logs (also
  the old 5k/20k ones, renamed `d1104_n14_s*`; old paths are links) in `runs/smolvla/bare_vla/`.
- **Deploy:** as rounds 9/11 except the instruction, now the generic `"Put the mug in the rectangular box."` (deploy
  only). Trials in `runs/deploy/mug_cardbox/round12_bare_scaling/<run>/`.

| Bare model | Offline test pos / rot / grip | ID | OOD upright | OOD tilt | All (Wilson 95%) |
|---|---|---|---|---|---|
| 14 demos, 5k (round 9) | 4.51 cm / 12.9° / 0.74 | 0/9 | 0/10 | 0/10 | 0/29 [0, 0.12] |
| 14 demos, 20k (round 11) | 4.91 cm / 13.0° / 0.75 | 0/9 | 0/10 | 0/10 | 0/29 [0, 0.12] |
| 15 demos, 20k | 4.58 cm / 13.0° / 0.76 | 0/9 | 0/10 | 0/10 | 0/29 [0, 0.12] |
| 30 demos, 40k | 3.57 cm / 10.2° / 0.78 | 0/9 | 2/10 | 0/10 | 2/29 [0.02, 0.22] |
| 45 demos, 60k | 3.46 cm / 5.6° / 0.76 | 0/9 | 0/10 | 0/10 | 0/29 [0, 0.12] |

- **Reading:** offline error falls with data (val 4.65 → 4.00 → 3.18 cm, 8.1 → 4.3 → 3.8°), but closed-loop success
  stays at or near zero. The 2 successes of the 30-demo model are both trials of one scene (seed 102). The 45-demo model
  ends with the mug lifted in 5/9 ID trials (never placed) and is momentarily successful once in OOD tilt (not at the
  end). Rounds 9/11 used another instruction (d1104 episode 4's), so 14-demo vs 15-demo rows differ in prompt too.

## Bare pi0.5 LoRA, 15 demos, 20k steps (2026-11-21, user-requested): offline only
- **What:** pi0.5 (`pi05_base`) LoRA on both Gemmas (SigLIP + projections also train), the same export as the SmolVLA
  15-demo run (`data/smolvla/local/bare_vla_mug51_train_n15`: world-frame absolute TCP, arm prompt, wrist + head),
  bs 32, horizon 16. Gripper as exported (continuous closedness state, binary command action), not SmolVLA's
  binary state / direction action. `N=15 STEPS=20000 LORA=1 bash scripts/pi05/run_bare_pi05.sh`; 18 h at 3.2-4.6 s/step.
  Server: `runs/pi05/bare_vla/` (checkpoints 10000, 19999; `eval_mug51_n15_s20000_lora_{val,test}.json`).
- **Offline H=16 chunk error, step 19999** (same 446 / 463 samples as SmolVLA n15 20k, position L2, geodesic rotation):

  | | val pos / rot | test pos / rot |
  |---|---|---|
  | hold current pose | 5.00 cm / 3.6° | 5.34 cm / 4.4° |
  | SmolVLA n15 20k | 4.65 cm / 8.1° | 4.58 cm / 13.0° |
  | pi0.5 LoRA n15 20k | 3.15 cm / 3.2° | 3.58 cm / 3.2° |

  Caveats: pi0.5 counts chunk steps past the episode end (targets padded), SmolVLA masks them (~5% of steps);
  gripper accuracy is not comparable (different targets). Imitation error, not task success. A 45-demo 60k full
  fine-tune was started and stopped by the user at step ~2.3k (no checkpoint).
- **Deploy (2026-11-22), round 12 sets and protocol** (`N=15 STEPS=20000 LORA=1 bash scripts/pi05/deploy_bare_pi05.sh`;
  `run_robotwin_bare.py robotwin.policy.kind=pi05`, world-frame server, same instruction, oracle arm, 600 steps, 8/16
  executed): **0/29** [0, 0.12] (ID 0/9, OOD upright 0/10, OOD tilt 0/10), the same as SmolVLA n15 20k (0/29).
  It grasps and lifts the mug more often than SmolVLA n15 (mug held above the table at the end: 5 trials vs 1): ID
  episode 17 (left arm) 3/3 and OOD tilt seed 100 2/2 (z 0.78-0.85 m), never released into the box; the right-arm ID episodes
  11/13 never close on the mug; in 7 trials the gripper closes fully on nothing; one trial knocks the mug off the table.
  The pi0.5 server does not reseed its noise per trial (SmolVLA does). Trials:
  `runs/deploy/mug_cardbox/round12_bare_scaling/pi05_mug51_n15_s20000_lora/`.

## Bare SmolVLA with a continuous gripper action, 30 demos, 40k steps (2026-11-24, user-requested): offline only
- **What:** the round 12 n30 40k run with one change: the action gripper slot is the demo's command as closedness
  (1 − command, in [0, 1]; the sim command ramps, 16% of the acting arm's values are intermediate) instead of the binary
  finger-motion direction. State stays binary. Export `bare_vla_mug51c_{train_n30,val,test}` (`--gripper-cmd continuous`),
  config `configs/train/bare_vla/mug51_n30_s40000_gcont.yaml`, `bash scripts/smolvla/run_bare_gcont.sh`, GPU 0,
  232 min. Server: `runs/smolvla/bare_vla/mug51_n30_s40000_gcont/` (checkpoints 10k-40k, `offline_eval.json`).
- **Offline H=16 chunk error, step 40000** (same 446 / 463 samples, padded steps masked):

  | | val pos / rot | test pos / rot |
  |---|---|---|
  | SmolVLA n30 40k, direction gripper | 4.00 cm / 4.3° | 3.57 cm / 10.2° |
  | SmolVLA n30 40k, continuous gripper | 4.03 cm / 3.8° | 3.56 cm / 9.6° |

  Pose error is unchanged within noise. Gripper accuracy (0.95 vs 0.90 val) is not comparable: different targets.
  Not deployed; whether the sim deploy client handles `gripper_action: continuous` is not yet checked.

## Real demos, 14 new bags + bare SmolVLA on all 24 (2026-11-24, user-requested)
- **Processing:** 14 bags `rosbag2_2026_11_23-*` (same 60 topics, EGO depth present; `23_11_2026.zip` = the same
  bags). Local: `real_rosbag_batch.sh` (convert + manual plan + Stage 2), `rosbag_real_frames.py`, then Qwen3.8 Stages
  0-3 via the new `scripts/phase_split/real_vlm_batch.sh` (vLLM on server GPU 0, ssh tunnel), layout rebuilt with
  24 demos (episode_0-9 unchanged, 10-23 = the new bags). All 14: plan pick_up mug -> insert mug, both skills on the
  left arm; Stage 3 S1 verified 6/14, S2 verified 5/14 (rest rejected / inconclusive, label needs_review). Chain
  log `logs/real_new14/`. The entry-radius variants (`qwen38_cr_aug*`) exist for the first 10 bags only.
- **Bare SmolVLA:** `configs/train/bare_vla/real24_s10000_gscont.yaml`, `scripts/smolvla/run_bare_real.sh`: whole demos,
  world frame (rail_link), continuous gripper state + action (max opening 0.0774 m), wrist + ego, 10k steps, GPU 0,
  all 24 demos in train (no held-out split; eval = train-fit check only). Export needs `--max-frames 0` (real demos
  are 300-610 frames). Export 24 segments / 10862 frames. Done 18:26 (54.4 min). Server:
  `runs/smolvla/bare_vla/real24_s10000_gscont/` (checkpoints 2500-10000). Train-set fit (NOT held-out), ckpt 10000,
  stride 4: H=16 chunk pos 0.90 cm / rot 1.1 deg / gripper 0.995 (hold-pose baseline 3.27 cm / 3.8 deg / 0.91).
  Not deployed; the ROS deploy notebook for bare VLA (`bare_vla_task_mug_cardbox.yaml`) is not yet pointed at it.
- **Bare pi0.5 LoRA on the same 24 demos (user, 2026-11-30): DONE** on server GPU 1, tmux window `pi05real24`,
  00:27-09:24 training (~9 h), eval 09:37. Train-set fit (NOT held-out; the eval JSON's "unseen scene seeds" note is
  generic and wrong here), step 9999, stride 1, n 10862: H=16 chunk pos 0.58 cm / rot 0.75 deg / gripper 0.998
  (hold-pose 3.22 cm / 3.8 deg / 0.91); first step 0.44 cm, last step 0.78 cm. SmolVLA real24 used stride 4, so the
  two are close but not identical eval sets. (First launch interrupted by Ctrl-C at norm stats, relaunched.) Same export
  (`local/bare_vla_real24_train`; pi0.5 reads the continuous state + action as exported), 10k steps, bs 32, H 16,
  wrist + head, LoRA. Command: `REPO=local/bare_vla_real24_train CFG=pi05_bare_real EXP=real24_s10000_lora
  STEPS=10000 LORA=1 GPU=1 EVAL_SPLITS="train=local/bare_vla_real24_train" bash scripts/pi05/run_bare_pi05.sh`.
  Out `runs/pi05/bare_vla/checkpoints/pi05_bare_real/real24_s10000_lora/`, eval (train-fit only)
  `runs/pi05/bare_vla/eval_real24_s10000_lora_train.json`, logs `runs/pi05/bare_vla/logs/real24_s10000_lora/`.
  Final checkpoint `./9999`.

- **Skill SmolVLA on all 24 demos, entry-radius augmented (user, 2026-12-01): DONE** on server GPU 1, tmux
  `r24aug`, 01:43-03:44 (120 min), eval 03:45. Offline, ckpt 20000, held-out demos (1 per split), H=16 chunks, stride 1:
  val pick_up 1.46 cm / 2.4 deg / grip 0.96, place 0.78 / 0.8 / 0.89; test pick_up 1.37 / 1.7 / 0.84, place
  0.98 / 1.2 / 0.87 (10 cm entry). Variants: val_aug place 0.75 cm, test_aug place 1.23 cm. All-skill val 1.16 cm /
  1.7 deg / 0.93, test 1.18 / 1.5 / 0.85 vs hold-pose 1.30 / 1.2 / 0.72 and 1.30 / 0.9 / 0.77: position barely beats
  holding still and rotation does not; gripper accuracy is the clear gain. 10-demo s10000 for reference: val pick_up
  1.85 / 4.1 / 0.89, place 0.91 / 0.8 / 0.85; test pick_up 1.30 / 1.6 / 0.88, place 0.87 / 1.3 / 0.86. n = 1 demo per
  split: no success claim. Variants for all 24 bags: `real_entry_radius_aug.py --variants 5` (Stage 2 only, Qwen3.8
  Stage 0/1 plan `skill_coarse/qwen38.json`, no manual plan); demos 0-9 reproduce the 2026-11-23 variants exactly
  (old manifest kept as `qwen38_cr_augmanifest_10demos_20261123.json`); 120 libraries, all 2 left-arm skills,
  entry->contact 5.7-14.9 cm. Split as the 10-demo run: val episode 8, test 9, train 22 demos x 5 = 220 segments /
  18394 frames (val 10 / 912, test 10 / 844). Config `configs/train/smolvla_place_mug_cardbox_real24_q38craug_s20000.yaml`
  (entry frame, continuous gripper state + action, 20k steps), command in its header, log `logs/real24_q38craug_smolvla/`,
  run `runs/smolvla/place_mug_cardbox_real24_q38craug_wristhead_contgrip_h16_s20000_seed0` (checkpoints 5k-20k).

## Skill decomposition on a real dual-Franka teleop rosbag (2026-11-18)

- **Code:** `src/entry_vla/data/rosbag_real.py` (bag reader, resampling, tactile debounce, duo-URDF FK),
  `scripts/phase_split/rosbag_real_episode.py` + `configs/real_dual_arm.yaml` (bag -> signal cache, episode.npz,
  per-arm EGO|WRIST videos with arm tint; `real_fr3duo_soft` in `configs/arm_masks.yaml`),
  `scripts/phase_split/skill_plan_manual.py` (hand-written plan in place of Stages 0/1 when no VLM is served).
  `skill_phases` / `refine_skills`: new `release_still_max_s` (default null = old behaviour): caps the post-release
  stillness a place's VLA phase absorbs; a demo that stops still then ends in `rest`.
- **Decisions:** time base = EGO colour frames (bag receive time, 15 Hz). W = rail_link of
  `prismatic_fr3_duo_soft.urdf` (slider 0); TCP = `{arm}_fr3_hand_tcp` (0.195 m, not the bag URDF's 0.1034). An arm
  without joint topics = SRDF ready pose, gripper assumed open (flagged in `availability`). Contact = tactile Bool
  (runs < 0.1 s dropped); `closed_empty_aperture` = null because the soft pads close to ~0 width on the mug.
  Wrist depth reduced to the ROI gap (`tip_m` 0 assumed for the soft pads).
- **Ran:** conversion of `rosbag2_2026_11_17-15_26_37` (420 frames, 28 s; only the left arm moves; left tactile
  9.87-19.48 s; one 20 ms right-tactile blip dropped); Stage 2 with the manual plan (pick_up mug, place mug on
  cardbox, arm "any") and `refine.release_still_max_s=1.0`. Both skills ground on the left arm. Outputs:
  `data/entry_process/real_dual_arm/rosbag2_2026_11_17-15_26_37/skill_library/manual_plan/`. Tests:
  `tests/test_rosbag_real.py`, `tests/test_skill_decompose.py` 30 passed (entryvla env). Arm tint checked by eye on
  frame 0 (aligns with both arms). Installed `trimesh` 4.4.9 user-local for the system Python (ros_deploy/README.md).
- **Not run:** Stages 0/1 (VLM plan and per-arm segmentation) and Stage 3 (`--verify`): no Qwen server was up.
  The current result is "manual plan + physical grounding", not the full VLM method.
- **Contact-radius entry rule (2026-11-19):** `refine.entry_mode: contact_radius` (default `rules` = unchanged
  `choose_entry`). Entry = first frame of the last uninterrupted stretch where the TCP stays within
  `contact_radius_m` (0.20) of its position at the contact frame (grasp: first contact-mask frame in the event;
  place: last one = release); never after the event start. Reason: on the real bag the wrist-depth standoff pulled
  the S1 entry to 7.07 s, 2 s before tactile contact. Ran locally (Stage 2 only, manual plan,
  `release_still_max_s=1.0`): S1 entry frame 62 (4.14 s, contact 148), S2 entry frame 192 (12.81 s, release 292);
  outputs in `.../skill_library/manual_plan_contact_radius/`. Tests: `tests/test_skill_decompose.py` +
  `tests/test_rosbag_real.py` 31 passed.
  Rerun with `contact_radius_m=0.10` (`.../manual_plan_contact_radius_10cm/`): S1 entry frame 94 (6.27 s),
  S2 entry frame 200 (13.34 s, 10 cm before the release at frame 292); no event-start clamp needed.
- **Batch, `place_mug_cardbox` (10 bags, 2026-11-19):** `scripts/phase_split/real_rosbag_batch.sh` (convert ->
  manual plan -> Stage 2, one bag at a time, ~30 s each; skips finished bags). Instruction "Put mug inside cardbox";
  `skill_plan_manual.py --vla-instruction` added ("pick up the mug", "put the mug inside the cardbox"). Entry rule
  contact_radius 0.10 m, release cap 1 s. All 10: both skills grounded on the left arm, one tactile run each.
  Outputs: `data/entry_process/real_dual_arm/place_mug_cardbox/<bag>/skill_library/manual_plan_contact_radius_10cm/`.
  Still manual plan + physical grounding (no VLM Stages 0/1/3).
- **VLM run, same 10 bags (2026-11-19):** Qwen3.8-27B on the lab server (vLLM, ssh tunnel over 10.0.0.1), Stages 0-3
  (`skill_coarse/qwen38.json`, `skill_library/qwen38_contact_radius_10cm/`, ~2 min per bag). Plan in all 10:
  pick_up mug -> insert mug into cardbox. Stage 1: both arms claim both skills in all 10 (right arm never moves);
  Stage 2 resolves the arm to left from physics, and its phases equal the manual-plan run in 10/10. Stage 3: S1
  verified 2/10, S2 verified 3/10, rest rejected / inconclusive; most claim answers misplace the WRIST camera on the
  right arm (the left arm is at the EGO image edge, the right arm out of view). Open: EGO view / arm-identity prompt.
- **Training on the real demos (2026-11-20, user-requested; server GPU 1):**
  - Local, from the bags: `scripts/phase_split/rosbag_real_frames.py` (untinted JPEG frames + frame-0 wrist depth ->
    `<bag>/frames.npz`, ~6 s/bag) and `real_to_robotwin_layout.py` (RoboTwin layout: states.npz, HDF5, frame0, libraries
    -> `data/entry_process/real_dual_arm/robotwin_layout`, 1.2 GB, rsync'd). Bags sorted -> episode_0..9; val 8, test 9.
  - Exporter: `--gripper-cmd continuous` (action = 1 - teleop command) and `--step-s`; trainer action mode `continuous`
    (`smolvla_io.GRIPPER_ACTIONS`). Soft gripper opens to 2 x 0.0387 m: `gripper_max_opening_m 0.0774` (not 0.08).
  - SmolVLA: `configs/train/smolvla_place_mug_cardbox_real_q38r10_s20000.yaml` (continuous state + continuous action,
    wrist + ego, entry frame, 20k steps), launcher `scripts/smolvla/run_real_entry_train.sh`, log
    `logs/real_q38r10_smolvla/`. Export 16 / 2 / 2 segments (1488 / 170 / 167 frames). Done (20k steps, 111 min).
    Offline (checkpoint_020000, 2 segments each, not a robot rollout): val pos 2.0 cm / rot 3.8 deg / gripper 0.91
    (hold-pose baseline 1.3 cm / 1.2 deg / 0.72); test 1.4 cm / 1.7 deg / 0.93 (baseline 1.3 cm / 0.9 deg / 0.77).
  - Entry Method 1, first try (2026-11-20): wrist-only clouds, wrong (|p_C| up to 2.5 m); kept as `..._badcloud_aborted`
    (cache `data/entry_train/real_place_mug_cardbox_q38r10_wristonly_badcloud`). Cause: EGO depth was not extracted.
  - Entry Method 1, rerun (2026-11-23): the 2026-11-19 bags DO have `/ego/aligned_depth_to_color/image_raw` (uint16 mm,
    628 msgs). frames.npz + layout rebuilt locally with `depth0/ego`; check: at contact the left TCP is 1.3-3.6 cm (grasp)
    / 1.9-5.4 cm (place) from the nearest EGO point in all 10 demos. Config: `cloud_cams [head, left_wrist, right_wrist]`,
    `anchor_cam head`. Cache: 20 samples, |p_C| 0.10-0.16 m; right wrist rejected in all, left wrist rejected in demos
    0, 1, 9 and demo 6 S1. 10k steps in 202 s, best step 2250 -> `runs/entry_diffusion/real_place_mug_cardbox_q38r10_s10000`,
    log `logs/real_q38r10_entry_egodepth/`. Pose error (1 query per skill, K = 16): val medoid 2.5 cm / 0.10 rad
    (nearest demo 6.2 cm / 0.51 rad); test medoid 6.3 cm / 1.13 rad (nearest demo 5.1 cm / 0.55 rad); test rotation
    fails for both skills (grasp 1.16, place 1.09 rad). n = 2 per split: pose agreement only, no success claim.
  - Entry Method 2 (2026-11-23, user-requested): `configs/entry_model/real_place_mug_cardbox_q38r10_objf.yaml`, launcher
    stages `geo objframe etrain2` (log `logs/real_q38r10_entry_m2/`). F2G-Pose on the EGO view: 20/20 embedded, mug size
    ~10 x 6.5 x 13 cm in all demos, |t_WO - centroid| 1.4-3.2 cm, object up = world z. 10k steps in 193 s, best step 2000
    -> `runs/entry_diffusion/real_place_mug_cardbox_q38r10_objf_s10000`. Medoid (min-over-K of 16): val grasp 3.3 cm /
    0.23 rad (2.7 / 0.24), place 5.2 / 1.54 (5.1 / 1.38); test grasp 4.0 / 1.08 (1.8 / 0.29), place 4.7 / 1.12 (1.0 / 0.27).
    On test a sample within 0.3 rad exists but the medoid picks another rotation mode (possibly the F2G yaw of the
    symmetric box / mug; not checked). Same n = 2 caveat; neither method is better on both val and test.
  - Real deployment config (2026-11-23): `ros_deploy/config/real_data_training_place_mug_cardbox.yaml` (clone of the
    Isaac one, changes marked "real-trained"): model W = rail_link (identity), model TCP = the 0.195 m URDF hand_tcp =
    ROS hand_tcp (0.1716 m) + 0.0234 m along z (new `frames.model_tcp: urdf_hand_tcp`, `rosdeploy.frames.model_tcp_transform`;
    default `robotwin` unchanged); continuous gripper (close_at 1.0, max / open width 0.0774 m); step_dt 0.0667 s;
    left arm; library instructions; real entry Method 1 checkpoint (Method 2 in a comment); moveit_controllers_real.
    Checked: unit test, check_deploy --dry-run, entry predictor --dry-run of both real checkpoints. Not run on the robot.
    Pre-existing: 3 `test_vla_client_task_follows_server_arm_prompt` failures from the uncommitted Isaac-config edit.
  - Robot run `runs/ros_deploy/20261123_174752` (user): S2 never released. The policy kept closedness 0.95-1.0 in all
    10 place chunks; the TCP stalled 8.1 cm from entry while every training demo releases 9.6-10.0 cm from entry (the
    fixed 10 cm contact-radius entry makes travelled distance a release cue). The run's config set
    `ros_hand_tcp_m: 0.195` (no TCP shift); the local dual_arm_ws URDF says 0.1716: open, check on the robot.
  - Entry-radius augmentation (2026-11-23, user): `scripts/phase_split/real_entry_radius_aug.py` reruns Stage 2 with
    5 radii per demo from U[6, 15] cm (seeded) -> libraries `qwen38_cr_aug0..4` (layout + manifest
    `qwen38_cr_augmanifest.json`; entry->contact 6.0-14.9 cm, median 10.9). Exporter `--tag` takes a comma list (segment
    records `library_tag`). Export: train 80 segments / 7621 frames (aug only), val 10 / 912, test 10 / 844.
    SmolVLA `configs/train/smolvla_place_mug_cardbox_real_q38craug_s10000.yaml` (10k steps, GPU 0, user), launcher
    stage `export_aug`, log `logs/real_q38craug_smolvla/`: training started 18:20, ~0.36 s/step; eval on the 10 cm
    val/test and on the augmented val/test follows in the same chain. Done 19:22 (60.7 min, 2.8 GB, final loss 0.0068).
    Offline eval (not a rollout), ckpt 10000, place skill, 10 cm val / test: 0.9 / 0.9 cm, gripper acc 0.85 / 0.86
    (20k fixed-10 cm model: 0.7 / 1.2 cm, 0.95 / 0.98); pick_up 1.9 / 1.3 cm (20k: 2.9 / 1.6). Lower place gripper
    accuracy is expected if the 20k model used the travelled distance as the release cue; only a robot run shows
    whether it now releases.
  - Entry model Method 1 on the entry-radius variants (user, 2026-11-23): config
    `configs/entry_model/real_place_mug_cardbox_q38craug.yaml` (tags qwen38_cr_aug0..4, one sample per variant:
    80 train / 10 val / 10 test; same frame-0 inputs, different entry targets), cache
    `data/entry_train/real_place_mug_cardbox_q38craug`, run `runs/entry_diffusion/real_place_mug_cardbox_q38craug_s10000`,
    GPU 0, log `logs/real_q38craug_entry/`. `list_skill_entries` / the cache builder take a comma list of tags.
    Done 21:56 (224 s, best step 2250). Medoid vs each variant's entry, val / test: grasp 1.1 cm 0.10 rad / 7.5 cm
    1.24 rad; place 3.2 cm 0.15 rad / 5.6 cm 1.11 rad; sample spread 2.4-3.1 cm (10 cm model 0.5-2.1 cm). Test
    rotation still ~1.1 rad and worse than the train-mean baseline (one test demo). Not comparable 1:1 with the
    10 cm model (different targets).
  - Entry model Method 2 on the same variants: `configs/entry_model/real_place_mug_cardbox_q38craug_objf.yaml`
    (F2G 100/100, 0 failures), run `runs/entry_diffusion/real_place_mug_cardbox_q38craug_objf_s10000` (best step
    1750, GPU 0, log `logs/real_q38craug_entry_m2/`). Medoid val / test: grasp 3.1 cm 0.51 rad / 7.8 cm 1.23 rad;
    place 2.8 cm 0.32 rad / 5.5 cm 0.36 rad; sample spread 3-6 cm. Test place rotation 0.36 rad is the only test
    rotation below the train-mean baseline among the real entry models; test grasp is still off by ~1.2 rad.

### Stage 1–2 explanatory timeline (2026-11-20)
- Added `docs/figures/stage1_stage2_example/`: reproducible PNG/SVG timeline, generator, exact JSON output and interpretation/caption. Synthetic test fixture + mocked Stage 1; actual Stage 2 with default rules-based entry selection. No experimental claim.
- Demonstrates right→left arm correction, boundary 4.6→4.4 s despite continuous contact, and MP/VLA phases with entries at 2.2/7.8 s. Core pipeline code unchanged.
- Checked: generator completed with assertions for arm, boundary, entries and complete nonoverlapping phase coverage; rendered figure visually inspected. No model, simulator, training or full evaluation run. No pending commands or blockers.

## Bare pi0.5 on the ROS deploy (2026-11-24, user-requested): code + config only, not run on the robot
- `ros_deploy/rosdeploy/vla.py`: `Pi05Client` (same interface as `SmolVLAClient`) and `make_vla_client` picked by
  `vla.kind: smolvla | pi05`; `session.connect` uses the factory. The pi0.5 server has no info/reset, so frame,
  gripper_state and arm_prompt are declared in the config (validated as required) and not checked against the server.
- Config `ros_deploy/config/bare_vla_pi05_place_mug_cardbox.yaml` (copy of the bare SmolVLA config): port 6031,
  checkpoint `pi05_bare_mug51/mug51_n15_s20000_lora/19999` (the only trained bare pi0.5; 0/29 in RoboTwin sim), world
  frame, continuous closedness state (pi0.5 trains on the raw export; only the SmolVLA trainer binarizes), arm prompt.
- Tests: 3 new mocked-server tests in `tests/test_ros_deploy.py` pass (run without pytest; local pytest is broken).
  `test_real_trained_config_maps_rail_hand_tcp_to_the_0195_urdf_tcp` fails on the user's uncommitted edit of the real
  config (`ros_hand_tcp_m` commented out), unrelated.
- Pending (user): start the pi0.5 server (command in the config), tunnel 6031, notebook CONFIG = the new file.

## RoboTwin scene matched to the real hardware: `fr3-duo-soft-realcam` (2026-11-24, user-requested)
- Measured on the real robot (frame 0 of run 20261123_222110, /ego depth RANSAC plane + the user's calibration
  `configs/robots/real_camera_calibration_20261023.yaml`, base = right_fr3_link0): table surface 0.057 m below
  right_fr3_link0 (table normal within 1 deg of the URDF's 45 deg arm roll); /ego 0.81 m above the table, 39.7 deg down.
  Stock fr3-duo-soft: link0 0.128 m above the table, head camera 0.86 m above it, 64 deg down.
- `scripts/robotwin/make_realcam_embodiment.py` writes the separately named embodiment `fr3-duo-soft-realcam`
  (stock one unchanged): robot root lowered 7.83 cm (rail_link z 0.755 -> 0.676667) so the table (still 0.74, as
  RoboTwin's cuRobo collision table assumes) is 5.0 cm below right_fr3_link0; head camera = T_W_link0 @ T_base_ego;
  camera type `D435_ego_real` (fx 606.2 at 640x480, fovy 43.2 deg, centred). Registers it and writes task config
  `demo_robodojo_fr3duo_soft_realcam.yml`. Built on the server (registry backups `*.bak_20261124`).
- Models trained on this variant need ros_deploy `frames.robotwin_rail_xyz: [0.0, -0.475, 0.676667]`.
- Box moved 5 cm away from the robots in this variant only: task-config key `box_y_shift: 0.05` (generator
  `--box-y-shift`), read by `place_cup_cardbox.setup_demo` (default 0, stock configs unchanged). Rendered seed 0:
  server `runs/robotwin_diag/realcam_box5/`. Expert planning with the shifted box not yet run.
- Mug follows: `box_y_shift` also shifts the object range OBJ_YLIM; task-config key `obj_in_head_view: true`
  (realcam config) redraws the object position until a conservative object box (half 0.09 m, 0.13 m tall; tilt45
  half 0.13) projects 8 px inside the head image (`head_view_ok`, SAPIEN K/extrinsic). Offline Monte Carlo (2000
  box layouts): always found, <= 24 draws; mug y effectively [0.02, 0.10] (closer is cropped by the image bottom).
  Stock draws unchanged when the keys are absent. Seed 0 rendered: `runs/robotwin_diag/realcam_view/`. The box is
  not view-checked (its near edge can touch the image bottom).
- Checked: one reset of place_mug_cardbox seed 0 rendered (head, overview, new `front` view in render_scene_hd.py):
  server `runs/robotwin_diag/realcam/place_mug_cardbox_s0/`. Head view matches the real /ego perspective; scene
  appearance (white table, no background) still differs. No demos collected, no planning or rollout run.

## Bare SmolVLA on the realcam scene, 50 demos, 10k steps, continuous gripper state + action (2026-11-24, user-requested)
- **Data:** 50 place_mug_cardbox demos in `fr3-duo-soft-realcam` (box + mug 5 cm farther, mug kept in the head view;
  expert planning failed 1 of 51 seeds), task config `demo_custom_fr3duo_soft_realcam_n50`, raw
  `data/raw/robotwin/demo_custom_fr3duo_soft_realcam_n50/place_mug_cardbox/fr3_duo_soft_realcam/`. No Qwen
  segmentation: `scripts/smolvla/make_full_episode_library.py` writes the acting arm (scene_info) + first seen
  instruction per demo, all the whole-demo export reads. Export `data/smolvla/local/bare_vla_realcam50_train`
  (50 episodes, 7379 frames, world frame, arm prompt, `--gripper-cmd continuous`). ALL 50 demos train (user request).
- **Training:** `configs/train/bare_vla/realcam50_s10000_gscont.yaml` (continuous state + continuous action, cuda:1,
  55.6 min), `bash scripts/smolvla/run_bare_realcam.sh`. Server `runs/smolvla/bare_vla/realcam50_s10000_gscont/`
  (checkpoints 2.5k-10k). Offline eval on the TRAIN split only (fit, not generalization): 0.79 cm / 0.65 deg chunk
  error, gripper 0.99. Not deployed. Deploy needs `frames.robotwin_rail_xyz: [0.0, -0.475, 0.676667]`.

## RViz markers of the VLA TCP targets (2026-11-24, user-requested)
- `ros_deploy/rosdeploy/tcp_markers.py`: MarkerArray on `viz.tcp_marker_topic` (default `/entry_vla/vla_tcp_targets`,
  frame rail_link): axes of all H predicted waypoints, gripper spheres (executed range larger), the interpolated
  controller targets (yellow), measured TCP, label. Published by `DeploySession.vla_query` on every reply and again
  by the loop / `vla_execute` with the executed range; `DeploySession.preview_vla()` draws without moving.
  Bare-VLA notebook: new Stage 2b (preview, then step). No IK, no robot animation.
- Tested: marker layout unit tests (numpy) and a MarkerArray build with ROS Humble messages. Not run with RViz or a
  robot.

## Stage 5 round 13: realcam bare SmolVLA, RoboTwin OOD-upright deploy + 60k run (2026-11-24, user-requested)
- **Deploy:** `scripts/smolvla/deploy_bare_realcam.sh` (server + sim on GPU 0). Checkpoint
  `realcam50_s10000_gscont/checkpoint_010000`, realcam scene, upright mug, fresh seeds 100-104 x 2 trials, same bare
  protocol (ready start, LABELLED ORACLE arm, generic instruction, 8/16 steps, 600 steps, predicate at the end).
- **Result (RoboTwin sim, RGB):** 3/10 [0.11, 0.60]. Successes: seed 100 (both trials, right arm), seed 103 t0 (right).
  All 4 left-arm trials (seeds 101, 104) failed. Outputs on the server:
  `runs/deploy/mug_cardbox/round13_bare_realcam/realcam50_s10000_gscont/bare_ood_upright/`.
- **60k run:** `configs/train/bare_vla/realcam50_s60000_gscont.yaml` (fresh run, no resume; 335 min on GPU 1).
  Same deploy on `checkpoint_060000`: 5/10 [0.24, 0.76] (10k: 3/10). Right arm 5/6 (seed 100 t1, 102 x2, 103 x2);
  left arm 0/4. Seed 104 (left): the predicate was true mid-trial in both trials (steps 167, 150), false at the end.
  Outputs: `runs/deploy/mug_cardbox/round13_bare_realcam/realcam50_s60000_gscont/bare_ood_upright/`.
- **Left-only scenes (2026-11-25):** task-config `obj_side: left` (mug always left of the box). Same seeds 100-104 x 2,
  but different layouts from the mixed set. 60k mixed model: 7/10 [0.40, 0.89] (fails: seed 100 x2, 101 t1). So the
  earlier left 0/4 came from 2 specific scenes, not a general left-arm failure.
  Outputs: `round13_bare_realcam/realcam50_s60000_gscont/bare_ood_upright_left/`.
- **Left-only model, 30 demos x 40k:** `realcam_left30_s40000_gscont` (30 left demos, all left-arm verified). Same
  left-only test: 0/10 [0, 0.28]; predicate true mid-trial in 2 (seed 101 t1, 104 t0), false at the end. The mixed
  60k model (50 demos, 20 left) did 7/10 on these scenes, so fewer, one-arm demos did not help.
- **Left-only model, 50 demos x 60k:** `realcam_left50_s60000_gscont` (per-demo captions). Left-only test: 2/10.
- **Left-only, 50 demos x 60k, one fixed instruction:** same 50 left demos, every prompt
  `left arm: Pick up the mug and place inside the cardbox` (`make_full_episode_library.py --instruction`, tag
  `full_episode_fixed_v1`, 1 task, 50 episodes, 7401 frames verified). Left-only test with that sentence: 10/10.
  Caveat: the per-caption model was tested with the generic "Put the mug in the rectangular box.", the fixed model
  with its exact training sentence, so instruction match and caption diversity are confounded.
  Outputs: `round13_bare_realcam/realcam_left50_s60000_gscont[_fixedinstr]/bare_ood_upright_left/`.
- **Fixed-instruction data scaling (2026-11-26, in progress):** `realcam_left30_s40000_gscont_fixedinstr` (30 left
  demos, GPU 0, tmux `left30fix`) and `realcam_left15_s20000_gscont_fixedinstr` (first 15 of the same 30, nested, via
  `run_bare_realcam.sh SRC_N=30 N=15` -> export `--max-train-eps 15`; GPU 1, tmux `left15fix`). Training only; the
  left-only test is not chained. Test command per model (PORT distinct if run together):
  `SIDE=left INSTRUCTION="Pick up the mug and place inside the cardbox" CK=runs/smolvla/bare_vla/<name>/checkpoint_<steps>
  bash scripts/smolvla/deploy_bare_realcam.sh`.

### Stage 2 DP explanatory example (2026-11-26)
- Added `docs/figures/stage2_dp_example/`: multi-skill, two-arm DP illustration (PNG/editable SVG), generator, exact synthetic inputs/actual matcher output, and method explanation. Demonstrates pick/place grouping, independent arm clocks, and global cost 90 vs a tempting path costing 450. No support signal; resolved object IDs assumed.
- Checked: actual `match_skills` assignment, local costs, total cost and absence of second-pass recovery via assertions; figure visually inspected. Core matching source unchanged. No simulator/model/training/full evaluation. No blockers or pending commands.

## Bare pi0.5 LoRA on the 50 left realcam demos, 10k steps (2026-11-27, user-requested): training
- LoRA on both Gemmas of `pi05_base` (SigLIP + projections also train; as `mug51_n15_s20000_lora`). A full fine-tune
  was started first and stopped by the user at step ~190; its outputs were deleted.
- Data: the SmolVLA 10/10 model's export `local/bare_vla_realcam_left50_fixedinstr_train` (50 left demos, world frame,
  one prompt "left arm: Pick up the mug and place inside the cardbox", continuous gripper state and action as
  exported), bs 32, horizon 16, wrist + head.
- `scripts/pi05/run_bare_pi05.sh` gains `REPO`, `CFG`, `EXP`, `EVAL_SPLITS` overrides (defaults unchanged). Command
  (server GPU 0, tmux `pi05left50`; dry-run passed):
  `GPU=0 LORA=1 REPO=local/bare_vla_realcam_left50_fixedinstr_train CFG=pi05_bare_realcam
  EXP=realcam_left50_s10000_fixedinstr_lora STEPS=10000 EVAL_SPLITS="train=local/bare_vla_realcam_left50_fixedinstr_train"
  bash scripts/pi05/run_bare_pi05.sh`
- Outputs `runs/pi05/bare_vla/checkpoints/pi05_bare_realcam/realcam_left50_s10000_fixedinstr_lora/9999`; offline eval
  on the train set only (fit check). No sim test chained.
- SmolVLA `realcam_left30_s40000_gscont_fixedinstr` and `realcam_left15_s20000_gscont_fixedinstr` finished (done);
  not sim-tested yet.
## SmolVLA action->image attention, sim vs real deploy (2026-11-27, user-requested)
- `scripts/visualization/smolvla_attention_maps.py` + `configs/visualization/smolvla_attention_realcam_left50.yaml`:
  records the 16 action tokens' softmax over the 177 prefix keys (wrist 64, head 64, language 48, state 1) in all
  160 expert attention calls (10 steps x 16 layers), maps each image's 8 x 8 token grid onto the padded 512 canvas,
  and re-runs each frame with the head background (rows above 0.5 H) painted the median sim wall colour, compared
  with a second noise seed. Requests go through the policy server's own `Runner`. The smolvla env has no
  matplotlib: compute on the server, then `--plot-only OUT` locally (entryvla env).
- Run (8 frames: sim ep 0/3 frames 0/32; real runs 20261127_174934 / _181801 calls 0/2), checkpoint
  `realcam_left50_s60000_gscont_fixedinstr/checkpoint_060000`, cuda:1. Token-grid order check passed.
  Outputs `runs/attention/smolvla_realcam_left50_fixedinstr/` (local copy and server).
- Result: head-image attention on background is 0.21-0.27 real vs 0.23-0.24 sim; modality and per-layer shares
  are nearly the same. Painting the background moves the chunk 0.25-0.46 cm (noise 0.20-0.34 cm), sim 0.07-0.11 cm.
  The head attention peaks on the mug and box cells in both. So the background does not explain the real failures.
  8 frames, 1 seed, attention != influence (language 35-41 % and padding 11-14 % act as sinks).
- Tests: `tests/test_smolvla_attention_maps.py` (5 offline, pass locally and on server).

### Literature decomposition comparison (2026-11-30)
- Added `docs/figures/decomposition_comparison/`: source-reviewed table in PNG/SVG/CSV/LaTeX, source manifest, evidence notes and generator. Scope is offline boundaries + labels; separates inference-time planning and reports missing evidence as NR. Reviewed STACK, AtomSkill v2, InSight v2, DeCo v2, Decompose & Recompose v1, and implemented inputs for ours.
- Checked: generator, CSV dimensions and visual layout. LaTeX not compiled. No core code changes, robot/model runs or performance claims; no blockers.

## Persistent entry-model server for the real deploy (2026-12-01, user-requested): code + config, not run
- Why: on the real deploy (run 20261201_115313) one entry prediction took 13.0 s (S1) / 8.7 s (S2) in `entry.mode: ssh`.
  Measured: ssh/scp ~1.3 s, remote Python + torch/transformers import 1.8 s, Qwen box detection 2.9 / 2.5 s; the rest
  is mostly reloading Qwen3-VL-4B + SAM 2.1 + the diffusion model on every call (estimate, not timed separately).
- `src/entry_vla/deploy/entry_runtime.py` (`EntryRuntime`): the predictor logic of `predict_robotwin_entry.py`, moved
  unchanged into a class that loads once and predicts many times; the CLI now calls it (`elapsed_s` still = load + predict;
  new `load_s` / `predict_s`). New `--cameras` option restricts the views.
- `scripts/entry_model/entry_model_server.py`: loads once, serves `predict` / `info` / `close` on localhost (multiprocessing
  connection, frame 0 sent as npz bytes); checks that the client's `entry.model.ckpt` is the loaded one.
- `ros_deploy/rosdeploy/entry.py`: `entry.mode: server` (connect, predict, close per skill, through an ssh tunnel) and
  `entry.send_cameras`. Real deploy config now uses `mode: server`, port 6040, and TEMPORARILY `send_cameras: [head]`
  (user request, to save time). The model was trained on the merged head + wrist cloud and head + skill-wrist crops, so
  head-only is an input shift; every prediction records it under `camera_override`.
- Tests: `tests/test_entry_server.py` (synthetic: camera restriction, npz subset, client/server round trip against a fake
  server, unreachable server, server `--help` / `--dry-run`): 5 passed. Not run: the real server, any timing of it.
- Known stale test: `test_real_trained_config_maps_rail_hand_tcp_to_the_0195_urdf_tcp` expects the 0.0234 m TCP shift,
  but the user's uncommitted config edit sets `ros_hand_tcp_m: 0.195`.

## Entry Method 1 on all 24 real demos, 10k steps (2026-12-01, user-requested): done
- Config `configs/entry_model/real_place_mug_cardbox_real24_q38r10.yaml` (10-demo config, new cache / run paths; 10 cm
  library, no augmentation). Launcher `STAGES="cache embed etrain" ... GPU=1 bash scripts/smolvla/run_real_entry_train.sh`,
  log `logs/real24_q38r10_entry/` (server). Cache 44 / 2 / 2 samples (22 / 1 / 1 demos), 0 skipped; 228 s training,
  best step 2000 -> `runs/entry_diffusion/real_place_mug_cardbox_real24_q38r10_s10000/best.pt`.
- Medoid pose error (K = 16, one query per skill, val = demo 8, test = demo 9), 24-demo vs 10-demo model:
  val grasp 1.4 cm / 0.06 rad (3.0 / 0.12), val place 3.7 / 0.11 (2.1 / 0.08); test grasp 10.6 / 1.50 (9.2 / 1.16),
  test place 1.8 / 0.87 (3.4 / 1.09). Test rotation still fails for both skills. n = 1 per cell: pose agreement only.
- Found: the deploy config's S2 instruction "place the mug into the cardbox" differs from the training text
  "insert the mug into the cardbox" (entry model and skill SmolVLA); not edited (user's file), user told.

## pi0.5 LoRA on 24 real demos, decomposition data (10 cm entry), 10k steps (2026-12-01, user-requested): done
- Export `local/place_mug_cardbox_real24_q38r10_wristhead_train` (44 segments / 3672 frames, 22 demos; entry frame, wrist +
  head, continuous gripper, 15 Hz). Launcher `OUT=runs/pi05/skill_real REPO=... CFG=pi05_skill_real
  EXP=real24_q38r10_s10000_lora STEPS=10000 LORA=1 GPU=1 MEM=0.7 bash scripts/pi05/run_bare_pi05.sh`.
  3.2 s/step, 13:37-22:34 (~9 h). Checkpoint `runs/pi05/skill_real/checkpoints/pi05_skill_real/real24_q38r10_s10000_lora/9999`.
- Offline (step 9999, stride 1, val = demo 8, test = demo 9, 10 cm exports; pos cm / rot deg / gripper acc):
  val pick_up 1.29 / 2.0 / 0.98, place 0.59 / 0.9 / 0.94 (all 0.98 cm / 1.5 / 0.96 vs hold 1.30 / 1.2 / 0.74);
  test pick_up 1.23 / 1.3 / 0.97, place 0.83 / 0.7 / 0.91 (all 1.03 / 1.0 / 0.94 vs hold 1.34 / 0.9 / 0.78).
  Imitation error on 1 demo per split, not task success. Deploy: server with `--entry-relative`, `vla.frame: entry`.

## Bare VLAs on the first 10 real demos (2026-12-05/07, user-requested)
- Exports `data/smolvla/local/bare_vla_real10_{train,val,test}` (`scripts/pi05/run_bare_pi05_real10.sh`): whole demos,
  world frame, wrist + head, continuous gripper; train = episodes 0-7, val 8, test 9 (the 10-demo skill-model split).
  Export fix: episodes are sorted numerically, so `--max-train-eps N` keeps the first N by index (earlier string sort
  put episode_10 before episode_2; the sim mug51 n15/n30/n45 subsets were built before this fix, not re-checked).
- Bare pi0.5 LoRA, 10k steps: `runs/pi05/bare_vla/checkpoints/pi05_bare_real/real10_s10000_lora/9999`. Offline
  H=16 chunk error (pos / rot / gripper acc), final step, vs hold-current-pose: val 3.13 cm / 4.2 deg / 0.98 vs
  3.40 / 3.0 / 0.92; test 3.49 / 5.9 / 0.98 vs 3.59 / 5.3 / 0.94. Barely better than holding the pose in position,
  worse in rotation (one demo per split; imitation error, not task success).
- Bare SmolVLA, 20k steps (`configs/train/bare_vla/real10_s20000_gscont.yaml`, `run_bare_real.sh` NAME=real10_s20000_gscont
  STAGES=train GPU=1): done (112 min), `runs/smolvla/bare_vla/real10_s20000_gscont/checkpoint_020000`. Offline
  error vs hold-pose: val 4.34 cm / 6.6 deg / 0.97 vs 3.45 / 3.0 / 0.92; test 4.19 / 7.3 / 0.97 vs 3.63 / 5.4 / 0.94.
  Worse than holding the pose in position and rotation; only the gripper is better.
- Bare SmolVLA, all 24 real demos, 60k steps (`configs/train/bare_vla/real24_s60000_gscont.yaml`, 2026-12-07): the
  tmux session was killed at step ~54.9k; resumed from `checkpoint_050000` with the new trainer option
  `--resume-from` (launcher `RESUME=...`): weights + step + LR schedule continue, AdamW moments restart (not saved
  in checkpoints), data order restarts from the seed. So steps 50k-60k are close to, not identical with, an
  uninterrupted run. Loss at 50,050 = 0.013 (0.020 before the kill): the weights loaded.
  Done (resumed part 56 min): `runs/smolvla/bare_vla/real24_s60000_gscont/checkpoint_060000`. Train-set fit only (no
  held-out demos): 0.34 cm / 0.4 deg / gripper 1.00, vs 0.90 / 1.1 / 1.00 for the 10k run and 3.27 / 3.8 / 0.91 hold-pose.

## pi0.5 LoRA on 10 real demos, decomposition data (10 cm entry), 10k steps (2026-12-09, user-requested): done
- Export `local/place_mug_cardbox_real_q38r10_wristhead_{train,val,test}` (the 10-demo skill-SmolVLA data: train demos
  0-7, val 8, test 9). Launcher: `OUT=runs/pi05/skill_real CFG=pi05_skill_real EXP=real10_q38r10_s10000_lora
  STEPS=10000 LORA=1 GPU=0 MEM=0.7 REPO=local/place_mug_cardbox_real_q38r10_wristhead_train EVAL_SPLITS="val=... test=..."
  bash scripts/pi05/run_bare_pi05.sh`. GPU 0 (GPU 1 had another user's job). 3.2 s/step (~9 h); offline eval after.
  Deploy like the 24-demo skill model: server `--entry-relative`, `vla.frame: entry`.
- Finished 09:01 (checkpoint `runs/pi05/skill_real/checkpoints/pi05_skill_real/real10_q38r10_s10000_lora/9999`). Offline
  imitation error, 16-step chunks, stride 1 (pos / rot / gripper acc; not task success):
  val (demo 8) 1.23 cm / 2.4° / 0.90 vs hold pose 1.30 / 1.2 / 0.74; test (demo 9) 1.09 / 1.2 / 0.91 vs 1.34 / 0.9 / 0.78.
  Per skill val: pick_up 1.80 / 3.5 / 0.93, place 0.53 / 1.0 / 0.86; test: pick_up 1.27 / 1.6 / 0.93, place 0.92 / 0.7 / 0.89.
