# Entry-pose diffusion model

This model predicts where the gripper should be when the planner hands over to the VLA, from the first
camera frame only. The motion planner drives the arm to that pose (phase 1), and the manipulation policy
(X-VLA / pi0.5) takes over from there (phase 2).

| | Path |
|---|---|
| Model | `src/entry_vla/models/entry_diffusion.py` (`EntryDiffusion`, `EntryDiffusionConfig`) |
| Point encoder | `src/entry_vla/models/pointnet2.py` (pure-torch PointNet++) |
| Frozen VLM features | `src/entry_vla/models/vlm_features.py` (Qwen3-VL-4B) |
| Detection + object cloud | `src/entry_vla/data/entry_diffusion_data.py` (`detect_object_frame0`), `src/entry_vla/perception/grounding.py` |
| Cache / features / training / inference | `scripts/entry_model/build_entry_diffusion_cache.py`, `embed_vlm_features.py`, `train_entry_diffusion.py`, `predict_entry_diffusion.py` |
| Tests | `tests/test_entry_diffusion.py` |

## 1. What is predicted

**Label.** The entry pose is the measured TCP pose at the contact split frame: `--pre-frames` (10) frames
before the first gripper/environment contact found by `scripts/phase_split/contact_phase_split.py`.

**Canonical frame.** The pose is expressed relative to the detected object. With object-cloud centroid
$c$ (world frame), the target is

$$
p_C = p_W - c, \qquad R_C = R_W ,
$$

so the frame is translated to the object but keeps the world axes (no object orientation is estimated).

**Pose vector.** The diffusion state is 9-D:

$$
x = \big[\, p_C / s_p,\ \ r_6(R) \,\big], \qquad s_p = 0.2\ \text{m}, \qquad r_6(R) = [R_{:,0},\, R_{:,1}]
$$

- $r_6$ is the continuous 6D rotation: the first two columns of $R$.
- Dividing by $s_p$ (`pos_scale`) puts positions on roughly unit scale.
- Decoding uses Gram–Schmidt on the two halves (`rot6d_to_matrix_robust`). If the two vectors are nearly
  parallel, it falls back to a fixed orthogonal axis, so every sample decodes to a valid rotation.

**Gripper state.** The gripper open/closed state is not predicted. Inference uses the majority entry state
of the training set.

## 2. Inputs (all from frame 0)

1. **Object detection.**
   - Qwen3-VL-4B gets the instruction and returns a 2D box of the target object.
   - SAM 2.1 turns the box into a mask.
   - This runs in the wrist and front cameras.
2. **Object point cloud $P_C$.**
   - The masked depth pixels of wrist + front are back-projected to world points and merged.
   - They go through a voxel-grid filter (5 mm) and nothing else. No clustering or outlier removal, so no
     object geometry is thrown away.
   - $c$ is the centroid of the merged cloud, and $P_C = P_W - c$.
   - The cache stores 2048 points; training samples 1024 of them.
3. **Crop image.** The front-camera RGB inside the detection box, resized to 224×224.
4. **Instruction text.** The bare RLBench variation description, with no chat template (the template
   dominated the features).

The VLM features are frozen and precomputed (`embed_vlm_features.py`):

| Feature | Shape | Definition |
|---|---|---|
| `text_feat` | (D,) | Qwen3-VL last decoder layer, mean over the instruction tokens |
| `crop_feat` | (V, D) | Each crop alone in a one-image prompt, mean of the last layer over its image tokens |

- $D = 2560$.
- Both features are standardised with train-set mean and std, which are stored in the checkpoint and
  reused at inference.

## 3. Network

**Condition encoder** (`ConditionEncoder`):

$$
c = \mathrm{Fuse}\Big(E_{\text{PN++}}(P_C),\ \ \mathrm{AttnPool}\big(W_v\,\mathrm{LN}(\text{crop\_feat})\big),\ \ W_t\,\mathrm{LN}(\text{text\_feat}),\ \ W_c\, c_W\Big)
$$

| Part | Details |
|---|---|
| $E_{\text{PN++}}$ | PointNet++ single-scale grouping: two local set-abstraction layers (farthest-point sampling → ball query → shared MLP → max-pool) and one global layer. Output: a 256-D vector |
| Vision | Projected to 256-D. Camera tokens are attention-pooled with a learned query; invalid crop views are masked out |
| Text | Projected to 256-D |
| Centroid term $W_c c_W$ | Optional (`use_centroid`, on by default). Gives the network the object's absolute position, which matters for reachability because $P_C$ is centred |
| Fuse | 2-layer MLP to a 256-D condition $c$ |
| `null` | A learned 256-D vector: the unconditional condition for classifier-free guidance |

**Noise predictor** $\epsilon_\theta(x_n, n, c)$:
- Linear input (9 → 512).
- 4 FiLM residual blocks. Each block reads $k = c + \mathrm{MLP}(\text{sinusoidal}(n))$; the time embedding
  is added to the condition.
- LayerNorm, then a linear output (512 → 9).
- The output layer is zero-initialised, so training starts from predicting zero noise.

## 4. Diffusion process and cost function

**Forward process** (DDPM, $N = 100$ steps, cosine schedule):

$$
\bar\alpha_n = \frac{f(n)}{f(0)}, \quad f(n) = \cos^2\!\Big(\frac{n/N + s}{1+s}\cdot\frac{\pi}{2}\Big),\ s = 0.008,
\qquad
x_n = \sqrt{\bar\alpha_n}\, x_0 + \sqrt{1-\bar\alpha_n}\,\epsilon,\ \ \epsilon \sim \mathcal N(0, I)
$$

**Training loss.** The standard ε-prediction objective, with a uniformly random step per sample:

$$
\mathcal L(\theta) = \mathbb E_{x_0,\, c,\, n \sim \mathcal U\{1..N\},\, \epsilon}\ \big\lVert \epsilon - \epsilon_\theta(x_n, n, \tilde c) \big\rVert_2^2
$$

- $\tilde c$ is replaced by the `null` embedding with probability 0.1 (`--cond-dropout`). This trains the
  conditional and unconditional model jointly, for classifier-free guidance.
- This is the only loss. There is no pose-regression or collision term.
- Positions and the 6D rotation are weighted equally in $x$-space. The relative weight between them is set
  by $s_p$: 1 unit of position is 0.2 m.

**Rotation target canonicalisation.** A parallel-jaw gripper looks the same after a π rotation about its
z axis, so a target $R$ and $R\,R_z(\pi)$ are equally correct. Training on both would average two modes.
Before training, each target is replaced by whichever of $\{R,\ R R_z(\pi)\}$ is closer to the train
chordal mean $\bar R$:

$$
\bar R = \Pi_{SO(3)}\Big(\textstyle\sum_i R_i\Big)
$$

$\Pi_{SO(3)}$ is the SVD projection onto rotations; $\bar R$ is recomputed once after the first flip.
All rotation errors are reported as symmetric geodesic angles:

$$
d_R(R_a, R_b) = \min\big(\angle(R_a, R_b),\ \angle(R_a, R_b R_z(\pi))\big)
$$

**Optimiser.**
- AdamW, lr 3e-4, weight decay 1e-4, cosine LR decay over `--steps`.
- Gradient-norm clip 1.0, bf16 autocast, batch 64.

**Augmentation.**
- Random 1024-point subset of the stored cloud.
- 2 mm Gaussian jitter on the points.
- Random dropout of crop views (p = 0.3), never dropping all of them.

## 5. Sampling and candidate selection

**Sampling.** Deterministic DDIM with 25 steps from $n = N$ to $1$:

$$
\hat x_0 = \frac{x_n - \sqrt{1-\bar\alpha_n}\,\hat\epsilon}{\sqrt{\bar\alpha_n}}, \qquad
x_{n'} = \sqrt{\bar\alpha_{n'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{n'}}\,\hat\epsilon
$$

- $\hat x_0$ is clamped to ±5 for position and ±1.5 for the 6D part.
- Classifier-free guidance (`--guidance` w; default 1 = off):
  $\hat\epsilon = \epsilon_\theta(x, n, \varnothing) + w\,(\epsilon_\theta(x, n, c) - \epsilon_\theta(x, n, \varnothing))$.

**Candidate selection at deployment.** The process is in
`scripts/entry_model/predict_entry_diffusion.py` and the rollout planner:

1. **Sample.** Draw K = 32 Gaussian noise vectors (`--samples 32`, fixed seed). Each is a 9-D pose:
   position plus 6D rotation.
2. **Denoise.** Run each one through 25 DDIM steps under the same condition (object cloud, crop, text,
   centroid). This gives 32 clean pose samples $\{(p_i, R_i)\}$.
3. **Score.** Score each sample by its total distance to all the others:
   $$\text{score}_i = \sum_j \lVert p_i - p_j \rVert + 0.1\, d_R(R_i, R_j)$$
   - The weight is 0.1 m per radian.
   - $d_R$ is the gripper-symmetric geodesic angle: the smaller of the angles to $R_j$ and to
     $R_j R_z(\pi)$.
4. **Rank.** The sample with the lowest score is the **medoid**, the most central real sample. The top 8
   by score (`--top 8`) are written to `entry_prediction.json`:
   - Coordinates are in the world frame ($p_W = p_C + c$, quaternion xyzw).
   - The file format is `entry_vla.entry_prediction/1`.
5. **Plan.** The motion planner tries the candidates in rank order, at most 5 (`--max-candidates 5` in
   `scripts/xvla/rollout_xvla_rlbench.py`). It uses the first one it can reach.

**Why the samples are not averaged.** The entry distribution can have several modes: approaching a
handle from the left or the right, or the gripper flipped by π about its axis.
- The mean of two valid modes lies between them and is usually invalid, for example inside the object or
  with a meaningless orientation.
- Rotations cannot be averaged component-wise.

The medoid is always one of the generated samples, taken from the densest mode. The lower-ranked
candidates are fallbacks for reachability, usually nearby samples from the same mode, not a better
estimate.

**Training evaluation uses the same rule** (S = 16). `medoid_*` measures exactly what deployment uses,
and `min_over_K_*` shows how much better a perfect choice among the samples could be (§6).

## 6. Metrics and model selection

Evaluated every `--eval-every` steps on the val split (S = 16 samples per episode, fixed seed):

| Metric | Meaning |
|---|---|
| `medoid_pos_m`, `medoid_rot_rad` | Error of the medoid sample, i.e. what deployment uses |
| `sample1_*` | Error of one random sample |
| `min_over_K_*` | Oracle minimum over the K samples (was `best_of_S_*`): shows whether the right mode is in the distribution |
| `sample_spread_m` | Mean distance of samples to their mean |
| `task_mean_*` | Baseline: mean train entry pose of the same group (task; RoboTwin: task/kind/arm), relative to the object centroid |
| `nearest_demo_*` | Baseline "nearest demo entry": the entry of the train demo of the same group whose object centroid is nearest, re-applied relative to the query object |

- **Checkpoint selection:** `best.pt` minimises `medoid_pos_m + 0.1 * medoid_rot_rad` on val.
  - Fixed 2026-11-03: until then `best.pt` was written at evaluations that did NOT improve, so the final
    `report.json` (and §8) were computed on the last non-improving checkpoint, not the best one. Runs made before
    this fix should be re-evaluated before their numbers are cited.
- Metrics live in `src/entry_vla/evaluation/entry_pose_eval.py`; `report.json` has `per_group` and `per_query`.
- **Early stopping:** `--patience K` stops after K evaluations without improvement.
- **Test split:** evaluated once at the end with `best.pt`.
- **Report:** `report.json` (per task as well).
- These are offline agreement with demo entry poses, not task success. Downstream success comes from the
  rollouts (`scripts/xvla/run_xvla_rollout.sh` with `ENTRY_CKPT`).

## 7. How to train

**Environment.** The server env `entrytrain` (torch 2.11 + transformers 5.5.4, Qwen3-VL, SAM 2.1;
`scripts/setup/setup_entrytrain_server.sh`). The Qwen3-VL-4B and SAM 2.1 weights must already be in the
Hugging Face cache; the scripts use `local_files_only`.

**Prerequisite.** Raw RLBench episodes and the contact split:
`scripts/data_gen/run_rlbench_select_single.sh` → `data/entry_process/rlbench_select_single/<task>/.../contact/contact.json`.

```bash
PY=~/miniconda3/envs/entrytrain/bin/python
C=data/entry_train/diffusion_all_voxel
export CUDA_VISIBLE_DEVICES=1

# 1) cache: frame-0 detection (Qwen3-VL + SAM 2.1), wrist+front object cloud (voxel only), front crop, entry label
$PY scripts/entry_model/build_entry_diffusion_cache.py --detector qwen_sam \
    --out-root data/entry_process/rlbench_select_single --raw-root data/raw/rlbench_single \
    --cloud-cams wrist front --crop-cams front --cloud-filter voxel --voxel-m 0.005 \
    --val-seeds 18 19 20 --test-seeds --cache $C          # add --tasks close_microwave for a single task

# 2) frozen Qwen3-VL text + crop features into every cache npz
$PY scripts/entry_model/embed_vlm_features.py --cache $C

# 3) train (val every 1000 steps, early stop after 5 evaluations without improvement)
$PY scripts/entry_model/train_entry_diffusion.py --cache $C --out runs/entry_diffusion_all_voxel \
    --steps 15000 --eval-every 1000 --patience 5

#    check the configuration / cache without training
$PY scripts/entry_model/train_entry_diffusion.py --cache $C --dry-run

# 4) inference on a new episode (frame 0 only) -> ranked world-frame candidates for the planner
$PY scripts/entry_model/predict_entry_diffusion.py --ckpt runs/entry_diffusion_all_voxel/best.pt \
    --episode data/raw/rlbench_single/<task>/variation0/seed<S>/episodes/episode0 --out entry_prediction.json
```

**Splits.**
- They are by seed, so all frames of one episode stay together.
- The multi-task run used seeds 1–17 for train and 18–20 for val, with no test split.
- Defaults are val 15–17 and test 18–20.

**Ablation flags:**
- `--no-vision`, `--no-text`, `--no-centroid`.
- `--cond-dropout`, `--view-dropout`, `--guidance`.
- `--samples`, `--ddim-steps`.
- `scripts/entry_model/plot_diffusion_ablation.py` plots runs against each other.

**Outputs** (`runs/<name>/`):
- `best.pt`: weights, config, args (including the cache path), feature standardisation stats and the
  canonical rotation reference. `predict_entry_diffusion.py` also reads that training cache, for the
  detector settings and the majority entry gripper state, so the cache must stay available at inference.
- `train_log.jsonl`: one line per evaluation.
- `report.json`: val/test metrics, overall and per task.

## 8. Results so far (multi-task, `runs/entry_diffusion_all_voxel`)

**Data:** 15 tasks, 253 train and 43 val episodes. The best checkpoint was at step 9000.

| | Position (m) | Rotation (rad) |
|---|---|---|
| Medoid (val) | 0.115 | 0.45 |
| Task-mean baseline | 0.142 | 0.52 |

- **Good tasks** (medoid ≤ 4 cm): open_box, close_box, open_microwave, push_button, pick_up_cup (position
  only).
- **Poor tasks:** open_drawer, wipe_desk, insert_onto_square_peg, close_fridge.
- **Downstream:** over the 75-seed multi-task rollouts, predicted entries within 5 cm of the demo entry
  were reached in 36 of 73 runs.

## 9. RoboTwin skill-library variant (place_mug_cardbox, fr3-duo-soft)

Prepared and trained 2026-11-03 (results at the end of this section).

**What changes from the RLBench pipeline.**

| | RLBench (§1-§7) | RoboTwin |
|---|---|---|
| Label | TCP 10 frames before the first contact | measured TCP at the skill's entry frame (`skills[i].entry` of the Stage 2 simulator-contact library = first VLA frame), checked against the replayed state within 2 mm |
| Samples | one per episode | one per single-arm skill (pick-up and place of the mug) |
| Entry object | contact object | grasp: the manipulated object; place: the target (cardboard box) |
| Text | instruction | `"<arm> arm: <skill VLA instruction>"`, so the arm is in the condition |
| Cloud | wrist + front, voxel grid | frame 0, head + both wrists, **merged and not filtered** (voxel grid only); a camera whose detection is another object (3D centroid > 5 cm outside the head cloud's box) is dropped |
| Crops | front | head (ego) + the skill arm's wrist; the scene has **no exo camera**, so asking for one raises an error |
| Depth | RLBench depth | the demo HDF5 has none: frame 0 is re-rendered as RGB-D in the simulator (`render_robotwin_frame0_rgbd.py`) |
| Split | by seed | by RoboTwin episode (scene seed): val 14, 16, 18; test 11, 13, 17 (one left-arm episode each; train 4 left / 10 right) |

Two-arm skills (paired entries) are not handled by this reader and are listed as skipped in `index.json`.

**Files.** Reader `src/entry_vla/data/robotwin_entry.py`; scripts `scripts/entry_model/{render_robotwin_frame0_rgbd,
build_robotwin_entry_cache,predict_robotwin_entry}.py`; config `configs/entry_model/robotwin_place_mug_cardbox.yaml`
(sections `render`, `cache`, `embed`, `train`, `predict`; flags override); tests `tests/test_robotwin_entry.py`.

**Evaluation.** On the held-out episodes: medoid position / rotation error (what deployment uses), min-over-K
(K = 16), sample spread (to detect collapse), against the nearest-demo-entry and group-mean baselines, per
group (task/kind/arm). This is offline agreement with demo entries. Task success comes from the deployment runs.

**Server commands** (entry-VLA root, tmux `train_VLA_tony`; after the 20 demos, the s2gt library and `states.npz`
exist for place_mug_cardbox). The training env uses `cuda:1` from the config; the render pins GPU 1 itself.

```bash
cd ~/ws_tony/entry-VLA && mkdir -p logs/entry_model
C=configs/entry_model/robotwin_place_mug_cardbox.yaml
PY=~/miniconda3/envs/entrytrain/bin/python
# 0) check render.task_config / render.data_dir in $C match the collection (config and output folder of the 20 demos)
# 1) frame-0 RGB-D of every episode (robotwin env, one process per episode)
for i in $(seq 0 19); do CUDA_VISIBLE_DEVICES=1 timeout 600 ~/miniconda3/envs/robotwin/bin/python \
    scripts/entry_model/render_robotwin_frame0_rgbd.py --config $C --episode $i 2>&1 | tail -1; done \
    | tee logs/entry_model/render_frame0_place_mug_cardbox.log      # hdf5_frame0_rgb_mad should be a few levels
# 2) cache: list skills / entry frames / split first, then detect + build
$PY scripts/entry_model/build_robotwin_entry_cache.py --config $C --dry-run
$PY scripts/entry_model/build_robotwin_entry_cache.py --config $C 2>&1 | tee logs/entry_model/cache_place_mug_cardbox.log
# 3) frozen Qwen3-VL features, 4) training (val selection, test once at the end -> report.json)
$PY scripts/entry_model/embed_vlm_features.py --config $C
$PY scripts/entry_model/train_entry_diffusion.py --config $C --dry-run
$PY scripts/entry_model/train_entry_diffusion.py --config $C 2>&1 | tee logs/entry_model/train_place_mug_cardbox.log
# 5) one held-out prediction (skill fields from that episode's library)
$PY scripts/entry_model/predict_robotwin_entry.py --config $C \
    --frame0 data/entry_process/fr3duo_soft/robotwin_frame0_rgbd/place_mug_cardbox/episode_0000017/frame0_rgbd.npz \
    --arm right --skill pick_up --instruction "<S1 vla_instruction>" --object "<S1 object>" --out runs/entry_pred/mug_ep17_S1.json
# Labels from the observation-only library instead: add to steps 2-4
#   --libraries data/entry_process/fr3duo_soft/skill_library_wrist --cache data/entry_train/robotwin_place_mug_cardbox_wrist
#   (and --out runs/entry_diffusion/robotwin_place_mug_cardbox_wrist for training)
```

**Results (2026-11-03).** Offline agreement with the demo entry pose, not task success. Labels from the
simulator-contact library; 28 train / 6 val / 6 test samples (14 / 3 / 3 episodes; one left-arm episode per held-out
set). K = 16 samples per query; position error in m, rotation error = gripper-symmetric geodesic in rad. Checkpoint
chosen on val (step 750); test evaluated once.

| Split | Medoid | Min-over-K | Nearest demo | Mean entry |
|---|---|---|---|---|
| Val | 0.077 m / 0.47 rad | 0.059 / 0.40 | 0.097 / 0.68 | 0.068 / 0.56 |
| Test | 0.050 m / 0.44 rad | 0.040 / 0.25 | 0.075 / 0.55 | 0.059 / 0.52 |

With 6 samples per split (1-2 per kind and arm) the differences are within noise. The model's medoid beats the
nearest demo on both splits and on rotation everywhere, but not the mean entry's position on val. Sample spread
falls from 4.7 cm early in training to under 1 cm by step 1500 (mode collapse risk); the chosen checkpoint has
2.6-3.2 cm. At frame 0 the wrist cameras usually mistake the box for the mug: the cross-view check drops the
opposite wrist in all 20 pick-up samples and the skill wrist in 8 of them; no place sample loses a camera.

**Detector comparison: Qwen3-VL-4B (local) vs Qwen3.8-27B (vLLM server) (2026-11-04).** Only the box detector
changes. SAM 2.1 masks, the cross-view check, the split, the seed, the frozen Qwen3-VL-4B crop/text features and the
training config are the same. Qwen3.8 answers in the same `bbox_2d` 0-1000 format (checked on frame-0 images). GPU 0
runs SAM, the features, training and the 4B detector; Qwen3.8 runs on GPU 1 and is called over HTTP. Latency is one
detector call per camera image, 120 calls (40 samples x 3 cameras), including the HTTP round trip for Qwen3.8.

| | Qwen3-VL-4B | Qwen3.8-27B |
|---|---|---|
| Detector call, median / p90 / max | 2.03 / 2.76 / 3.23 s | 1.81 / 1.92 / 1.99 s |
| Cameras not detected; samples lost | 0; 0 | 0; 0 |
| Mug: skill / opposite wrist rejected (of 20) | 8 / 20 | 11 / 20 |
| Box: skill / opposite wrist rejected (of 20) | 0 / 0 | 4 / 1 |
| Mug / box cloud, largest side (median) | 0.113 / 0.305 m | 0.113 / 0.305 m |
| Val: medoid, min-over-K | 0.077 m / 0.47 rad, 0.059 / 0.40 | 0.075 / 0.47, 0.059 / 0.42 |
| Val: nearest demo, mean entry | 0.097 / 0.68, 0.068 / 0.56 | 0.078 / 0.50, 0.069 / 0.56 |
| Test: medoid, min-over-K | 0.050 / 0.44, 0.040 / 0.25 | 0.053 / 0.44, 0.041 / 0.25 |
| Test: nearest demo, mean entry | 0.075 / 0.55, 0.059 / 0.52 | 0.053 / 0.56, 0.059 / 0.52 |
| Sample spread at best step (val / test) | 0.026 / 0.032 m | 0.024 / 0.033 m |
| Best step (early stop) | 750 (2750) | 750 (2750) |

The two detectors give the same model accuracy within noise (6 samples per split). The head camera dominates every
cloud, and both detectors find the right object there, so the clouds and centroids barely differ. Qwen3.8 has more
wrong wrist detections (the check rejects them), including 5 box views, where 4B had none. The nearest-demo baseline
moves because it matches demos by the detected object centroid. Qwen3.8 is slightly faster per call and less
variable, but it needs the 27B server. A rerun of the 4B detection reproduced its training cache exactly.

**Shape feature comparison: PointNet++ vs the pretrained F2G-Pose embedding (2026-11-04).** F2G-Pose (Zhang et al.,
arXiv 2610.31623) predicts an object's pose, size and completed shape from one RGB-D view. It lifts frozen RADIO
v2.5-L image features onto the partial cloud and pools them into a 1024-d global feature, which feeds its heads. We
take that feature, frozen, before every head, in the hope that it encodes the unseen part of the object. F2G sees one
view, the head camera, with the cached detection box and its SAM mask. The PointNet++ variant sees the merged
three-camera cloud. Everything else is identical (cache, split, VLM features, training settings). Three seeds each;
mean ± std over seeds; K = 16; position m / rotation rad.

| Shape condition | Val medoid | Val min-over-K | Test medoid | Test min-over-K | Spread at best (val / test) |
|---|---|---|---|---|---|
| PointNet++ (merged cloud) | 0.076 ± 0.002 / 0.40 ± 0.06 | 0.064 / 0.26 | 0.054 ± 0.006 / 0.44 ± 0.05 | 0.044 / 0.27 | 0.021 / 0.026 m |
| F2G-Pose feature (head view) | 0.074 ± 0.002 / 0.41 ± 0.02 | 0.064 / 0.28 | 0.057 ± 0.004 / 0.49 ± 0.05 | 0.052 / 0.31 | 0.018 / 0.018 m |
| Both, concatenated | 0.079 ± 0.002 / 0.37 ± 0.04 | 0.064 / 0.28 | 0.055 ± 0.002 / 0.46 ± 0.02 | 0.048 / 0.28 | 0.019 / 0.023 m |
| Nearest demo / mean entry | 0.097 / 0.68, 0.068 / 0.56 | | 0.075 / 0.55, 0.059 / 0.52 | | |

The F2G feature does not improve the entry pose: the differences are within the seed spread, and test rotation is
slightly worse. F2G does recognise the objects: its predicted mug sizes are 0.07-0.12 m wide and 0.11-0.16 m tall.
It overestimates the box's long side (0.37-0.44 m vs about 0.30 m). The likely reason for no gain: the error is
dominated by the place entry (val place 10-13 cm for every variant), and with 28 training samples the model cannot
learn much from a richer shape code when the mug and box shapes barely change between episodes. Samples collapse
somewhat sooner with F2G (the seed-0 checkpoint was selected at step 3000, val spread 0.9 cm).

**Object-pose frame from F2G-Pose (2026-11-05).** Here F2G-Pose supplies a frame, not a feature. Its pose estimate of
the entry object in the head camera at frame 0 gives `T_WO = T_WC · T_CO`. The object cloud and the entry target, both
position and orientation, are expressed relative to that pose: `p_O = R_WOᵀ (p_W − t_WO)`, `R_OE = R_WOᵀ R_WE`. A
prediction goes back to the world with the same `T_WO` (`scripts/entry_model/build_object_frame_cache.py`,
`src/entry_vla/data/object_frame.py`). The model sees only the instruction text, which names the arm, skill and
object, and PointNet++ on the object-frame cloud: no image crops and no world centroid. The control uses the same
inputs in the centroid frame (`p_C = p_W − centroid`, world axes). Because the targets are computed with the same
estimated `T_WO`, the object-frame errors equal world errors. The F2G frame is self-consistent: the object up axis
matches world up in 40/40 samples, and `t_WO` lies 1.8 cm (median) from the cloud centroid. The mug yaw varies between
episodes, the box yaw barely does. Three seeds each; mean ± std; K = 16; position m / rotation rad.

| Frame (inputs: text + PointNet++ cloud) | Val medoid | Val min-over-K | Test medoid | Test min-over-K |
|---|---|---|---|---|
| Centroid frame (control) | 0.076 ± 0.003 / 0.44 ± 0.05 | 0.066 / 0.30 | 0.053 ± 0.005 / 0.51 ± 0.01 | 0.047 / 0.39 |
| F2G object frame | 0.072 ± 0.002 / 0.91 ± 0.10 | 0.065 / 0.72 | 0.058 ± 0.002 / 0.63 ± 0.05 | 0.050 / 0.46 |
| Mean entry, centroid / object frame | 0.068 / 0.56, 0.061 / 1.19 | | 0.059 / 0.52, 0.051 / 0.59 | |
| Reference: full stage 4 model (crops + centroid) | 0.076 / 0.40 | | 0.054 / 0.44 | |

The object frame makes the rotation clearly worse (val 0.91 vs 0.44 rad), and position is unchanged within noise. The
demos explain why, before any training. Around the per-group mean, the train grasp rotations spread 0.46 rad in world
axes but 0.87 rad relative to the F2G mug pose (left arm 0.36 vs 1.02 rad). The mean-entry baseline shows the same
effect (val rotation 0.56 → 1.19 rad). The demonstrated grasps keep a roughly fixed world orientation, while F2G's
mug yaw (handle direction, or noise in its estimate) changes per episode, so tying the gripper rotation to that yaw
adds variation the model has to undo. The box frame changes almost nothing, because the box yaw is nearly constant.
Dropping the crops and centroid costs little: the centroid-frame control is close to the full model.

**F2G encoder on object-frame points as the shape feature (2026-11-05).** Same object frame, targets and text as
above, but PointNet++ is replaced by the frozen F2G encoder, run again on the head-view points expressed in the object
frame of its own pose estimate (`p_O = R_COᵀ (p_cam − t_CO)`; same points and pixels, so the RADIO features are
unchanged; `embed_f2g_features.py --frame object`). F2G was trained on camera-frame input only, so this input is
outside its training distribution. The resulting feature differs from the camera-frame one (cosine 0.29 / 0.43 / 0.61,
min / median / max over the 40 samples). Control: the usual camera-frame F2G feature in the same object-frame model.
An identity transform reproduces the camera-frame feature exactly (checked on one sample). Three seeds each.

| Object-frame model, shape input | Val medoid | Val min-over-K | Test medoid | Test min-over-K |
|---|---|---|---|---|
| PointNet++ on the object-frame merged cloud | 0.072 ± 0.002 / 0.91 ± 0.10 | 0.065 / 0.72 | 0.058 ± 0.002 / 0.63 ± 0.05 | 0.050 / 0.46 |
| F2G encoder, object-frame input | 0.077 ± 0.003 / 0.85 ± 0.06 | 0.063 / 0.69 | 0.050 ± 0.003 / 0.64 ± 0.10 | 0.038 / 0.41 |
| F2G encoder, camera-frame input | 0.071 ± 0.004 / 0.80 ± 0.02 | 0.062 / 0.72 | 0.055 ± 0.003 / 0.52 ± 0.11 | 0.042 / 0.29 |
| Centroid frame, text + PointNet++ (control above) | 0.076 ± 0.003 / 0.44 ± 0.05 | 0.066 / 0.30 | 0.053 ± 0.005 / 0.51 ± 0.01 | 0.047 / 0.39 |

The shape encoder does not fix the object-frame rotation problem: every object-frame variant stays at 0.80-0.91 rad on
val, against 0.44 rad in the centroid frame. The rotation error comes from the frame (the targets), not from the shape
code. Feeding F2G object-frame points gives the best test position (5.0 cm) but the worst val position (7.7 cm), so we
read it as noise (6 test samples, 6 val samples). Training is faster with a precomputed feature (15-38 s per run).

**Retrained on the recollected demos (2026-11-05).** The 20 place_mug_cardbox demos were recollected on 2026-11-04
(seeds 0-9, 11-19, 21; the skill library was rebuilt from them). Frame 0 was re-rendered (RGB matches the recorded
frame to 0.5-1.2 grey levels mean absolute difference). Same split indices as the SmolVLA export of these demos
(val 14/16/18, test 11/13/17); the arms changed, so val now has 2 left-arm episodes and test 1. Two methods, three seeds
each, identical settings to the runs above:
- Method 1 (the stage 4 model): position relative to the object-cloud centroid, rotation in world axes; inputs:
  instruction text, PointNet++ on the merged cloud, head image crop, world centroid.
- Method 2: pose (position and rotation) relative to the F2G-estimated object pose; inputs: instruction text,
  PointNet++ on the object-frame cloud.

| Recollected demos | Val medoid | Val min-over-K | Test medoid | Test min-over-K |
|---|---|---|---|---|
| Method 1 | 0.078 ± 0.002 / 0.44 ± 0.05 | 0.073 / 0.37 | 0.062 ± 0.003 / 0.52 ± 0.05 | 0.051 / 0.40 |
| Method 2 | 0.078 ± 0.002 / 0.79 ± 0.01 | 0.063 / 0.71 | 0.056 ± 0.001 / 0.82 ± 0.06 | 0.045 / 0.68 |
| Nearest demo, centroid frame | 0.063 / 0.73 | | 0.080 / 0.35 | |
| Mean entry, centroid frame | 0.067 / 0.64 | | 0.069 / 0.34 | |

The ordering is the same as on the earlier demos: equal position, and the object frame roughly doubles the rotation
error. Neither method beats the simple baselines here: the nearest demo is closer in position on val (6.3 cm vs
7.8 cm), and the mean entry is closer in rotation on test (0.34 vs 0.52 rad). With 6 samples per split we read this as
no measurable learned gain over the baselines on these demos. The numbers are not comparable one-to-one with the
earlier table (different scenes in each split). Detection: at frame 0 the wrist cameras of the new demos do not see
the box (both wrists return the same object about 0.1-0.3 m away from the head's box cloud); the cross-view check
rejects those views in 30 of 40 samples, so most box clouds are head-only. The head detection was present in all 40.

**Correcting F2G's box rotation (2026-11-05).** F2G's box estimate has the right up axis but swaps the box's long and
short sides (it puts the 0.39 m side left-right in the head image; the box cloud's long side, 0.31 m, runs
front-back). `object_frame.refine_yaw_with_cloud` keeps F2G's up axis and re-fits the rotation about it: the merged
cloud (stray points dropped by a nearest-neighbour test) is projected on the plane normal to up, its exact
minimum-area rectangle is found, and F2G's longer horizontal axis is aligned with the rectangle's long side. Size and
centre come from the same fit. The sign follows F2G's axis; when F2G is about 90 deg off, it follows F2G's other
horizontal axis, so the choice is the same in every episode. It is applied only to place targets (the box): F2G's
mug yaw follows the handle, which a rectangle cannot recover. On the earlier demos all 20 box frames turn by −84 to
−94 deg, to 0.28-0.36 × 0.10-0.17 × 0.21-0.26 m boxes; mugs are unchanged. Cache
`data/entry_train/robotwin_place_mug_cardbox_s2gt_objf_ref` (`build_object_frame_cache.py --refine-yaw`); predict
applies the same correction. Not yet retrained with it.

