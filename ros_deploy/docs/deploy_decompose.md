# Deploy the decomposition method (entry model + MoveIt + skill VLA)

Each skill runs in two phases. The entry-pose model predicts where the gripper should go from the first RGB-D frame,
and MoveIt drives the arm there (free motion). Then the skill SmolVLA does the contact part from that pose.
Skills: S1 = pick up the mug, S2 = place it in the cardbox (left arm).

| What | Where |
|---|---|
| Config | `ros_deploy/config/real_data_training_place_mug_cardbox.yaml` |
| Notebook | `ros_deploy/notebooks/deploy_place_mug_cardbox.ipynb` |
| Entry model (Method 1) | server `runs/entry_diffusion/real_place_mug_cardbox_q38r10_s10000/best.pt` |
| Skill SmolVLA (24 real demos, 20k steps) | server `runs/smolvla/place_mug_cardbox_real24_q38craug_wristhead_contgrip_h16_s20000_seed0/checkpoint_020000` |

## 1. Check the config

These values must match the training data of the real-demo models:

| Key | Value | Why |
|---|---|---|
| `frames.robotwin_rail_xyz` / `robotwin_rail_yaw_deg` | `[0, 0, 0]` / `0` | the real models' world frame is `rail_link` |
| `frames.model_tcp` | `urdf_hand_tcp` | TCP axes as in ROS (z = approach) |
| `frames.model_hand_tcp_m` / `ros_hand_tcp_m` | `0.195` / your robot's value | must not be commented out; check the robot with `ros2 run tf2_ros tf2_echo left_fr3_hand left_fr3_hand_tcp` |
| `entry.mode` | `server` | persistent entry server (step 2) |
| `entry.send_cameras` | `[head]` | temporary: head camera only. This is an input shift (training used all cameras); delete the line to send all cameras |
| `vla.checkpoint_name` | the SmolVLA checkpoint above | |
| `vla.frame` | `entry` | the skill policy works in the entry frame |
| `vla.max_opening_m` | `0.0774` | the training value for the soft finger pads (2 × 0.0387 m) |
| `execution.step_dt_s` | `0.0667` | the demos were recorded at 15 Hz |

## 2. Start the two servers (GPU server `hierlab@10.154.19.84`, tmux `train_VLA_tony`, GPU 1)

```bash
cd ~/ws_tony/entry-VLA
# window 1: entry-pose model (entrytrain env). Wait for "entry model server ready on localhost:6040"
CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/entrytrain/bin/python scripts/entry_model/entry_model_server.py \
  --config configs/entry_model/real_place_mug_cardbox_q38r10.yaml --device cuda:0 --port 6040 \
  --warmup-frame0 runs/ros_deploy_tmp/S2_left_frame0.npz --warmup-object cardbox
# window 2: skill SmolVLA (smolvla env)
~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py \
  --checkpoint runs/smolvla/place_mug_cardbox_real24_q38craug_wristhead_contgrip_h16_s20000_seed0/checkpoint_020000 \
  --device cuda:1 --port 6030
```

Leave `--device cuda:0` for the entry server as it is: inside `CUDA_VISIBLE_DEVICES=1`, GPU 1 is named `cuda:0`.

Entry server start-up notes:
- **Which checkpoint is loaded:** the `predict: ckpt` of the `--config` YAML. A `--ckpt <path>` on the command
  line overrides it, e.g. `--ckpt runs/entry_diffusion/<run>/last.pt`. `best.pt` is the step with the lowest
  validation error; `last.pt` is the final step. The server prints the loaded checkpoint on its
  `entry model loaded` line.
- **The deploy config does not change the server's model.** The server loads the checkpoint once at start-up.
  The deploy config's `entry.ckpt` is sent with every request only as a check: if it differs from the loaded
  one, each prediction fails with `restart the server with that ckpt`. To switch models: stop the server
  (Ctrl-C), restart it with the new `--ckpt`, set the same path in `entry.ckpt`, and restart the notebook kernel.
  All paths are relative to the server's `~/ws_tony/entry-VLA`.
- **Warm-up (optional):** `--warmup-frame0` runs one throw-away prediction at start-up. Without it, the
  first robot call is slower (CUDA start-up, the lazily loaded F2G embedder); the results are the same. Keep it
  when you report latency. If the warm-up fails (e.g. the object is not visible in that frame), the server
  still starts.

## 3. Open the tunnels (robot PC, one terminal each)

```bash
ssh -N -L 6040:localhost:6040 hierlab@10.154.19.84     # entry model
ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84     # SmolVLA
```

Use `hierlab@10.0.0.1` instead when the wired link is up.

## 4. Robot side

1. Start the real-robot bringup: ros2_control, the Cartesian controllers, MoveIt, the cameras and TF.
2. In every terminal you use: `cd ~/Projects/entryVLA; source ros_deploy/env/ros_env.sh`.
3. Optional checks:
   ```bash
   python3 ros_deploy/scripts/check_deploy.py --dry-run     # config only
   python3 ros_deploy/scripts/check_deploy.py --entry       # one entry prediction + planning, no motion
   ```

## 5. Run

Open the notebook with the kernel **ROS 2 Humble (ros_deploy)**. Check that `CONFIG` is the config above, then run
the cells in order. After a config change, restart the kernel.

Outputs go to `runs/ros_deploy/<date_time>/`. The entry JSONs under `entry_predictions/` record the timings:
`server_s` is the time inside the server, and `roundtrip_s` adds the network.

## 6. Shut down

Run `s.close()` in the notebook. Stop both server windows with Ctrl-C so GPU 1 is free, and close the tunnels.
