# Deploy the bare-VLA baseline (one VLA for the whole task)

The baseline has no entry model, no skills and no MoveIt entry motion. One policy runs the whole task from wherever
the arm is: open loop, for a fixed number of queries, with no success check. Two policies can be used; both were
trained on the 24 real demos:

| Policy | Config | Server checkpoint |
|---|---|---|
| SmolVLA | `ros_deploy/config/bare_vla_smolvla_place_mug_cardbox.yaml` | `runs/smolvla/bare_vla/real24_s10000_gscont/checkpoint_010000` |
| pi0.5 LoRA | `ros_deploy/config/bare_vla_pi05_place_mug_cardbox.yaml` | `runs/pi05/bare_vla/checkpoints/pi05_bare_real/real24_s10000_lora/9999` |

Notebook: `ros_deploy/notebooks/deploy_bare_vla.ipynb`. Task file: `ros_deploy/config/bare_vla_task_mug_cardbox.yaml`.

## 1. Check the config

For the real-demo models (the SmolVLA config still has the sim values, so change them):

| Key | Value | Why |
|---|---|---|
| `frames.robotwin_rail_xyz` / `robotwin_rail_yaw_deg` | `[0, 0, 0]` / `0` | the real models' world frame is `rail_link`; yaw 90 puts the target out of the training range |
| `frames.model_tcp` | `urdf_hand_tcp` | |
| `frames.model_hand_tcp_m` / `ros_hand_tcp_m` | `0.195` / your robot's value | must not be commented out |
| `vla.checkpoint_name` | the checkpoint in the table above | |
| `vla.frame` | `world` | bare policies use absolute world poses |
| `vla.max_opening_m` | `0.0774` | the training value for the soft finger pads |
| `execution.step_dt_s` | `0.0667` | the demos were recorded at 15 Hz |

In the task file:
- Set `instruction` to the demos' instruction, `Put mug inside cardbox`.
- Set `arm: left`.
- Set `vla_calls` to a reasonable number (e.g. 30–60 queries of 16 steps each, about 1 s per query), not 1000.

## 2. Start the policy server (GPU server `hierlab@10.154.19.84`, tmux `train_VLA_tony`, GPU 1)

```bash
cd ~/ws_tony/entry-VLA
# SmolVLA
~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py \
  --checkpoint runs/smolvla/bare_vla/real24_s10000_gscont/checkpoint_010000 --device cuda:1 --port 6030
# or pi0.5 (authkey must match vla.authkey in the pi0.5 config)
HF_LEROBOT_HOME=data/smolvla HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
~/ws_tony/openpi/.venv/bin/python scripts/pi05/pi05_policy_server.py \
  --ckpt runs/pi05/bare_vla/checkpoints/pi05_bare_real/real24_s10000_lora/9999 \
  --lora --port 6030 --authkey entry-vla-pi05-bare --action-horizon 16 --cameras wrist,head --image-hw 240 320 \
  --config-name pi05_bare_real --repo-id local/bare_vla_real24_train
```

Run only one of the two: both use port 6030.

## 3. Tunnel (robot PC)

```bash
ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84
```

## 4. Robot side

1. Start the real-robot bringup: ros2_control, the Cartesian controllers, MoveIt, the cameras and TF.
2. `cd ~/Projects/entryVLA; source ros_deploy/env/ros_env.sh`.

## 5. Run

Open the notebook with the kernel **ROS 2 Humble (ros_deploy)**. In the first cell, set:
- `CONFIG` to the SmolVLA or pi0.5 config;
- `TASK_YAML = "ros_deploy/config/bare_vla_task_mug_cardbox.yaml"`.

Then run the cells in order. After a config change, restart the kernel. Outputs go to
`runs/ros_deploy/bare_vla/<date_time>/`.

## 6. Shut down

Run `s.close()` in the notebook, stop the server with Ctrl-C so GPU 1 is free, and close the tunnel.
