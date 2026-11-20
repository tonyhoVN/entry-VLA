# scripts/

Runnable entry points, grouped by pipeline stage. Library code lives in `src/entry_vla/`. Run every
script from the repo root, for example `python scripts/phase_split/contact_phase_split.py --help`.

| Folder | Stage | Main entry points |
|---|---|---|
| `setup/` | Environment setup (server, without sudo) | `setup_rlbench_server.sh` (peract2 + entryproc), `setup_entrytrain_server.sh` (Qwen3-VL / SAM 2.1 / entry diffusion), `setup_xvla_server.sh`, `RLBench_env.sh` |
| `data_gen/` | Simulator demo collection | `rlbench_single_generator.py`, `run_rlbench_select_single.sh` (selected tasks: collect + contact split), `run_rlbench_random_tasks.sh`, `vlabench_generator.py`, `dual_rlbench_generate.py`, `classify_rlbench_tasks.py`; soft-gripper single arm `rlbench_soft_single_generate.py`, `run_rlbench_soft_single.sh` |
| `phase_split/` | Transition / manipulation split | `contact_phase_split.py` (RLBench), `contact_phase_split_vlabench.py`, `run_contact_split_all.sh`, `run_vlabench_contact.sh`; alternative splitters `perception_phase_split.py`, `latent_phase_split.py`, `cosmos_phase_split.py`, `detect_transition_rlbench.py`; coarse video-language actions (Stage 1) `video_language_segment.py` (servers: `serve_vlm.sh`); event-based fine split (Stage 2) `event_phase_split.py`; real dual-Franka rosbags `rosbag_real_episode.py` (FK + tactile signals, per-arm videos), no-VLM plan `skill_plan_manual.py`, batch over a bag folder `real_rosbag_batch.sh`; `plot_latent_tsne.py` |
| `entry_model/` | Entry-pose prediction | `build_entry_diffusion_cache.py`, `embed_vlm_features.py`, `train_entry_diffusion.py`, `predict_entry_diffusion.py`, `plot_diffusion_ablation.py`, `ablation_args.py`; regression baseline `build_rlbench_entry_cache.py`, `train_single_entry.py` |
| `visualization/` | Inspection videos and figures | `visualize_detection.py`, `visualize_entry_pose.py`, `episode_rgbd_video.py` |
| `pi05/` | pi0.5 (openpi) manipulation policy | `export_pi05_lerobot.py`, `train_pi05.py`, `eval_pi05_offline.py`, `pi05_policy_server.py`, `run_pi05_rollouts.sh`, `pi05_rlbench.py` (config + transforms) |
| `deploy/` | Deployment: compose library skills from an instruction and execute them | `compose_and_execute.py` (`plan`: Stage 0 task graph; `run-mock`: pipeline check on the mock backend), `plot_task_graph.py` (per-arm state-machine image) |
| `xvla/` | X-VLA manipulation policy | `export_xvla_manip.py`, `finetune_xvla_rlbench.py`, `eval_xvla_offline.py`, `xvla_policy_server.py`, `rollout_xvla_rlbench.py`, `run_xvla_rollout.sh`, `chunk_blend.py` |

Cross-folder imports are explicit `sys.path` entries:
- `xvla/rollout_xvla_rlbench.py` imports from `data_gen/`; `data_gen/rlbench_soft_single_generate.py` reuses `data_gen/rlbench_single_generator.py`.
- `visualization/episode_rgbd_video.py` imports from `phase_split/`.
