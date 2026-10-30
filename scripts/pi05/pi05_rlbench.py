"""openpi pi0.5 adapter for the RLBench manipulation phase (single Franka arm), mirroring the X-VLA setup.

Observation (no joint state):
  images  front -> base_0_rgb, wrist -> left_wrist_0_rgb, overhead -> right_wrist_0_rgb   (3 views, as X-VLA)
  state   (10,) TCP [xyz, rot6d (X-VLA layout R[:, :2] row-major), gripper (1 = closed)], world frame
          (pi0.5 discretises it into the language prompt: discrete_state_input=True, the pi0.5 default)
  prompt  RLBench variation description
Camera subsets (cameras=..., train_pi05.py --cameras): e.g. ("wrist",) or the RoboTwin skill set ("wrist", "head");
slots without a camera get a zero image with image_mask False, so the model ignores them.
Optional wrist depth (--depth, scripts/pi05/pi0_depth.py): the wrist camera's metric depth clipped to
[0.05, 0.5] m and scaled to [0, 1] (wrist_depth_u8), fed as a 4th image "left_wrist_0_depth" whose tokens
attend only to the wrist RGB tokens (and themselves); the action expert reads them.
Optional state history (--state-history N, --history-stride S): the state is the stack of the N measured TCP
states at frames t-(N-1)S, ..., t-S, t (oldest first, current last; (N*10,)), clamped to the episode's first
frame (the entry pose) before the start. Training reads them with LeRobot delta_timestamps on "state"
(install_state_history); the policy server stacks the rollout's per-waypoint TCP history the same way
(stack_state_history). The prompt gets N*10 discretised numbers, so max_token_len is raised.
Actions: absolute TCP chunk, same 10-D layout, 30 steps over 1 s (resampled to 30 Hz by
export_pi05_lerobot.py), i.e. the same targets X-VLA is trained on.

The TrainConfig is built here and registered into openpi's config registry at runtime (openpi checkout
unmodified). Numpy helpers at module level are import-safe without openpi.
"""

import dataclasses
import os

import numpy as np

CAMERAS = ("front", "overhead", "wrist")
SLOTS = {"front": "base_0_rgb", "wrist": "left_wrist_0_rgb", "overhead": "right_wrist_0_rgb",   # camera -> pi0.5 slot
         "head": "base_0_rgb"}    # RoboTwin egocentric head camera (export_pi05_skill_lerobot.py)
FPS = 30
CONFIG_NAME = "pi05_rlbench_manip"
DEPTH_KEY = "left_wrist_0_depth"          # pi0.5 image slot of the wrist depth (model input name)
DEPTH_NEAR, DEPTH_FAR = 0.05, 0.5         # metres; clip range of the wrist depth
PC_NEAR, PC_FAR = 0.07, 0.20              # metres; wrist point-cloud range (pi0_depth.Pi0PointCloud)


def wrist_depth_unit(depth_m, near=DEPTH_NEAR, far=DEPTH_FAR):
    """Metric depth (H, W) -> clip to [near, far] -> [0, 1] float32 (0 = near, 1 = far or beyond)."""
    d = np.clip(np.asarray(depth_m, np.float32), near, far)
    return (d - near) / (far - near)


def wrist_depth_u8(depth_m, near=DEPTH_NEAR, far=DEPTH_FAR):
    """Model image of the wrist depth: [0, 1] -> uint8 0..255 replicated to 3 channels (H, W, 3), the form
    stored in the LeRobot dataset and sent by the policy server (SigLIP takes 3-channel images)."""
    u = np.round(255.0 * wrist_depth_unit(depth_m, near, far)).astype(np.uint8)
    return np.repeat(u[..., None], 3, axis=-1)


# ---------------------------------------------------------------- geometry (numpy only)
def quat_xyzw_to_R(q):
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot6d_xvla(R):
    return np.asarray(R)[:, :2].reshape(6)


def _log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        M = (R + np.eye(3)) / 2.0
        ax = M[:, int(np.argmax(np.diag(M)))]
        return th * ax / np.linalg.norm(ax)
    return th * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))


def _exp(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def slerp(Ra, Rb, w):
    return Ra @ _exp(w * _log(Ra.T @ Rb))


def rot6d_xvla_to_R(v):
    """Inverse of rot6d_xvla (columns 0, 1 of R from [R00, R01, R10, R11, R20, R21]; Gram-Schmidt)."""
    v = np.asarray(v, np.float64)
    a1, a2 = v[0:5:2], v[1:6:2]
    b1 = a1 / max(np.linalg.norm(a1), 1e-8)
    a2 = a2 - b1.dot(a2) * b1
    b2 = a2 / max(np.linalg.norm(a2), 1e-8)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


# ---------------------------------------------------------------- entry-relative frame
# Entry-relative policies (--entry-relative) see state and predict actions in the frame E of the TCP at the
# planner -> VLA handoff (training: the first manipulation frame; rollout: the measured TCP when phase 2 starts):
#   p_E = R_WE^T (p_W - p_WE),   R_E = R_WE^T R_W,   gripper unchanged.
def to_entry_frame(entry10, poses10):
    """(.., 10) world-frame poses [xyz, rot6d, grip] -> same layout in the entry frame."""
    e = np.asarray(entry10, np.float64)
    Re, pe = rot6d_xvla_to_R(e[3:9]), e[:3]
    P = np.asarray(poses10, np.float64).reshape(-1, 10)
    out = np.empty_like(P)
    out[:, :3] = (P[:, :3] - pe) @ Re
    for i, x in enumerate(P):
        out[i, 3:9] = rot6d_xvla(Re.T @ rot6d_xvla_to_R(x[3:9]))
    out[:, 9] = P[:, 9]
    return out.reshape(np.shape(poses10)).astype(np.float32)


def from_entry_frame(entry10, rel10):
    """Inverse of to_entry_frame: entry-frame poses -> world frame."""
    e = np.asarray(entry10, np.float64)
    Re, pe = rot6d_xvla_to_R(e[3:9]), e[:3]
    P = np.asarray(rel10, np.float64).reshape(-1, 10)
    out = np.empty_like(P)
    out[:, :3] = P[:, :3] @ Re.T + pe
    for i, x in enumerate(P):
        out[i, 3:9] = rot6d_xvla(Re @ rot6d_xvla_to_R(x[3:9]))
    out[:, 9] = P[:, 9]
    return out.reshape(np.shape(rel10)).astype(np.float32)


# ---------------------------------------------------------------- state history
def stack_state_history(history10, n, stride=1):
    """(K, 10) TCP states, oldest first, last = current (one per executed 30 Hz waypoint since the handoff,
    starting with the entry pose) -> (n, 10): rows at offsets -(n-1)*stride, ..., -stride, 0 from the last,
    clamped to the first row (the entry pose), as LeRobot clamps delta_timestamps to the episode start."""
    h = np.asarray(history10, np.float32).reshape(-1, 10)
    idx = np.clip(len(h) - 1 - stride * np.arange(n - 1, -1, -1), 0, None)
    return h[idx]


def history_deltas(n, stride=1, fps=FPS):
    """LeRobot delta_timestamps (s) of the state history: oldest first, current (0) last."""
    return [-(n - 1 - i) * stride / fps for i in range(n)]


def install_state_history(n, stride=1):
    """openpi's create_torch_dataset only requests action sequences; wrap it so "state" also comes back as the
    (n, 10) history. Must run in the process that builds the dataset (norm stats + training), before it does."""
    from openpi.training import data_loader as _dl
    orig = getattr(_dl.create_torch_dataset, "_orig", _dl.create_torch_dataset)

    def create_torch_dataset(data_config, action_horizon, model_config):
        from lerobot.common.datasets import lerobot_dataset
        meta = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)
        ds = lerobot_dataset.LeRobotDataset(data_config.repo_id, delta_timestamps={
            "state": history_deltas(n, stride, meta.fps),
            **{k: [t / meta.fps for t in range(action_horizon)] for k in data_config.action_sequence_keys}})
        if data_config.prompt_from_task:
            ds = _dl.TransformedDataset(ds, [_t.PromptFromLeRobotTask(meta.tasks)])
        return ds

    create_torch_dataset._orig = orig
    _dl.create_torch_dataset = create_torch_dataset


# ---------------------------------------------------------------- openpi config
# openpi is imported at module level so the transform classes are picklable for the data-loader workers
# (spawn). HF_LEROBOT_HOME must be set before lerobot is imported: default <repo>/data/pi05, offline.
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ.setdefault("HF_LEROBOT_HOME", os.path.join(_REPO, "data", "pi05"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
try:
    from openpi import transforms as _t
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from openpi.training import config as _cfg
    from openpi.training import optimizer as _opt
    from openpi.training import weight_loaders
    HAVE_OPENPI = True
except ImportError:          # numpy helpers above still usable without openpi
    HAVE_OPENPI = False

if HAVE_OPENPI:
    def _img(x):
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.floating):
            x = (255 * x).astype(np.uint8)
        if x.shape[0] == 3:
            x = np.transpose(x, (1, 2, 0))
        return x

    @dataclasses.dataclass(frozen=True)
    class RLBenchInputs(_t.DataTransformFn):
        model_type: _model.ModelType
        depth: bool = False
        cameras: tuple = CAMERAS

        def __call__(self, data: dict) -> dict:
            imgs = {SLOTS[c]: _img(data[c]) for c in self.cameras}
            blank = np.zeros_like(next(iter(imgs.values())))
            out = {"state": np.asarray(data["state"], np.float32).reshape(-1),     # (N, 10) history -> (N*10,)
                   "image": {slot: imgs.get(slot, blank) for slot in SLOTS.values()},
                   "image_mask": {slot: np.bool_(slot in imgs) for slot in SLOTS.values()}}
            if self.depth:
                out["image"][DEPTH_KEY] = _img(data["wrist_depth"])
                out["image_mask"][DEPTH_KEY] = np.True_
            if "actions" in data:
                out["actions"] = np.asarray(data["actions"], np.float32)
            if "prompt" in data:
                out["prompt"] = data["prompt"]
            return out

    @dataclasses.dataclass(frozen=True)
    class WarmStartWeightLoader(weight_loaders.CheckpointWeightLoader):
        """A checkpoint (pi05_base or a trained run) as the init; LoRA, depth-adapter, point-cloud-encoder and
        DeFM-fusion weights it lacks keep their fresh init; the frozen DeFM ViT comes from defm_npz."""
        defm_npz: str | None = None

        def load(self, params):
            from openpi.shared import download
            loaded = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
            out = weight_loaders._merge_params(loaded, params,
                                               missing_regex=".*lora.*|.*depth_adapter.*|.*pc_encoder.*|.*defm_.*")
            if "defm_vit" in params:
                if not self.defm_npz:
                    raise ValueError("model has a DeFM ViT but no defm_npz was given")
                from defm_jax import load_npz
                w = load_npz(self.defm_npz)
                if set(w) != set(params["defm_vit"]):
                    raise ValueError(f"{self.defm_npz} does not match the model's DeFM ViT")
                out["defm_vit"] = {k: w[k].astype(params["defm_vit"][k].dtype) for k in params["defm_vit"]}
            return out

    @dataclasses.dataclass(frozen=True)
    class OffsetCosineSchedule(_opt.LRScheduleConfig):
        """openpi's warmup-cosine schedule read at (step + offset): continue an earlier run's LR curve from a
        warm start, with a short linear re-warm (fresh Adam state, new adapter)."""
        warmup_steps: int = 1000
        peak_lr: float = 5e-5
        decay_steps: int = 16000
        decay_lr: float = 5e-6
        offset: int = 0
        rewarm_steps: int = 200

        def create(self):
            import optax
            base = optax.warmup_cosine_decay_schedule(init_value=self.peak_lr / (self.warmup_steps + 1),
                                                      peak_value=self.peak_lr, warmup_steps=self.warmup_steps,
                                                      decay_steps=self.decay_steps, end_value=self.decay_lr)
            import jax.numpy as jnp
            return lambda t: base(t + self.offset) * jnp.minimum(1.0, (t + 1) / self.rewarm_steps)

    @dataclasses.dataclass(frozen=True)
    class RLBenchOutputs(_t.DataTransformFn):
        def __call__(self, data: dict) -> dict:
            return {"actions": np.asarray(data["actions"][..., :10])}

    @dataclasses.dataclass(frozen=True)
    class RLBenchDataConfig(_cfg.DataConfigFactory):
        depth: bool = False
        cameras: tuple = CAMERAS

        def create(self, assets_dirs, model_config):
            keys = {**{c: c for c in self.cameras}, "state": "state", "actions": "actions", "prompt": "prompt"}
            if self.depth:
                keys["wrist_depth"] = "wrist_depth"
            repack = _t.Group(inputs=[_t.RepackTransform(keys)])
            data_tf = _t.Group(inputs=[RLBenchInputs(model_type=model_config.model_type, depth=self.depth,
                                                     cameras=tuple(self.cameras))],
                               outputs=[RLBenchOutputs()])
            return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                       data_transforms=data_tf,
                                       model_transforms=_cfg.ModelTransformFactory()(model_config))


def make_train_config(repo_id="local/rlbench_manip_all_train", exp_name="rlbench_manip_all", steps=20000,
                      batch_size=32, peak_lr=5e-5, save_interval=2000, checkpoint_base_dir=None,
                      assets_base_dir=None, action_horizon=30, ema_decay=None, wandb=False, lora=False, depth=False, depth_adapter=False,
                      depth_off=False, init_ckpt=None, lr_offset=0, lr_decay_steps=None, pointcloud=False,
                      cameras=CAMERAS, config_name=CONFIG_NAME, defm=False, defm_npz=None, state_history=1,
                      max_token_len=None):
    if not HAVE_OPENPI:
        raise ImportError("openpi is not importable: run in the openpi venv")
    # LoRA (openpi gemma_2b_lora / gemma_300m_lora): base Gemma weights of the VLM and the action expert are
    # frozen, only the LoRA adapters train; the SigLIP vision encoder and projections are NOT in openpi's
    # freeze filter and stay trainable.
    # depth: same weights (pi05_base), plus the wrist depth image through the shared SigLIP and a prefix
    # attention mask: depth tokens attend to the wrist RGB tokens (pi0_depth.Pi0DepthConfig; no new parameters)
    # depth_adapter: own depth encoder as a zero-gated residual on the wrist RGB tokens (pi0_depth.Pi0DepthAdapter)
    # init_ckpt: warm start from a trained checkpoint dir (<step>/), LR curve continued at step lr_offset
    # pointcloud: wrist point-cloud tokens read only by the actions (pi0_depth.Pi0PointCloud), depth [0.07, 0.2] m
    # cameras: dataset image keys fed to the model (keys of SLOTS, one per slot); the other slots are masked out
    # defm: depth_adapter with the frozen DeFM ViT as the depth encoder (pi0_depth.Pi0DepthDeFM); defm_npz is
    # its weights from defm_jax.py convert (needed to train; serving loads them from the checkpoint)
    # state_history: N stacked TCP states in the prompt (install_state_history / stack_state_history); the
    # prompt grows by ~3.3 tokens per number, so max_token_len defaults to 448 (worst case 422 measured; pi0.5's 200 holds 32 numbers)
    if not cameras or set(cameras) - set(SLOTS) or len({SLOTS[c] for c in cameras}) < len(cameras):
        raise ValueError(f"cameras must be distinct-slot keys of {SLOTS}: {cameras}")
    cls, extra = pi0_config.Pi0Config, {}
    if defm and not depth_adapter:
        raise ValueError("defm needs depth_adapter")
    if pointcloud:
        from pi0_depth import Pi0PointCloudConfig
        cls = Pi0PointCloudConfig
    elif depth_adapter and defm:
        from pi0_depth import Pi0DepthDeFMConfig
        cls, extra = Pi0DepthDeFMConfig, {"depth_off": depth_off}
    elif depth_adapter:
        from pi0_depth import Pi0DepthAdapterConfig
        cls, extra = Pi0DepthAdapterConfig, {"depth_off": depth_off}
    elif depth:
        from pi0_depth import Pi0DepthConfig
        cls = Pi0DepthConfig
    if state_history > 1 and max_token_len is None:
        max_token_len = 448
    if max_token_len:
        extra["max_token_len"] = max_token_len
    model = cls(pi05=True, action_horizon=action_horizon, discrete_state_input=True, **extra,
                **({"paligemma_variant": "gemma_2b_lora", "action_expert_variant": "gemma_300m_lora"} if lora else {}))
    depth = depth or depth_adapter or pointcloud
    base = "gs://openpi-assets/checkpoints/pi05_base/params"
    kw = {}
    if checkpoint_base_dir:
        kw["checkpoint_base_dir"] = checkpoint_base_dir
    if assets_base_dir:
        kw["assets_base_dir"] = assets_base_dir
    return _cfg.TrainConfig(
        name=config_name,
        exp_name=exp_name,
        model=model,
        freeze_filter=model.get_freeze_filter(),      # nnx.Nothing (full fine-tune) unless LoRA
        data=RLBenchDataConfig(repo_id=repo_id, depth=depth, cameras=tuple(cameras), base_config=_cfg.DataConfig(prompt_from_task=True)),
        weight_loader=(WarmStartWeightLoader(os.path.join(os.path.abspath(init_ckpt), "params"), defm_npz=defm_npz)
                       if init_ckpt else
                       WarmStartWeightLoader(base, defm_npz=defm_npz) if (pointcloud or depth_adapter) else
                       weight_loaders.CheckpointWeightLoader(base)),
        lr_schedule=(OffsetCosineSchedule(warmup_steps=min(1000, (lr_decay_steps or steps) // 10), peak_lr=peak_lr,
                                          decay_steps=lr_decay_steps or lr_offset + steps, decay_lr=peak_lr / 10,
                                          offset=lr_offset) if init_ckpt else
                     _opt.CosineDecaySchedule(warmup_steps=min(1000, steps // 10), peak_lr=peak_lr,
                                              decay_steps=steps, decay_lr=peak_lr / 10)),
        optimizer=_opt.AdamW(clip_gradient_norm=1.0),
        ema_decay=ema_decay,
        batch_size=batch_size,
        num_train_steps=steps,
        save_interval=save_interval,
        keep_period=save_interval,
        log_interval=50,
        num_workers=8,
        wandb_enabled=wandb,
        **kw,
    )


def register(config):
    """Make ``config`` resolvable by name for openpi scripts (compute_norm_stats, serve_policy)."""
    from openpi.training import config as _cfg
    _cfg._CONFIGS_DICT[config.name] = config
    return config


def env_defaults(repo_root):
    """Local-only data: LeRobot datasets under <repo>/data/pi05, no hub access."""
    os.environ.setdefault("HF_LEROBOT_HOME", os.path.join(repo_root, "data", "pi05"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
