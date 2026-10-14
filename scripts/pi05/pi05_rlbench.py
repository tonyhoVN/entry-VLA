"""openpi pi0.5 adapter for the RLBench manipulation phase (single Franka arm), mirroring the X-VLA setup.

Observation (no joint state):
  images  front -> base_0_rgb, wrist -> left_wrist_0_rgb, overhead -> right_wrist_0_rgb   (3 views, as X-VLA)
  state   (10,) TCP [xyz, rot6d (X-VLA layout R[:, :2] row-major), gripper (1 = closed)], world frame
          (pi0.5 discretises it into the language prompt: discrete_state_input=True, the pi0.5 default)
  prompt  RLBench variation description
Actions: absolute TCP chunk, same 10-D layout, 30 steps over 1 s (resampled to 30 Hz by
export_pi05_lerobot.py), i.e. the same targets X-VLA is trained on.

The TrainConfig is built here and registered into openpi's config registry at runtime (openpi checkout
unmodified). Numpy helpers at module level are import-safe without openpi.
"""

import dataclasses
import os

import numpy as np

CAMERAS = ("front", "overhead", "wrist")
FPS = 30
CONFIG_NAME = "pi05_rlbench_manip"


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

        def __call__(self, data: dict) -> dict:
            out = {"state": np.asarray(data["state"], np.float32),
                   "image": {"base_0_rgb": _img(data["front"]), "left_wrist_0_rgb": _img(data["wrist"]),
                             "right_wrist_0_rgb": _img(data["overhead"])},
                   "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_}}
            if "actions" in data:
                out["actions"] = np.asarray(data["actions"], np.float32)
            if "prompt" in data:
                out["prompt"] = data["prompt"]
            return out

    @dataclasses.dataclass(frozen=True)
    class RLBenchOutputs(_t.DataTransformFn):
        def __call__(self, data: dict) -> dict:
            return {"actions": np.asarray(data["actions"][..., :10])}

    @dataclasses.dataclass(frozen=True)
    class RLBenchDataConfig(_cfg.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            repack = _t.Group(inputs=[_t.RepackTransform(
                {"front": "front", "overhead": "overhead", "wrist": "wrist", "state": "state",
                 "actions": "actions", "prompt": "prompt"})])
            data_tf = _t.Group(inputs=[RLBenchInputs(model_type=model_config.model_type)], outputs=[RLBenchOutputs()])
            return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                       data_transforms=data_tf,
                                       model_transforms=_cfg.ModelTransformFactory()(model_config))


def make_train_config(repo_id="local/rlbench_manip_all_train", exp_name="rlbench_manip_all", steps=20000,
                      batch_size=32, peak_lr=5e-5, save_interval=2000, checkpoint_base_dir=None,
                      assets_base_dir=None, action_horizon=30, ema_decay=None, wandb=False, lora=False):
    if not HAVE_OPENPI:
        raise ImportError("openpi is not importable: run in the openpi venv")
    # LoRA (openpi gemma_2b_lora / gemma_300m_lora): base Gemma weights of the VLM and the action expert are
    # frozen, only the LoRA adapters train; the SigLIP vision encoder and projections are NOT in openpi's
    # freeze filter and stay trainable.
    model = pi0_config.Pi0Config(pi05=True, action_horizon=action_horizon, discrete_state_input=True,
                                 **({"paligemma_variant": "gemma_2b_lora", "action_expert_variant": "gemma_300m_lora"}
                                    if lora else {}))
    kw = {}
    if checkpoint_base_dir:
        kw["checkpoint_base_dir"] = checkpoint_base_dir
    if assets_base_dir:
        kw["assets_base_dir"] = assets_base_dir
    return _cfg.TrainConfig(
        name=CONFIG_NAME,
        exp_name=exp_name,
        model=model,
        freeze_filter=model.get_freeze_filter(),      # nnx.Nothing (full fine-tune) unless LoRA
        data=RLBenchDataConfig(repo_id=repo_id, base_config=_cfg.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_opt.CosineDecaySchedule(warmup_steps=min(1000, steps // 10), peak_lr=peak_lr,
                                             decay_steps=steps, decay_lr=peak_lr / 10),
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
