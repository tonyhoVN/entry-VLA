"""pi0.5 with a wrist depth image paired to the wrist RGB image (openpi checkout unmodified).

Stock pi0.5 embeds each camera image with SigLIP and puts all image + language tokens in one prefix with full
bidirectional attention. Pi0Depth adds a 4th image, the wrist depth (pi05_rlbench.wrist_depth_u8: clip
[0.05, 0.5] m -> [0, 1] -> 3-channel uint8), embedded by the same SigLIP, and changes only the prefix
attention mask:

    query \\ key       front/overhead/lang   wrist RGB   wrist depth
    front/overhead/lang        yes              yes          no
    wrist RGB                  yes              yes          no
    wrist depth                no               yes          yes
    action tokens              yes              yes          yes      (suffix unchanged: sees all prefix)

So depth tokens attend only to the wrist RGB tokens (and each other): they are contextualised by the wrist
view, and the action expert reads them. No other prefix token reads depth, so the pretrained image/language
prefix is computed exactly as without depth (a reverse wrist -> depth edge would leak depth into every
token through later layers). No parameters are
added: pi05_base (or LoRA) weights load as for Pi0. The depth image is resized like the RGB views but gets
no training augmentation (openpi's ColorJitter applies to every key containing "wrist").
"""

import dataclasses

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models.pi0 import Pi0, make_attn_mask
from openpi.shared import array_typing as at

from pi05_rlbench import DEPTH_KEY

WRIST_KEY = "left_wrist_0_rgb"
SEG_OTHER, SEG_WRIST, SEG_DEPTH, SEG_PC = 0, 1, 2, 3


def depth_prefix_mask(base, seg):
    """base (b, P, P) bool prefix attention [query, key]; seg (P,) segment id per prefix token."""
    q, k = seg[:, None], seg[None, :]
    allow = jnp.where(q == SEG_DEPTH, (k == SEG_WRIST) | (k == SEG_DEPTH), k != SEG_DEPTH)
    return jnp.logical_and(base, allow[None])


def pc_prefix_mask(base, seg):
    """Point-cloud tokens attend only to each other; no other prefix token reads them (actions read all)."""
    q, k = seg[:, None], seg[None, :]
    allow = jnp.where(q == SEG_PC, k == SEG_PC, k != SEG_PC)
    return jnp.logical_and(base, allow[None])


@dataclasses.dataclass(frozen=True)
class Pi0DepthConfig(pi0_config.Pi0Config):
    def create(self, rng: at.KeyArrayLike) -> "Pi0Depth":
        return Pi0Depth(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size: int = 1):
        obs, act = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            obs = dataclasses.replace(obs, images={**obs.images, DEPTH_KEY: obs.images["base_0_rgb"]},
                                      image_masks={**obs.image_masks, DEPTH_KEY: obs.image_masks["base_0_rgb"]})
        return obs, act


class Pi0Depth(Pi0):
    _prefix_mask = staticmethod(depth_prefix_mask)

    def _preprocess(self, rng, obs, train):
        rgb = _model.preprocess_observation(rng, obs, train=train, image_keys=_model.IMAGE_KEYS)
        dep = _model.preprocess_observation(None, obs, train=False, image_keys=(DEPTH_KEY,))   # resize only
        return dataclasses.replace(rgb, images={**rgb.images, DEPTH_KEY: dep.images[DEPTH_KEY]},
                                   image_masks={**rgb.image_masks, DEPTH_KEY: dep.image_masks[DEPTH_KEY]})

    def _embed_prefix_seg(self, obs, rng=None, train=False):
        """Pi0.embed_prefix + the segment id of every prefix token (follows the dict order JAX gives)."""
        tokens, input_mask, ar_mask, seg = [], [], [], []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]
            sid = SEG_DEPTH if name == DEPTH_KEY else SEG_WRIST if name == WRIST_KEY else SEG_OTHER
            seg += [sid] * image_tokens.shape[1]
        if obs.tokenized_prompt is not None:
            lang = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(lang)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * lang.shape[1]
            seg += [SEG_OTHER] * lang.shape[1]
        return (jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask),
                jnp.array(seg, jnp.int32))

    def embed_prefix(self, obs):
        return self._embed_prefix_seg(obs)[:3]

    def compute_loss(self, rng, observation, actions, *, train=False):
        preprocess_rng, noise_rng, time_rng, prefix_rng = jax.random.split(rng, 4)
        observation = self._preprocess(preprocess_rng, observation, train)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        x_t = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar_mask, seg = self._embed_prefix_seg(observation, prefix_rng, train)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        P = prefix_tokens.shape[1]
        attn_mask = attn_mask.at[:, :P, :P].set(self._prefix_mask(attn_mask[:, :P, :P], seg))
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond])
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        observation = self._preprocess(None, observation, False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        prefix_tokens, prefix_mask, prefix_ar_mask, seg = self._embed_prefix_seg(observation)
        prefix_attn_mask = self._prefix_mask(make_attn_mask(prefix_mask, prefix_ar_mask), seg)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size))
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            pre = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])   # actions see all prefix
            full_attn_mask = jnp.concatenate([pre, suffix_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond])
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            return carry[1] >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0


# ---------------------------------------------------------------- depth adapter variant
"""Pi0DepthAdapter: the wrist depth enters through its own small encoder, not SigLIP, as a zero-gated residual
on the wrist RGB patch tokens (no extra tokens, stock attention):

    depth (uint8 image, [0.05, 0.5] m) -> point map in the wrist camera frame [X, Y, Z, valid] (224 x 224 x 4,
    pinhole back-projection with the fixed RLBench wrist intrinsics) -> conv patchify 14 x 14 (= SigLIP's 16 x 16
    patch grid) -> 2 x conv 3 x 3 -> linear to the Gemma width -> * gate (per channel, init 0)
    wrist RGB token[i] += that feature[i]

With gate = 0 the model is exactly the RGB policy, so it can be warm-started from an RGB checkpoint and only
uses depth as far as the gate opens. Training: whole-sample depth dropout (p 0.25) and 2 mm Z noise. The
adapter is outside openpi's LoRA freeze filter (fully trainable); its weights are stored / LR_MULT so Adam moves
them LR_MULT times faster than the LoRA weights (same optimizer). ~1.6M parameters.
"""
DEPTH_ADAPTER_P_DROP = 0.25
DEPTH_ADAPTER_Z_NOISE_M = 0.002
LR_MULT = 4.0
WRIST_F_PX, WRIST_C_PX, WRIST_RES = 221.702, 128.0, 256      # RLBench wrist camera (|fx| = |fy|) at 256 x 256


def wrist_point_map(depth_img, near=None, far=None, z_noise=None):
    """depth_img (b, H, W, 3) in [-1, 1] (the uint8 depth image after openpi's normalisation) -> (b, H, W, 4)
    [X / far, Y / far, (Z - mid) / half, valid * 2 - 1] in the wrist camera frame."""
    from pi05_rlbench import DEPTH_FAR, DEPTH_NEAR
    near = DEPTH_NEAR if near is None else near
    far = DEPTH_FAR if far is None else far
    u = (depth_img[..., 0].astype(jnp.float32) + 1.0) / 2.0
    valid = (u > 0.5 / 255) & (u < 1 - 0.5 / 255)                  # not clipped at either end
    Z = near + u * (far - near)
    if z_noise is not None:
        Z = Z + z_noise
    H, W = u.shape[1:]
    s = WRIST_RES / W                                               # 224 px grid -> 256 px intrinsics
    xs = (jnp.arange(W) + 0.5) * s - 0.5
    ys = (jnp.arange(H) + 0.5) * (WRIST_RES / H) - 0.5
    X = (xs[None, None, :] - WRIST_C_PX) / WRIST_F_PX * Z
    Y = (ys[None, :, None] - WRIST_C_PX) / WRIST_F_PX * Z
    mid, half = (near + far) / 2, (far - near) / 2
    return jnp.stack([X / far, Y / far, (Z - mid) / half, valid.astype(jnp.float32) * 2 - 1], -1)


class DepthAdapter(nnx.Module):
    def __init__(self, width, rngs: nnx.Rngs, c1=128, c2=256):
        def he(shape, fan_in):
            return nnx.Param(jax.random.normal(rngs.params(), shape) * (2.0 / fan_in) ** 0.5 / LR_MULT)
        self.w1, self.b1 = he((14, 14, 4, c1), 14 * 14 * 4), nnx.Param(jnp.zeros(c1))
        self.w2, self.b2 = he((3, 3, c1, c2), 9 * c1), nnx.Param(jnp.zeros(c2))
        self.w3, self.b3 = he((3, 3, c2, c2), 9 * c2), nnx.Param(jnp.zeros(c2))
        self.wp, self.bp = he((c2, width), c2), nnx.Param(jnp.zeros(width))
        self.gate = nnx.Param(jnp.zeros(width))

    @staticmethod
    def _conv(x, w, b, stride, pad):
        # float32 compute (openpi serves bf16 weights; training keeps them float32)
        y = jax.lax.conv_general_dilated(x, LR_MULT * w.value.astype(jnp.float32), (stride, stride), pad,
                                         dimension_numbers=("NHWC", "HWIO", "NHWC"))
        return y + LR_MULT * b.value.astype(jnp.float32)

    def __call__(self, pm):
        x = jax.nn.gelu(self._conv(pm, self.w1, self.b1, 14, "VALID"))          # (b, 16, 16, c1)
        x = jax.nn.gelu(self._conv(x, self.w2, self.b2, 1, "SAME"))
        x = jax.nn.gelu(self._conv(x, self.w3, self.b3, 1, "SAME"))
        x = x.reshape(x.shape[0], -1, x.shape[-1])                              # row-major, as SigLIP patches
        x = x @ (LR_MULT * self.wp.value.astype(jnp.float32)) + LR_MULT * self.bp.value.astype(jnp.float32)
        return x * (LR_MULT * self.gate.value.astype(jnp.float32))


@dataclasses.dataclass(frozen=True)
class Pi0DepthAdapterConfig(Pi0DepthConfig):
    depth_off: bool = False          # ablation: ignore the depth image (adapter output not added)

    def create(self, rng: at.KeyArrayLike) -> "Pi0DepthAdapter":
        return Pi0DepthAdapter(self, rngs=nnx.Rngs(rng))


class Pi0DepthAdapter(Pi0Depth):
    def __init__(self, config, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        from openpi.models import gemma as _gemma
        self.depth_adapter = DepthAdapter(_gemma.get_config(config.paligemma_variant).width, rngs)
        self.depth_off = config.depth_off

    def _depth_feature(self, d, z_noise):
        """wrist depth image (b, 224, 224, 3) in [-1, 1] -> gated residual (b, 256, width) on the wrist tokens."""
        return self.depth_adapter(wrist_point_map(d, z_noise=z_noise))

    def _embed_prefix_seg(self, obs, rng=None, train=False):
        tokens, input_mask, ar_mask = [], [], []
        for name in obs.images:
            if name == DEPTH_KEY:
                continue
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            if name == WRIST_KEY and not self.depth_off:
                d = obs.images[DEPTH_KEY]
                z_noise = keep = None
                if train and rng is not None:
                    r1, r2 = jax.random.split(rng)
                    z_noise = DEPTH_ADAPTER_Z_NOISE_M * jax.random.normal(r1, d.shape[:3])
                    keep = jax.random.bernoulli(r2, 1 - DEPTH_ADAPTER_P_DROP, (d.shape[0], 1, 1))
                feat = self._depth_feature(d, z_noise)
                if keep is not None:
                    feat = feat * keep
                image_tokens = image_tokens + feat.astype(image_tokens.dtype)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]
        if obs.tokenized_prompt is not None:
            lang = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(lang)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * lang.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        return (tokens, jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask),
                jnp.full((tokens.shape[1],), SEG_OTHER, jnp.int32))     # no depth tokens: stock attention


# ---------------------------------------------------------------- DeFM depth tokens
"""Pi0DepthDeFM: as Pi0DepthAdapter (zero-gated residual on the wrist RGB tokens, depth dropout 0.25, 2 mm Z noise,
warm start from an RGB checkpoint), but the depth is encoded by the pretrained depth foundation model DeFM
(defm_jax.DefmViT, ViT-S/14, frozen) instead of a conv encoder trained from scratch:

    depth (uint8 image, [0.05, 0.5] m) -> metric Z -> DeFM 3-channel input -> frozen DeFM ViT -> 16 x 16 x 384
    patch tokens (same grid as SigLIP's) -> trainable MLP 384 -> 1024 -> Gemma width -> * gate (init 0)
    wrist RGB token[i] += that feature[i]

DeFM runs in float32 with no gradient (stop_gradient; its weights are DefmWeight variables, outside openpi's
trainable set). The MLP + gate (~2.5M parameters) train with the same LR_MULT reparametrisation as DepthAdapter.
"""


class DefmFusion(nnx.Module):
    def __init__(self, c_in, width, rngs: nnx.Rngs, hidden=1024):
        def he(shape, fan_in):
            return nnx.Param(jax.random.normal(rngs.params(), shape) * (2.0 / fan_in) ** 0.5 / LR_MULT)
        self.w1, self.b1 = he((c_in, hidden), c_in), nnx.Param(jnp.zeros(hidden))
        self.wp, self.bp = he((hidden, width), hidden), nnx.Param(jnp.zeros(width))
        self.gate = nnx.Param(jnp.zeros(width))

    def __call__(self, tok):
        f32 = lambda v: LR_MULT * v.value.astype(jnp.float32)     # noqa: E731
        x = jax.nn.gelu(tok @ f32(self.w1) + f32(self.b1))
        return (x @ f32(self.wp) + f32(self.bp)) * f32(self.gate)


@dataclasses.dataclass(frozen=True)
class Pi0DepthDeFMConfig(Pi0DepthAdapterConfig):
    defm_model: str = "defm_vit_s14"

    def create(self, rng: at.KeyArrayLike) -> "Pi0DepthDeFM":
        return Pi0DepthDeFM(self, rngs=nnx.Rngs(rng))


class Pi0DepthDeFM(Pi0DepthAdapter):
    def __init__(self, config, rngs: nnx.Rngs):
        Pi0Depth.__init__(self, config, rngs)
        from openpi.models import gemma as _gemma
        from defm_jax import ARCH, DefmViT
        self.defm_vit = DefmViT(rngs, config.defm_model)
        self.defm_fusion = DefmFusion(ARCH[config.defm_model]["dim"], _gemma.get_config(config.paligemma_variant).width,
                                      rngs)
        self.depth_off = config.depth_off

    def _depth_feature(self, d, z_noise):
        from defm_jax import defm_input
        from pi05_rlbench import DEPTH_FAR, DEPTH_NEAR
        tok = jax.lax.stop_gradient(self.defm_vit(defm_input(d, DEPTH_NEAR, DEPTH_FAR, z_noise)))
        return self.defm_fusion(tok)


# ---------------------------------------------------------------- wrist point-cloud tokens
"""Pi0PointCloud: the wrist depth, clipped to [PC_NEAR, PC_FAR] = [0.07, 0.20] m (the near-contact range), is
back-projected to a point cloud in the wrist camera frame (pinhole, fixed RLBench wrist intrinsics; pixels
clipped at either end are dropped). A PointNet-style encoder (shared per-point MLP 3 -> 64 -> 128, masked max
pool over each cell of an 8 x 8 image grid, linear to the Gemma width + a learned cell embedding; a cell with
no point gets a learned "empty" embedding) gives 64 tokens appended to the prefix. pc_prefix_mask: the point
tokens attend only to each other, no image / language token reads them, and the action tokens (suffix) read
everything, so the cloud only conditions the actions. Encoder weights are new (fresh init, 4x effective LR as
in DepthAdapter); everything else loads from pi05_base.
"""
PC_GRID = 8


class PointCloudEncoder(nnx.Module):
    def __init__(self, width, rngs: nnx.Rngs, c1=64, c2=128, grid=PC_GRID):
        def he(shape, fan_in):
            return nnx.Param(jax.random.normal(rngs.params(), shape) * (2.0 / fan_in) ** 0.5 / LR_MULT)
        self.grid = grid
        self.w1, self.b1 = he((3, c1), 3), nnx.Param(jnp.zeros(c1))
        self.w2, self.b2 = he((c1, c2), c1), nnx.Param(jnp.zeros(c2))
        self.wp, self.bp = he((c2, width), c2), nnx.Param(jnp.zeros(width))
        self.empty = nnx.Param(0.02 * jax.random.normal(rngs.params(), (width,)) / LR_MULT)
        self.cell = nnx.Param(0.02 * jax.random.normal(rngs.params(), (grid * grid, width)) / LR_MULT)

    def __call__(self, depth_img):
        from pi05_rlbench import PC_FAR, PC_NEAR
        f32 = lambda v: LR_MULT * v.value.astype(jnp.float32)
        pm = wrist_point_map(depth_img, PC_NEAR, PC_FAR)                       # (b, H, W, 4)
        b, H, W, _ = pm.shape
        g = self.grid
        pts, valid = pm[..., :3], pm[..., 3] > 0
        h = jax.nn.gelu(pts @ f32(self.w1) + f32(self.b1))
        h = jax.nn.gelu(h @ f32(self.w2) + f32(self.b2))                        # (b, H, W, c2)
        h = h.reshape(b, g, H // g, g, W // g, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, g * g, -1, h.shape[-1])
        v = valid.reshape(b, g, H // g, g, W // g).transpose(0, 1, 3, 2, 4).reshape(b, g * g, -1)
        pooled = jnp.max(jnp.where(v[..., None], h, -1e9), axis=2)              # (b, g*g, c2)
        has = jnp.any(v, axis=2)[..., None]
        tok = jnp.where(has, pooled @ f32(self.wp) + f32(self.bp), f32(self.empty))
        return tok + f32(self.cell)[None]


@dataclasses.dataclass(frozen=True)
class Pi0PointCloudConfig(Pi0DepthConfig):
    def create(self, rng: at.KeyArrayLike) -> "Pi0PointCloud":
        return Pi0PointCloud(self, rngs=nnx.Rngs(rng))


class Pi0PointCloud(Pi0Depth):
    _prefix_mask = staticmethod(pc_prefix_mask)

    def __init__(self, config, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        from openpi.models import gemma as _gemma
        self.pc_encoder = PointCloudEncoder(_gemma.get_config(config.paligemma_variant).width, rngs)

    def _embed_prefix_seg(self, obs, rng=None, train=False):
        tokens, input_mask, ar_mask, seg = [], [], [], []
        b = obs.state.shape[0]
        for name in obs.images:
            if name == DEPTH_KEY:
                continue
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]
            seg += [SEG_WRIST if name == WRIST_KEY else SEG_OTHER] * image_tokens.shape[1]
        if obs.tokenized_prompt is not None:
            lang = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(lang)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * lang.shape[1]
            seg += [SEG_OTHER] * lang.shape[1]
        pc = self.pc_encoder(obs.images[DEPTH_KEY]).astype(tokens[0].dtype)
        tokens.append(pc)
        input_mask.append(jnp.ones((b, pc.shape[1]), bool))
        ar_mask += [False] * pc.shape[1]
        seg += [SEG_PC] * pc.shape[1]
        return (jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask),
                jnp.array(seg, jnp.int32))
