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
SEG_OTHER, SEG_WRIST, SEG_DEPTH = 0, 1, 2


def depth_prefix_mask(base, seg):
    """base (b, P, P) bool prefix attention [query, key]; seg (P,) segment id per prefix token."""
    q, k = seg[:, None], seg[None, :]
    allow = jnp.where(q == SEG_DEPTH, (k == SEG_WRIST) | (k == SEG_DEPTH), k != SEG_DEPTH)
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
    def _preprocess(self, rng, obs, train):
        rgb = _model.preprocess_observation(rng, obs, train=train, image_keys=_model.IMAGE_KEYS)
        dep = _model.preprocess_observation(None, obs, train=False, image_keys=(DEPTH_KEY,))   # resize only
        return dataclasses.replace(rgb, images={**rgb.images, DEPTH_KEY: dep.images[DEPTH_KEY]},
                                   image_masks={**rgb.image_masks, DEPTH_KEY: dep.image_masks[DEPTH_KEY]})

    def _embed_prefix_seg(self, obs):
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
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = self._preprocess(preprocess_rng, observation, train)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        x_t = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar_mask, seg = self._embed_prefix_seg(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        P = prefix_tokens.shape[1]
        attn_mask = attn_mask.at[:, :P, :P].set(depth_prefix_mask(attn_mask[:, :P, :P], seg))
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
        prefix_attn_mask = depth_prefix_mask(make_attn_mask(prefix_mask, prefix_ar_mask), seg)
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
