# pi0.5 fine-tuning with flow matching (RLBench manipulation phase)

This note describes how we fine-tune the pi0.5 vision-language-action model (openpi, JAX) for the manipulation phase,
which starts after a motion planner has brought the gripper to the entry pose. All our pi0.5 variants use this
recipe: RGB-only, the point-map depth adapter, the DeFM depth encoder, and DeFM with a stacked TCP-state history.

The loss and the sampler are openpi's own `Pi0.compute_loss` and `Pi0.sample_actions` in
`openpi/src/openpi/models/pi0.py`, which we did not modify. Our data, model variants and training
configuration are in `scripts/pi05/pi05_rlbench.py`, `scripts/pi05/pi0_depth.py` and
`scripts/pi05/train_pi05.py`.

## Pseudocode

```python
# ======================= DATA (one sample, 30 Hz LeRobot dataset, manipulation phase only) =======================
sample:
    images   = {front, overhead, wrist} RGB, 224x224          # → SigLIP slots base_0 / right_wrist_0 / left_wrist_0
    depth    = wrist depth, clipped to [0.05, 0.5] m           # only depth models
    state    = TCP_t  (10,) = [xyz, rot6d, gripper]            # world frame, absolute
               # history variant: [TCP_{t-9}, ..., TCP_t] (100,), padded with the entry pose before the episode start
    A        = [TCP_{t+1}, ..., TCP_{t+30}]  (30, 10)          # absolute target poses, 1 s chunk
    prompt   = RLBench instruction

normalize(state, A) with quantile stats of the TRAIN split → roughly [-1, 1]
pad state and A to 32 dims with zeros
tokens   = tokenize("Task: {prompt}, State: {digitize(state, 256 bins)};\nAction: ")   # state is text in pi0.5

# ======================= MODEL =======================
SigLIP (vision, trainable)  →  256 tokens per image
Gemma-2B VLM (frozen + LoRA)                          ← prefix: image tokens + text tokens
Gemma-300M action expert (frozen + LoRA)              ← suffix: 30 noisy action tokens, timestep via adaRMS
depth models only:  wrist_tokens += gate ⊙ f(depth)   # f = conv point-map encoder or frozen DeFM ViT + MLP; gate init 0

# ======================= TRAINING STEP (flow matching) =======================
init params from pi05_base (or a warm-start checkpoint); new LoRA / adapter weights fresh
for step in range(16000):
    batch = sample 32 examples
    obs   = preprocess(batch, train=True)              # openpi's built-in train-time image augmentation
    if depth model: depth noise 2 mm, drop depth for whole sample with p = 0.25

    ε   ~ N(0, I)                    shape (B, 30, 32)
    τ   ~ Beta(1.5, 1) * 0.999 + 0.001       # τ = 1 → pure noise, τ = 0 → data (openpi convention)
    x_τ = τ · ε + (1 − τ) · A                # point on the straight path data → noise
    u   = ε − A                              # target velocity (constant along the path)

    prefix = embed(images [+ depth residual], text tokens)
    suffix = embed_actions(x_τ) with time embedding of τ (adaRMS)
    h      = Gemma([prefix, suffix], attention mask:
                    prefix ↔ prefix bidirectional, suffix → prefix + suffix, prefix ↛ suffix)
    v̂      = Linear(h[suffix][-30:])                       # predicted velocity (B, 30, 32)

    loss   = mean( (v̂ − u)² )
    grads  = ∇ loss  w.r.t. LoRA + SigLIP + projections (+ depth adapter, lr × 4 via reparametrization)
    clip global grad norm to 1.0
    AdamW update; LR = warmup 1000 steps → peak 5e-5 → cosine decay to 5e-6 at step 16000
    every 2000 steps: save checkpoint (params + norm stats)

# ======================= INFERENCE (policy server) =======================
prefix KV cache = Gemma(prefix)                     # computed once per query
x = ε ~ N(0, I);  τ = 1;  dt = −1/10
repeat 10 times:                                   # Euler integration noise → actions
    v̂ = action_expert(x, τ, attending to cached prefix)
    x = x + dt · v̂;   τ = τ + dt
actions = unnormalize(x[:, :10])                    # 30 absolute TCP targets (world frame)

# rollout: planner reaches the entry pose → loop { query; execute first 10 targets with Jacobian IK }
#          until success, 1000 sim steps, or 1000 queries
```

## Notes

- **Flow matching, not direct regression.** Each training step picks one random noise level τ per sample. The
  model learns the velocity field that carries Gaussian noise to the expert action chunk. At test time,
  integrating that field from a random noise draw gives one action chunk. Unlike a plain mean-squared error on
  the actions, this does not average between different valid motions.
- **What is trained.** The LoRA adapters, SigLIP, the small projection layers and any depth adapter train. The
  Gemma base weights stay frozen.
- **Depth variants.** The depth models differ from RGB-only only in the line
  `wrist_tokens += gate ⊙ f(depth)`. The gate starts at 0, so at initialization they behave exactly like the
  RGB model.
- **History variant.** It differs only in the state: the last 10 measured TCP states (100 numbers) are written
  into the prompt, so the prompt limit is raised from 200 to 448 tokens.
- **Zero padding.** The 22 padding dimensions (10 real action dimensions padded to 32) are included in the loss
  mean, as in openpi. They are always zero.

## Training schedules of the compared models

| Model | Initialization | Steps |
|---|---|---|
| RGB-only (`lora_split`) | pi05_base | 10k, then resumed to 16k |
| Point-map depth adapter | RGB-only checkpoint at 10k | + 6k (continuing the 16k learning-rate curve) |
| DeFM depth | RGB-only checkpoint at 10k | + 6k (continuing the 16k learning-rate curve) |
| DeFM + 10-state TCP history | pi05_base | 16k, one cosine schedule |

All runs: batch size 32, peak learning rate 5e-5, one GPU.
