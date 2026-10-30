# Image-to-text attention at the manipulation entry

These figures use the same saved `open_microwave` observation, `unseen_seed1001`, as the previous action-to-image visualization. Each checkpoint receives the same RGB views, instruction and state. The depth models also receive wrist depth. Each capture runs one prefix forward, with no denoising or simulator execution.

The image-to-text direction has **image patch queries and instruction token keys**. The instruction is `open microwave`, represented by the SentencePiece tokens `▁open` and `▁microwave`. The figures exclude prompt control tokens, discretized state and padding from the selected text span. The selected probabilities retain the original normalization over all valid prefix keys.

- `unseen_seed1001_image_to_text.png`: each patch's summed attention to the instruction keys, comparing RGB only, point-map adapter and DeFM.
- `unseen_seed1001__defm_word_maps.png`: DeFM patch attention to each instruction key separately.
- `unseen_seed1001_image_to_text_tokens.png`: literal token-by-patch matrix. Rows are instruction keys, columns are image query patches in row-major order.
- `unseen_seed1001_text_to_image.png`: the reverse direction, instruction queries reading image patch keys, averaged over instruction queries.

Values average across all 18 Transformer layers and attention heads. Spatial figures reuse `overlay()` from `scripts/visualization/pi05_attention_maps.py`: a 16 × 16 patch grid enlarged with cubic interpolation, `jet` colors and 50% opacity. The four columns match the reference action-attention figure: front RGB, overhead RGB, wrist RGB and wrist depth. Depth repeats the fused wrist-token attention over a grayscale depth image; the RGB-only model shows depth without an overlay.

As in the reference, each spatial row scales from zero to the 99th percentile of that row's patch values across cameras. Colors therefore show each row's spatial pattern rather than a common absolute scale across models or instruction words. The literal instruction-key matrix retains one common raw-probability color scale. A bright patch in an image-to-text figure reads the named instruction token strongly. It does not mean the instruction token reads that patch strongly, nor does attention establish causal importance or task success.

Depth enters as a residual on wrist RGB tokens, so these figures contain no separate depth-token attention. Checkpoints: RGB `lora_split/15999`, adapter `lora_split_depthadapter/5999`, DeFM `lora_split_defm/5999`, under server `runs/pi05_lora/checkpoints/pi05_rlbench_manip/`. Raw per-layer probabilities and exact decoded prompts are saved under `runs/attention_image_text/{rgb,adapter,defm}/` locally and on the server.

## Reproduction

In the server's existing openpi environment, inside `train_VLA_tony`, run one model at a time. This example captures DeFM:

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 60 \
  ~/ws_tony/openpi/.venv/bin/python scripts/visualization/pi05_image_text_attention.py \
  --requests runs/attention_open_microwave/requests/unseen_seed1001.pkl \
  --model 'DeFM=defm:runs/pi05_lora/checkpoints/pi05_rlbench_manip/lora_split_defm/5999' \
  --out runs/attention_image_text/defm --max-requests 1
```

Append `--dry-run` to validate local request/checkpoint paths without loading a model. The saved pickles are trusted project rollout artifacts. Do not pass untrusted pickles.

To regenerate the comparison from saved arrays without JAX or checkpoints:

```bash
python3 scripts/visualization/pi05_image_text_attention.py \
  --requests runs/attention_image_text/unseen_seed1001.pkl \
  --plot-from runs/attention_image_text/rgb runs/attention_image_text/adapter runs/attention_image_text/defm \
  --out runs/attention_image_text/comparison
```

Verification: three offline unit tests cover query/key direction, preservation of probability mass, head averaging and exclusion of state/control/padding tokens. Each of the three server checkpoints produced 18 layers of attention for the single saved observation. PNG figures were inspected locally. No training, rollouts or outcome evaluation ran.

The visualization style was updated from the reference `runs/attention_open_microwave/seen_seed1.png`. These image/text results still use `unseen_seed1001`; changing the rendering did not run another model forward or change the attention arrays.
