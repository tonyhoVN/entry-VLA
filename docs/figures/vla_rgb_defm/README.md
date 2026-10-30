# RGB + DeFM VLA diagrams

Open `vla_rgb_defm.drawio` in diagrams.net for the editable architecture and attention-mask pages. Individual pages also have `.drawio`, `.svg` and `.png` files.

The diagrams describe `Pi0DepthDeFM`, not the separate-depth-token variant. DeFM features pass through a trainable gated MLP and add to the corresponding wrist RGB tokens. There are no separate depth tokens in the Transformer. The observation prefix has bidirectional attention. All action tokens attend to the valid prefix and each other. Prefix queries cannot attend to actions.

Sources: `scripts/pi05/pi0_depth.py` (`Pi0DepthAdapter._embed_prefix_seg`, `DefmFusion`, `Pi0DepthDeFM`, `sample_actions`), `scripts/pi05/defm_jax.py`, and the installed server `openpi/src/openpi/models/pi0.py` (`embed_suffix`, `make_attn_mask`). This π0.5 configuration discretizes robot state into the prompt. Token ordering and counts in the mask are illustrative. H and action dimension are configurable.

The XML passed the draw.io skill structural validator with no warnings. SVG/PNG previews were rendered offline from the native XML geometry. Native draw.io rendering was unavailable locally. No model or simulator was run.
