# DeFM integration with Pi0.5

- `pi05_defm_integration.drawio`: editable native shapes and connectors.
- `pi05_defm_integration.png`: 2000 px preview.
- `pi05_defm_integration.svg`: vector preview, without embedded draw.io XML.

The diagram follows `scripts/pi05/pi0_depth.py`: `DefmFusion`, `Pi0DepthDeFM._depth_feature`, and the inherited `Pi0DepthAdapter._embed_prefix_seg`. DeFM preprocessing and frozen patch features follow `scripts/pi05/defm_jax.py`. Dimensions show the default DeFM ViT-S/14 and PaliGemma width 2048, omitting the batch dimension.

The new branch uses frozen DeFM features, a trainable two-layer MLP and a per-channel gate initialized to zero. Its residual is added to corresponding wrist RGB patch tokens. It adds no separate depth tokens and retains stock prefix attention. Other RGB views are encoded separately by the shared SigLIP image encoder. State is discretized into the Pi0.5 prompt. Prefix K/V is cached for the iterative action flow; the action expert predicts velocity rather than an action directly. The diagram abstracts the repeated denoising calls into one block.

Validation: drawio-skill `validate.py --score`: zero errors, warnings, crossings, overlaps, or through-vertex edges. Preview visually inspected and text fit corrected. Draw.io is unavailable; PNG/SVG were rendered offline from the XML geometry with a simple shape/text renderer, not the native diagrams.net renderer. No model inference, training, or evaluation was run.
