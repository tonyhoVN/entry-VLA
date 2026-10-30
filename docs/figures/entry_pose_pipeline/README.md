# Entry-pose prediction process

`entry_pose_pipeline.drawio` is the editable diagram. Its four image panels are embedded, so it does not depend on external files or URLs when opened in diagrams.net. `entry_pose_pipeline.png` and `.svg` provide offline previews.

The diagram follows the requested flow: user command, target-object segmentation, and entry-pose prediction. Qwen3-VL detects the instructed object and SAM 2.1 segments it. Masked depth and camera calibration produce a merged object point cloud; PointNet++ geometry and frozen VLM crop/text features condition the entry-pose diffusion model. It generates pose candidates and ranks real samples by medoid score. The selected position returns to the world frame by adding the object centroid. The output is a TCP position and orientation for planner-to-VLA handoff.

## Actual example and image provenance

All panels use the same saved `close_microwave` scene, seed 4242, frame 0. They are extracted from `runs/xvla_close_microwave/rollouts/seed4242_predicted_entry_voxel/detection.png` (1536 × 1058). Original crop rectangles `(left, top, right, bottom)`:

- Observation: `(0, 60, 512, 546)`.
- Front segmentation: `(512, 60, 1024, 546)`.
- Wrist segmentation: `(512, 575, 1024, 1058)`.
- Entry result: `(1024, 60, 1536, 546)`.

Orange is the predicted mask; cyan is the reconstructed object cloud. Red marks the predicted TCP position; green marks the demonstration entry for visual reference only. The green reference is not an input to the predictor. The saved overlays already contain these position markers. Orientation appears numerically as a quaternion in **xyzw order**; the dots visualize position only.

The selected candidate is rank 0 of the saved 32-sample result in the same folder's `entry_prediction.json`. The checkpoint is `entry_diffusion_close_microwave_voxel/best.pt`. Exact candidate values and source paths are preserved in `assets/prediction_example.json`. The gripper-open value in that record uses a training-set majority rule, not a learned gripper head. This diagram reports the predicted 6D TCP pose and makes no new task-success claim.

Method source: `docs/ENTRY_POSE_DIFFUSION.md`, particularly inputs, canonical frame and deployment candidate selection. No model inference, training, simulator or rollout ran for this diagram. Structural validation found no errors or warnings and confirmed four embedded PNG assets. Previews were rendered locally from XML geometry; native draw.io rendering was unavailable.
