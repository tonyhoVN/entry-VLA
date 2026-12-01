# Verified comparison of decomposition inputs

Scope: inputs used for offline demonstration segmentation and semantic segment annotation. Do not count a modality solely because the learned policy or inference-time planner uses it. Reviewed on 2026-11-30. This is a qualitative method comparison, not a benchmark or claim of superior segmentation accuracy.

The table separates visual observations from VLM use: a model reading images necessarily uses visual input, but image-pair annotation does not establish use of a video-understanding model. Robot motion/torque is deliberately broader than motion alone. Yes means explicitly described; NR means not reported for this stage. A dash marks an input outside the described decomposition procedure, not a claim that the complete system has no camera/VLM.

## Evidence by row

1. [STACK: Learning Composable Skills by Discovering Spatial and Temporal Structure with Foundation Models](https://jiajunwu.com/papers/stack_icra.pdf), IV-A, Temporal segmentation. Video-LM receives goal, demonstration frames, gripper width and joint torques; proposal and refinement return timestamps. Torque cues support the robot-state column; do not relabel them as measured velocity. Tactile sensing is not reported as a segmentation input.
2. [AtomSkill: Learning Semantic Atomic Skills for Multi-Task Robotic Manipulation, v2](https://arxiv.org/html/2512.18368v2#S3.SS1), III-A. Gripper state changes define boundaries; a VLM uses observations and instruction for descriptions/labels. No additional motion/velocity boundary signal is specified in this section. Tactile is not reported. Its policy/action encoder uses more data, which is outside this comparison's scope.
3. [InSight: Self-Guided Skill Acquisition via Steerable VLAs, v2](https://arxiv.org/pdf/2606.24884v2), III-B and Appendix C-A. Gripper command velocities locate transitions; EE pose, motion magnitudes/dominant axes and video guide VLM alignment. Local passes refine boundaries against motion change points and visual evidence. Tactile is not reported as a decomposition cue.
4. [DeCo: Task Decomposition and Skill Composition for Zero-Shot Generalization in Long-Horizon 3D Manipulation, v2](https://arxiv.org/html/2505.00527v2#S3.SS2), III-A/B. Full/half gripper interaction cycles define atomic tasks; gripper changes and near-zero joint velocity produce keyframes. III-C uses RGB and a VLM for inference-time planning. Thus vision/VLM are not credited as offline decomposition inputs; velocity keyframes should not be mistaken for the sole atomic-task criterion.
5. [Decompose and Recompose: Reasoning New Skills from Existing Abilities for Cross-Task Robotic Manipulation, v1](https://arxiv.org/html/2605.01448v1#S3.SS2), 3.2. Gripper changes, low joint velocity and episode termination identify keyframes. Start/end images, gripper transitions, object names and instruction condition VLM labels; transition rules constrain grasp/release. This is image-pair annotation, not evidence of a full-video encoder. Tactile is not reported.
6. Ours: `src/entry_vla/perception/event_segment.py` (`_contact_evidence`, `_object_interactions`), `src/entry_vla/perception/skill_decompose.py` (Stage 1, `physical_events`, `match_skills`, phase refinement), and the recorded real-run `signals.json` inspected in this chat. Video supplies semantic claims; tactile is available in real recordings; gripper and TCP support physical events. Depth gap is an optional geometric cue. `_contact_evidence` prioritizes supplied contact and fills NaN contact from distance, rather than averaging both. No support-sensor claim is made. The row describes implemented inputs, not an ablation proving that each helps.

## Corrections to the supplied draft

- Camera use should not be marked absent while video/VLM imagery is used for segmentation or annotation.
- AtomSkill has VLM-based semantic annotation, beyond gripper keyframes.
- InSight explicitly uses gripper transitions as well as motion and video.
- DeCo's inference-time VLM should not be credited as an offline decomposition VLM.
- STACK specifies joint torques; the broader proprioceptive-cue label is more accurate than a pure robot-motion checkmark.
- A defensible comparison describes each method's boundary/label mechanism, rather than implying novelty solely from a larger number of modalities.

## Files and reproduction

`decomposition_comparison.png` and `.svg` contain the full table and footnotes; `.csv` preserves editable cells; `.tex` is a compact paper version (requires booktabs, tabularx and array). `sources.json` records source URLs and sections. The LaTeX file has not been compiled in this session.

```bash
MPLCONFIGDIR=/tmp/decomposition-mpl python3 docs/figures/decomposition_comparison/build_table.py
```

Checked: generator completed; PNG visually inspected; CSV contains seven columns and six method rows. No robot/model execution or quantitative comparison was performed.
