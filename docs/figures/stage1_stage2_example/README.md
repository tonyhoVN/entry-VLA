# Stage 1 to Stage 2: worked timeline

This illustration uses a synthetic 120-frame, 10 Hz left-arm pick/place trajectory from `tests/test_event_segment.py::pick_place`. Stage 1 answers are deliberately mocked with the wrong arm. Stage 2 event detection, matching, arm correction, skill boundaries, phases and entry poses are produced by the repository implementation, not manually specified outputs. It is an explanatory example, not an experimental result or a VLM accuracy measurement.

Reproduce from the repository root:

```bash
MPLCONFIGDIR=/tmp/stage2-mpl python3 docs/figures/stage1_stage2_example/build_example.py
```

Requires the repository Python dependencies, including NumPy, Matplotlib and pytest (the synthetic fixture module imports pytest). The script checks the arm correction, refined boundary, entry frames and gap-free phase coverage before saving. No model inference, simulator, training or dataset download runs.

## What changes at each step

1. **Stage 1 — semantic hypothesis.** Instruction/video identify `pick_up(mug)` followed by `place(mug, table)`. Mock coarse claims assign both to the right arm, with a boundary at 4.6 s. Skill names, objects and order provide the semantic context.
2. **State estimation — physical evidence.** Left-arm contact C is true over [3.0, 10.0) s, holding H over [3.4, 9.7) s. Gripper closure/opening, TCP motion and support distinguish grasping, lifting, transport, lowering and release. The right arm remains idle. C and H are distinct signals: contact alone is insufficient to establish a grasp.
3. **Primitive detection.** The detected sequence is idle → approach → grasp → lift → transport → place → release → retreat. These are short signal-based labels; they are not the final semantic skills or execution phases.
4. **Candidate events and matching.** The same mug interaction provides grasp [3.0, 4.2), held [4.2, 8.6), and place [8.6, 10.0) s candidates, within contact [3.0, 10.0). Ordered matching associates S1 with grasp and S2 with place. Both arm assignments become left. The held candidate does not become an extra skill because no corresponding tool-use skill is in the semantic plan.
5. **Refined skill partition.** The pick manipulation extends through frame 43, when TCP rise reaches 4 cm. S1 becomes [0, 4.4), S2 [4.4, 12.0) s. Contact and holding remain active across the boundary. Carrying is assigned to the next placement skill.
6. **Internal phases and entry.** S1: wait [0,1), travel [1,2.2), VLA grasp [2.2,4.4). S2: carry [4.4,7.8), VLA place [7.8,10), retreat [10,12). Travel/carry/retreat use the motion planner. Entry poses are the measured TCP poses at 2.2 and 7.8 s. This example uses the default `rules` entry mode with fixed lead, not `contact_radius`.

All plotted intervals use half-open frame bins [start/10, (end+1)/10). The last sample is 11.9 s and the final bin ends at 12 s. The synthetic contact signal is constructed by the fixture; it is not a real tactile measurement. The support trace is illustrative fixture evidence. The script was executed against the current working tree on 2026-11-20; future algorithm edits can change the regenerated output.

## Files

- `stage1_stage2_timeline.png`: report preview.
- `stage1_stage2_timeline.svg`: vector figure with editable text.
- `example_output.json`: exact Stage 1 claims, Stage 2 output, physical primitives and holding intervals.
- `build_example.py`: executable generator and assertions.

Suggested caption: **From semantic segmentation to physically grounded skills.** Stage 1 supplies skill identities, order and coarse temporal/arm hypotheses. Stage 2 extracts contact, holding and motion evidence, constructs interaction events, and matches them to the semantic plan. Physical evidence corrects the active arm and refines the skill boundary, after which each skill is partitioned into preparation, local manipulation and retreat phases with measured entry poses. The synthetic pick-and-place example illustrates that consecutive skills can share uninterrupted contact.
