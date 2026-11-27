# Stage 2 DP: multi-skill worked example

Synthetic inputs, actual repository `match_skills` and `_cost`. The scenario is open drawer → pick up mug → insert mug into drawer → press button with the other arm → close drawer. The independent right-arm press overlaps the left-arm mug interaction. Frame ranges are inclusive. No support signal is supplied. Object identities are assumed resolved; this differs from real runs that only provide `unknown/left` and `unknown/right`.

## Where DP fits

Stage 1 provides semantic skill records and coarse per-arm timing claims. Stage 2 derives physical candidate events from measured/estimated contact, gripper and motion signals. DP matches the planned skills to those candidates. Subsequent logic refines boundaries, internal phases and entry poses. DP does not classify every frame, learn a policy or select an entry pose.

## Units and state

`skill_units` groups records before matching:
- U1: S1 open (contact family).
- U2: S2 pick_up + S3 insert (grasp/place from one interaction ID).
- U3: S4 press (right-arm contact).
- U4: S5 close (left-arm contact).

State is `(last_left_frame, last_right_frame)`. Each layer processes one unit in plan order. A candidate option must start strictly after the last used frame on every arm it uses. Its end updates only those arms. Consequently, different arms can have temporally overlapping assignments. One state retains the cheapest prefix that reaches it; other states remain available even if their current costs are higher.

The simplified recurrence is:

```python
states = {(-1, -1): (0, {})}
for unit in ordered_units:
    next_states = {}
    for state, (total, assignment) in states.items():
        relax(next_states, state, total + skip * len(unit), assignment)
        for option in candidate_options(unit):
            if all(option.start[arm] > state[arm] for arm in option.arms):
                updated = update_used_arm_ends(state, option)
                relax(next_states, updated, total + option.cost,
                      assignment | option.matches)
    states = next_states
return lowest_cost_final_assignment(states)
```

`relax` keeps the cheapest assignment for an identical state. Candidate generation also enforces family compatibility and pick/place interaction grouping. Dual-arm and handover units have additional constraints, omitted from this example.

## Numerical example

S1's incorrect Stage 1 claim is frames 70–90, exactly coinciding with E5 (drawer closing). Its local cost on E5 is zero. The earlier E1 at 10–30 has cost 90:

`max(0,70−10) + max(0,30−90) + 0.25 × (|10−70| + |30−90|) = 90`.

Both drawer events are in the generic contact family and share the drawer identity. Physical family alone cannot tell open from close; the semantic plan and ordered assignment provide context.

- Good prefix: S1→E1 costs 90, ends left at 30. U2 then uses E2 grasp 40–50 + E3 place 60–65, cost zero. U3 uses right E4 at 45–55, cost zero; state becomes (65,55). U4 uses E5 at 70–90, cost zero. Final (90,55), total 90.
- Tempting prefix: S1→E5 costs zero, ends left at 90. U2 cannot use earlier events, so skipping both records costs 300. U3 still uses right E4, despite its earlier wall-clock time. U4 cannot reuse E5, so skipping costs 150. Final (90,55), total 450. The cheaper prefix wins at that identical state.

Here `skip = max(150, 120/2) = 150` per skill record. The figure shows two illustrative histories, not the complete state graph. Skipping U1 is also explored by the real algorithm. The verified global optimum is `[E1,E2,E3,E4,E5]` with total cost 90; no second-pass recovery is needed.

## Cost and limitations

Actual `_cost` uses timing discrepancy plus available arm, object, short-event and placement-target penalties. Grasp/place timing is scored differently from contact timing. Costs are heuristic frame-based scores, not probabilities; event confidence is not directly added by this cost function. The example has no target-support evidence, so no placement-target penalty is used.

After ordered DP, the implementation may recover unmatched single-arm records using unused nonoverlapping events without Stage 1 timing, and marks recovered records as order inversions downstream. Thus the complete `match_skills` function includes a recovery pass; the ordered recurrence alone is not its entire behavior. Bimanual/handover handling is also supported but not illustrated here.

## Reproduce

```bash
MPLCONFIGDIR=/tmp/stage2-mpl python3 docs/figures/stage2_dp_example/build_example.py
```

Requires repository Python dependencies plus Matplotlib. The generator calls the real matcher, checks final indices and costs, and writes the PNG, editable-text SVG and exact input/output JSON. No simulator, VLM, dataset download, training or evaluation runs. Generated against the working-tree implementation on 2026-11-26; core source was not edited.
