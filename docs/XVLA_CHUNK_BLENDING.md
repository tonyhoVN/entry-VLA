# X-VLA asynchronous chunk execution with smooth blending

Code: [`scripts/xvla/chunk_blend.py`](../scripts/xvla/chunk_blend.py) (`ChunkBlender`), used by
[`scripts/xvla/rollout_xvla_rlbench.py`](../scripts/xvla/rollout_xvla_rlbench.py) with `--blend-n N`.
Tests: [`tests/test_chunk_blend.py`](../tests/test_chunk_blend.py).

## Why

The original phase-2 loop is synchronous. It queries X-VLA, executes the first `--exec-steps`
waypoints of the 30-step chunk, stops, and queries again. This has two problems:

- **The robot idles during inference.** On real hardware, every query becomes a pause.
- **Hand-overs jump.** Consecutive chunks are predicted from different observations, so the first
  waypoint of a new chunk can be centimetres away from where the old chunk was heading.

## Scheme

Notation:

- K: predicted chunk length (30 for X-VLA).
- N: waypoints actually used from each chunk. N must be even and N ≤ K.
- Time is counted in executed waypoints.

The steps:

1. **t0.** Observe and predict a[t0 … t0+K). Keep only a[t0 … t0+N), the plan the robot follows.
2. **t1 = t0 + N/2.** Observe and send a query. The robot keeps following a while the model runs.
3. **t_r ≥ t1: the reply b[t1 … t1+K) arrives.** The steps that have already passed, t1 … t_r−1, are
   dropped. From the rest, keep b[t_r … t1+N).
   - Over the overlap [t_r, t0+N) the plan crossfades from a to b with a cosine weight 0 → 1, which
     excludes the endpoints. Positions are interpolated linearly, rotations by SLERP, and the gripper
     command linearly. The gripper is thresholded at 0.5 when executed.
   - After t0+N the plan is pure b, up to t1+N.
4. **t2 = t1 + N/2 = t0 + N.** Observe and query again. The robot follows the blended plan
   [t1+N/2, t1+N) meanwhile. The new prediction's [t2+N/2, t2+N) is blended into the end of that plan
   in the same way.

```
steps   t0 ........ t0+N/2=t1 ........ t0+N=t2 ........ t1+N=t3 ........ t2+N
chunk A |=========== used ============|
chunk B                |~~ blend ~~~~|======= used =====|
chunk C                                 |~~ blend ~~~~|======= used =====|
query   ^ t0           ^ t1              ^ t2              ^ t3
```

So a query is issued every N/2 executed steps. Each chunk contributes up to N steps, and every
hand-over is a crossfade over the steps where two plans overlap. The first chunk is executed without
blending.

In the simulator, the reply is polled after every waypoint (`conn.poll()`). The number of waypoints
executed while the model was running is therefore the real inference latency measured in steps. It
is logged per merge as `dropped_stale`. If the plan runs out before the reply arrives, the robot
waits for the reply.

## Usage

```bash
# server, from the repo root (peract2 env, with an X-VLA policy server running on --port)
python scripts/xvla/rollout_xvla_rlbench.py ... --blend-n 20 --video-res 1280x720
```

- `--blend-n 0` (the default) keeps the old synchronous loop, which executes `--exec-steps` waypoints
  per query.
- `--max-queries` still bounds the episode.
- `rollout.json` → `phase2.blend` records N, the query period, and every merge as `t_obs`, `t_now`,
  `dropped_stale`, `overlap` and `plan_end`.

## Choosing N

- **Overlap length.** The overlap is N/2 − latency steps. N must be large enough that this stays
  positive. Otherwise there is nothing to blend and the hand-over becomes a jump again.
- **Reaction time.** A larger N gives longer, smoother crossfades. It also makes the robot react
  more slowly, because each prediction is used further into the future.
- **Starting point.** N = 20 (query every 10 steps) matches the previous `--exec-steps 10` query rate.

## Status

- **Unit-tested** (`tests/test_chunk_blend.py`):
  - Truncation of each chunk to N.
  - Continuity of the async merge: a 0.15 m chunk offset is spread over the overlap instead of
    appearing as one 0.16 m jump.
  - SLERP endpoints.
- **Simulator rollouts:** see `runs/multitask_rollouts_hd/` and the notes in
  `docs/IMPLEMENTATION_STATUS.md`. Success with blending versus synchronous execution has not yet
  been compared over many seeds.
