## Goal
Do segmentation the demonstration into different action primitives. I want do 2 stages segmentation this:
    1. Coarse decomposition: A Video-Language Model identifies what action is performed and which objects are involved.
    2. Fine decomposition: Physical interaction signals determine the precise start/end keyframes and refine the action into executable primitives.

Implement Stage 1 only of a two-stage demonstration segmentation pipeline. Given a timestamped robot-demonstration video and a RoboTwin-style task instruction, use an existing Cosmos 3 or Qwen3-VL (in server) inference backend to identify coarse, object-centric actions. Stage 2 (contact/distance/object-state keyframe refinement) is out of scope.
Inputs / outputs
- Inputs: video path, task instruction, model/backend name, optional frame-sampling settings.
- Output: validated JSON saved beside the video or at a user-specified path

## Prompt for stage 1 video segment 
You are an expert in robot manipulation video understanding.

Your task is to decompose a robot demonstration video into a sequence of high-level manipulation actions.

TASK INSTRUCTION:
"{task_instruction}"

INPUT:
- Demonstration video with timestamps.
- Natural-language task instruction.

GOAL:
Identify WHAT actions are performed, WHICH objects are involved, and their approximate chronological order.

INSTRUCTIONS:
1. Identify each major manipulation action visible in the demonstration.
2. Each action should represent a meaningful object-level goal, such as "pick up mug", "rotate mug", "place mug on table", or "hang mug on rack".
3. Identify the primary manipulated object, other interacting objects, and active robot arm.
4. Estimate approximate start and end timestamps only when supported by video timestamps.
5. Use the task instruction to understand the intended goal, but do not assume every instructed action was successfully performed.
6. Do not decompose into low-level movement primitives such as approach, retreat, grasp onset, or contact release.
7. Do not attempt precise contact detection or exact keyframe identification.
8. If actions overlap, report their approximate overlap rather than forcing sequential boundaries.
9. Keep action descriptions concise, grounded in the video, and object-centric.
10. Return valid JSON only.

OUTPUT SCHEMA:
{
  "task_instruction": "...",
  "coarse_actions": [
    {
      "id": "A1",
      "action": "pick_up",
      "description": "Pick up the mug using the left gripper.",
      "active_arm": "left",
      "manipulated_object": "mug",
      "interacting_objects": ["mug", "table"],
      "approx_start_time": 0.0,
      "approx_end_time": 3.0,
      "expected_object_state_change": "mug moves from resting on table to being held above table",
      "observed_result": "unknown"
    }
  ]
}

## Implementation requires
1. Inspect the repository and reuse existing Cosmos 3/Qwen3-VL loading in the server, video preprocessing, and inference utilities; avoid reimplementing or training a model.
2. Implement segment_video(video_path, instruction, backend, **options) -> dict with a thin backend adapter for each available model.
3. Preserve real frame timestamps; if sampling frames, pass timestamp-aligned frames to the model and never convert frame indices to seconds without the actual FPS/timebase.
4. Parse model output robustly (e.g., strip accidental code fences), then validate using a typed schema. Reject invalid primitive names, malformed types, and timestamps outside the video duration; optionally retry once with a format-correction prompt.
5. Require chronological order, start <= end for known intervals, and distinct IDs. Allow approximate overlapping actions if visible; do not fabricate continuous coverage.
6. Add a CLI with --video, --instruction, --backend, and --output; include logging of backend, sampling, prompt version, and inference metadata.
7. Include unit tests with mocked model responses and at least one example for the RoboTwin hang_mug instruction. Do not assert example actions actually occurred unless verified from video.

## Target example
Try with "entry-VLA/data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/video/episode_0000000.mp4" first. The task instruction is the first example instruction in "seen" of json file. 