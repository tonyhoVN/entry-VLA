#!/usr/bin/env python3
"""Record one camera's compressed ROS stream to an MP4 file until SIGINT / SIGTERM.

H.264 messages (Isaac Sim `rgb_h264`) are written as they arrive, without decoding, to <out>.h264; JPEG / PNG messages
to <out>.mjpeg. On stop, ffmpeg re-encodes the stream into <out>.mp4 at the rate measured from the message stamps (sim
time under Isaac), so the video plays at simulation speed. Frames before the first H.264 key frame are dropped by ffmpeg.
Message stamps go to <out>_stamps.txt.

  source ros_deploy/env/ros_env.sh
  python3 ros_deploy/scripts/record_video.py --topic /egocentric/color/image_raw/compressed --out runs/x/egocentric
"""

import argparse
import os
import signal
import subprocess
import sys


def mux(raw: str, kind: str, fps: float, out: str) -> bool:
    """ffmpeg: decode the raw H.264 / MJPEG stream and encode an H.264 MP4 with one frame every 1 / fps s. A plain
    stream copy kept the encoder's own 60 fps timing (a 93 s episode played in 23 s), so the timestamps are rewritten
    (setpts = frame index / fps)."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "h264" if kind == "h264" else "mjpeg", "-i", raw,
           "-vf", f"setpts=N/{fps:.3f}/TB", "-r", f"{fps:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", out]
    return subprocess.run(cmd).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", default="/egocentric/color/image_raw/compressed")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--use-sim-time", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep-raw", action="store_true", help="keep the .h264 / .mjpeg stream after muxing")
    ap.add_argument("--max-minutes", type=float, default=60.0, help="stop by itself after this long (<= 240)")
    a = ap.parse_args()
    if not 0 < a.max_minutes <= 240:
        raise SystemExit("--max-minutes in (0, 240]")

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("egocentric_video_recorder")
    node.set_parameters([Parameter("use_sim_time", value=a.use_sim_time)])
    state = {"f": None, "kind": None, "stamps": [], "stop": False}

    def on_msg(m):
        # the first message decides the container: raw H.264 or concatenated JPEGs (MJPEG)
        if state["f"] is None:
            state["kind"] = "h264" if "h264" in (m.format or "").lower() else "mjpeg"
            state["f"] = open(f"{a.out}.{state['kind']}", "wb")
        state["f"].write(bytes(m.data))
        state["stamps"].append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)

    node.create_subscription(CompressedImage, a.topic, on_msg, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: state.update(stop=True))
    import time
    t_end = time.monotonic() + 60 * a.max_minutes
    while not state["stop"] and time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    st = state["stamps"]
    if state["f"] is None or len(st) < 2:
        print(f"[record_video] {len(st)} frames on {a.topic}: no video written", flush=True)
        return 1
    state["f"].close()
    # playback rate = frames per second of message stamps (sim time under Isaac)
    span = st[-1] - st[0]
    fps = (len(st) - 1) / span if span > 0 else 15.0
    with open(f"{a.out}_stamps.txt", "w") as f:
        f.write("\n".join(f"{t:.4f}" for t in st))
    raw = f"{a.out}.{state['kind']}"
    ok = mux(raw, state["kind"], fps, f"{a.out}.mp4")
    if ok and not a.keep_raw:
        os.remove(raw)
    print(f"[record_video] {len(st)} frames over {span:.1f} s stamp time ({fps:.2f} fps) -> "
          f"{a.out}.mp4 {'ok' if ok else 'FAILED (raw stream kept)'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
