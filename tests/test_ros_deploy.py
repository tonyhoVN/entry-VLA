"""Offline tests of ros_deploy/rosdeploy (numpy only: no ROS, no simulator, no models)."""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [os.path.join(ROOT, "ros_deploy"), os.path.join(ROOT, "src")]

from rosdeploy.frames import (FrameMap, SafetyError, T_HANDTCP_RTTCP, T_from_pose, T_from_xyz_yaw,  # noqa: E402
                              check_target, gripper_opening, make_T, pose_from_T)
from rosdeploy.images import CompressedColorDecoder, decode_color, decode_depth  # noqa: E402

FM = FrameMap(T_from_xyz_yaw([0.0, -0.475, 0.755], 90.0))


def _wxyz_T(p):
    return T_from_pose(p[:3], [p[4], p[5], p[6], p[3]])


def test_handtcp_to_robotwin_tcp_matches_demo_frame0():
    # FK of the ROS hand_tcp (ROS_HAND_TCP_M below the hand, yawed like RoboTwin's) at the demo's frame-0 joints,
    # mapped with T_HANDTCP_RTTCP, = RoboTwin's recorded TCP. RoboTwin's URDF keeps hand_tcp at 0.195, so the ROS
    # hand_tcp is built from its hand link + the ROS offset (same chain up to the hand).
    from entry_vla.geometry.urdf import Urdf
    from rosdeploy.frames import ROBOTWIN_HAND_TCP_M, ROS_HAND_TCP_M
    fx = json.load(open(os.path.join(ROOT, "tests/fixtures/robotwin_mug_demo0_frame0_ee.json")))
    u = Urdf(os.path.join(ROOT, "configs/robots/prismatic_fr3_duo_soft.urdf"))
    for arm in ("left", "right"):
        T = u.fk({f"{arm}_fr3_joint{i + 1}": v for i, v in enumerate(fx[arm]["q"])})
        T_rail_rt_ht = np.linalg.inv(T["rail_link"]) @ T[f"{arm}_fr3_hand_tcp"]       # RoboTwin URDF: 0.195
        T_rail_ht = T_rail_rt_ht.copy()                                                 # ROS URDF: 0.1716
        T_rail_ht[:3, 3] -= T_rail_rt_ht[:3, 2] * (ROBOTWIN_HAND_TCP_M - ROS_HAND_TCP_M)
        T_ee = _wxyz_T(fx[arm]["ee_pose_wxyz"])
        T_tcp = T_ee.copy()
        T_tcp[:3, 3] += T_ee[:3, 0] * fx["ee_back_offset_m"]          # RoboTwin TCP = ee + 0.12 m along x
        got = FM.rt_tcp_W(T_rail_ht)
        assert np.allclose(got[:3, 3], T_tcp[:3, 3], atol=2e-4), arm
        assert np.allclose(got[:3, :3], T_tcp[:3, :3], atol=1e-3), arm


def test_robotwin_tcp_axes():
    # approach axis (hand_tcp z) is the RoboTwin TCP x axis; same origin (the ROS hand_tcp is at gripper_bias)
    assert np.allclose(T_HANDTCP_RTTCP[:3, 0], [0, 0, 1])
    assert np.allclose(T_HANDTCP_RTTCP[:3, 3], 0.0)
    assert np.isclose(np.linalg.det(T_HANDTCP_RTTCP[:3, :3]), 1.0)


def test_frame_round_trip_and_camera():
    rng = np.random.default_rng(0)
    from scipy.spatial.transform import Rotation
    for _ in range(5):
        T = make_T(Rotation.random(random_state=rng.integers(1e6)).as_matrix(), rng.normal(size=3))
        assert np.allclose(FM.hand_tcp_rail(FM.rt_tcp_W(T)), T)
    # rail origin is the RoboTwin robot_pose position
    assert np.allclose(FM.camera_W(np.eye(4))[:3, 3], [0.0, -0.475, 0.755])
    # rail +x (arms' forward) is RoboTwin +y; rail +y (left arm) is RoboTwin -x
    assert np.allclose(FM.T_W_rail[:3, 0], [0, 1, 0]) and np.allclose(FM.T_W_rail[:3, 1], [-1, 0, 0])


def test_pose_msg_round_trip():
    T = T_from_xyz_yaw([0.1, 0.2, 0.3], 37.0)
    p, q = pose_from_T(T)
    assert np.allclose(T_from_pose(p, q), T)


def test_gripper_opening():
    assert gripper_opening(["left_fr3_finger_joint1"], [0.035], "left") == pytest.approx(0.07)
    assert gripper_opening(["right_fr3_finger_joint1", "right_fr3_finger_joint2"], [0.03, 0.02], "right") == pytest.approx(0.05)
    assert gripper_opening(["left_fr3_joint1"], [0.0], "left") is None


def test_safety():
    s = {"max_step_m": 0.05, "max_step_rad": 0.35, "workspace_min": [0, -1, -0.1], "workspace_max": [1, 1, 1]}
    T0 = T_from_xyz_yaw([0.3, 0.0, 0.3], 0)
    check_target(T0, T_from_xyz_yaw([0.32, 0.0, 0.3], 5), s)
    with pytest.raises(SafetyError):
        check_target(T0, T_from_xyz_yaw([0.4, 0.0, 0.3], 0), s)        # 0.1 m jump
    with pytest.raises(SafetyError):
        check_target(T0, T_from_xyz_yaw([0.3, 0.0, 0.3], 40), s)       # 40 deg jump
    with pytest.raises(SafetyError):
        check_target(T_from_xyz_yaw([0.3, 0, -0.08], 0), T_from_xyz_yaw([0.3, 0, -0.11], 0), s)   # below the box


def _img(h, w, enc, arr, pad=0):
    step = w * arr.dtype.itemsize * (arr.shape[2] if arr.ndim == 3 else 1) + pad
    rows = arr.reshape(h, -1).view(np.uint8)
    buf = np.zeros((h, step), np.uint8)
    buf[:, :rows.shape[1]] = rows
    return SimpleNamespace(height=h, width=w, encoding=enc, step=step, data=buf.tobytes(), is_bigendian=0)


def test_decode_images():
    rgb = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    assert np.array_equal(decode_color(_img(4, 5, "rgb8", rgb, pad=3)), rgb)
    assert np.array_equal(decode_color(_img(4, 5, "bgr8", rgb[..., ::-1].copy())), rgb)
    mm = np.array([[0, 500], [1200, 65535]], np.uint16)
    d, v = decode_depth(_img(2, 2, "16UC1", mm))
    assert np.allclose(d, [[0, 0.5], [1.2, 65.535]]) and v.tolist() == [[False, True], [True, True]]
    m = np.array([[np.nan, 0.7], [0.0, 1.5]], np.float32)
    d, v = decode_depth(_img(2, 2, "32FC1", m))
    assert v.tolist() == [[False, True], [False, True]] and d[0, 0] == 0.0 and d[1, 1] == pytest.approx(1.5)


def test_decode_jpeg():
    cv2 = pytest.importorskip("cv2")
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[..., 0] = 200
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    out = CompressedColorDecoder()(SimpleNamespace(format="png", data=buf.tobytes()))
    assert np.array_equal(out, rgb)


def test_srdf_states_and_candidates():
    from rosdeploy.entry import candidates, perceived_side
    from rosdeploy.motion import srdf_group_states
    srdf = ('<robot name="r"><group_state name="open" group="left_hand"><joint name="left_fr3_finger_joint1" '
            'value="0.035"/></group_state></robot>')
    assert srdf_group_states(srdf) == {("left_hand", "open"): {"left_fr3_finger_joint1": 0.035}}
    T_rail = T_from_xyz_yaw([0.4, -0.2, 0.15], 0)
    T_W = FM.rt_tcp_W(T_rail)
    p, q = pose_from_T(T_W)
    pred = {"candidates": [{"rank": 0, "pos_world": p.tolist(), "quat_xyzw": q.tolist(), "medoid_score": 1.0}],
            "centroid_world": [0.12, -0.1, 0.8]}
    c = candidates(pred, FM, 8)
    assert np.allclose(c[0]["T_rail_handtcp"], T_rail)
    assert perceived_side(pred, {"axis": 0, "positive": "right"}) == "right"


def test_vla_chunk_identity_maps_to_entry():
    # an entry-frame chunk of identity poses targets the handoff TCP itself
    from entry_vla.deploy.smolvla_skill_client import policy_actions_to_world
    T_rail = T_from_xyz_yaw([0.35, 0.3, 0.2], 10)
    T_W_entry = FM.rt_tcp_W(T_rail)
    A = np.tile(np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0.9]), (16, 1))   # rot6d = R[:, :2] row-major
    T_W, g_open = policy_actions_to_world("entry", T_W_entry, A, 0.5)
    assert np.allclose(FM.hand_tcp_rail(T_W[0]), T_rail) and g_open[0] == 0.0     # 0.9 > 0.5 = close


def test_config_validates():
    from rosdeploy.session import load_config, validate
    cfg = load_config(os.path.join(ROOT, "ros_deploy/config/isaac_place_mug_cardbox.yaml"))
    bad = dict(cfg, robot=dict(cfg["robot"], tcp_source="odom"))
    with pytest.raises(ValueError):
        validate(bad)


def test_real_trained_config_maps_rail_hand_tcp_to_the_0195_urdf_tcp():
    """Real-teleop models: W = rail_link, TCP = the 0.195 m URDF hand_tcp (same axes as the 0.1716 m ROS one)."""
    from rosdeploy.frames import model_tcp_transform
    from scipy.spatial.transform import Rotation
    from rosdeploy.session import load_config, validate
    cfg = load_config(os.path.join(ROOT, "ros_deploy/config/real_data_training_place_mug_cardbox.yaml"))
    validate(cfg)
    fm = FrameMap.from_config(cfg)
    T_rail_ht = make_T(Rotation.from_euler("xyz", [170, 10, 40], degrees=True).as_matrix(), [0.5, 0.2, 0.15])
    T_model = fm.rt_tcp_W(T_rail_ht)
    assert np.allclose(T_model[:3, :3], T_rail_ht[:3, :3])                         # no axis change
    assert np.allclose(T_model[:3, 3], T_rail_ht[:3, 3] + 0.0234 * T_rail_ht[:3, 2])  # 0.195 - 0.1716 along z
    assert np.allclose(fm.hand_tcp_rail(T_model), T_rail_ht)                       # round trip
    # the gripper and the policy agree on the soft-pad opening; the sim config keeps RoboTwin's TCP
    assert cfg["vla"]["max_opening_m"] == cfg["gripper"]["open_width_m"] == 0.0774
    isaac = load_config(os.path.join(ROOT, "ros_deploy/config/isaac_place_mug_cardbox.yaml"))
    assert np.allclose(model_tcp_transform(isaac["frames"]), T_HANDTCP_RTTCP)
    with pytest.raises(ValueError):
        model_tcp_transform({"model_tcp": "urdf_hand_tcp"})                       # offset missing
    with pytest.raises(ValueError):
        model_tcp_transform({"model_tcp": "tcp"})


def test_smolvla_reply_from_numpy2_server_unpickles():
    """A numpy>=2 server pickles arrays under numpy._core; the numpy 1.x client must still read them."""
    import pickle
    from entry_vla.deploy.smolvla_skill_client import _loads_compat
    A = np.arange(6, dtype=np.float32).reshape(2, 3)
    buf = pickle.dumps({"actions": A, "latency_s": 0.1}, protocol=0)       # text protocol: module names in plain text
    if int(np.__version__.split(".")[0]) < 2:
        buf = buf.replace(b"numpy.core", b"numpy._core")                  # what a numpy 2 server would send
    rep = _loads_compat(buf)
    assert np.array_equal(rep["actions"], A) and rep["latency_s"] == 0.1


# ------------------------------------------------------------------ action queue (operational controllers, both phases)
from rosdeploy.action_queue import (ActionQueue, QueueWorker, check_path, cubic_resample, fk_poses,  # noqa: E402
                                    interp_waypoints, joint_trajectory_arrays, path_steps)


def _cubic(t):
    # one cubic per joint (2 joints): position and velocity
    a, b, c, d = np.array([0.1, -0.4]), np.array([0.0, 0.2]), np.array([0.9, -0.3]), np.array([-0.5, 0.1])
    t = np.asarray(t)[:, None]
    return a + b * t + c * t**2 + d * t**3, b + 2 * c * t + 3 * d * t**2


def test_cubic_resample_reproduces_a_cubic_and_ends_at_the_goal():
    t = np.array([0.0, 0.35, 0.8, 1.3])
    q, qd = _cubic(t)
    tau, qs = cubic_resample(t, q, qd, 0.06)
    # samples every 0.06 s from dt (the start is not repeated), the plan's end time last
    assert np.isclose(tau[0], 0.06) and np.isclose(tau[-1], 1.3)
    assert np.allclose(np.diff(tau[:-1]), 0.06) and tau[-1] - tau[-2] <= 0.06 + 1e-9
    # Hermite with exact velocities reproduces a cubic exactly; the last sample is the goal
    assert np.allclose(qs, _cubic(tau)[0], atol=1e-12)
    assert np.allclose(qs[-1], q[-1])


def test_cubic_resample_without_velocities_hits_knots_and_rests_at_ends():
    t = np.array([0.0, 0.12, 0.24, 0.36])
    q = np.array([[0.0], [0.1], [0.3], [0.4]])
    tau, qs = cubic_resample(t, q, None, 0.12)
    assert np.allclose(tau, [0.12, 0.24, 0.36]) and np.allclose(qs[:, 0], [0.1, 0.3, 0.4])
    # a duplicate time is dropped, a single point returns itself
    tau2, _ = cubic_resample(np.array([0.0, 0.0, 0.5]), np.array([[0.0], [0.0], [1.0]]), None, 0.25)
    assert np.allclose(tau2, [0.25, 0.5])
    tau1, q1 = cubic_resample(np.array([0.0]), np.array([[0.7]]), None, 0.06)
    assert len(tau1) == 1 and q1[0, 0] == 0.7


def test_joint_trajectory_arrays_reads_a_moveit_trajectory_msg():
    pt = lambda s, ns, q, v: SimpleNamespace(time_from_start=SimpleNamespace(sec=s, nanosec=ns), positions=q, velocities=v)
    jt = SimpleNamespace(joint_names=["a", "b"], points=[pt(0, 0, [0, 1], [0, 0]), pt(0, 500_000_000, [1, 2], [1, 1])])
    names, t, q, qd = joint_trajectory_arrays(jt)
    assert names == ["a", "b"] and np.allclose(t, [0, 0.5]) and q.shape == (2, 2) and qd.shape == (2, 2)
    jt.points[1].velocities = []                         # missing velocities -> None (finite differences later)
    assert joint_trajectory_arrays(jt)[3] is None


def test_fk_poses_match_the_urdf_and_keep_other_joints():
    from entry_vla.geometry.urdf import Urdf
    u = Urdf(os.path.join(ROOT, "configs/robots/prismatic_fr3_duo_soft.urdf"))
    names = [f"left_fr3_joint{i}" for i in range(1, 8)]
    Q = np.array([[0, -0.785, 0, -2.356, 0, 1.571, 0.785], [0.1, -0.6, 0.05, -2.2, 0.0, 1.6, 0.7]])
    rest = {f"right_fr3_joint{i}": 0.3 for i in range(1, 8)}
    P = fk_poses(u, "rail_link", "left_fr3_hand_tcp", names, Q, rest)
    for row, T_got in zip(Q, P):
        T = u.fk({**rest, **dict(zip(names, row))})
        assert np.allclose(T_got, np.linalg.inv(T["rail_link"]) @ T["left_fr3_hand_tcp"])
    dp, _ = path_steps(P[0], P)
    assert np.isclose(dp, np.linalg.norm(P[1][:3, 3] - P[0][:3, 3]))


class _Clock:
    """Fake node clock: time only advances when the queue runner sleeps."""
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _T(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def test_worker_tick_pops_both_arms_with_gripper_and_counts_gaps():
    q, clk, sent, grip = ActionQueue(), _Clock(), [], []
    w = QueueWorker(q, lambda a, T, el: sent.append((a, T[0, 3])), lambda a: np.eye(4), clk.now, 0.06,
                    on_gripper=lambda a, g: grip.append((a, g)))
    q.push("left", [_T(0.1), _T(0.2), _T(0.3)], gripper=["open", None, "close"], source="vla")
    q.push("right", [_T(0.5), _T(0.6)], source="free")
    w.expect["right"] = True                       # right is in a continuous phase: an empty tick is a gap
    for _ in range(3):
        w.tick()
    assert sent == [("left", 0.1), ("right", 0.5), ("left", 0.2), ("right", 0.6), ("left", 0.3)]
    assert grip == [("left", "open"), ("left", "close")]         # None keeps the current command
    assert q.popped == {"left": 3, "right": 2} and w.starved == {"left": 0, "right": 1}


def test_queue_replace_supersedes_pending_actions():
    q = ActionQueue()
    q.push("left", [_T(0.1), _T(0.2), _T(0.3)])
    q.pop("left")
    assert q.replace("left", [_T(0.7)], gripper="close") == 1
    a = q.pop("left")
    assert a.T[0, 3] == 0.7 and a.gripper == "close" and a.source == "vla" and q.popped["left"] == 2
    with pytest.raises(ValueError):
        q.push("left", [_T(0.1)], gripper=["shut"])


def test_worker_safety_stop_holds_clears_and_blocks_until_seen():
    q, clk, held, sent = ActionQueue(), _Clock(), [], []

    def publish(arm, T, elapsed):
        if T[0, 3] > 0.25:
            raise SafetyError("step too large")
        sent.append(T[0, 3])

    w = QueueWorker(q, publish, lambda a: held.append(a), clk.now, 0.06)
    q.push("left", [_T(0.1), _T(0.9), _T(0.2)])
    w.tick()
    w.tick()                                       # 0.9 fails: both arms hold, queue cleared
    assert sorted(held) == ["left", "right"] and q.pending() == 0 and w.error is not None
    q.push("left", [_T(0.2)])                      # pushed before the session saw the error
    w.tick()
    assert sent == [0.1] and q.pending() == 0      # nothing more is sent until check()
    with pytest.raises(SafetyError):
        w.check()
    assert w.error is None


def _x_ref(t):
    """Reference motion of the fake robot: entry path 0.20 -> 0.30 m in 0.4 s ending at rest (like a MoveIt plan),
    then the fake policy's motion at 0.05 m/s."""
    if t < 0.4:
        s = t / 0.4
        return 0.20 + 0.10 * (3 * s**2 - 2 * s**3)
    return 0.30 + 0.05 * (t - 0.4)


def _fake_session(tmp_path, prefetch, latency_s, dt, control_dt=None):
    """A DeploySession with fake io / policy / controller publish and a real QueueWorker thread (real time)."""
    import threading
    import time as _time
    from rosdeploy.session import DeploySession
    s = DeploySession(os.path.join(ROOT, "ros_deploy/config/isaac_place_mug_cardbox.yaml"), out_dir=str(tmp_path))
    control_dt = control_dt or dt
    s.cfg["execution"].update({"step_dt_s": dt, "control_dt_s": control_dt, "prefetch_steps": prefetch,
                               "n_action_steps": 8})
    s.arm, s.gripper_cmd = "left", {"left": None, "right": None}
    sent = []
    pose = {"T": _T(0.20)}
    clock0 = {"t": _time.monotonic()}             # reset by the test when the entry path is pushed

    def publish(arm, T, elapsed):
        sent.append((_time.monotonic(), arm, T[0, 3], elapsed))
        pose["T"] = T                             # the fake arm tracks perfectly

    s.io = SimpleNamespace(tcp=lambda arm: pose["T"].copy(), opening=lambda arm: 0.08, now=_time.monotonic,
                           camera=lambda name: SimpleNamespace(rgb=np.zeros((4, 4, 3), np.uint8)))

    class FakeVLA:
        log = []

        def act(self, arm, instr, wrist, head, T_W_now, T_W_entry, w, fm):
            # a time-consistent policy: waypoint j is the reference motion (j + 1) steps after the observation
            t_obs = _time.monotonic() - clock0["t"]
            _time.sleep(latency_s)                # the policy thinks; the worker keeps popping
            T = np.stack([_T(_x_ref(t_obs + (k + 1) * dt)) for k in range(16)])
            return {"T_rail_handtcp": T, "gripper_open": np.ones(16), "actions": np.zeros((16, 10)),
                    "state": np.zeros(10), "latency_s": latency_s}

    s.vla = FakeVLA()
    s.T_W_entry = np.eye(4)
    s.skill_idx = 0
    from concurrent.futures import ThreadPoolExecutor
    s.moveit = SimpleNamespace(gripper=lambda arm, state, wait: None)
    s._grip_pool = ThreadPoolExecutor(max_workers=1)
    s.worker = QueueWorker(s.queue, publish, lambda a: pose["T"], _time.monotonic, control_dt, s._gripper)
    s.worker.start()
    s._clock0 = clock0
    return s, sent


def test_continuous_loop_keeps_the_queue_fed_and_aligns_chunks(tmp_path):
    import time as _time
    # VLA steps 0.02 s, control points every 0.002 s; entry path, then 4 queries; latency 2.5 steps < prefetch 5
    dt, cdt = 0.02, 0.002
    s, sent = _fake_session(tmp_path, prefetch=5, latency_s=2.5 * dt, dt=dt, control_dt=cdt)
    try:
        entry = [_T(_x_ref(cdt * (i + 1))) for i in range(200)]   # 0.4 s of entry motion at 2 ms, ends at rest
        s._clock0["t"] = _time.monotonic()
        s.queue.push("left", entry, source="free")
        res = s._vla_loop(4, T_entry_cmd=entry[-1])
    finally:
        s.worker.stop()
    assert res["safety_stop"] is None and res["starved_s_total"] == 0.0
    rows = res["steps"]
    for r in rows:                     # every chunk starts at waypoint k = whole steps that ran (+1 if almost due)
        k0 = int(r["steps_during_query"])
        assert r["queued_from_waypoint"] in (k0, k0 + 1) and 1 <= r["queued_from_waypoint"] <= 6
    assert rows[0]["superseded_s"] < 5 * dt                      # only the last entry targets were superseded
    left = [(tt, x, el) for tt, a, x, el in sent if a == "left"]
    xs = np.array([x for _, x, _ in left])
    times = np.array([tt for tt, _, _ in left])
    assert np.max(np.diff(times)) < dt                          # never a pause of a whole VLA step
    # speed per sent target over the node time it covers (merged points included): the entry path peaks at
    # 0.375 m/s, the policy moves 0.05 m/s. With correct time alignment the targets follow the reference without a
    # jump or a reversal; a chunk misaligned by one waypoint would jump 1 mm in 2 ms (0.5 m/s on top)
    speed = np.diff(xs) / np.array([el for _, _, el in left])[1:]
    assert speed.max() < 0.45 and speed.min() > -0.02
    assert abs(xs[-1] - _x_ref(times[-1] - s._clock0["t"])) < 0.003   # still on the reference at the end


def test_prefetch_zero_shows_the_gap(tmp_path):
    import time as _time
    # prefetch 0: the query starts only when the queue is empty, so the latency shows up as starved time
    dt = 0.02
    s, _ = _fake_session(tmp_path, prefetch=0, latency_s=4 * dt, dt=dt, control_dt=0.002)  # noqa: F841
    try:
        s._clock0["t"] = _time.monotonic()
        s.queue.push("left", [_T(0.20)] * 20, source="free")
        res = s._vla_loop(2)
    finally:
        s.worker.stop()
    assert res["starved_s_total"] >= 3 * dt


def test_interp_waypoints_hits_waypoints_on_time_and_starts_with_the_given_velocity():
    from scipy.spatial.transform import Rotation
    T0 = _T(0.0)
    W = []
    for i in range(1, 4):
        T = _T(0.01 * i)
        T[:3, :3] = Rotation.from_rotvec([0, 0, 0.1 * i]).as_matrix()
        W.append(T)
    v0 = np.array([0.2, 0.0, 0.0])
    poses, grip, tau = interp_waypoints(T0, W, [0.06, 0.12, 0.18], 0.002, v0, ["open", None, "close"])
    assert np.isclose(tau[0], 0.002) and np.isclose(tau[-1], 0.18) and len(poses) == 90
    for j, tk in enumerate([0.06, 0.12, 0.18]):                 # each waypoint exactly at its time
        i = int(np.argmin(np.abs(tau - tk)))
        assert np.allclose(poses[i], W[j], atol=1e-9)
    assert np.allclose((poses[0][:3, 3] - T0[:3, 3]) / 0.002, v0, atol=0.01)   # continues the current velocity
    # slerp: halfway through segment 1 the yaw is halfway between 0.1 and 0.2 rad
    i = int(np.argmin(np.abs(tau - 0.09)))
    assert np.isclose(Rotation.from_matrix(poses[i][:3, :3]).as_rotvec()[2], 0.15, atol=1e-6)
    # each waypoint's gripper command sits on the first sample of its segment only
    assert grip[0] == "open" and grip[30] is None and grip[60] == "close" and grip.count(None) == 88


def test_check_path_scales_the_step_limit():
    safety = {"max_step_m": 0.05, "max_step_rad": 0.35, "workspace_min": [-1, -1, -1], "workspace_max": [1, 1, 1]}
    path = [_T(0.003 * i) for i in range(1, 5)]                  # 3 mm per point
    check_path(_T(0.0), path, safety, scale=0.1)                # limit 5 mm: fine
    with pytest.raises(SafetyError):
        check_path(_T(0.0), path, safety, scale=0.05)           # limit 2.5 mm: stop


def test_worker_merges_due_points_after_a_clock_jump():
    q, sent = ActionQueue(), []
    w = QueueWorker(q, lambda a, T, el: sent.append((T[0, 3], round(el, 4))), lambda a: np.eye(4), lambda: 0.0, 0.002)
    q.push("left", [_T(0.001 * i) for i in range(1, 6)])
    w.expect["left"] = True
    w.tick(3)                                                   # 3 points due at once (a 6 ms /clock step)
    assert sent == [(0.003, 0.006)] and q.pending("left") == 2  # only the newest of the 3 is sent
    w.tick(3)                                                   # 2 left, 3 due: one due point found nothing
    assert q.pending("left") == 0 and w.starved["left"] == 1


def test_worker_failure_is_reported_not_hung():
    import time as _time
    q, held = ActionQueue(), []
    w = QueueWorker(q, lambda a, T: None, lambda a: held.append(a), _time.monotonic, 0.01,
                    on_gripper=lambda a, g: 1 / 0)          # a broken callback inside the thread
    w.start()
    try:
        q.push("left", [_T(0.1)] * 3, gripper="close")
        with pytest.raises(RuntimeError, match="queue worker failed"):
            w.wait_empty("left", timeout_s=2.0)
        assert w._thread.is_alive() and sorted(held) == ["left", "right"]
    finally:
        w.stop()


def test_smolvla_connect_times_out_when_the_server_is_busy():
    # a listener that never accepts = a server busy with another client: the handshake must not hang
    import time as _time
    from multiprocessing.connection import Listener
    from entry_vla.deploy.smolvla_skill_client import connect
    with Listener(("localhost", 0), authkey=b"k") as lst:
        t0 = _time.monotonic()
        with pytest.raises(TimeoutError, match="one client at a time"):
            connect(lst.address[1], "k", "localhost", connect_timeout_s=0.5)
        assert _time.monotonic() - t0 < 2.0


def test_entry_plot_uses_the_saved_cloud_or_the_approximation(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from rosdeploy.entry import approx_object_points
    from rosdeploy.viz import gripper_lines, plot_entry
    # a synthetic frame 0: head camera looking down at a table (z = 0.74) with a 6 cm cube on it
    H, W = 60, 80
    K = np.array([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    T_WC = np.eye(4); T_WC[:3, :3] = np.diag([1.0, -1.0, -1.0]); T_WC[:3, 3] = [0, 0, 1.24]   # 0.5 m above table
    d = np.full((H, W), 0.5); d[25:35, 35:45] = 0.44                                            # cube top 6 cm up
    arr = {"depth/head": d, "valid/head": np.ones((H, W), bool), "K/head": K, "T_WC/head": T_WC}
    pred = {"centroid_world": [0.0, 0.0, 0.77], "detections": {"head": {"bbox_xyxy": [30, 20, 50, 40]}},
            "candidates": [{"rank": 0, "position_world": [0, 0, 0.9], "quat_xyzw": [1, 0, 0, 0], "medoid_score": 1}]}
    P = approx_object_points(arr, pred)
    assert len(P) > 0 and np.all(P[:, 2] > 0.76)                     # the table is gone, the cube top stays
    # the gripper outline: pad tips 8 cm apart, 0.208 - 0.1716 m beyond the hand_tcp
    L = gripper_lines(np.eye(4))
    assert np.allclose(L[0], [0, 0.04, 0.208 - 0.1716]) and np.allclose(L[3], [0, -0.04, 0.208 - 0.1716])
    cands = [{"rank": 0, "T_rail_handtcp": np.eye(4)}]
    fig = plot_entry(P, cands, FM.T_W_rail, title="t")
    assert len(fig.axes) == 3


def test_upright_bbox_recovers_yaw_and_size_of_a_box_cloud():
    from rosdeploy.viz import bbox_lines, upright_bbox
    rng = np.random.default_rng(0)
    size = np.array([0.30, 0.10, 0.08])
    Q = (rng.random((4000, 3)) - 0.5) * size                      # a filled box, axis-aligned
    yaw = 0.6
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    P = Q @ R.T + [0.2, -0.1, 0.8]
    T, s = upright_bbox(P, 0.0, 100.0)
    assert np.allclose(s, size, atol=0.01) and np.allclose(T[:3, 3], [0.2, -0.1, 0.8], atol=0.01)
    assert abs(np.cos(np.arctan2(T[1, 0], T[0, 0]) - yaw)) > 0.999  # yaw up to the box's 180 deg symmetry
    assert np.allclose(T[:3, 2], [0, 0, 1])                        # stays upright
    assert np.sum(np.isnan(bbox_lines(T, s)[:, 0])) == 12          # 12 edges


@pytest.mark.parametrize("arm_prompt,expected", [(False, "pick up the mug"), (True, "right arm: pick up the mug"),
                                                 (None, "right arm: pick up the mug")])
def test_vla_client_task_follows_server_arm_prompt(monkeypatch, arm_prompt, expected):
    """The prompt sent to the policy matches the served checkpoint: bare instruction for arm_prompt=false
    (2026-11-07 checkpoints), "<arm> arm: ..." otherwise (None = a server older than arm_prompt)."""
    import rosdeploy.vla as vla
    from rosdeploy.session import load_config
    cfg = load_config(os.path.join(ROOT, "ros_deploy/config/isaac_place_mug_cardbox.yaml"))
    sent = {}
    # the fake server serves whatever the config declares (the config file changes with each checkpoint)
    info = {"checkpoint": "/x/" + cfg["vla"]["checkpoint_name"], "frame": cfg["vla"]["frame"],
            "gripper_state": cfg["vla"]["gripper_state"], "closed_margin_m": 0.0005}
    if arm_prompt is not None:
        info["arm_prompt"] = arm_prompt

    def call(req, timeout):                                   # fake policy server
        if req["cmd"] == "info":
            return info
        sent.update(req)
        return {"actions": np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (16, 1))}

    monkeypatch.setattr(vla, "connect", lambda *a, **k: call)
    c = vla.SmolVLAClient(cfg)
    img = np.zeros((4, 4, 3), np.uint8)
    out = c.act("right", "pick up the mug", img, img, np.eye(4), np.eye(4), 0.08, FrameMap(np.eye(4)))
    assert sent["task"] == expected
    assert sent["state"][9] == 0.0                            # fully open -> 0 (binary and continuous)
    assert out["T_rail_handtcp"].shape == (16, 4, 4)


def _pi05_cfg(**over):
    from rosdeploy.session import load_config
    cfg = load_config(os.path.join(ROOT, "ros_deploy/config/bare_vla_pi05_place_mug_cardbox.yaml"))
    cfg["vla"].update(over)
    return cfg


def _fake_pi05(monkeypatch, sent, actions):
    """Fake pi0.5 server: answers act requests only (no "cmd"), records the request."""
    import rosdeploy.vla as vla

    def call(req, timeout):
        assert "cmd" not in req                               # the pi0.5 server has no info / reset commands
        sent.update(req)
        return {"actions": actions, "latency_s": 0.01}
    monkeypatch.setattr(vla, "connect", lambda *a, **k: call)
    return vla


def test_pi05_client_world_request_and_reply(monkeypatch):
    """World-frame bare pi0.5: proprio = world TCP + continuous closedness, arm-prefixed prompt, no entry_pose; the
    reply's world targets come back unchanged; the factory picks Pi05Client from vla.kind."""
    sent = {}
    T_now = np.eye(4); T_now[:3, 3] = [0.1, 0.2, 0.9]
    A = np.tile([0.3, 0.1, 0.8, 1, 0, 0, 1, 0, 0, 0.9], (16, 1))
    vla = _fake_pi05(monkeypatch, sent, A)
    c = vla.make_vla_client(_pi05_cfg())
    assert isinstance(c, vla.Pi05Client) and c.info["verified"] is False
    img = np.zeros((4, 4, 3), np.uint8)
    out = c.act("right", "put the mug in the box", img, img, T_now, np.eye(4), 0.04, FrameMap(np.eye(4)))
    assert sent["instruction"] == "right arm: put the mug in the box"
    assert set(sent["images"]) == {"wrist", "head"} and "entry_pose" not in sent
    assert np.allclose(sent["proprio"][:3], [0.1, 0.2, 0.9]) and np.isclose(sent["proprio"][9], 0.5)  # half open
    assert np.allclose(out["T_W_rttcp"][0][:3, 3], [0.3, 0.1, 0.8])
    assert out["gripper_open"][0] == 0.0 and np.isclose(out["gripper_pred"][0], 0.9)   # 0.9 > 0.5 -> close
    c.reset("right", 0)                                       # no-op, sends nothing
    assert sent["instruction"] == "right arm: put the mug in the box"


def test_pi05_client_entry_frame_sends_entry_pose(monkeypatch):
    """Entry-frame pi0.5 (server --entry-relative): the handoff pose goes along; proprio and the reply stay world."""
    sent = {}
    T_entry = np.eye(4); T_entry[:3, 3] = [0.5, 0.0, 1.0]
    vla = _fake_pi05(monkeypatch, sent, np.tile([0.5, 0, 1.0, 1, 0, 0, 1, 0, 0, 0.0], (16, 1)))
    c = vla.make_vla_client(_pi05_cfg(frame="entry"))
    img = np.zeros((4, 4, 3), np.uint8)
    out = c.act("left", "x", img, img, np.eye(4), T_entry, 0.08, FrameMap(np.eye(4)))
    assert np.allclose(sent["entry_pose"][:3], [0.5, 0.0, 1.0]) and np.allclose(sent["proprio"][:3], 0.0)
    assert np.allclose(out["T_W_rttcp"][0][:3, 3], [0.5, 0, 1.0])  # not re-mapped by the entry pose


def test_pi05_client_needs_declared_contract(monkeypatch):
    """No server metadata: a missing vla.arm_prompt / frame / gripper_state is an error, not a silent default."""
    vla = _fake_pi05(monkeypatch, {}, np.zeros((16, 10)))
    with pytest.raises(ValueError, match="arm_prompt"):
        vla.Pi05Client(_pi05_cfg(arm_prompt=None))
    with pytest.raises(ValueError, match="kind"):
        vla.make_vla_client(_pi05_cfg(kind="xvla"))


# ------------------------------------------------------------------ ground-truth success (rosdeploy.success)
def _success_layout(yaw_deg=-90.0):
    """Box at (1, 2, 0.8) rotated about z, scale 0.2 (body x in [-0.103, 0.095], y in [-0.139, 0.140])."""
    import math
    h = math.radians(yaw_deg) / 2
    return {"world": {"cardbox_037_box": {"xyz": [1.0, 2.0, 0.8], "quat_wxyz": [math.cos(h), 0, 0, math.sin(h)],
                                          "scale": 0.2}}}


def _upright_q_xyzw():
    # mug model +y -> world +z: +90 deg about x (quaternion xyzw)
    import math
    return [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]


def test_success_mug_on_box_floor_upright_open():
    from rosdeploy.success import evaluate
    lay = _success_layout()
    floor_z = 0.8 - 0.189 * 0.2
    poses = [{"t": 0.0, "p": [1.3, 2.0, 0.741], "q_xyzw": _upright_q_xyzw()},
             {"t": 5.0, "p": [1.3, 2.0, 0.95], "q_xyzw": _upright_q_xyzw()},
             {"t": 9.0, "p": [1.01, 2.0, floor_z + 0.01], "q_xyzw": _upright_q_xyzw()}]
    r = evaluate(lay, poses, np.zeros(3), {"left": 0.07, "right": 0.07}, 0.064)
    assert r["success"] and r["inside_xy"] and r["on_floor"] and r["upright"] and r["lifted"]
    # a closed gripper fails the same pose
    assert not evaluate(lay, poses, np.zeros(3), {"left": 0.07, "right": 0.01}, 0.064)["success"]


def test_success_fails_outside_tipped_or_on_table():
    from rosdeploy.success import evaluate
    lay = _success_layout()
    q_up = _upright_q_xyzw()
    op = {"left": 0.07, "right": 0.07}
    start = {"t": 0.0, "p": [1.3, 2.0, 0.741], "q_xyzw": q_up}
    # still on the table next to the box: not inside, not on the floor, not lifted
    r = evaluate(lay, [start, dict(start, t=9.0)], np.zeros(3), op, 0.064)
    assert not r["success"] and not r["inside_xy"] and not r["lifted"]
    # inside the box but lying on its side (model +y horizontal)
    floor_z = 0.8 - 0.189 * 0.2
    r = evaluate(lay, [start, {"t": 9.0, "p": [1.0, 2.0, floor_z], "q_xyzw": [0, 0, 0, 1]}], np.zeros(3), op, 0.064)
    assert r["inside_xy"] and r["on_floor"] and not r["upright"] and not r["success"]
    # the box is rotated -90 deg about z: box x is world -y, so 0.12 m along world x (box -y) is still inside
    r = evaluate(lay, [start, {"t": 9.0, "p": [1.09, 2.0, floor_z], "q_xyzw": q_up}], np.zeros(3), op, 0.064)
    assert r["inside_xy"]
    r = evaluate(lay, [start, {"t": 9.0, "p": [1.0, 2.09, floor_z], "q_xyzw": q_up}], np.zeros(3), op, 0.064)
    assert not r["inside_xy"]                         # 0.09 along world y = box x, beyond 0.095 - 0.03


# ------------------------------------------------------------------ RViz TCP markers (rosdeploy.tcp_markers, no ROS)
def _chunk_T(H=6):
    """H hand_tcp waypoints 1 cm apart along x, identity rotation."""
    T = np.repeat(np.eye(4)[None], H, 0)
    T[:, 0, 3] = 0.01 * np.arange(H)
    return T


def test_tcp_marker_specs_executed_range_and_path():
    from rosdeploy.tcp_markers import gripper_closedness, marker_specs
    T = _chunk_T(6)
    fine = np.repeat(np.eye(4)[None], 25, 0)
    fine[:, 0, 3] = np.linspace(0, 0.03, 25)
    closed = gripper_closedness({"gripper_pred": np.array([-0.2, 0, 0.5, 1, 1.4, 1])})
    assert closed.min() == 0.0 and closed.max() == 1.0                 # clipped to [0, 1]
    S = {s["ns"]: s for s in marker_specs(T, first=1, n_exec=3, closed=closed, fine=fine, T_now=np.eye(4),
                                          label="q0", axis_len=0.03, path_stride=10)}
    assert set(S) == {"waypoints", "gripper", "path", "current", "jump", "label"}
    np.testing.assert_allclose(S["jump"]["points"], [[0, 0, 0], [0.01, 0, 0]])     # measured TCP -> waypoint 1
    wp = S["waypoints"]
    assert len(wp["points"]) == 6 * 6                                  # all 6 waypoints: 3 axes x 2 ends each
    assert (wp["colors"][:, 3] == 1.0).all()                           # all opaque
    np.testing.assert_allclose(wp["points"][5] - wp["points"][4], [0, 0, 0.03])   # z axis of waypoint 0
    g = {s["id"]: s for s in marker_specs(T, 1, 3, closed) if s["ns"] == "gripper"}
    np.testing.assert_allclose(g[0]["points"][:, 0], [0.01, 0.02, 0.03])          # executed 1..3, large spheres
    np.testing.assert_allclose(g[1]["points"][:, 0], [0.0, 0.04, 0.05])           # the rest, small
    np.testing.assert_allclose(g[0]["colors"][2, :3], [0.9, 0.1, 0.1])            # waypoint 3 closed = red
    assert [round(p[0], 4) for p in S["path"]["points"]] == [0.0, 0.0125, 0.025, 0.03]   # stride 10 + last
    np.testing.assert_allclose(S["label"]["points"][0], T[3, :3, 3] + [0, 0, 0.05])     # over the last executed


def test_tcp_marker_specs_binary_gripper_and_clamped_range():
    from rosdeploy.tcp_markers import gripper_closedness, marker_specs
    closed = gripper_closedness({"gripper_pred": None, "gripper_open": np.array([True, False, True])})
    assert closed.tolist() == [0.0, 1.0, 0.0]
    specs = marker_specs(_chunk_T(3), first=2, n_exec=16, closed=closed)
    assert {s["ns"] for s in specs} == {"waypoints", "gripper"}        # no path / current / label given
    g = {s["id"]: s for s in specs if s["ns"] == "gripper"}
    assert len(g[0]["points"]) == 1 and len(g[1]["points"]) == 2       # executed range clamped to the chunk
