"""Stage 2 of demonstration segmentation: event-based fine decomposition (method: docs/event_base_segment.md).

Input per arm: TCP trajectory, gripper aperture, and (when observed) gripper-object surface distance, contact
probability and the target object's pose/support state. Output per arm: frame-level primitives

    idle | approach | grasp | lift | transport | place | release | retreat | push | touch | unknown

grouped into two phases, ``transit`` (free-space motion: idle/approach/retreat, the planner's part) and
``manipulation`` (interaction with the object, the VLA's part), each with a confidence and the evidence used.
Stage 1 coarse actions are then refined: their boundaries snap to the matching event spans, their arm is checked
against the evidence, and interactions no coarse action explains are listed.

Conventions: frames are indices on the data timebase; ``t`` holds the data time of each frame (may repeat when a
recorder saves the same instant twice). Positions in metres (world), rotations as matrices. Aperture is normalised,
1 = fully open. Missing evidence is NaN / None and lowers confidence; it is never filled in. Numpy + scipy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PRIMITIVES = ("idle", "move", "approach", "grasp", "lift", "transport", "place", "release", "retreat", "push",
              "touch", "unknown")
TRANSIT = ("idle", "move", "approach", "retreat")
PHASE = {**{k: "transit" for k in TRANSIT}, **{k: "manipulation" for k in PRIMITIVES if k not in TRANSIT}}
PHASE["unknown"] = "unknown"

# Stage 1 action -> (first, last) primitive of the matching span inside one interaction
ACTION_SPANS = {"pick_up": ("grasp", "lift"), "lift": ("lift", "lift"),
                "place": ("transport", "release"), "hang": ("transport", "release"),
                "insert": ("transport", "release"), "stack": ("transport", "release"),
                "push": ("push", "push"), "pull": ("push", "push"), "slide": ("push", "push"),
                "press": ("touch", "push"), "open": ("push", "push"), "close": ("push", "push"),
                "wipe": ("push", "push"), "flip": ("push", "push")}
PLACE_LIKE = ("place", "hang", "insert", "stack")
PUSH_LIKE = ("push", "pull", "slide", "press", "open", "close", "wipe", "flip")


@dataclass
class EventParams:
    contact_on: float = 0.6          # contact probability hysteresis (switch on >= on, off <= off)
    contact_off: float = 0.4
    persist_on: int = 2              # consecutive frames needed to switch contact on / off
    persist_off: int = 2
    d_near: float = 0.003            # distance -> contact probability: 1 at <= d_near, 0 at >= d_far (m)
    d_far: float = 0.015
    grip_closed: float = 0.45        # aperture hysteresis: closed below, open again above grip_open
    grip_open: float = 0.55
    empty_margin: float = 0.03       # measured aperture within this of the empty closure = closed on nothing
    open_delta: float = 0.05         # aperture rise above its holding minimum = release onset
    lift_dz: float = 0.01            # object this far above its grasp height = off support (no support signal)
    lift_height: float = 0.03        # lift ends once the object rose this much
    place_radius: float = 0.05       # place = held object within this of its release position (m)
    move_eps: float = 0.003          # object displacement over +-window frames = moving (m)
    rot_eps: float = 0.05            # object rotation over +-window frames = rotating (rad)
    rigid_dp: float = 0.005          # EE-object relative drift over +-window: rigid if below both
    rigid_dr: float = 0.087
    idle_eps: float = 0.002          # TCP displacement over +-window below this = idle (m)
    window: int = 2
    pre_frames: int = 5              # entry frame = manipulation onset - pre_frames
    unknown_conf: float = 0.3        # segments with lower confidence are labelled unknown
    match_margin: int = 15           # frames a coarse window is widened by when matching spans
    rot_net: float = 0.26            # a rotation episode needs this net object rotation (rad, ~15 deg)
    skip_cost: float = 150.0         # alignment cost (frames) of leaving a coarse action unmatched (>= T/2 used)
    arm_cost: float = 60.0           # alignment cost (frames) of moving a coarse action to another arm
    type_cost: float = 60.0          # ... of a place/hang whose end state contradicts the action
    object_cost: float = 60.0        # ... of a span on another object than the Stage 1 object maps to
    grip_vel: float = 0.005          # per-frame aperture change that counts as closing / opening
    event_gap: int = 10              # a closing ending <= this many frames before contact belongs to the grasp
    grasp_zone: float = 0.05         # ... and only if the gripper is this close to the object when it starts (m)
    # reliability caps of the evidence sources
    cap: Dict[str, float] = field(default_factory=lambda: {
        "sim_contact": 1.0, "estimated_contact": 0.8, "distance": 0.8, "none": 0.0,
        "measured_gripper": 1.0, "commanded_gripper": 0.7,
        "object_pose": 1.0, "object_cloud": 0.8, "ee_proxy": 0.5, "no_object": 0.3})


@dataclass
class ArmSignals:
    arm: str
    t: np.ndarray                        # (T,) data time (s)
    ee_pos: np.ndarray                   # (T, 3) TCP position, world (m)
    aperture: np.ndarray                 # (T,) normalised gripper opening, 1 = open
    gripper_source: str = "commanded"    # "measured" | "commanded"
    closed_empty: Optional[float] = None # normalised aperture of an empty full closure (measured only)
    distance: Optional[np.ndarray] = None    # (T,) gripper geometry <-> object surface (m), NaN = missing
    contact: Optional[np.ndarray] = None     # (T,) contact probability in [0, 1], NaN = missing
    contact_source: str = "sim_contact"      # "sim_contact" | "estimated_contact"
    ee_rot: Optional[np.ndarray] = None      # (T, 3, 3)
    gripper_command: Optional[np.ndarray] = None  # (T,) commanded opening in [0, 1] (1 = open), when recorded


@dataclass
class ObjectSignals:
    name: str
    pos: Optional[np.ndarray] = None             # (T, 3) world (m)
    rot: Optional[np.ndarray] = None             # (T, 3, 3)
    support_contact: Optional[np.ndarray] = None # (T,) object-support contact probability (table, ...)
    target_contact: Optional[np.ndarray] = None  # (T,) object-target contact probability (rack, ...), not support
    pos_source: str = "object_pose"              # "object_pose" (tracked pose) | "object_cloud" (partial-view centroid)


# ---------------------------------------------------------------------------------------------- primitives

def hysteresis(p: np.ndarray, on: float, off: float, n_on: int = 1, n_off: int = 1, init: bool = False) -> np.ndarray:
    """Schmitt trigger with persistence: switches on at the first of ``n_on`` consecutive frames with p >= on and
    off at the first of ``n_off`` consecutive frames with p <= off. NaN frames never trigger a switch."""
    p = np.asarray(p, float)
    T = len(p)
    hi, lo = p >= on, p <= off  # NaN -> False for both
    out, state = np.zeros(T, bool), bool(init)
    for t in range(T):
        if not state and t + n_on <= T and hi[t:t + n_on].all():
            state = True
        elif state and t + n_off <= T and lo[t:t + n_off].all():
            state = False
        out[t] = state
    return out


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Inclusive [start, end] runs of True."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return [(int(s), int(e) - 1) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def label_runs(labels: Sequence[str]) -> List[Tuple[str, int, int]]:
    out = []
    for i, l in enumerate(labels):
        if out and out[-1][0] == l:
            out[-1][2] = i
        else:
            out.append([l, i, i])
    return [tuple(r) for r in out]


def gripper_events(g: np.ndarray, vel: float, min_change: float, gap: int = 2) -> Dict[str, List[Tuple[int, int]]]:
    """Closing / opening events of the aperture: runs of per-frame change beyond ``vel`` (gaps <= ``gap`` frames, e.g.
    repeated frames, bridged) whose total change exceeds ``min_change``. A run [s, e] has s = first frame showing the
    change and e = first frame at the new level."""
    g = np.asarray(g, float)
    dg = np.diff(g)
    out = {}
    for name, m in (("closing", dg < -vel), ("opening", dg > vel)):
        rr = []
        for s, e in runs(m):
            if rr and s - rr[-1][1] <= gap:
                rr[-1] = (rr[-1][0], e)
            else:
                rr.append((s, e))
        out[name] = [(s + 1, e + 1) for s, e in rr if abs(g[e + 1] - g[s]) >= min_change]
    return out


def rotation_episodes(R: np.ndarray, p: EventParams) -> np.ndarray:
    """Frames of sustained object rotation: windowed angular change > rot_eps, runs bridged over event_gap frames,
    kept only when the orientation changes by >= rot_net across the run."""
    from ..geometry.rotations import geodesic_angle
    fast = _window_angle(R, p.window) > p.rot_eps
    out = np.zeros(len(R), bool)
    merged = []
    for a_, b_ in runs(fast):
        if merged and a_ - merged[-1][1] <= p.event_gap:
            merged[-1][1] = b_
        else:
            merged.append([a_, b_])
    for a_, b_ in merged:
        if np.max(np.asarray(geodesic_angle(R[a_][None], R[a_:b_ + 1]))) >= p.rot_net:
            out[a_:b_ + 1] = True
    return out


def distance_probability(d: np.ndarray, d_near: float, d_far: float) -> np.ndarray:
    d = np.asarray(d, float)
    return np.clip((d_far - d) / (d_far - d_near), 0.0, 1.0)  # NaN stays NaN


def _window_change(x: np.ndarray, w: int) -> np.ndarray:
    """|x[t+w] - x[t-w]| (clamped at the ends) for (T, k) arrays."""
    T = len(x)
    a, b = np.clip(np.arange(T) - w, 0, T - 1), np.clip(np.arange(T) + w, 0, T - 1)
    return np.linalg.norm(x[b] - x[a], axis=-1)


def _window_angle(R: np.ndarray, w: int) -> np.ndarray:
    from ..geometry.rotations import geodesic_angle
    T = len(R)
    a, b = np.clip(np.arange(T) - w, 0, T - 1), np.clip(np.arange(T) + w, 0, T - 1)
    return np.asarray(geodesic_angle(R[a], R[b]), float).reshape(T)


def gripper_object_distance(gripper_points: Dict[str, np.ndarray], link_T: Dict[str, np.ndarray],
                            object_points: np.ndarray, object_T: np.ndarray) -> np.ndarray:
    """Minimum distance per frame between the transformed gripper geometry (surface points of every gripper link,
    each in its link frame, posed by ``link_T[name]`` (T, 4, 4)) and the object surface (points in the object frame,
    posed by ``object_T`` (T, 4, 4)). Point-sampled: error up to the sampling spacing."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(object_points, float))
    T = len(object_T)
    out = np.full(T, np.nan)
    for t in range(T):
        Ro, po = object_T[t][:3, :3], object_T[t][:3, 3]
        best = np.inf
        for name, P in gripper_points.items():
            Tl = link_T[name][t]
            pw = P @ Tl[:3, :3].T + Tl[:3, 3]
            d, _ = tree.query((pw - po) @ Ro, k=1)
            best = min(best, float(d.min()))
        out[t] = best
    return out


# ---------------------------------------------------------------------------------------------- per arm

@dataclass
class ArmResult:
    arm: str
    t: np.ndarray
    object: Optional[str]                      # the target object when there is exactly one
    labels: List[str]
    segments: List[Dict[str, Any]]
    entries: List[Dict[str, Any]]
    signals: Dict[str, Any]
    sources: Dict[str, str]
    masks: Dict[str, np.ndarray] = field(repr=False, default_factory=dict)            # union over objects
    owner: List[Optional[str]] = field(repr=False, default_factory=list)             # object of each frame
    object_masks: Dict[str, Dict[str, np.ndarray]] = field(repr=False, default_factory=dict)


def _contact_evidence(arm: ArmSignals, p: EventParams):
    """(probability (T,), source, margin (T,) in [0, 1]) from the contact signal, else the distance, else nothing."""
    T = len(arm.t)
    prob = np.full(T, np.nan)
    src = "none"
    if arm.contact is not None:
        prob, src = np.asarray(arm.contact, float).copy(), arm.contact_source
    if arm.distance is not None:
        dp = distance_probability(arm.distance, p.d_near, p.d_far)
        fill = np.isnan(prob)
        if src == "none":
            src = "distance"
        prob[fill] = dp[fill]
        cap = np.where(fill, p.cap["distance"], p.cap[src])
    else:
        cap = np.full(T, p.cap[src])
    margin = np.nan_to_num(np.abs(2 * prob - 1), nan=0.0) * cap
    return prob, src, margin


def _object_interactions(arm: ArmSignals, obj: Optional[ObjectSignals], p: EventParams, g: np.ndarray,
                         closed: np.ndarray, on_object: np.ndarray, ev: Dict[str, List[Tuple[int, int]]]) -> Dict:
    """Steps 1-5 of docs/event_base_segment.md for one arm and one object: evidence, states, and the labelled
    interaction intervals [s0, e0] (grasp ... release, push, touch) with this object."""
    T = len(arm.t)
    w = p.window
    prob, csrc, cmargin = _contact_evidence(arm, p)
    contact = hysteresis(prob, p.contact_on, p.contact_off, p.persist_on, p.persist_off)
    holding = contact & closed & on_object
    if obj is not None and obj.pos is not None:
        opos, osrc = np.asarray(obj.pos, float), obj.pos_source
    else:
        opos, osrc = None, "no_object"
    moving = _window_change(opos, w) > p.move_eps if opos is not None else None  # NaN (unseen) -> not moving
    rotating = rotation_episodes(np.asarray(obj.rot, float), p) if (obj is not None and obj.rot is not None) else None
    rigid = None
    if opos is not None and arm.ee_rot is not None:
        rel = np.einsum("tji,tj->ti", arm.ee_rot, opos - arm.ee_pos)  # object position in the TCP frame
        rigid = _window_change(rel, w) < p.rigid_dp
    support = (hysteresis(obj.support_contact, p.contact_on, p.contact_off, p.persist_on, p.persist_off)
               if obj is not None and obj.support_contact is not None else None)
    target = (hysteresis(obj.target_contact, p.contact_on, p.contact_off, p.persist_on, p.persist_off)
              if obj is not None and obj.target_contact is not None else None)
    lab = np.array([None] * T, dtype=object)
    intervals, prev_end = [], -1
    def closing_for(c0, c1, prev_end):
        """Closing runs that belong to this contact: they start after the previous interaction, no later than the
        contact ends, end at most event_gap frames before it starts, and begin near the object when that is known."""
        out_ = []
        for a_, b_ in ev["closing"]:
            near_obj = arm.distance is None or not np.isfinite(arm.distance[a_ - 1]) or arm.distance[a_ - 1] <= p.grasp_zone
            if prev_end < a_ <= c1 + 1 and b_ >= c0 - p.event_gap and near_obj:
                out_.append((a_, b_))
        return out_

    for c0, c1 in runs(contact):
        held = np.flatnonzero(holding[c0:c1 + 1]) + c0
        cl = closing_for(c0, c1, prev_end)
        if len(held) == 0 or not cl:  # no closed grasp, or a gripper closed beforehand (pressing): non-prehensile
            mv = moving[c0:c1 + 1].any() if moving is not None else False
            lab[c0:c1 + 1] = "push" if mv else "touch"
            intervals.append({"s0": c0, "e0": c1, "priority": 0})
            prev_end = c1
            continue
        h0, h1 = int(held[0]), int(held[-1])
        kmin = h0 + int(np.argmin(g[h0:h1 + 1]))  # gripper fully closed on the object
        # closing that leads into this contact (fingers often close before they touch)
        s0 = min([c0] + [a_ for a_, b_ in cl if a_ <= c0 + 1])
        # opening that ends the hold, possibly continuing after the fingers lose contact
        op = [(a_, b_) for a_, b_ in ev["opening"] if kmin < a_ <= c1 + p.event_gap]
        rel_on, e0 = (min(op[0][0], h1 + 1), max(c1, op[0][1])) if op else (h1 + 1, c1)
        lab[s0:rel_on] = "grasp"
        lab[rel_on:e0 + 1] = "release"
        intervals.append({"s0": s0, "e0": e0, "priority": len(held)})
        prev_end = e0
        # vertical / transport structure of the held part
        z = opos[:, 2] if opos is not None else arm.ee_pos[:, 2]
        z0 = z[c0] if np.isfinite(z[c0]) else (np.nanmean(z[c0:c0 + 5]) if np.isfinite(z[c0:c0 + 5]).any() else np.nan)
        off = ~support if support is not None else z > z0 + p.lift_dz
        lo = [t for t in range(c0, rel_on) if off[t] and holding[t]]
        if not lo:
            continue
        liftoff = lo[0]
        rise = np.flatnonzero(z[liftoff:rel_on] - z0 >= p.lift_height)
        lift_end = liftoff + int(rise[0]) if len(rise) else rel_on
        pos_src = opos if opos is not None else arm.ee_pos
        if op:  # place = the final stretch that stays near the release position
            final = pos_src[rel_on - 1]
            near = np.linalg.norm(pos_src[lift_end:rel_on] - final, axis=1) <= p.place_radius
            k = len(near)
            while k > 0 and near[k - 1]:
                k -= 1
            place_start = lift_end + k
        else:  # never released (e.g. the demo ends holding it): no place
            place_start = rel_on
        lab[liftoff:lift_end] = "lift"
        lab[lift_end:place_start] = "transport"
        lab[max(place_start, lift_end):rel_on] = "place"
    for iv in intervals:
        iv["labels"] = lab[iv["s0"]:iv["e0"] + 1].copy()
    masks = {"contact": contact, "holding": holding, "contact_prob": prob}
    for k, v in (("object_moving", moving), ("object_rotating", rotating), ("object_supported", support),
                 ("object_on_target", target), ("rigid", rigid)):
        if v is not None:
            masks[k] = v
    return {"intervals": intervals, "masks": masks, "cmargin": cmargin, "csrc": csrc, "osrc": osrc,
            "proxy": opos is None, "distance": arm.distance,
            "available": {"distance": arm.distance is not None, "contact": arm.contact is not None,
                          "object_pose": opos is not None, "object_rotation": rotating is not None,
                          "support_contact": support is not None, "target_contact": target is not None,
                          "relative_pose": rigid is not None}}


def label_arm(arm: ArmSignals, obj: Optional[ObjectSignals] = None, params: Optional[EventParams] = None) -> ArmResult:
    """One target object: ``arm.distance`` / ``arm.contact`` refer to ``obj``."""
    name = obj.name if obj is not None else "object"
    res = label_arm_multi(arm, {name: (obj, arm.distance, arm.contact)}, params)
    res.object = obj.name if obj is not None else None
    return res


def label_arm_multi(arm: ArmSignals, objects: Dict[str, Tuple[Optional[ObjectSignals], Optional[np.ndarray],
                                                                  Optional[np.ndarray]]],
                    params: Optional[EventParams] = None) -> ArmResult:
    """Steps 1-8 for one arm against several candidate objects. ``objects[name] = (object signals, gripper-object
    distance, gripper-object contact)``. Each object's interactions are found independently; where two overlap,
    the one with more held frames wins (painted last). Free motion, confidence and entries use the merged result,
    and every segment records its object (approach: the next one, retreat: the previous one)."""
    from dataclasses import replace
    p = params or EventParams()
    T = len(arm.t)
    w = p.window
    g = np.asarray(arm.aperture, float)
    gsrc = "measured_gripper" if arm.gripper_source == "measured" else "commanded_gripper"
    ev = gripper_events(g, p.grip_vel, p.open_delta)
    cmd = None if arm.gripper_command is None else np.asarray(arm.gripper_command, float)
    from_cmd = set()
    if cmd is not None:  # fingers stopped early by a wide object barely change the measured opening: also use the
        evc = gripper_events(cmd, p.grip_vel, p.open_delta)  # command's closing / opening runs
        for kind in ("closing", "opening"):
            for a_, b_ in evc[kind]:
                if not any(a_ <= y and x <= b_ + p.event_gap for x, y in ev[kind]):
                    ev[kind].append((a_, b_))
                    from_cmd.add((kind, a_, b_))
            ev[kind].sort()
    # closed: below the absolute threshold, or between a closing event and the next opening (fingers stopped by a
    # wide object such as a block or a shoe never reach the threshold)
    closed = hysteresis(1 - g, 1 - p.grip_closed, 1 - p.grip_open, 1, 1)
    strength = np.clip(np.abs(2 * g - 1) * 2, 0, 1)
    def change(kind, a_, b_):
        """Normalised size of a closing / opening run, from the signal it was found on."""
        if ("closing" if kind == "closing" else "opening", a_, b_) in from_cmd:
            return float(np.clip(abs(cmd[b_] - cmd[max(a_ - 1, 0)]) / (2 * p.open_delta), 0, 1)) * \
                p.cap["commanded_gripper"] / p.cap[gsrc]
        return float(np.clip(abs(g[b_] - g[max(a_ - 1, 0)]) / (2 * p.open_delta), 0, 1))
    for a_, b_ in ev["closing"]:
        nxt = min([o for o, _ in ev["opening"] if o > b_] + [T])
        closed[b_:nxt] = True
        strength[b_:nxt] = np.maximum(strength[b_:nxt], change("closing", a_, b_))
    gmargin = strength * p.cap[gsrc]
    on_object = (g > arm.closed_empty + p.empty_margin) if (arm.gripper_source == "measured"
                                                            and arm.closed_empty is not None) else np.ones(T, bool)
    per = {n: _object_interactions(replace(arm, distance=d, contact=c), o, p, g, closed, on_object, ev)
           for n, (o, d, c) in objects.items()}

    labels = np.array(["unknown"] * T, dtype=object)
    owner: List[Optional[str]] = [None] * T
    inter = np.zeros(T, bool)
    for _, name, iv in sorted(((iv["priority"], n, iv) for n, r in per.items() for iv in r["intervals"]),
                              key=lambda x: x[0]):
        labels[iv["s0"]:iv["e0"] + 1] = iv["labels"]
        owner[iv["s0"]:iv["e0"] + 1] = [name] * (iv["e0"] - iv["s0"] + 1)
        inter[iv["s0"]:iv["e0"] + 1] = True
    min_margin = np.min([r["cmargin"] for r in per.values()], axis=0)  # free frames: no contact with any object
    cmargin = np.array([per[o]["cmargin"][t] if o is not None else min_margin[t] for t, o in enumerate(owner)])

    # step 6: free motion between interactions
    ee_still = _window_change(arm.ee_pos, w) < p.idle_eps
    for s, e in runs(~inter):
        prev_inter, next_inter = s > 0, e < T - 1
        seg = np.arange(s, e + 1)
        if prev_inter and next_inter:
            dp_, dn_ = per[owner[s - 1]]["distance"], per[owner[e + 1]]["distance"]
            if dp_ is not None and dn_ is not None and np.isfinite(dp_[seg]).any() and np.isfinite(dn_[seg]).any():
                far = np.fmin(dp_[seg], dn_[seg])  # farthest from both objects (the same one: its distance)
                split = s + int(np.nanargmax(far))
            else:  # farthest from both contact positions
                far = np.minimum(np.linalg.norm(arm.ee_pos[seg] - arm.ee_pos[s - 1], axis=1),
                                 np.linalg.norm(arm.ee_pos[seg] - arm.ee_pos[e + 1], axis=1))
                split = s + int(np.argmax(far))
            labels[s:split] = "retreat"
            labels[split:e + 1] = "approach"
            owner[s:split] = [owner[s - 1]] * (split - s)
            owner[split:e + 1] = [owner[e + 1]] * (e + 1 - split)
        elif next_inter:
            labels[s:e + 1] = "approach"
            owner[s:e + 1] = [owner[e + 1]] * (e + 1 - s)
        elif prev_inter:
            labels[s:e + 1] = "retreat"
            owner[s:e + 1] = [owner[s - 1]] * (e + 1 - s)
        else:  # no interaction in the whole episode: free motion toward nothing; needs contact evidence like approach
            labels[s:e + 1] = "move"
        k = s  # still frames at the edges of free motion are idle
        while k <= e and ee_still[k] and labels[k] in ("approach", "move", "idle") and not prev_inter:
            labels[k], owner[k] = "idle", None
            k += 1
        k = e
        while k >= s and ee_still[k] and labels[k] in ("retreat", "approach", "move", "idle") and not next_inter:
            labels[k], owner[k] = "idle", None
            k -= 1

    # step 7: confidence per segment; low confidence -> unknown
    need = {"approach": ("contact",), "retreat": ("contact",), "move": ("contact",), "idle": (),
            "grasp": ("contact", "gripper"), "release": ("contact", "gripper"),
            "lift": ("contact", "gripper", "object"), "transport": ("contact", "gripper", "object"),
            "place": ("contact", "gripper", "object"), "push": ("contact", "object"), "touch": ("contact",)}
    segments = []
    runs_ = []
    for t in range(T):  # segments: equal label and equal object
        if runs_ and runs_[-1][0] == labels[t] and runs_[-1][1] == owner[t]:
            runs_[-1][3] = t
        else:
            runs_.append([labels[t], owner[t], t, t])
    for lab, ob, s, e in runs_:
        r = per[ob] if ob is not None else None
        parts = [cmargin[s:e + 1].mean()] if "contact" in need.get(lab, ()) else []
        if "gripper" in need.get(lab, ()):
            if lab in ("grasp", "release"):  # the event itself: closing / opening runs that start in the segment
                kind = "closing" if lab == "grasp" else "opening"
                parts.append(min(1.0, sum(change(kind, a_, b_) for a_, b_ in ev[kind] if s <= a_ <= e + 1)) * p.cap[gsrc])
            else:  # held: how clearly closed
                parts.append(gmargin[s:e + 1].mean())
        if "object" in need.get(lab, ()) and r is not None:
            parts.append(max(p.cap[r["osrc"]], p.cap["ee_proxy"]) if r["proxy"] else p.cap[r["osrc"]])
        conf = float(min(parts)) if parts else 1.0
        final = lab if conf >= p.unknown_conf else "unknown"
        evd = {"contact_source": r["csrc"] if r else per[next(iter(per))]["csrc"], "gripper_source": gsrc,
               "object_source": (("ee_proxy" if r["proxy"] else r["osrc"]) if r else None)}
        if r is not None and "rigid" in r["masks"] and final in ("lift", "transport", "place"):
            evd["rigid_fraction"] = round(float(r["masks"]["rigid"][s:e + 1].mean()), 3)
        if r is not None and "object_rotating" in r["masks"] and final in ("grasp", "lift", "transport", "place"):
            evd["rotating_fraction"] = round(float(r["masks"]["object_rotating"][s:e + 1].mean()), 3)
        segments.append({"label": final, "candidate": lab, "phase": PHASE[final], "object": ob,
                         "start_frame": s, "end_frame": e, "start_time_s": float(arm.t[s]),
                         "end_time_s": float(arm.t[e]), "confidence": round(conf, 3), "evidence": evd})
        labels[s:e + 1] = final
    # step 8: entries: onset of every manipulation run, pre_frames earlier, never inside the previous one
    entries, prev_end = [], -1
    manip = np.array([PHASE.get(l) == "manipulation" for l in labels])
    for s, e in runs(manip):
        ef = max(prev_end + 1, s - p.pre_frames)
        entries.append({"manipulation_start_frame": s, "manipulation_end_frame": e, "object": owner[s],
                        "entry_frame": ef, "entry_time_s": float(arm.t[ef])})
        prev_end = e
    probs = np.array([r["masks"]["contact_prob"] for r in per.values()])
    masks = {"contact": np.any([r["masks"]["contact"] for r in per.values()], axis=0),
             "closed": closed, "holding": np.any([r["masks"]["holding"] for r in per.values()], axis=0),
             "contact_prob": np.where(np.isnan(probs).all(0), np.nan, np.nanmax(np.nan_to_num(probs, nan=-1), 0))}
    if len(per) == 1:  # single object: its masks at top level as well
        masks.update({k: v for k, v in next(iter(per.values()))["masks"].items() if k not in masks})
    single = next(iter(per.values()))
    return ArmResult(arm.arm, np.asarray(arm.t, float), next(iter(objects)) if len(objects) == 1 else None,
                     list(labels), segments, entries,
                     {"available": single["available"] if len(per) == 1 else {n: r["available"] for n, r in per.items()}},
                     {"contact": single["csrc"], "gripper": gsrc, "object": single["osrc"]}, masks, owner,
                     {n: r["masks"] for n, r in per.items()})


def object_states(obj: ObjectSignals, params: Optional[EventParams] = None,
                  held: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Object-state intervals supported by the observations: supported / on_target / held / free_moving /
    resting_elsewhere, plus rotating; 'unknown' where nothing decides."""
    p = params or EventParams()
    if obj.pos is None and obj.support_contact is None and obj.target_contact is None:
        return []
    T = len(obj.pos) if obj.pos is not None else len(obj.support_contact)
    sup = hysteresis(obj.support_contact, p.contact_on, p.contact_off, p.persist_on, p.persist_off) \
        if obj.support_contact is not None else None
    tgt = hysteresis(obj.target_contact, p.contact_on, p.contact_off, p.persist_on, p.persist_off) \
        if obj.target_contact is not None else None
    mov = _window_change(np.asarray(obj.pos, float), p.window) > p.move_eps if obj.pos is not None else None
    st = []
    for t in range(T):
        if held is not None and held[t]:
            s = "held"
        elif tgt is not None and tgt[t] and (sup is None or not sup[t]):
            s = "on_target"
        elif sup is not None and sup[t]:
            s = "supported"
        elif mov is not None and mov[t]:
            s = "free_moving"
        elif mov is not None:
            s = "resting_elsewhere"
        else:
            s = "unknown"
        st.append(s)
    out = [{"state": s, "start_frame": a, "end_frame": b} for s, a, b in label_runs(st)]
    if obj.rot is not None:
        for a, b in runs(rotation_episodes(np.asarray(obj.rot, float), p)):
            out.append({"state": "rotating", "start_frame": a, "end_frame": b})
    return out


# ---------------------------------------------------------------------------------------------- coarse refinement

def _spans(res: ArmResult, kind: str) -> List[Tuple[int, int, List[Dict], Optional[str]]]:
    """Candidate (start, end, segments, object) spans for a Stage 1 action kind on one arm. One interaction = a
    maximal run of manipulation segments with the same object."""
    segs = res.segments
    if kind == "rotate":
        out = []
        for ob, m in res.object_masks.items():
            if "object_rotating" not in m:
                continue
            for s_, e_ in runs(m["object_rotating"] & m["holding"]):
                out.append((s_, e_, [g for g in segs if g["end_frame"] >= s_ and g["start_frame"] <= e_], ob))
        return out
    if kind == "handover":
        return []
    first, last = ACTION_SPANS[kind]
    groups, cur = [], []
    for g in segs:
        manip = g["phase"] == "manipulation" or (g["label"] == "unknown" and PHASE.get(g["candidate"]) == "manipulation")
        if manip and cur and g["object"] != cur[-1]["object"]:
            groups.append(cur)
            cur = []
        if manip:
            cur.append(g)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out = []
    for grp in groups:
        cands = [g["candidate"] for g in grp]
        if kind in PLACE_LIKE:
            starts = [i for i, c in enumerate(cands) if c in ("transport", "place")]
            ends = [i for i, c in enumerate(cands) if c == "release"]
        elif kind in PUSH_LIKE:  # articulated / non-prehensile: the whole interaction, grasped handle or not
            starts, ends = [0], [len(cands) - 1]
        else:
            starts = [i for i, c in enumerate(cands) if c == first]
            ends = [i for i, c in enumerate(cands) if c == last]
        if starts and ends and ends[-1] >= starts[0]:
            i0, i1 = starts[0], ends[-1] if kind in PLACE_LIKE else max(e for e in ends if e >= starts[0])
            sel = grp[i0:i1 + 1]
            out.append((sel[0]["start_frame"], sel[-1]["end_frame"], sel, grp[0]["object"]))
    return out


def _end_state(res: ArmResult, e: int, p: EventParams, obj: Optional[str] = None) -> str:
    m = res.object_masks.get(obj) if obj is not None else res.masks
    m = m if m is not None else res.masks
    tgt, sup = m.get("object_on_target"), m.get("object_supported")
    k = min(e + p.window + 1, len(res.labels) - 1)
    if tgt is not None and tgt[k] and not (sup is not None and sup[k]):
        return "on_target"
    return "supported" if sup is not None and sup[k] else "unknown"


def match_object(text: Optional[str], actor_tokens: Dict[str, set]) -> Optional[str]:
    """Actor whose descriptor tokens (attribute / entity name parts, colour) overlap a Stage 1 object description
    most; None when nothing overlaps or the best overlap is tied (e.g. "shoe" vs left_shoe / right_shoe)."""
    if not text or not actor_tokens:
        return None
    import re as _re
    words = set(_re.findall(r"[a-z]+", text.lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}
    scores = sorted(((len(words & toks), name) for name, toks in actor_tokens.items()), reverse=True)
    if not scores or scores[0][0] == 0 or (len(scores) > 1 and scores[1][0] == scores[0][0]):
        return None
    return scores[0][1]


def refine_coarse(coarse_actions: Sequence[Dict[str, Any]], arms: Dict[str, ArmResult],
                  frame_of: Any = None, params: Optional[EventParams] = None,
                  actor_tokens: Optional[Dict[str, set]] = None) -> Dict[str, Any]:
    """Align Stage 1 actions to event spans of compatible type, any arm: minimum-cost one-to-one assignment, each
    span used at most once, each coarse action matched or skipped. Costs, in frames: mean boundary
    distance to the coarse interval, + arm_cost when the arm differs from the stated one, + type_cost when a
    place/hang ends in the contradicting object state, + object_cost when the Stage 1 object maps (``actor_tokens``)
    to another actor than the span's; skipping a coarse action costs max(skip_cost, T/2) and leaves it
    'unverified' with its coarse times. ``coarse_actions`` use approx_start_frame / approx_end_frame on the data frame
    index (``frame_of`` maps Stage 1 frames when they differ).
    Returns {"actions": [...], "unexplained": [...], "cooperative": [...]}."""
    p = params or EventParams()
    fmap = frame_of or (lambda f: f)
    T = len(next(iter(arms.values())).labels)
    skip = max(p.skip_cost, T / 2)
    kinds = sorted({a["action"] for a in coarse_actions if a["action"] in ACTION_SPANS or a["action"] == "rotate"})
    spans = {}  # (arm, s, e) -> {"arm", "s", "e", "sel", "kinds"}
    for arm, res in arms.items():
        for kind in kinds:
            for s_, e_, sel, ob in _spans(res, kind):
                sp = spans.setdefault((arm, s_, e_, ob), {"arm": arm, "s": s_, "e": e_, "sel": sel, "kinds": set(),
                                                          "object": ob, "end_state": _end_state(res, e_, p, ob)})
                sp["kinds"].add(kind)
    order = sorted(spans.values(), key=lambda x: (x["s"] + x["e"]) / 2)
    recs = []
    for a in coarse_actions:
        cs = None if a.get("approx_start_frame") is None else int(fmap(a["approx_start_frame"]))
        ce = None if a.get("approx_end_frame") is None else int(fmap(a["approx_end_frame"]))
        recs.append({"id": a["id"], "action": a["action"], "coarse_arm": a.get("active_arm"),
                     "object": a.get("manipulated_object"), "coarse_start_frame": cs, "coarse_end_frame": ce,
                     "coarse_object_actor": match_object(a.get("manipulated_object"), actor_tokens or {})})

    def cost(r, sp):
        if r["action"] not in sp["kinds"]:
            return None
        c = 0.0 if r["coarse_start_frame"] is None or r["coarse_end_frame"] is None else \
            (abs(sp["s"] - r["coarse_start_frame"]) + abs(sp["e"] - r["coarse_end_frame"])) / 2
        if r["coarse_arm"] in arms and sp["arm"] != r["coarse_arm"]:
            c += p.arm_cost
        if r["action"] in ("hang", "insert") and sp["end_state"] == "supported":  # a place may end in a container
            c += p.type_cost
        if r["coarse_object_actor"] is not None and sp["object"] is not None and r["coarse_object_actor"] != sp["object"]:
            c += p.object_cost
        return c

    # minimum-cost one-to-one assignment with a skip option per coarse action (Hungarian method). Time distance
    # already encodes order; an explicit order constraint mis-assigns simultaneous actions of two arms, whose span
    # order is arbitrary. Order inversions are reported instead.
    from scipy.optimize import linear_sum_assignment
    n, m = len(recs), len(order)
    BIG = 1e9
    C = np.full((n, m + n), BIG)
    for i, r in enumerate(recs):
        for k, sp in enumerate(order):
            c = cost(r, sp)
            if c is not None:
                C[i, k] = c
        C[i, m + i] = skip
    rows, cols = linear_sum_assignment(C) if n else ([], [])
    match = [None] * n
    for i, k in zip(rows, cols):
        if k < m and C[i, k] < BIG:
            match[i] = int(k)
    out = []
    for r, k in zip(recs, match):
        if r["action"] not in ACTION_SPANS and r["action"] != "rotate":
            out.append({**r, "status": "unsupported_action", "arm": r["coarse_arm"], "confidence": 0.0})
            continue
        if k is None:
            out.append({**r, "status": "unverified", "arm": r["coarse_arm"], "start_frame": r["coarse_start_frame"],
                        "end_frame": r["coarse_end_frame"], "confidence": 0.0})
            continue
        sp = order[k]
        res = arms[sp["arm"]]
        s_, e_ = sp["s"], sp["e"]
        shift = None if r["coarse_start_frame"] is None else \
            (abs(s_ - r["coarse_start_frame"]) + abs(e_ - r["coarse_end_frame"])) / 2
        rec = {**r, "status": "refined" if sp["arm"] == r["coarse_arm"] else "arm_corrected", "arm": sp["arm"],
               "start_frame": s_, "end_frame": e_, "start_time_s": float(res.t[s_]), "end_time_s": float(res.t[e_]),
               "start_shift_frames": None if shift is None else s_ - r["coarse_start_frame"],
               "end_shift_frames": None if shift is None else e_ - r["coarse_end_frame"],
               "time_agreement": None if shift is None else round(max(0.0, 1 - shift / skip), 3),
               "primitives": [g["label"] for g in sp["sel"]], "matched_object": sp["object"],
               "object_mismatch": bool(r["coarse_object_actor"] and sp["object"] and r["coarse_object_actor"] != sp["object"]),
               "confidence": round(float(np.mean([g["confidence"] for g in sp["sel"]])), 3)}
        if r["action"] in PLACE_LIKE:
            rec["end_object_state"] = sp["end_state"]
            if r["action"] in ("hang", "insert") and sp["end_state"] == "supported":
                rec["type_mismatch"] = True
        out.append(rec)
    prev = None  # Stage 1 order vs matched order: inversions are reported, not forbidden
    for r in out:
        if r.get("status") in ("refined", "arm_corrected"):
            if prev is not None and r["start_frame"] < prev["start_frame"] and r.get("arm") == prev.get("arm"):
                r["order_inversion_with"] = prev["id"]
            prev = r
    for arm in arms:  # coherence: same-arm overlaps are kept but reported
        mine = sorted([r for r in out if r.get("arm") == arm and r.get("status") in ("refined", "arm_corrected")],
                      key=lambda r: r["start_frame"])
        for x, y in zip(mine, mine[1:]):
            if y["start_frame"] <= x["end_frame"]:
                y.setdefault("overlaps", []).append(x["id"])
    unexplained = []
    for arm, res in arms.items():
        cov = np.zeros(len(res.labels), bool)
        for r in out:
            if r.get("arm") == arm and r.get("status") in ("refined", "arm_corrected"):
                cov[r["start_frame"]:r["end_frame"] + 1] = True
        for g in res.segments:
            if g["phase"] == "manipulation" and not cov[g["start_frame"]:g["end_frame"] + 1].any():
                unexplained.append({"arm": arm, **{k: g[k] for k in ("label", "object", "start_frame", "end_frame",
                                                                     "confidence")}})
    return {"actions": out, "unexplained": unexplained, "cooperative": cooperative_overlaps(arms)}


def cooperative_overlaps(arms: Dict[str, ArmResult]) -> List[Dict[str, Any]]:
    """Intervals where two or more arms are in their manipulation phase at once (kept, never merged)."""
    names = list(arms)
    if len(names) < 2:
        return []
    T = len(arms[names[0]].labels)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = arms[names[i]], arms[names[j]]
            both = np.array([PHASE.get(a.labels[t]) == "manipulation" and PHASE.get(b.labels[t]) == "manipulation"
                             for t in range(T)])
            for s, e in runs(both):
                same = any(a.owner[t] is not None and a.owner[t] == b.owner[t] for t in range(s, e + 1)) \
                    if a.owner and b.owner else (a.object is not None and a.object == b.object)
                out.append({"arms": [a.arm, b.arm], "start_frame": s, "end_frame": e, "same_object": same,
                            "labels": {a.arm: sorted(set(a.labels[s:e + 1])), b.arm: sorted(set(b.labels[s:e + 1]))}})
    return out


def arm_result_dict(res: ArmResult) -> Dict[str, Any]:
    return {"arm": res.arm, "object": res.object, "sources": res.sources, **res.signals,
            "segments": res.segments, "entries": res.entries}
