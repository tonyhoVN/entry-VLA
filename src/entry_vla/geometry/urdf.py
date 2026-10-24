"""Minimal URDF reader for rendering: kinematic tree, forward kinematics and link geometry (no ROS dependency).

Supports revolute / continuous / prismatic / fixed joints (with <mimic>), and box / cylinder / sphere / mesh geometry.
Mesh files are loaded with trimesh (STL, OBJ, DAE with pycollada); ``package://<pkg>/...`` paths resolve against
``package_dirs`` (directories that contain ``<pkg>``, or the package directory itself), then relative to the URDF.
Transforms are 4x4 homogeneous matrices; ``T_AB`` maps frame B -> A; rpy is URDF fixed-axis roll-pitch-yaw.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _origin(el) -> np.ndarray:
    T = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        T[:3, :3] = rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    T_parent_joint: np.ndarray
    axis: np.ndarray
    mimic: Optional[Tuple[str, float, float]] = None  # (joint, multiplier, offset)


@dataclass
class Geometry:
    link: str
    kind: str  # mesh | box | cylinder | sphere
    T_link_geom: np.ndarray
    params: Dict = field(default_factory=dict)


class Urdf:
    def __init__(self, path: str, package_dirs: Sequence[str] = ()):
        self.path = os.path.abspath(path)
        self.package_dirs = [os.path.abspath(p) for p in package_dirs]
        root = ET.parse(path).getroot()
        self.name = root.get("name")
        self.links = [l.get("name") for l in root.findall("link")]
        self.joints: Dict[str, Joint] = {}
        for j in root.findall("joint"):
            ax = j.find("axis")
            mim = j.find("mimic")
            self.joints[j.get("name")] = Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"), _origin(j),
                np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()]),
                None if mim is None else (mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))))
        children = {j.child for j in self.joints.values()}
        roots = [l for l in self.links if l not in children]
        if len(roots) != 1:
            raise ValueError(f"{path}: expected one root link, found {roots}")
        self.root = roots[0]
        self._order = self._topological()
        self._geoms = {kind: self._read_geometry(root, kind) for kind in ("visual", "collision")}

    def _topological(self) -> List[Joint]:
        by_parent: Dict[str, List[Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        order, stack = [], [self.root]
        while stack:
            link = stack.pop()
            for j in by_parent.get(link, []):
                order.append(j)
                stack.append(j.child)
        return order

    def _read_geometry(self, root, kind: str) -> Dict[str, List[Geometry]]:
        out: Dict[str, List[Geometry]] = {}
        for l in root.findall("link"):
            for el in l.findall(kind):
                g = el.find("geometry")
                if g is None or len(g) == 0:
                    continue
                shape = g[0]
                p: Dict = {}
                if shape.tag == "mesh":
                    p = {"filename": shape.get("filename"),
                         "scale": [float(v) for v in shape.get("scale", "1 1 1").split()]}
                elif shape.tag == "box":
                    p = {"size": [float(v) for v in shape.get("size").split()]}
                elif shape.tag == "cylinder":
                    p = {"radius": float(shape.get("radius")), "length": float(shape.get("length"))}
                elif shape.tag == "sphere":
                    p = {"radius": float(shape.get("radius"))}
                else:
                    continue
                out.setdefault(l.get("name"), []).append(Geometry(l.get("name"), shape.tag, _origin(el), p))
        return out

    def joint_values(self, q: Mapping[str, float]) -> Dict[str, float]:
        """Movable joint values with mimic joints filled in; missing joints are 0."""
        vals = {n: float(q.get(n, 0.0)) for n, j in self.joints.items() if j.type != "fixed" and j.mimic is None}
        for n, j in self.joints.items():
            if j.mimic is not None:
                src, mult, off = j.mimic
                vals[n] = mult * vals.get(src, float(q.get(src, 0.0))) + off
        return vals

    def fk(self, q: Mapping[str, float], T_W_root: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """World pose of every link for joint values ``q`` (name -> rad or m)."""
        vals = self.joint_values(q)
        T = {self.root: np.eye(4) if T_W_root is None else np.asarray(T_W_root, dtype=np.float64)}
        for j in self._order:
            M = np.eye(4)
            if j.type in ("revolute", "continuous"):
                M[:3, :3] = axis_angle_matrix(j.axis, vals.get(j.name, 0.0))
            elif j.type == "prismatic":
                M[:3, 3] = j.axis / np.linalg.norm(j.axis) * vals.get(j.name, 0.0)
            T[j.child] = T[j.parent] @ j.T_parent_joint @ M
        return T

    def geometry(self, prefer: str = "collision") -> List[Geometry]:
        """One geometry list per link: ``prefer`` (collision | visual), falling back to the other kind for links
        that have none."""
        other = "visual" if prefer == "collision" else "collision"
        out = []
        for l in self.links:
            out += self._geoms[prefer].get(l) or self._geoms[other].get(l) or []
        return out

    def resolve(self, filename: str) -> str:
        if filename.startswith("package://"):
            pkg, _, rest = filename[len("package://"):].partition("/")
            for d in self.package_dirs:
                for cand in (os.path.join(d, pkg, rest), os.path.join(d, rest)):
                    if os.path.exists(cand):
                        return cand
            filename = rest
        elif filename.startswith("file://"):
            filename = filename[len("file://"):]
        path = filename if os.path.isabs(filename) else os.path.join(os.path.dirname(self.path), filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"mesh {filename} not found (URDF {self.path}, package_dirs {self.package_dirs})")
        return path


def primitive_mesh(kind: str, params: Dict, segments: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices, faces) of a URDF primitive centred at its origin (cylinder along z)."""
    if kind == "box":
        h = np.asarray(params["size"]) / 2
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * h
        F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return V, F
    if kind == "cylinder":
        r, L = params["radius"], params["length"]
        a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        V = np.vstack([np.c_[ring, np.full(segments, -L / 2)], np.c_[ring, np.full(segments, L / 2)],
                       [[0, 0, -L / 2], [0, 0, L / 2]]])
        F = []
        for i in range(segments):
            k = (i + 1) % segments
            F += [[i, k, segments + k], [i, segments + k, segments + i],
                  [2 * segments, k, i], [2 * segments + 1, segments + i, segments + k]]
        return V, np.array(F)
    if kind == "sphere":
        r = params["radius"]
        th, ph = np.meshgrid(np.linspace(0, np.pi, segments // 2 + 1), np.linspace(0, 2 * np.pi, segments, endpoint=False),
                             indexing="ij")
        V = r * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
        F, n = [], segments
        for i in range(segments // 2):
            for j in range(n):
                a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
                F += [[a, c, d], [a, d, b]]
        return V, np.array(F)
    raise ValueError(kind)


def load_geometry(urdf: Urdf, g: Geometry) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices in the LINK frame, faces) of one geometry element."""
    if g.kind == "mesh":
        import trimesh
        m = trimesh.load(urdf.resolve(g.params["filename"]), force="mesh")
        V = np.asarray(m.vertices, dtype=np.float64) * np.asarray(g.params["scale"])
        F = np.asarray(m.faces, dtype=np.int64)
    else:
        V, F = primitive_mesh(g.kind, g.params)
    return V @ g.T_link_geom[:3, :3].T + g.T_link_geom[:3, 3], F
