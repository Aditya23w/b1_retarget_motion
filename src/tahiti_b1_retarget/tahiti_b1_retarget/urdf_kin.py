"""URDF parser that produces a flat, topologically-sorted kinematic chain
suitable for batched PyTorch forward kinematics.

We intentionally do not depend on `urdfpy` or `pinocchio` to keep the
install footprint light. The parser handles exactly the subset used by
the Tahiti B1 URDF: revolute joints, fixed joints, and a floating root.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Joint:
    name: str
    jtype: str              # 'revolute', 'fixed', 'floating'
    parent_link: str
    child_link: str
    origin_xyz: np.ndarray  # (3,) fixed translation in parent frame
    origin_rpy: np.ndarray  # (3,) fixed rotation rpy
    axis: np.ndarray        # (3,) unit axis for revolute, zeros for fixed
    limit_lower: float
    limit_upper: float


@dataclass
class Link:
    name: str


class UrdfChain:
    """Flat kinematic representation of a URDF.

    After construction the chain exposes per-link arrays ordered by a
    topological sort so forward kinematics is a single left-to-right sweep:

        T_world(link_i) = T_world(parent_i) * T_origin_i * T_joint_i(q_k)

    where ``k = dof_index[i]`` (``-1`` for non-actuated links).
    """

    def __init__(self, urdf_path: Path):
        self.path = Path(urdf_path)
        self._parse()
        self._topo_sort()

    # ------------------------------------------------------------------ parse
    def _parse(self) -> None:
        tree = ET.parse(self.path)
        root = tree.getroot()

        self.links: Dict[str, Link] = {}
        for link_el in root.findall('link'):
            name = link_el.get('name')
            if name is None:
                continue
            self.links[name] = Link(name=name)

        self.joints: List[Joint] = []
        for j_el in root.findall('joint'):
            jtype = j_el.get('type')
            parent = j_el.find('parent').get('link')
            child = j_el.find('child').get('link')

            origin_el = j_el.find('origin')
            if origin_el is not None:
                xyz = np.fromstring(origin_el.get('xyz', '0 0 0'), sep=' ')
                rpy = np.fromstring(origin_el.get('rpy', '0 0 0'), sep=' ')
            else:
                xyz = np.zeros(3)
                rpy = np.zeros(3)

            axis_el = j_el.find('axis')
            axis = (np.fromstring(axis_el.get('xyz', '1 0 0'), sep=' ')
                    if axis_el is not None else np.array([1.0, 0.0, 0.0]))
            n = np.linalg.norm(axis)
            if n > 1e-8:
                axis = axis / n
            else:
                axis = np.zeros(3)

            lim_el = j_el.find('limit')
            lo = float(lim_el.get('lower', '-3.14')) if lim_el is not None else -math.pi
            hi = float(lim_el.get('upper',  '3.14')) if lim_el is not None else  math.pi

            self.joints.append(Joint(
                name=j_el.get('name'),
                jtype=jtype,
                parent_link=parent,
                child_link=child,
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis,
                limit_lower=lo,
                limit_upper=hi,
            ))

    # -------------------------------------------------------------- topo sort
    def _topo_sort(self) -> None:
        children_by_parent: Dict[str, List[Joint]] = {}
        all_children = set()
        for j in self.joints:
            if j.jtype == 'fixed' and j.parent_link not in self.links:
                # World-anchor fixed joint; skip.
                continue
            children_by_parent.setdefault(j.parent_link, []).append(j)
            all_children.add(j.child_link)

        # Root link is the one that is never a child.
        roots = [name for name in self.links if name not in all_children]
        # Tahiti: 'pelvis' (and optionally 'world' if floating_base_joint is active).
        root = 'pelvis' if 'pelvis' in roots else roots[0]

        ordered: List[str] = []
        parent_idx: List[int] = []
        joint_origin_xyz: List[np.ndarray] = []
        joint_origin_rpy: List[np.ndarray] = []
        joint_axis: List[np.ndarray] = []
        joint_type: List[str] = []
        joint_name_per_link: List[str] = []
        dof_index: List[int] = []
        joint_limits: List[Tuple[float, float]] = []
        actuated_names: List[str] = []

        def visit(link_name: str, incoming: Optional[Joint]) -> None:
            ordered.append(link_name)
            if incoming is None:
                parent_idx.append(-1)
                joint_origin_xyz.append(np.zeros(3))
                joint_origin_rpy.append(np.zeros(3))
                joint_axis.append(np.zeros(3))
                joint_type.append('root')
                joint_name_per_link.append('__root__')
                dof_index.append(-1)
            else:
                parent_idx.append(ordered.index(incoming.parent_link))
                joint_origin_xyz.append(incoming.origin_xyz)
                joint_origin_rpy.append(incoming.origin_rpy)
                joint_axis.append(incoming.axis)
                joint_type.append(incoming.jtype)
                joint_name_per_link.append(incoming.name)
                if incoming.jtype == 'revolute':
                    dof_index.append(len(actuated_names))
                    actuated_names.append(incoming.name)
                    joint_limits.append((incoming.limit_lower, incoming.limit_upper))
                else:
                    dof_index.append(-1)

            for child_joint in children_by_parent.get(link_name, []):
                visit(child_joint.child_link, child_joint)

        visit(root, None)

        self.link_order: List[str] = ordered
        self.link_index: Dict[str, int] = {n: i for i, n in enumerate(ordered)}
        self.parent_idx = np.array(parent_idx, dtype=np.int64)
        self.joint_origin_xyz = np.stack(joint_origin_xyz, axis=0).astype(np.float32)
        self.joint_origin_rpy = np.stack(joint_origin_rpy, axis=0).astype(np.float32)
        self.joint_axis = np.stack(joint_axis, axis=0).astype(np.float32)
        self.joint_type: List[str] = joint_type
        self.dof_index = np.array(dof_index, dtype=np.int64)
        self.actuated_names = actuated_names
        self.joint_limits = np.array(joint_limits, dtype=np.float32) if joint_limits else np.zeros((0, 2), np.float32)

    # ------------------------------------------------------------------ utils
    @property
    def num_dof(self) -> int:
        return len(self.actuated_names)

    @property
    def num_links(self) -> int:
        return len(self.link_order)

    def link_idx(self, name: str) -> int:
        return self.link_index[name]
