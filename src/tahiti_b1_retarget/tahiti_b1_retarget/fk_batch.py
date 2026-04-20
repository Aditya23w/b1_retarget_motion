"""Batched differentiable forward kinematics for the Tahiti B1.

Given the URDF chain (parsed by :mod:`urdf_kin`) the model emits, for
any batch of ``(root_pos, root_quat, q)``:

    link_pos  : (B, L, 3)
    link_quat : (B, L, 4)   (wxyz)

Gradients flow through everything, which is what the shape/motion fits
rely on for Adam-style optimization.

The chain is processed level-wise (all links at the same depth in the
kinematic tree are transformed in a single batched op). This collapses
~34 sequential per-link kernel launches per forward call into ~7
per-level launches -- the dominant cost on GPU was launch latency, not
arithmetic.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch import nn

from . import rotations as R
from .urdf_kin import UrdfChain


class TahitiFK(nn.Module):
    def __init__(self, urdf_path: Path):
        super().__init__()
        chain = UrdfChain(urdf_path)
        self.chain = chain
        self.link_order: List[str] = chain.link_order
        self.actuated_names: List[str] = chain.actuated_names
        self.num_links = chain.num_links
        self.num_dof = chain.num_dof

        # Register as buffers so .to(device) propagates and gradient doesn't touch them.
        self.register_buffer('parent_idx',  torch.from_numpy(chain.parent_idx))
        self.register_buffer('origin_xyz',  torch.from_numpy(chain.joint_origin_xyz))
        self.register_buffer('origin_rpy',  torch.from_numpy(chain.joint_origin_rpy))
        self.register_buffer('joint_axis',  torch.from_numpy(chain.joint_axis))
        self.register_buffer('dof_index',   torch.from_numpy(chain.dof_index))

        # Pre-compute fixed rotation from origin rpy.
        origin_quat = R.rpy_to_quat(torch.from_numpy(chain.joint_origin_rpy))
        self.register_buffer('origin_quat', origin_quat)

        # Mask: 1 if revolute, 0 otherwise (root and fixed contribute only origin).
        rev_mask = torch.tensor(
            [1.0 if t == 'revolute' else 0.0 for t in chain.joint_type],
            dtype=torch.float32,
        )
        self.register_buffer('revolute_mask', rev_mask)

        # Joint limits for the actuated DoF.
        self.register_buffer('joint_limits', torch.from_numpy(chain.joint_limits))

        # Cache parents as a Python list to avoid a per-call .tolist() sync
        # off the parent_idx buffer (which would force a GPU->host copy).
        self._parents_py: List[int] = chain.parent_idx.tolist()

        # Topological level grouping. Depth 0 holds the root(s); depth d > 0
        # holds links whose parent is at depth d-1. All links at the same
        # depth can be transformed in parallel from the previous level's
        # state, so we precompute parallel (child, parent) index tensors per
        # level and do one batched op per level instead of one per link.
        depth: List[int] = [0] * self.num_links
        for i in range(self.num_links):
            p = self._parents_py[i]
            depth[i] = 0 if p < 0 else depth[p] + 1
        max_depth = max(depth) if depth else 0

        children_per_depth: List[List[int]] = [[] for _ in range(max_depth + 1)]
        for i, d in enumerate(depth):
            children_per_depth[d].append(i)

        self._root_indices_py: List[int] = list(children_per_depth[0])
        self._levels_child_py: List[List[int]] = []
        self._levels_parent_py: List[List[int]] = []
        for d in range(1, max_depth + 1):
            children = children_per_depth[d]
            parents = [self._parents_py[c] for c in children]
            self._levels_child_py.append(children)
            self._levels_parent_py.append(parents)

        # Register the per-level index tensors as (non-persistent) buffers
        # so .to(device) moves them. We index them by level via getattr.
        for li, children in enumerate(self._levels_child_py):
            self.register_buffer(
                f'_level_child_{li}',
                torch.tensor(children, dtype=torch.long),
                persistent=False,
            )
        self._num_levels: int = len(self._levels_child_py)

        if self._root_indices_py:
            self.register_buffer(
                '_root_indices',
                torch.tensor(self._root_indices_py, dtype=torch.long),
                persistent=False,
            )

        # Cache per-link-name -> link-index lookup tables for keypoint
        # gather. Filled on first call to keypoint_positions per name list.
        self._kp_idx_cache: dict = {}

    # ------------------------------------------------------------------ core
    def forward(
        self,
        root_pos: torch.Tensor,   # (B, 3)
        root_quat: torch.Tensor,  # (B, 4)
        q: torch.Tensor,          # (B, num_dof)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = root_pos.shape[0]
        L = self.num_links
        device = root_pos.device
        dtype = root_pos.dtype

        # Per-link joint angle (0 for non-actuated links). Multiplying by
        # revolute_mask zeros out non-revolute links; axis is also zero for
        # those, so axis_angle_to_quat returns identity automatically -- no
        # explicit identity blend needed.
        idx = self.dof_index.clamp(min=0)
        q_gather = q.gather(1, idx.unsqueeze(0).expand(B, -1))             # (B, L)
        q_per_link = self.revolute_mask.unsqueeze(0).to(dtype) * q_gather  # (B, L)

        # axis: (1, L, 3) broadcasts against angle (B, L) inside axis_angle_to_quat.
        axis = self.joint_axis.to(dtype).unsqueeze(0)                       # (1, L, 3)
        joint_quat = R.axis_angle_to_quat(axis, q_per_link)                 # (B, L, 4)

        # Local transform per link: T_local = T_origin * T_joint.
        origin_quat = self.origin_quat.to(dtype).unsqueeze(0)               # (1, L, 4)
        local_quat = R.quat_mul(origin_quat, joint_quat)                    # (B, L, 4)
        local_pos = self.origin_xyz.to(dtype).unsqueeze(0).expand(B, -1, -1)  # (B, L, 3)

        # Level-wise sweep. pos_buf[i] / quat_buf[i] hold link i's world
        # pose; entries are populated as we descend levels. Using a Python
        # list (not in-place writes on a single tensor) keeps autograd
        # straightforward and avoids a scatter per level.
        pos_buf: List[torch.Tensor] = [None] * L   # type: ignore[assignment]
        quat_buf: List[torch.Tensor] = [None] * L  # type: ignore[assignment]
        for ri in self._root_indices_py:
            pos_buf[ri] = root_pos
            quat_buf[ri] = root_quat

        for li in range(self._num_levels):
            child_idx_t = getattr(self, f'_level_child_{li}')
            child_py = self._levels_child_py[li]
            parent_py = self._levels_parent_py[li]
            # Stack parents from the already-populated buffer slots. Parents
            # at level d-1 are guaranteed populated by the time we hit d.
            pq = torch.stack([quat_buf[p] for p in parent_py], dim=1)       # (B, n, 4)
            pp = torch.stack([pos_buf[p] for p in parent_py], dim=1)        # (B, n, 3)
            lq = local_quat.index_select(1, child_idx_t)                     # (B, n, 4)
            lp = local_pos.index_select(1, child_idx_t)                      # (B, n, 3)
            wq = R.quat_mul(pq, lq)
            wp = pp + R.quat_rotate_vec(pq, lp)
            # Slicing wp[:, j] / wq[:, j] is a view, no kernel launch.
            for j, ci in enumerate(child_py):
                pos_buf[ci] = wp[:, j]
                quat_buf[ci] = wq[:, j]

        link_pos = torch.stack(pos_buf, dim=1)    # (B, L, 3)
        link_quat = torch.stack(quat_buf, dim=1)  # (B, L, 4)
        return link_pos, link_quat

    # ------------------------------------------------------------- keypoints
    def keypoint_positions(
        self,
        link_pos: torch.Tensor,
        link_quat: torch.Tensor,
        link_names: Sequence[str],
        local_offsets: torch.Tensor | None = None,  # (K, 3) or None
    ) -> torch.Tensor:
        """Sample keypoint world positions at (link, local_offset) pairs.

        The link-name -> link-index lookup is cached per (tuple of names,
        device) so the gather index isn't rebuilt host-side every IK iter.
        """
        cache_key = (tuple(link_names), link_pos.device)
        idx = self._kp_idx_cache.get(cache_key)
        if idx is None:
            idx = torch.tensor(
                [self.chain.link_idx(n) for n in link_names],
                device=link_pos.device, dtype=torch.long,
            )
            self._kp_idx_cache[cache_key] = idx
        p = link_pos.index_select(1, idx)                                # (B, K, 3)
        if local_offsets is None:
            return p
        q = link_quat.index_select(1, idx)                               # (B, K, 4)
        off = local_offsets.to(p.dtype).unsqueeze(0).expand(p.shape[0], -1, -1)
        return p + R.quat_rotate_vec(q, off)
