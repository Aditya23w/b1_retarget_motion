"""Batched differentiable forward kinematics for the Tahiti B1.

Given the URDF chain (parsed by :mod:`urdf_kin`) the model emits, for
any batch of ``(root_pos, root_quat, q)``:

    link_pos  : (B, L, 3)
    link_quat : (B, L, 4)   (wxyz)

Gradients flow through everything, which is what the shape/motion fits
rely on for Adam-style optimization.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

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

    # ------------------------------------------------------------------ core
    def forward(
        self,
        root_pos: torch.Tensor,   # (B, 3)
        root_quat: torch.Tensor,  # (B, 4)
        q: torch.Tensor,          # (B, num_dof)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = root_pos.shape[0]
        L = self.num_links
        device = root_pos.device
        dtype = root_pos.dtype

        # Per-link joint angle (0 for non-actuated links).
        q_per_link = torch.zeros(B, L, device=device, dtype=dtype)
        mask = self.dof_index >= 0
        if mask.any():
            idx = self.dof_index.clamp(min=0)                           # (L,)
            q_per_link = q_per_link + self.revolute_mask.unsqueeze(0) * \
                q.gather(1, idx.unsqueeze(0).expand(B, -1))
            # Non-revolute links (root, fixed): revolute_mask is 0, so they zero out.

        # Per-link joint-motion quaternion (axis, angle).
        axis = self.joint_axis.to(dtype).unsqueeze(0).expand(B, -1, -1)  # (B, L, 3)
        joint_quat = R.axis_angle_to_quat(axis, q_per_link)              # (B, L, 4)
        # For non-revolute links zero out the rotation to identity.
        revolute = self.revolute_mask.view(1, L, 1)
        identity = R.identity_quat((B, L), device=device, dtype=dtype)
        joint_quat = revolute * joint_quat + (1.0 - revolute) * identity

        # Local transform: T_local = T_origin * T_joint
        origin_quat = self.origin_quat.to(dtype).unsqueeze(0).expand(B, -1, -1)
        local_quat = R.quat_mul(origin_quat, joint_quat)                # (B, L, 4)
        local_pos = self.origin_xyz.to(dtype).unsqueeze(0).expand(B, -1, -1)

        # Accumulate along topological order. List-append keeps each per-link
        # result as a distinct autograd node so no inplace write happens on a
        # shared tensor.
        pos_list: list[torch.Tensor] = [None] * L   # type: ignore[assignment]
        quat_list: list[torch.Tensor] = [None] * L  # type: ignore[assignment]

        parents = self.parent_idx.tolist()
        for i in range(L):
            p = parents[i]
            if p < 0:
                pos_list[i] = root_pos
                quat_list[i] = root_quat
            else:
                pq = quat_list[p]
                pp = pos_list[p]
                wq = R.quat_mul(pq, local_quat[:, i])
                wp = pp + R.quat_rotate_vec(pq, local_pos[:, i])
                pos_list[i] = wp
                quat_list[i] = wq

        link_pos = torch.stack(pos_list, dim=1)    # (B, L, 3)
        link_quat = torch.stack(quat_list, dim=1)  # (B, L, 4)
        return link_pos, link_quat

    # ------------------------------------------------------------- keypoints
    def keypoint_positions(
        self,
        link_pos: torch.Tensor,
        link_quat: torch.Tensor,
        link_names: Sequence[str],
        local_offsets: torch.Tensor | None = None,  # (K, 3) or None
    ) -> torch.Tensor:
        """Sample keypoint world positions at (link, local_offset) pairs."""
        idx = torch.tensor([self.chain.link_idx(n) for n in link_names],
                           device=link_pos.device, dtype=torch.long)
        p = link_pos.index_select(1, idx)                                # (B, K, 3)
        if local_offsets is None:
            return p
        q = link_quat.index_select(1, idx)                               # (B, K, 4)
        off = local_offsets.to(p.dtype).unsqueeze(0).expand(p.shape[0], -1, -1)
        return p + R.quat_rotate_vec(q, off)
