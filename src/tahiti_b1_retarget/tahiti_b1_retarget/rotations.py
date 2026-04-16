"""Minimal quaternion / rotation utilities in PyTorch (wxyz convention)."""
from __future__ import annotations

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_rotate_vec(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Standard formula: v' = v + 2 * w * (u x v) + 2 * (u x (u x v))
    w = q[..., 0:1]
    u = q[..., 1:4]
    uv = torch.cross(u, v, dim=-1)
    return v + 2.0 * (w * uv + torch.cross(u, uv, dim=-1))


def axis_angle_to_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    # axis: (..., 3) unit, angle: (...)
    half = 0.5 * angle
    s = torch.sin(half)
    w = torch.cos(half)
    xyz = axis * s.unsqueeze(-1)
    return torch.cat([w.unsqueeze(-1), xyz], dim=-1)


def rpy_to_quat(rpy: torch.Tensor) -> torch.Tensor:
    # rpy: (..., 3) in radians, URDF order (roll about X, pitch about Y, yaw about Z)
    r = rpy[..., 0] * 0.5
    p = rpy[..., 1] * 0.5
    y = rpy[..., 2] * 0.5
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)
    return torch.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / (q.norm(dim=-1, keepdim=True) + eps)


def identity_quat(batch_shape, device=None, dtype=None) -> torch.Tensor:
    q = torch.zeros(*batch_shape, 4, device=device, dtype=dtype)
    q[..., 0] = 1.0
    return q
