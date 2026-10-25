"""Small batched geometry primitives used by the device palm controller."""

import torch


def quat_to_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def euler_xyz_quat(euler):
    # MuJoCo's lowercase xyz: intrinsic rotations, qx * qy * qz.
    x, y, z = (euler * 0.5).unbind(-1)
    cx, cy, cz, sx, sy, sz = x.cos(), y.cos(), z.cos(), x.sin(), y.sin(), z.sin()
    return torch.stack(
        (
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ),
        -1,
    )


def yaw_support_quat(yaw, template):
    """Compose a world vertical yaw with a WXYZ stable-support quaternion."""
    c, s = (yaw * .5).cos(), (yaw * .5).sin()
    w, x, y, z = template.unbind(-1)
    result = torch.stack((c * w - s * z, c * x - s * y,
                          c * y + s * x, c * z + s * w), -1)
    return result / torch.linalg.vector_norm(result, dim=-1, keepdim=True)


def rotation_log(matrix):
    """SO(3) log including near pi; choose the best-conditioned quaternion chart."""
    m = matrix
    diagonals = torch.stack(
        (
            1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
            1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ),
        -1,
    )
    absolute = diagonals.clamp_min(0).sqrt()
    candidates = torch.stack(
        (
            torch.stack(
                (
                    diagonals[..., 0],
                    m[..., 2, 1] - m[..., 1, 2],
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] - m[..., 0, 1],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 2, 1] - m[..., 1, 2],
                    diagonals[..., 1],
                    m[..., 1, 0] + m[..., 0, 1],
                    m[..., 0, 2] + m[..., 2, 0],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] + m[..., 0, 1],
                    diagonals[..., 2],
                    m[..., 2, 1] + m[..., 1, 2],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 1, 0] - m[..., 0, 1],
                    m[..., 0, 2] + m[..., 2, 0],
                    m[..., 2, 1] + m[..., 1, 2],
                    diagonals[..., 3],
                ),
                -1,
            ),
        ),
        -2,
    )
    candidates = candidates / (2 * absolute.clamp_min(1e-8).unsqueeze(-1))
    choice = absolute.argmax(-1)
    q = candidates.gather(-2, choice[..., None, None].expand(choice.shape + (1, 4))).squeeze(-2)
    q = torch.where(q[..., :1] < 0, -q, q)
    norm = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    angle = 2 * torch.atan2(norm, q[..., :1])
    return q[..., 1:] * (angle / norm.clamp_min(1e-8))


def bound_norm(vector, maximum):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-12)
    return vector * (maximum / norm).clamp(max=1)


def saturated_dls(jacobian, twist, reference, lower, upper, damping=0.05):
    """Device equivalent of control.saturated_dls; fixed solves allow CUDA capture."""
    free = torch.ones_like(reference, dtype=torch.bool)
    fixed = torch.zeros_like(reference)
    regularizer = damping**2 * torch.eye(
        jacobian.shape[-2], dtype=jacobian.dtype, device=jacobian.device
    )
    for _ in range(3):
        available = jacobian * free.unsqueeze(-2)
        center = fixed + free * reference
        residual = twist - (jacobian @ center.unsqueeze(-1)).squeeze(-1)
        solution, _ = torch.linalg.solve_ex(
            available @ available.transpose(-1, -2) + regularizer,
            residual.unsqueeze(-1),
            check_errors=False,
        )
        velocity = center + (available.transpose(-1, -2) @ solution).squeeze(-1)
        clipped = torch.clamp(velocity, lower, upper)
        saturated = (velocity < lower) | (velocity > upper)
        fixed = torch.where(saturated, clipped, fixed)
        free = free & ~saturated
    return clipped
