from __future__ import annotations

import hashlib
import math
from typing import Any, Optional, Sequence

import torch


DUAL_CAMERA_VIDEO_GRID = (1, 7, 14)
DUAL_CAMERA_ROUTING_MODES = {"none", "block_agent", "block_wrist"}


def dual_camera_video_token_indices(
    grid_size: Sequence[int],
) -> dict[str, list[int]]:
    """Return the spatially interleaved token indices for the two 224px views."""
    grid = tuple(int(value) for value in grid_size)
    if grid != DUAL_CAMERA_VIDEO_GRID:
        raise ValueError(
            "Dual-camera routing requires the deployed 1x7x14 video-token grid, "
            f"got {grid}."
        )
    _, rows, columns = grid
    half_width = columns // 2
    return {
        "agent": [row * columns + column for row in range(rows) for column in range(half_width)],
        "wrist": [row * columns + column for row in range(rows) for column in range(half_width, columns)],
    }


def dual_camera_action_query_routing(
    *,
    q_action: torch.Tensor,
    k_joint: torch.Tensor,
    action_attention_mask: torch.Tensor,
    num_heads: int,
    grid_size: Sequence[int],
    intervention_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply one locked camera-half mask and summarize effective attention mass."""
    if intervention_mode not in DUAL_CAMERA_ROUTING_MODES:
        raise ValueError(
            "`intervention_mode` must be one of "
            f"{sorted(DUAL_CAMERA_ROUTING_MODES)}, got {intervention_mode!r}."
        )
    indices = dual_camera_video_token_indices(grid_size)
    video_seq_len = len(indices["agent"]) + len(indices["wrist"])
    if q_action.ndim != 3 or k_joint.ndim != 3:
        raise ValueError("Dual-camera routing requires q/k tensors shaped [B,S,H*D].")
    if q_action.shape[0] != k_joint.shape[0] or q_action.shape[2] != k_joint.shape[2]:
        raise ValueError("Dual-camera routing q/k batch and hidden dimensions must match.")
    if int(q_action.shape[1]) != 4:
        raise ValueError(
            f"Dual-camera routing requires four action queries, got {q_action.shape[1]}."
        )
    if int(k_joint.shape[1]) != video_seq_len + int(q_action.shape[1]):
        raise ValueError(
            "Dual-camera routing requires 98 video keys followed by four action keys, "
            f"got {k_joint.shape[1]} total keys."
        )
    if action_attention_mask.shape != (q_action.shape[1], k_joint.shape[1]):
        raise ValueError(
            "Dual-camera action mask shape mismatch: "
            f"got {tuple(action_attention_mask.shape)}, expected "
            f"{(q_action.shape[1], k_joint.shape[1])}."
        )
    if action_attention_mask.dtype != torch.bool:
        raise ValueError("Dual-camera routing requires a boolean attention mask.")
    hidden_dim = int(q_action.shape[2])
    if isinstance(num_heads, bool) or int(num_heads) <= 0 or hidden_dim % int(num_heads):
        raise ValueError(
            f"Invalid attention head decomposition: hidden={hidden_dim}, heads={num_heads}."
        )

    effective_mask = action_attention_mask
    blocked_family = None
    if intervention_mode != "none":
        blocked_family = intervention_mode.removeprefix("block_")
        effective_mask = action_attention_mask.clone()
        effective_mask[:, indices[blocked_family]] = False
    if not bool(effective_mask.any(dim=1).all().item()):
        raise ValueError("Dual-camera routing intervention produced a fully masked query row.")

    head_dim = hidden_dim // int(num_heads)
    q_heads = q_action.detach().to(dtype=torch.float32).reshape(
        q_action.shape[0], q_action.shape[1], int(num_heads), head_dim
    ).transpose(1, 2)
    k_heads = k_joint.detach().to(dtype=torch.float32).reshape(
        k_joint.shape[0], k_joint.shape[1], int(num_heads), head_dim
    ).transpose(1, 2)
    logits = torch.matmul(q_heads, k_heads.transpose(-2, -1)) / math.sqrt(head_dim)
    logits = logits.masked_fill(
        ~effective_mask.to(device=logits.device).reshape(
            1, 1, effective_mask.shape[0], effective_mask.shape[1]
        ),
        float("-inf"),
    )
    probabilities = torch.softmax(logits, dim=-1)
    agent_mass = probabilities[..., indices["agent"]].sum(dim=-1).mean()
    wrist_mass = probabilities[..., indices["wrist"]].sum(dim=-1).mean()
    suffix_mass = probabilities[..., video_seq_len:].sum(dim=-1).mean()
    total_mass = agent_mass + wrist_mass + suffix_mass
    all_finite = bool(
        torch.isfinite(
            torch.stack([agent_mass, wrist_mass, suffix_mass, total_mass])
        ).all().item()
    )
    trace = {
        "interface_family": "fastwam_layer0_step0_dual_camera_action_query_routing",
        "coordinate": {
            "layer": 0,
            "denoise_step": 0,
            "recipient": "action_queries",
            "video_grid": list(DUAL_CAMERA_VIDEO_GRID),
        },
        "intervention_mode": intervention_mode,
        "camera_token_indices": indices,
        "mask": {
            "agent_token_count": len(indices["agent"]),
            "wrist_token_count": len(indices["wrist"]),
            "blocked_family": blocked_family,
            "blocked_token_count": 0 if blocked_family is None else len(indices[blocked_family]),
            "equal_camera_cardinality": len(indices["agent"]) == len(indices["wrist"]),
        },
        "attention_mass": {
            "aggregation": "mean_over_batch_heads_action_queries_after_effective_mask",
            "agent": float(agent_mass.item()),
            "wrist": float(wrist_mass.item()),
            "action_suffix": float(suffix_mass.item()),
            "total": float(total_mass.item()),
            "all_finite": all_finite,
        },
    }
    return effective_mask, trace


def tensor_sha256_identity(tensor: torch.Tensor) -> dict[str, Any]:
    """Hash the exact detached tensor bytes used by the deployed path."""
    canonical = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256(canonical.view(torch.uint8).numpy().tobytes()).hexdigest()
    return {
        "sha256": digest,
        "shape": list(canonical.shape),
        "dtype": str(canonical.dtype).removeprefix("torch."),
    }


def normalize_trace_indices(
    indices: Optional[Sequence[int]],
    *,
    size: int,
    argument_name: str,
) -> list[int]:
    if indices is None:
        selected = [] if size <= 0 else [0] if size == 1 else [0, size - 1]
    else:
        selected = list(indices)
    invalid = [
        index
        for index in selected
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= size
    ]
    if invalid:
        raise ValueError(
            f"`{argument_name}` must be integer indices in [0, {size}), got {invalid}."
        )
    return sorted(set(selected))


def describe_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    """Return shape and runtime identity without scanning tensor values."""
    detached = tensor.detach()
    try:
        data_ptr = int(detached.data_ptr())
    except RuntimeError:
        data_ptr = 0
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype).removeprefix("torch."),
        "device": str(detached.device),
        "numel": int(detached.numel()),
        "identity": {
            "python_id": int(id(tensor)),
            "data_ptr": data_ptr,
        },
    }


def summarize_tensor(tensor: torch.Tensor, *, include_tensor: bool = False) -> dict[str, Any]:
    """Build a JSON-safe tensor summary, optionally carrying a detached CPU copy."""
    detached = tensor.detach()
    if detached.is_complex():
        stats_tensor = detached.abs().to(dtype=torch.float32)
    else:
        stats_tensor = detached.to(dtype=torch.float32)
    finite_mask = torch.isfinite(stats_tensor)
    finite_count = int(finite_mask.sum().item())
    finite_values = stats_tensor[finite_mask]

    if finite_count:
        mean = float(finite_values.mean().item())
        std = float(finite_values.std(unbiased=False).item())
        minimum = float(finite_values.min().item())
        maximum = float(finite_values.max().item())
        l2_norm = float(torch.linalg.vector_norm(finite_values).item())
    else:
        mean = std = minimum = maximum = l2_norm = None

    summary = describe_tensor(tensor)
    summary.update(
        {
            "finite_count": finite_count,
            "all_finite": finite_count == summary["numel"],
            "mean": mean,
            "std": std,
            "min": minimum,
            "max": maximum,
            "l2_norm": l2_norm,
        }
    )
    if include_tensor:
        summary["tensor"] = detached.to(device="cpu").clone()
    return summary
