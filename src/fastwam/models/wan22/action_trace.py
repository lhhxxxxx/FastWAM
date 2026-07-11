from __future__ import annotations

from typing import Any, Optional, Sequence

import torch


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
