from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn


@dataclass(frozen=True)
class StateDictLoadReport:
    checkpoint_component_present: bool
    strict: bool
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    model_key_count: int
    checkpoint_key_count: int
    loaded_key_count: int
    key_coverage: float
    model_parameter_count: int
    loaded_parameter_count: int
    parameter_coverage: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["missing_keys"] = list(self.missing_keys)
        payload["unexpected_keys"] = list(self.unexpected_keys)
        return payload


def load_state_dict_with_report(
    module: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = False,
) -> StateDictLoadReport:
    """Load a state dict and report key and unique-parameter coverage."""
    incompatible = module.load_state_dict(state_dict, strict=strict)
    return _build_report(
        module,
        checkpoint_component_present=True,
        strict=strict,
        checkpoint_key_count=len(state_dict),
        missing_keys=tuple(sorted(incompatible.missing_keys)),
        unexpected_keys=tuple(sorted(incompatible.unexpected_keys)),
    )


def missing_state_dict_component_report(module: nn.Module) -> StateDictLoadReport:
    """Report a model component absent from a checkpoint without mutating it."""
    return _build_report(
        module,
        checkpoint_component_present=False,
        strict=False,
        checkpoint_key_count=0,
        missing_keys=tuple(sorted(module.state_dict())),
        unexpected_keys=(),
    )


def _build_report(
    module: nn.Module,
    *,
    checkpoint_component_present: bool,
    strict: bool,
    checkpoint_key_count: int,
    missing_keys: tuple[str, ...],
    unexpected_keys: tuple[str, ...],
) -> StateDictLoadReport:
    model_state = module.state_dict()
    loaded_keys = set(model_state) - set(missing_keys)

    parameter_groups: dict[int, dict[str, Any]] = {}
    for name, parameter in module.named_parameters(remove_duplicate=False):
        group = parameter_groups.setdefault(
            id(parameter),
            {"numel": int(parameter.numel()), "aliases": set()},
        )
        group["aliases"].add(name)

    model_key_count = len(model_state)
    model_parameter_count = sum(group["numel"] for group in parameter_groups.values())
    loaded_key_count = len(loaded_keys)
    loaded_parameter_count = sum(
        group["numel"]
        for group in parameter_groups.values()
        if group["aliases"].intersection(loaded_keys)
    )

    return StateDictLoadReport(
        checkpoint_component_present=checkpoint_component_present,
        strict=bool(strict),
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
        model_key_count=model_key_count,
        checkpoint_key_count=checkpoint_key_count,
        loaded_key_count=loaded_key_count,
        key_coverage=(loaded_key_count / model_key_count) if model_key_count else 1.0,
        model_parameter_count=model_parameter_count,
        loaded_parameter_count=loaded_parameter_count,
        parameter_coverage=(
            loaded_parameter_count / model_parameter_count if model_parameter_count else 1.0
        ),
    )
