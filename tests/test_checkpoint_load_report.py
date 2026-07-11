import pytest
import torch
import torch.nn as nn

from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.helpers.state_dict_report import load_state_dict_with_report


def test_non_strict_load_report_has_missing_unexpected_and_coverage():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    state_dict = model.state_dict()
    partial = {
        "0.weight": state_dict["0.weight"].clone(),
        "0.bias": state_dict["0.bias"].clone(),
        "1.weight": state_dict["1.weight"].clone(),
        "obsolete.weight": torch.ones(3),
    }

    report = load_state_dict_with_report(model, partial, strict=False)
    payload = report.to_dict()

    assert payload["missing_keys"] == ["1.bias"]
    assert payload["unexpected_keys"] == ["obsolete.weight"]
    assert payload["model_key_count"] == 4
    assert payload["checkpoint_key_count"] == 4
    assert payload["loaded_key_count"] == 3
    assert payload["key_coverage"] == pytest.approx(0.75)
    assert payload["model_parameter_count"] == 9
    assert payload["loaded_parameter_count"] == 8
    assert payload["parameter_coverage"] == pytest.approx(8.0 / 9.0)


def test_fastwam_checkpoint_report_is_opt_in_and_default_return_stays_compatible(tmp_path):
    class Holder:
        def __init__(self):
            self.mot = nn.Linear(2, 1)
            self.video_expert = nn.Linear(2, 1)
            self.proprio_encoder = None

    source = Holder()
    checkpoint = {
        "mot": {
            "weight": source.mot.weight.detach().clone(),
            "obsolete": torch.ones(1),
        },
        "step": 12,
    }
    path = tmp_path / "partial.pt"
    torch.save(checkpoint, path)

    default_payload = FastWAM.load_checkpoint(Holder(), path)
    reported_payload, reports = FastWAM.load_checkpoint(
        Holder(),
        path,
        return_load_report=True,
    )

    assert default_payload["step"] == 12
    assert isinstance(default_payload, dict)
    assert reported_payload["step"] == 12
    assert reports["mot"]["missing_keys"] == ["bias"]
    assert reports["mot"]["unexpected_keys"] == ["obsolete"]
    assert reports["mot"]["key_coverage"] == pytest.approx(0.5)


def test_fastwam_checkpoint_report_includes_present_proprio_encoder(tmp_path):
    class Holder:
        def __init__(self):
            self.mot = nn.Linear(2, 1)
            self.video_expert = nn.Linear(2, 1)
            self.proprio_encoder = nn.Linear(3, 2)

    source = Holder()
    path = tmp_path / "with_proprio.pt"
    torch.save(
        {
            "mot": source.mot.state_dict(),
            "proprio_encoder": source.proprio_encoder.state_dict(),
        },
        path,
    )

    _, reports = FastWAM.load_checkpoint(Holder(), path, return_load_report=True)

    assert reports["proprio_encoder"]["checkpoint_component_present"] is True
    assert reports["proprio_encoder"]["key_coverage"] == pytest.approx(1.0)
    assert reports["proprio_encoder"]["parameter_coverage"] == pytest.approx(1.0)


def test_fastwam_checkpoint_report_marks_missing_proprio_component_without_mutation(tmp_path):
    class Holder:
        def __init__(self):
            self.mot = nn.Linear(2, 1)
            self.video_expert = nn.Linear(2, 1)
            self.proprio_encoder = nn.Linear(3, 2)

    model = Holder()
    before = {key: value.detach().clone() for key, value in model.proprio_encoder.state_dict().items()}
    path = tmp_path / "without_proprio.pt"
    torch.save({"mot": model.mot.state_dict()}, path)

    _, reports = FastWAM.load_checkpoint(model, path, return_load_report=True)

    report = reports["proprio_encoder"]
    assert report["checkpoint_component_present"] is False
    assert report["missing_keys"] == ["bias", "weight"]
    assert report["key_coverage"] == pytest.approx(0.0)
    assert report["parameter_coverage"] == pytest.approx(0.0)
    for key, value in model.proprio_encoder.state_dict().items():
        assert torch.equal(value, before[key])


def test_parameter_coverage_counts_tied_parameter_once_and_resolves_all_aliases():
    class TiedWeights(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(2, 2, bias=False)
            self.right = nn.Linear(2, 2, bias=False)
            self.right.weight = self.left.weight

    model = TiedWeights()
    state_dict = model.state_dict()
    report = load_state_dict_with_report(
        model,
        {"right.weight": state_dict["right.weight"].clone()},
        strict=False,
    ).to_dict()

    assert report["missing_keys"] == ["left.weight"]
    assert report["model_key_count"] == 2
    assert report["loaded_key_count"] == 1
    assert report["key_coverage"] == pytest.approx(0.5)
    assert report["model_parameter_count"] == 4
    assert report["loaded_parameter_count"] == 4
    assert report["parameter_coverage"] == pytest.approx(1.0)
