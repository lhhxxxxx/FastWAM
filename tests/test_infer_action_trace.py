import json
import types

import pytest
import torch
import torch.nn as nn

from fastwam.models.wan22.action_trace import (
    dual_camera_action_query_routing,
    dual_camera_video_token_indices,
    tensor_sha256_identity,
)
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.mot import MoT


class _TinyExpert(nn.Module):
    def __init__(self, *, action_dim=None, num_layers=3):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock() for _ in range(num_layers)])
        self.num_heads = 1
        self.attn_head_dim = 2
        self.use_gradient_checkpointing = False
        self.action_dim = action_dim


class _TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = types.SimpleNamespace(o=nn.Linear(2, 2))
        with torch.no_grad():
            self.self_attn.o.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            self.self_attn.o.bias.copy_(torch.tensor([5.0, 7.0]))


class _TinyVideoExpert(_TinyExpert):
    video_attention_mask_mode = "first_frame_causal"
    fuse_vae_embedding_in_latents = False

    def __init__(self, *, num_layers=3):
        super().__init__(num_layers=num_layers)

    def pre_dit(self, **kwargs):
        del kwargs
        tokens = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        return {
            "tokens": tokens,
            "freqs": torch.zeros(2, 1, 2),
            "t_mod": torch.zeros(1, 6, 2),
            "context": torch.zeros(1, 1, 2),
            "context_mask": torch.ones(1, 2, 1, dtype=torch.bool),
            "meta": {"tokens_per_frame": 2},
        }

    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        del video_tokens_per_frame
        return torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)


class _TinyActionExpert(_TinyExpert):
    def __init__(self, *, num_layers=3):
        super().__init__(action_dim=2, num_layers=num_layers)

    def pre_dit(self, action_tokens, timestep, context, context_mask):
        del context_mask
        return {
            "tokens": action_tokens + timestep.reshape(1, 1, 1) / 1000.0,
            "freqs": torch.zeros(action_tokens.shape[1], 1, 2),
            "t_mod": torch.zeros(1, 6, 2),
            "context": context,
            "context_mask": torch.ones(1, action_tokens.shape[1], context.shape[1], dtype=torch.bool),
        }

    def post_dit(self, tokens, pre_state):
        del pre_state
        return tokens * 0.125


class _TinyVAE(nn.Module):
    def encode(self, images, **kwargs):
        del images, kwargs
        return [torch.ones(2, 1, 1, 1)]


def _build_model(*, num_layers=3, stable_post=False):
    video = _TinyVideoExpert(num_layers=num_layers)
    action = _TinyActionExpert(num_layers=num_layers)
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)

    def build_io(self, expert, block, x, freqs, t_mod):
        del self, expert, block, freqs, t_mod
        scalar = torch.zeros((), dtype=x.dtype, device=x.device)
        return x, x + 1.0, x + 2.0, x, scalar, scalar, scalar, scalar, False

    mot._expected_video_cache = None
    mot._action_layer_index = 0
    mot._prefix_observations = []

    original_prefill = mot.prefill_video_cache

    def prefill(self, **kwargs):
        cache = original_prefill(**kwargs)
        self._expected_video_cache = cache
        self._action_layer_index = 0
        return cache

    def mixed(self, q_cat, k_cat, v_cat, attention_mask):
        del attention_mask
        query_len = q_cat.shape[1]
        if k_cat.shape[1] > query_len:
            cache = self._expected_video_cache[self._action_layer_index]
            video_len = cache["k"].shape[1]
            self._prefix_observations.append(
                {
                    "layer": self._action_layer_index,
                    "k_aligned": torch.equal(k_cat[:, :video_len], cache["k"]),
                    "v_aligned": torch.equal(v_cat[:, :video_len], cache["v"]),
                    "k_suffix_is_action": torch.equal(
                        k_cat[:, video_len:],
                        q_cat + 1.0,
                    ),
                    "v_suffix_is_action": torch.equal(
                        v_cat[:, video_len:],
                        q_cat + 2.0,
                    ),
                }
            )
            self._action_layer_index = (self._action_layer_index + 1) % self.num_layers
        return q_cat + 10.0 * k_cat[:, :query_len] + 100.0 * v_cat[:, :query_len]

    def post(self, residual_x, mixed_slice, **kwargs):
        del self, kwargs
        return residual_x if stable_post else residual_x + mixed_slice

    mot._build_expert_attention_io = types.MethodType(build_io, mot)
    mot.prefill_video_cache = types.MethodType(prefill, mot)
    mot._mixed_attention = types.MethodType(mixed, mot)
    mot._apply_post_with_optional_checkpoint = types.MethodType(post, mot)

    return FastWAM(
        video_expert=video,
        action_expert=action,
        mot=mot,
        vae=_TinyVAE(),
        text_dim=2,
        device="cpu",
        torch_dtype=torch.float32,
    )


def _infer(model, **kwargs):
    return model.infer_action(
        prompt=None,
        input_image=torch.zeros(3, 16, 16),
        action_horizon=2,
        context=torch.zeros(1, 1, 2),
        context_mask=torch.ones(1, 1, dtype=torch.bool),
        num_inference_steps=3,
        seed=7,
        **kwargs,
    )


def test_trace_off_is_numerically_equivalent_and_keeps_return_contract():
    model = _build_model()

    baseline = _infer(model)
    traced = _infer(model, return_action_trace=True)

    assert baseline.keys() == {"action"}
    assert torch.equal(
        baseline["action"],
        torch.tensor(
            [
                [-401647.0, -540533.375],
                [-679420.0, -818307.0625],
            ]
        ),
    )
    assert torch.equal(baseline["action"], traced["action"])


def test_trace_off_does_not_pass_trace_controls_into_deployed_cache_forward():
    model = _build_model()
    original_forward = model.mot.forward_action_with_video_cache
    observed_kwargs = []

    def forward(*args, **kwargs):
        observed_kwargs.append(set(kwargs))
        return original_forward(*args, **kwargs)

    model.mot.forward_action_with_video_cache = forward
    baseline = _infer(model)
    selectors_while_off = _infer(
        model,
        trace_layers=[1],
        trace_denoise_steps=[1],
        trace_include_tensors=True,
    )

    assert baseline.keys() == {"action"}
    assert torch.equal(baseline["action"], selectors_while_off["action"])
    assert observed_kwargs
    for names in observed_kwargs:
        assert "return_action_trace" not in names
        assert "trace_layers" not in names
        assert "trace_include_tensors" not in names
        assert "trace_action_query_video_value_residual_contribution" not in names
        assert "dual_camera_routing_mode" not in names


def test_query_conditioned_video_value_contribution_is_bias_free_and_additive():
    video = _TinyVideoExpert()
    action = _TinyActionExpert()
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)
    block = action.blocks[0]
    q_action = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    k_video = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    k_action = torch.tensor([[[1.0, 1.0], [-1.0, 1.0]]])
    v_video = torch.tensor([[[2.0, 1.0], [1.0, 3.0]]])
    v_action = torch.tensor([[[4.0, 2.0], [2.0, 5.0]]])
    k_joint = torch.cat([k_video, k_action], dim=1)
    v_joint = torch.cat([v_video, v_action], dim=1)
    mask = torch.ones(2, 4, dtype=torch.bool)
    gate = torch.tensor([[[0.5, 1.5]]])

    contribution = mot._query_conditioned_video_value_residual_contribution(
        block=block,
        q_action=q_action,
        k_joint=k_joint,
        v_video=v_video,
        v_action=v_action,
        action_attention_mask=mask,
        gate_msa=gate,
    )
    mixed_full = mot._mixed_attention(q_action, k_joint, v_joint, mask)
    mixed_action = mot._mixed_attention(
        q_action,
        k_joint,
        torch.cat([torch.zeros_like(v_video), v_action], dim=1),
        mask,
    )
    action_contribution = gate * torch.nn.functional.linear(
        mixed_action, block.self_attn.o.weight, bias=None
    )
    full_update = gate * block.self_attn.o(mixed_full)
    shared_bias = gate * block.self_attn.o.bias

    torch.testing.assert_close(
        full_update,
        contribution + action_contribution + shared_bias,
        rtol=1e-5,
        atol=1e-6,
    )
    assert contribution.shape == (1, 2, 2)
    assert torch.isfinite(contribution).all()


def test_layer15_step3_contribution_trace_is_default_off_and_exact_action_noop():
    model = _build_model(num_layers=16, stable_post=True)
    kwargs = {
        "prompt": None,
        "input_image": torch.zeros(3, 16, 16),
        "action_horizon": 4,
        "context": torch.zeros(1, 1, 2),
        "context_mask": torch.ones(1, 1, dtype=torch.bool),
        "num_inference_steps": 4,
        "seed": 7,
    }

    baseline = model.infer_action(**kwargs)
    ordinary_trace = model.infer_action(
        **kwargs,
        return_action_trace=True,
        trace_layers=[15],
        trace_denoise_steps=[3],
        trace_include_tensors=True,
    )
    contribution_trace = model.infer_action(
        **kwargs,
        return_action_trace=True,
        trace_layers=[15],
        trace_denoise_steps=[3],
        trace_include_tensors=True,
        trace_action_query_video_value_residual_contribution=True,
    )

    assert torch.equal(baseline["action"], ordinary_trace["action"])
    assert torch.equal(baseline["action"], contribution_trace["action"])
    ordinary_attention = ordinary_trace["action_trace"]["denoise_steps"]["3"][
        "layers"
    ]["15"]["video_kv_attention"]
    assert "action_query_video_value_residual_contribution" not in ordinary_attention
    traced = contribution_trace["action_trace"]
    assert traced["action_query_video_value_residual_contribution"] == {
        "enabled": True,
        "interface_family": "fastwam_layer15_action_query_video_value_residual_contribution",
        "layer": 15,
        "denoise_step": 3,
        "kernel_weights_semantics": "not_exposed_or_claimed",
    }
    summary = traced["denoise_steps"]["3"]["layers"]["15"][
        "video_kv_attention"
    ]["action_query_video_value_residual_contribution"]
    assert summary["interface_family"] == (
        "fastwam_layer15_action_query_video_value_residual_contribution"
    )
    assert summary["coordinate"] == {
        "layer": 15,
        "denoise_step": 3,
        "recipient": "action_queries",
        "source": "first_frame_video_value_cache",
        "joint_key_normalization": True,
        "action_value_suffix": "zeroed_for_additive_decomposition",
        "output_projection": "bias_free_o_weight",
        "residual_gate": "gate_msa",
    }
    assert summary["tensor"]["shape"] == [1, 4, 2]
    assert summary["tensor"]["all_finite"] is True
    assert summary["tensor"]["tensor"].dtype == torch.float32


def test_contribution_trace_rejects_any_coordinate_other_than_layer15_step3_horizon4():
    model = _build_model(num_layers=16, stable_post=True)
    common = {
        "prompt": None,
        "input_image": torch.zeros(3, 16, 16),
        "action_horizon": 4,
        "context": torch.zeros(1, 1, 2),
        "context_mask": torch.ones(1, 1, dtype=torch.bool),
        "num_inference_steps": 4,
        "seed": 7,
        "return_action_trace": True,
        "trace_include_tensors": True,
        "trace_action_query_video_value_residual_contribution": True,
    }
    for mutation in (
        {"trace_layers": [14], "trace_denoise_steps": [3]},
        {"trace_layers": [15], "trace_denoise_steps": [2]},
        {"trace_layers": [15], "trace_denoise_steps": [3], "action_horizon": 3},
    ):
        with pytest.raises(ValueError, match="layer 15.*step 3.*horizon 4"):
            model.infer_action(**dict(common, **mutation))


def test_trace_default_selection_is_bounded_to_layer_and_step_endpoints():
    trace = _infer(_build_model(), return_action_trace=True)["action_trace"]

    assert trace["selected_layers"] == [0, 2]
    assert trace["selected_denoise_steps"] == [0, 2]
    assert set(trace["conditioning"]["video_kv_cache"]["layers"]) == {"0", "2"}
    assert set(trace["denoise_steps"]) == {"0", "2"}


def test_trace_schema_counts_filters_and_finite_summaries():
    trace = _infer(
        _build_model(),
        return_action_trace=True,
        trace_layers=[2, 0],
        trace_denoise_steps=[2, 0],
    )["action_trace"]

    assert trace["schema_version"] == "fastwam.infer_action_trace.v1"
    assert trace["inference_path"] == "infer_action"
    assert trace["conditioning"]["type"] == "first_frame_video_kv_cache"
    assert trace["selected_layers"] == [0, 2]
    assert trace["selected_denoise_steps"] == [0, 2]
    assert set(trace["denoise_steps"]) == {"0", "2"}
    assert set(trace["conditioning"]["video_kv_cache"]["layers"]) == {"0", "2"}

    for step_key, step in trace["denoise_steps"].items():
        assert step["step_index"] == int(step_key)
        assert set(step["layers"]) == {"0", "2"}
        assert set(step["x_t"]) == {"before", "after"}
        assert set(step["predicted_action"]) == {"output", "update"}
        assert isinstance(step["scheduler"]["timestep"], float)
        assert isinstance(step["scheduler"]["dt"], float)
        assert step["scheduler"]["timestep_shape"] == []
        assert step["scheduler"]["dt_shape"] == []
        assert step["scheduler"]["all_finite"] is True
        for summary in (
            step["x_t"]["before"],
            step["x_t"]["after"],
            step["predicted_action"]["output"],
            step["predicted_action"]["update"],
        ):
            assert summary["all_finite"] is True
            assert summary["finite_count"] == summary["numel"]
            assert summary["shape"] == [1, 2, 2]

        for layer_key, layer in step["layers"].items():
            assert layer["action_hidden"]["pre"]["all_finite"] is True
            assert layer["action_hidden"]["post"]["all_finite"] is True
            attention_kv = layer["video_kv_attention"]
            assert attention_kv["source_cache"]["source"] == "first_frame_video_prefill"
            assert (
                attention_kv["source_cache"]["storage_role"]
                == "source_copied_into_attention_video_prefix"
            )
            assert attention_kv["attention_inputs"]["consumed_by"] == "action_queries"
            assert attention_kv["attention_inputs"]["construction"] == "video_prefix_then_action_suffix"
            cached = trace["conditioning"]["video_kv_cache"]["layers"][layer_key]
            for name in ("k", "v"):
                source = attention_kv["source_cache"][name]
                consumed = attention_kv["attention_inputs"][name]
                alignment = attention_kv["video_prefix_alignment"][name]
                assert source["identity"] == cached[name]["identity"]
                assert source["identity"]["data_ptr"] != consumed["identity"]["data_ptr"]
                assert consumed["shape"] == [1, 4, 2]
                assert alignment["source_field"] == f"source_cache.{name}"
                assert alignment["attention_field"] == f"attention_inputs.{name}"
                assert alignment["slice"] == {"dim": 1, "start": 0, "stop": 2}
                assert alignment["value_alignment"] == "by_torch_cat_construction"
                assert alignment["shares_source_storage"] is False
                assert "mean" not in source
                assert "all_finite" not in source

    observations = _build_model()
    _infer(
        observations,
        return_action_trace=True,
        trace_layers=[0, 1, 2],
        trace_denoise_steps=[0],
    )
    assert len(observations.mot._prefix_observations) == 9
    assert [item["layer"] for item in observations.mot._prefix_observations] == [0, 1, 2] * 3
    assert all(item["k_aligned"] for item in observations.mot._prefix_observations)
    assert all(item["v_aligned"] for item in observations.mot._prefix_observations)
    assert all(item["k_suffix_is_action"] for item in observations.mot._prefix_observations)
    assert all(item["v_suffix_is_action"] for item in observations.mot._prefix_observations)

    json.dumps(trace)


def test_trace_selected_layer_filtering_and_optional_tensor_capture():
    output = _infer(
        _build_model(),
        return_action_trace=True,
        trace_layers=[1],
        trace_denoise_steps=[1],
        trace_include_tensors=True,
    )
    trace = output["action_trace"]

    assert set(trace["denoise_steps"]) == {"1"}
    assert set(trace["denoise_steps"]["1"]["layers"]) == {"1"}
    assert isinstance(trace["denoise_steps"]["1"]["x_t"]["before"]["tensor"], torch.Tensor)
    assert isinstance(
        trace["conditioning"]["video_kv_cache"]["layers"]["1"]["k"]["tensor"],
        torch.Tensor,
    )
    source_cache = trace["denoise_steps"]["1"]["layers"]["1"]["video_kv_attention"]["source_cache"]
    attention_inputs = trace["denoise_steps"]["1"]["layers"]["1"]["video_kv_attention"]["attention_inputs"]
    assert "tensor" not in source_cache["k"]
    assert "tensor" not in attention_inputs["k"]
    assert trace["denoise_steps"]["1"]["x_t"]["before"]["tensor"].device.type == "cpu"


def test_dual_camera_indices_are_interleaved_49_token_half_grids():
    indices = dual_camera_video_token_indices((1, 7, 14))

    assert indices["agent"] == [14 * row + col for row in range(7) for col in range(7)]
    assert indices["wrist"] == [
        14 * row + col for row in range(7) for col in range(7, 14)
    ]
    assert len(indices["agent"]) == len(indices["wrist"]) == 49
    assert set(indices["agent"]).isdisjoint(indices["wrist"])
    assert sorted(indices["agent"] + indices["wrist"]) == list(range(98))
    assert indices["agent"] != list(range(49))

    with pytest.raises(ValueError, match="1x7x14"):
        dual_camera_video_token_indices((1, 14, 7))


def test_tensor_sha256_identity_supports_exact_bfloat16_storage_bytes():
    value = torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16)

    identity = tensor_sha256_identity(value)

    assert identity["shape"] == [1, 2]
    assert identity["dtype"] == "bfloat16"
    assert len(identity["sha256"]) == 64


@pytest.mark.parametrize(
    ("mode", "expected_agent", "expected_wrist", "expected_suffix"),
    (
        ("none", 49 / 102, 49 / 102, 4 / 102),
        ("block_wrist", 49 / 53, 0.0, 4 / 53),
        ("block_agent", 0.0, 49 / 53, 4 / 53),
    ),
)
def test_dual_camera_routing_reports_scalar_mass_and_equal_cardinality_masks(
    mode,
    expected_agent,
    expected_wrist,
    expected_suffix,
):
    q_action = torch.zeros(1, 4, 4)
    k_joint = torch.zeros(1, 102, 4)
    base_mask = torch.ones(4, 102, dtype=torch.bool)

    effective_mask, trace = dual_camera_action_query_routing(
        q_action=q_action,
        k_joint=k_joint,
        action_attention_mask=base_mask,
        num_heads=2,
        grid_size=(1, 7, 14),
        intervention_mode=mode,
    )

    assert trace["coordinate"] == {
        "layer": 0,
        "denoise_step": 0,
        "recipient": "action_queries",
        "video_grid": [1, 7, 14],
    }
    assert trace["camera_token_indices"]["agent"] == [
        14 * row + col for row in range(7) for col in range(7)
    ]
    assert trace["camera_token_indices"]["wrist"] == [
        14 * row + col for row in range(7) for col in range(7, 14)
    ]
    assert trace["mask"]["blocked_token_count"] == (0 if mode == "none" else 49)
    assert trace["mask"]["agent_token_count"] == 49
    assert trace["mask"]["wrist_token_count"] == 49
    assert trace["attention_mass"]["agent"] == pytest.approx(expected_agent)
    assert trace["attention_mass"]["wrist"] == pytest.approx(expected_wrist)
    assert trace["attention_mass"]["action_suffix"] == pytest.approx(expected_suffix)
    assert trace["attention_mass"]["total"] == pytest.approx(1.0)
    assert trace["attention_mass"]["all_finite"] is True
    if mode == "none":
        assert effective_mask is base_mask
    else:
        assert effective_mask is not base_mask
        blocked = (
            trace["camera_token_indices"]["wrist"]
            if mode == "block_wrist"
            else trace["camera_token_indices"]["agent"]
        )
        assert not effective_mask[:, blocked].any()


def _configure_dual_camera_grid(model):
    def pre_dit(**kwargs):
        del kwargs
        return {
            "tokens": torch.arange(196, dtype=torch.float32).reshape(1, 98, 2),
            "freqs": torch.zeros(98, 1, 2),
            "t_mod": torch.zeros(1, 6, 2),
            "context": torch.zeros(1, 1, 2),
            "context_mask": torch.ones(1, 98, 1, dtype=torch.bool),
            "meta": {"grid_size": (1, 7, 14), "tokens_per_frame": 98},
        }

    model.video_expert.pre_dit = pre_dit
    return model


def test_layer0_step0_dual_camera_explicit_none_has_exact_parity_and_noise_identity():
    model = _configure_dual_camera_grid(_build_model(stable_post=True))
    common = {
        "prompt": None,
        "input_image": torch.zeros(3, 224, 448),
        "action_horizon": 4,
        "context": torch.zeros(1, 1, 2),
        "context_mask": torch.ones(1, 1, dtype=torch.bool),
        "num_inference_steps": 2,
        "seed": 7,
    }

    baseline = model.infer_action(**common)
    explicit_none = model.infer_action(
        **common,
        return_action_trace=True,
        trace_layers=[0],
        trace_denoise_steps=[0],
        dual_camera_routing_mode="none",
    )

    assert torch.equal(baseline["action"], explicit_none["action"])
    assert torch.isfinite(explicit_none["action"]).all()
    identity = explicit_none["action_trace"]["initial_noise_identity"]
    assert identity["shape"] == [1, 4, 2]
    assert identity["dtype"] == "float32"
    assert len(identity["sha256"]) == 64
    routing = explicit_none["action_trace"]["denoise_steps"]["0"]["layers"]["0"][
        "video_kv_attention"
    ]["dual_camera_action_query_routing"]
    assert routing["intervention_mode"] == "none"
    assert routing["mask"]["blocked_token_count"] == 0
    assert routing["attention_mass"]["all_finite"] is True


@pytest.mark.parametrize("mode", ("block_wrist", "block_agent"))
def test_layer0_step0_dual_camera_active_masks_have_finite_action_output(mode):
    model = _configure_dual_camera_grid(_build_model(stable_post=True))

    output = model.infer_action(
        prompt=None,
        input_image=torch.zeros(3, 224, 448),
        action_horizon=4,
        context=torch.zeros(1, 1, 2),
        context_mask=torch.ones(1, 1, dtype=torch.bool),
        num_inference_steps=2,
        seed=7,
        return_action_trace=True,
        trace_layers=[0],
        trace_denoise_steps=[0],
        dual_camera_routing_mode=mode,
    )

    assert torch.isfinite(output["action"]).all()
    routing = output["action_trace"]["denoise_steps"]["0"]["layers"]["0"][
        "video_kv_attention"
    ]["dual_camera_action_query_routing"]
    assert routing["intervention_mode"] == mode
    assert routing["mask"]["blocked_token_count"] == 49
    assert routing["attention_mass"]["wrist" if mode == "block_wrist" else "agent"] == 0.0
