import json
import types

import torch
import torch.nn as nn

from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.mot import MoT


class _TinyExpert(nn.Module):
    def __init__(self, *, action_dim=None):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
        self.num_heads = 1
        self.attn_head_dim = 2
        self.use_gradient_checkpointing = False
        self.action_dim = action_dim


class _TinyVideoExpert(_TinyExpert):
    video_attention_mask_mode = "first_frame_causal"
    fuse_vae_embedding_in_latents = False

    def __init__(self):
        super().__init__()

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
    def __init__(self):
        super().__init__(action_dim=2)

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


def _build_model():
    video = _TinyVideoExpert()
    action = _TinyActionExpert()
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
        return residual_x + mixed_slice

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
