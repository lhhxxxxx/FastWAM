import types

import pytest
import torch
import torch.nn as nn

from fastwam.models.wan22.fastwam_joint import FastWAMJoint
from fastwam.models.wan22.mot import MoT


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.num_heads = 1
        self.attn_head_dim = 1
        self.use_gradient_checkpointing = False


class _TinyVideoExpert(_TinyExpert):
    fuse_vae_embedding_in_latents = False

    def pre_dit(self, x, timestep, context, context_mask, **kwargs):
        del timestep, kwargs
        return {
            "tokens": x,
            "freqs": torch.empty(0),
            "t_mod": torch.empty(0),
            "context": context,
            "context_mask": context_mask,
            "meta": {"tokens_per_frame": 2},
        }

    def post_dit(self, tokens, pre_state):
        del pre_state
        return tokens

    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        del video_tokens_per_frame
        return torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)


class _TinyActionExpert(_TinyExpert):
    action_dim = 1

    def pre_dit(self, action_tokens, timestep, context, context_mask):
        del timestep
        return {
            "tokens": action_tokens,
            "freqs": torch.empty(0),
            "t_mod": torch.empty(0),
            "context": context,
            "context_mask": context_mask,
        }

    def post_dit(self, tokens, pre_state):
        del pre_state
        return tokens


def _kv(values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, -1, 1)


def _masked_mixed(q_cat, k_cat, v_cat, attention_mask):
    weights = attention_mask.to(dtype=q_cat.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    return q_cat + torch.einsum("qk,bkd->bqd", weights, k_cat + v_cat)


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("identity", [0, 1, 2, 3, 4, 5]),
        ("ordered_donor", [0, 1, 102, 103, 104, 105]),
        ("time_reversed_donor", [100, 101, 104, 105, 102, 103]),
        ("source_only", [100, 101, 2, 3, 4, 5]),
        ("full_donor", [100, 101, 102, 103, 104, 105]),
        ("rescue", [0, 1, 102, 103, 104, 105]),
    ],
)
def test_future_stream_transplant_arms_select_fixed_frame_blocks(arm, expected):
    recipient = _kv(range(6))
    donor = _kv(range(100, 106))

    transplanted_k, transplanted_v = MoT._full_path_future_video_kv_transplant(
        recipient_k=recipient,
        recipient_v=recipient + 10,
        donor_k=donor,
        donor_v=donor + 10,
        tokens_per_frame=2,
        arm=arm,
    )

    torch.testing.assert_close(transplanted_k, _kv(expected))
    torch.testing.assert_close(transplanted_v, _kv(expected) + 10)


def _build_mot():
    mot = MoT(
        {"video": _TinyExpert(), "action": _TinyExpert()},
        mot_checkpoint_mixed_attn=False,
    )

    def build_io(self, expert, block, x, freqs, t_mod):
        del self, expert, block, freqs, t_mod
        scalar = torch.zeros((), dtype=x.dtype, device=x.device)
        return x, x + 10, x + 20, x, scalar, scalar, scalar, scalar, False

    def mixed(self, q_cat, k_cat, v_cat, attention_mask):
        del self
        return _masked_mixed(q_cat, k_cat, v_cat, attention_mask)

    def post(self, residual_x, mixed_slice, **kwargs):
        del self, kwargs
        return residual_x + mixed_slice

    mot._build_expert_attention_io = types.MethodType(build_io, mot)
    mot._mixed_attention = types.MethodType(mixed, mot)
    mot._apply_post_with_optional_checkpoint = types.MethodType(post, mot)
    return mot


def _build_joint_model():
    video = _TinyVideoExpert()
    action = _TinyActionExpert()
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)

    def build_io(self, expert, block, x, freqs, t_mod):
        del self, expert, block, freqs, t_mod
        scalar = torch.zeros((), dtype=x.dtype, device=x.device)
        return x, x + 10, x + 20, x, scalar, scalar, scalar, scalar, False

    def mixed(self, q_cat, k_cat, v_cat, attention_mask):
        del self
        return _masked_mixed(q_cat, k_cat, v_cat, attention_mask)

    def post(self, residual_x, mixed_slice, **kwargs):
        del self, kwargs
        return residual_x + mixed_slice

    mot._build_expert_attention_io = types.MethodType(build_io, mot)
    mot._mixed_attention = types.MethodType(mixed, mot)
    mot._apply_post_with_optional_checkpoint = types.MethodType(post, mot)
    return FastWAMJoint(
        video_expert=video,
        action_expert=action,
        mot=mot,
        vae=nn.Identity(),
        text_dim=1,
        device="cpu",
        torch_dtype=torch.float32,
    )


def _forward(mot, transplant=None):
    video = _kv(range(6))
    action = _kv([20, 21])
    attention_mask = torch.zeros(8, 8, dtype=torch.bool)
    attention_mask[:6, :6] = True
    attention_mask[6:, :] = True
    return mot(
        embeds_all={"video": video, "action": action},
        attention_mask=attention_mask,
        freqs_all={"video": torch.empty(0), "action": torch.empty(0)},
        context_all={"video": None, "action": None},
        t_mod_all={"video": torch.empty(0), "action": torch.empty(0)},
        future_stream_transplant=transplant,
    )


def test_identity_is_exact_native_noop_without_donor_branch():
    mot = _build_mot()
    native = _forward(mot)
    identity, trace = _forward(
        mot,
        {
            "arm": "identity",
            "video_tokens_per_frame": 2,
        },
    )

    assert set(identity) == {"video", "action"}
    assert torch.equal(identity["video"], native["video"])
    assert torch.equal(identity["action"], native["action"])
    assert trace["identity_exact"] is True
    assert all(row["action_mediation_l2"] == 0.0 for row in trace["layers"].values())


def test_ordered_future_transplant_changes_only_action_query_mixed_slice():
    mot = _build_mot()
    native = _forward(mot)
    transplanted, trace = _forward(
        mot,
        {
            "arm": "ordered_donor",
            "video_tokens_per_frame": 2,
            "donor_video_tokens": _kv(range(100, 106)),
            "donor_video_freqs": torch.empty(0),
            "donor_video_t_mod": torch.empty(0),
            "donor_video_context_payload": None,
        },
    )

    assert torch.equal(transplanted["video"], native["video"])
    assert not torch.equal(transplanted["action"], native["action"])
    assert "donor_video" in transplanted
    assert trace["identity_exact"] is False
    assert all(row["future_k_delta_l2"] > 0.0 for row in trace["layers"].values())
    assert all(row["future_v_delta_l2"] > 0.0 for row in trace["layers"].values())
    assert all(row["action_mediation_l2"] > 0.0 for row in trace["layers"].values())


def test_transplant_rejects_unequal_or_missing_future_frame_layout():
    with pytest.raises(ValueError, match="equal frame-major blocks"):
        MoT._full_path_future_video_kv_transplant(
            recipient_k=_kv(range(5)),
            recipient_v=_kv(range(5)),
            donor_k=_kv(range(5)),
            donor_v=_kv(range(5)),
            tokens_per_frame=2,
            arm="ordered_donor",
        )

    with pytest.raises(ValueError, match="at least one future latent frame"):
        MoT._full_path_future_video_kv_transplant(
            recipient_k=_kv(range(2)),
            recipient_v=_kv(range(2)),
            donor_k=_kv(range(2)),
            donor_v=_kv(range(2)),
            tokens_per_frame=2,
            arm="ordered_donor",
        )


def test_predict_joint_noise_wires_donor_branch_without_changing_recipient_video():
    model = _build_joint_model()
    kwargs = {
        "latents_video": _kv(range(6)),
        "latents_action": _kv([20, 21]),
        "timestep_video": torch.zeros(1),
        "timestep_action": torch.zeros(1),
        "context": torch.zeros(1, 1, 1),
        "context_mask": torch.ones(1, 1, dtype=torch.bool),
        "fuse_vae_embedding_in_latents": False,
    }
    donor = {
        "donor_latents_video": _kv(range(100, 106)),
        "donor_context": torch.ones(1, 1, 1),
        "donor_context_mask": torch.ones(1, 1, dtype=torch.bool),
    }

    native_video, native_action = model._predict_joint_noise(**kwargs)
    identity_video, identity_action, _, identity_trace = model._predict_joint_noise(
        **kwargs,
        future_stream_transplant={"arm": "identity", **donor},
    )
    transplanted_video, transplanted_action, donor_video, trace = model._predict_joint_noise(
        **kwargs,
        future_stream_transplant={"arm": "ordered_donor", **donor},
    )

    assert torch.equal(identity_video, native_video)
    assert torch.equal(identity_action, native_action)
    assert identity_trace["identity_exact"] is True
    assert torch.equal(transplanted_video, native_video)
    assert not torch.equal(transplanted_action, native_action)
    assert donor_video.shape == native_video.shape
    assert trace["arm"] == "ordered_donor"
