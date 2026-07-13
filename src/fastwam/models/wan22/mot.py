from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_video_dit import flash_attention, modulate, rope_apply
from .action_trace import (
    describe_tensor,
    dual_camera_action_query_routing,
    normalize_trace_indices,
    summarize_tensor,
)
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


FUTURE_STREAM_TRANSPLANT_ARMS = (
    "identity",
    "ordered_donor",
    "time_reversed_donor",
    "source_only",
    "full_donor",
    "rescue",
)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _full_path_future_video_kv_transplant(
        *,
        recipient_k: torch.Tensor,
        recipient_v: torch.Tensor,
        donor_k: Optional[torch.Tensor],
        donor_v: Optional[torch.Tensor],
        tokens_per_frame: int,
        arm: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the video K/V prefix consumed only by action-query rows."""
        if arm not in FUTURE_STREAM_TRANSPLANT_ARMS:
            raise ValueError(
                f"Unknown future-stream transplant arm {arm!r}; "
                f"expected one of {FUTURE_STREAM_TRANSPLANT_ARMS}."
            )
        if recipient_k.shape != recipient_v.shape:
            raise ValueError("Recipient future-stream K/V shapes must match.")
        if recipient_k.ndim != 3:
            raise ValueError(
                "Recipient future-stream K/V must be [B, video_tokens, hidden], "
                f"got {tuple(recipient_k.shape)}."
            )
        video_seq_len = int(recipient_k.shape[1])
        if tokens_per_frame <= 0 or video_seq_len % tokens_per_frame != 0:
            raise ValueError(
                "Future-stream token layout must contain equal frame-major blocks; "
                f"got video_seq_len={video_seq_len}, tokens_per_frame={tokens_per_frame}."
            )
        if video_seq_len <= tokens_per_frame:
            raise ValueError("Future-stream transplant requires at least one future latent frame.")

        # The identity arm must reuse the native tensors. Re-running attention with
        # an equivalent prefix can select a different fused-kernel execution path.
        if arm == "identity":
            return recipient_k, recipient_v
        if donor_k is None or donor_v is None:
            raise ValueError(f"Future-stream transplant arm {arm!r} requires donor video K/V.")
        if donor_k.shape != recipient_k.shape or donor_v.shape != recipient_v.shape:
            raise ValueError(
                "Donor and recipient future-stream K/V shapes must match exactly; "
                f"recipient={tuple(recipient_k.shape)}, donor_k={tuple(donor_k.shape)}, "
                f"donor_v={tuple(donor_v.shape)}."
            )

        source = slice(0, tokens_per_frame)
        future = slice(tokens_per_frame, video_seq_len)
        if arm in {"ordered_donor", "rescue"}:
            return (
                torch.cat([recipient_k[:, source], donor_k[:, future]], dim=1),
                torch.cat([recipient_v[:, source], donor_v[:, future]], dim=1),
            )
        if arm == "source_only":
            return (
                torch.cat([donor_k[:, source], recipient_k[:, future]], dim=1),
                torch.cat([donor_v[:, source], recipient_v[:, future]], dim=1),
            )
        if arm == "full_donor":
            return donor_k, donor_v

        batch, _, hidden = donor_k.shape
        future_frames = video_seq_len // tokens_per_frame - 1

        def _reverse_future(tensor: torch.Tensor) -> torch.Tensor:
            source_block = tensor[:, source]
            future_blocks = tensor[:, future].reshape(
                batch,
                future_frames,
                tokens_per_frame,
                hidden,
            )
            return torch.cat([source_block, future_blocks.flip(1).flatten(1, 2)], dim=1)

        return _reverse_future(donor_k), _reverse_future(donor_v)

    def _query_conditioned_video_value_residual_contribution(
        self,
        *,
        block,
        q_action: torch.Tensor,
        k_joint: torch.Tensor,
        v_video: torch.Tensor,
        v_action: torch.Tensor,
        action_attention_mask: torch.Tensor,
        gate_msa: torch.Tensor,
    ) -> torch.Tensor:
        """Recompute the video-V-only additive action residual contribution.

        Keys remain joint so the softmax normalization is identical to the
        deployed attention coordinate. The action value suffix is zeroed, and
        the shared output-projection bias is deliberately excluded so it is not
        attributed to either source family.
        """
        if k_joint.shape[1] != v_video.shape[1] + v_action.shape[1]:
            raise ValueError(
                "Joint key length must equal video plus action value lengths for contribution tracing."
            )
        video_only_values = torch.cat(
            [v_video, torch.zeros_like(v_action)],
            dim=1,
        )
        mixed_video = self._mixed_attention(
            q_cat=q_action,
            k_cat=k_joint,
            v_cat=video_only_values,
            attention_mask=action_attention_mask,
        )
        projected_video = F.linear(
            mixed_video,
            block.self_attn.o.weight,
            bias=None,
        )
        return gate_msa * projected_video

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        *,
        return_action_trace: bool = False,
        trace_layers: Optional[Sequence[int]] = None,
        trace_include_tensors: bool = False,
        trace_action_query_video_value_residual_contribution: bool = False,
        trace_denoise_step: Optional[int] = None,
        dual_camera_routing_mode: Optional[str] = None,
        trace_video_grid_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D]. When
            `return_action_trace=True`, also returns selected layer windows and
            summaries of the exact first-frame video K/V tensors consumed.
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        if return_action_trace:
            selected_layers = normalize_trace_indices(
                trace_layers,
                size=self.num_layers,
                argument_name="trace_layers",
            )
            selected_layer_set = set(selected_layers)
            layer_trace: dict[str, Any] = {}
        else:
            selected_layer_set = set()
            layer_trace = {}
        if trace_action_query_video_value_residual_contribution:
            if not return_action_trace or not trace_include_tensors:
                raise ValueError(
                    "Action-query video-value contribution requires tensor-bearing action tracing."
                )
            if selected_layer_set != {15} or trace_denoise_step != 3:
                raise ValueError(
                    "Action-query video-value contribution is locked to layer 15 and denoise step 3."
                )
        if dual_camera_routing_mode is not None:
            if not return_action_trace or selected_layer_set != {0} or trace_denoise_step != 0:
                raise ValueError(
                    "Dual-camera action-query routing is locked to layer 0 and denoise step 0."
                )
            if trace_video_grid_size is None:
                raise ValueError("Dual-camera action-query routing requires the video grid size.")

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            trace_this_layer = layer_idx in selected_layer_set
            if trace_this_layer:
                hidden_pre = summarize_tensor(x, include_tensor=trace_include_tensors)

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            if trace_this_layer:
                prefix_slice = {"dim": 1, "start": 0, "stop": int(video_seq_len)}
                source_cache = {
                    "source": "first_frame_video_prefill",
                    "storage_role": "source_copied_into_attention_video_prefix",
                    "k": describe_tensor(k_video),
                    "v": describe_tensor(v_video),
                }
                attention_inputs = {
                    "consumed_by": "action_queries",
                    "construction": "video_prefix_then_action_suffix",
                    "operation": "torch.cat(dim=1)",
                    "k": describe_tensor(k_cat),
                    "v": describe_tensor(v_cat),
                }
                prefix_alignment = {
                    name: {
                        "source_field": f"source_cache.{name}",
                        "attention_field": f"attention_inputs.{name}",
                        "slice": dict(prefix_slice),
                        "shape": list(source_cache[name]["shape"]),
                        "value_alignment": "by_torch_cat_construction",
                        "shares_source_storage": (
                            source_cache[name]["identity"]["data_ptr"]
                            == attention_inputs[name]["identity"]["data_ptr"]
                        ),
                    }
                    for name in ("k", "v")
                }
            effective_action_attention_mask = action_attention_mask
            dual_camera_routing_trace = None
            if dual_camera_routing_mode is not None and layer_idx == 0:
                effective_action_attention_mask, dual_camera_routing_trace = (
                    dual_camera_action_query_routing(
                        q_action=q_action,
                        k_joint=k_cat,
                        action_attention_mask=action_attention_mask,
                        num_heads=self.num_heads,
                        grid_size=trace_video_grid_size,
                        intervention_mode=dual_camera_routing_mode,
                    )
                )
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=effective_action_attention_mask,
            )
            if trace_action_query_video_value_residual_contribution and layer_idx == 15:
                contribution = self._query_conditioned_video_value_residual_contribution(
                    block=block,
                    q_action=q_action,
                    k_joint=k_cat,
                    v_video=v_video,
                    v_action=v_action,
                    action_attention_mask=action_attention_mask,
                    gate_msa=gate_msa,
                ).to(dtype=torch.float32)
                contribution_trace = {
                    "interface_family": (
                        "fastwam_layer15_action_query_video_value_residual_contribution"
                    ),
                    "coordinate": {
                        "layer": 15,
                        "denoise_step": 3,
                        "recipient": "action_queries",
                        "source": "first_frame_video_value_cache",
                        "joint_key_normalization": True,
                        "action_value_suffix": "zeroed_for_additive_decomposition",
                        "output_projection": "bias_free_o_weight",
                        "residual_gate": "gate_msa",
                    },
                    "tensor": summarize_tensor(
                        contribution,
                        include_tensor=True,
                    ),
                }
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
            if trace_this_layer:
                layer_trace[str(layer_idx)] = {
                    "layer_index": layer_idx,
                    "action_hidden": {
                        "pre": hidden_pre,
                        "post": summarize_tensor(x, include_tensor=trace_include_tensors),
                    },
                    "video_kv_attention": {
                        "source_cache": source_cache,
                        "attention_inputs": attention_inputs,
                        "video_prefix_alignment": prefix_alignment,
                    },
                }
                if trace_action_query_video_value_residual_contribution and layer_idx == 15:
                    layer_trace[str(layer_idx)]["video_kv_attention"][
                        "action_query_video_value_residual_contribution"
                    ] = contribution_trace
                if dual_camera_routing_trace is not None:
                    layer_trace[str(layer_idx)]["video_kv_attention"][
                        "dual_camera_action_query_routing"
                    ] = dual_camera_routing_trace
        if return_action_trace:
            return x, {"layers": layer_trace}
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        future_stream_transplant: Optional[dict[str, Any]] = None,
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}
        transplant_arm: Optional[str] = None
        donor_video_tokens: Optional[torch.Tensor] = None
        transplant_trace: dict[str, Any] = {}
        if future_stream_transplant is not None:
            transplant_arm = str(future_stream_transplant.get("arm"))
            if transplant_arm not in FUTURE_STREAM_TRANSPLANT_ARMS:
                raise ValueError(
                    f"Unknown future-stream transplant arm {transplant_arm!r}; "
                    f"expected one of {FUTURE_STREAM_TRANSPLANT_ARMS}."
                )
            if set(self.expert_order) != {"video", "action"}:
                raise ValueError(
                    "Full-path future-stream transplant requires exactly video and action experts."
                )
            tokens_per_frame = int(future_stream_transplant.get("video_tokens_per_frame", 0))
            donor_video_tokens = future_stream_transplant.get("donor_video_tokens")
            if transplant_arm != "identity" and donor_video_tokens is None:
                raise ValueError(f"Future-stream transplant arm {transplant_arm!r} requires donor video tokens.")
            if donor_video_tokens is not None and donor_video_tokens.shape != tokens_all["video"].shape:
                raise ValueError(
                    "Donor and recipient video token shapes must match exactly; "
                    f"recipient={tuple(tokens_all['video'].shape)}, "
                    f"donor={tuple(donor_video_tokens.shape)}."
                )
            transplant_trace = {
                "hook_name": "full_path_future_video_kv_transplant",
                "arm": transplant_arm,
                "identity_exact": transplant_arm == "identity",
                "layers": {},
            }

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            attention_io = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }
                attention_io[name] = {"q": q, "k": k, "v": v}

            donor_io = None
            if donor_video_tokens is not None:
                video_expert = self.mixtures["video"]
                video_block = video_expert.blocks[layer_idx]
                (
                    donor_q,
                    donor_k,
                    donor_v,
                    donor_residual_x,
                    donor_gate_msa,
                    donor_shift_mlp,
                    donor_scale_mlp,
                    donor_gate_mlp,
                    donor_use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=video_expert,
                    block=video_block,
                    x=donor_video_tokens,
                    freqs=future_stream_transplant["donor_video_freqs"],
                    t_mod=future_stream_transplant["donor_video_t_mod"],
                )
                donor_io = {"k": donor_k, "v": donor_v}
                video_seq_len = int(tokens_all["video"].shape[1])
                donor_mixed = self._mixed_attention(
                    q_cat=donor_q,
                    k_cat=donor_k,
                    v_cat=donor_v,
                    attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                )
                donor_video_tokens = self._apply_post_with_optional_checkpoint(
                    block=video_block,
                    residual_x=donor_residual_x,
                    gate_msa=donor_gate_msa,
                    shift_mlp=donor_shift_mlp,
                    scale_mlp=donor_scale_mlp,
                    gate_mlp=donor_gate_mlp,
                    use_gradient_checkpointing=donor_use_gradient_checkpointing,
                    mixed_slice=donor_mixed,
                    context_payload=future_stream_transplant.get("donor_video_context_payload"),
                )

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            if transplant_arm is not None and transplant_arm != "identity":
                recipient_video_k = attention_io["video"]["k"]
                recipient_video_v = attention_io["video"]["v"]
                transplanted_video_k, transplanted_video_v = self._full_path_future_video_kv_transplant(
                    recipient_k=recipient_video_k,
                    recipient_v=recipient_video_v,
                    donor_k=None if donor_io is None else donor_io["k"],
                    donor_v=None if donor_io is None else donor_io["v"],
                    tokens_per_frame=tokens_per_frame,
                    arm=transplant_arm,
                )
                video_offset = sum(
                    seq_len
                    for name, seq_len in zip(self.expert_order, seq_lens)
                    if name != "video" and self.expert_order.index(name) < self.expert_order.index("video")
                )
                action_offset = sum(
                    seq_len
                    for name, seq_len in zip(self.expert_order, seq_lens)
                    if self.expert_order.index(name) < self.expert_order.index("action")
                )
                video_seq_len = int(attention_io["video"]["q"].shape[1])
                action_seq_len = int(attention_io["action"]["q"].shape[1])
                if video_offset != 0:
                    raise ValueError("Full-path future-stream transplant requires video tokens to be the prefix.")
                transplanted_k_chunks = [
                    transplanted_video_k if name == "video" else attention_io[name]["k"]
                    for name in self.expert_order
                ]
                transplanted_v_chunks = [
                    transplanted_video_v if name == "video" else attention_io[name]["v"]
                    for name in self.expert_order
                ]
                transplanted_action_mixed = self._mixed_attention(
                    q_cat=attention_io["action"]["q"],
                    k_cat=torch.cat(transplanted_k_chunks, dim=1),
                    v_cat=torch.cat(transplanted_v_chunks, dim=1),
                    attention_mask=attention_mask[
                        action_offset : action_offset + action_seq_len,
                        :,
                    ],
                )
                native_action_mixed = mixed[:, action_offset : action_offset + action_seq_len]
                mixed = torch.cat(
                    [
                        mixed[:, :action_offset],
                        transplanted_action_mixed,
                        mixed[:, action_offset + action_seq_len :],
                    ],
                    dim=1,
                )
                future_start = tokens_per_frame
                transplant_trace["layers"][str(layer_idx)] = {
                    "future_k_delta_l2": float(
                        torch.linalg.vector_norm(
                            (transplanted_video_k[:, future_start:] - recipient_video_k[:, future_start:]).float()
                        ).item()
                    ),
                    "future_v_delta_l2": float(
                        torch.linalg.vector_norm(
                            (transplanted_video_v[:, future_start:] - recipient_video_v[:, future_start:]).float()
                        ).item()
                    ),
                    "action_mediation_l2": float(
                        torch.linalg.vector_norm(
                            (transplanted_action_mixed - native_action_mixed).float()
                        ).item()
                    ),
                }
            elif transplant_arm == "identity":
                transplant_trace["layers"][str(layer_idx)] = {
                    "future_k_delta_l2": 0.0,
                    "future_v_delta_l2": 0.0,
                    "action_mediation_l2": 0.0,
                }

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        if transplant_arm is not None:
            if donor_video_tokens is not None:
                tokens_all["donor_video"] = donor_video_tokens
            return tokens_all, transplant_trace
        return tokens_all
