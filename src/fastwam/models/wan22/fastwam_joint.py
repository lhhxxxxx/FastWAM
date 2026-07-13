import hashlib
from typing import Any, Optional

import torch

from fastwam.utils.logging_config import get_logger

from .fastwam import FastWAM
from .mot import FUTURE_STREAM_TRANSPLANT_ARMS

logger = get_logger(__name__)


class FastWAMJoint(FastWAM):
    """FastWAM variant where action attends to all video latent tokens."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        video_dit_config = kwargs.get("video_dit_config", None)
        if not isinstance(video_dit_config, dict):
            raise ValueError(
                "`video_dit_config` must be provided as dict for FastWAMJoint."
            )
        if bool(video_dit_config.get("action_conditioned", False)):
            raise ValueError(
                "FastWAMJoint requires `video_dit_config['action_conditioned']=false`."
            )
        return super().from_wan22_pretrained(**kwargs)

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> full video
        mask[video_seq_len:, :video_seq_len] = True
        return mask

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        if test_action_with_infer_action:
            logger.warning(
                "`FastWAMJoint.infer_joint` ignores `test_action_with_infer_action=True` "
                "and always runs with `test_action_with_infer_action=False`."
            )
        return super().infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            test_action_with_infer_action=False,
        )

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        *,
        future_stream_transplant_arm: Optional[str] = None,
        donor_input_image: Optional[torch.Tensor] = None,
        donor_prompt: Optional[str] = None,
        donor_proprio: Optional[torch.Tensor] = None,
        donor_context: Optional[torch.Tensor] = None,
        donor_context_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        self.eval()

        if (
            future_stream_transplant_arm is not None
            and future_stream_transplant_arm not in FUTURE_STREAM_TRANSPLANT_ARMS
        ):
            raise ValueError(
                f"Unknown future-stream transplant arm {future_stream_transplant_arm!r}; "
                f"expected one of {FUTURE_STREAM_TRANSPLANT_ARMS}."
            )
        transplant_enabled = future_stream_transplant_arm is not None
        if transplant_enabled and seed is None:
            raise ValueError("Future-stream transplant requires a non-null paired noise seed.")
        if transplant_enabled and donor_input_image is None:
            raise ValueError("Future-stream transplant requires `donor_input_image`.")

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        donor_latents_video = latents_video.clone() if transplant_enabled else None
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        donor_first_frame_latents = None
        if transplant_enabled:
            if donor_input_image.ndim == 3:
                donor_input_image = donor_input_image.unsqueeze(0)
            if donor_input_image.shape != input_image.shape:
                raise ValueError(
                    "Donor and recipient input images must have identical shapes; "
                    f"recipient={tuple(input_image.shape)}, donor={tuple(donor_input_image.shape)}."
                )
            donor_input_image = donor_input_image.to(device=self.device, dtype=self.torch_dtype)
            donor_first_frame_latents = self._encode_input_image_latents_tensor(
                input_image=donor_input_image,
                tiled=tiled,
            )
            donor_latents_video[:, :, 0:1] = donor_first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        if transplant_enabled:
            use_donor_prompt = donor_prompt is not None
            use_donor_context = donor_context is not None or donor_context_mask is not None
            if use_donor_prompt and use_donor_context:
                raise ValueError("`donor_prompt` and donor context/mask are mutually exclusive.")
            if not use_donor_prompt and not use_donor_context:
                raise ValueError(
                    "Future-stream transplant requires either `donor_prompt` or donor context/mask."
                )
            if use_donor_prompt:
                donor_context, donor_context_mask = self.encode_prompt(donor_prompt)
            else:
                if donor_context is None or donor_context_mask is None:
                    raise ValueError("`donor_context` and `donor_context_mask` must be provided together.")
                if donor_context.ndim == 2:
                    donor_context = donor_context.unsqueeze(0)
                if donor_context_mask.ndim == 1:
                    donor_context_mask = donor_context_mask.unsqueeze(0)
                if donor_context.ndim != 3 or donor_context_mask.ndim != 2:
                    raise ValueError(
                        "Donor context/mask must be [B,L,D]/[B,L], got "
                        f"{tuple(donor_context.shape)} and {tuple(donor_context_mask.shape)}."
                    )
                donor_context = donor_context.to(
                    device=self.device,
                    dtype=self.torch_dtype,
                    non_blocking=True,
                )
                donor_context_mask = donor_context_mask.to(
                    device=self.device,
                    dtype=torch.bool,
                    non_blocking=True,
                )
            if donor_proprio is not None:
                if self.proprio_dim is None:
                    raise ValueError(
                        "`donor_proprio` was provided but `proprio_dim=None` disables the proprio encoder."
                    )
                if donor_proprio.ndim == 1:
                    donor_proprio = donor_proprio.unsqueeze(0)
                if donor_proprio.ndim != 2 or donor_proprio.shape != (1, self.proprio_dim):
                    raise ValueError(
                        f"`donor_proprio` must be [D] or [1,D], got {tuple(donor_proprio.shape)}."
                    )
                donor_context, donor_context_mask = self._append_proprio_to_context(
                    context=donor_context,
                    context_mask=donor_context_mask,
                    proprio=donor_proprio.to(device=self.device, dtype=self.torch_dtype),
                )

            source_noise_hash = hashlib.sha256(
                latents_video[:, :, 1:].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            ).hexdigest()
            donor_noise_hash = hashlib.sha256(
                donor_latents_video[:, :, 1:]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .numpy()
                .tobytes()
            ).hexdigest()
            transplant_trace = {
                "hook_name": "full_path_future_video_kv_transplant",
                "arm": future_stream_transplant_arm,
                "source_noise_hash": source_noise_hash,
                "donor_noise_hash": donor_noise_hash,
                "paired_future_noise_exact": source_noise_hash == donor_noise_hash,
                "steps": {},
            }
        else:
            transplant_trace = None

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for denoise_step, (step_t_video, step_delta_video, step_t_action, step_delta_action) in enumerate(zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        )):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            prediction = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=None,
                future_stream_transplant=(
                    {
                        "arm": future_stream_transplant_arm,
                        "donor_latents_video": donor_latents_video,
                        "donor_context": donor_context,
                        "donor_context_mask": donor_context_mask,
                    }
                    if transplant_enabled
                    else None
                ),
            )
            if transplant_enabled:
                pred_video_posi, pred_action_posi, pred_donor_video, step_trace = prediction
                transplant_trace["steps"][str(denoise_step)] = step_trace
            else:
                pred_video_posi, pred_action_posi = prediction

            latents_video = self.infer_video_scheduler.step(pred_video_posi, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action_posi, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()
            if transplant_enabled:
                donor_latents_video = self.infer_video_scheduler.step(
                    pred_donor_video,
                    step_delta_video,
                    donor_latents_video,
                )
                donor_latents_video[:, :, 0:1] = donor_first_frame_latents.clone()

        output = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }
        if transplant_enabled:
            layer_rows = [
                layer
                for step in transplant_trace["steps"].values()
                for layer in step["layers"].values()
            ]
            transplant_trace["future_kv_engagement"] = any(
                row["future_k_delta_l2"] > 0.0 or row["future_v_delta_l2"] > 0.0
                for row in layer_rows
            )
            transplant_trace["action_mediation"] = any(
                row["action_mediation_l2"] > 0.0 for row in layer_rows
            )
            output["future_stream_transplant_trace"] = transplant_trace
        return output
