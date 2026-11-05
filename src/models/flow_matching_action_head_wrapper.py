import torch
import torch.nn.functional as F
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)



class FlowmatchingActionHeadWrapper(FlowmatchingActionHead):
    """
    Extends the base FlowmatchingActionHead to optionally merge external video tokens
    (e.g., from JEPA Encoder + Perceiver Resampler) into the backbone VLM tokens before
    cross-attention conditioning.
    """

    def __init__(
        self,
        config: FlowmatchingActionHeadConfig,
        use_video_tokens: bool = True,
        video_input_dim: int = 1408,
        num_video_tokens: int = 64,
        project_video_to_backbone_dim: bool = True,
    ):
        super().__init__(config)
        self.use_video_tokens = use_video_tokens
        self.video_input_dim = video_input_dim
        self.num_video_tokens = num_video_tokens
        self.project_video_to_backbone_dim = project_video_to_backbone_dim

        target_dim = config.backbone_embedding_dim
        if self.use_video_tokens:
            if self.project_video_to_backbone_dim and self.video_input_dim != target_dim:
                self.video_projector = nn.Linear(self.video_input_dim, target_dim)
            else:
                self.video_projector = nn.Identity()

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        """
        Override to apply only layer-norm (if enabled) here.
        We'll run the joint self-attention AFTER concatenating video tokens.
        """
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _maybe_merge_video_tokens(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        if not self.use_video_tokens:
            return backbone_output
        # Accept either attribute or key access on BatchFeature
        video_tokens = getattr(action_input, "video_tokens", None)
        if video_tokens is None and "video_tokens" in action_input:
            video_tokens = action_input["video_tokens"]
        if video_tokens is None:
            return backbone_output

        vl_embs = backbone_output.backbone_features
        vl_mask = backbone_output.backbone_attention_mask

        video_embs = self.video_projector(video_tokens)
        video_embs = self.vlln(video_embs)

        vl_embs = torch.cat([vl_embs, video_embs], dim=1)
        ones_mask = torch.ones(
            (vl_mask.shape[0], video_embs.shape[1]),
            dtype=vl_mask.dtype,
            device=vl_mask.device,
        )
        vl_mask = torch.cat([vl_mask, ones_mask], dim=1)

        backbone_output["backbone_features"] = vl_embs
        backbone_output["backbone_attention_mask"] = vl_mask
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        # Match base behavior
        self.set_frozen_modules_to_eval_mode()

        # Normalize backbone features but delay fusion self-attention
        backbone_output = self.process_backbone_output(backbone_output)

        # Expand batch if requested
        if self.config.expand_batch is not None:
            for k, v in backbone_output.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                backbone_output[k] = expanded

            for k, v in action_input.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                action_input[k] = expanded

        # Merge external video tokens if provided
        backbone_output = self._maybe_merge_video_tokens(backbone_output, action_input)
        
        # Fuse with a single self-attention pass
        backbone_output["backbone_features"] = self.vl_self_attention(
            backbone_output["backbone_features"]
        )

        # Get embeddings and masks
        vl_embs = backbone_output.backbone_features
        vl_attn_mask = backbone_output.backbone_attention_mask
        device = vl_embs.device

        # Embodiment-specific encoders/decoders
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Discretize time
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,
        )
        
        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Loss
        action_mask = action_input.action_mask
        loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss = loss.sum() / action_mask.sum()
        return BatchFeature(data={"loss": loss})

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        # Normalize backbone features but delay fusion
        backbone_output = self.process_backbone_output(backbone_output)

        # Merge video tokens if provided
        backbone_output = self._maybe_merge_video_tokens(backbone_output, action_input)

        # Match the training path by running one fusion self-attention pass
        # after any optional video-token merge.
        backbone_output["backbone_features"] = self.vl_self_attention(
            backbone_output["backbone_features"]
        )

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Initialize actions as noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for t in range(num_steps):
            t_cont = t / float(num_steps)
            t_discretized = int(t_cont * self.num_timestep_buckets)

            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)

            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output, embodiment_id)
            pred_velocity = pred[:, -self.action_horizon :]
            actions = actions + dt * pred_velocity

        return BatchFeature(data={"action_pred": actions})
