from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.backbone.eagle_backbone import EagleBackbone
from gr00t.model.backbone.eagle_backbone import DEFAULT_EAGLE_PATH



VIDEO_START_TEMP_ID = 999998
VIDEO_END_TEMP_ID = 999999
VIDEO_TOKEN_TEMP_ID = 999997


class EagleBackboneWrapper(EagleBackbone):
    """
    Extends EagleBackbone to optionally append external video tokens to the LLM input.

    Supports visual trace prediction head (MolmoAct-style): learnable query tokens
    are appended to the LLM input; their output positions are decoded by small MLPs
    to predict end-effector trace coordinates (normalized 0–255) for left and right arms.
    """

    def __init__(
        self,
        *args,
        use_video_tokens: bool = True,
        video_input_dim: int = 1408,
        project_video_to_llm_dim: bool = True,
        use_trace_head: bool = False,
        use_trace_validity_head: bool = False,
        num_trace_points: int = 5,
        trace_loss_weight: float = 1.0,
        hide_trace_from_action_head: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_video_tokens = use_video_tokens
        self.video_input_dim = video_input_dim
        self.project_video_to_llm_dim = project_video_to_llm_dim
        self._tokenizer = None

        self.use_trace_head = use_trace_head
        self.use_trace_validity_head = use_trace_validity_head
        self.num_trace_points = num_trace_points
        self.trace_loss_weight = trace_loss_weight
        self.hide_trace_from_action_head = hide_trace_from_action_head

        llm_dim = self.eagle_model.language_model.config.hidden_size
        if self.use_video_tokens:
            if self.project_video_to_llm_dim and self.video_input_dim != llm_dim:
                self.video_projector = nn.Linear(self.video_input_dim, llm_dim)
                self.video_projector.to(dtype=torch.bfloat16)
                # Small init: start with small output to avoid disrupting backbone
                nn.init.normal_(self.video_projector.weight, std=1e-3)
                nn.init.zeros_(self.video_projector.bias)
            else:
                self.video_projector = nn.Identity()

            # Learnable <video> / </video> separator embeddings, consistent with
            # the existing <img> (151670) / </img> (151671) image separators.
            # Initialized from the <img>/<</img> embeddings so the model starts
            # with a representation the LLM already understands.
            embed_layer = self.eagle_model.language_model.get_input_embeddings()
            img_start_id = 151670  # <img>
            img_end_id = 151671    # </img>
            with torch.no_grad():
                img_start_embed = embed_layer.weight[img_start_id].clone()
                img_end_embed = embed_layer.weight[img_end_id].clone()
            self.video_start_embed = nn.Parameter(img_start_embed)  # [llm_dim]
            self.video_end_embed = nn.Parameter(img_end_embed)      # [llm_dim]
        if self.use_trace_head:
            # Learnable query tokens appended to LLM input; one per predicted trace point.
            # The model attends over all other tokens to fill these with trace-relevant info.
            # Both views are predicted from the same N output positions via separate heads.
            self.trace_query_tokens = nn.Parameter(torch.zeros(num_trace_points, llm_dim))
            nn.init.normal_(self.trace_query_tokens, std=1e-3)

            def _make_trace_head(dim: int) -> nn.Sequential:
                layers = [
                    nn.Linear(dim, dim // 4),
                    nn.GELU(),
                    nn.Linear(dim // 4, 2),  # (u, v) pixel coordinates
                ]
                if self.use_trace_validity_head:
                    layers.append(nn.Sigmoid())  # output in [0, 1]
                head = nn.Sequential(*layers)
                # Zero-init the last Linear layer (before optional Sigmoid)
                last_linear = head[-2] if self.use_trace_validity_head else head[-1]
                nn.init.zeros_(last_linear.weight)
                nn.init.zeros_(last_linear.bias)
                return head

            self.trace_head_left = _make_trace_head(llm_dim)
            self.trace_head_right = _make_trace_head(llm_dim)

            if self.use_trace_validity_head:
                def _make_validity_head(dim: int) -> nn.Sequential:
                    head = nn.Sequential(
                        nn.Linear(dim, dim // 4),
                        nn.GELU(),
                        nn.Linear(dim // 4, 1),  # validity logit per trace point
                    )
                    nn.init.zeros_(head[-1].weight)
                    nn.init.zeros_(head[-1].bias)
                    return head

                self.trace_validity_head_left = _make_validity_head(llm_dim)
                self.trace_validity_head_right = _make_validity_head(llm_dim)

    def _extract_video_tokens(self, vl_input: BatchFeature) -> Optional[torch.Tensor]:
        video_tokens = getattr(vl_input, "video_tokens", None)
        if video_tokens is None and "video_tokens" in vl_input:
            video_tokens = vl_input["video_tokens"]
        return video_tokens

    def _get_tokenizer(self):
        if self._tokenizer is None:
            processor = AutoProcessor.from_pretrained(
                DEFAULT_EAGLE_PATH, trust_remote_code=True, use_fast=True
            )
            self._tokenizer = processor.tokenizer
        return self._tokenizer

    @staticmethod
    def _assert_backbone_input_alignment(
        input_ids: Optional[torch.Tensor],
        input_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ) -> None:
        seq_len = input_embeds.shape[1]
        if input_ids is not None:
            assert input_ids.shape[1] == seq_len, (
                f"input_ids length ({input_ids.shape[1]}) does not match "
                f"input_embeds length ({seq_len})."
            )
        if attention_mask is not None:
            assert attention_mask.shape[1] == seq_len, (
                f"attention_mask length ({attention_mask.shape[1]}) does not match "
                f"input_embeds length ({seq_len})."
            )
        if position_ids is not None:
            assert position_ids.shape[1] == seq_len, (
                f"position_ids length ({position_ids.shape[1]}) does not match "
                f"input_embeds length ({seq_len})."
            )

    def compute_trace_loss(
        self,
        pred_left: torch.Tensor,                    # [B, L, 2]
        pred_right: torch.Tensor,                   # [B, L, 2]
        valid_logit_left: torch.Tensor | None,      # [B, L, 1] or None
        valid_logit_right: torch.Tensor | None,     # [B, L, 1] or None
        gt_left: torch.Tensor,                      # [B, L, 2]
        gt_right: torch.Tensor,                     # [B, L, 2]
    ) -> torch.Tensor:
        """
        Trace loss over both camera views, with two modes controlled by
        self.use_trace_validity_head:

        With validity head: L1 on valid points (coords in [0,1]) + BCE validity loss.
        Without validity head: L1 on all points (GT clipped to [-2, 3] by data loader).
        """
        pred = torch.cat([pred_left, pred_right], dim=1)  # [B, 2L, 2]
        gt = torch.cat([
            gt_left.to(dtype=pred_left.dtype, device=pred_left.device),
            gt_right.to(dtype=pred_right.dtype, device=pred_right.device),
        ], dim=1)

        if self.use_trace_validity_head:
            valid_logits = torch.cat([valid_logit_left, valid_logit_right], dim=1).squeeze(-1)  # [B, 2L]

            # Derive per-view GT validity from the pixel coordinates (x, y in [0, 1]).
            gt_valid = ((gt >= 0) & (gt <= 1)).all(dim=-1).to(dtype=pred.dtype)  # [B, 2L]

            # Coordinate regression loss (L1 on valid points only)
            valid_mask = gt_valid.bool()
            if valid_mask.any():
                mask_exp = valid_mask.unsqueeze(-1).expand_as(pred)
                L_coord = F.l1_loss(pred[mask_exp], gt[mask_exp], reduction="mean")
            else:
                L_coord = pred.sum() * 0.0

            # Validity classification loss
            L_valid = F.binary_cross_entropy_with_logits(valid_logits, gt_valid)
            loss = L_coord + L_valid
        else:
            # Regress all points unconditionally (GT already clipped to [-2, 3])
            loss = F.l1_loss(pred, gt, reduction="mean")

        return loss

    def _append_video_tokens(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        video_tokens: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        # Keep projection in the same dtype as the LLM input (e.g. bf16 under DeepSpeed).
        # This avoids dtype mismatches between video tokens and projector weights.
        video_tokens = video_tokens.to(dtype=input_embeds.dtype, device=input_embeds.device)
        video_embeds = self.video_projector(video_tokens)
        
        # Wrap video embeddings with <video> ... </video> separator tokens
        batch_size = video_embeds.shape[0]
        start_embed = self.video_start_embed.to(dtype=video_embeds.dtype, device=video_embeds.device)
        end_embed = self.video_end_embed.to(dtype=video_embeds.dtype, device=video_embeds.device)
        # [1, 1, llm_dim] -> [B, 1, llm_dim]
        start_embed = start_embed.unsqueeze(0).unsqueeze(0).expand(batch_size, -1, -1)
        end_embed = end_embed.unsqueeze(0).unsqueeze(0).expand(batch_size, -1, -1)
        # [B, 1 + num_video_tokens + 1, llm_dim]
        video_embeds = torch.cat([start_embed, video_embeds, end_embed], dim=1)

        tokenizer = self._get_tokenizer()
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        video_token_ids = torch.full(
            (batch_size, video_tokens.shape[1]),
            fill_value=VIDEO_TOKEN_TEMP_ID,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        start_ids = torch.full(
            (batch_size, 1),
            fill_value=VIDEO_START_TEMP_ID,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        end_ids = torch.full(
            (batch_size, 1),
            fill_value=VIDEO_END_TEMP_ID,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        new_input_ids = []
        new_input_embeds = []
        new_attention_masks = [] if attention_mask is not None else None
        new_position_ids = [] if position_ids is not None else None

        for batch_idx in range(batch_size):
            sample_ids = input_ids[batch_idx]
            im_end_positions = torch.nonzero(sample_ids == im_end_id, as_tuple=False).flatten()
            assert im_end_positions.numel() >= 1, (
                f"Could not find <|im_end|> in sample {batch_idx} when inserting video tokens."
            )
            insert_pos = int(im_end_positions[-1].item())

            sample_video_ids = torch.cat(
                [start_ids[batch_idx], video_token_ids[batch_idx], end_ids[batch_idx]], dim=0
            )
            sample_new_ids = torch.cat(
                [sample_ids[:insert_pos], sample_video_ids, sample_ids[insert_pos:]], dim=0
            )
            new_input_ids.append(sample_new_ids)

            sample_embeds = input_embeds[batch_idx]
            sample_video_embeds = video_embeds[batch_idx]
            sample_new_embeds = torch.cat(
                [sample_embeds[:insert_pos], sample_video_embeds, sample_embeds[insert_pos:]], dim=0
            )
            new_input_embeds.append(sample_new_embeds)

            if attention_mask is not None:
                sample_mask = attention_mask[batch_idx]
                sample_video_mask = torch.ones(
                    sample_video_embeds.shape[0],
                    dtype=sample_mask.dtype,
                    device=sample_mask.device,
                )
                sample_new_mask = torch.cat(
                    [sample_mask[:insert_pos], sample_video_mask, sample_mask[insert_pos:]], dim=0
                )
                new_attention_masks.append(sample_new_mask)

            if position_ids is not None:
                sample_positions = position_ids[batch_idx]
                insert_len = sample_video_embeds.shape[0]
                if insert_pos > 0:
                    inserted_positions = torch.arange(
                        sample_positions[insert_pos - 1] + 1,
                        sample_positions[insert_pos - 1] + 1 + insert_len,
                        dtype=sample_positions.dtype,
                        device=sample_positions.device,
                    )
                else:
                    inserted_positions = torch.arange(
                        0,
                        insert_len,
                        dtype=sample_positions.dtype,
                        device=sample_positions.device,
                    )
                shifted_suffix = sample_positions[insert_pos:] + insert_len
                sample_new_positions = torch.cat(
                    [sample_positions[:insert_pos], inserted_positions, shifted_suffix], dim=0
                )
                new_position_ids.append(sample_new_positions)

        input_ids = torch.stack(new_input_ids, dim=0)
        input_embeds = torch.stack(new_input_embeds, dim=0)
        if new_attention_masks is not None:
            attention_mask = torch.stack(new_attention_masks, dim=0)
        elif attention_mask is None:
            attention_mask = torch.ones(
                (input_embeds.shape[0], input_embeds.shape[1]),
                device=input_embeds.device,
                dtype=torch.long,
            )
        if new_position_ids is not None:
            position_ids = torch.stack(new_position_ids, dim=0)

        return input_ids, input_embeds, attention_mask, position_ids

    def forward_eagle(
        self, vl_input: BatchFeature
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple]]:
        """
        Forward pass through Eagle backbone with optional trace prediction.

        Returns:
            Tuple of (eagle_features, attention_mask, trace_preds)
            trace_preds is None if use_trace_head is False; otherwise (pred_left, pred_right)
              each of shape [B, L, 2] in raw (row, col) pixel space
        """
        video_tokens = self._extract_video_tokens(vl_input)
        eagle_prefix = "eagle_"
        eagle_input = {
            k.removeprefix(eagle_prefix): v
            for k, v in vl_input.items()
            if k.startswith(eagle_prefix)
        }
        input_ids = eagle_input["input_ids"]
        image_token_index = getattr(
            self.eagle_model, "image_token_index", self.eagle_model.config.image_token_index
        )
        if not self.use_video_tokens or video_tokens is None:
            eagle_features, attention_mask = super().forward_eagle(vl_input)
            return eagle_features, attention_mask, None

        if "image_sizes" in eagle_input:
            del eagle_input["image_sizes"]

        attention_mask = eagle_input.get("attention_mask")
        position_ids = eagle_input.get("position_ids")
        image_flags = eagle_input.get("image_flags")
        pixel_values = eagle_input["pixel_values"]

        input_embeds = self.eagle_model.language_model.get_input_embeddings()(input_ids)

        vit_embeds = self.eagle_model.extract_feature(pixel_values)

        if image_flags is not None:
            image_flags = image_flags.view(-1)
            vit_embeds = vit_embeds[image_flags == 1]

        batch_size, seq_len, hidden_dim = input_embeds.shape
        input_embeds = input_embeds.reshape(batch_size * seq_len, hidden_dim)
        flat_input_ids = input_ids.reshape(batch_size * seq_len)
        selected = flat_input_ids == image_token_index
        try:
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(
                -1, hidden_dim
            )
        except Exception as exc:
            vit_embeds = vit_embeds.reshape(-1, hidden_dim)
            print(
                f"warning: {exc}, input_embeds[selected].shape={input_embeds[selected].shape}, "
                f"vit_embeds.shape={vit_embeds.shape}"
            )
            n_token = selected.sum()
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds.reshape(batch_size, seq_len, hidden_dim)

        input_ids, input_embeds, attention_mask, position_ids = self._append_video_tokens(
            input_ids, input_embeds, attention_mask, position_ids, video_tokens
        )
        self._assert_backbone_input_alignment(
            input_ids=input_ids,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        # Record sequence length before trace queries so we can slice them out later.
        non_trace_seq_len = input_embeds.shape[1]

        if self.use_trace_head:
            B = input_embeds.shape[0]
            trace_queries = self.trace_query_tokens.unsqueeze(0).expand(B, -1, -1)
            trace_queries = trace_queries.to(dtype=input_embeds.dtype, device=input_embeds.device)
            input_embeds = torch.cat([input_embeds, trace_queries], dim=1)
            ones_mask = torch.ones(
                (B, self.num_trace_points),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([attention_mask, ones_mask], dim=1)
            if position_ids is not None:
                next_pos = torch.arange(
                    1, self.num_trace_points + 1, device=position_ids.device
                ).unsqueeze(0)
                position_ids = torch.cat(
                    [position_ids, position_ids[:, -1:] + next_pos], dim=1
                )

        outputs = self.eagle_model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            return_dict=True,
        )
        lm_output = outputs.hidden_states[self.select_layer]

        # Extract trace predictions and slice the output back to non-trace length.
        trace_preds = None
        if self.use_trace_head:
            trace_features = lm_output[
                :, non_trace_seq_len : non_trace_seq_len + self.num_trace_points, :
            ]
            trace_pred_left = self.trace_head_left(trace_features)                   # [B, L, 2]
            trace_pred_right = self.trace_head_right(trace_features)                 # [B, L, 2]
            if self.use_trace_validity_head:
                trace_valid_left = self.trace_validity_head_left(trace_features)     # [B, L, 1]
                trace_valid_right = self.trace_validity_head_right(trace_features)   # [B, L, 1]
            else:
                trace_valid_left = None
                trace_valid_right = None
            trace_preds = (trace_pred_left, trace_pred_right, trace_valid_left, trace_valid_right)
            # Optionally remove trace positions so the action head sees the original sequence length.
            if self.hide_trace_from_action_head:
                lm_output = lm_output[:, :non_trace_seq_len, :]
                attention_mask = attention_mask[:, :non_trace_seq_len]

        eagle_features = self.eagle_linear(lm_output)

        return eagle_features, attention_mask, trace_preds

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        """
        Forward pass that includes trace predictions in the output BatchFeature.

        Returns:
            BatchFeature with keys:
                - backbone_features: [B, T2, hidden_size]
                - backbone_attention_mask: attention mask
                - trace_pred_left:   [B, L, 2] sigmoid coords in [0, 1] (if use_trace_head=True)
                - trace_pred_right:  [B, L, 2] sigmoid coords in [0, 1] (if use_trace_head=True)
                - trace_valid_left:  [B, L, 1] validity logits, apply sigmoid for probabilities (if use_trace_head=True)
                - trace_valid_right: [B, L, 1] validity logits, apply sigmoid for probabilities (if use_trace_head=True)
        """
        self.set_frozen_modules_to_eval_mode()

        eagle_embeds, eagle_mask, trace_preds = self.forward_eagle(vl_input)

        # YL (TODO HACK): to resolve DDP issue when tune_visual=True
        # Ensure all trainable parameters in vision_model are used in the forward pass for DDP compatibility
        if self.training and self.tune_visual:
            dummy_term = torch.tensor(
                0.0, device=eagle_embeds.device, dtype=eagle_embeds.dtype, requires_grad=True
            )
            for param in self.eagle_model.vision_model.parameters():
                if param.requires_grad:
                    dummy_term = dummy_term + 0.0 * param.sum()
            eagle_embeds = eagle_embeds + dummy_term

        result = BatchFeature(
            data={"backbone_features": eagle_embeds, "backbone_attention_mask": eagle_mask}
        )

        if trace_preds is not None:
            result["trace_pred_left"] = trace_preds[0]
            result["trace_pred_right"] = trace_preds[1]
            result["trace_valid_left"] = trace_preds[2]
            result["trace_valid_right"] = trace_preds[3]

        return result
