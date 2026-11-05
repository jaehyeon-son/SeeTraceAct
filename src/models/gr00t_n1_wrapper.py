import os
from typing import Any
	
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.gr00t_n1 import GR00T_N1_5, GR00T_N1_5_Config
from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHeadConfig

from .flow_matching_action_head_wrapper import FlowmatchingActionHeadWrapper
from .eagle_backbone_wrapper import EagleBackboneWrapper


class GR00T_N1_5_Wrapper(GR00T_N1_5):
    """
    A wrapper over GR00T_N1_5 that injects external video tokens into the backbone
    LLM input (e.g., JEPA+Perceiver), and keeps the action head behavior aligned
    with the base model.
    """

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        local_model_path: str,
        video_input_dim: int = 1408,
        num_video_tokens: int = 64,
        use_video_tokens: bool = True,
        project_video_to_backbone_dim: bool = True,
        merge_video_tokens_in_backbone: bool = True,
        use_trace_head: bool = False,
        use_trace_validity_head: bool = False,
        num_trace_points: int = 5,
        trace_loss_weight: float = 1.0,
        hide_trace_from_action_head: bool = False,
        **_: Any,
    ):
        super().__init__(config=config, local_model_path=local_model_path)

        self.use_trace_head = use_trace_head
        self.use_trace_validity_head = use_trace_validity_head
        self.trace_loss_weight = trace_loss_weight

        if merge_video_tokens_in_backbone:
            backbone_cfg = dict(config.backbone_cfg)
            new_backbone = EagleBackboneWrapper(
                **backbone_cfg,
                use_video_tokens=use_video_tokens,
                video_input_dim=video_input_dim,
                project_video_to_llm_dim=project_video_to_backbone_dim,
                use_trace_head=use_trace_head,
                use_trace_validity_head=use_trace_validity_head,
                num_trace_points=num_trace_points,
                trace_loss_weight=trace_loss_weight,
                hide_trace_from_action_head=hide_trace_from_action_head,
            )
            new_backbone.load_state_dict(self.backbone.state_dict(), strict=False)
            self.backbone = new_backbone
            action_head_use_video_tokens = False
        else:
            raise ValueError("merge_video_tokens_in_backbone must be True")
            # action_head_use_video_tokens = use_video_tokens

        # Recreate the action head with our wrapper (keeping the same base config)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionHeadWrapper(
            action_head_cfg,
            use_video_tokens=action_head_use_video_tokens,
            video_input_dim=video_input_dim,
            num_video_tokens=num_video_tokens,
            project_video_to_backbone_dim=project_video_to_backbone_dim,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        """
        Load a pretrained GR00T model with video token support.

        Additional kwargs beyond GR00T_N1_5.from_pretrained:
            video_input_dim: Dimension of video tokens from compressor
            num_video_tokens: Number of video tokens
            use_video_tokens: Whether to use video tokens
        """
        # Extract wrapper-specific kwargs
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)
        
        # Video token kwargs
        video_input_dim = kwargs.pop("video_input_dim", 1408)
        num_video_tokens = kwargs.pop("num_video_tokens", 64)
        use_video_tokens = kwargs.pop("use_video_tokens", True)
        project_video_to_backbone_dim = kwargs.pop("project_video_to_backbone_dim", True)
        merge_video_tokens_in_backbone = kwargs.pop("merge_video_tokens_in_backbone", True)
        
        # Trace head kwargs
        use_trace_head = kwargs.pop("use_trace_head", False)
        use_trace_validity_head = kwargs.pop("use_trace_validity_head", False)
        num_trace_points = kwargs.pop("num_trace_points", 5)
        trace_loss_weight = kwargs.pop("trace_loss_weight", 1.0)
        hide_trace_from_action_head = kwargs.pop("hide_trace_from_action_head", False)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")
        print(f"Use trace head: {use_trace_head}")
        if use_trace_head:
            print(f"  Trace validity head: {use_trace_validity_head}")
            print(f"  Trace points: {num_trace_points}")
            print(f"  Trace loss weight: {trace_loss_weight}")
            print(f"  Hide trace from action head: {hide_trace_from_action_head}")

        # Download model if needed
        if os.path.isdir(pretrained_model_name_or_path):
            local_model_path = pretrained_model_name_or_path
            print(f"Loading model from local directory: {local_model_path}")
        else:
            try:
                local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
                print(f"Model downloaded from Hugging Face Hub to: {local_model_path}")
            except (HFValidationError, RepositoryNotFoundError):
                print(
                    f"Model not found in huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
                )
                local_model_path = pretrained_model_name_or_path

        # First load the base GR00T checkpoint so we inherit the pretrained
        # backbone/action-head weights before swapping in wrapper modules.
        base_model = GR00T_N1_5.from_pretrained(
            local_model_path,
            tune_visual=tune_visual,
            tune_llm=tune_llm,
            tune_projector=tune_projector,
            tune_diffusion_model=tune_diffusion_model,
        )
        config = base_model.config

        # Create wrapper instance and then copy the pretrained weights into all
        # matching parameters. Wrapper-only video-token parameters remain at
        # their initialized values and will be trained from there.
        model = cls(
            config=config,
            local_model_path=local_model_path,
            video_input_dim=video_input_dim,
            num_video_tokens=num_video_tokens,
            use_video_tokens=use_video_tokens,
            project_video_to_backbone_dim=project_video_to_backbone_dim,
            merge_video_tokens_in_backbone=merge_video_tokens_in_backbone,
            use_trace_head=use_trace_head,
            use_trace_validity_head=use_trace_validity_head,
            num_trace_points=num_trace_points,
            trace_loss_weight=trace_loss_weight,
            hide_trace_from_action_head=hide_trace_from_action_head,
            **kwargs,
        )
        load_result = model.load_state_dict(base_model.state_dict(), strict=False)
        print(f"Loaded pretrained GR00T weights into wrapper: {load_result}")

        del base_model

        model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        model.action_head.set_trainable_parameters(
            tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
        )
        return model
        
    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:
        # Pop trace GT before prepare_input so it doesn't interfere with backbone processing.
        trace_gt_left = inputs.pop("trace_left", None)
        trace_gt_right = inputs.pop("trace_right", None)
        inputs.pop("trace_mask", None)

        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        # Extract trace predictions from backbone outputs if present
        trace_pred_left = backbone_outputs.pop("trace_pred_left", None)
        trace_pred_right = backbone_outputs.pop("trace_pred_right", None)
        trace_valid_left = backbone_outputs.pop("trace_valid_left", None)
        trace_valid_right = backbone_outputs.pop("trace_valid_right", None)

        action_head_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        
        # Always store the original action loss
        action_loss = action_head_outputs["loss"]
        action_head_outputs["action_loss"] = action_loss

        # Compute trace loss if predictions and ground truth are available.
        trace_loss = None
        if (
            self.use_trace_head
            and trace_pred_left is not None
            and trace_gt_left is not None
        ):
            trace_loss = self.backbone.compute_trace_loss(
                trace_pred_left,
                trace_pred_right,
                trace_valid_left,
                trace_valid_right,
                trace_gt_left,
                trace_gt_right,
            )

        # Combine losses with configurable weights.
        total_loss = action_loss
        denom = 1.0
        if trace_loss is not None:
            total_loss = total_loss + self.trace_loss_weight * trace_loss
            denom += self.trace_loss_weight
            action_head_outputs["trace_loss"] = trace_loss
        action_head_outputs["loss"] = total_loss / denom

        return action_head_outputs
