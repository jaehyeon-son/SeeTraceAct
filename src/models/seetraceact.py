import sys
import os
from pathlib import Path
import importlib.util

import torch
import torch.nn as nn
from transformers.feature_extraction_utils import BatchFeature

# Load V-JEPA modules from explicit file paths to avoid namespace collisions
# with this repository's own `src/` namespace package.
_VJEPA_REPO_ROOT = Path(__file__).resolve().parents[2] / "vjepa2"
if str(_VJEPA_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_VJEPA_REPO_ROOT))

_VJEPA_ROOT = _VJEPA_REPO_ROOT / "src"
_VJEPA_VIT_PATH = _VJEPA_ROOT / "models" / "vision_transformer.py"
_VJEPA_WRAPPERS_PATH = _VJEPA_ROOT / "utils" / "wrappers.py"


def _load_module_from_path(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_video_vit_mod = _load_module_from_path("vjepa2_vision_transformer", _VJEPA_VIT_PATH)
_wrappers_mod = _load_module_from_path("vjepa2_wrappers", _VJEPA_WRAPPERS_PATH)
video_vit = _video_vit_mod
MultiSeqWrapper = _wrappers_mod.MultiSeqWrapper

try:
    from .perceiver_resampler import PerceiverResampler
    from .gr00t_n1_wrapper import GR00T_N1_5_Wrapper
except ImportError:  # Allow running as a standalone script.
    from perceiver_resampler import PerceiverResampler
    from gr00t_n1_wrapper import GR00T_N1_5_Wrapper

REPO_ROOT = Path(__file__).resolve().parents[2]
ISAAC_ROOT = REPO_ROOT / "Isaac-GR00T"
if ISAAC_ROOT.exists() and str(ISAAC_ROOT) not in sys.path:
    sys.path.insert(0, str(ISAAC_ROOT))

from gr00t.model.gr00t_n1 import GR00T_N1_5_Config


def load_vjepa2(
    checkpoint_path: str | None = None,
    device: str = 'cuda',
    num_frames: int = 64,
    crop_size: int = 224,
):
    """
    Load ONLY the V-JEPA 2 ViT-Giant encoder (no predictor)
    
    This is recommended for inference/feature extraction tasks.
    The predictor is only needed for training.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: 'cuda' or 'cpu'
        num_frames: Number of frames per video clip (default: 16)
        crop_size: Input image size (default: 224)
    
    Returns:
        encoder: V-JEPA 2 encoder only (wrapped in MultiSeqWrapper)
    """
    # Initialize only the encoder
    encoder = video_vit.__dict__["vit_giant_xformers"](
        img_size=crop_size,
        patch_size=16,
        num_frames=num_frames,
        tubelet_size=2,
        uniform_power=False,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
        use_activation_checkpointing=False,
        use_rope=True,
    )
    encoder = MultiSeqWrapper(encoder)
    encoder.to(device)
    print(f"\n✓ Encoder architecture initialized")

    if checkpoint_path is None:
        print("No JEPA checkpoint supplied; weights will be restored from the fused policy state dict.")
        return encoder

    resolved_ckpt = os.path.expanduser(checkpoint_path)
    if not os.path.exists(resolved_ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {resolved_ckpt}")

    print(f"Loading encoder weights from: {resolved_ckpt}")

    checkpoint = torch.load(resolved_ckpt, map_location='cpu')
    encoder_dict = checkpoint.get('encoder', checkpoint)
    encoder_dict = {k.replace('module.', ''): v for k, v in encoder_dict.items()}
    msg = encoder.load_state_dict(encoder_dict, strict=False)
    print(f"✓ Encoder loaded: {msg}")

    epoch = checkpoint.get('epoch', 'unknown')
    print(f"✓ Checkpoint from epoch: {epoch}\n")
    
    return encoder


class SeeTraceAct(nn.Module):
    """
    Fused policy that injects JEPA+video-compressed tokens into GR00T's backbone LLM input.
    - Computes video latents via the V-JEPA 2 encoder + a Perceiver resampler
    - Passes them as `video_tokens` into GR00T, which is wrapped to merge them into backbone inputs
    """

    def __init__(
        self,
        gr00t_pretrained_path: str | None = None,
        jepa_checkpoint_path: str | None = None,
        device: str = 'cuda',
        num_frames: int = 64,
        crop_size: int = 224,
        num_video_tokens: int = 32,
        video_encoder_dim: int = 1408,
        video_input_dim: int = 768,
        video_compressor_depth: int = 12,
        video_compressor_heads: int = 12,
        video_compressor_dim_head: int = 64,
        video_compressor_ff_mult: int = 4,
        video_compressor_media_dim: int = 768,
        tune_visual: bool = False,
        tune_llm: bool = False,
        tune_projector: bool = True,
        tune_diffusion_model: bool = True,
        tune_video_encoder: bool = True,
        tune_video_compressor: bool = True,
        gr00t_config_path: str | None = None,
        use_video_tokens: bool = True,
        use_preprocessed_video_features: bool = False,
        **gr00t_kwargs,
    ):
        super().__init__()
        self.device = device
        self.num_frames = num_frames
        self.crop_size = crop_size
        self.video_input_dim = video_input_dim
        self.video_encoder_dim = video_encoder_dim
        self.num_video_tokens = num_video_tokens
        self.tune_video_encoder = tune_video_encoder
        self.tune_video_compressor = tune_video_compressor
        self.use_video_tokens = use_video_tokens
        self.use_preprocessed_video_features = use_preprocessed_video_features

        # 1) Video encoder (frozen)
        if self.use_preprocessed_video_features:
            self.encoder = None
            self.tune_video_encoder = False
        else:
            self.encoder = load_vjepa2(
                checkpoint_path=jepa_checkpoint_path,
                device=device,
                num_frames=num_frames,
                crop_size=crop_size,
            )

        # 2) Video compressor: Perceiver resampler to num_video_tokens tokens
        self.video_compressor = PerceiverResampler(
            dim=video_input_dim,
            depth=video_compressor_depth,
            heads=video_compressor_heads,
            dim_head=video_compressor_dim_head,
            num_latents=num_video_tokens,
            ff_mult=video_compressor_ff_mult,
            media_dim=video_compressor_media_dim,
        )

        # Project raw encoder features to the compressor's media_dim, so the compressor's
        # input dim is independent of the video encoder's feature dim (e.g. V-JEPA 2 1408).
        # Only needed when the dims differ.
        if self.video_encoder_dim != video_compressor_media_dim:
            self.video_feature_adapter = nn.Linear(
                self.video_encoder_dim,
                video_compressor_media_dim,
            )
        else:
            self.video_feature_adapter = None
        self.video_compressor.to(device)
        self._set_video_modules_trainability()

        # 3) GR00T wrapped to accept video tokens inside the backbone
        self.gr00t = self._init_gr00t_model(
            gr00t_pretrained_path=gr00t_pretrained_path,
            gr00t_config_path=gr00t_config_path,
            tune_visual=tune_visual,
            tune_llm=tune_llm,
            tune_projector=tune_projector,
            tune_diffusion_model=tune_diffusion_model,
            video_input_dim=video_input_dim,
            num_video_tokens=num_video_tokens,
            use_video_tokens=use_video_tokens,
            device=device,
            gr00t_kwargs=gr00t_kwargs,
        )

    def compute_video_tokens(
        self,
        video: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        video: [B, 3, T, H, W] raw frames, or video_features: [B, N, video_encoder_dim]
        returns: [B, num_video_tokens, video_input_dim]
        """
        if self.use_preprocessed_video_features:
            if video_features is None:
                raise ValueError(
                    "Preprocessed video features required when `use_preprocessed_video_features` is True."
                )
            features = video_features.to(self.device)
        else:
            if video is None:
                raise ValueError("Video tensor is required when not using preprocessed features.")
            features = self.encoder([video])[0]

        if self.video_feature_adapter is not None:
            features = self.video_feature_adapter(features)

        tokens = self.video_compressor(features)
        return tokens

    def forward(
        self,
        inputs: dict,
        video: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
        video_tokens: torch.Tensor | None = None,
        **kwargs,
    ):
        """
        Training forward: returns BatchFeature with 'loss'.
        """
        if not self.use_video_tokens:
            return self.gr00t(dict(inputs))

        if video_tokens is None:
            video_tokens = self.compute_video_tokens(video=video, video_features=video_features)
        extended_inputs = dict(inputs)
        extended_inputs["video_tokens"] = video_tokens
        return self.gr00t(extended_inputs)

    @torch.no_grad()
    def get_action(
        self,
        inputs: dict,
        video: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
        video_tokens: torch.Tensor | None = None,
    ):
        """
        Inference forward: returns BatchFeature with 'action_pred'.

        When video_tokens is provided (e.g. from episode-level cache), skips
        compute_video_tokens and uses them directly. Otherwise computes from
        video or video_features via the video compressor.
        """
        if not self.use_video_tokens:
            return self.gr00t.get_action(dict(inputs))

        if video_tokens is not None:
            extended_inputs = dict(inputs)
            extended_inputs["video_tokens"] = video_tokens
            return self.gr00t.get_action(extended_inputs)

        video_tokens = self.compute_video_tokens(video=video, video_features=video_features)
        extended_inputs = dict(inputs)
        extended_inputs["video_tokens"] = video_tokens
        return self.gr00t.get_action(extended_inputs)

    def _set_video_modules_trainability(self):
        if self.encoder is not None:
            for p in self.encoder.parameters():
                p.requires_grad = self.tune_video_encoder
        for p in self.video_compressor.parameters():
            p.requires_grad = self.tune_video_compressor
        if self.video_feature_adapter is not None:
            for p in self.video_feature_adapter.parameters():
                p.requires_grad = self.tune_video_compressor
        self._sync_video_module_modes()

    def _init_gr00t_model(
        self,
        *,
        gr00t_pretrained_path: str | None,
        gr00t_config_path: str | None,
        tune_visual: bool,
        tune_llm: bool,
        tune_projector: bool,
        tune_diffusion_model: bool,
        video_input_dim: int,
        num_video_tokens: int,
        use_video_tokens: bool,
        device: str,
        gr00t_kwargs: dict,
    ) -> GR00T_N1_5_Wrapper:
        if gr00t_pretrained_path:
            model = GR00T_N1_5_Wrapper.from_pretrained(
                gr00t_pretrained_path,
                tune_visual=tune_visual,
                tune_llm=tune_llm,
                tune_projector=tune_projector,
                tune_diffusion_model=tune_diffusion_model,
                video_input_dim=video_input_dim,
                num_video_tokens=num_video_tokens,
                use_video_tokens=use_video_tokens,
                **gr00t_kwargs,
            )
        else:
            config_dir = self._resolve_gr00t_config_dir(gr00t_config_path)
            config = GR00T_N1_5_Config.from_pretrained(config_dir)
            model = GR00T_N1_5_Wrapper(
                config=config,
                local_model_path=str(config_dir),
                video_input_dim=video_input_dim,
                num_video_tokens=num_video_tokens,
                use_video_tokens=use_video_tokens,
                **gr00t_kwargs,
            )
            model.backbone.set_trainable_parameters(tune_llm=tune_llm, tune_visual=tune_visual)
            model.action_head.set_trainable_parameters(
                tune_projector=tune_projector,
                tune_diffusion_model=tune_diffusion_model,
            )
        model.to(device)
        return model

    @staticmethod
    def _resolve_gr00t_config_dir(gr00t_config_path: str | None) -> Path:
        if gr00t_config_path is not None:
            config_dir = Path(gr00t_config_path)
            if config_dir.is_file():
                config_dir = config_dir.parent
        else:
            raise ValueError(
                "No gr00t_config_path provided. "
                "Please provide either gr00t_pretrained_path or gr00t_config_path."
            )
        config_file = config_dir / "config.json"
        if not config_file.exists():
            raise FileNotFoundError(
                f"GR00T config.json not found. Expected at {config_file}. "
                "Ensure training checkpoints include config.json or provide gr00t_config_path."
            )
        return config_dir

    def _sync_video_module_modes(self):
        if self.encoder is not None:
            if self.tune_video_encoder:
                self.encoder.train(self.training)
            else:
                self.encoder.eval()
        if self.tune_video_compressor:
            self.video_compressor.train(self.training)
        else:
            self.video_compressor.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._sync_video_module_modes()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing in the underlying GR00T model."""
        if hasattr(self.gr00t, "gradient_checkpointing_enable"):
            self.gr00t.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing in the underlying GR00T model."""
        if hasattr(self.gr00t, "gradient_checkpointing_disable"):
            self.gr00t.gradient_checkpointing_disable()
