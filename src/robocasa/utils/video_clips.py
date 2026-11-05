"""Demo video clips from a LeRobot-format dataset, shared by train.py and inference_server.py."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from torchvision.io import read_video
except ImportError as exc:  # pragma: no cover - ensures helpful error if torchvision is missing.
    raise ImportError("torchvision must be installed to decode demonstration video clips.") from exc


class VideoClipLoader:
    """
    Returns one demonstration clip per episode index, either as uniformly sampled raw
    frames resized to the encoder resolution, or as pre-extracted encoder features
    (preprocess_video_features.py) when `prefer_preprocessed` is True.

    Preprocessed features live next to the videos in a directory named with
    `preprocessed_suffix`, e.g.
    videos/chunk-000/observation.images.<video_key>_preprocessed/episode_000000.safetensors.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        video_key: str,
        num_frames: int = 64,
        crop_size: int = 256,
        prefer_preprocessed: bool = True,
        preprocessed_suffix: str = "_preprocessed",
    ):
        self.dataset_path = Path(dataset_path)
        self.video_key = video_key
        self.num_frames = num_frames
        self.crop_size = crop_size
        self.prefer_preprocessed = prefer_preprocessed
        self.preprocessed_suffix = preprocessed_suffix

        info_path = self.dataset_path / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Missing info.json for video dataset at {info_path}")
        with open(info_path, "r") as f:
            info = json.load(f)

        self.video_path_pattern: str = info["video_path"]
        self.chunk_size: int = info["chunks_size"]

    def video_path(self, episode_index: int) -> Path:
        """Path of the raw .mp4 for an episode."""
        rel_path = self.video_path_pattern.format(
            episode_chunk=episode_index // self.chunk_size,
            episode_index=episode_index,
            video_key=self.video_key,
        )
        return self.dataset_path / rel_path

    def preprocessed_path(self, episode_index: int) -> Path:
        """Path of the pre-extracted feature file for an episode."""
        rel_path = self.video_path(episode_index).relative_to(self.dataset_path)
        return (
            self.dataset_path
            / rel_path.parent.parent
            / f"{rel_path.parent.name}{self.preprocessed_suffix}"
            / rel_path.with_suffix(".safetensors").name
        )

    def expected_path(self, episode_index: int) -> Path:
        """The file `get_clip` will read for this episode in the current mode."""
        if self.prefer_preprocessed:
            return self.preprocessed_path(episode_index)
        return self.video_path(episode_index)

    def clip_exists(self, episode_index: int) -> bool:
        return self.expected_path(episode_index).exists()

    def get_clip(self, episode_index: int) -> torch.Tensor | None:
        """
        Load the clip for an episode, or None if its file is missing.

        Preprocessed mode: bfloat16 features of shape [N_tokens, D].
        Raw mode: float32 frames of shape [T, C, H, W].
        """
        path = self.expected_path(episode_index)
        if not path.exists():
            return None
        if self.prefer_preprocessed:
            return self._load_preprocessed_clip(path).clone()
        frames = self._decode_video(path)
        return self._sample_frames(frames).cpu().float().clone()

    def _decode_video(self, path: Path) -> torch.Tensor:
        frames, _, _ = read_video(str(path), pts_unit="sec")
        if frames.numel() == 0:
            raise RuntimeError(f"No frames decoded from {path}")
        frames = frames.to(torch.float32) / 255.0  # [T, H, W, C] uint8 -> float
        frames = frames.permute(0, 3, 1, 2).contiguous()  # -> [T, C, H, W]
        return F.interpolate(
            frames,
            size=(self.crop_size, self.crop_size),
            mode="bilinear",
            align_corners=False,
        )

    def _sample_frames(self, frames: torch.Tensor) -> torch.Tensor:
        total = frames.shape[0]
        if total >= self.num_frames:
            indices = torch.linspace(0, total - 1, steps=self.num_frames, device=frames.device).long()
        else:
            indices = torch.arange(self.num_frames, device=frames.device)
            indices = torch.clamp(indices, max=max(total - 1, 0))
        return frames[indices]  # [num_frames, C, H, W]

    @staticmethod
    def _load_preprocessed_clip(path: Path) -> torch.Tensor:
        from safetensors.torch import load_file

        clip = load_file(str(path))["features"]  # bfloat16 [N_tokens, D]
        if clip.ndim == 3 and clip.shape[0] == 1:
            clip = clip[0]
        if clip.ndim != 2:
            raise ValueError(f"Preprocessed feature has unexpected shape {clip.shape} at {path}")
        return clip
