#!/usr/bin/env python3
"""
Preprocess video features for SeeTraceAct (V-JEPA 2).

This script extracts video encoder features and saves them as .safetensors files (bfloat16) to
avoid loading the video encoder during training, which reduces GPU memory usage and storage.

Features are written next to the videos they come from, e.g.
videos/chunk-000/observation.images.<camera>_preprocessed/episode_XXXXXX.safetensors.

Usage (gr1_train split of the RoboCasa-DC download by default):
    python preprocess_video_features.py
    python preprocess_video_features.py --video-dataset-path ../../datasets/RoboCasa-DC/gr1_eval

Shard the task list over several GPUs with --num-shards N --shard-index i (e.g. a SLURM job
array passing $SLURM_ARRAY_TASK_ID as the shard index).
"""
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torchvision.io import read_video
import tyro
from tqdm import tqdm

# Ensure repo-level modules are importable.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

ISAAC_ROOT = REPO_ROOT / "Isaac-GR00T"
if ISAAC_ROOT.exists() and str(ISAAC_ROOT) not in sys.path:
    sys.path.insert(0, str(ISAAC_ROOT))

from models.seetraceact import load_vjepa2  # noqa: E402
from utils.robocasa_dc import (  # noqa: E402
    default_split_path,
    load_video_key_map,
    missing_split_message,
    resolve_video_key,
)

VIDEO_FILE_PATTERN = "episode_*.mp4"
CHUNK_GLOB = "chunk-*"

# Spatial resize size (square) expected by each encoder.
ENCODER_RESIZE_SIZE = {"vjepa": 256}

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass
class PreprocessConfig:
    """Arguments for dumping video encoder features."""

    video_dataset_path: Sequence[str] = (default_split_path("gr1_train"),)
    """One or more demo-video dataset roots (the --video-dataset-path of train.py /
    inference_server.py). Default: the gr1_train split of the RoboCasa-DC download
    (datasets/RoboCasa-DC, or $ROBOCASA_DC_ROOT); pass .../gr1_eval for the evaluation demos."""

    video_key_map_path: str | None = None
    """Optional JSON mapping task name -> video key. By default the camera is read from each
    task's meta/info.json (RoboCasa-DC lists exactly one GR-1 camera per task)."""

    encoder_type: Literal["vjepa"] = "vjepa"
    """Encoder type: 'vjepa' for V-JEPA 2 (SeeTraceAct)."""

    jepa_checkpoint_path: str | None = str(REPO_ROOT / "vjepa2" / "checkpoints" / "vitg.pt")
    """Path to the V-JEPA 2 encoder checkpoint."""

    num_frames: int = 64
    """How many frames to sample per clip (must match training)."""

    device: str | None = None
    """Device used for encoding; defaults to GPU when available."""

    preprocessed_suffix: str = "_preprocessed"
    """Suffix appended to the video key when writing `.safetensors` features."""

    overwrite: bool = False
    """Replace existing feature files when True."""

    batch_size: int = 5
    """Number of clips to encode in a single forward pass (per dataset)."""

    # Multi-GPU sharding options
    num_shards: int = 1
    """Total number of shards (GPUs/workers). Set to 1 for single GPU."""

    shard_index: int = 0
    """Index of current shard (0-based). Use with SLURM_ARRAY_TASK_ID for job arrays."""


def _expand_dataset_roots(paths: Sequence[str]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        root = Path(path).expanduser()
        if (root / "meta" / "info.json").exists():
            expanded.append(root)
            continue
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {root}")
        child_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        found = False
        for child in child_dirs:
            if (child / "meta" / "info.json").exists():
                expanded.append(child)
                found = True
        if not found:
            expanded.append(root)
    return expanded


def _iter_video_clips(dataset_root: Path, video_key: str) -> Iterator[Path]:
    videos_root = dataset_root / "videos"
    if not videos_root.exists():
        return
    for chunk_dir in sorted(videos_root.glob(CHUNK_GLOB)):
        key_dir = chunk_dir / f"observation.images.{video_key}"
        if not key_dir.exists():
            continue
        for clip_path in sorted(key_dir.glob(VIDEO_FILE_PATTERN)):
            yield clip_path


def _sample_frames(frames: torch.Tensor, num_frames: int) -> torch.Tensor:
    total = frames.shape[0]
    if total >= num_frames:
        indices = torch.linspace(0, total - 1, steps=num_frames, device=frames.device)
        indices = indices.long()
    else:
        indices = torch.arange(num_frames, device=frames.device)
        last_valid = max(total - 1, 0)
        indices = torch.clamp(indices, max=last_valid)
    return frames[indices]


def _decode_clip(path: Path, num_frames: int, resize_size: int) -> torch.Tensor:
    frames, _, _ = read_video(str(path), pts_unit="sec")
    if frames.numel() == 0:
        raise RuntimeError(f"No frames decoded from {path}")
    frames = frames.to(torch.float32) / 255.0
    frames = frames.permute(0, 3, 1, 2).contiguous()
    frames = F.interpolate(
        frames,
        size=(resize_size, resize_size),
        mode="bilinear",
        align_corners=False,
    )
    sampled = _sample_frames(frames, num_frames)
    return sampled


def _preprocessed_path(clip_path: Path, suffix: str) -> Path:
    """
    Generate preprocessed file path by appending `suffix` to the video key directory.

    e.g. observation.images.{video_key}{suffix}/
    """
    preprocessed_dir = clip_path.parent.parent / f"{clip_path.parent.name}{suffix}"
    return preprocessed_dir / clip_path.name


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _shard_list(items: list, num_shards: int, shard_index: int) -> list:
    """
    Split a list into shards and return the shard for the given index.
    
    Args:
        items: List of items to shard
        num_shards: Total number of shards
        shard_index: Index of the shard to return (0-based)
    
    Returns:
        List of items for the given shard
    """
    if num_shards <= 1:
        return items
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")
    
    # Distribute items as evenly as possible
    total = len(items)
    base_size = total // num_shards
    remainder = total % num_shards
    
    # First 'remainder' shards get one extra item
    if shard_index < remainder:
        start = shard_index * (base_size + 1)
        end = start + base_size + 1
    else:
        start = remainder * (base_size + 1) + (shard_index - remainder) * base_size
        end = start + base_size
    
    return items[start:end]


# ============================================================================
# V-JEPA 2 Encoder Functions
# ============================================================================


def _encode_batch_vjepa(
    encoder: nn.Module, clips: list[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """Encode a batch of clips using V-JEPA 2 encoder. Returns bfloat16 tensor."""
    stacked = torch.stack(
        [clip.permute(1, 0, 2, 3) for clip in clips], dim=0
    )  # [B, C, T, H, W]
    stacked = stacked.to(device)
    with torch.no_grad():
        features = encoder([stacked])[0]
    return features.detach().to(torch.bfloat16).cpu()


def _flush_batch_vjepa(
    encoder: nn.Module,
    batch_clips: list[torch.Tensor],
    batch_paths: list[Path],
    device: torch.device,
    suffix: str,
) -> int:
    if not batch_clips:
        return 0
    features = _encode_batch_vjepa(encoder, batch_clips, device)
    saved = 0
    for clip_path, feature in zip(batch_paths, features):
        preprocessed_path = _preprocessed_path(clip_path, suffix).with_suffix(".safetensors")
        _ensure_parent(preprocessed_path)
        save_file({"features": feature}, str(preprocessed_path))
        saved += 1
    batch_clips.clear()
    batch_paths.clear()
    return saved


# ============================================================================
# Main Preprocessing Functions
# ============================================================================


def preprocess_vjepa(config: PreprocessConfig, device: torch.device, dataset_roots: list[Path], video_key_map: dict[str, str] | None, resize_size: int) -> None:
    """Preprocess videos using V-JEPA 2 encoder."""
    encoder = load_vjepa2(
        checkpoint_path=config.jepa_checkpoint_path,
        device=str(device),
        num_frames=config.num_frames,
        crop_size=resize_size,
    )
    encoder.eval()

    total_processed = 0
    total_skipped = 0
    for dataset_path in dataset_roots:
        video_key = resolve_video_key(dataset_path, video_key_map)
        dataset_processed = 0
        dataset_skipped = 0
        logger.info(f"Preprocessing dataset: {dataset_path}")
        video_clips = list(_iter_video_clips(dataset_path, video_key))
        batch_clips: list[torch.Tensor] = []
        batch_paths: list[Path] = []
        for clip_path in tqdm(
            video_clips,
            desc=f"Encoding {dataset_path.name}",
            unit="clip",
            total=len(video_clips),
            leave=False,
        ):
            preprocessed_file = _preprocessed_path(clip_path, config.preprocessed_suffix).with_suffix(".safetensors")
            if preprocessed_file.exists() and not config.overwrite:
                dataset_skipped += 1
                continue
            clip = _decode_clip(clip_path, config.num_frames, resize_size)
            batch_clips.append(clip)
            batch_paths.append(clip_path)
            if len(batch_clips) >= config.batch_size:
                dataset_processed += _flush_batch_vjepa(
                    encoder,
                    batch_clips,
                    batch_paths,
                    device,
                    config.preprocessed_suffix,
                )
        dataset_processed += _flush_batch_vjepa(
            encoder,
            batch_clips,
            batch_paths,
            device,
            config.preprocessed_suffix,
        )
        total_processed += dataset_processed
        total_skipped += dataset_skipped
        logger.info(
            f"Dataset {dataset_path.name}: processed {dataset_processed} clips, "
            f"skipped {dataset_skipped} existing files."
        )

    logger.info(f"Finished V-JEPA preprocessing. Saved {total_processed} clips (skipped {total_skipped}).")


def preprocess(config: PreprocessConfig) -> None:
    device_name = (
        config.device
        if config.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = torch.device(device_name)

    if list(config.video_dataset_path) == [default_split_path("gr1_train")] and not Path(
        config.video_dataset_path[0]
    ).is_dir():
        raise FileNotFoundError(missing_split_message("gr1_train"))
    dataset_roots = _expand_dataset_roots(config.video_dataset_path)
    if not dataset_roots:
        raise ValueError("No dataset directories found to preprocess.")

    video_key_map = load_video_key_map(config.video_key_map_path)

    resize_size = ENCODER_RESIZE_SIZE[config.encoder_type]

    # Apply sharding to distribute datasets across GPUs
    all_dataset_roots = dataset_roots
    dataset_roots = _shard_list(dataset_roots, config.num_shards, config.shard_index)

    logger.info("=" * 60)
    logger.info(f"Shard {config.shard_index + 1}/{config.num_shards}")
    logger.info("=" * 60)
    logger.info(f"Total datasets: {len(all_dataset_roots)}")
    logger.info(f"Datasets for this shard: {len(dataset_roots)}")
    logger.info(f"Encoder type: {config.encoder_type}")
    logger.info(f"Num frames: {config.num_frames}")
    logger.info(f"Resize size: {resize_size}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Device: {device}")
    logger.info(f"Datasets: {[p.name for p in dataset_roots]}")
    logger.info("=" * 60)
    
    if not dataset_roots:
        logger.info(f"No datasets assigned to shard {config.shard_index}. Exiting.")
        return
    
    if config.encoder_type == "vjepa":
        preprocess_vjepa(config, device, dataset_roots, video_key_map, resize_size)
    else:
        raise ValueError(f"Unknown encoder_type: {config.encoder_type}. Expected 'vjepa'.")


def main() -> None:
    config = tyro.cli(PreprocessConfig)
    preprocess(config)


if __name__ == "__main__":
    main()
