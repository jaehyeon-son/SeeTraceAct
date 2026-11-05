import os
import sys
import json
import subprocess
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, List, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import TrainingArguments, set_seed
from transformers.tokenization_utils_base import BatchEncoding
import tyro

# Ensure repo-level modules are importable.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Ensure Isaac-GR00T package is importable when running from repo root.
ISAAC_ROOT = REPO_ROOT / "Isaac-GR00T"
if ISAAC_ROOT.exists() and str(ISAAC_ROOT) not in sys.path:
    sys.path.insert(0, str(ISAAC_ROOT))

from gr00t.data.dataset import LeRobotSingleDataset, LeRobotMixtureDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.model.transforms import EMBODIMENT_TAG_MAPPING, DefaultDataCollator
from gr00t.experiment.trainer import DualBrainTrainer
from gr00t.utils.experiment import CheckpointFormatCallback

from models import SeeTraceAct
from utils.robocasa_data_config import RoboCasaDataConfig
from utils.robocasa_dc import (
    default_split_path,
    load_video_key_map,
    missing_split_message,
    resolve_video_key,
)
from utils.video_clips import VideoClipLoader

DEFAULT_HELD_OUT_TASKS = [
    "CloseDrawer",
    "TurnOffSinkFaucet",
    "OpenDoubleDoor",
    "CoffeeServeMug",
    "PnPCounterToMicrowave",
]


def _write_metadata_if_needed(
    exp_cfg_dir: Path,
    train_dataset: LeRobotSingleDataset | LeRobotMixtureDataset,
) -> None:
    rank = int(os.environ.get("RANK", 0))
    if rank != 0:
        return

    metadata_json: dict = {}
    metadata_path = exp_cfg_dir / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata_json = json.load(f)

    if isinstance(train_dataset, LeRobotSingleDataset):
        metadata_json.update(
            {train_dataset.tag: train_dataset.metadata.model_dump(mode="json")}
        )
    elif isinstance(train_dataset, LeRobotMixtureDataset):
        metadata_json.update(
            {
                tag: metadata.model_dump(mode="json")
                for tag, metadata in train_dataset.merged_metadata.items()  # type: ignore[attr-defined]
            }
        )
    else:
        raise ValueError(f"Unsupported dataset type: {type(train_dataset)}")

    with open(metadata_path, "w") as f:
        json.dump(metadata_json, f, indent=4)


class EEFTraceLoader:
    """
    Loads per-episode EEF trace data stored as parquet files.

    Reads from {dataset_path}/trace/episode_{idx:06d}.parquet and returns
    left/right traces of shape [L, 2] (pixel x, y normalized by image size).
    """

    def __init__(
        self,
        dataset_path: str | Path,
        num_trace_points: int = 5,
        trace_step_size: int = 1,
        use_trace_validity_head: bool = False,
    ):
        self.dataset_path = Path(dataset_path)
        self.num_trace_points = num_trace_points
        self.trace_step_size = trace_step_size
        self.use_trace_validity_head = use_trace_validity_head
        self._trace_subdir = "trace"

        info_path = self.dataset_path / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Missing info.json at {info_path}")
        with open(info_path) as f:
            info = json.load(f)
        self.chunk_size: int = info["chunks_size"]

    def _get_path(self, episode_index: int) -> Path:
        return self.dataset_path / self._trace_subdir / f"episode_{episode_index:06d}.parquet"

    def check_exists(self, episode_index: int) -> bool:
        return self._get_path(episode_index).exists()

    def get_trace(
        self, episode_index: int, base_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return trace data for one training step.

        Extracts num_trace_points starting from base_index (inclusive).
        Points beyond the episode length are zero-padded; mask=False for padding.

        When use_trace_validity_head=True, out-of-frame coordinates are passed
        through as-is; compute_trace_loss derives per-view validity from whether
        pixel coords (x, y) are within [0, 1].

        When use_trace_validity_head=False, pixel coordinates are clipped to
        [-2, 3] to remove degenerate projection outliers while preserving
        out-of-frame directional information.

        Returns:
            left_trace:  [L, 2] float32
            right_trace: [L, 2] float32
            mask:        [L] bool — True for valid (non-padded) points
        """
        D = 2
        L = self.num_trace_points
        left_out = torch.full((L, D), -1.0, dtype=torch.float32)
        right_out = torch.full((L, D), -1.0, dtype=torch.float32)
        mask = torch.zeros(L, dtype=torch.bool)

        path = self._get_path(episode_index)
        if not path.exists():
            return left_out, right_out, mask

        df = pd.read_parquet(path)

        def _load_cam(cam_col: str) -> np.ndarray:
            x = df[cam_col]["x"].to_numpy()
            y = df[cam_col]["y"].to_numpy()
            return np.stack([x, y], axis=1)

        left_full = _load_cam("eef_trace_robot0_agentview_left_pixel_rc")
        right_full = _load_cam("eef_trace_robot0_agentview_right_pixel_rc")

        if not self.use_trace_validity_head:
            left_full = np.clip(left_full, -2.0, 3.0)
            right_full = np.clip(right_full, -2.0, 3.0)

        T = left_full.shape[0]

        for i in range(L):
            idx = base_index + i * self.trace_step_size
            if idx < T:
                left_out[i] = torch.from_numpy(left_full[idx])
                right_out[i] = torch.from_numpy(right_full[idx])
                mask[i] = True

        return left_out, right_out, mask


class VideoAugmentedLeRobotDataset(LeRobotSingleDataset):
    """
    Extends the base LeRobot dataset to attach an auxiliary video clip required by video encoders.

    Episodes without matching video files are automatically filtered out during initialization.
    """

    def __init__(
        self,
        *,
        video_dataset_path: str,
        video_key: str,
        video_num_frames: int,
        video_crop_size: int,
        video_use_preprocessed: bool,
        video_preprocessed_suffix: str,
        use_trace: bool = False,
        trace_dataset_path: str | None = None,
        num_trace_points: int = 5,
        trace_step_size: int = 5,
        use_trace_validity_head: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.video_loader = VideoClipLoader(
            dataset_path=video_dataset_path,
            video_key=video_key,
            num_frames=video_num_frames,
            crop_size=video_crop_size,
            prefer_preprocessed=video_use_preprocessed,
            preprocessed_suffix=video_preprocessed_suffix,
        )

        self.video_use_preprocessed = video_use_preprocessed

        # EEF trace loader (optional)
        self.trace_loader = None
        if use_trace:
            ds_path = trace_dataset_path if trace_dataset_path is not None else video_dataset_path
            self.trace_loader = EEFTraceLoader(
                dataset_path=ds_path,
                num_trace_points=num_trace_points,
                trace_step_size=trace_step_size,
                use_trace_validity_head=use_trace_validity_head,
            )

        # Filter out episodes without matching video files
        self._filter_valid_episodes()

    def _filter_valid_episodes(self):
        """
        Filter out episodes that don't have matching video files.

        This method updates:
        - _all_steps: filtered list of (trajectory_id, base_index) tuples
        - _trajectory_ids: filtered array of valid trajectory IDs
        - _trajectory_lengths: filtered array of trajectory lengths

        This is necessary because LeRobotMixtureDataset.sample_step() uses
        trajectory_ids and trajectory_lengths directly for sampling.
        """
        original_step_count = len(self._all_steps)
        original_traj_count = len(self._trajectory_ids)
        missing_files = []

        print(f"\n{'='*60}")
        print(f"Validating video files for dataset: {self.tag}")
        print(f"{'='*60}")

        # First pass: check which trajectories have valid video files
        valid_traj_mask = []
        for traj_id in self._trajectory_ids:
            exists = self.video_loader.clip_exists(traj_id)
            valid_traj_mask.append(exists)
            if not exists:
                missing_files.append(str(self.video_loader.expected_path(traj_id)))

        valid_traj_mask = np.array(valid_traj_mask)
        valid_trajectory_ids_set = set(self._trajectory_ids[valid_traj_mask])

        # Update _trajectory_ids and _trajectory_lengths (used by LeRobotMixtureDataset.sample_step)
        self._trajectory_ids = self._trajectory_ids[valid_traj_mask]
        self._trajectory_lengths = self._trajectory_lengths[valid_traj_mask]

        # Update _all_steps to only include valid trajectories
        valid_steps = [
            (traj_id, base_idx) 
            for traj_id, base_idx in self._all_steps 
            if traj_id in valid_trajectory_ids_set
        ]
        self._all_steps = valid_steps

        filtered_traj_count = original_traj_count - len(self._trajectory_ids)
        filtered_step_count = original_step_count - len(valid_steps)

        if filtered_traj_count > 0:
            print(f"\n[WARN] Filtered out {filtered_traj_count} trajectories (out of {original_traj_count}) due to missing video files:")
            print(f"   Valid trajectories remaining: {len(self._trajectory_ids)}")
            print(f"   Filtered steps: {filtered_step_count} (out of {original_step_count})")
            print(f"   Valid steps remaining: {len(valid_steps)}")
            print(f"\n   Missing files (showing first 10):")
            for missing_file in missing_files[:10]:
                print(f"   - {missing_file}")
            if len(missing_files) > 10:
                print(f"   ... and {len(missing_files) - 10} more")
        else:
            print(f"[OK] All {original_traj_count} trajectories have matching video files")

        print(f"{'='*60}\n")

    def process_step_with_video(self, trajectory_id: int, base_index: int) -> dict:
        raw = self.get_step_data(trajectory_id, base_index)
        processed = self.transforms(raw)
        clip = self.video_loader.get_clip(trajectory_id)

        # At this point, clip should always exist because we filtered in __init__
        # But add a safety check just in case
        if clip is None:
            raise RuntimeError(
                f"Video clip unexpectedly missing for episode {trajectory_id}. "
                "This should have been filtered during initialization."
            )

        if self.video_use_preprocessed:
            processed["video_features"] = clip
        else:
            processed["video_clip"] = clip

        # EEF trace GT (returns zero trace + empty mask if file is missing)
        if self.trace_loader is not None:
            left_trace, right_trace, trace_mask = self.trace_loader.get_trace(
                trajectory_id, base_index
            )
            processed["trace_left"] = left_trace    # [L, 2] float32
            processed["trace_right"] = right_trace  # [L, 2] float32
            processed["trace_mask"] = trace_mask    # [L] bool

        return processed

    def __getitem__(self, index: int) -> dict:
        trajectory_id, base_index = self.all_steps[index]
        return self.process_step_with_video(trajectory_id, base_index)


class VideoAugmentedLeRobotMixtureDataset(LeRobotMixtureDataset):
    """
    Wrapper over the default mixture dataset that preserves video clips by calling the
    dataset-specific `process_step_with_video` method.
    """

    def __getitem__(self, index: int) -> dict:
        dataset, trajectory_id, base_index = self.sample_step(index)
        if hasattr(dataset, "process_step_with_video"):
            return dataset.process_step_with_video(trajectory_id, base_index)
        return dataset.transforms(dataset.get_step_data(trajectory_id, base_index))


class VideoDataCollator(DefaultDataCollator):
    """
    Base collator that handles video_features and video_clip tensors.
    Extends DefaultDataCollator to extract video data before calling parent.
    """

    def __call__(self, features: List[dict]) -> dict:
        # Extract video tensors before calling parent collator to avoid np.stack on torch.Tensor
        video_features_list = [item.pop("video_features", None) for item in features]
        video_clip_list = [item.pop("video_clip", None) for item in features]

        # Extract trace GT tensors
        trace_left_list = [item.pop("trace_left", None) for item in features]
        trace_right_list = [item.pop("trace_right", None) for item in features]
        trace_mask_list = [item.pop("trace_mask", None) for item in features]

        batch = super().__call__(features)

        # Handle video_features (preprocessed encoder features) - already torch.Tensor
        if video_features_list[0] is not None:
            batch["video_features"] = torch.stack(video_features_list)

        # Handle video_clip (raw video frames) - already torch.Tensor
        if video_clip_list[0] is not None:
            batch["video_clip"] = torch.stack(video_clip_list)

        # Handle trace GT
        if trace_left_list[0] is not None:
            batch["trace_left"] = torch.stack(trace_left_list)    # [B, L, 2]
            batch["trace_right"] = torch.stack(trace_right_list)  # [B, L, 2]
            batch["trace_mask"] = torch.stack(trace_mask_list)    # [B, L]

        return batch


class VideoAwareTrainer(DualBrainTrainer):
    """
    Custom trainer that passes the JEPA video clip into the wrapped policy and
    stores checkpoints as plain PyTorch state dicts.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Storage for custom metrics accumulation across gradient accumulation steps
        self._custom_metrics_accum = {}  # Accumulated sums
        self._custom_metrics_count = {}  # Count of accumulations per key
        self._custom_metrics = {}  # Final averaged metrics to be logged
        self._latest_grad_norm_metrics = {}

    @staticmethod
    def _compute_global_grad_norm(parameters) -> float | None:
        grads = [p.grad.detach().float() for p in parameters if p.grad is not None]
        if not grads:
            return None

        grad_norms = torch.stack([grad.norm(2) for grad in grads])
        return torch.norm(grad_norms, 2).item()

    def _collect_component_grad_norms(self, model) -> dict[str, float]:
        base_model = getattr(model, "module", model)
        metrics: dict[str, float] = {}

        gr00t_model = getattr(base_model, "gr00t", None)
        if gr00t_model is None:
            return metrics

        action_head = getattr(gr00t_model, "action_head", None)
        action_policy_grad_norm = self._compute_global_grad_norm(
            action_head.parameters() if action_head is not None else []
        )
        if action_policy_grad_norm is not None:
            metrics["grad_norm_action_policy"] = action_policy_grad_norm

        video_compressor = getattr(base_model, "video_compressor", None)
        video_feature_adapter = getattr(base_model, "video_feature_adapter", None)
        video_params = itertools.chain(
            video_compressor.parameters() if video_compressor is not None else [],
            video_feature_adapter.parameters() if video_feature_adapter is not None else [],
        )
        video_compressor_grad_norm = self._compute_global_grad_norm(video_params)
        if video_compressor_grad_norm is not None:
            metrics["grad_norm_video_compressor"] = video_compressor_grad_norm

        return metrics

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if isinstance(inputs, BatchEncoding):
            inputs = inputs.to_dict()
        else:
            inputs = dict(inputs)

        video_clip = inputs.pop("video_clip", None)
        video_features = inputs.pop("video_features", None)
        if video_clip is None and video_features is None:
            raise ValueError(
                "Batch is missing 'video_clip' or 'video_features' required for JEPA conditioning."
            )
        if video_features is not None:
            video_features = video_features.to(dtype=torch.bfloat16)
        video_tensor = None
        if video_clip is not None:
            video_tensor = video_clip.permute(0, 2, 1, 3, 4).contiguous()  # [B, 3, T, H, W]

        outputs = model(
            inputs,
            video=video_tensor,
            video_features=video_features,
        )
        loss = outputs["loss"]

        # Accumulate custom metrics across gradient accumulation steps
        # This mirrors how the Trainer accumulates loss across micro-batches
        for key in ["action_loss", "trace_loss"]:
            if key in outputs and outputs[key] is not None:
                value = outputs[key].detach().item()
                if key not in self._custom_metrics_accum:
                    self._custom_metrics_accum[key] = 0.0
                    self._custom_metrics_count[key] = 0
                self._custom_metrics_accum[key] += value
                self._custom_metrics_count[key] += 1

        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        try:
            try:
                loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                loss = super().training_step(model, inputs)
        finally:
            pass

        if getattr(self.accelerator, "sync_gradients", True):
            self._latest_grad_norm_metrics = self._collect_component_grad_norms(model)

        return loss

    def log(self, logs: dict, start_time: float = None, **kwargs) -> None:
        """Override log to inject custom metrics before logging."""
        # Compute averaged metrics from accumulated values
        if self._custom_metrics_accum:
            for key in self._custom_metrics_accum:
                count = self._custom_metrics_count.get(key, 1)
                if count > 0:
                    self._custom_metrics[key] = self._custom_metrics_accum[key] / count
            # Reset accumulators after computing averages
            self._custom_metrics_accum = {}
            self._custom_metrics_count = {}

        # Add averaged custom metrics to the logs dict
        if self._custom_metrics:
            logs.update(self._custom_metrics)
            self._custom_metrics = {}  # Clear after adding

        if self._latest_grad_norm_metrics:
            logs.update(self._latest_grad_norm_metrics)
            self._latest_grad_norm_metrics = {}

        super().log(logs, start_time, **kwargs)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir
        if not self.args.should_save:
            return

        state_dict = self.model.state_dict()

        os.makedirs(output_dir, exist_ok=True)
        hf_checkpoint_path = Path(output_dir) / "pytorch_model.bin"
        torch.save(state_dict, hf_checkpoint_path)

        gr00t_config_path = Path(output_dir) / "config.json"
        gr00t_config = self.model.gr00t.config.to_dict()  # type: ignore[attr-defined]
        with open(gr00t_config_path, "w") as f:
            json.dump(gr00t_config, f, indent=2)


class VideoTrainRunner:
    """
    Minimal runner modeled after the stock GR00T training pipeline, but wired to the
    VideoAwareTrainer so we can handle video clips transparently.
    """

    def __init__(
        self,
        *,
        model: SeeTraceAct,
        training_args: TrainingArguments,
        train_dataset: LeRobotSingleDataset | LeRobotMixtureDataset,
        resume_from_checkpoint: bool = False,
    ):
        self.training_args = training_args
        self.output_dir = Path(training_args.output_dir)
        self.exp_cfg_dir = self.output_dir / "experiment_cfg"
        self.exp_cfg_dir.mkdir(parents=True, exist_ok=True)
        self.resume_from_checkpoint = resume_from_checkpoint
        self.train_dataset = train_dataset

        training_args.run_name = (
            training_args.output_dir.split("/")[-1]
            if training_args.run_name is None
            else training_args.run_name
        )
        print(f"Run name: {training_args.run_name}")

        data_collator = VideoDataCollator()
        compute_dtype = torch.float16 if training_args.bf16 else torch.float32
        set_seed(training_args.seed)

        self.trainer = VideoAwareTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            compute_dtype=compute_dtype,
        )

        ckpt_callback = CheckpointFormatCallback(
            run_name=training_args.run_name,
            exp_cfg_dir=self.exp_cfg_dir,
        )
        self.trainer.add_callback(ckpt_callback)

        self._write_metadata_if_needed()
        self._configure_reporting()

    def _write_metadata_if_needed(self):
        _write_metadata_if_needed(self.exp_cfg_dir, self.train_dataset)

    def _configure_reporting(self):
        report_to = self.training_args.report_to
        if isinstance(report_to, str):
            report_targets = {report_to}
        elif report_to is None:
            report_targets = set()
        else:
            report_targets = {str(target) for target in report_to}

        if "wandb" in report_targets:
            os.environ.setdefault("WANDB_PROJECT", "seetraceact")
            os.environ["WANDB_DIR"] = self.training_args.output_dir
            if self.resume_from_checkpoint:
                # Set WANDB_RUN_ID to attach to the original run when resuming.
                os.environ.setdefault("WANDB_RESUME", "allow")
            self.training_args.report_to = ["wandb"]
        else:
            tensorboard_dir = Path(self.training_args.output_dir) / "runs"
            tensorboard_dir.mkdir(parents=True, exist_ok=True)
            print(f"TensorBoard logs will be saved to: {tensorboard_dir}")
            self.training_args.report_to = ["tensorboard"]

    def train(self):
        self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
        self.trainer.save_state()
        self.trainer.save_model(self.training_args.output_dir, _internal_call=True)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.2f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / 1024**2:.2f} MB"
    return f"{num_bytes / 1024**3:.2f} GB"


def _module_param_stats(module: torch.nn.Module | None) -> tuple[int, int, int, int]:
    if module is None:
        return 0, 0, 0, 0
    total_params = 0
    trainable_params = 0
    total_bytes = 0
    trainable_bytes = 0
    for param in module.parameters():
        numel = param.numel()
        bytes_ = numel * param.element_size()
        total_params += numel
        total_bytes += bytes_
        if param.requires_grad:
            trainable_params += numel
            trainable_bytes += bytes_
    return total_params, trainable_params, total_bytes, trainable_bytes


def print_module_param_stats(policy: SeeTraceAct) -> None:
    print("\n" + "=" * 60)
    print("Parameter sizes by module")
    print("=" * 60)

    module_targets = {
        "policy": policy,
        "gr00t": policy.gr00t,
        "gr00t.backbone": policy.gr00t.backbone,
        "gr00t.action_head": policy.gr00t.action_head,
    }
    if hasattr(policy, "video_compressor"):
        module_targets["video_compressor"] = policy.video_compressor
    if hasattr(policy, "encoder"):
        module_targets["encoder"] = policy.encoder

    for name, module in module_targets.items():
        total_params, trainable_params, total_bytes, trainable_bytes = _module_param_stats(module)
        print(
            f"{name}: total={total_params:,} "
            f"({ _format_bytes(total_bytes) }), "
            f"trainable={trainable_params:,} "
            f"({ _format_bytes(trainable_bytes) })"
        )
    print("=" * 60 + "\n")

@dataclass
class ArgsConfig:
    dataset_path: List[str] = field(default_factory=lambda: [default_split_path("panda_train")])
    """Path(s) to LeRobot-format Panda datasets providing the standard GR00T inputs (and trace/ for
    the trace head). Default: the panda_train split of the RoboCasa-DC download
    (datasets/RoboCasa-DC, or $ROBOCASA_DC_ROOT)."""

    video_dataset_path: List[str] = field(default_factory=lambda: [default_split_path("gr1_train")])
    """Path(s) to datasets with the demonstration videos, paired with dataset_path by task name and
    episode index. Default: the gr1_train split of the RoboCasa-DC download."""

    held_out_tasks: List[str] = field(default_factory=lambda: list(DEFAULT_HELD_OUT_TASKS))
    """Tasks to exclude from training (held out for evaluation). Default: CloseDrawer, TurnOffSinkFaucet, OpenDoubleDoor, CoffeeServeMug, PnPCounterToMicrowave. Pass empty list to include all tasks."""

    output_dir: str = "./checkpoints/"
    run_name: str | None = None
    batch_size: int = 16
    max_steps: int = 60000
    num_gpus: int = 8
    save_steps: int = 500
    save_total_limit: int = 1

    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0

    dataloader_num_workers: int = 4
    dataloader_prefetch_factor: int = 1
    report_to: Literal["wandb", "tensorboard"] = "tensorboard"

    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    video_backend: Literal["torchcodec", "decord", "torchvision_av"] = "torchvision_av"

    model_type: Literal["seetraceact"] = "seetraceact"
    """Model type. Only 'seetraceact' is supported."""

    gr00t_pretrained_path: str = "nvidia/GR00T-N1.5-3B"
    jepa_checkpoint_path: str = str(REPO_ROOT / "vjepa2" / "checkpoints" / "vitg.pt")
    """Path to V-JEPA 2 checkpoint (only needed without --video-use-preprocessed)."""

    num_video_tokens: int = 32
    video_input_dim: int = 768
    video_num_frames: int = 64
    """Number of video frames to sample."""
    video_crop_size: int = 256
    """Video crop size for resizing."""
    video_key_map_path: str | None = None
    """Optional JSON mapping task name -> demo camera key. By default the camera is read from each
    task's meta/info.json (RoboCasa-DC lists exactly one GR-1 camera per task)."""
    video_use_preprocessed: bool = True
    """Read precomputed V-JEPA 2 features (see preprocess_video_features.py) instead of encoding the
    demo videos online. Pass --no-video-use-preprocessed to decode videos and run the encoder during
    training."""
    video_preprocessed_suffix: str = "_preprocessed"
    video_compressor_depth: int = 12
    video_compressor_heads: int = 12
    video_compressor_dim_head: int = 64
    video_compressor_ff_mult: int = 4
    video_compressor_media_dim: int = 768
    """Input feature dim of the Perceiver video compressor. V-JEPA 2 features (1408-d) are
    projected to this dim by a linear adapter."""

    tune_visual: bool = False
    """Tune the GR00T backbone vision tower."""
    tune_llm: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True
    tune_video_encoder: bool = False
    """Tune the V-JEPA 2 video encoder."""
    tune_video_compressor: bool = True
    resume: bool = False

    # Visual trace head parameters (MolmoAct-style)
    use_trace_head: bool = False
    """Enable visual trace prediction head: learns to predict future EEF trajectory."""
    use_trace_validity_head: bool = False
    """When use_trace_head=True, add validity classification heads and use Sigmoid on coordinate heads. When False, coordinate heads output unbounded values and GT is clipped to [-2, 3]."""
    hide_trace_from_action_head: bool = False
    """When use_trace_head=True, strip trace tokens from lm_output before the action head sees it. Default (False) lets the action head attend over trace tokens as well."""
    num_trace_points: int = 5
    """Number of trace points to predict."""
    trace_loss_weight: float = 1.0
    """Weight for trace prediction loss when combining with action and other losses."""
    trace_step_size: int = 5
    """Steps between each trace point."""

    gradient_checkpointing: bool = False
    torch_compile: bool = False


def _normalize_video_paths(dataset_paths: List[str], video_paths: List[str]) -> List[str]:
    if len(video_paths) == 1 and not (Path(video_paths[0]) / "meta" / "info.json").exists():
        # Single root (e.g. RoboCasa-DC gr1_train): pair each dataset with root/<task_name>.
        # Video datasets only need meta/info.json (used by VideoClipLoader), not the full
        # LeRobot metadata, so _expand_dataset_roots does not split them by itself.
        root = Path(video_paths[0])
        paired: list[str] = []
        for ds_path in dataset_paths:
            task_dir = root / Path(ds_path).name
            if not (task_dir / "meta" / "info.json").exists():
                raise FileNotFoundError(
                    f"No video dataset for task '{Path(ds_path).name}': "
                    f"expected {task_dir / 'meta' / 'info.json'}"
                )
            paired.append(str(task_dir))
        return paired
    if len(video_paths) == len(dataset_paths):
        return video_paths
    raise ValueError(
        "video_dataset_path must either be a single directory or match the number of dataset_path entries."
    )


def _expand_dataset_roots(paths: List[str]) -> List[str]:
    expanded: list[str] = []
    for path in paths:
        root = Path(path)
        if (root / "meta" / "modality.json").exists():
            expanded.append(str(root))
            continue
        if not root.exists():
            expanded.append(str(root))
            continue
        subdirs = [p for p in root.iterdir() if p.is_dir()]
        subdatasets = [
            str(p)
            for p in subdirs
            if (p / "meta" / "modality.json").exists()
        ]
        if subdatasets:
            expanded.extend(sorted(subdatasets))
        else:
            expanded.append(str(root))
    return expanded


def build_train_dataset(config: ArgsConfig) -> LeRobotSingleDataset | LeRobotMixtureDataset:
    embodiment_tag = EmbodimentTag(config.embodiment_tag)
    data_config = RoboCasaDataConfig()
    modality_configs = data_config.modality_config()
    transforms = data_config.transform()

    if not config.dataset_path:
        raise ValueError("dataset_path must be provided.")
    if not config.video_dataset_path:
        raise ValueError("video_dataset_path must be provided.")
    # Point at the download instructions when the default RoboCasa-DC location is empty.
    for split, paths in (("panda_train", config.dataset_path), ("gr1_train", config.video_dataset_path)):
        if paths == [default_split_path(split)] and not Path(paths[0]).is_dir():
            raise FileNotFoundError(missing_split_message(split))
    dataset_paths = _expand_dataset_roots(config.dataset_path)
    video_dataset_paths = _expand_dataset_roots(config.video_dataset_path)
    paired_video_paths = _normalize_video_paths(dataset_paths, video_dataset_paths)
    video_key_map = load_video_key_map(config.video_key_map_path)

    # Exclude held-out tasks from training
    if config.held_out_tasks:
        held_out_set = set(config.held_out_tasks)
        filtered_pairs = [
            (ds_path, vid_path)
            for ds_path, vid_path in zip(dataset_paths, paired_video_paths)
            if Path(ds_path).name not in held_out_set
        ]
        if filtered_pairs:
            dataset_paths, paired_video_paths = zip(*filtered_pairs)
            dataset_paths = list(dataset_paths)
            paired_video_paths = list(paired_video_paths)
        else:
            dataset_paths = []
            paired_video_paths = []
        print(
            f"Held out tasks (excluded from training): {config.held_out_tasks}. "
            f"Training on {len(dataset_paths)} tasks."
        )

    single_datasets: list[VideoAugmentedLeRobotDataset] = []
    for ds_path, vid_path in zip(dataset_paths, paired_video_paths):
        task_name = Path(ds_path).name
        video_key = resolve_video_key(vid_path, video_key_map, task_name)
        dataset = VideoAugmentedLeRobotDataset(
            dataset_path=ds_path,
            modality_configs=modality_configs,
            embodiment_tag=embodiment_tag,
            video_backend=config.video_backend,
            transforms=transforms,
            video_dataset_path=vid_path,
            video_key=video_key,
            video_num_frames=config.video_num_frames,
            video_crop_size=config.video_crop_size,
            video_use_preprocessed=config.video_use_preprocessed,
            video_preprocessed_suffix=config.video_preprocessed_suffix,
            # Trace Args
            use_trace=config.use_trace_head,
            trace_dataset_path=ds_path,
            num_trace_points=config.num_trace_points,
            trace_step_size=config.trace_step_size,
            use_trace_validity_head=config.use_trace_validity_head,
        )
        single_datasets.append(dataset)

    if len(single_datasets) == 1:
        return single_datasets[0]

    mixture = VideoAugmentedLeRobotMixtureDataset(
        data_mixture=[(dataset, 1.0) for dataset in single_datasets],
        mode="train",
        balance_dataset_weights=True,
        balance_trajectory_weights=True,
        seed=42,
        metadata_config={
            "percentile_mixing_method": "weighted_average",
        },
    )
    return mixture


def build_model(config: ArgsConfig, device: str) -> SeeTraceAct:
    if config.model_type == "seetraceact":
        return _build_jepa_model(config, device)
    raise ValueError(f"Unknown model_type: {config.model_type}. Expected 'seetraceact'.")


def _build_jepa_model(config: ArgsConfig, device: str) -> SeeTraceAct:
    """Build SeeTraceAct model with V-JEPA 2 encoder."""
    if not config.video_use_preprocessed and not config.jepa_checkpoint_path:
        raise ValueError("jepa_checkpoint_path must be specified when not using preprocessed features.")

    policy = SeeTraceAct(
        gr00t_pretrained_path=config.gr00t_pretrained_path,
        jepa_checkpoint_path=config.jepa_checkpoint_path,
        num_frames=config.video_num_frames,
        crop_size=config.video_crop_size,
        num_video_tokens=config.num_video_tokens,
        video_input_dim=config.video_input_dim,
        video_compressor_depth=config.video_compressor_depth,
        video_compressor_heads=config.video_compressor_heads,
        video_compressor_dim_head=config.video_compressor_dim_head,
        video_compressor_ff_mult=config.video_compressor_ff_mult,
        video_compressor_media_dim=config.video_compressor_media_dim,
        tune_visual=config.tune_visual,
        tune_llm=config.tune_llm,
        tune_projector=config.tune_projector,
        tune_diffusion_model=config.tune_diffusion_model,
        tune_video_encoder=config.tune_video_encoder,
        tune_video_compressor=config.tune_video_compressor,
        device=device,
        use_video_tokens=True,
        use_preprocessed_video_features=config.video_use_preprocessed,
        # Trace head args (flow through **gr00t_kwargs to GR00T_N1_5_Wrapper)
        use_trace_head=config.use_trace_head,
        use_trace_validity_head=config.use_trace_validity_head,
        num_trace_points=config.num_trace_points,
        trace_loss_weight=config.trace_loss_weight,
        hide_trace_from_action_head=config.hide_trace_from_action_head,
    )

    policy.video_compressor.to(dtype=torch.bfloat16)
    policy = policy.to(device)

    # Ensure video projector is initialized with small weights after model load.
    if hasattr(policy.gr00t, "backbone"):
        video_projector = getattr(policy.gr00t.backbone, "video_projector", None)
        if isinstance(video_projector, torch.nn.Linear):
            with torch.no_grad():
                torch.nn.init.normal_(video_projector.weight, std=1e-3)
                if video_projector.bias is not None:
                    torch.nn.init.zeros_(video_projector.bias)

    return policy


def _build_training_args(config: ArgsConfig) -> TrainingArguments:
    if config.run_name is not None:
        config.output_dir = os.path.join(config.output_dir, config.run_name)

    return TrainingArguments(
        output_dir=config.output_dir,
        run_name=config.run_name,
        remove_unused_columns=False,
        gradient_checkpointing=config.gradient_checkpointing,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        report_to=config.report_to,
        seed=42,
        do_eval=False,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=100,
        torch_compile=config.torch_compile,
        torch_compile_mode=None,
    )


def main(config: ArgsConfig):
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"

    train_dataset = build_train_dataset(config)

    policy = build_model(config, device)
    print_module_param_stats(policy)

    policy.gr00t.compute_dtype = "bfloat16"
    policy.gr00t.config.compute_dtype = "bfloat16"

    training_args = _build_training_args(config)

    runner = VideoTrainRunner(
        model=policy,
        training_args=training_args,
        train_dataset=train_dataset,
        resume_from_checkpoint=config.resume,
    )
    runner.train()


if __name__ == "__main__":
    cfg = tyro.cli(ArgsConfig)
    print("\n" + "=" * 60)
    model_name = {"seetraceact": "SeeTraceAct (V-JEPA 2)"}[cfg.model_type]
    print(f"{model_name} GR00T Training Configuration")
    print("=" * 60)
    for key, value in vars(cfg).items():
        print(f"{key}: {value}")
    print("=" * 60 + "\n")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    assert (
        cfg.num_gpus <= available_gpus
    ), f"Requested {cfg.num_gpus} GPUs, but only {available_gpus} available."
    assert cfg.num_gpus > 0, "Number of GPUs must be positive."

    print(f"Using {cfg.num_gpus} GPU(s).")
    if cfg.num_gpus == 1:
        main(cfg)
    else:
        if os.environ.get("IS_TORCHRUN", "0") == "1":
            main(cfg)
        else:
            script_path = Path(__file__).absolute()
            raw_args_list = sys.argv[1:]
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={cfg.num_gpus}",
                "--nnodes=1",
                str(script_path),
                *raw_args_list,
            ]
            print("Running torchrun command:", cmd)
            env = os.environ.copy()
            env["IS_TORCHRUN"] = "1"
            sys.exit(subprocess.run(cmd, env=env).returncode)
