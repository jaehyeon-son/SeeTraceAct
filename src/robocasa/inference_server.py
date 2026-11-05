# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Video-Conditioned Policy Inference Server for RoboCasa

This script runs SeeTraceAct as a ZMQ server that can be accessed
by the RoboCasa environment client. This separation allows running the policy and
RoboCasa in separate conda environments to avoid dependency conflicts.

The server manages demo video loading and caching for video-conditioned inference.

Demo videos are read from the gr1_eval split of the RoboCasa-DC download
(datasets/RoboCasa-DC, or $ROBOCASA_DC_ROOT) unless --video-dataset-path is given.

Usage:
    python inference_server.py \\
        --model-type seetraceact \\
        --checkpoint-path ./checkpoints/seetraceact/checkpoint-50000 \\
        --port 5555
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# Suppress HuggingFace tokenizers parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Add `src/` to path for local project imports.
# Avoid adding repo root here because it introduces a conflicting top-level
# `src` namespace package that breaks V-JEPA imports.
_SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from utils.robocasa_data_config import RoboCasaDataConfig
from utils.robocasa_dc import (
    default_split_path,
    load_video_key_map,
    missing_split_message,
    resolve_video_key,
)

from utils.video_clips import VideoClipLoader

from models import SeeTraceAct


# -----------------------------------------------------------------------
# Checkpoint loading helpers
# -----------------------------------------------------------------------


def _load_single_state_dict_file(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return torch.load(str(path), map_location="cpu")


def _load_indexed_state_dict(index_path: Path) -> dict[str, torch.Tensor]:
    with open(index_path, "r") as f:
        index_data = json.load(f)

    weight_map = index_data.get("weight_map", {})
    if not weight_map:
        raise ValueError(f"No weight_map found in index file: {index_path}")

    state_dict: dict[str, torch.Tensor] = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_path = index_path.parent / shard_name
        shard_state = _load_single_state_dict_file(shard_path)
        state_dict.update(shard_state)
    return state_dict


def _resolve_checkpoint_path(path_str: str) -> Path:
    ckpt_path = Path(path_str)
    if ckpt_path.is_dir():
        candidates = [
            ckpt_path / "pytorch_model.bin",
            ckpt_path / "model.safetensors",
            ckpt_path / "pytorch_model.safetensors",
            ckpt_path / "model.safetensors.index.json",
            ckpt_path / "pytorch_model.bin.index.json",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            "No supported checkpoint file found in checkpoint directory: "
            f"{ckpt_path}\nExpected one of: pytorch_model.bin, model.safetensors, "
            "pytorch_model.safetensors, model.safetensors.index.json, "
            "pytorch_model.bin.index.json"
        )

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return ckpt_path


def _load_state_dict_from_checkpoint(path_str: str) -> tuple[dict[str, torch.Tensor], Path]:
    resolved_path = _resolve_checkpoint_path(path_str)
    if resolved_path.name.endswith(".index.json"):
        state_dict = _load_indexed_state_dict(resolved_path)
    else:
        state_dict = _load_single_state_dict_file(resolved_path)
    return state_dict, resolved_path


# -----------------------------------------------------------------------
# Video-Conditioned Policy Inference Server
# -----------------------------------------------------------------------

class VideoInferenceServer:
    """
    ZMQ server for video-conditioned policy inference (SeeTraceAct).
    
    Manages demo video loading and caching for efficient inference.
    """

    def __init__(
        self,
        policy: SeeTraceAct,
        video_dataset_path: str,
        video_key_map_path: Optional[str],
        modality_transform,
        video_num_frames: int = 64,
        video_crop_size: int = 256,
        video_use_preprocessed: bool = True,
        video_preprocessed_suffix: str = "_preprocessed",
        device: str = "cuda:0",
        port: int = 5555,
        api_token: Optional[str] = None,
    ):
        self.policy = policy
        self.video_dataset_path = Path(video_dataset_path)
        self.video_num_frames = video_num_frames
        self.video_crop_size = video_crop_size
        self.video_use_preprocessed = video_use_preprocessed
        self.video_preprocessed_suffix = video_preprocessed_suffix
        self.device = device
        self.port = port
        self.api_token = api_token

        # Modality transform for observation processing and action denormalization
        self._modality_transform = modality_transform
        self._modality_transform.eval()

        # Optional task_name -> video_key override; otherwise read from each task's meta/info.json.
        self.video_key_map = load_video_key_map(video_key_map_path)

        # Video loaders per task (lazy initialization)
        self.video_loaders: Dict[str, VideoClipLoader] = {}

        # Cached video data for current episode batch
        self._cached_video_tensor: Optional[torch.Tensor] = None
        self._cached_video_features: Optional[torch.Tensor] = None
        self._cached_video_tokens: Optional[torch.Tensor] = None
        self._cached_episode_id: Optional[str] = None

        print("Video inference server initialized")

    def _get_video_loader(self, task_name: str) -> VideoClipLoader:
        """Get or create video loader for the given task."""
        if task_name not in self.video_loaders:
            dataset_path = self.video_dataset_path / task_name
            if not dataset_path.exists():
                raise FileNotFoundError(f"Video dataset not found for task '{task_name}': {dataset_path}")
            video_key = resolve_video_key(dataset_path, self.video_key_map, task_name)

            self.video_loaders[task_name] = VideoClipLoader(
                dataset_path=dataset_path,
                video_key=video_key,
                num_frames=self.video_num_frames,
                crop_size=self.video_crop_size,
                prefer_preprocessed=self.video_use_preprocessed,
                preprocessed_suffix=self.video_preprocessed_suffix,
            )
            print(f"Created video loader for task: {task_name}")

        return self.video_loaders[task_name]

    def list_available_episodes(self, task_name: str, candidate_indices: List[int]) -> List[int]:
        """Return the subset of ``candidate_indices`` whose demo videos are available.

        Used by the eval client to pre-filter seeds/episodes before rollout so
        we don't raise "Demo video not found" mid-evaluation.
        """
        try:
            loader = self._get_video_loader(task_name)
        except (ValueError, FileNotFoundError) as e:
            print(f"[list_available_episodes] cannot resolve videos for '{task_name}': {e}")
            return []
        return [int(idx) for idx in candidate_indices if loader.clip_exists(int(idx))]

    def _load_videos_for_episode(self, task_name: str, episode_indices: List[int]) -> None:
        """Load demo video clips for a batch of episodes."""
        loader = self._get_video_loader(task_name)

        # Filter out placeholder indices (-1) for exhausted environments
        valid_indices = [idx for idx in episode_indices if idx >= 0]
        
        clips: List[torch.Tensor] = []
        for ep_idx in valid_indices:
            clip = loader.get_clip(ep_idx)
            if clip is None:
                raise RuntimeError(
                    f"Demo video not found for task '{task_name}' "
                    f"(episode_index={ep_idx}, video_key={loader.video_key}). "
                    f"Dataset path: {self.video_dataset_path / task_name}"
                )
            clips.append(clip)

        if self.video_use_preprocessed:
            # Stack: list of [N_tokens, D] (bfloat16) -> [B, N_tokens, D]
            video_features = torch.stack(clips).to(device=self.device)
            self._cached_video_features = video_features
            self._cached_video_tensor = None
            print(f"  Loaded preprocessed video features: {self._cached_video_features.shape} "
                  f"(batch of {len(valid_indices)} demos for seeds {valid_indices})")
        else:
            # Stack: list of [T, C, H, W] (float32) -> [B, T, C, H, W]
            clip_tensor = torch.stack(clips).to(dtype=torch.bfloat16, device=self.device)
            # SeeTraceAct expects [B, C, T, H, W]
            clip_tensor = clip_tensor.permute(0, 2, 1, 3, 4).contiguous()
            self._cached_video_tensor = clip_tensor
            self._cached_video_features = None
            print(f"  Loaded raw video clips: {self._cached_video_tensor.shape} "
                  f"(batch of {len(valid_indices)} demos for seeds {valid_indices})")

        # Clear video tokens cache (will be computed on first inference)
        self._cached_video_tokens = None

    @staticmethod
    def _check_state_is_batched(obs: Dict[str, Any]) -> bool:
        for key, value in obs.items():
            if "state" in key and isinstance(value, np.ndarray) and len(value.shape) < 3:
                return False
        return True

    @staticmethod
    def _unsqueeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
        unsqueezed = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                unsqueezed[key] = np.expand_dims(value, axis=0)
            elif isinstance(value, list):
                unsqueezed[key] = np.expand_dims(np.array(value), axis=0)
            elif isinstance(value, torch.Tensor):
                unsqueezed[key] = value.unsqueeze(0)
            else:
                unsqueezed[key] = value
        return unsqueezed

    @staticmethod
    def _squeeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
        squeezed = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                squeezed[key] = np.squeeze(value, axis=0)
            elif isinstance(value, torch.Tensor):
                squeezed[key] = value.squeeze(0)
            else:
                squeezed[key] = value
        return squeezed

    def _normalize_observations_like_gr00t(
        self, observations: Dict[str, Any]
    ) -> tuple[Dict[str, Any], bool]:
        """
        Mirror Gr00tPolicy.get_action preprocessing as closely as possible.
        """
        obs_copy = observations.copy()
        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = self._unsqueeze_dict_values(obs_copy)

        for key, value in obs_copy.items():
            if not isinstance(value, np.ndarray):
                obs_copy[key] = np.array(value)

        normalized_input = self._modality_transform(obs_copy)
        return normalized_input, is_batch

    def _unnormalize_action_like_gr00t(
        self, normalized_action: torch.Tensor, is_batch: bool
    ) -> Dict[str, Any]:
        unnormalized_action = self._modality_transform.unapply({"action": normalized_action.cpu()})
        if not is_batch:
            unnormalized_action = self._squeeze_dict_values(unnormalized_action)
        return unnormalized_action

    @staticmethod
    def _remap_binary_actions_for_robot(action_dict: Dict[str, Any]) -> Dict[str, Any]:
        binary_action_keys = ["action.right_gripper", "action.base_mode_switch"]
        for key in binary_action_keys:
            if key in action_dict:
                binary_values = action_dict[key]
                if isinstance(binary_values, np.ndarray):
                    robot_values = ((binary_values > 0).astype(binary_values.dtype) * 2 - 1)
                else:
                    robot_values = ((binary_values > 0).to(binary_values.dtype) * 2 - 1)
                action_dict[key] = robot_values
        return action_dict

    def get_action(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle get_action request from client.
        
        Request format:
        {
            "observations": {...},  # GR00T format observations (raw numpy arrays)
            "task_name": "PnPCabToCounter",
            "episode_indices": [0, 1, 2, ...],  # env seeds, map to demo videos
            "episode_id": "unique_id",  # for cache management
        }
        
        Returns:
        {
            "action": {...},  # Unnormalized action dict ready for robot
            "video_loaded": bool,  # indicates if new video was loaded
        }
        """
        episode_id = request.get("episode_id")
        task_name = request.get("task_name")
        episode_indices = request.get("episode_indices", [])
        observations = request.get("observations", {})

        video_loaded = False

        # Load videos if new episode
        if episode_id != self._cached_episode_id:
            print(f"\nLoading videos for new episode: {task_name}, seeds={episode_indices}")
            self._load_videos_for_episode(task_name, episode_indices)
            self._cached_episode_id = episode_id
            video_loaded = True

        normalized_input, is_batch = self._normalize_observations_like_gr00t(observations)

        # Get active environment indices from request (if provided)
        active_env_indices = request.get("active_env_indices")

        # Compute video tokens if not cached
        if self._cached_video_tokens is None:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                self._cached_video_tokens = self.policy.compute_video_tokens(
                    video=self._cached_video_tensor,
                    video_features=self._cached_video_features,
                )
            print(f"  Computed video tokens: {self._cached_video_tokens.shape}")
        
        # Select video tokens for the current batch
        video_tokens_for_batch = self._cached_video_tokens
        if self._cached_video_tokens is not None:
            cached_batch_size = self._cached_video_tokens.shape[0]
            
            if active_env_indices is not None:
                # Select video tokens for specific active environments
                active_env_indices = [int(i) for i in active_env_indices]  # Ensure int type
                if len(active_env_indices) != cached_batch_size:
                    # Filter to only valid indices
                    valid_indices = [i for i in active_env_indices if i < cached_batch_size]
                    if valid_indices:
                        video_tokens_for_batch = self._cached_video_tokens[valid_indices]
            else:
                # Fallback: determine batch size from observations
                current_batch_size = None
                for k, v in normalized_input.items():
                    if isinstance(v, torch.Tensor) and v.dim() >= 2:
                        current_batch_size = v.shape[0]
                        break
                
                if current_batch_size is not None and current_batch_size != cached_batch_size:
                    if current_batch_size < cached_batch_size:
                        video_tokens_for_batch = self._cached_video_tokens[:current_batch_size]
                    else:
                        print(f"Warning: current_batch_size ({current_batch_size}) > cached_batch_size ({cached_batch_size})")

        # Get action from policy
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            action_output = self.policy.get_action(
                normalized_input,
                video_tokens=video_tokens_for_batch,
            )

        # Unapply transforms to get raw actions
        normalized_action = action_output["action_pred"].float()
        unnormalized_action = self._unnormalize_action_like_gr00t(normalized_action, is_batch)
        unnormalized_action = self._remap_binary_actions_for_robot(unnormalized_action)

        return {
            "action": unnormalized_action,
            "video_loaded": video_loaded,
        }

    def run(self):
        """Start the ZMQ server."""
        try:
            import zmq
        except ImportError:
            raise ImportError("ZMQ server requires pyzmq. Install with: pip install pyzmq")

        try:
            import msgpack
        except ImportError:
            raise ImportError("ZMQ server requires msgpack. Install with: pip install msgpack")

        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f"tcp://*:{self.port}")

        print(f"\n{'='*60}")
        print(f"Video-Conditioned Policy Server Running")
        print(f"{'='*60}")
        print(f"Port: {self.port}")
        print(f"Model type: {type(self.policy).__name__}")
        print(f"Video dataset: {self.video_dataset_path}")
        print(f"Use preprocessed: {self.video_use_preprocessed}")
        print(f"Press Ctrl+C to stop the server")
        print(f"{'='*60}\n")

        def encode_custom_classes(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                import io
                output = io.BytesIO()
                np.save(output, obj, allow_pickle=False)
                return {"__ndarray_class__": True, "as_npy": output.getvalue()}
            return obj

        def decode_custom_classes(obj: Dict[str, Any]) -> Any:
            if "__ndarray_class__" in obj:
                import io
                return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
            return obj

        try:
            while True:
                # Receive request
                message = socket.recv()
                request = msgpack.unpackb(message, object_hook=decode_custom_classes)

                # Check API token if configured
                if self.api_token:
                    if request.get("api_token") != self.api_token:
                        response = {"error": "Invalid API token"}
                        socket.send(msgpack.packb(response, default=encode_custom_classes))
                        continue

                # Handle request
                endpoint = request.get("endpoint", "get_action")
                try:
                    if endpoint == "get_action":
                        data = request.get("data", {})
                        response = self.get_action(data)
                    elif endpoint == "list_available_episodes":
                        data = request.get("data", {})
                        task_name = data.get("task_name")
                        candidate_indices = data.get("candidate_indices", [])
                        available = self.list_available_episodes(task_name, candidate_indices)
                        response = {"available_indices": available}
                    elif endpoint == "list_episode_status":
                        data = request.get("data", {})
                        task_name = data.get("task_name")
                        candidate_indices = data.get("candidate_indices", [])
                        # Video server has no notion of "failed" episodes; only
                        # missing vs available.
                        available = self.list_available_episodes(task_name, candidate_indices)
                        available_set = set(available)
                        missing = [int(i) for i in candidate_indices if int(i) not in available_set]
                        response = {
                            "available_indices": available,
                            "failed_indices": [],
                            "missing_indices": missing,
                        }
                    else:
                        response = {"error": f"Unknown endpoint: {endpoint}"}
                except Exception as e:
                    import traceback
                    response = {
                        "error": f"Server error: {str(e)}",
                        "traceback": traceback.format_exc(),
                    }
                    print(f"Error processing request: {e}")
                    print(traceback.format_exc())

                # Send response
                socket.send(msgpack.packb(response, default=encode_custom_classes))

        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            socket.close()
            context.term()


def main():
    parser = argparse.ArgumentParser(
        description="Policy Inference Server for RoboCasa",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Model arguments
    parser.add_argument("--model-type", type=str, required=True,
                        choices=["seetraceact"],
                        help="Model type to load")
    parser.add_argument("--checkpoint-path", type=str, required=True,
                        help="Path to checkpoint directory or direct checkpoint file. "
                        "Supports pytorch_model.bin and safetensors files.")
    parser.add_argument("--use-gr00t-checkpoint", action="store_true",
                        help="Interpret --checkpoint-path as a plain GR00T checkpoint and load it "
                        "into policy.gr00t instead of the full SeeTraceAct policy.")
    parser.add_argument("--gr00t-pretrained-path", type=str, default=None,
                        help="Path to base GR00T model (HuggingFace ID or local). "
                        "If not provided, will use config.json from checkpoint directory.")
    parser.add_argument("--embodiment-tag", type=str, default="new_embodiment",
                        help="Embodiment tag")
    parser.add_argument("--denoising-steps", type=int, default=4,
                        help="Number of denoising steps for action generation")
    parser.add_argument("--use-trace-head", action="store_true",
                        help="Enable trace prediction head in the backbone (required when loading "
                        "checkpoints trained with trace loss)")
    parser.add_argument("--use-trace-validity-head", action="store_true",
                        help="Enable trace validity prediction heads (original masked-loss mode). "
                        "When not set, trace heads regress all coordinates without validity masking.")
    parser.add_argument("--num-trace-points", type=int, default=5,
                        help="Number of trace points per camera (must match training config)")
    parser.add_argument("--hide-trace-from-action-head", action="store_true",
                        help="Strip trace tokens from lm_output before the action head (only applies "
                        "when --use-trace-head is set). Default: action head sees trace tokens.")

    # Video encoder configuration
    parser.add_argument("--jepa-checkpoint-path", type=str,
                        default=str(REPO_ROOT / "vjepa2" / "checkpoints" / "vitg.pt"),
                        help="Path to V-JEPA 2 checkpoint (only used with --no-video-use-preprocessed)")
    parser.add_argument("--video-num-frames", type=int, default=64,
                        help="Number of video frames to sample (raw mode only)")
    parser.add_argument("--video-crop-size", type=int, default=256,
                        help="Video crop size for resizing (raw mode only)")

    # Video compressor configuration
    parser.add_argument("--num-video-tokens", type=int, default=32,
                        help="Number of compressed video tokens")
    parser.add_argument("--video-input-dim", type=int, default=768,
                        help="Video input dimension to GR00T backbone")
    parser.add_argument("--video-compressor-depth", type=int, default=12)
    parser.add_argument("--video-compressor-heads", type=int, default=12)
    parser.add_argument("--video-compressor-dim-head", type=int, default=64)
    parser.add_argument("--video-compressor-ff-mult", type=int, default=4)
    parser.add_argument("--video-compressor-media-dim", type=int, default=768,
                        help="Input feature dim of the Perceiver video compressor "
                             "(must match training)")

    # Demo video dataset arguments
    parser.add_argument("--video-dataset-path", type=str, default=default_split_path("gr1_eval"),
                        help="Directory with one LeRobot-format demo-video dataset per task. Default: the "
                             "gr1_eval split of the RoboCasa-DC download (datasets/RoboCasa-DC, or "
                             "$ROBOCASA_DC_ROOT).")
    parser.add_argument("--video-key-map-path", type=str, default=None,
                        help="Optional JSON mapping task names to demo camera keys. By default the camera "
                             "is read from each task's meta/info.json.")
    parser.add_argument("--video-use-preprocessed", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the precomputed V-JEPA 2 features written by preprocess_video_features.py "
                             "(default). Pass --no-video-use-preprocessed to decode the demo videos and run "
                             "the encoder online.")
    parser.add_argument("--video-preprocessed-suffix", type=str, default="_preprocessed",
                        help="Suffix for preprocessed feature directories")

    # Server arguments
    parser.add_argument("--port", type=int, default=5555,
                        help="Port number for the server")
    parser.add_argument("--host", type=str, default="localhost",
                        help="Host address for the server (not used for ZMQ bind)")
    parser.add_argument("--api-token", type=str, default=None,
                        help="API token for authentication (optional)")

    # Device configuration
    parser.add_argument("--device", type=str, default=None,
                        help="Device for policy (e.g., cuda:0, cpu)")

    args = parser.parse_args()

    print("="*60)
    print("RoboCasa Policy Inference Server")
    print("="*60)
    print(f"Model type: {args.model_type}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Use GR00T checkpoint mode: {args.use_gr00t_checkpoint}")
    print(f"Video dataset: {args.video_dataset_path}")
    print(f"Video key map: {args.video_key_map_path}")
    print(f"Use preprocessed: {args.video_use_preprocessed}")
    print(f"Port: {args.port}")
    print("="*60)

    # Load RoboCasa data configuration
    print("\nLoading RoboCasa data configuration...")
    data_config = RoboCasaDataConfig()
    modality_config = data_config.modality_config()
    modality_transform = data_config.transform()

    # Determine device
    device = args.device
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Load policy
    print(f"\nLoading {args.model_type} policy on device: {device}")

    if not args.video_dataset_path:
        raise ValueError("--video-dataset-path is required")
    if not os.path.isdir(args.video_dataset_path):
        if args.video_dataset_path == default_split_path("gr1_eval"):
            raise FileNotFoundError(missing_split_message("gr1_eval"))
        raise FileNotFoundError(f"Video dataset not found: {args.video_dataset_path}")

    import logging
    import warnings
    old_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if args.model_type == "seetraceact":
            # SeeTraceAct
            jepa_ckpt = None if args.video_use_preprocessed else args.jepa_checkpoint_path

            gr00t_pretrained = args.gr00t_pretrained_path
            gr00t_config = None
            if not gr00t_pretrained and args.checkpoint_path:
                ckpt_path = Path(args.checkpoint_path)
                # If path is a directory, use it directly; if file, use parent
                if ckpt_path.is_dir():
                    gr00t_config = str(ckpt_path)
                else:
                    gr00t_config = str(ckpt_path.parent)
                print(f"Using checkpoint directory for GR00T config: {gr00t_config}")

            policy = SeeTraceAct(
                gr00t_pretrained_path=gr00t_pretrained,
                gr00t_config_path=gr00t_config,
                jepa_checkpoint_path=jepa_ckpt,
                device=device,
                num_frames=args.video_num_frames,
                crop_size=args.video_crop_size,
                num_video_tokens=args.num_video_tokens,
                video_input_dim=args.video_input_dim,
                video_compressor_depth=args.video_compressor_depth,
                video_compressor_heads=args.video_compressor_heads,
                video_compressor_dim_head=args.video_compressor_dim_head,
                video_compressor_ff_mult=args.video_compressor_ff_mult,
                video_compressor_media_dim=args.video_compressor_media_dim,
                tune_visual=False,
                tune_llm=False,
                tune_projector=False,
                tune_diffusion_model=False,
                tune_video_encoder=False,
                tune_video_compressor=False,
                use_video_tokens=True,
                use_preprocessed_video_features=args.video_use_preprocessed,
                use_trace_head=args.use_trace_head,
                use_trace_validity_head=args.use_trace_validity_head,
                num_trace_points=args.num_trace_points,
                hide_trace_from_action_head=args.hide_trace_from_action_head,
            )
        else:
            raise ValueError(f"Unknown model_type: {args.model_type}")

    logging.getLogger().setLevel(old_level)

    # Load checkpoint weights
    if args.checkpoint_path:
        state_dict, ckpt_path = _load_state_dict_from_checkpoint(args.checkpoint_path)
        print(f"Loading checkpoint from: {ckpt_path}")
        if args.use_gr00t_checkpoint:
            print("Loading checkpoint into policy.gr00t (GR00T checkpoint mode).")
            msg = policy.gr00t.load_state_dict(state_dict, strict=False)
        else:
            msg = policy.load_state_dict(state_dict, strict=False)
        if msg.missing_keys:
            print(f"  Missing keys ({len(msg.missing_keys)}): {msg.missing_keys[:10]}...")
        if msg.unexpected_keys:
            print(f"  Unexpected keys ({len(msg.unexpected_keys)}): {msg.unexpected_keys[:10]}...")
        print("Checkpoint loaded.")

    # Set denoising steps on the action head
    if args.denoising_steps is not None:
        action_head = policy.gr00t.action_head
        if hasattr(action_head, "num_inference_timesteps"):
            action_head.num_inference_timesteps = args.denoising_steps
            print(f"Set action denoising steps to {args.denoising_steps}")

    # Move to device
    policy.to(device=device)
    policy.eval()

    print(f"Policy loaded successfully on device: {device}")

    # Load metadata for normalization stats
    ckpt_path = _resolve_checkpoint_path(args.checkpoint_path)
    
    # Determine checkpoint directory
    if ckpt_path.is_dir():
        ckpt_dir = ckpt_path
    else:
        ckpt_dir = ckpt_path.parent
    
    candidates = [
        ckpt_dir / "experiment_cfg" / "metadata.json",
        ckpt_dir.parent / "experiment_cfg" / "metadata.json",
    ]
    metadata_path = None
    for c in candidates:
        if c.exists():
            metadata_path = c
            break

    if metadata_path is not None:
        print(f"Loading metadata from: {metadata_path}")
        with open(metadata_path, "r") as f:
            metadatas = json.load(f)

        from gr00t.data.schema import DatasetMetadata
        from gr00t.data.embodiment_tags import EmbodimentTag

        embodiment_tag = EmbodimentTag(args.embodiment_tag)
        metadata_dict = metadatas.get(embodiment_tag.value)
        if metadata_dict is None:
            print(f"Warning: No metadata for embodiment tag '{embodiment_tag.value}'. Using first available.")
            first_key = next(iter(metadatas))
            metadata_dict = metadatas[first_key]

        metadata = DatasetMetadata.model_validate(metadata_dict)
        modality_transform.set_metadata(metadata)
        print("Metadata loaded for normalization transforms.")
    else:
        print("Warning: No experiment_cfg/metadata.json found near checkpoint. "
              "Normalization stats may be missing or defaults will be used.")

    # Create and start server
    server = VideoInferenceServer(
        policy=policy,
        video_dataset_path=args.video_dataset_path,
        video_key_map_path=args.video_key_map_path,
        modality_transform=modality_transform,
        video_num_frames=args.video_num_frames,
        video_crop_size=args.video_crop_size,
        video_use_preprocessed=args.video_use_preprocessed,
        video_preprocessed_suffix=args.video_preprocessed_suffix,
        device=device,
        port=args.port,
        api_token=args.api_token,
    )

    server.run()


if __name__ == "__main__":
    main()
