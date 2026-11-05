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
Video-Conditioned Policy RoboCasa Evaluation Client - Restored Environments

This script runs RoboCasa environments restored from the predefined evaluation
scenes under {predefined_envs_root}/{env_name}/{seed}/ (environment.xml +
ep_meta.json + initial_state.npz). --predefined-envs-root defaults to the
eval_envs split of the RoboCasa-DC download (datasets/RoboCasa-DC, or
$ROBOCASA_DC_ROOT).

It communicates with the policy inference server (inference_server.py) over ZMQ
to get actions. For each seed N the server conditions the policy on gr1_eval
episode N, the demonstration collected from the same initial scene.

Usage:
    python eval.py --host localhost --port 5555 \\
        --env-name PnPCabToCounter --num-envs 5

Multi-GPU sharding via SLURM job array (e.g. #SBATCH --array=0-23):
    python eval.py --host localhost --port 5555 \\
        --num-shards 24 --shard-index ${SLURM_ARRAY_TASK_ID} \\
        --run-id ${SLURM_ARRAY_JOB_ID}
"""

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Suppress HuggingFace tokenizers parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from tianshou.env import SubprocVectorEnv
import imageio

# -----------------------------
# Headless / off-screen rendering
# -----------------------------
def _configure_mujoco_offscreen_rendering(mujoco_gl: Optional[str] = None, egl_device_id: Optional[int] = None) -> None:
    """Configure MuJoCo to render off-screen on headless servers."""
    desired = mujoco_gl or os.environ.get("MUJOCO_GL", None)
    
    if desired is None:
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not has_display:
            import torch
            desired = "egl" if torch.cuda.is_available() else "osmesa"
    
    if desired is not None:
        os.environ["MUJOCO_GL"] = desired
        if desired in {"egl", "osmesa"}:
            os.environ.setdefault("PYOPENGL_PLATFORM", desired)
    
    if egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(egl_device_id))


def _early_parse_render_args(argv: List[str]) -> Tuple[Optional[str], Optional[int]]:
    """Parse just the rendering-related args early, before robocasa imports."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mujoco-gl", type=str, default=None, choices=["egl", "osmesa", "glfw"])
    p.add_argument("--egl-device-id", type=int, default=None)
    args, _ = p.parse_known_args(argv)
    return args.mujoco_gl, args.egl_device_id


_early_mujoco_gl, _early_egl_device_id = _early_parse_render_args(sys.argv[1:])
_configure_mujoco_offscreen_rendering(mujoco_gl=_early_mujoco_gl, egl_device_id=_early_egl_device_id)

# Import compatibility layer first to patch robosuite
from utils import compatibility  # noqa: F401
from utils.robocasa_dc import ROBOCASA_TASKS, default_split_path, missing_split_message

# Required for robocasa environments
import robocasa  # noqa: F401
import robosuite  # noqa: F401


# Simple ZMQ client implementation (no GR00T dependency)
class SimpleZMQClient:
    """Simple ZMQ client for communicating with GR00T inference server."""
    
    def __init__(self, host: str, port: int, api_token: Optional[str] = None):
        try:
            import zmq
        except ImportError:
            raise ImportError("ZMQ client requires pyzmq. Install with: pip install pyzmq")
        
        self.host = host
        self.port = port
        self.api_token = api_token
        
        # Create ZMQ context and socket
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://{host}:{port}")
        
        print(f"Connected to ZMQ server at {host}:{port}")

    @staticmethod
    def _encode_custom_classes(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            import io
            output = io.BytesIO()
            np.save(output, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": output.getvalue()}
        return obj

    @staticmethod
    def _decode_custom_classes(obj: Dict[str, Any]) -> Any:
        if "__ndarray_class__" in obj:
            import io
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    def _to_bytes(self, data: Dict[str, Any]) -> bytes:
        try:
            import msgpack
        except ImportError:
            raise ImportError("ZMQ client requires msgpack. Install with: pip install msgpack")
        return msgpack.packb(data, default=self._encode_custom_classes)

    def _from_bytes(self, data: bytes) -> Dict[str, Any]:
        try:
            import msgpack
        except ImportError:
            raise ImportError("ZMQ client requires msgpack. Install with: pip install msgpack")
        return msgpack.unpackb(data, object_hook=self._decode_custom_classes)
    
    def _send_request(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Send a request with an explicit endpoint and return the server response."""
        request: Dict[str, Any] = {
            "endpoint": endpoint,
            "data": data,
        }
        if self.api_token:
            request["api_token"] = self.api_token

        self.socket.send(self._to_bytes(request))
        response = self._from_bytes(self.socket.recv())

        if "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response

    def get_action(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Send observation and receive action from server."""
        response = self._send_request("get_action", obs)
        return response.get("action", response)

    def list_available_episodes(self, task_name: str, candidate_indices: List[int]) -> List[int]:
        """Query the server for which candidate_indices have demo videos available."""
        response = self._send_request(
            "list_available_episodes",
            {"task_name": task_name, "candidate_indices": [int(i) for i in candidate_indices]},
        )
        return [int(i) for i in response.get("available_indices", [])]

    def list_episode_status(
        self, task_name: str, candidate_indices: List[int]
    ) -> Dict[str, List[int]]:
        """Categorize candidate_indices into available / failed / missing.

        - ``available_indices``: usable for eval (file present and non-empty).
        - ``failed_indices``: file present but unusable (e.g. empty or corrupted
          feature file); eval client should record these as failures and skip them.
        - ``missing_indices``: no demo asset at all; dropped silently.

        Raises ``RuntimeError`` if the server does not implement the endpoint
        (e.g. older server versions). Callers should fall back to
        :meth:`list_available_episodes` in that case.
        """
        response = self._send_request(
            "list_episode_status",
            {"task_name": task_name, "candidate_indices": [int(i) for i in candidate_indices]},
        )
        return {
            "available_indices": [int(i) for i in response.get("available_indices", [])],
            "failed_indices": [int(i) for i in response.get("failed_indices", [])],
            "missing_indices": [int(i) for i in response.get("missing_indices", [])],
        }

    def __del__(self):
        """Cleanup ZMQ resources."""
        try:
            self.socket.close()
            self.context.term()
        except:
            pass


def _apply_camera_configs(env, cam_configs: Dict[str, Any]) -> None:
    """Apply camera configurations to the environment."""
    if not cam_configs:
        return

    if hasattr(env, "randomize_cameras"):
        env.randomize_cameras = True

    if hasattr(env, "_cam_configs"):
        env._cam_configs = cam_configs

    if hasattr(env, "mujoco_arena"):
        for cam_name, cam_cfg in cam_configs.items():
            if cam_cfg.get("parent_body", None) is not None:
                continue
            env.mujoco_arena.set_camera(
                camera_name=cam_name,
                pos=cam_cfg["pos"],
                quat=cam_cfg["quat"],
                camera_attribs=cam_cfg.get("camera_attribs", None),
            )


def _list_predefined_seed_dirs(predefined_envs_root: str, env_name: str) -> List[int]:
    """List all seed directories under {predefined_envs_root}/{env_name}/, sorted numerically.

    Used for cross-embodiment evaluation where environments are restored from
    loose files (environment.xml + ep_meta.json + initial_state.npz per seed).
    """
    base_dir = os.path.join(predefined_envs_root, env_name)
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(
            f"No predefined env directory found for env_name={env_name} in {predefined_envs_root} "
            f"(expected {base_dir})"
        )

    seeds = []
    for entry in os.listdir(base_dir):
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full):
            continue
        try:
            seeds.append(int(entry))
        except ValueError:
            continue
    seeds.sort()
    if not seeds:
        raise FileNotFoundError(
            f"No seed directories found under {base_dir}"
        )
    return seeds


def _load_predefined_episode_data(predefined_envs_root: str, env_name: str, seed: int) -> Dict[str, Any]:
    """Load episode data from loose files under {predefined_envs_root}/{env_name}/{seed}/.

    Expects environment.xml, ep_meta.json, initial_state.npz to exist in the seed directory.
    """
    seed_dir = os.path.join(predefined_envs_root, env_name, str(seed))
    xml_path = os.path.join(seed_dir, "environment.xml")
    meta_path = os.path.join(seed_dir, "ep_meta.json")
    state_path = os.path.join(seed_dir, "initial_state.npz")

    missing = []
    if not os.path.exists(xml_path):
        missing.append("environment.xml")
    if not os.path.exists(meta_path):
        missing.append("ep_meta.json")
    if not os.path.exists(state_path):
        missing.append("initial_state.npz")
    if missing:
        raise FileNotFoundError(
            f"Predefined env assets missing for {env_name} seed={seed}: {', '.join(missing)} "
            f"(dir: {seed_dir})"
        )

    with open(xml_path, "r") as f:
        model_xml = f.read()
    with open(meta_path, "r") as f:
        ep_meta = json.load(f)
    state_data = np.load(state_path)
    initial_state = state_data["states"]

    return {
        "model_xml": model_xml,
        "ep_meta": ep_meta,
        "initial_state": initial_state,
        "demo_key": f"seed_{seed}",
        "seed": seed,
    }


class PredefinedRestoredRoboCasaEvalWrapper:
    """
    Wrapper for RoboCasa environments restored from predefined loose files.

    Each reset() restores the next assigned seed from
    {predefined_envs_root}/{env_name}/{seed}/ (environment.xml, ep_meta.json,
    initial_state.npz), so every evaluation episode starts from the exact
    scene the paired GR-1 demonstration was collected in.
    """
    def __init__(
        self,
        env,
        env_name: str,
        predefined_envs_root: str,
        seed_assignments: List[int],
        num_parallel_envs: int,
        env_idx: int,
    ):
        self.env = env
        self.env_name = env_name
        self.predefined_envs_root = predefined_envs_root
        self.seed_assignments = seed_assignments  # List of integer seeds this env will process
        self.num_parallel_envs = num_parallel_envs
        self.env_idx = env_idx

        self._current_seed_pos = 0
        self._task_description = None
        self._episodes_exhausted = False

    def __getattr__(self, name):
        """Forward all other attributes to the wrapped environment."""
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        """Return the base environment without any wrappers."""
        if hasattr(self.env, 'unwrapped'):
            return self.env.unwrapped
        return self.env

    def has_more_episodes(self) -> bool:
        """Check if there are more episodes (seeds) to process."""
        return self._current_seed_pos < len(self.seed_assignments)

    def get_current_episode_info(self) -> Dict[str, Any]:
        """Get info about current episode being processed."""
        if self._current_seed_pos > 0 and self._current_seed_pos <= len(self.seed_assignments):
            seed = self.seed_assignments[self._current_seed_pos - 1]
            return {
                "episode_idx": seed,
                "demo_key": f"seed_{seed}",
            }
        return {}

    def reset(self):
        """Reset environment by restoring from the next predefined seed directory.

        Loads environment.xml, ep_meta.json, and initial_state.npz from the loose
        file layout and applies them to the env.
        """
        if not self.has_more_episodes():
            self._episodes_exhausted = True
            obs = self.env._get_observations(force_update=True)
            obs["_task_description"] = self._task_description or ""
            obs["_episodes_exhausted"] = True
            return obs

        seed = self.seed_assignments[self._current_seed_pos]
        self._current_seed_pos += 1

        # Load episode data from loose files
        episode_data = _load_predefined_episode_data(
            self.predefined_envs_root, self.env_name, seed
        )
        ep_meta = episode_data["ep_meta"]
        model_xml = episode_data["model_xml"]
        initial_state = episode_data["initial_state"]

        # Set episode metadata first (before reset)
        if hasattr(self.env, "set_attrs_from_ep_meta"):
            self.env.set_attrs_from_ep_meta(ep_meta)
        elif hasattr(self.env, "set_ep_meta"):
            self.env.set_ep_meta(ep_meta)

        # Apply camera configs from ep_meta if available
        cam_configs = ep_meta.get("cam_configs", None)
        if cam_configs is not None:
            _apply_camera_configs(self.env, cam_configs)

        # Do a normal reset first
        self.env.reset()

        # Load and apply the model XML
        xml_str = self.env.edit_model_xml(model_xml)
        self.env.reset_from_xml_string(xml_str)
        self.env.sim.reset()

        # Re-apply camera configs after XML reset
        if cam_configs is not None:
            _apply_camera_configs(self.env, cam_configs)

        # Restore initial simulator state
        if initial_state is not None:
            self.env.sim.set_state_from_flattened(initial_state)
            self.env.sim.forward()

        # Update environment state
        if hasattr(self.env, "update_sites"):
            self.env.update_sites()
        if hasattr(self.env, "update_state"):
            self.env.update_state()

        # Get fresh observations
        obs = self.env._get_observations(force_update=True)

        # Add task description and metadata
        self._task_description = ep_meta.get("lang", "")
        obs["_task_description"] = self._task_description
        obs["_demo_key"] = f"seed_{seed}"
        # Use seed as episode_idx so video_key_map can look up the corresponding
        # demo video by seed for cross-embodiment evaluation.
        obs["_episode_idx"] = seed
        obs["layout_id"] = ep_meta.get("layout_id")
        obs["style_id"] = ep_meta.get("style_id")
        obs["_episodes_exhausted"] = False

        return obs

    def step(self, action):
        # If episodes are exhausted, return dummy observation without stepping
        if self._episodes_exhausted:
            obs = self.env._get_observations(force_update=True)
            obs["_task_description"] = self._task_description or ""
            obs["_episodes_exhausted"] = True
            return obs, 0.0, True, {"success": False, "_episodes_exhausted": True}

        obs, reward, done, info = self.env.step(action)

        # Add success signal to info
        success = self.env._check_success()
        info["success"] = success

        return obs, reward, done, info


# Define the 24 tasks used in GR00T paper evaluation


def _json_default(obj: Any) -> Any:
    """JSON encoder default for numpy types."""
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _compute_held_out_breakdown(
    per_task_rates: Dict[str, float],
    held_out_tasks: Optional[List[str]],
) -> Dict[str, Any]:
    """Split per-task success rates into held-out vs. non-held-out groups."""
    if not held_out_tasks:
        return {
            "held_out_tasks": [],
            "held_out_success_rate": None,
            "no_held_out_success_rate": None,
            "per_held_out_success_rates": {},
            "per_no_held_out_success_rates": {},
        }

    held_out_set = set(held_out_tasks)
    held_out_rates = {t: float(r) for t, r in per_task_rates.items() if t in held_out_set}
    no_held_out_rates = {t: float(r) for t, r in per_task_rates.items() if t not in held_out_set}

    return {
        "held_out_tasks": list(held_out_tasks),
        "held_out_success_rate": (
            float(np.mean(list(held_out_rates.values()))) if held_out_rates else None
        ),
        "no_held_out_success_rate": (
            float(np.mean(list(no_held_out_rates.values()))) if no_held_out_rates else None
        ),
        "per_held_out_success_rates": held_out_rates,
        "per_no_held_out_success_rates": no_held_out_rates,
    }


def _shard_list(items: List[Any], num_shards: int, shard_index: int) -> List[Any]:
    """Split a list into shards and return the shard for the given index."""
    if num_shards <= 1:
        return items
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")

    total = len(items)
    base_size = total // num_shards
    remainder = total % num_shards

    if shard_index < remainder:
        start = shard_index * (base_size + 1)
        end = start + base_size + 1
    else:
        start = remainder * (base_size + 1) + (shard_index - remainder) * base_size
        end = start + base_size

    return items[start:end]


@dataclass
class RestoredEvaluationConfig:
    """Configuration for restored environment evaluation using client-server architecture with video-conditioned policies."""
    
    # Server configuration
    host: str = "localhost"
    port: int = 5555
    api_token: Optional[str] = None
    checkpoint_path: Optional[str] = None  # Policy checkpoint path (for provenance in results)

    # Evaluation scenes: {predefined_envs_root}/{env_name}/{seed}/
    predefined_envs_root: str = ""
    env_name: Optional[str] = None
    
    # Environment configuration  
    robots: str = "PandaOmron"
    controllers: str = "OSC_POSE"
    camera_names: Optional[List[str]] = None
    camera_widths: int = 128
    camera_heights: int = 128
    
    # Vectorization configuration
    num_envs: int = 4
    
    # Evaluation configuration
    n_episodes: Optional[int] = None  # None = all episodes in dataset
    max_steps_per_episode: int = 1000
    action_horizon: int = 16
    ignore_done: bool = False
    # If True, query the server at the start of each task to drop episode
    # indices whose demo videos are missing from the video dataset.
    filter_missing_videos: bool = True
    
    # Output configuration
    output_dir: str = "./evaluation_results"
    save_videos: bool = False
    video_fps: int = 20
    video_cameras: Optional[List[str]] = None
    video_resolution: Optional[Tuple[int, int]] = None
    
    # Debug configuration
    debug: bool = False

    # Observation format
    quat_xyzw_to_wxyz: bool = True

    # Multi-GPU sharding
    num_shards: int = 1
    shard_index: int = 0
    run_id: Optional[str] = None

    # Held-out task partitioning (used only for summary breakdown)
    held_out_tasks: Optional[List[str]] = None

    def __post_init__(self):
        if self.camera_names is None:
            self.camera_names = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
        
        if self.video_cameras is None:
            self.video_cameras = self.camera_names.copy()
        
        if self.save_videos:
            invalid_cameras = [cam for cam in (self.video_cameras or []) if cam not in (self.camera_names or [])]
            if invalid_cameras:
                print(f"Warning: Invalid video cameras {invalid_cameras}. Using default cameras.")
                self.video_cameras = self.camera_names.copy()


class PolicyClientWrapper:
    """Wrapper around inference client for video-conditioned policies."""
    
    def __init__(self, host: str, port: int, api_token: Optional[str], quat_xyzw_to_wxyz: bool):
        self.host = host
        self.port = port
        self.quat_xyzw_to_wxyz = quat_xyzw_to_wxyz
        self.client = SimpleZMQClient(host=host, port=port, api_token=api_token)
        
        # Video-conditioned policy tracking
        self.current_task_name: Optional[str] = None
        self.current_episode_indices: Optional[List[int]] = None
        self.current_episode_id: Optional[str] = None
        
        # Cache observation processing mappings
        self.camera_mapping = {
            "robot0_agentview_left_image": "video.ego_view",
            "robot0_agentview_right_image": "video.ego_view_right", 
            "robot0_eye_in_hand_image": "video.hand_view",
        }
        
        self.camera_mapping_alt = {
            "robot0_agentview_left": "video.ego_view",
            "robot0_agentview_right": "video.ego_view_right",
            "robot0_eye_in_hand": "video.hand_view",
        }
        
        self.state_keys = [
            "robot0_joint_pos",
            "robot0_joint_pos_cos",
            "robot0_joint_pos_sin",
            "robot0_joint_vel",
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "robot0_gripper_qvel",
            "robot0_base_pos",
            "robot0_base_quat",
            "robot0_base_to_eef_pos",
            "robot0_base_to_eef_quat"
        ]
        
        self.state_gr00t_keys = {key: f"state.{key}" for key in self.state_keys}
        self.quat_keys = {
            "robot0_eef_quat",
            "robot0_base_quat",
            "robot0_base_to_eef_quat",
        }
    
    @staticmethod
    def _quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
        """Convert quaternion(s) from xyzw (RoboCasa) to wxyz (LeRobot/MuJoCo convention)."""
        if quat.shape[-1] != 4:
            raise ValueError(f"Expected quaternion with last dim 4, got {quat.shape}")
        return np.concatenate([quat[..., 3:4], quat[..., 0:3]], axis=-1)
    
    def prepare_single_observation(self, obs: Dict[str, Any], task_description: str) -> Dict[str, Any]:
        """Convert single RoboCasa observation to GR00T format."""
        gr00t_obs = {}
        
        # Process camera observations
        for mapping in [self.camera_mapping, self.camera_mapping_alt]:
            for robocasa_key, gr00t_key in mapping.items():
                if robocasa_key in obs and gr00t_key not in gr00t_obs:
                    video_obs = obs[robocasa_key][::-1, :, :]
                    if len(video_obs.shape) == 3:
                        video_obs = video_obs[np.newaxis, ...]
                    if video_obs.dtype != np.uint8:
                        if video_obs.max() <= 1.0:
                            video_obs = (video_obs * 255).astype(np.uint8)
                        else:
                            video_obs = video_obs.astype(np.uint8)
                    gr00t_obs[gr00t_key] = video_obs
        
        # Process state observations
        for key in self.state_keys:
            if key in obs:
                state_value = np.asarray(obs[key]).copy()
                if isinstance(state_value, np.ndarray):
                    if state_value.ndim == 1:
                        state_value = state_value[np.newaxis, :]
                    if self.quat_xyzw_to_wxyz and key in self.quat_keys:
                        state_value = self._quat_xyzw_to_wxyz(state_value)
                gr00t_obs[self.state_gr00t_keys[key]] = state_value
            else:
                raise ValueError(f"Missing state key '{key}'")
        
        # Add task description
        gr00t_obs["annotation.human.action.task_description"] = [task_description]
        
        return gr00t_obs
    
    def prepare_vectorized_observations(self, obs_list: List[Dict[str, Any]], task_descriptions: List[str]) -> Dict[str, Any]:
        """Convert list of RoboCasa observations to batched GR00T format."""
        batch_size = len(obs_list)
        gr00t_obs = {}

        for obs_idx, (obs, task_desc) in enumerate(zip(obs_list, task_descriptions)):
            single_gr00t_obs = self.prepare_single_observation(obs, task_desc)
            
            for key, value in single_gr00t_obs.items():
                if key not in gr00t_obs:
                    if isinstance(value, np.ndarray):
                        batch_shape = (batch_size,) + value.shape
                        gr00t_obs[key] = np.zeros(batch_shape, dtype=value.dtype)
                    elif isinstance(value, list):
                        gr00t_obs[key] = []
                    else:
                        raise ValueError(f"Unexpected type for key: {key}")
                
                if isinstance(value, np.ndarray):
                    gr00t_obs[key][obs_idx] = value
                elif isinstance(value, list):
                    if key == "annotation.human.action.task_description":
                        gr00t_obs[key].extend(value)
                    else:
                        raise ValueError(f"Unexpected list type for key: {key}")

        return gr00t_obs
    
    def get_action(self, obs: Dict[str, Any], active_env_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """Get action from video-conditioned policy server.
        
        For video-conditioned policies, we need to send episode metadata
        so the server can load the corresponding demo videos.
        
        Args:
            obs: Batched observations in GR00T format
            active_env_indices: Indices of active environments (for selecting correct video tokens)
        """
        # For video-conditioned policies, wrap observations with episode metadata
        if self.current_task_name is not None and self.current_episode_indices is not None:
            request_data = {
                "observations": obs,
                "task_name": self.current_task_name,
                "episode_indices": self.current_episode_indices,
                "episode_id": self.current_episode_id,
                "task_descriptions": obs.get("annotation.human.action.task_description", []),
                "active_env_indices": active_env_indices,  # For selecting correct video tokens
            }
            response = self.client.get_action(request_data)
            return response.get("action", response)
        else:
            # Fallback for non-video policies (shouldn't happen)
            return self.client.get_action(obs)
    
    def set_episode_context(self, task_name: str, episode_indices: List[int], episode_id: str):
        """Set the current episode context for video loading on server side."""
        self.current_task_name = task_name
        self.current_episode_indices = episode_indices
        self.current_episode_id = episode_id

    def list_available_episodes(self, task_name: str, candidate_indices: List[int]) -> List[int]:
        """Ask the server which candidate episode indices have demo videos available."""
        return self.client.list_available_episodes(task_name, candidate_indices)

    def list_episode_status(
        self, task_name: str, candidate_indices: List[int]
    ) -> Dict[str, List[int]]:
        """Categorize candidate episodes into available / failed / missing.

        Falls back to :meth:`list_available_episodes` if the server does not
        implement the new endpoint, in which case every candidate that is not
        ``available`` is reported as ``missing`` (zero failures).
        """
        candidates = [int(i) for i in candidate_indices]
        try:
            return self.client.list_episode_status(task_name, candidates)
        except Exception as e:
            print(
                f"  list_episode_status unsupported by server ({e}); "
                f"falling back to list_available_episodes."
            )
        available = self.list_available_episodes(task_name, candidates)
        available_set = set(available)
        missing = [i for i in candidates if i not in available_set]
        return {
            "available_indices": list(available),
            "failed_indices": [],
            "missing_indices": missing,
        }


class RestoredRoboCasaVideoEvaluator:
    """Evaluator for video-conditioned policies (SeeTraceAct) using restored environments from dataset with client-server architecture."""
    
    def __init__(self, config: RestoredEvaluationConfig):
        self.config = config
        self.evaluation_timestamp: str = time.strftime("%Y%m%d_%H%M%S")
        self.results: Dict[str, Any] = {
            "config": config.__dict__,
            "tasks": {}
        }
        self._current_batched_action_latencies_ms: List[float] = []
        
        # Task descriptions for each environment
        self.env_task_descriptions = [""] * config.num_envs
        
        # Create policy client wrapper
        self.policy = PolicyClientWrapper(
            host=config.host,
            port=config.port,
            api_token=config.api_token,
            quat_xyzw_to_wxyz=config.quat_xyzw_to_wxyz
        )
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
    
    @staticmethod
    def _ensure_rgb_uint8(arr: np.ndarray) -> np.ndarray:
        """Ensure image is HxWx3 uint8."""
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
        return arr

    def _extract_camera_frame_from_obs(self, obs: Dict[str, Any], camera_name: str) -> Optional[np.ndarray]:
        """Extract a camera RGB frame from an env observation dict."""
        candidate_keys = [f"{camera_name}_image", camera_name]
        frame = None
        for k in candidate_keys:
            if k in obs:
                frame = obs[k]
                break
        if frame is None:
            return None

        arr = np.array(frame)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        arr = self._ensure_rgb_uint8(arr)
        arr = arr[::-1]
        return np.ascontiguousarray(arr)

    def _maybe_resize_for_video(self, frame: np.ndarray) -> np.ndarray:
        """Optionally resize a frame for video output."""
        if self.config.video_resolution is None:
            return frame
        try:
            from PIL import Image
            width, height = self.config.video_resolution
            img = Image.fromarray(frame)
            img = img.resize((int(width), int(height)), resample=Image.BILINEAR)
            out = np.array(img)
            return np.ascontiguousarray(self._ensure_rgb_uint8(out))
        except Exception:
            return frame
    
    def create_vectorized_env(
        self,
        env_name: str,
        seed_assignments: List[List[int]],
    ) -> Any:
        """Create a vectorized environment with evaluation seeds distributed across envs.

        Envs are created via ``create_eval_env`` and restored from
        ``{predefined_envs_root}/{env_name}/{seed}/`` on every reset.

        Args:
            env_name: Environment name
            seed_assignments: List of per-env seed lists
        """
        from robocasa.utils.eval_utils import create_eval_env

        env_fns = []
        num_envs = len(seed_assignments)
        predefined_envs_root = self.config.predefined_envs_root

        for env_idx, seed_indices in enumerate(seed_assignments):
            def make_env(e_idx=env_idx, seeds=seed_indices, predefined_root=predefined_envs_root):
                env = create_eval_env(
                    env_name=env_name,
                    robots=self.config.robots,
                    controllers=self.config.controllers,
                    camera_names=self.config.camera_names,
                    camera_widths=self.config.camera_widths,
                    camera_heights=self.config.camera_heights,
                    seed=seeds[0] if seeds else 0,
                )

                return PredefinedRestoredRoboCasaEvalWrapper(
                    env,
                    env_name=env_name,
                    predefined_envs_root=predefined_root,
                    seed_assignments=seeds,
                    num_parallel_envs=num_envs,
                    env_idx=e_idx,
                )
            env_fns.append(make_env)

        vec_env = SubprocVectorEnv(env_fns)
        return vec_env
    
    def get_vectorized_action_chunks(self, obs_list: List[Dict[str, Any]], active_env_indices: Optional[List[int]] = None) -> List[np.ndarray]:
        """Get action chunks from video-conditioned policy server for vectorized observations.
        
        Args:
            obs_list: List of observations from active environments
            active_env_indices: Indices of active environments (for selecting correct video tokens)
        """
        gr00t_obs = self.policy.prepare_vectorized_observations(obs_list, self.env_task_descriptions)

        start_time = time.perf_counter()
        action_dict = self.policy.get_action(gr00t_obs, active_env_indices=active_env_indices)
        end_time = time.perf_counter()
        
        if self.config.debug:
            self._current_batched_action_latencies_ms.append((end_time - start_time) * 1000.0)

        # Note: Binary action conversion ({0,1} -> {-1,1}) is done server-side
        # The server returns unnormalized actions ready for the robot

        action_chunks = self.extract_vectorized_action_chunks(action_dict)
        
        return action_chunks
    
    def extract_vectorized_action_chunks(self, action_dict: Dict[str, Any]) -> List[np.ndarray]:
        """Extract and concatenate action components from batched policy output."""
        action_keys = [
            "action.right_arm_position",
            "action.right_arm_rotation", 
            "action.right_gripper",
            "action.mobile_base_movement",
            "action.torso_control",
            "action.base_mode_switch"
        ]
        
        batched_components = []
        for key in action_keys:
            if key in action_dict:
                component = action_dict[key]
                if isinstance(component, np.ndarray):
                    if component.ndim == 2:
                        if component.shape[1] == self.config.action_horizon:
                            component = component[:, :, np.newaxis]
                        else:
                            batch_size = component.shape[0]
                            if component.shape[1] < self.config.action_horizon:
                                padded = np.zeros((batch_size, self.config.action_horizon))
                                padded[:, :component.shape[1]] = component
                                component = padded[:, :, np.newaxis]
                            else:
                                component = component[:, :self.config.action_horizon]
                                component = component[:, :, np.newaxis]
                    elif component.ndim == 3:
                        if component.shape[1] != self.config.action_horizon:
                            if component.shape[1] < self.config.action_horizon:
                                batch_size, _, action_dim = component.shape
                                padded = np.zeros((batch_size, self.config.action_horizon, action_dim))
                                padded[:, :component.shape[1], :] = component
                                component = padded
                            else:
                                component = component[:, :self.config.action_horizon, :]
                batched_components.append(component)
            else:
                raise ValueError(f"Missing action key '{key}'")
        
        batched_action_chunks = np.concatenate(batched_components, axis=-1)
        
        if batched_action_chunks.shape[1] != self.config.action_horizon:
            batch_size, _, action_dim = batched_action_chunks.shape
            if batched_action_chunks.shape[1] < self.config.action_horizon:
                padding = np.zeros((batch_size, self.config.action_horizon - batched_action_chunks.shape[1], action_dim))
                batched_action_chunks = np.concatenate([batched_action_chunks, padding], axis=1)
            else:
                batched_action_chunks = batched_action_chunks[:, :self.config.action_horizon, :]
        
        return list(batched_action_chunks)
    
    def run_restored_episodes(self, env_name: str) -> List[Dict[str, Any]]:
        """Run evaluation on the predefined seeds of ``env_name``."""
        all_episode_identifiers = _list_predefined_seed_dirs(
            self.config.predefined_envs_root, env_name
        )
        total_episodes = len(all_episode_identifiers)
        source_desc = (
            f"Predefined envs: {self.config.predefined_envs_root}/{env_name} "
            f"({total_episodes} seeds)"
        )

        def _demo_key_for(idx: int) -> str:
            return f"seed_{idx}"

        # Ask the server which episode indices have demo assets, then drop the
        # ones that are missing. Episodes whose demo asset is present but is
        # unusable (e.g. an empty feature file) are not evaluable, but
        # we still want them to count toward the success rate as failures, so
        # we record them here and skip the rollout.
        failed_episodes: List[Dict[str, Any]] = []
        if self.config.filter_missing_videos:
            try:
                status = self.policy.list_episode_status(env_name, all_episode_identifiers)
                available = status["available_indices"]
                failed_indices = status["failed_indices"]
                missing_indices = status["missing_indices"]
                available_set = set(available)
                if missing_indices:
                    print(
                        f"  Filtered out {len(missing_indices)}/{total_episodes} episodes "
                        f"without demo assets: {missing_indices}"
                    )
                if failed_indices:
                    print(
                        f"  Marking {len(failed_indices)}/{total_episodes} episodes as "
                        f"failures due to unusable demo assets: "
                        f"{failed_indices}"
                    )
                    for idx in failed_indices:
                        failed_episodes.append({
                            "episode_idx": int(idx),
                            "demo_key": _demo_key_for(int(idx)),
                            "env_name": env_name,
                            "success": False,
                            "episode_length": 0,
                            "env_idx": -1,
                            "failure_reason": "unusable_demo_asset",
                        })
                all_episode_identifiers = [i for i in all_episode_identifiers if i in available_set]
                total_episodes = len(all_episode_identifiers)
            except Exception as e:
                print(f"  Warning: could not query server for available episodes ({e}); "
                      f"proceeding without filtering.")

        if total_episodes == 0:
            print(f"  No evaluable episodes for task {env_name}; skipping.")
            return failed_episodes

        if self.config.n_episodes is not None:
            num_episodes = min(self.config.n_episodes, total_episodes)
        else:
            num_episodes = total_episodes

        print(f"\nEvaluating {num_episodes} episodes (out of {total_episodes}) for task: {env_name}")
        print(source_desc)

        all_episode_data = []

        # Distribute episodes across parallel environments
        episode_identifiers = all_episode_identifiers[:num_episodes]
        num_envs = min(self.config.num_envs, num_episodes)

        # Assign episodes to envs in round-robin fashion
        episode_assignments: List[List[int]] = [[] for _ in range(num_envs)]
        for i, ep_id in enumerate(episode_identifiers):
            episode_assignments[i % num_envs].append(ep_id)

        pbar = tqdm(total=num_episodes, desc=f"Episodes for {env_name}", 
                    file=sys.stdout, mininterval=0.5, dynamic_ncols=True)

        # Create vectorized environment
        vec_env = self.create_vectorized_env(env_name, episode_assignments)

        try:
            # Track which envs are still active
            self.env_task_descriptions = [""] * num_envs
            env_episode_data: List[Optional[Dict[str, Any]]] = [None] * num_envs
            env_episode_counters = [0] * num_envs
            env_done_flags = [False] * num_envs
            env_exhausted_flags = [False] * num_envs

            # Initial reset
            obs_list = vec_env.reset()
            
            # Set episode context for video-conditioned policy server
            # Extract episode indices from the initial observations
            current_episode_indices = []
            for env_idx in range(num_envs):
                obs = obs_list[env_idx]
                # Only include episode index if env is not exhausted
                if not obs.get("_episodes_exhausted", False):
                    ep_idx = obs.get("_episode_idx", env_idx)
                    current_episode_indices.append(ep_idx)
                else:
                    # Use a placeholder for exhausted envs (will be filtered out)
                    current_episode_indices.append(-1)
            
            # Generate unique episode ID for this batch
            import uuid
            episode_id = str(uuid.uuid4())
            
            # Set context on policy client
            # Filter out placeholder indices for display
            valid_indices = [idx for idx in current_episode_indices if idx >= 0]
            self.policy.set_episode_context(env_name, current_episode_indices, episode_id)
            print(f"  Set episode context: task={env_name}, indices={valid_indices}, id={episode_id[:8]}...")

            # Initialize video writers if needed
            video_writers: List[Dict[str, Optional[Any]]] = []
            video_paths: List[Dict[str, Path]] = []
            if self.config.save_videos:
                video_dir = Path(self.config.output_dir) / "videos" / self.evaluation_timestamp / env_name
                video_dir.mkdir(parents=True, exist_ok=True)

            # Process initial observations
            for env_idx in range(num_envs):
                obs = obs_list[env_idx]
                
                # Check if this env has exhausted its episodes
                if obs.get("_episodes_exhausted", False):
                    env_exhausted_flags[env_idx] = True
                    env_done_flags[env_idx] = True
                    continue
                
                if "_task_description" in obs:
                    self.env_task_descriptions[env_idx] = obs["_task_description"]
                
                demo_key = obs.get("_demo_key", f"unknown_{env_idx}")
                episode_idx = obs.get("_episode_idx", env_idx)
                
                env_episode_data[env_idx] = {
                    "episode_idx": episode_idx,
                    "demo_key": demo_key,
                    "env_name": env_name,
                    "success": False,
                    "episode_length": 0,
                    "env_idx": env_idx,
                }
                
                # Setup video writer for this episode
                if self.config.save_videos:
                    per_env_writers: Dict[str, Optional[Any]] = {}
                    per_env_paths: Dict[str, Path] = {}
                    
                    for cam in (self.config.video_cameras or []):
                        video_path = video_dir / f"{demo_key}_{cam}.mp4"
                        per_env_paths[cam] = video_path
                        try:
                            per_env_writers[cam] = imageio.get_writer(str(video_path), fps=self.config.video_fps)
                        except Exception as e:
                            print(f"Warning: Failed to init video writer for {demo_key} {cam}: {e}")
                            per_env_writers[cam] = None
                    
                    video_writers.append(per_env_writers)
                    video_paths.append(per_env_paths)
                    
                    # Capture initial frame
                    for cam in (self.config.video_cameras or []):
                        w = video_writers[env_idx].get(cam)
                        if w is None:
                            continue
                        try:
                            frame = self._extract_camera_frame_from_obs(obs, cam)
                            if frame is not None:
                                frame = self._maybe_resize_for_video(frame)
                                w.append_data(frame)
                        except Exception as e:
                            print(f"Warning: Failed to capture initial frame: {e}")
                
                env_episode_counters[env_idx] = 0
                env_done_flags[env_idx] = False

            try:
                # Main evaluation loop
                while not all(env_exhausted_flags):
                    # Execute actions for one action horizon
                    for action_step in range(self.config.action_horizon):
                        if action_step == 0:
                            # Only get actions for active envs
                            active_obs = [obs_list[i] for i in range(num_envs) if not env_done_flags[i]]
                            if not active_obs:
                                break
                            
                            # Get action chunks (only for active envs)
                            active_indices = [i for i in range(num_envs) if not env_done_flags[i]]
                            
                            # Temporarily set task descriptions for active envs only
                            temp_descriptions = self.env_task_descriptions
                            self.env_task_descriptions = [temp_descriptions[i] for i in active_indices]
                            
                            # Pass active_indices so server can select correct video tokens
                            action_chunks = self.get_vectorized_action_chunks(active_obs, active_env_indices=active_indices)
                            
                            # Restore full task descriptions
                            self.env_task_descriptions = temp_descriptions
                            
                            # Map action chunks back to full env list
                            full_action_chunks = [None] * num_envs
                            for chunk_idx, env_idx in enumerate(active_indices):
                                full_action_chunks[env_idx] = action_chunks[chunk_idx]

                        # Prepare actions (use zero for done envs)
                        actions = []
                        for env_idx in range(num_envs):
                            if env_done_flags[env_idx] or full_action_chunks[env_idx] is None:
                                actions.append(np.zeros(full_action_chunks[active_indices[0]].shape[-1]))
                            else:
                                actions.append(full_action_chunks[env_idx][action_step])

                        # Step all environments
                        obs_list, rewards, dones, infos = vec_env.step(actions)

                        # Capture frames
                        if self.config.save_videos:
                            for env_idx in range(num_envs):
                                if env_done_flags[env_idx]:
                                    continue
                                if env_idx >= len(video_writers):
                                    continue
                                obs_t = obs_list[env_idx]
                                for cam in (self.config.video_cameras or []):
                                    w = video_writers[env_idx].get(cam)
                                    if w is None:
                                        continue
                                    try:
                                        frame = self._extract_camera_frame_from_obs(obs_t, cam)
                                        if frame is not None:
                                            frame = self._maybe_resize_for_video(frame)
                                            w.append_data(frame)
                                    except Exception:
                                        pass

                        # Update episode tracking
                        for env_idx in range(num_envs):
                            if env_done_flags[env_idx]:
                                continue

                            env_episode_counters[env_idx] += 1
                            episode_data = env_episode_data[env_idx]
                            if episode_data is None:
                                continue

                            success = infos[env_idx].get("success", False)
                            if success:
                                episode_data["success"] = True

                            is_done = (
                                dones[env_idx] or
                                success or
                                env_episode_counters[env_idx] >= self.config.max_steps_per_episode
                            )

                            if is_done:
                                episode_data["episode_length"] = env_episode_counters[env_idx]
                                all_episode_data.append(episode_data.copy())
                                pbar.update(1)

                                # Close video writer for this episode
                                if self.config.save_videos and env_idx < len(video_writers):
                                    for cam in (self.config.video_cameras or []):
                                        w = video_writers[env_idx].get(cam)
                                        if w is not None:
                                            try:
                                                w.close()
                                            except Exception:
                                                pass
                                            video_writers[env_idx][cam] = None

                                env_done_flags[env_idx] = True
                                env_episode_data[env_idx] = None

                        if all(env_done_flags):
                            break

                    # Check if we need to reset some envs for next episodes
                    if all(env_done_flags) and not all(env_exhausted_flags):
                        # Reset envs that have more episodes
                        print(f"  Resetting envs (exhausted flags: {env_exhausted_flags})", flush=True)
                        obs_list = vec_env.reset()
                        
                        # Update episode context for video-conditioned policy server
                        new_episode_indices = []
                        for env_idx in range(num_envs):
                            obs = obs_list[env_idx]
                            # Only include episode index if env is not exhausted
                            if not obs.get("_episodes_exhausted", False):
                                ep_idx = obs.get("_episode_idx", env_idx)
                                new_episode_indices.append(ep_idx)
                            else:
                                # Use placeholder for exhausted envs
                                new_episode_indices.append(-1)
                        
                        # Generate new episode ID and update context
                        import uuid
                        new_episode_id = str(uuid.uuid4())
                        # Filter out placeholder indices for display
                        valid_new_indices = [idx for idx in new_episode_indices if idx >= 0]
                        self.policy.set_episode_context(env_name, new_episode_indices, new_episode_id)
                        print(f"  Updated episode context: indices={valid_new_indices}, id={new_episode_id[:8]}...")
                        
                        for env_idx in range(num_envs):
                            obs = obs_list[env_idx]
                            
                            if obs.get("_episodes_exhausted", False):
                                env_exhausted_flags[env_idx] = True
                                env_done_flags[env_idx] = True
                                continue
                            
                            if "_task_description" in obs:
                                self.env_task_descriptions[env_idx] = obs["_task_description"]
                            
                            demo_key = obs.get("_demo_key", f"unknown_{env_idx}")
                            episode_idx = obs.get("_episode_idx", env_idx)
                            
                            env_episode_data[env_idx] = {
                                "episode_idx": episode_idx,
                                "demo_key": demo_key,
                                "env_name": env_name,
                                "success": False,
                                "episode_length": 0,
                                "env_idx": env_idx,
                            }
                            
                            # Setup new video writer
                            if self.config.save_videos:
                                per_env_writers: Dict[str, Optional[Any]] = {}
                                per_env_paths: Dict[str, Path] = {}
                                
                                for cam in (self.config.video_cameras or []):
                                    video_path = video_dir / f"{demo_key}_{cam}.mp4"
                                    per_env_paths[cam] = video_path
                                    try:
                                        per_env_writers[cam] = imageio.get_writer(str(video_path), fps=self.config.video_fps)
                                    except Exception:
                                        per_env_writers[cam] = None
                                
                                if env_idx < len(video_writers):
                                    video_writers[env_idx] = per_env_writers
                                    video_paths[env_idx] = per_env_paths
                                else:
                                    video_writers.append(per_env_writers)
                                    video_paths.append(per_env_paths)
                                
                                # Capture initial frame
                                for cam in (self.config.video_cameras or []):
                                    w = video_writers[env_idx].get(cam)
                                    if w is None:
                                        continue
                                    try:
                                        frame = self._extract_camera_frame_from_obs(obs, cam)
                                        if frame is not None:
                                            frame = self._maybe_resize_for_video(frame)
                                            w.append_data(frame)
                                    except Exception:
                                        pass
                            
                            env_episode_counters[env_idx] = 0
                            env_done_flags[env_idx] = False

            finally:
                # Close any remaining video writers
                if self.config.save_videos:
                    for env_idx in range(len(video_writers)):
                        for cam in (self.config.video_cameras or []):
                            w = video_writers[env_idx].get(cam)
                            if w is not None:
                                try:
                                    w.close()
                                except Exception:
                                    pass

        finally:
            try:
                vec_env.close()
            except Exception:
                pass
            pbar.close()

        # Append episodes that were pre-marked as failures (unusable demo
        # assets) so they count toward the task success rate.
        evaluated = all_episode_data[:num_episodes]
        return evaluated + failed_episodes
    
    def evaluate_task(self, env_name: str) -> Dict[str, Any]:
        """Evaluate a single task on the scenes under
        ``{predefined_envs_root}/{env_name}/{seed}/``."""
        source_ref = {
            "predefined_envs_root": self.config.predefined_envs_root,
            "predefined_envs_dir": os.path.join(self.config.predefined_envs_root, env_name),
        }

        self._current_batched_action_latencies_ms = []
        episode_data_list = self.run_restored_episodes(env_name)

        # Compute statistics
        successes = [ep["success"] for ep in episode_data_list]
        episode_lengths = [ep["episode_length"] for ep in episode_data_list]

        task_results = {
            "episodes": episode_data_list,
            "success_rate": np.mean(successes) if successes else 0.0,
            "avg_episode_length": np.mean(episode_lengths) if episode_lengths else 0.0,
            "num_episodes": len(episode_data_list),
            **source_ref,
        }
        
        print(f"Task {env_name}: Success rate = {task_results['success_rate']:.2%}, "
              f"Avg episode length = {task_results['avg_episode_length']:.1f}, "
              f"Episodes = {task_results['num_episodes']}")
        
        if self.config.debug and len(self._current_batched_action_latencies_ms) > 0:
            lat = np.array(self._current_batched_action_latencies_ms, dtype=float)
            print(
                f"Batched action latency for {env_name} (ms): "
                f"count={lat.size}, mean={lat.mean():.1f}, std={lat.std():.1f}"
            )
        
        return task_results
    
    def evaluate(self) -> Dict[str, Any]:
        """Run the full evaluation."""
        print("Starting Video-Conditioned Policy Evaluation (Restored Environments)")
        print(f"Using {self.config.num_envs} parallel environments")
        print(f"Server: ZMQ at {self.config.host}:{self.config.port}")
        print(f"Predefined envs root: {self.config.predefined_envs_root}")
        print(f"Action horizon: {self.config.action_horizon}")
        if self.config.n_episodes:
            print(f"Episodes per task: {self.config.n_episodes} (truncated)")
        else:
            print(f"Episodes per task: all episodes in dataset")

        # Determine tasks to evaluate
        if self.config.env_name is not None:
            tasks_to_eval = [self.config.env_name]
        else:
            # Restrict to tasks that actually have predefined envs on disk,
            # preserving the canonical ROBOCASA_TASKS ordering.
            available = set(os.listdir(self.config.predefined_envs_root))
            tasks_to_eval = [t for t in ROBOCASA_TASKS if t in available]

        # Apply sharding
        all_tasks = tasks_to_eval
        tasks_to_eval = _shard_list(tasks_to_eval, self.config.num_shards, self.config.shard_index)

        if self.config.num_shards > 1:
            print("=" * 60)
            print(f"Shard {self.config.shard_index + 1}/{self.config.num_shards}")
            print(f"Total tasks: {len(all_tasks)}, Tasks for this shard: {len(tasks_to_eval)}")
            print("=" * 60)

        if not tasks_to_eval:
            print(f"No tasks assigned to shard {self.config.shard_index}. Exiting.")
            return self.results

        print(f"\nEvaluating {len(tasks_to_eval)} tasks: {tasks_to_eval}")
        
        all_success_rates = []
        start_time = time.time()
        
        for task_name in tasks_to_eval:
            try:
                task_start_time = time.time()
                task_results = self.evaluate_task(task_name)
                task_end_time = time.time()
                
                self.results["tasks"][task_name] = task_results
                all_success_rates.append(task_results["success_rate"])
                
                print(f"Task {task_name} completed in {task_end_time - task_start_time:.1f}s")
            except FileNotFoundError as e:
                print(f"Skipping task {task_name}: {e}")
                continue
    
        total_time = time.time() - start_time
        
        total_episodes = sum(
            self.results["tasks"][t]["num_episodes"] 
            for t in self.results["tasks"]
        )
        
        per_task_rates = {
            task: self.results["tasks"][task]["success_rate"]
            for task in self.results["tasks"]
        }
        held_out_breakdown = _compute_held_out_breakdown(
            per_task_rates, self.config.held_out_tasks
        )

        self.results["summary"] = {
            "num_tasks": len(self.results["tasks"]),
            "total_episodes": total_episodes,
            "num_parallel_envs": self.config.num_envs,
            "total_evaluation_time": total_time,
            "episodes_per_second": total_episodes / total_time if total_time > 0 else 0.0,
            "overall_success_rate": np.mean(all_success_rates) if all_success_rates else 0.0,
            "success_rate_std": np.std(all_success_rates) if len(all_success_rates) > 1 else 0.0,
            "per_task_success_rates": per_task_rates,
            **held_out_breakdown,
            "num_shards": self.config.num_shards,
            "shard_index": self.config.shard_index,
        }
        
        self._save_results()
        
        return self.results
    
    def _save_results(self) -> None:
        """Save evaluation results."""
        os.makedirs(self.config.output_dir, exist_ok=True)

        if self.config.num_shards > 1 and self.config.run_id:
            results_file = os.path.join(
                self.config.output_dir, f"results_{self.config.run_id}.json"
            )
            self._save_results_merged(results_file)
        else:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            if self.config.num_shards > 1:
                results_file = os.path.join(
                    self.config.output_dir, f"results_{timestamp}_shard{self.config.shard_index:02d}.json"
                )
            else:
                results_file = os.path.join(self.config.output_dir, f"results_{timestamp}.json")
            with open(results_file, "w") as f:
                json.dump(self.results, f, indent=2, default=_json_default)
            print(f"\nResults saved to: {results_file}")

        self._print_summary()

    def _save_results_merged(self, results_file: str) -> None:
        """Save shard results and merge all shard files."""
        base_dir = os.path.dirname(results_file)
        base_name = os.path.splitext(os.path.basename(results_file))[0]
        shard_file = os.path.join(base_dir, f"{base_name}_shard{self.config.shard_index:02d}.json")

        with open(shard_file, "w") as f:
            json.dump(self.results, f, indent=2, default=_json_default)
        print(f"\nShard results saved to: {shard_file}")

        pattern = os.path.join(base_dir, f"{base_name}_shard*.json")
        shard_files = sorted(glob.glob(pattern))
        if not shard_files:
            return

        all_tasks: Dict[str, Any] = {}
        total_eval_time = 0.0
        for path in shard_files:
            try:
                with open(path) as f:
                    data = json.load(f)
                all_tasks.update(data.get("tasks", {}))
                total_eval_time += data.get("summary", {}).get("total_evaluation_time", 0)
            except (json.JSONDecodeError, OSError) as e:
                print(f"Warning: Could not read shard file {path}: {e}")

        all_rates = [t["success_rate"] for t in all_tasks.values()]
        total_episodes = sum(t["num_episodes"] for t in all_tasks.values())

        per_task_rates = {
            task: float(r["success_rate"])
            for task, r in all_tasks.items()
        }
        held_out_breakdown = _compute_held_out_breakdown(
            per_task_rates, self.config.held_out_tasks
        )

        merged = {
            "config": self.results.get("config", {}),
            "tasks": all_tasks,
            "summary": {
                "num_tasks": len(all_tasks),
                "total_episodes": total_episodes,
                "num_parallel_envs": self.config.num_envs,
                "total_evaluation_time": total_eval_time,
                "episodes_per_second": total_episodes / total_eval_time if total_eval_time > 0 else 0.0,
                "overall_success_rate": float(np.mean(all_rates)) if all_rates else 0.0,
                "success_rate_std": float(np.std(all_rates)) if len(all_rates) > 1 else 0.0,
                "per_task_success_rates": per_task_rates,
                **held_out_breakdown,
                "num_shards": self.config.num_shards,
                "shard_index": self.config.shard_index,
            },
        }

        with open(results_file, "w") as f:
            json.dump(merged, f, indent=2, default=_json_default)
        print(f"Results merged to: {results_file}")

        if len(shard_files) == self.config.num_shards:
            for path in shard_files:
                try:
                    os.remove(path)
                except OSError:
                    pass
            print(f"Removed {len(shard_files)} temporary shard files.")

    def _print_summary(self) -> None:
        """Print evaluation summary."""
        summary = self.results["summary"]
        print("\n" + "="*60)
        print("VIDEO-CONDITIONED POLICY EVALUATION SUMMARY")
        print("="*60)
        print(f"Server: {self.config.host}:{self.config.port}")
        print(f"Predefined envs root: {self.config.predefined_envs_root}")
        print(f"Number of tasks: {summary['num_tasks']}")
        print(f"Total episodes: {summary['total_episodes']}")
        print(f"Parallel environments: {summary['num_parallel_envs']}")
        print(f"Total evaluation time: {summary['total_evaluation_time']:.1f}s")
        print(f"Episodes per second: {summary['episodes_per_second']:.2f}")
        print(f"Overall success rate: {summary['overall_success_rate']:.2%} +/- {summary['success_rate_std']:.2%}")
        if summary.get("held_out_tasks"):
            held = summary.get("held_out_success_rate")
            non_held = summary.get("no_held_out_success_rate")
            held_str = f"{held:.2%}" if held is not None else "N/A"
            non_held_str = f"{non_held:.2%}" if non_held is not None else "N/A"
            print(f"Held-out success rate:    {held_str}  (tasks: {summary['held_out_tasks']})")
            print(f"No-held-out success rate: {non_held_str}")
        print("")
        print("Per-task success rates:")
        for task, success_rate in summary['per_task_success_rates'].items():
            print(f"  {task}: {success_rate:.2%}")
        print("="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Video-Conditioned Policy RoboCasa Evaluation Client - Restored from Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Server connection arguments
    parser.add_argument("--host", type=str, default="localhost",
                       help="Host address of the video-conditioned policy inference server")
    parser.add_argument("--port", type=int, default=5555,
                       help="Port number of the GR00T inference server")
    parser.add_argument("--checkpoint-path", type=str, default=None,
                       help="Policy checkpoint path (stored in results JSON for provenance)")
    parser.add_argument("--api-token", type=str, default=None,
                       help="API token for authentication (optional)")

    # Dataset arguments
    parser.add_argument("--predefined-envs-root", type=str, default=None,
                       help="Root directory of the evaluation scenes "
                            "({root}/{env_name}/{seed}/{environment.xml, ep_meta.json, initial_state.npz}). "
                            f"Default: {default_split_path('eval_envs')}")
    parser.add_argument("--env-name", type=str, default=None,
                       help="Specific environment to evaluate (if None, evaluates all 24 tasks)")
    
    # Environment arguments
    parser.add_argument("--robots", type=str, default="PandaOmron",
                       help="Robot type to use")
    parser.add_argument("--controllers", type=str, default="OSC_POSE",
                       help="Controller type to use")
    
    # Vectorization arguments
    parser.add_argument("--num-envs", type=int, default=5,
                       help="Number of parallel environments")
    
    # Evaluation arguments
    parser.add_argument("--n-episodes", type=int, default=None,
                       help="Number of episodes per task (None = all episodes in dataset)")
    parser.add_argument("--max-steps-per-episode", type=int, default=1000,
                       help="Maximum steps per episode")
    parser.add_argument("--action-horizon", type=int, default=16,
                       help="Number of actions to execute per inference")
    parser.add_argument("--ignore-done", action="store_true",
                        help="Ignore done signal and terminate when max steps are reached")
    parser.add_argument("--no-filter-missing-videos", action="store_false",
                        dest="filter_missing_videos", default=True,
                        help="Disable pre-filtering of episodes whose demo videos are missing "
                             "from the server's video dataset. When enabled (default), the client "
                             "queries the server before each task and skips episodes without videos "
                             "instead of crashing mid-rollout.")
    
    # Output arguments
    parser.add_argument("--output-dir", type=str, default="./evaluation_results",
                       help="Directory to save evaluation results")
    parser.add_argument("--save-videos", action="store_true",
                       help="Save videos")
    parser.add_argument("--video-fps", type=int, default=20,
                       help="FPS for saved videos")
    parser.add_argument("--video-cameras", type=str, nargs="+", default=None,
                       help="Cameras to use for video recording")
    parser.add_argument("--video-resolution", type=int, nargs=2, default=None,
                       help="Optional video resolution (width height)")
    parser.add_argument("--mujoco-gl", type=str, default=None, choices=["egl", "osmesa", "glfw"],
                       help="MuJoCo rendering backend")
    parser.add_argument("--egl-device-id", type=int, default=None,
                       help="GPU device id for EGL off-screen rendering")
    
    # Debug arguments
    parser.add_argument("--debug", action="store_true",
                       help="Debug mode")
    parser.add_argument("--no-quat-xyzw-to-wxyz", action="store_false", dest="quat_xyzw_to_wxyz", default=True,
                        help="Disable quaternion xyzw->wxyz conversion")

    # Multi-GPU sharding
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="Index of this shard (0-based)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Run ID for shared output")

    # Held-out task partitioning
    parser.add_argument("--held-out-tasks", type=str, nargs="+", default=None,
                        help="Task names treated as held-out for the summary breakdown. "
                             "When set, the saved JSON additionally reports "
                             "held_out_success_rate / no_held_out_success_rate.")

    args = parser.parse_args()

    if args.predefined_envs_root is None:
        args.predefined_envs_root = default_split_path("eval_envs")
        if not os.path.isdir(args.predefined_envs_root):
            raise FileNotFoundError(missing_split_message("eval_envs"))
    elif not os.path.isdir(args.predefined_envs_root):
        raise FileNotFoundError(f"Evaluation scenes not found: {args.predefined_envs_root}")

    # Create configuration
    config = RestoredEvaluationConfig(
        host=args.host,
        port=args.port,
        api_token=args.api_token,
        checkpoint_path=args.checkpoint_path,
        predefined_envs_root=args.predefined_envs_root,
        env_name=args.env_name,
        robots=args.robots,
        controllers=args.controllers,
        num_envs=args.num_envs,
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.max_steps_per_episode,
        action_horizon=args.action_horizon,
        ignore_done=args.ignore_done,
        filter_missing_videos=args.filter_missing_videos,
        output_dir=args.output_dir,
        save_videos=args.save_videos,
        video_fps=args.video_fps,
        video_cameras=args.video_cameras,
        video_resolution=tuple(args.video_resolution) if args.video_resolution is not None else None,
        debug=args.debug,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        run_id=args.run_id,
        quat_xyzw_to_wxyz=args.quat_xyzw_to_wxyz,
        held_out_tasks=args.held_out_tasks,
    )
    
    # Run evaluation
    evaluator = RestoredRoboCasaVideoEvaluator(config)
    results = evaluator.evaluate()

    return results


if __name__ == "__main__":
    main()
