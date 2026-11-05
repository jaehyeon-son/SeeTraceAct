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
RoboCasa Data Configuration

This module defines the data configuration for RoboCasa datasets,
including modality configurations and data transforms.
"""

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoColorJitter, VideoCrop, VideoResize, VideoToNumpy, VideoToTensor
from gr00t.model.transforms import GR00TTransform


class RoboCasaDataConfig:
    """Data configuration for RoboCasa datasets."""
    
    video_keys = ["video.ego_view", "video.ego_view_right", "video.hand_view"]
    state_keys = [
        "state.robot0_joint_pos",
        "state.robot0_joint_pos_cos",
        "state.robot0_joint_pos_sin",
        "state.robot0_joint_vel",
        "state.robot0_eef_pos",
        "state.robot0_eef_quat",
        "state.robot0_gripper_qpos",
        "state.robot0_gripper_qvel",
        "state.robot0_base_pos",
        "state.robot0_base_quat",
        "state.robot0_base_to_eef_pos",
        "state.robot0_base_to_eef_quat"
    ]
    action_keys = [
        "action.right_arm_position",
        "action.right_arm_rotation", 
        "action.right_gripper",
        "action.mobile_base_movement",
        "action.torso_control",
        "action.base_mode_switch"
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        """Get modality configuration for RoboCasa datasets."""
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        """Get data transforms for RoboCasa datasets."""
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.robot0_joint_pos": "min_max",
                    "state.robot0_joint_pos_cos": "min_max",
                    "state.robot0_joint_pos_sin": "min_max",
                    "state.robot0_joint_vel": "min_max",
                    "state.robot0_eef_pos": "min_max",
                    "state.robot0_gripper_qpos": "min_max",
                    "state.robot0_gripper_qvel": "min_max",
                    "state.robot0_base_pos": "min_max",
                    "state.robot0_base_to_eef_pos": "min_max",
                },
                target_rotations={
                    "state.robot0_eef_quat": "rotation_6d",
                    "state.robot0_base_quat": "rotation_6d",
                    "state.robot0_base_to_eef_quat": "rotation_6d",
                }
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.right_arm_position": "min_max",
                    "action.right_arm_rotation": "min_max",
                    "action.right_gripper": "min_max",
                    "action.mobile_base_movement": "min_max",
                    "action.torso_control": "min_max",
                    "action.base_mode_switch": "min_max",
                },
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,  # Matches padded RoboCasa state dimension
                max_action_dim=32,  # Must match pretrained model's expected action dimension
            ),
        ]
        return ComposedModalityTransform(transforms=transforms) 