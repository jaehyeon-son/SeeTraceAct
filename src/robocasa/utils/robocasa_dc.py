"""Locations and conventions of the RoboCasa-DC dataset release.

RoboCasa-DC is published at https://huggingface.co/datasets/Sondroid/RoboCasa-DC
and is expected at ``<repo>/datasets/RoboCasa-DC`` (override with the
``ROBOCASA_DC_ROOT`` environment variable):

    hf download Sondroid/RoboCasa-DC --repo-type dataset --local-dir datasets/RoboCasa-DC

Layout of the download::

    datasets/RoboCasa-DC/
        panda_train/<Task>/   Panda-arm trajectories (policy data; trace/ for the trace head)
        gr1_train/<Task>/     GR-1 demo videos paired with panda_train by episode index
        gr1_eval/<Task>/      GR-1 demo videos for the evaluation seeds
        eval_envs/<Task>/<seed>/   Panda evaluation scenes (environment.xml, ep_meta.json, initial_state.npz)

Each ``<Task>/meta/info.json`` names its cameras under ``features``; the GR-1
splits have exactly one camera per task, so no separate key-map file is needed.

This module is stdlib-only so that it can be imported from both the ``gr00t``
and ``robocasa`` environments.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HF_REPO_ID = "Sondroid/RoboCasa-DC"
ROOT_ENV_VAR = "ROBOCASA_DC_ROOT"

# <repo>/src/robocasa/utils/robocasa_dc.py -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO_ROOT / "datasets" / "RoboCasa-DC"

SPLITS = ("panda_train", "gr1_train", "gr1_eval", "eval_envs")

# The 24 RoboCasa atomic tasks, in the canonical (alphabetical) order used for sharding.
ROBOCASA_TASKS = [
    "CloseDoubleDoor", "CloseDrawer", "CloseSingleDoor", "CoffeePressButton",
    "CoffeeServeMug", "CoffeeSetupMug", "OpenDoubleDoor", "OpenDrawer",
    "OpenSingleDoor", "PnPCabToCounter", "PnPCounterToCab", "PnPCounterToMicrowave",
    "PnPCounterToSink", "PnPCounterToStove", "PnPMicrowaveToCounter", "PnPSinkToCounter",
    "PnPStoveToCounter", "TurnOffMicrowave", "TurnOffSinkFaucet", "TurnOffStove",
    "TurnOnMicrowave", "TurnOnSinkFaucet", "TurnOnStove", "TurnSinkSpout",
]

# Video keys the pipeline knows how to handle.
VIDEO_KEY_PREFIXES = ("robot0_agentview_", "robot0_frontview_", "robot0_behindhead_")


def dataset_root() -> Path:
    """Root of the downloaded RoboCasa-DC release."""
    override = os.environ.get(ROOT_ENV_VAR)
    return Path(override).expanduser() if override else DEFAULT_ROOT


def split_dir(split: str) -> Path:
    """Directory of one release split (``panda_train``, ``gr1_train``, ``gr1_eval``, ``eval_envs``)."""
    if split not in SPLITS:
        raise ValueError(f"Unknown RoboCasa-DC split '{split}'; expected one of {SPLITS}")
    return dataset_root() / split


def default_split_path(split: str) -> str:
    """``split_dir`` as a string, for CLI defaults."""
    return str(split_dir(split))


def missing_split_message(split: str) -> str:
    return (
        f"RoboCasa-DC split '{split}' not found at {split_dir(split)}. Download the dataset with\n"
        f"    hf download {HF_REPO_ID} --repo-type dataset --local-dir {DEFAULT_ROOT}\n"
        f"or set {ROOT_ENV_VAR} to an existing copy."
    )


def load_video_key_map(path: str | os.PathLike | None) -> dict[str, str] | None:
    """Optional task -> video-key override. Returns None when no path is given."""
    if not path:
        return None
    map_path = Path(path).expanduser()
    if not map_path.exists():
        raise FileNotFoundError(f"Video key map not found at {map_path}")
    with open(map_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Video key map at {map_path} must be a JSON object.")
    return {str(k): str(v) for k, v in data.items()}


def _validate_video_key(task_name: str, value: str, source: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"Video key for task '{task_name}' from {source} is empty.")
    if not value.startswith(VIDEO_KEY_PREFIXES):
        raise ValueError(
            f"Unsupported video key '{value}' for task '{task_name}' from {source}; "
            f"expected a key starting with one of {VIDEO_KEY_PREFIXES}."
        )
    return value


def resolve_video_key(
    task_dir: str | os.PathLike,
    key_map: dict[str, str] | None = None,
    task_name: str | None = None,
) -> str:
    """Camera key of the demo videos in ``task_dir``.

    An explicit ``key_map`` entry wins. Otherwise the key is read from the task's
    ``meta/info.json``: the single camera in ``features`` (the GR-1 splits), or the
    ``video.ego_view`` camera of ``meta/modality.json`` when there are several (the
    Panda split). Anything else needs an explicit ``--video-key-map-path``.
    """
    task_dir = Path(task_dir)
    task_name = task_name or task_dir.name

    if key_map:
        if task_name not in key_map:
            raise ValueError(
                f"Task '{task_name}' missing from the video key map; add it or drop "
                "--video-key-map-path to read the camera from meta/info.json."
            )
        return _validate_video_key(task_name, key_map[task_name], "the video key map")

    info_path = task_dir / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing info.json for video dataset at {info_path}")
    with open(info_path, "r") as f:
        features = list(json.load(f).get("features", {}))
    if len(features) == 1:
        return _validate_video_key(task_name, features[0], str(info_path))

    modality_path = task_dir / "meta" / "modality.json"
    if modality_path.exists():
        with open(modality_path, "r") as f:
            ego = json.load(f).get("video", {}).get("ego_view", {}).get("original_key")
        if ego and (not features or ego in features):
            return _validate_video_key(task_name, ego, str(modality_path))

    raise ValueError(
        f"Cannot infer the demo video camera for task '{task_name}' from {info_path} "
        f"(features: {features}); pass --video-key-map-path with a task -> camera-key JSON."
    )
