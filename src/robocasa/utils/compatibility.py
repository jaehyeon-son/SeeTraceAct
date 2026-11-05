"""
Compatibility layer for robosuite imports.
This module provides wrapper functions to maintain compatibility with existing code
without modifying the original robosuite and robocasa source code.
"""

import robosuite
from robosuite import load_part_controller_config


def load_controller_config(default_controller=None, custom_fpath=None):
    """
    Compatibility wrapper for load_part_controller_config.
    
    This function maintains the same interface as the old load_controller_config
    but uses the correct robosuite function internally.
    
    Args:
        default_controller (str): If specified, loads a default configuration file for the
            specified controller.
            Choices are: {"JOINT_POSITION", "JOINT_TORQUE", "JOINT_VELOCITY", "OSC_POSITION", "OSC_POSE", "IK_POSE"}
        custom_fpath (str): Absolute filepath to the custom controller configuration .json file to be loaded
    
    Returns:
        dict: Controller configuration
    """
    return load_part_controller_config(default_controller=default_controller, custom_fpath=custom_fpath)


def patch_robosuite():
    """
    Monkey patch robosuite to add the missing load_controller_config function.
    This allows existing code to work without modification.
    """
    # Add the compatibility function to robosuite module
    robosuite.load_controller_config = load_controller_config
    print("Patched robosuite with load_controller_config compatibility function")


# Auto-patch when this module is imported
patch_robosuite() 