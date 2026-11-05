"""Utility helpers for the robocasa training/eval scripts.

Submodules are imported explicitly (e.g. ``from utils.robocasa_dc import ...``) so that
the lightweight, stdlib-only ones can be used from the ``robocasa`` eval environment,
which has neither torch nor GR00T installed.
"""
