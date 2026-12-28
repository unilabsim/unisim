"""Scene authoring, compilation, public layout, and selected-entity state.

``config`` declares a scene source and its cold-path composition,
``entities`` and ``entity_state`` the authoring units a scene is composed of
and their array-only state mapping, ``layout`` the frozen public addresses a
compiled scene exposes, ``compiler`` the versioned portable-MJCF compiler
contracts, and ``mjcf_compiler`` the MuJoCo structural oracle behind them.
"""

from __future__ import annotations

from .config import (
    SceneCfg,
    TerrainSceneCfg,
    require_scene_composition_support,
    resolve_scene_default_qpos,
    resolve_scene_fragment_path,
)
from .deformables import DeformableMesh

__all__ = [
    "DeformableMesh",
    "SceneCfg",
    "TerrainSceneCfg",
    "require_scene_composition_support",
    "resolve_scene_default_qpos",
    "resolve_scene_fragment_path",
]
