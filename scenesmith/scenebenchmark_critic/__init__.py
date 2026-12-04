"""SceneBenchmark critic, with scene runtime imports confined to its live API."""

from importlib import import_module
from typing import TYPE_CHECKING

from scenesmith.scenebenchmark_critic.config import CriticConfig

if TYPE_CHECKING:
    from scenesmith.scenebenchmark_critic.adapter import (
        house_scene_to_case_pack as house_scene_to_case_pack,
        room_scene_to_case_pack as room_scene_to_case_pack,
    )
    from scenesmith.scenebenchmark_critic.api import (
        evaluate_house_scene as evaluate_house_scene,
        evaluate_room_scene as evaluate_room_scene,
        format_prompt_context as format_prompt_context,
        write_house_stage_report as write_house_stage_report,
        write_room_stage_report as write_room_stage_report,
    )

_LIVE_EXPORTS = {
    "evaluate_house_scene": "api",
    "evaluate_room_scene": "api",
    "format_prompt_context": "api",
    "house_scene_to_case_pack": "adapter",
    "room_scene_to_case_pack": "adapter",
    "write_house_stage_report": "api",
    "write_room_stage_report": "api",
}
__all__ = [
    "CriticConfig",
    "evaluate_house_scene",
    "evaluate_room_scene",
    "format_prompt_context",
    "house_scene_to_case_pack",
    "room_scene_to_case_pack",
    "write_house_stage_report",
    "write_room_stage_report",
]


def __getattr__(name: str):
    module = _LIVE_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
