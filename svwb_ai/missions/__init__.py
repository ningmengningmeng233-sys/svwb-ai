"""SVWB 零 OCR 每日任务调度、宝箱续打钩子与状态核验大厅驱动包。"""

from svwb_ai.missions.lobby_driver import LobbyActionResult, ZeroOcrLobbyDriver
from svwb_ai.missions.models import (
    AutomationMode,
    AutopilotConfig,
    AutopilotDecision,
    AutopilotGuardState,
    AutopilotSummary,
    ChestFarmConfig,
    ChestFarmHook,
    ChestFarmPolicy,
    ChestFarmState,
    DeckCandidate,
    DefaultChestFarmHook,
    MissionCategory,
    MissionEvalItem,
    MissionItemStatus,
    MissionPlan,
    to_jsonable,
    to_plain_dict,
)
from svwb_ai.missions.scheduler import CLASS_NAMES_CN, MissionScheduler

__all__ = [
    "AutomationMode",
    "AutopilotConfig",
    "AutopilotDecision",
    "AutopilotGuardState",
    "AutopilotSummary",
    "CLASS_NAMES_CN",
    "ChestFarmConfig",
    "ChestFarmHook",
    "ChestFarmPolicy",
    "ChestFarmState",
    "DeckCandidate",
    "DefaultChestFarmHook",
    "LobbyActionResult",
    "MissionCategory",
    "MissionEvalItem",
    "MissionItemStatus",
    "MissionPlan",
    "MissionScheduler",
    "ZeroOcrLobbyDriver",
    "to_jsonable",
    "to_plain_dict",
]
