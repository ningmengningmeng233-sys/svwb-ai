"""SV AiRENA (sv-ai-arena.dev) S11 高分构筑同步、状态动作桥接、大师复盘采集与 OpenAPI 对战客户端。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from svwb_ai.arena.client import (
    DEFAULT_ARENA_BASE_URL,
    ArenaAmbiguousSubmit,
    ArenaApiError,
    ArenaAuthError,
    ArenaHttpError,
    ArenaNetworkError,
    Idempotency,
    SvAiArenaClient,
)

if TYPE_CHECKING:
    from svwb_ai.arena.live_bot import ArenaGameResult, ArenaLiveBot, BotMetrics
    from svwb_ai.arena.replay_dataset import (
        DEFAULT_REPLAY_NPZ_PATH,
        ReplayHarvestStats,
        harvest_s11_replay_dataset,
    )
    from svwb_ai.arena.series import SeriesSummary, run_series
    from svwb_ai.arena.state_bridge import (
        ArenaStateBridge,
        ReplayHistoryTracker,
        UnsupportedArenaStateError,
        build_card_name_lookup_from_spectate,
        game_state_to_live_spec,
        map_swb_action_to_arena_submit,
        recover_replay_action,
        spectate_frame_to_live_spec,
    )
    from svwb_ai.arena.sync_arena import (
        ARENA_CLASS_MAP,
        DEFAULT_SNAPSHOT_PATH,
        ArenaDeckEntry,
        ArenaReplaySummary,
        assert_season_11,
        is_season_11_payload,
        sync_arena_s11,
    )

__all__ = [
    "ARENA_CLASS_MAP",
    "ArenaAmbiguousSubmit",
    "ArenaApiError",
    "ArenaAuthError",
    "ArenaDeckEntry",
    "ArenaGameResult",
    "ArenaHttpError",
    "ArenaLiveBot",
    "ArenaNetworkError",
    "ArenaReplaySummary",
    "ArenaStateBridge",
    "BotMetrics",
    "DEFAULT_ARENA_BASE_URL",
    "DEFAULT_REPLAY_NPZ_PATH",
    "DEFAULT_SNAPSHOT_PATH",
    "Idempotency",
    "ReplayHarvestStats",
    "ReplayHistoryTracker",
    "SeriesSummary",
    "SvAiArenaClient",
    "UnsupportedArenaStateError",
    "assert_season_11",
    "build_card_name_lookup_from_spectate",
    "game_state_to_live_spec",
    "harvest_s11_replay_dataset",
    "is_season_11_payload",
    "map_swb_action_to_arena_submit",
    "recover_replay_action",
    "run_series",
    "spectate_frame_to_live_spec",
    "sync_arena_s11",
]

_SYNC_EXPORTS = {
    "ARENA_CLASS_MAP",
    "ArenaDeckEntry",
    "ArenaReplaySummary",
    "DEFAULT_SNAPSHOT_PATH",
    "assert_season_11",
    "is_season_11_payload",
    "sync_arena_s11",
}

_BRIDGE_EXPORTS = {
    "ArenaStateBridge",
    "ReplayHistoryTracker",
    "UnsupportedArenaStateError",
    "build_card_name_lookup_from_spectate",
    "game_state_to_live_spec",
    "map_swb_action_to_arena_submit",
    "recover_replay_action",
    "spectate_frame_to_live_spec",
}

_REPLAY_EXPORTS = {
    "DEFAULT_REPLAY_NPZ_PATH",
    "ReplayHarvestStats",
    "harvest_s11_replay_dataset",
}

_BOT_EXPORTS = {
    "ArenaGameResult",
    "ArenaLiveBot",
    "BotMetrics",
}

_SERIES_EXPORTS = {
    "SeriesSummary",
    "run_series",
}


def __getattr__(name: str) -> Any:
    if name in _SYNC_EXPORTS:
        from svwb_ai.arena import sync_arena

        return getattr(sync_arena, name)
    if name in _BRIDGE_EXPORTS:
        from svwb_ai.arena import state_bridge

        return getattr(state_bridge, name)
    if name in _REPLAY_EXPORTS:
        from svwb_ai.arena import replay_dataset

        return getattr(replay_dataset, name)
    if name in _BOT_EXPORTS:
        from svwb_ai.arena import live_bot

        return getattr(live_bot, name)
    if name in _SERIES_EXPORTS:
        from svwb_ai.arena import series

        return getattr(series, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
