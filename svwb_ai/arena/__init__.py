"""SV AiRENA (sv-ai-arena.dev) S11 高分构筑同步、复盘分析与 OpenAPI 对战客户端。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from svwb_ai.arena.client import (
    DEFAULT_ARENA_BASE_URL,
    ArenaApiError,
    SvAiArenaClient,
)

if TYPE_CHECKING:
    from svwb_ai.arena.sync_arena import (
        ARENA_CLASS_MAP,
        DEFAULT_SNAPSHOT_PATH,
        ArenaDeckEntry,
        ArenaReplaySummary,
        sync_arena_s11,
    )

__all__ = [
    "ARENA_CLASS_MAP",
    "ArenaApiError",
    "ArenaDeckEntry",
    "ArenaReplaySummary",
    "DEFAULT_ARENA_BASE_URL",
    "DEFAULT_SNAPSHOT_PATH",
    "SvAiArenaClient",
    "sync_arena_s11",
]

_SYNC_EXPORTS = {
    "ARENA_CLASS_MAP",
    "ArenaDeckEntry",
    "ArenaReplaySummary",
    "DEFAULT_SNAPSHOT_PATH",
    "sync_arena_s11",
}


def __getattr__(name: str) -> Any:
    if name in _SYNC_EXPORTS:
        from svwb_ai.arena import sync_arena

        return getattr(sync_arena, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
