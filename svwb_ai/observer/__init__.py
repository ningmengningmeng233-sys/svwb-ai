"""零注入双端外部只读感知、动态 IL2CPP 反射、MasterMemory 主数据与全程事件记账模块。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from svwb_ai.observer.il2cpp_readonly import (
    BattleResultCode,
    ClientSession,
    DualClientReader,
    Il2CppInspector,
    MemoryBackend,
    MockBufferMemoryBackend,
    RawBattleFrame,
    RawFieldCard,
    RawHandCard,
    RawPlayerSnapshot,
    Win32ReadProcessMemoryBackend,
)
from svwb_ai.observer.ledger import LedgerSnapshot, MatchLedger
from svwb_ai.observer.mem_reflection import (
    BattlePlayerStateDict,
    BattleViewMetaDict,
    DeckTrackerCache,
    DynamicIl2CppReader,
    LayoutError,
    RawDeckInfo,
    RawFieldCardDict,
    RawHandCardDict,
    RawMissionItem,
    RawVictoryChestState,
    ReflectionError,
    deck_start,
    pick_deck,
)
from svwb_ai.observer.schema_extractor import (
    build_dual_client_schema,
    extract_il2cpp_schema,
)

if TYPE_CHECKING:
    from svwb_ai.observer.master_memory import (
        MasterMemoryReader,
        build_master_memory_bytes,
        pack_msgpack,
        unpack_msgpack,
        xor_asset_bytes,
    )

_MASTER_MEMORY_EXPORTS = frozenset(
    {
        "MasterMemoryReader",
        "build_master_memory_bytes",
        "pack_msgpack",
        "unpack_msgpack",
        "xor_asset_bytes",
    }
)


def __getattr__(name: str) -> Any:
    """PEP 562 延迟导出 MasterMemory 相关符号，保证无 lz4 环境仍可安全导入 svwb_ai.observer。"""
    if name in _MASTER_MEMORY_EXPORTS:
        from svwb_ai.observer import master_memory

        return getattr(master_memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BattlePlayerStateDict",
    "BattleResultCode",
    "BattleViewMetaDict",
    "ClientSession",
    "DeckTrackerCache",
    "DualClientReader",
    "DynamicIl2CppReader",
    "Il2CppInspector",
    "LayoutError",
    "LedgerSnapshot",
    "MasterMemoryReader",
    "MatchLedger",
    "MemoryBackend",
    "MockBufferMemoryBackend",
    "RawBattleFrame",
    "RawDeckInfo",
    "RawFieldCard",
    "RawFieldCardDict",
    "RawHandCard",
    "RawHandCardDict",
    "RawMissionItem",
    "RawPlayerSnapshot",
    "RawVictoryChestState",
    "ReflectionError",
    "Win32ReadProcessMemoryBackend",
    "build_dual_client_schema",
    "build_master_memory_bytes",
    "deck_start",
    "extract_il2cpp_schema",
    "pack_msgpack",
    "pick_deck",
    "unpack_msgpack",
    "xor_asset_bytes",
]
