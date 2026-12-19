"""零注入双端外部只读感知与全程事件记账模块。"""

from svwb_ai.observer.il2cpp_readonly import (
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
from svwb_ai.observer.schema_extractor import (
    build_dual_client_schema,
    extract_il2cpp_schema,
)

__all__ = [
    "ClientSession",
    "DualClientReader",
    "Il2CppInspector",
    "LedgerSnapshot",
    "MatchLedger",
    "MemoryBackend",
    "MockBufferMemoryBackend",
    "RawBattleFrame",
    "RawFieldCard",
    "RawHandCard",
    "RawPlayerSnapshot",
    "Win32ReadProcessMemoryBackend",
    "build_dual_client_schema",
    "extract_il2cpp_schema",
]
