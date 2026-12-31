"""双端零注入外部只读内存感知器（仅 OpenProcess VM_READ + ReadProcessMemory）。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import struct
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

from svwb_ai.observer.mem_reflection import (
    BattlePlayerStateDict,
    CLS_BATTLE_VIEW_SERVER_DATA,
    DeckTrackerCache,
    DynamicIl2CppReader,
    LayoutError,
    RawDeckInfo,
    RawMissionItem,
    RawVictoryChestState,
    ReflectionError,
)

BattleResultCode = Literal[1, 2]

if TYPE_CHECKING:
    from svwb_ai.observer.master_memory import MasterMemoryReader

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = _REPO_ROOT / "data" / "il2cpp_schema.json"

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
MEM_COMMIT = 0x1000
MEM_PRIVATE = 0x20000
MEM_MAPPED = 0x40000
PAGE_READABLE = (0x02, 0x04, 0x20, 0x40, 0x80)
STILL_ACTIVE = 259
TH32CS_SNAPPROCESS = 0x00000002

_FIELD_INFO_STRUCT = struct.Struct("<QQQii")
_MIN_CARD_ID = 10_000_000
_MAX_CARD_ID = 99_999_999


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RawHandCard:
    unique_id: int
    card_id: int
    cost: int | None = None
    spellboost: int | None = None
    has_spellboost: bool | None = None
    fusion_used: bool = False
    is_open_opponent: bool = False


@dataclass(slots=True)
class RawFieldCard:
    unique_id: int
    card_id: int
    atk: int = 0
    hp: int = 0
    max_hp: int | None = None
    card_type: str = "unit"  # "随从" / "护符" / "unit" / "amulet"
    evolved: bool = False
    super_evolved: bool = False
    summoned_this_turn: bool = False
    attacked: bool = False
    countdown: int | None = None
    stack: int = 0  # BattleFieldCardMpo.<Stack>k__BackingField (土片叠层)
    evidence: int = 0  # BattleFieldCardMpo.<Evidence>k__BackingField (信仰/线索等计数)
    barrier: int | None = None
    keywords: list[str] = dc_field(default_factory=list)
    can_attack: bool | None = None
    leader_attack: bool | None = None


@dataclass(slots=True)
class RawPlayerSnapshot:
    class_id: int = 0
    hp: int = 20
    max_hp: int = 20
    pp: int = 0
    max_pp: int = 0
    evo: int = 2
    max_evo: int = 2
    super_evo: int = 2
    max_super_evo: int = 2
    extra_pp: int = 0
    extra_pp_state: int = 0
    is_used_extra_pp_this_turn: bool = False
    deck_count: int = 40
    cemetery_count: int = 0
    rally: int = 0
    evolve_count: int = 0
    manual_evolve_count: int = 0
    is_evolved_this_turn: bool = False
    play_count: int = 0
    is_first_side: bool = False
    is_end_mulligan: bool = False
    hand_hidden: int = 0
    hand: list[RawHandCard] = dc_field(default_factory=list)
    field: list[RawFieldCard] = dc_field(default_factory=list)
    played_card_ids: list[int] = dc_field(default_factory=list)
    destroyed_card_ids: list[int] = dc_field(default_factory=list)
    crests: list[dict[str, Any]] = dc_field(default_factory=list)
    faiths: list[dict[str, Any]] = dc_field(default_factory=list)


@dataclass(slots=True)
class RawBattleFrame:
    client_profile: str
    timestamp_ms: int
    turn: int
    first: int  # 0 = me went first, 1 = opponent went first
    phase: str  # "mulligan" | "main" | "opponent" | "ended" | "unknown"
    is_my_turn: bool
    is_awaiting_choice: bool
    me: RawPlayerSnapshot
    opp: RawPlayerSnapshot
    process_identity: int = 0
    observed_action: int | None = None
    is_animating: bool = False
    me_result: BattleResultCode | None = None  # 1 = win, 2 = lose, None = undecided/unknown


@dataclass(slots=True)
class ClientSession:
    profile: str
    pid: int
    process_name: str
    process_identity: int
    backend: "MemoryBackend"


# ---------------------------------------------------------------------------
# MemoryBackend abstraction + Win32 & Mock implementations
# ---------------------------------------------------------------------------


class MemoryBackend(ABC):
    """纯只读进程内存读取抽象基类。"""

    @abstractmethod
    def read_mem(self, addr: int, size: int) -> bytes | None:
        """读取指定虚拟地址连续字节，失败或越界返回 None。"""

    def read_ptr(self, addr: int) -> int | None:
        raw = self.read_mem(addr, 8)
        if raw is None:
            return None
        return struct.unpack("<Q", raw)[0]

    def read_i32(self, addr: int) -> int | None:
        raw = self.read_mem(addr, 4)
        if raw is None:
            return None
        return struct.unpack("<i", raw)[0]

    def read_u8(self, addr: int) -> int | None:
        raw = self.read_mem(addr, 1)
        if raw is None:
            return None
        return raw[0]

    def read_bool(self, addr: int) -> bool | None:
        raw = self.read_mem(addr, 1)
        if raw == b"\x00":
            return False
        if raw == b"\x01":
            return True
        return None

    def read_cstr(self, addr: int, max_len: int = 128) -> str:
        if addr <= 0:
            return ""
        buf = bytearray()
        off = 0
        while off < max_len:
            step = min(8, max_len - off)
            chunk = self.read_mem(addr + off, step)
            if chunk is None:
                # 若步长跨越页/分配边界，退回逐字节读取至 NUL 终止符
                while off < max_len:
                    b = self.read_mem(addr + off, 1)
                    if b is None or b == b"\x00":
                        return buf.decode("ascii", errors="replace")
                    buf.append(b[0])
                    off += 1
                break
            nul = chunk.find(b"\x00")
            if nul >= 0:
                buf.extend(chunk[:nul])
                break
            buf.extend(chunk)
            off += step
        return buf.decode("ascii", errors="replace")

    @abstractmethod
    def is_alive(self) -> bool:
        """检查目标进程是否仍存活。"""

    @abstractmethod
    def process_identity(self) -> int:
        """返回用于校验进程未重启的唯一身份签名。"""

    def readable_ranges(
        self,
        heap: bool = True,
        *,
        max_regions: int = 16384,
        include_mapped: bool = False,
    ) -> list[tuple[int, int]]:
        """枚举目标进程可读虚拟内存区间列表 `(base_addr, size)`。"""
        _ = heap, max_regions, include_mapped
        return []

    def close(self) -> None:
        """释放只读句柄。"""


class _MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG),
        ("dwFlags", wt.DWORD),
        ("szExeFile", wt.WCHAR * 260),
    ]


def _get_kernel32() -> ctypes.WinDLL:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    k32.OpenProcess.restype = wt.HANDLE
    k32.CloseHandle.argtypes = (wt.HANDLE,)
    k32.CloseHandle.restype = wt.BOOL
    k32.GetExitCodeProcess.argtypes = (wt.HANDLE, ctypes.POINTER(wt.DWORD))
    k32.GetExitCodeProcess.restype = wt.BOOL
    k32.GetProcessTimes.argtypes = (
        wt.HANDLE,
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
    )
    k32.GetProcessTimes.restype = wt.BOOL
    k32.ReadProcessMemory.argtypes = (
        wt.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    )
    k32.ReadProcessMemory.restype = wt.BOOL
    k32.VirtualQueryEx.argtypes = (
        wt.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    )
    k32.VirtualQueryEx.restype = ctypes.c_size_t
    k32.CreateToolhelp32Snapshot.argtypes = (wt.DWORD, wt.DWORD)
    k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
    k32.Process32FirstW.argtypes = (wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    k32.Process32FirstW.restype = wt.BOOL
    k32.Process32NextW.argtypes = (wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    k32.Process32NextW.restype = wt.BOOL
    return k32


def enumerate_processes() -> list[tuple[int, str]]:
    """使用 Win32 Toolhelp32 快照枚举当前运行进程（纯只读）。"""
    k32 = _get_kernel32()
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return []
    out: list[tuple[int, str]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            out.append((int(entry.th32ProcessID), str(entry.szExeFile)))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return out


class Win32ReadProcessMemoryBackend(MemoryBackend):
    """基于 Win32 OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION) 的纯外部只读后端。"""

    def __init__(self, pid: int) -> None:
        self.pid = int(pid)
        self._k32 = _get_kernel32()
        handle = self._k32.OpenProcess(
            PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, self.pid
        )
        if not handle:
            err = ctypes.get_last_error()
            raise PermissionError(f"无法以只读权限打开进程 PID={self.pid} (err={err})")
        self._handle = handle
        self._identity = self._query_process_identity()

    def _query_process_identity(self) -> int:
        times = [wt.FILETIME() for _ in range(4)]
        ok = self._k32.GetProcessTimes(
            self._handle, *(ctypes.byref(t) for t in times)
        )
        if not ok:
            return 0
        return (int(times[0].dwHighDateTime) << 32) | int(times[0].dwLowDateTime)

    def read_mem(self, addr: int, size: int) -> bytes | None:
        if not self._handle or addr <= 0 or size < 0:
            return None
        if size == 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        ok = self._k32.ReadProcessMemory(
            self._handle,
            ctypes.c_void_p(addr),
            buf,
            size,
            ctypes.byref(got),
        )
        if not ok or got.value != size:
            return None
        return buf.raw

    def readable_ranges(
        self,
        heap: bool = True,
        *,
        max_regions: int = 16384,
        include_mapped: bool = False,
    ) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        addr = 0x10000
        mbi = _MEMORY_BASIC_INFORMATION()
        allowed_types = (MEM_PRIVATE, MEM_MAPPED) if include_mapped else (MEM_PRIVATE,)
        while addr < 0x7FFFFFFF0000:
            res = self._k32.VirtualQueryEx(
                self._handle,
                ctypes.c_void_p(addr),
                ctypes.byref(mbi),
                ctypes.sizeof(mbi),
            )
            if not res:
                break
            base = int(mbi.BaseAddress or 0)
            size = int(mbi.RegionSize or 0)
            if size <= 0:
                break
            prot = int(mbi.Protect)
            low_prot = prot & 0xFF
            if mbi.State == MEM_COMMIT and not (prot & 0x700):
                if heap:
                    if int(mbi.Type) in allowed_types and low_prot in (0x04, 0x08, 0x40, 0x80):
                        out.append((base, size))
                elif low_prot in PAGE_READABLE or low_prot == 0x08:
                    out.append((base, size))
            addr = base + size
            if len(out) >= max_regions:
                break
        return out

    def is_alive(self) -> bool:
        if not self._handle:
            return False
        code = wt.DWORD()
        return bool(
            self._k32.GetExitCodeProcess(self._handle, ctypes.byref(code))
            and code.value == STILL_ACTIVE
        )

    def process_identity(self) -> int:
        return self._identity

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._k32.CloseHandle(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class MockBufferMemoryBackend(MemoryBackend):
    """用于单测与边界/撕裂帧复现的纯内存模拟后端。"""

    def __init__(
        self,
        process_id: int = 1000,
        identity: int = 12345678,
        alive: bool = True,
    ) -> None:
        self.pid = process_id
        self._identity = identity
        self._alive = alive
        self._mem: dict[int, int] = {}
        self._read_log: list[tuple[int, int]] = []
        self._read_counts: dict[int, int] = {}
        self._mutations: dict[int, list[tuple[int, int, bytes]]] = {}

    def write_bytes(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            self._mem[addr + i] = byte

    def write_ptr(self, addr: int, value: int) -> None:
        self.write_bytes(addr, struct.pack("<Q", value))

    def write_i32(self, addr: int, value: int) -> None:
        self.write_bytes(addr, struct.pack("<i", value))

    def write_u8(self, addr: int, value: int) -> None:
        self.write_bytes(addr, struct.pack("<B", value))

    def mutate_on_read(
        self,
        watch_addr: int,
        trigger_read_count: int,
        patch_offset: int,
        new_bytes: bytes,
    ) -> None:
        """当 watch_addr 被读取到第 trigger_read_count 次时，在 watch_addr + patch_offset 注入变更以模拟撕裂帧。"""
        self._mutations.setdefault(watch_addr, []).append(
            (trigger_read_count, patch_offset, new_bytes)
        )

    def was_range_read(self, addr: int, size: int) -> bool:
        target_end = addr + max(size, 1)
        for start, length in self._read_log:
            end = start + length
            if start < target_end and addr < end:
                return True
        return False

    def read_mem(self, addr: int, size: int) -> bytes | None:
        if not self._alive or addr <= 0 or size < 0:
            return None
        if size == 0:
            return b""
        self._read_log.append((addr, size))
        count = self._read_counts.get(addr, 0) + 1
        self._read_counts[addr] = count
        if addr in self._mutations:
            for trig, off, patch in self._mutations[addr]:
                if count == trig:
                    self.write_bytes(addr + off, patch)

        out = bytearray(size)
        for i in range(size):
            b = self._mem.get(addr + i)
            if b is None:
                return None
            out[i] = b
        return bytes(out)

    def is_alive(self) -> bool:
        return self._alive

    def process_identity(self) -> int:
        return self._identity

    def allocate_zero_region(self, base: int, size: int) -> None:
        """在模拟内存中初始化一段连续可读区域（用于单测验证零注入堆扫描）。"""
        for off in range(size):
            self._mem.setdefault(base + off, 0)

    def readable_ranges(
        self,
        heap: bool = True,
        *,
        max_regions: int = 16384,
        include_mapped: bool = False,
    ) -> list[tuple[int, int]]:
        _ = heap, include_mapped
        if not self._mem or max_regions <= 0:
            return []
        addrs = sorted(self._mem.keys())
        ranges: list[tuple[int, int]] = []
        start = prev = addrs[0]
        for a in addrs[1:]:
            if a == prev + 1:
                prev = a
            else:
                ranges.append((start, prev - start + 1))
                if len(ranges) >= max_regions:
                    return ranges
                start = prev = a
        ranges.append((start, prev - start + 1))
        return ranges[:max_regions]


# ---------------------------------------------------------------------------
# Il2CppClass dynamic reflection + Double-read anti-torn-frame primitives
# ---------------------------------------------------------------------------


class Il2CppInspector:
    """基于 Il2CppClass (+16/+88/+128) 与 32B FieldInfo (<QQQii) 的动态偏移自反射器。"""

    def __init__(self, backend: MemoryBackend) -> None:
        self.backend = backend
        self._field_cache: dict[int, dict[str, int]] = {}
        self._name_cache: dict[int, str] = {}

    def clear_cache(self) -> None:
        self._field_cache.clear()
        self._name_cache.clear()

    def class_name_of_klass(self, klass: int) -> str:
        if not klass:
            return ""
        cached = self._name_cache.get(klass)
        if cached is not None:
            return cached
        name_ptr = self.backend.read_ptr(klass + 16)
        name = self.backend.read_cstr(name_ptr, 96) if name_ptr else ""
        if name:
            self._name_cache[klass] = name
        return name

    def class_name(self, obj_addr: int) -> str:
        klass = self.backend.read_ptr(obj_addr) if obj_addr else None
        return self.class_name_of_klass(klass) if klass else ""

    def instance_of(self, obj_addr: int, expected: str) -> bool:
        klass = self.backend.read_ptr(obj_addr) if obj_addr else None
        visited: set[int] = set()
        for _ in range(12):
            if not klass or klass in visited:
                break
            visited.add(klass)
            if self.class_name_of_klass(klass) == expected:
                return True
            klass = self.backend.read_ptr(klass + 88)
        return False

    def fields_for(self, klass: int) -> dict[str, int]:
        if not klass:
            return {}
        cached = self._field_cache.get(klass)
        if cached is not None:
            return cached
        fields: dict[str, int] = {}
        visited: set[int] = set()
        current = klass
        for _ in range(12):
            if not current or current in visited:
                break
            visited.add(current)
            table = self.backend.read_ptr(current + 128)
            if table:
                for idx in range(512):
                    raw = self.backend.read_mem(table + idx * 32, 32)
                    if not raw:
                        break
                    name_ptr, _, owner, offset, _ = _FIELD_INFO_STRUCT.unpack(raw)
                    if owner != current:
                        break
                    if not 16 <= offset < 65536:
                        continue
                    fname = self.backend.read_cstr(name_ptr, 128) if name_ptr else ""
                    if fname:
                        fields.setdefault(fname, offset)
            current = self.backend.read_ptr(current + 88)
        if fields:
            self._field_cache[klass] = fields
        return fields

    def member(self, obj_addr: int, field_name: str) -> int | None:
        klass = self.backend.read_ptr(obj_addr) if obj_addr else None
        if not klass:
            return None
        offset = self.fields_for(klass).get(field_name)
        return obj_addr + offset if offset is not None else None

    def read_ptr_field(self, obj_addr: int, field_name: str) -> int | None:
        slot = self.member(obj_addr, field_name)
        return self.backend.read_ptr(slot) if slot else None

    def read_i32_field(self, obj_addr: int, field_name: str) -> int | None:
        slot = self.member(obj_addr, field_name)
        return self.backend.read_i32(slot) if slot else None

    def read_bool_field(self, obj_addr: int, field_name: str) -> bool | None:
        slot = self.member(obj_addr, field_name)
        return self.backend.read_bool(slot) if slot else None

    def read_verified_object_list(
        self,
        owner_addr: int,
        field_name: str,
        item_parser: Callable[[int, list[tuple[int, bytes]]], Any],
        *,
        max_count: int = 16,
        max_capacity: int = 64,
    ) -> list[Any] | None:
        """头 -> 元素 -> 头 + 槽位二次回读校验，发现撕裂或篡改一律返回 None。"""
        list_slot = self.member(owner_addr, field_name)
        if not list_slot:
            return None
        collection = self.backend.read_ptr(list_slot)
        if not collection:
            return None
        head = self.backend.read_mem(collection, 32)
        if not head:
            return None
        array_ptr, count = struct.unpack_from("<Qi", head, 16)
        if not 0 <= count <= max_count or not array_ptr:
            return None
        capacity = self.backend.read_i32(array_ptr + 24)
        if capacity is None or not count <= capacity <= max_capacity:
            return None

        slots = self.backend.read_mem(array_ptr + 32, count * 8) if count else b""
        if slots is None:
            return None
        ptrs = struct.unpack(f"<{count}Q", slots) if count else ()
        if any(p == 0 for p in ptrs) or len(set(ptrs)) != count:
            return None

        checks: list[tuple[int, bytes]] = []
        items: list[Any] = []
        for ptr in ptrs:
            parsed = item_parser(ptr, checks)
            if parsed is None:
                return None
            items.append(parsed)

        # 二次回读校验：列表槽位、列表头、数组槽位以及所有已读元素关键字节必须完全一致
        if self.backend.read_ptr(list_slot) != collection:
            return None
        if self.backend.read_mem(collection, 32) != head:
            return None
        if count and self.backend.read_mem(array_ptr + 32, count * 8) != slots:
            return None
        for addr, expected in checks:
            if self.backend.read_mem(addr, len(expected)) != expected:
                return None
        return items

    def read_verified_i32_list(
        self,
        owner_addr: int,
        field_name: str,
        *,
        max_count: int = 512,
    ) -> list[int] | None:
        """读取 int[] 或 List<int> 并做双读一致性校验。"""
        slot = self.member(owner_addr, field_name)
        if not slot:
            return []
        target = self.backend.read_ptr(slot)
        if not target:
            return []

        cname = self.class_name(target)
        if "List" in cname:
            head = self.backend.read_mem(target, 32)
            if not head:
                return None
            array_ptr, count = struct.unpack_from("<Qi", head, 16)
            if not 0 <= count <= max_count or not array_ptr:
                return None
            raw = self.backend.read_mem(array_ptr + 32, count * 4) if count else b""
            if raw is None:
                return None
            if (
                self.backend.read_ptr(slot) != target
                or self.backend.read_mem(target, 32) != head
                or (count and self.backend.read_mem(array_ptr + 32, count * 4) != raw)
            ):
                return None
            return list(struct.unpack(f"<{count}i", raw)) if count else []

        count = self.backend.read_i32(target + 24)
        if count is None or not 0 <= count <= max_count:
            return None
        raw = self.backend.read_mem(target + 32, count * 4) if count else b""
        if raw is None:
            return None
        if (
            self.backend.read_ptr(slot) != target
            or self.backend.read_i32(target + 24) != count
            or (count and self.backend.read_mem(target + 32, count * 4) != raw)
        ):
            return None
        return list(struct.unpack(f"<{count}i", raw)) if count else []


# ---------------------------------------------------------------------------
# DualClientReader: supports both steam_intl (BattleView) & cn_mumu (MPO/Base)
# ---------------------------------------------------------------------------


def _load_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    if schema_path.is_file():
        return json.loads(schema_path.read_text(encoding="utf-8"))
    return {}


class DualClientReader:
    """兼容 Steam 国际服与国服网易高清版的零注入外部只读感知器。"""

    def __init__(
        self,
        backend: MemoryBackend | None = None,
        client_profile: str = "cn_mumu",
        root_address: int | None = None,
        *,
        me_mpo_address: int | None = None,
        opp_mpo_address: int | None = None,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        deck_cache_path: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.client_profile = client_profile
        self.root_address = root_address
        self.me_mpo_address = me_mpo_address
        self.opp_mpo_address = opp_mpo_address
        self.battle_view_server_data_address: int | None = None
        self._dynamic_me_mpo_address: int | None = None
        self._dynamic_opp_mpo_address: int | None = None
        self.last_error: str | None = None
        self.schema = _load_schema(schema_path)
        self.inspector = Il2CppInspector(backend) if backend is not None else None
        self.dynamic_reader = (
            DynamicIl2CppReader(backend) if backend is not None else None
        )
        self.deck_cache = DeckTrackerCache(store_path=deck_cache_path)
        self.session: ClientSession | None = None
        self._class_ptr_cache: dict[str, int] = {}
        self._ended_battle_views: set[tuple[int, int]] = set()
        self.scan_threads: int = 4
        self.scan_chunk_bytes: int = 16 * 1024 * 1024  # 16 MB 并行 RPM 块大小
        self.stall_rescan_sec: float = 25.0
        self._last_frame_sig: tuple[Any, ...] | None = None
        self._last_frame_advance_ts: float = time.monotonic()
        self._last_deck_count: int | None = None
        self._deck_jump_detected: bool = False

    def note_frame_progress(self, frame: RawBattleFrame | None, now: float | None = None) -> bool:
        """追踪帧推进时间与牌库突跳（deck_count 突增 >10 表示换局/旧指针失效），返回是否触发异常重置。"""
        ts = float(time.monotonic() if now is None else now)
        if frame is None:
            self._last_frame_sig = None
            self._last_deck_count = None
            return False
        sig = (
            frame.phase,
            frame.turn,
            frame.is_my_turn,
            frame.me.hp,
            frame.opp.hp,
            frame.me.pp,
            len(frame.me.hand),
            len(frame.me.field),
            len(frame.opp.field),
            frame.me.deck_count,
            frame.me_result,
        )
        jumped = False
        if (
            self._last_deck_count is not None
            and frame.phase in ("main", "opponent")
            and (frame.me.deck_count - self._last_deck_count) > 10
        ):
            jumped = True
            self._deck_jump_detected = True
        self._last_deck_count = int(frame.me.deck_count)
        if sig != self._last_frame_sig:
            self._last_frame_sig = sig
            self._last_frame_advance_ts = ts
        return jumped

    def should_force_rescan(self, now: float | None = None, *, stall_sec: float | None = None) -> tuple[bool, str]:
        """检查是否满足 25 秒停滞自动重扫或 deck_count 突跳重扫条件。"""
        ts = float(time.monotonic() if now is None else now)
        thresh = float(self.stall_rescan_sec if stall_sec is None else stall_sec)
        if self._deck_jump_detected:
            self._deck_jump_detected = False
            return True, "deck_count_jump"
        if self._last_frame_sig is not None and (ts - self._last_frame_advance_ts) >= thresh:
            self._last_frame_advance_ts = ts
            return True, "stall_timeout_25s"
        return False, ""

    def _parallel_scan_needle(
        self,
        ranges: Sequence[tuple[int, int]],
        needles: Sequence[bytes],
        *,
        deadline: float,
        max_bytes: int,
        align: int = 1,
        max_hits: int = 64,
    ) -> list[int]:
        """4~8 线程 16MB 并行 RPM 特征串扫描（非对齐步进防漏扫、重叠区严格保序去重）。"""
        assert self.backend is not None
        if not ranges or not needles:
            return []
        chunk_sz = max(4 * 1024 * 1024, int(self.scan_chunk_bytes))
        overlap = max(64, max(len(nd) for nd in needles) - 1)
        tasks: list[tuple[int, int]] = []
        budget = max(1, int(max_bytes))
        for base, size in ranges:
            off = 0
            while off < size and budget > 0:
                ln = min(chunk_sz, size - off, budget)
                tasks.append((base + off, ln))
                budget -= ln
                if ln <= overlap or off + ln >= size:
                    off += ln
                else:
                    off += ln - overlap
            if budget <= 0:
                break

        step_align = max(1, int(align))

        def _scan_one(span: tuple[int, int]) -> list[int]:
            if time.monotonic() >= deadline:
                return []
            addr, ln = span
            buf = self.backend.read_mem(addr, ln)  # type: ignore[union-attr]
            if not buf:
                return []
            local_hits: list[int] = []
            local_seen: set[int] = set()
            for nd in needles:
                pos = buf.find(nd)
                while pos >= 0:
                    hit_addr = addr + pos
                    rem = hit_addr % step_align if step_align > 1 else 0
                    if rem == 0:
                        if hit_addr not in local_seen:
                            local_seen.add(hit_addr)
                            local_hits.append(hit_addr)
                            if len(local_hits) >= max_hits:
                                return local_hits
                        pos = buf.find(nd, pos + step_align)
                    else:
                        # 推进到下一个对齐槽位，严防按 +align 跳过紧邻的真实对齐指针
                        pos = buf.find(nd, pos + (step_align - rem))
            return local_hits

        use_threads = (
            not isinstance(self.backend, MockBufferMemoryBackend)
            and len(tasks) > 1
            and int(self.scan_threads) > 1
        )
        hits: list[int] = []
        seen_hits: set[int] = set()

        def _merge(sub: list[int]) -> bool:
            for h in sub:
                if h not in seen_hits:
                    seen_hits.add(h)
                    hits.append(h)
                    if len(hits) >= max_hits:
                        return True
            return False

        if use_threads:
            workers = max(2, min(8, int(self.scan_threads), len(tasks)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for sub in pool.map(_scan_one, tasks):
                    if sub and _merge(sub):
                        break
        else:
            for sp in tasks:
                if time.monotonic() >= deadline:
                    break
                sub = _scan_one(sp)
                if sub and _merge(sub):
                    break
        return hits[:max_hits]

    _UI_VIEW_PROBE_CLASSES: tuple[str, ...] = (
        "ReconnectDialog",
        "NetworkErrorDialog",
        "MaintenanceDialog",
        "ErrorDialog",
        "BanNoticeDialog",
        "DailyMissionElementView",
        "MissionDialog",
        "MissionPopup",
        "DeckSelectView",
        "DeckEditView",
        "BattleModeSelectView",
    )

    def _is_ui_instance_active(self, dyn: Any, obj_addr: int) -> bool:
        """校验反射命中的 UI View 对象是否存活且处于打开/可见态，杜绝已销毁或隐藏缓存误报。"""
        try:
            k, _ = dyn.class_of(obj_addr)
            if not k:
                return False
            flds = dyn.fields(k)
            if not isinstance(flds, dict):
                return True
            cached_off = flds.get("m_cachedptr")
            if cached_off is not None and dyn._ptr(obj_addr + cached_off) == 0:
                return False
            for flag_name in (
                "_isopen",
                "isopen",
                "<isopen>k__backingfield",
                "_isvisible",
                "isvisible",
                "<isvisible>k__backingfield",
                "_isactive",
                "isactive",
                "<isactive>k__backingfield",
            ):
                off = flds.get(flag_name)
                if off is not None:
                    raw = dyn._read(obj_addr + off, 1)
                    if raw == b"\x00":
                        return False
                    if raw == b"\x01":
                        return True
            return True
        except Exception:
            return False

    def _probe_active_ui_view_names(
        self,
        dyn: Any,
        *,
        max_scan_bytes: int = 32 * 1024 * 1024,
        timeout_sec: float = 0.18,
    ) -> set[str]:
        """基于真实堆中存活且激活的 UI View 对象实例探测当前界面，绝不读取静态元数据类表。"""
        active_names: set[str] = set()
        if dyn is None or not hasattr(dyn, "find_objects"):
            return active_names
        try:
            hits = dyn.find_objects(
                self._UI_VIEW_PROBE_CLASSES,
                max_scan_bytes=max_scan_bytes,
                deadline=time.monotonic() + max(0.03, float(timeout_sec)),
            )
        except Exception:
            return active_names
        if not isinstance(hits, Mapping):
            return active_names
        for cname, addrs in hits.items():
            for addr in addrs or ():
                if self._is_ui_instance_active(dyn, int(addr)):
                    active_names.add(str(cname))
                    break
        return active_names

    def detect_ui_screen(
        self,
        *,
        in_battle: bool = False,
        missions: Sequence[Any] | None = None,
        chest_state: Any = None,
        live_decks: Sequence[Any] | None = None,
        ui_view_names: Sequence[str] | None = None,
        dynamic_reader: Any = None,
        probe_ui_views: bool = True,
    ) -> str:
        """真实 UI View 状态机检测器：基于存活激活态实例区分 battle/disconnected/unknown_popup/chest_popup/missions/deck_select/mode_select/lobby。"""
        if self.backend is not None and not self.backend.is_alive():
            return "disconnected"
        if in_battle:
            return "battle"

        names: set[str] = {str(n).strip() for n in (ui_view_names or ()) if str(n).strip()}
        dyn = dynamic_reader if dynamic_reader is not None else self.dynamic_reader
        if not names and probe_ui_views and dyn is not None and self.backend is not None:
            names = self._probe_active_ui_view_names(dyn)

        lower_names = {n.lower() for n in names}
        if any(k in ln for ln in lower_names for k in ("reconnect", "networkerror", "disconnect")):
            return "disconnected"
        if any(k in ln for ln in lower_names for k in ("maintenance", "errordialog", "bannotice", "unexpecteddialog")):
            return "unknown_popup"

        if chest_state is not None:
            camp_on = bool(
                chest_state.get("campaign_active", False)
                if isinstance(chest_state, Mapping)
                else getattr(chest_state, "campaign_active", False)
            )
            rew_cnt = int(
                (
                    chest_state.get("reward_count", 0)
                    if isinstance(chest_state, Mapping)
                    else getattr(chest_state, "reward_count", 0)
                )
                or 0
            )
            if camp_on and rew_cnt > 0:
                return "chest_popup"

        if any(k in ln for ln in lower_names for k in ("dailymissionelementview", "missiondialog", "missionpopup")):
            return "missions"
        if any(k in ln for ln in lower_names for k in ("deckselect", "deckedit", "decklistpopup")):
            return "deck_select"
        if any(k in ln for ln in lower_names for k in ("battlemodeselect", "arenamode", "rankedmode")):
            return "mode_select"
        if missions and any(k in ln for ln in lower_names for k in ("missionsection",)):
            return "missions"
        _ = live_decks
        return "lobby"

    def _infer_class_id_from_cards(
        self,
        hand: list[RawHandCard],
        field: list[RawFieldCard],
        played: list[int],
    ) -> int:
        """当国服 MPO 未暴露 _classId 时，由手牌/场面/已打非中立卡牌反推职业 ID(1..7)。"""
        from svwb_ai.cards.master_sync import CardNormalizer

        norm = CardNormalizer.default()
        sample_ids = [c.card_id for c in hand if c.card_id > 0]
        sample_ids.extend(c.card_id for c in field if c.card_id > 0)
        sample_ids.extend(played)
        for cid in sample_ids:
            base_id, exact = norm.to_base_id(cid)
            if not exact:
                continue
            info = norm.card_info(base_id)
            if info:
                cls_id = int(info.get("class_id", 0))
                if 1 <= cls_id <= 7:
                    return cls_id
        return 0

    def _find_il2cpp_class_ptr(
        self,
        class_name_target: str,
        required_fields: tuple[str, ...],
        ranges: list[tuple[int, int]],
        deadline: float,
        max_bytes: int,
    ) -> int | None:
        """纯外部只读两步反射定位运行期 Il2CppClass*：先找元数据类名串，再找指向该串的 Klass 结构。"""
        if class_name_target in self._class_ptr_cache:
            return self._class_ptr_cache[class_name_target]
        assert self.backend is not None and self.inspector is not None

        needle_str = b"\x00" + class_name_target.encode("ascii") + b"\x00"
        raw_str_hits = self._parallel_scan_needle(
            ranges,
            [needle_str],
            deadline=deadline,
            max_bytes=max_bytes,
            align=1,
            max_hits=8,
        )
        name_addrs = [h + 1 for h in raw_str_hits]
        if not name_addrs:
            return None

        ptr_needles = [struct.pack("<Q", addr) for addr in name_addrs[:8]]
        ptr_hits = self._parallel_scan_needle(
            ranges,
            ptr_needles,
            deadline=deadline,
            max_bytes=max_bytes,
            align=8,
            max_hits=64,
        )
        for pos_addr in ptr_hits:
            klass = pos_addr - 16
            if klass > 0 and klass % 8 == 0:
                flds = self.inspector.fields_for(klass)
                if all(req in flds for req in required_fields):
                    self._class_ptr_cache[class_name_target] = klass
                    return klass
        return None

    def discover_battle_roots(
        self,
        *,
        max_scan_mb: int = 512,
        timeout_sec: float = 3.0,
    ) -> bool:
        """零注入只读堆扫描：自动发现活体 BattleStatePlayerMpo / BattleManagerBase / BattleView 根地址。"""
        if self.backend is None or self.inspector is None:
            return False
        ranges = self.backend.readable_ranges()
        if not ranges:
            return False

        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        max_bytes = max(1, int(max_scan_mb)) * 1024 * 1024
        chunk_sz = 4 * 1024 * 1024

        # 优先尝试零 OCR 动态反射：定位 BattleViewServerData._players[0/1]（双端统一结构）
        if self.dynamic_reader is not None:
            try:
                hits = self.dynamic_reader.find_objects(
                    (CLS_BATTLE_VIEW_SERVER_DATA,),
                    max_scan_bytes=max_bytes,
                    deadline=deadline,
                )
                candidates_views: list[int] = []
                for v_addr in hits.get(CLS_BATTLE_VIEW_SERVER_DATA, ()):
                    try:
                        arr_ptr, me_cand, opp_cand = self.dynamic_reader.read_battle_players(v_addr)
                    except LayoutError:
                        raise
                    except ReflectionError:
                        continue
                    if (v_addr, arr_ptr) in self._ended_battle_views:
                        continue
                    # 跳过内存里本身已终局的视图并记入已结束集合（绝不用全局 known_views 误杀进行中的第 2 局）
                    try:
                        me_st = self.dynamic_reader.read_battle_state(me_cand, is_opponent=False)
                        opp_st = (
                            self.dynamic_reader.read_battle_state(opp_cand, is_opponent=True)
                            if opp_cand
                            else None
                        )
                        if (
                            int(me_st.get("result", 0)) != 0
                            or int(me_st.get("life", 20)) <= 0
                            or (opp_st is not None and int(opp_st.get("life", 20)) <= 0)
                        ):
                            self._ended_battle_views.add((v_addr, arr_ptr))
                            continue
                    except LayoutError:
                        raise
                    except ReflectionError:
                        continue
                    candidates_views.append(v_addr)

                active = self.dynamic_reader.select_active_battle_view(candidates_views)
                if active is not None:
                    view_addr, _arr, me_ptr, opp_ptr = active
                    self.battle_view_server_data_address = view_addr
                    self._dynamic_me_mpo_address = me_ptr
                    self._dynamic_opp_mpo_address = opp_ptr or None
                    self.last_error = None
                    return True
                # 未命中活跃对局时清空陈旧的动态对局根指针，避免旧局 phase="ended" 锁死大厅托管
                self.battle_view_server_data_address = None
                self._dynamic_me_mpo_address = None
                self._dynamic_opp_mpo_address = None
            except LayoutError as exc:
                self.last_error = f"LayoutError: {exc}"
            except ReflectionError:
                pass

        if self.client_profile == "steam_intl":
            bv_klass = self._find_il2cpp_class_ptr(
                "BattleView",
                ("_allyPlayer", "_oppoPlayer"),
                ranges,
                deadline,
                max_bytes,
            )
            if not bv_klass:
                return False
            pat = struct.pack("<Q", bv_klass)
            scanned = 0
            for base, size in ranges:
                off = 0
                while off < size and time.monotonic() < deadline and scanned < max_bytes:
                    ln = min(chunk_sz, size - off)
                    buf = self.backend.read_mem(base + off, ln)
                    scanned += ln
                    if buf:
                        pos = buf.find(pat)
                        while pos >= 0:
                            cand = base + off + pos
                            if cand % 8 == 0:
                                ally = self.inspector.read_ptr_field(cand, "_allyPlayer")
                                oppo = self.inspector.read_ptr_field(cand, "_oppoPlayer")
                                if ally and oppo and self.inspector.instance_of(oppo, "BattlePlayerViewOppo"):
                                    self.root_address = cand
                                    return True
                                pos = buf.find(pat, pos + 8)
                            else:
                                pos = buf.find(pat, pos + (8 - (cand % 8)))
                    off += ln if ln <= 64 or off + ln >= size else ln - 64
            return False

        # CN MuMu: 优先定位 BattleStatePlayerMpo 活体对象（我方 + 对手）与 BattleManagerBase
        mpo_klass = self._find_il2cpp_class_ptr(
            "BattleStatePlayerMpo",
            ("<HandCards>k__BackingField", "<Life>k__BackingField", "<DeckCount>k__BackingField"),
            ranges,
            deadline,
            max_bytes,
        )
        if not mpo_klass:
            return False

        pat = struct.pack("<Q", mpo_klass)
        candidates: list[tuple[int, int, int, int]] = []  # (turn, hand_cnt, life, addr)
        seen_cands: set[int] = set()
        scanned = 0
        for base, size in ranges:
            off = 0
            while off < size and time.monotonic() < deadline and scanned < max_bytes:
                ln = min(chunk_sz, size - off)
                buf = self.backend.read_mem(base + off, ln)
                scanned += ln
                if buf:
                    pos = buf.find(pat)
                    while pos >= 0:
                        cand = base + off + pos
                        if cand % 8 == 0 and cand != mpo_klass and cand not in seen_cands:
                            seen_cands.add(cand)
                            deck = self.inspector.read_i32_field(cand, "<DeckCount>k__BackingField")
                            life = self.inspector.read_i32_field(cand, "<Life>k__BackingField")
                            turn = self.inspector.read_i32_field(cand, "<Turn>k__BackingField")
                            hptr = self.inspector.read_ptr_field(cand, "<HandCards>k__BackingField")
                            fptr = self.inspector.read_ptr_field(cand, "<FieldCards>k__BackingField")
                            if (
                                deck is not None
                                and life is not None
                                and hptr
                                and fptr
                                and 0 <= deck <= 60
                                and 0 <= life <= 99
                            ):
                                # 二次用完整 MPO 解析器核验，彻底过滤 FieldInfo.owner 等伪命中指针
                                parsed = self._read_mpo_player(cand, is_opponent=False)
                                if parsed is not None:
                                    candidates.append((int(turn or 0), len(parsed.hand), int(life), cand))
                        pos = buf.find(pat, pos + (8 if cand % 8 == 0 else (8 - (cand % 8))))
                off += ln if ln <= 64 or off + ln >= size else ln - 64
            if len(candidates) >= 16:
                break

        if not candidates:
            return False
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        self.me_mpo_address = candidates[0][3]
        if len(candidates) >= 2 and candidates[1][3] != self.me_mpo_address:
            self.opp_mpo_address = candidates[1][3]
        else:
            self.opp_mpo_address = None
        return True

    def attach_any(
        self,
        root_address: int | None = None,
        *,
        me_mpo_address: int | None = None,
        opp_mpo_address: int | None = None,
    ) -> ClientSession | None:
        """按顺序自动探测国际服 ShadowverseWB 或国服 MuMu 高清版并以只读权限附着。"""
        procs = enumerate_processes()
        profiles = self.schema.get("profiles") or {}
        candidates = [
            (
                "steam_intl",
                profiles.get("steam_intl", {}).get(
                    "process_names", ["ShadowverseWB.exe"]
                ),
            ),
            (
                "cn_mumu",
                profiles.get("cn_mumu", {}).get(
                    "process_names", ["MuMu模拟器x影之诗高清版.exe"]
                ),
            ),
            (
                "mumu_android",
                profiles.get("mumu_android", {}).get(
                    "process_names", ["MuMuVMMHeadless.exe", "MuMuNxDevice.exe"]
                ),
            ),
        ]
        by_lower = {name.lower(): (pid, name) for pid, name in procs}
        for profile_name, names in candidates:
            for pname in names:
                hit = by_lower.get(pname.lower())
                if hit is None:
                    continue
                pid, actual_name = hit
                host_backend: MemoryBackend = Win32ReadProcessMemoryBackend(pid)
                backend: MemoryBackend = host_backend
                if profile_name == "mumu_android":
                    try:
                        from svwb_ai.observer.vm_guest import (
                            GuestPhysicalMemory,
                            MuMuVmGuestMemoryBackend,
                            discover_pml4_candidates,
                            find_primary_guest_ram_segments,
                        )

                        segs = find_primary_guest_ram_segments(
                            host_backend.readable_ranges(heap=True, include_mapped=True)
                        )
                        if not segs:
                            host_backend.close()
                            continue
                        gram = GuestPhysicalMemory(host_backend, segs)
                        cands = discover_pml4_candidates(gram, max_scan_bytes=256 * 1024 * 1024)
                        if not cands:
                            host_backend.close()
                            continue
                        # 遍历显著簇候选 CR3 探测 IL2CPP/Unity 特征，严禁盲取 cands[0] 误绑安卓系统进程
                        sig_needles = (
                            b"\x00BattleViewServerData\x00",
                            b"\x00BattleStatePlayerMpo\x00",
                            b"\x00Il2CppClass\x00",
                            b"UnityPlayer",
                        )
                        chosen_vm: MemoryBackend | None = None
                        probe_pool = [c for c in cands if c.significant][:16] or cands[:8]
                        for cand in probe_pool:
                            vm_try = MuMuVmGuestMemoryBackend(host_backend, gram, cand.cr3_gpa)
                            vranges = vm_try.readable_ranges(heap=True, max_regions=256)
                            budget_probe = 16 * 1024 * 1024
                            matched_sig = False
                            for vbase, vsize in vranges:
                                if budget_probe <= 0:
                                    break
                                take = min(vsize, 1024 * 1024, budget_probe)
                                chunk = vm_try.read_mem(vbase, take)
                                budget_probe -= take
                                if chunk and any(nd in chunk for nd in sig_needles):
                                    matched_sig = True
                                    break
                            if matched_sig:
                                chosen_vm = vm_try
                                break
                        if chosen_vm is None:
                            host_backend.close()
                            continue
                        backend = chosen_vm
                    except Exception:
                        host_backend.close()
                        continue
                self.backend = backend
                self.client_profile = profile_name
                self.inspector = Il2CppInspector(backend)
                self.dynamic_reader = DynamicIl2CppReader(backend)
                self.battle_view_server_data_address = None
                self._dynamic_me_mpo_address = None
                self._dynamic_opp_mpo_address = None
                self._ended_battle_views.clear()
                self.last_error = None
                self.deck_cache.mark_new_session()
                if root_address is not None:
                    self.root_address = root_address
                if me_mpo_address is not None:
                    self.me_mpo_address = me_mpo_address
                if opp_mpo_address is not None:
                    self.opp_mpo_address = opp_mpo_address
                self.session = ClientSession(
                    profile=profile_name,
                    pid=pid,
                    process_name=actual_name,
                    process_identity=backend.process_identity(),
                    backend=backend,
                )
                return self.session
        return None

    def read_frame(self) -> RawBattleFrame | None:
        if self.backend is None or self.inspector is None:
            return None
        if not self.backend.is_alive():
            return None
        if self.session is not None:
            if self.backend.process_identity() != self.session.process_identity:
                return None

        try:
            if (
                self.battle_view_server_data_address
                and self.dynamic_reader is not None
            ):
                # 命中动态反射路径时严禁在失败/撕裂帧时回退旧读取器，避免错把 _players 当旧结构解析
                return self._read_battle_view_server_data_frame()
            if self.client_profile == "steam_intl":
                return self._read_steam_frame()
            return self._read_cn_mumu_frame()
        except LayoutError as exc:
            self.last_error = f"LayoutError: {exc}"
            return None
        except (OSError, ValueError, TypeError, struct.error, ReflectionError):
            return None

    def _dict_to_player_snapshot(self, state: BattlePlayerStateDict) -> RawPlayerSnapshot:
        hand = [
            RawHandCard(
                unique_id=int(c["unique_id"]),
                card_id=int(c["card_id"]),
                cost=c.get("cost"),
                spellboost=c.get("spellboost"),
                has_spellboost=c.get("has_spellboost"),
                is_open_opponent=bool(c.get("is_open_opponent", False)),
            )
            for c in state.get("hand", ())
        ]
        field_cards: list[RawFieldCard] = []
        for fc in state.get("field", ()):
            ctype_id = int(fc.get("card_type", 0))
            countdown = fc.get("countdown")
            atk = max(0, int(fc.get("atk", 0)))
            hp = int(fc.get("life", 0))
            is_amulet = bool(
                fc.get("is_earth_sigil")
                or ctype_id in (3, 4)
                or (countdown is not None and countdown > 0 and atk == 0 and hp == 0)
            )
            evolve_state = int(fc.get("evolve_state", 0))
            field_cards.append(
                RawFieldCard(
                    unique_id=int(fc["unique_id"]),
                    card_id=int(fc["card_id"]),
                    atk=atk,
                    hp=hp,
                    max_hp=fc.get("max_life"),
                    card_type="amulet" if is_amulet else "unit",
                    evolved=evolve_state >= 1,
                    super_evolved=evolve_state >= 2,
                    countdown=countdown,
                    stack=int(fc.get("stack", 0)),
                    evidence=int(fc.get("evidence", 0)),
                    keywords=list(fc.get("keywords", ())),
                )
            )
        played = list(state.get("played_card_ids", ()))
        destroyed = list(state.get("destroyed_card_ids", ()))
        raw_cls = int(state.get("class_id", 0))
        cls_id = (
            raw_cls
            if 1 <= raw_cls <= 7
            else self._infer_class_id_from_cards(hand, field_cards, played)
        )
        return RawPlayerSnapshot(
            class_id=cls_id,
            hp=int(state.get("life", 20)),
            max_hp=int(state.get("max_life", 20)),
            pp=int(state.get("pp", 0)),
            max_pp=int(state.get("max_pp", 0)),
            evo=int(state.get("ep", 0)),
            max_evo=int(state.get("max_ep", 2)),
            super_evo=int(state.get("sep", 0)),
            max_super_evo=int(state.get("max_sep", 2)),
            extra_pp=int(state.get("extra_pp", 0)),
            extra_pp_state=int(state.get("extra_pp_state", 0)),
            is_used_extra_pp_this_turn=bool(state.get("is_used_extra_pp_this_turn", False)),
            deck_count=int(state.get("deck_count", 0)),
            cemetery_count=int(state.get("cemetery_count", 0)),
            rally=int(state.get("rally", 0)),
            evolve_count=int(state.get("evolve_count", 0)),
            manual_evolve_count=int(state.get("manual_evolve_count", 0)),
            is_evolved_this_turn=bool(state.get("is_evolved_this_turn", False)),
            play_count=int(state.get("play_count", 0)),
            is_first_side=bool(state.get("is_first_side", False)),
            is_end_mulligan=bool(state.get("is_end_mulligan", False)),
            hand_hidden=int(state.get("hand_hidden", 0)),
            hand=hand,
            field=field_cards,
            played_card_ids=played,
            destroyed_card_ids=destroyed,
        )

    def _read_battle_view_server_data_frame(self) -> RawBattleFrame | None:
        assert self.dynamic_reader is not None and self.backend is not None
        view = self.battle_view_server_data_address
        if not view:
            return None
        arr, me_ptr, opp_ptr = self.dynamic_reader.read_battle_players(view)
        self._dynamic_me_mpo_address = me_ptr
        self._dynamic_opp_mpo_address = opp_ptr or None

        view_meta = self.dynamic_reader.read_battle_view_meta(view)
        me_state = self.dynamic_reader.read_battle_state(me_ptr, is_opponent=False)
        opp_state = (
            self.dynamic_reader.read_battle_state(opp_ptr, is_opponent=True)
            if opp_ptr
            else None
        )
        # 防撕裂：读取完成后确认 _players 数组指针未在读盘期间切换
        if self.dynamic_reader.read_battle_players(view)[0] != arr:
            return None

        me_snap = self._dict_to_player_snapshot(me_state)
        can_atk_field = view_meta.get("can_attack_field_uids")
        can_atk_leader = view_meta.get("can_attack_leader_uids")
        attacked_uids = view_meta.get("attacked_uids")
        for fc in me_snap.field:
            if attacked_uids is not None and fc.unique_id in attacked_uids:
                fc.attacked = True
            if can_atk_field is not None or can_atk_leader is not None:
                cf = can_atk_field or set()
                cl = can_atk_leader or set()
                fc.can_attack = (fc.unique_id in cf) or (fc.unique_id in cl)
                fc.leader_attack = fc.unique_id in cl
        opp_snap = (
            self._dict_to_player_snapshot(opp_state)
            if opp_state is not None
            else RawPlayerSnapshot()
        )
        me_turn = max(0, int(me_state.get("turn", 0)))
        opp_turn = max(0, int(opp_state.get("turn", 0))) if opp_state is not None else -1

        # 回合归属判定：显式字段 -> 可操作动作列表 -> 双方回合数奇偶 -> 无法确认时严禁伪造 True
        turn_owner: bool | None = view_meta.get("is_my_turn")
        if turn_owner is None:
            turn_owner = me_state.get("is_my_turn")
        if turn_owner is None and view_meta.get("has_actionable"):
            turn_owner = True
        if turn_owner is None and opp_state is not None and (me_turn > 0 or opp_turn > 0):
            if me_snap.is_first_side:
                turn_owner = me_turn > opp_turn
            else:
                turn_owner = me_turn > 0 and me_turn >= opp_turn

        is_awaiting_choice = bool(
            view_meta.get("is_awaiting_choice") or me_state.get("is_awaiting_choice")
        )

        raw_result = me_state.get("result")
        result_code = (
            int(raw_result)
            if isinstance(raw_result, int) and not isinstance(raw_result, bool)
            else 0
        )
        me_result: BattleResultCode | None = (
            1 if result_code == 1 else (2 if result_code == 2 else None)
        )
        if result_code != 0 or me_snap.hp <= 0 or opp_snap.hp <= 0:
            phase = "ended"
            is_my_turn = False
            self._ended_battle_views.add((view, arr))
        elif not me_snap.is_end_mulligan:
            phase = "mulligan"
            is_my_turn = True
        elif turn_owner is True:
            phase = "main"
            is_my_turn = True
        elif turn_owner is False:
            phase = "opponent"
            is_my_turn = False
        else:
            # 无法确认当前是否己方回合时降级为 unknown + is_my_turn=False，杜绝对手回合误出牌
            phase = "unknown"
            is_my_turn = False

        self.last_error = None
        return RawBattleFrame(
            client_profile=self.client_profile,
            timestamp_ms=int(time.time() * 1000),
            turn=me_turn,
            first=0 if me_snap.is_first_side else 1,
            phase=phase,
            is_my_turn=is_my_turn,
            is_awaiting_choice=is_awaiting_choice,
            me=me_snap,
            opp=opp_snap,
            process_identity=self.backend.process_identity(),
            me_result=me_result,
        )

    def read_lobby_decks(
        self,
        *,
        master: MasterMemoryReader | None = None,
        update_cache: bool = True,
    ) -> list[RawDeckInfo]:
        """零 OCR 读取大厅 `DeckInfoList` -> `DeckInfo` 卡组并自动写入本地卡组缓存。"""
        if (
            self.backend is None
            or self.dynamic_reader is None
            or not self.backend.is_alive()
        ):
            return []
        base_map = master.card_base_map() if master is not None else {}
        hash_map = master.card_hash_map() if master is not None else None
        base_of = (lambda cid: base_map.get(cid, cid)) if base_map else None
        decks = self.dynamic_reader.read_decks(base_of=base_of, hash_of=hash_map)
        if update_cache and decks:
            self.deck_cache.update(decks)
        return decks

    def read_daily_missions(
        self,
        master: MasterMemoryReader | None = None,
    ) -> list[RawMissionItem]:
        """零 OCR 读取运行期每日/限时任务列表（`MissionSection` + `DailyMissionElementView`）。"""
        if (
            self.backend is None
            or self.dynamic_reader is None
            or not self.backend.is_alive()
        ):
            return []
        return self.dynamic_reader.read_missions(master=master)

    def read_victory_chest(self) -> RawVictoryChestState:
        """零 OCR 读取运行期 `VictoryRewardCampaign`（排位宝箱 / 获胜奖励）状态。"""
        if (
            self.backend is None
            or self.dynamic_reader is None
            or not self.backend.is_alive()
        ):
            return RawVictoryChestState(campaign_active=False)
        return self.dynamic_reader.read_victory_chest()

    def identify_active_deck(
        self,
        hands: Sequence[Any],
        seen: set[int],
        uids: Mapping[int, int] | None = None,
    ) -> tuple[RawDeckInfo | None, list[RawDeckInfo]]:
        """利用已缓存大厅卡组 + UID 顺序/手牌自动识别当前出战卡组。"""
        return self.deck_cache.identify_active_deck(hands, seen, uids)

    # ---- Steam International Client (BattleView / BattlePlayerViewOppo / HandCardView) ----

    def _read_steam_frame(self) -> RawBattleFrame | None:
        ins = self.inspector
        assert ins is not None and self.backend is not None
        view = self.root_address
        if not view or not ins.instance_of(view, "BattleView"):
            return None

        ally = ins.read_ptr_field(view, "_allyPlayer")
        oppo = ins.read_ptr_field(view, "_oppoPlayer")
        if not ally or not oppo:
            return None
        if not ins.instance_of(oppo, "BattlePlayerViewOppo"):
            return None

        ended = any(
            bool(ins.read_bool_field(view, f))
            for f in (
                "IsReceivedResponseBattleEnd",
                "_isRetired",
                "_isFinishResultCutin",
            )
        )
        mulligan_done = ins.read_bool_field(view, "<IsFinishedMulligan>k__BackingField")
        if mulligan_done is None:
            return None

        turn = ins.read_i32_field(view, "_turn")
        is_my_turn = ins.read_bool_field(view, "_isMyTurn")
        is_first = ins.read_bool_field(view, "_isFirst")
        is_awaiting_choice = bool(ins.read_bool_field(view, "_isAwaitingChoice"))

        if ended:
            phase = "ended"
        elif not mulligan_done:
            phase = "mulligan"
        elif is_my_turn is False:
            phase = "opponent"
        else:
            phase = "main"

        me_snap = self._read_steam_player(ally, is_opponent=False)
        opp_snap = self._read_steam_player(oppo, is_opponent=True)
        if me_snap is None or opp_snap is None:
            return None

        return RawBattleFrame(
            client_profile="steam_intl",
            timestamp_ms=int(time.time() * 1000),
            turn=max(0, int(turn or 0)),
            first=0 if (is_first is None or is_first) else 1,
            phase=phase,
            is_my_turn=bool(is_my_turn if is_my_turn is not None else True),
            is_awaiting_choice=is_awaiting_choice,
            me=me_snap,
            opp=opp_snap,
            process_identity=self.backend.process_identity(),
        )

    def _read_steam_player(
        self, player_addr: int, *, is_opponent: bool
    ) -> RawPlayerSnapshot | None:
        ins = self.inspector
        assert ins is not None and self.backend is not None

        hidden_count = 0
        seen_uids: set[int] = set()

        def parse_hand_card(
            card_addr: int, checks: list[tuple[int, bytes]]
        ) -> RawHandCard | None:
            nonlocal hidden_count
            if not ins.instance_of(card_addr, "HandCardView"):
                return None

            if is_opponent:
                open_slot = ins.member(card_addr, "<IsOpenOpponentHand>k__BackingField")
                flag = self.backend.read_mem(open_slot, 1) if open_slot else None
                if flag not in (b"\x00", b"\x01"):
                    return None
                checks.append((open_slot, flag))
                if flag != b"\x01":
                    # 合规红线：未公开的对手手牌严禁读取 CardId 与 UniqueId
                    hidden_count += 1
                    return RawHandCard(unique_id=-1, card_id=0, is_open_opponent=False)

            uid_slot = ins.member(card_addr, "<UniqueId>k__BackingField")
            cid_slot = ins.member(card_addr, "<CardId>k__BackingField")
            uid = self.backend.read_i32(uid_slot) if uid_slot else None
            cid = self.backend.read_i32(cid_slot) if cid_slot else None
            if (
                uid is None
                or uid <= 0
                or cid is None
                or not _MIN_CARD_ID <= cid <= _MAX_CARD_ID
            ):
                return None
            if uid in seen_uids:
                return None
            seen_uids.add(uid)
            checks.append((uid_slot, struct.pack("<i", uid)))
            checks.append((cid_slot, struct.pack("<i", cid)))
            cost = ins.read_i32_field(card_addr, "<Cost>k__BackingField")
            return RawHandCard(
                unique_id=uid,
                card_id=cid,
                cost=cost,
                is_open_opponent=is_opponent,
            )

        raw_hand = ins.read_verified_object_list(
            player_addr, "_handCards", parse_hand_card, max_count=10
        )
        if raw_hand is None:
            return None
        visible_hand = [
            c for c in raw_hand if not (is_opponent and not c.is_open_opponent)
        ]

        field_cards = self._read_steam_field(player_addr)
        if field_cards is None:
            return None

        hp = ins.read_i32_field(player_addr, "_life")
        pp = ins.read_i32_field(player_addr, "_pp")
        max_pp = ins.read_i32_field(player_addr, "_maxPp")
        ep = ins.read_i32_field(player_addr, "_ep")
        sep = ins.read_i32_field(player_addr, "_sep")
        deck_count = ins.read_i32_field(player_addr, "_deckCount")
        cemetery_count = ins.read_i32_field(player_addr, "_cemeteryCount")
        class_id = ins.read_i32_field(player_addr, "_classId")

        return RawPlayerSnapshot(
            class_id=int(class_id or 0),
            hp=int(hp if hp is not None else 20),
            max_hp=20,
            pp=int(pp or 0),
            max_pp=int(max_pp or 0),
            evo=int(ep if ep is not None else 2),
            super_evo=int(sep if sep is not None else 2),
            deck_count=int(deck_count if deck_count is not None else 40),
            cemetery_count=int(cemetery_count or 0),
            hand_hidden=hidden_count,
            hand=visible_hand,
            field=field_cards,
        )

    def _read_steam_field(self, player_addr: int) -> list[RawFieldCard] | None:
        ins = self.inspector
        assert ins is not None and self.backend is not None
        seen_uids: set[int] = set()

        def parse_field_card(
            card_addr: int, checks: list[tuple[int, bytes]]
        ) -> RawFieldCard | None:
            cname = ins.class_name(card_addr)
            if cname not in ("FieldUnitView", "FieldAmuletView"):
                return None
            uid_slot = ins.member(card_addr, "<UniqueId>k__BackingField")
            cid_slot = ins.member(card_addr, "<CardId>k__BackingField")
            uid = self.backend.read_i32(uid_slot) if uid_slot else None
            cid = self.backend.read_i32(cid_slot) if cid_slot else None
            if (
                uid is None
                or uid <= 0
                or cid is None
                or not _MIN_CARD_ID <= cid <= _MAX_CARD_ID
            ):
                return None
            if uid in seen_uids:
                return None
            seen_uids.add(uid)
            checks.append((uid_slot, struct.pack("<i", uid)))
            checks.append((cid_slot, struct.pack("<i", cid)))
            if cname == "FieldUnitView":
                atk = ins.read_i32_field(card_addr, "<Atk>k__BackingField") or 0
                hp = ins.read_i32_field(card_addr, "<Life>k__BackingField") or 1
                max_hp = ins.read_i32_field(card_addr, "<MaxLife>k__BackingField")
                return RawFieldCard(
                    unique_id=uid,
                    card_id=cid,
                    atk=max(0, atk),
                    hp=hp,
                    max_hp=max_hp,
                    card_type="unit",
                )
            countdown = ins.read_i32_field(card_addr, "<Countdown>k__BackingField")
            stack = ins.read_i32_field(card_addr, "<Stack>k__BackingField") or 0
            evidence = ins.read_i32_field(card_addr, "<Evidence>k__BackingField") or 0
            return RawFieldCard(
                unique_id=uid,
                card_id=cid,
                card_type="amulet",
                countdown=countdown,
                stack=stack,
                evidence=evidence,
            )

        return ins.read_verified_object_list(
            player_addr, "_fieldCards", parse_field_card, max_count=10
        )

    # ---- CN MuMu Client (BattleManagerBase + BattleStatePlayerMpo / BattlePlayerView) ----

    def _read_cn_mumu_frame(self) -> RawBattleFrame | None:
        ins = self.inspector
        assert ins is not None and self.backend is not None

        me_mpo = self.me_mpo_address
        opp_mpo = self.opp_mpo_address
        is_awaiting_choice = False
        is_animating = False
        is_my_turn = True
        mulligan_done = True
        is_retired = False
        is_first = True

        if self.root_address and ins.instance_of(
            self.root_address, "BattleManagerBase"
        ):
            bm = self.root_address
            mull_flag = ins.read_bool_field(bm, "<IsMulliganEnd>k__BackingField")
            if mull_flag is not None:
                mulligan_done = mull_flag
            retire_flag = ins.read_bool_field(bm, "<IsPlayerRetire>k__BackingField")
            if retire_flag is not None:
                is_retired = retire_flag
            turn_end_flag = ins.read_bool_field(bm, "<IsTurnEnd>k__BackingField")
            if turn_end_flag is True:
                is_my_turn = False
            first_flag = ins.read_bool_field(bm, "IsFirst")
            if first_flag is not None:
                is_first = first_flag
            battle_player = ins.read_ptr_field(bm, "BattlePlayer")
            if battle_player:
                pview = ins.read_ptr_field(
                    battle_player, "<PlayerBattleView>k__BackingField"
                )
                if pview:
                    selecting = ins.read_bool_field(
                        pview, "<IsSelecting>k__BackingField"
                    )
                    if selecting:
                        is_awaiting_choice = True
                    now_turn_end = ins.read_bool_field(
                        pview, "<IsNowTurnEnd>k__BackingField"
                    )
                    if now_turn_end is True:
                        is_my_turn = False
                    if ins.read_ptr_field(pview, "<CardMoveEffect>k__BackingField") or ins.read_bool_field(
                        pview, "<IsEvolutionVfx>k__BackingField"
                    ):
                        is_animating = True
                if not me_mpo:
                    for fname in ("BattlePlayerState", "BattlePlayer"):
                        cand = ins.read_ptr_field(bm, fname)
                        if cand and ins.instance_of(cand, "BattleStatePlayerMpo"):
                            me_mpo = cand
                            break
                if not opp_mpo:
                    for fname in ("BattleEnemyState", "BattleEnemy"):
                        cand = ins.read_ptr_field(bm, fname)
                        if cand and ins.instance_of(cand, "BattleStatePlayerMpo"):
                            opp_mpo = cand
                            break

        if not me_mpo or not ins.instance_of(me_mpo, "BattleStatePlayerMpo"):
            return None

        me_snap = self._read_mpo_player(me_mpo, is_opponent=False)
        if me_snap is None:
            return None

        if opp_mpo and ins.instance_of(opp_mpo, "BattleStatePlayerMpo"):
            opp_snap = self._read_mpo_player(opp_mpo, is_opponent=True)
            if opp_snap is None:
                return None
        else:
            opp_snap = RawPlayerSnapshot()

        raw_res = ins.read_i32_field(me_mpo, "<Result>k__BackingField")
        me_result: BattleResultCode | None = (
            1 if raw_res == 1 else (2 if raw_res == 2 else None)
        )

        if is_retired or me_result is not None or me_snap.hp <= 0 or opp_snap.hp <= 0:
            phase = "ended"
        elif not mulligan_done or not me_snap.is_end_mulligan:
            phase = "mulligan"
        elif not is_my_turn:
            phase = "opponent"
        else:
            phase = "main"

        turn = ins.read_i32_field(me_mpo, "<Turn>k__BackingField") or 0
        first_side = me_snap.is_first_side if me_mpo else is_first
        return RawBattleFrame(
            client_profile="cn_mumu",
            timestamp_ms=int(time.time() * 1000),
            turn=max(0, int(turn)),
            first=0 if first_side else 1,
            phase=phase,
            is_my_turn=is_my_turn,
            is_awaiting_choice=is_awaiting_choice,
            me=me_snap,
            opp=opp_snap,
            process_identity=self.backend.process_identity(),
            is_animating=is_animating,
            me_result=me_result,
        )

    def _read_mpo_player(
        self, mpo_addr: int, *, is_opponent: bool
    ) -> RawPlayerSnapshot | None:
        ins = self.inspector
        assert ins is not None and self.backend is not None

        hidden_count = 0
        seen_hand_uids: set[int] = set()

        def parse_mpo_hand(
            card_addr: int, checks: list[tuple[int, bytes]]
        ) -> RawHandCard | None:
            nonlocal hidden_count
            if not ins.instance_of(card_addr, "BattleHandCardMpo"):
                return None
            if is_opponent:
                open_slot = ins.member(card_addr, "<IsOpenOpponentHand>k__BackingField")
                if not open_slot:
                    # 国服 BattleHandCardMpo 无 IsOpenOpponentHand 时默认视为隐藏，绝不读取未知手牌 ID
                    hidden_count += 1
                    return RawHandCard(unique_id=-1, card_id=0, is_open_opponent=False)
                flag = self.backend.read_mem(open_slot, 1)
                if flag not in (b"\x00", b"\x01"):
                    return None
                checks.append((open_slot, flag))
                if flag != b"\x01":
                    hidden_count += 1
                    return RawHandCard(unique_id=-1, card_id=0, is_open_opponent=False)

            uid_slot = ins.member(card_addr, "<UniqueId>k__BackingField")
            cid_slot = ins.member(card_addr, "<CardId>k__BackingField")
            uid = self.backend.read_i32(uid_slot) if uid_slot else None
            cid = self.backend.read_i32(cid_slot) if cid_slot else None
            if (
                uid is None
                or uid <= 0
                or cid is None
                or not _MIN_CARD_ID <= cid <= _MAX_CARD_ID
            ):
                return None
            if uid in seen_hand_uids:
                return None
            seen_hand_uids.add(uid)
            checks.append((uid_slot, struct.pack("<i", uid)))
            checks.append((cid_slot, struct.pack("<i", cid)))
            cost = ins.read_i32_field(card_addr, "<Cost>k__BackingField")
            sb = ins.read_i32_field(card_addr, "<SpellBoostCount>k__BackingField")
            has_sb = ins.read_bool_field(card_addr, "<HasSpellBoost>k__BackingField")
            return RawHandCard(
                unique_id=uid,
                card_id=cid,
                cost=cost,
                spellboost=sb,
                has_spellboost=has_sb,
                is_open_opponent=is_opponent,
            )

        raw_hand = ins.read_verified_object_list(
            mpo_addr,
            "<HandCards>k__BackingField",
            parse_mpo_hand,
            max_count=10,
        )
        if raw_hand is None:
            return None
        visible_hand = [
            c for c in raw_hand if not (is_opponent and not c.is_open_opponent)
        ]

        seen_field_uids: set[int] = set()

        def parse_mpo_field(
            card_addr: int, checks: list[tuple[int, bytes]]
        ) -> RawFieldCard | None:
            if not ins.instance_of(card_addr, "BattleFieldCardMpo"):
                return None
            uid_slot = ins.member(card_addr, "<UniqueId>k__BackingField")
            cid_slot = ins.member(card_addr, "<CardId>k__BackingField")
            uid = self.backend.read_i32(uid_slot) if uid_slot else None
            cid = self.backend.read_i32(cid_slot) if cid_slot else None
            if (
                uid is None
                or uid <= 0
                or cid is None
                or not _MIN_CARD_ID <= cid <= _MAX_CARD_ID
            ):
                return None
            if uid in seen_field_uids:
                return None
            seen_field_uids.add(uid)
            checks.append((uid_slot, struct.pack("<i", uid)))
            checks.append((cid_slot, struct.pack("<i", cid)))

            atk = ins.read_i32_field(card_addr, "<Atk>k__BackingField") or 0
            hp = ins.read_i32_field(card_addr, "<Life>k__BackingField") or 0
            max_hp = ins.read_i32_field(card_addr, "<MaxLife>k__BackingField")
            ctype_id = ins.read_i32_field(card_addr, "<CardType>k__BackingField")
            countdown = ins.read_i32_field(card_addr, "<Countdown>k__BackingField")
            stack = ins.read_i32_field(card_addr, "<Stack>k__BackingField") or 0
            evidence = ins.read_i32_field(card_addr, "<Evidence>k__BackingField") or 0
            evolve_state = ins.read_i32_field(card_addr, "<EvolveState>k__BackingField") or 0
            is_amulet = bool(
                ins.read_bool_field(card_addr, "<IsEarthSigil>k__BackingField")
                or (ctype_id in (3, 4))
                or (countdown is not None and countdown > 0 and atk == 0 and hp == 0)
            )
            return RawFieldCard(
                unique_id=uid,
                card_id=cid,
                atk=max(0, atk),
                hp=hp,
                max_hp=max_hp,
                card_type="amulet" if is_amulet else "unit",
                evolved=evolve_state >= 1,
                super_evolved=evolve_state >= 2,
                countdown=countdown,
                stack=stack,
                evidence=evidence,
            )

        field_cards = ins.read_verified_object_list(
            mpo_addr,
            "<FieldCards>k__BackingField",
            parse_mpo_field,
            max_count=10,
        )
        if field_cards is None:
            return None

        played_ids = ins.read_verified_i32_list(
            mpo_addr, "<PlayedCardIds>k__BackingField"
        )
        destroyed_ids = ins.read_verified_i32_list(
            mpo_addr, "<DestroyedCardIds>k__BackingField"
        )
        if played_ids is None or destroyed_ids is None:
            return None

        raw_hp = ins.read_i32_field(mpo_addr, "<Life>k__BackingField")
        raw_max_hp = ins.read_i32_field(mpo_addr, "<MaxLife>k__BackingField")
        raw_ep = ins.read_i32_field(mpo_addr, "<EP>k__BackingField")
        raw_max_ep = ins.read_i32_field(mpo_addr, "<MaxEP>k__BackingField")
        raw_sep = ins.read_i32_field(mpo_addr, "<SEP>k__BackingField")
        raw_max_sep = ins.read_i32_field(mpo_addr, "<MaxSEP>k__BackingField")
        valid_played = [c for c in played_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID]
        valid_destroyed = [c for c in destroyed_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID]
        raw_cls = ins.read_i32_field(mpo_addr, "_classId")
        inferred_cls = (
            int(raw_cls)
            if raw_cls is not None and 1 <= int(raw_cls) <= 7
            else self._infer_class_id_from_cards(visible_hand, field_cards, valid_played)
        )

        return RawPlayerSnapshot(
            class_id=inferred_cls,
            hp=int(raw_hp) if raw_hp is not None else 20,
            max_hp=int(raw_max_hp) if raw_max_hp is not None else 20,
            pp=int(ins.read_i32_field(mpo_addr, "<PP>k__BackingField") or 0),
            max_pp=int(ins.read_i32_field(mpo_addr, "<MaxPP>k__BackingField") or 0),
            evo=int(raw_ep) if raw_ep is not None else 0,
            max_evo=int(raw_max_ep) if raw_max_ep is not None else 2,
            super_evo=int(raw_sep) if raw_sep is not None else 0,
            max_super_evo=int(raw_max_sep) if raw_max_sep is not None else 2,
            extra_pp=int(ins.read_i32_field(mpo_addr, "<ExtraPP>k__BackingField") or 0),
            extra_pp_state=int(
                ins.read_i32_field(mpo_addr, "<ExtraPPState>k__BackingField") or 0
            ),
            is_used_extra_pp_this_turn=bool(
                ins.read_bool_field(
                    mpo_addr, "<IsUsedExtraPPThisTurn>k__BackingField"
                )
            ),
            deck_count=int(
                ins.read_i32_field(mpo_addr, "<DeckCount>k__BackingField") or 0
            ),
            cemetery_count=int(
                ins.read_i32_field(mpo_addr, "<CemeteryCount>k__BackingField") or 0
            ),
            rally=int(ins.read_i32_field(mpo_addr, "<Rally>k__BackingField") or 0),
            evolve_count=int(
                ins.read_i32_field(mpo_addr, "<EvolveCount>k__BackingField") or 0
            ),
            manual_evolve_count=int(
                ins.read_i32_field(mpo_addr, "<ManualEvolveCount>k__BackingField")
                or 0
            ),
            is_evolved_this_turn=bool(
                ins.read_bool_field(mpo_addr, "<IsEvolvedThisTurn>k__BackingField")
            ),
            play_count=int(
                ins.read_i32_field(mpo_addr, "<PlayCount>k__BackingField") or 0
            ),
            is_first_side=bool(
                ins.read_bool_field(mpo_addr, "<IsFirstSide>k__BackingField")
            ),
            is_end_mulligan=bool(
                ins.read_bool_field(mpo_addr, "<IsEndMulligan>k__BackingField")
            ),
            hand_hidden=hidden_count,
            hand=visible_hand,
            field=field_cards,
            played_card_ids=valid_played,
            destroyed_card_ids=valid_destroyed,
        )
