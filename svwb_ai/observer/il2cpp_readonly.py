"""双端零注入外部只读内存感知器（仅 OpenProcess VM_READ + ReadProcessMemory）。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import struct
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = _REPO_ROOT / "data" / "il2cpp_schema.json"

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
MEM_COMMIT = 0x1000
MEM_PRIVATE = 0x20000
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

    def readable_ranges(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        addr = 0
        mbi = _MEMORY_BASIC_INFORMATION()
        while addr < 0x7FFFFFFFFFFF:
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
            if (
                mbi.State == MEM_COMMIT
                and (mbi.Protect & 0xFF) in PAGE_READABLE
                and int(mbi.Type) == MEM_PRIVATE
            ):
                out.append((base, size))
            addr = base + size
            if len(out) > 4096:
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
    ) -> None:
        self.backend = backend
        self.client_profile = client_profile
        self.root_address = root_address
        self.me_mpo_address = me_mpo_address
        self.opp_mpo_address = opp_mpo_address
        self.schema = _load_schema(schema_path)
        self.inspector = Il2CppInspector(backend) if backend is not None else None
        self.session: ClientSession | None = None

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
        ]
        by_lower = {name.lower(): (pid, name) for pid, name in procs}
        for profile_name, names in candidates:
            for pname in names:
                hit = by_lower.get(pname.lower())
                if hit is None:
                    continue
                pid, actual_name = hit
                backend = Win32ReadProcessMemoryBackend(pid)
                self.backend = backend
                self.client_profile = profile_name
                self.inspector = Il2CppInspector(backend)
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
            if self.client_profile == "steam_intl":
                return self._read_steam_frame()
            return self._read_cn_mumu_frame()
        except (OSError, ValueError, TypeError, struct.error):
            return None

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
                if not me_mpo:
                    cand = ins.read_ptr_field(bm, "BattlePlayerState")
                    if cand and ins.instance_of(cand, "BattleStatePlayerMpo"):
                        me_mpo = cand
                if not opp_mpo:
                    cand = ins.read_ptr_field(bm, "BattleEnemyState")
                    if cand and ins.instance_of(cand, "BattleStatePlayerMpo"):
                        opp_mpo = cand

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

        if is_retired:
            phase = "ended"
        elif not mulligan_done or not me_snap.is_end_mulligan:
            phase = "mulligan"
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
            is_my_turn=True,
            is_awaiting_choice=is_awaiting_choice,
            me=me_snap,
            opp=opp_snap,
            process_identity=self.backend.process_identity(),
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

        return RawPlayerSnapshot(
            hp=int(ins.read_i32_field(mpo_addr, "<Life>k__BackingField") or 20),
            max_hp=int(ins.read_i32_field(mpo_addr, "<MaxLife>k__BackingField") or 20),
            pp=int(ins.read_i32_field(mpo_addr, "<PP>k__BackingField") or 0),
            max_pp=int(ins.read_i32_field(mpo_addr, "<MaxPP>k__BackingField") or 0),
            evo=int(ins.read_i32_field(mpo_addr, "<EP>k__BackingField") or 0),
            max_evo=int(ins.read_i32_field(mpo_addr, "<MaxEP>k__BackingField") or 2),
            super_evo=int(ins.read_i32_field(mpo_addr, "<SEP>k__BackingField") or 0),
            max_super_evo=int(
                ins.read_i32_field(mpo_addr, "<MaxSEP>k__BackingField") or 2
            ),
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
            played_card_ids=[c for c in played_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID],
            destroyed_card_ids=[
                c for c in destroyed_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID
            ],
        )
