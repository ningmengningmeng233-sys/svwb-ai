"""零注入动态 IL2CPP 反射引擎（双端通用 · NumPy 向量化扫描 + 空洞切分 + 卡组/任务/宝箱读取）。

核心机制完全基于外部只读 `MemoryBackend`（仅 `ReadProcessMemory`），不修改任何游戏文件、
不注入 DLL，并通过 `K_SELF == k and K_ELEM == k` 双指针验真消除伪类误判。
"""

from __future__ import annotations

import json
import logging
import os
import re
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, TypedDict

import numpy as np

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from svwb_ai.observer.il2cpp_readonly import MemoryBackend
    from svwb_ai.observer.master_memory import MasterMemoryReader


# ---------------------------------------------------------------------------
# Unity 2022.3.62f2 x64 Il2CppClass & Runtime Layout Constants
# ---------------------------------------------------------------------------

K_NAME = 0x10
K_NS = 0x18
K_ELEM = 0x40
K_PARENT = 0x58
K_SELF = 0x78
K_FIELDS = 0x80
K_HEAD = 0x88

FIELD_INFO_SIZE = 0x20  # <QQQi: name_ptr, type_ptr, parent_klass, offset
ARR_LEN = 0x18
ARR_DATA = 0x20
LIST_ITEMS = 0x10
LIST_SIZE = 0x18
READONLY_LIST = 0x10
STRING_LEN = 0x10
STRING_CHARS = 0x14

CHUNK_SIZE = 4 << 20  # 4 MB
PIECE_SIZE = 64 << 10  # 64 KB hole-splitting fallback

CPU_DECK_MODE = 127
PRESET_DECK_MODES = (90, 93)
MAX_STORED_OWN_DECKS = 60

CLS_BATTLE_VIEW_SERVER_DATA = "BattleViewServerData"
CLS_PLAYER_MPO = "BattleStatePlayerMpo"
CLS_HAND_CARD_MPO = "BattleHandCardMpo"
CLS_FIELD_CARD_MPO = "BattleFieldCardMpo"
CLS_DECK_INFO_LIST = "DeckInfoList"
CLS_DECK_INFO = "DeckInfo"
CLS_DECK_CARD_INFO = "DeckCardInfo"
CLS_MISSION_SECTION = "MissionSection"
CLS_MISSION_DATA = "MissionData"
CLS_MISSION_REWARD_DATA = "MissionRewardData"
CLS_CLIENT_MISSION_DATA = "ClientMissionData"
CLS_DAILY_MISSION_VIEW = "DailyMissionElementView"
CLS_VICTORY_REWARD_CAMPAIGN = "VictoryRewardCampaign"

_BACKING_FIELD_RE = re.compile(r"^<(\w+)>k__BackingField$")
_MIN_CARD_ID = 10_000_000
_MAX_CARD_ID = 99_999_999


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReflectionError(RuntimeError):
    """运行期外部只读内存反射失败（对象未就绪、短暂空洞或类不匹配）。"""


class LayoutError(ReflectionError):
    """目标类已找到但字段布局缺失或变更（游戏大版本更新改名）。"""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RawDeckInfo:
    deck_id: int
    name: str
    class_id: int
    deck_format_id: int
    cards: list[tuple[int, int]]
    order: list[int]
    is_own: bool
    deck_code: str = ""

    def card_counts(self) -> Counter[int]:
        return Counter(self.order)

    def key(self) -> str:
        counts = self.card_counts()
        return f"{self.class_id}." + ".".join(
            f"{cid}x{cnt}" for cid, cnt in sorted(counts.items())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "deck_id": self.deck_id,
            "name": self.name,
            "class_id": self.class_id,
            "deck_format_id": self.deck_format_id,
            "cards": [[int(cid), int(cnt)] for cid, cnt in self.cards],
            "order": [int(cid) for cid in self.order],
            "is_own": bool(self.is_own),
            "deck_code": self.deck_code,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawDeckInfo:
        order = [int(x) for x in data["order"]]
        raw_cards = data.get("cards")
        if raw_cards:
            cards = [(int(c[0]), int(c[1])) for c in raw_cards]
        else:
            counts = Counter(order)
            cards = sorted(counts.items())
        fmt = int(data.get("deck_format_id", data.get("mode", 1)))
        is_own = bool(data.get("is_own", fmt not in PRESET_DECK_MODES))
        return cls(
            deck_id=int(data.get("deck_id", data.get("id", 0))),
            name=str(data.get("name", "")),
            class_id=int(data.get("class_id", data.get("cls", 0))),
            deck_format_id=fmt,
            cards=cards,
            order=order,
            is_own=is_own,
            deck_code=str(data.get("deck_code", "")),
        )


@dataclass(slots=True)
class RawMissionItem:
    mission_id: int
    section_type: int
    achieve_condition: int
    status: int
    progress: int
    require: int
    reward_type: int = 0
    reward_detail_id: int = 0
    reward_number: int = 0
    is_limited: bool = False
    title: str = ""
    can_reroll: bool = False


@dataclass(slots=True)
class RawVictoryChestState:
    campaign_active: bool
    reward_count: int = 0
    box_number_text: str = ""
    daily_box_text: str = ""
    gold_box_text: str = ""


class RawHandCardDict(TypedDict):
    unique_id: int
    card_id: int
    cost: int | None
    atk: int | None
    life: int | None
    card_type: int | None
    base_card_id: int | None
    spellboost: int | None
    has_spellboost: bool | None
    is_open_opponent: bool


class RawFieldCardDict(TypedDict):
    unique_id: int
    card_id: int
    cost: int
    atk: int
    life: int
    max_life: int | None
    card_type: int
    countdown: int | None
    stack: int
    evidence: int
    evolve_state: int
    is_earth_sigil: bool
    keywords: list[str]


class BattleViewMetaDict(TypedDict, total=False):
    is_my_turn: bool | None
    is_awaiting_choice: bool
    has_actionable: bool
    can_attack_field_uids: set[int] | None
    can_attack_leader_uids: set[int] | None
    attacked_uids: set[int] | None


class BattlePlayerStateDict(TypedDict):
    deck_count: int
    turn: int
    is_first_side: bool
    is_end_mulligan: bool
    life: int
    max_life: int
    pp: int
    max_pp: int
    ep: int
    max_ep: int
    sep: int
    max_sep: int
    extra_pp: int
    extra_pp_state: int
    is_used_extra_pp_this_turn: bool
    cemetery_count: int
    rally: int
    evolve_count: int
    manual_evolve_count: int
    is_evolved_this_turn: bool
    play_count: int
    result: int
    class_id: int
    is_my_turn: bool | None
    is_awaiting_choice: bool
    hand: list[RawHandCardDict]
    hand_hidden: int
    field: list[RawFieldCardDict]
    played_card_ids: list[int]
    destroyed_card_ids: list[int]


# ---------------------------------------------------------------------------
# Field name normalization + Deck UID matching
# ---------------------------------------------------------------------------


def _norm_field(name: str) -> str:
    m = _BACKING_FIELD_RE.match(name)
    return (m.group(1) if m else name).lstrip("_").lower()


def deck_start(order: Sequence[int], uids: Mapping[int, int]) -> int | None:
    """检查对局中观测到的 `{unique_id: base_card_id}` 是否与卡组展开序列 `order` 连续编号对齐。

    SVWB 对局中每副牌按卡组顺序连续分配 UniqueId（如 3..42），衍生/token 卡牌分配在更后段。
    若对齐成功返回起始编号 `start`，否则返回 `None`。
    """
    n = len(order)
    if not n or not uids:
        return None

    ordered_uids = sorted(uids.items())
    u0, c0 = ordered_uids[0]

    # 距离首张手牌在牌库跨度内的所有 UID，大概率均来自本卡组，防止尾端单点巧合匹配
    near_count = sum(1 for u, _ in ordered_uids if u - u0 < n)
    min_matches = 2 if near_count >= 2 else 1

    best_start: int | None = None
    for idx, card_id in enumerate(order):
        if card_id != c0:
            continue
        start = u0 - idx
        if start < 0:
            continue
        end = start + n
        matched = 0
        ok = True
        for u, cid in ordered_uids:
            if start <= u < end:
                if order[u - start] != cid:
                    ok = False
                    break
                matched += 1
        if ok and matched >= min_matches:
            if best_start is None or start < best_start:
                best_start = start
    return best_start


def _extract_deck_meta(entry: RawDeckInfo | Mapping[str, Any]) -> tuple[list[int], Counter[int], bool, bool]:
    if isinstance(entry, RawDeckInfo):
        return entry.order, entry.card_counts(), entry.is_own, True
    order = list(entry.get("order") or ())
    raw_cards = entry.get("cards")
    if isinstance(raw_cards, Counter):
        cards = raw_cards
    elif isinstance(raw_cards, Mapping):
        cards = Counter({int(k): int(v) for k, v in raw_cards.items()})
    else:
        cards = Counter(order)
    own = bool(entry.get("own", entry.get("is_own", True)))
    now = bool(entry.get("now", True))
    return order, cards, own, now


def pick_deck(
    decks: Mapping[Any, RawDeckInfo | Mapping[str, Any]] | Sequence[RawDeckInfo],
    hands: Sequence[Counter[int]],
    seen: set[int],
    uids: Mapping[int, int] | None = None,
) -> tuple[Any | None, list[Any]]:
    """根据 UID 顺序 (`deck_start`) -> 换牌手牌集合 -> 已见牌重合度 -> 自组/当次优先 识别出战卡组。

    支持两种输入：
    - `Mapping[key, deck]`：返回 `(matched_key | None, ambiguous_keys)`
    - `Sequence[RawDeckInfo]`：返回 `(matched_deck | None, ambiguous_decks)`
    """
    if not decks:
        return None, []

    is_seq = not isinstance(decks, Mapping)
    if is_seq:
        items = list(enumerate(decks))
        meta = {i: _extract_deck_meta(d) for i, d in items}
        keys = [i for i, _ in items]
    else:
        meta = {k: _extract_deck_meta(d) for k, d in decks.items()}
        keys = list(decks.keys())

    # 1. 优先使用 UID 连续顺序精确识别
    uid_map = uids or {}
    left = [k for k in keys if deck_start(meta[k][0], uid_map) is not None] if uid_map else []

    # 2. 降级：开局手牌全包含 + 中途启动已见牌重合度 >= 60%
    if not left:
        left = [k for k in keys if not any(h - meta[k][1] for h in hands)]
        if not hands:
            left = [
                k
                for k in left
                if len(seen) >= 3 and len(seen & set(meta[k][1])) >= 0.6 * len(seen)
            ]
        if len(left) > 1 and seen:
            scores = {k: len(seen & set(meta[k][1])) for k in left}
            top = max(scores.values())
            left = [k for k in left if scores[k] == top]

    # 3. 偏好排序：自组卡组优于官方预设(90/93)，本次启动见过的优于历史缓存
    if len(left) > 1:
        own_only = [k for k in left if meta[k][2]]
        if own_only:
            left = own_only
    if len(left) > 1:
        now_only = [k for k in left if meta[k][3]]
        if now_only:
            left = now_only

    if is_seq:
        seq_decks = list(decks)  # type: ignore[arg-type]
        if len(left) == 1:
            return seq_decks[left[0]], []
        return None, [seq_decks[i] for i in left]

    return (left[0], []) if len(left) == 1 else (None, left)


# ---------------------------------------------------------------------------
# DeckTrackerCache
# ---------------------------------------------------------------------------


class DeckTrackerCache:
    """持久化大厅卡组缓存 + 对局中出战卡组自动识别（线程安全）。"""

    def __init__(self, store_path: str | Path | None = None) -> None:
        self.store_path: Path | None = Path(store_path) if store_path is not None else None
        self._lock = threading.RLock()
        self._decks: dict[str, RawDeckInfo] = {}
        self._now: dict[str, bool] = {}
        self._born: dict[str, int] = {}
        self._batch: int = 0
        if self.store_path is not None:
            self._load()

    def _load(self) -> None:
        assert self.store_path is not None
        with self._lock:
            if not self.store_path.is_file():
                return
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    return
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    if "deck_id" not in item and "id" not in item:
                        continue
                    deck = RawDeckInfo.from_dict(item)
                    if deck.deck_format_id == CPU_DECK_MODE or not (30 <= len(deck.order) <= 60):
                        continue
                    key = deck.key()
                    self._decks[key] = deck
                    self._now[key] = False
                    self._born[key] = 0
            except (OSError, ValueError, KeyError, TypeError) as exc:
                _LOGGER.warning("加载本地卡组缓存 %s 失败：%s", self.store_path, exc)

    def _save(self) -> None:
        if self.store_path is None:
            return
        with self._lock:
            try:
                self.store_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
                payload = [d.to_dict() for d in self._decks.values()]
                tmp.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                os.replace(tmp, self.store_path)
            except OSError as exc:
                _LOGGER.warning("保存本地卡组缓存 %s 失败：%s", self.store_path, exc)

    def mark_new_session(self) -> None:
        with self._lock:
            for k in list(self._now.keys()):
                self._now[k] = False

    def update(self, decks: Sequence[RawDeckInfo], *, active_key: str | None = None) -> int:
        """合入本轮大厅扫描到的卡组，剔除已被修改覆盖的旧卡组并按需原子落盘。返回新增/更新数量。"""
        with self._lock:
            self._batch += 1
            found: dict[str, RawDeckInfo] = {}
            for d in decks:
                if d.deck_format_id == CPU_DECK_MODE:
                    continue
                if not (30 <= len(d.order) <= 60):
                    continue
                key = d.key()
                if key not in found or (d.is_own and not found[key].is_own):
                    found[key] = d

            changed = 0
            for key, d in found.items():
                prev = self._decks.get(key)
                if prev is None or prev != d:
                    changed += 1
                self._decks.pop(key, None)
                self._decks[key] = d
                self._now[key] = True
                self._born.setdefault(key, self._batch)

            # 同一 (deck_format_id, deck_id) 的自组卡组被改卡后，只保留最新一批
            by_slot: dict[tuple[int, int], list[str]] = {}
            for k, d in self._decks.items():
                if d.is_own and d.deck_id > 0:
                    by_slot.setdefault((d.deck_format_id, d.deck_id), []).append(k)
            for keys_in_slot in by_slot.values():
                present = [k for k in keys_in_slot if k in found]
                if len(keys_in_slot) < 2 or not present:
                    continue
                top_born = max(self._born.get(k, 0) for k in present)
                for k in keys_in_slot:
                    if (k not in found or self._born.get(k, 0) < top_born) and k != active_key:
                        self._decks.pop(k, None)
                        self._now.pop(k, None)
                        self._born.pop(k, None)
                        changed += 1

            own_keys = [k for k, d in self._decks.items() if d.is_own]
            for old_k in own_keys[:-MAX_STORED_OWN_DECKS]:
                if old_k != active_key:
                    self._decks.pop(old_k, None)
                    self._now.pop(old_k, None)
                    self._born.pop(old_k, None)
                    changed += 1

            if changed:
                self._save()
            return changed

    def list_decks(self) -> list[RawDeckInfo]:
        with self._lock:
            return list(self._decks.values())

    def identify_active_deck(
        self,
        hands: Sequence[Counter[int]],
        seen: set[int],
        uids: Mapping[int, int] | None = None,
    ) -> tuple[RawDeckInfo | None, list[RawDeckInfo]]:
        with self._lock:
            table = {
                k: {
                    "order": d.order,
                    "cards": d.card_counts(),
                    "own": d.is_own,
                    "now": self._now.get(k, False),
                }
                for k, d in self._decks.items()
            }
            decks_copy = dict(self._decks)
        key, choices = pick_deck(table, hands, seen, uids)
        if key is not None:
            return decks_copy[key], []
        return None, [decks_copy[k] for k in choices]


# ---------------------------------------------------------------------------
# DynamicIl2CppReader
# ---------------------------------------------------------------------------


class DynamicIl2CppReader:
    """纯外部只读动态 IL2CPP 反射器：支持类发现、对象扫描、对局/卡组/任务/宝箱读取。"""

    def __init__(
        self,
        backend: MemoryBackend,
        stop_fn: Callable[[], bool] | None = None,
        *,
        chunk_size: int = CHUNK_SIZE,
        piece_size: int = PIECE_SIZE,
        yield_sleep: float = 0.0,
    ) -> None:
        self.backend = backend
        self.stop_fn = stop_fn or (lambda: False)
        self.chunk_size = max(4096, int(chunk_size))
        self.piece_size = max(256, int(piece_size))
        self.yield_sleep = max(0.0, float(yield_sleep))

        self.klass: dict[str, int] = {}
        self.fld: dict[int, dict[str, int]] = {}
        self.kname: dict[int, str] = {}
        self.managed: dict[tuple[int, int], bool] = {}
        self.str_klass: int = 0
        self.str_names: set[int] = set()
        self.strings: dict[str, set[int]] = {}
        self.whole: set[str] = set()
        self.lost: dict[str, int] = {}
        self.full_scanned: bool = False
        self.passes: int = 0
        self.holes: int = 0
        self.cost: dict[str, Any] = {}
        self.known_views: dict[int, int] = {}  # view_addr -> last _players array ptr
        self.active_view: int | None = None

    def clear_cache(self) -> None:
        self.klass.clear()
        self.fld.clear()
        self.kname.clear()
        self.managed.clear()
        self.str_klass = 0
        self.str_names.clear()
        self.strings.clear()
        self.whole.clear()
        self.lost.clear()
        self.full_scanned = False
        self.passes = 0
        self.known_views.clear()
        self.active_view = None

    # ---- Low-level safe readers ----

    def _read(self, addr: int, n: int) -> bytes | None:
        if addr <= 0 or n < 0:
            return None
        return self.backend.read_mem(addr, n)

    def _ptr(self, addr: int) -> int:
        val = self.backend.read_ptr(addr) if addr > 0 else None
        return int(val) if val is not None else 0

    def _text(self, addr: int, limit: int = 160) -> str:
        if addr <= 0:
            return ""
        for n in (limit, 4096 - (addr % 4096)):
            if n <= 0:
                continue
            raw = self._read(addr, n)
            if raw and b"\x00" in raw:
                return raw[: raw.index(b"\x00")].decode("utf-8", errors="replace")
        return self.backend.read_cstr(addr, max_len=limit)

    def read_il2cpp_string(self, addr: int, max_chars: int = 256) -> str:
        """读取托管 `System.String`（len @ +0x10 `<i`, utf-16-le @ +0x14）。"""
        if not addr:
            return ""
        if not self.str_klass:
            k, cname = self.class_of(addr)
            if cname == "String":
                self.str_klass = k
        len_raw = self._read(addr + STRING_LEN, 4)
        if not len_raw:
            return ""
        n = struct.unpack("<i", len_raw)[0]
        if not 0 < n <= max_chars:
            return ""
        chars = self._read(addr + STRING_CHARS, n * 2)
        if not chars:
            return ""
        return chars.decode("utf-16-le", errors="replace")

    def _read_text_or_component(self, addr: int, max_chars: int = 256) -> str:
        """支持直接 `System.String` 或 Unity `TMP_Text`/`Text` 组件（取 `m_text` / `text` 字段）。"""
        if not addr:
            return ""
        k, cname = self.class_of(addr)
        if cname == "String":
            return self.read_il2cpp_string(addr, max_chars=max_chars)
        if not k:
            return ""
        f = self.fields(k)
        for fname in ("m_text", "text", "m_cachedtext"):
            off = f.get(fname)
            if off is not None:
                s_ptr = self._ptr(addr + off)
                if s_ptr:
                    txt = self.read_il2cpp_string(s_ptr, max_chars=max_chars)
                    if txt:
                        return txt
        return ""

    def _regions(self, heap: bool = True, *, max_regions: int = 16384) -> list[tuple[int, int]]:
        return list(self.backend.readable_ranges(heap=heap, max_regions=max_regions))

    def _chunks(
        self,
        regions: Sequence[tuple[int, int]],
        overlap: int = 0,
        *,
        max_scan_bytes: int | None = None,
        deadline: float | None = None,
    ):
        """分块读取内存（4 MB 主块，遇空洞自动退化为 64 KB 精细切分，绝不漏扫整块）。"""
        scanned = 0
        for base, size in regions:
            off = 0
            while off < size:
                if self.stop_fn():
                    raise ReflectionError("stopped")
                if deadline is not None and time.monotonic() >= deadline:
                    return
                if max_scan_bytes is not None and scanned >= max_scan_bytes:
                    return
                n = min(self.chunk_size, size - off)
                if max_scan_bytes is not None:
                    n = min(n, max_scan_bytes - scanned)
                if n <= 0:
                    return
                scanned += n
                buf = self._read(base + off, min(n + overlap, size - off))
                if buf is not None:
                    yield (base, size), base + off, buf
                else:
                    self.holes += 1
                    for sub_off in range(off, off + n, self.piece_size):
                        if self.stop_fn():
                            raise ReflectionError("stopped")
                        if deadline is not None and time.monotonic() >= deadline:
                            return
                        sub_buf = self._read(
                            base + sub_off, min(self.piece_size + overlap, size - sub_off)
                        )
                        if sub_buf is None:
                            sub_buf = self._read(
                                base + sub_off, min(self.piece_size, size - sub_off)
                            )
                        if sub_buf is not None:
                            yield (base, size), base + sub_off, sub_buf
                off += n
                if self.yield_sleep > 0:
                    time.sleep(self.yield_sleep)

    # ---- Class & object discovery ----

    def _is_class(self, k: int) -> bool:
        """双指针验真：`ptr(k + K_SELF) == k and ptr(k + K_ELEM) == k`。"""
        if k <= 0 or (k & 7) != 0:
            return False
        head = self._read(k, K_HEAD)
        if not head or len(head) < K_HEAD:
            return False
        return (
            struct.unpack_from("<Q", head, K_SELF)[0] == k
            and struct.unpack_from("<Q", head, K_ELEM)[0] == k
        )

    def find_classes(
        self,
        names: Sequence[str] = (CLS_BATTLE_VIEW_SERVER_DATA, CLS_DECK_INFO_LIST),
        *,
        max_scan_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, int]:
        """按类名动态定位运行期 `Il2CppClass*`，同时顺带定位 `System.String` 加速后续扫描。"""
        t0 = time.perf_counter()
        self._find_classes_once(
            names, max_scan_bytes=max_scan_bytes, deadline=deadline
        )
        if (
            not self.full_scanned
            and any(n not in self.klass for n in names)
            and (deadline is None or time.monotonic() < deadline)
        ):
            self.full_scanned = True
            for n in names:
                if n not in self.klass:
                    self.strings.pop(n, None)
            self._find_classes_once(
                names, max_scan_bytes=max_scan_bytes, deadline=deadline
            )
        self.cost["find_classes_sec"] = round(time.perf_counter() - t0, 3)
        return {n: self.klass[n] for n in names if n in self.klass}

    def _find_classes_once(
        self,
        names: Sequence[str],
        *,
        max_scan_bytes: int | None = None,
        deadline: float | None = None,
    ) -> None:
        want = [n for n in names if n not in self.klass]
        if not want:
            return
        need = [n for n in want if n not in self.strings]

        if need:
            pats = {n: n.encode("ascii") + b"\x00" for n in need}
            hit: dict[str, set[int]] = {n: set() for n in need}
            whole: set[str] = set()
            full_at: tuple[int, int] | None = None

            for region, at, buf in self._chunks(
                self._regions(heap=False),
                overlap=64,
                max_scan_bytes=max_scan_bytes,
                deadline=deadline,
            ):
                if full_at is not None and region != full_at:
                    break
                if not self.str_klass:
                    pos = buf.find(b"\x00String\x00")
                    while pos >= 0:
                        self.str_names.add(at + pos + 1)
                        pos = buf.find(b"\x00String\x00", pos + 1)
                for n, pat in pats.items():
                    pos = buf.find(pat)
                    while pos >= 0:
                        hit[n].add(at + pos)
                        if pos == 0 or buf[pos - 1] == 0:
                            whole.add(n)
                        pos = buf.find(pat, pos + 1)
                if not self.full_scanned and full_at is None and all(hit.values()):
                    full_at = region

            for n, addrs in hit.items():
                if addrs:
                    self.strings[n] = addrs
            self.whole |= whole

        addr_to_name: dict[int, str] = {
            a: n for n in want for a in self.strings.get(n, ())
        }
        if addr_to_name:
            if not self.str_klass and self.str_names:
                for sa in self.str_names:
                    addr_to_name.setdefault(sa, "String")
            keys = np.array(sorted(addr_to_name), dtype=np.uint64)
            lo, hi = keys[0], keys[-1]
            for _r, at, buf in self._chunks(
                self._regions(heap=True),
                max_scan_bytes=max_scan_bytes,
                deadline=deadline,
            ):
                cnt = len(buf) // 8
                if not cnt:
                    continue
                vec = np.frombuffer(buf, dtype="<u8", count=cnt)
                near = np.nonzero((vec >= lo) & (vec <= hi))[0]
                if not len(near):
                    continue
                matched_idx = near[np.isin(vec[near], keys)]
                for idx in matched_idx:
                    ptr_val = int(vec[idx])
                    n = addr_to_name.get(ptr_val)
                    k = at + int(idx) * 8 - K_NAME
                    if n == "String":
                        if (
                            not self.str_klass
                            and self._is_class(k)
                            and self._text(self._ptr(k + K_NS)) == "System"
                        ):
                            self.str_klass = k
                    elif n and n not in self.klass and self._is_class(k):
                        self.klass[n] = k

        for n in want:
            if n in self.klass or n in self.whole:
                self.lost[n] = 0
            else:
                self.lost[n] = self.lost.get(n, 0) + 1

    def _field_table_span(self, k: int) -> tuple[int, int]:
        f_table = self._ptr(k + K_FIELDS)
        if not f_table:
            return 0, 0
        count = 0
        for i in range(400):
            raw = self._read(f_table + i * FIELD_INFO_SIZE, FIELD_INFO_SIZE)
            if not raw or len(raw) < FIELD_INFO_SIZE:
                break
            _name, _type, parent_k, _off = struct.unpack_from("<QQQi", raw)
            if parent_k != k:
                break
            count += 1
        return (f_table, f_table + count * FIELD_INFO_SIZE) if count else (0, 0)

    def find_objects(
        self,
        names: Sequence[str] = (CLS_BATTLE_VIEW_SERVER_DATA, CLS_DECK_INFO_LIST),
        *,
        max_scan_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, list[int]]:
        """NumPy 向量化扫描运行期对象实例；发现 `System.String` 后跳过非托管堆块加速。"""
        missing = [n for n in names if n not in self.klass]
        if missing:
            self.find_classes(
                missing, max_scan_bytes=max_scan_bytes, deadline=deadline
            )

        t0 = time.perf_counter()
        self.passes += 1
        regs = self._regions(heap=True)
        if self.str_klass and (self.passes % 6 != 0) and any(self.managed.values()):
            regs = [r for r in regs if self.managed.get(r, True)]

        out: dict[str, list[int]] = {n: [] for n in names}
        str_counts: Counter[tuple[int, int]] = Counter()
        total_bytes = 0

        targets = []
        for n in names:
            k = self.klass.get(n)
            if not k:
                continue
            f_start, f_end = self._field_table_span(k)
            targets.append((n, k, f_start, f_end))
        if not targets:
            return out

        for r, at, buf in self._chunks(
            regs, max_scan_bytes=max_scan_bytes, deadline=deadline
        ):
            total_bytes += len(buf)
            cnt = len(buf) // 8
            if not cnt:
                continue
            vec = np.frombuffer(buf, dtype="<u8", count=cnt)
            for n, k, f_start, f_end in targets:
                hits = np.nonzero(vec == k)[0]
                if len(hits):
                    out[n].extend(
                        addr
                        for addr in (at + int(i) * 8 for i in hits)
                        if not (k <= addr < k + 0x140)
                        and not (f_start and f_start <= addr < f_end)
                    )
            if self.str_klass:
                str_counts[r] += int(np.count_nonzero(vec == self.str_klass))

        if self.str_klass:
            for r in regs:
                if r[1] >= 4096:
                    self.managed[r] = str_counts[r] >= 8

        self.cost["find_objects_sec"] = round(time.perf_counter() - t0, 3)
        self.cost["scanned_mb"] = round(total_bytes / (1024 * 1024), 2)
        return out

    # ---- Object & collection reflection ----

    def class_of(self, obj: int) -> tuple[int, str]:
        k = self._ptr(obj) if obj else 0
        if not k:
            return 0, ""
        cached = self.kname.get(k)
        if cached is not None:
            return k, cached
        head = self._read(k, K_HEAD)
        if not head or len(head) < K_HEAD:
            return 0, ""
        if struct.unpack_from("<Q", head, K_SELF)[0] != k:
            return 0, ""
        name = self._text(struct.unpack_from("<Q", head, K_NAME)[0])
        if not name:
            return 0, ""
        self.kname[k] = name
        return k, name

    def fields(self, k: int) -> dict[str, int]:
        """反射类及其父类（最多 8 层）全部字段 `{norm_name: offset}`。"""
        cached = self.fld.get(k)
        if cached is not None:
            return cached
        out: dict[str, int] = {}
        cur = k
        visited: set[int] = set()
        for _ in range(8):
            if not cur or cur in visited:
                break
            visited.add(cur)
            head = self._read(cur, K_HEAD)
            if not head or len(head) < K_HEAD:
                break
            f_table = struct.unpack_from("<Q", head, K_FIELDS)[0]
            if f_table:
                for i in range(400):
                    raw = self._read(f_table + i * FIELD_INFO_SIZE, FIELD_INFO_SIZE)
                    if not raw or len(raw) < FIELD_INFO_SIZE:
                        break
                    name_ptr, _type_ptr, parent_k, off = struct.unpack_from("<QQQi", raw)
                    if parent_k != cur:
                        break
                    fname = self._text(name_ptr)
                    if fname:
                        out.setdefault(_norm_field(fname), off)
            cur = struct.unpack_from("<Q", head, K_PARENT)[0]
        if out:
            self.fld[k] = out
        return out

    def read_obj_fields(
        self,
        addr: int,
        cls: str,
        want: Sequence[str],
        optional: Sequence[str] = (),
    ) -> tuple[str, Callable[[str, str], Any], set[str]]:
        """严格校验类名为 `cls` 并一次性读出所需字段区间。

        类名不匹配抛 `ReflectionError`（跳过伪命中），类名匹配但缺失必填字段抛 `LayoutError`。
        """
        k, name = self.class_of(addr)
        if name != cls:
            raise ReflectionError(f"期望对象类 {cls}，实际为 {name or '?'}")
        f = self.fields(k)
        miss = [x for x in want if x not in f]
        if miss:
            raise LayoutError(
                f"{name} 缺少字段 {', '.join(miss)}（现有：{', '.join(sorted(f))[:400]}）"
            )
        present = [x for x in (*want, *optional) if x in f]
        max_off = max((f[x] for x in present), default=0)
        buf = self._read(addr, max_off + 8)
        if buf is None or len(buf) < max_off + 8:
            raise ReflectionError(f"读取 {cls} 对象内存不完整")

        present_set = set(present)

        def getter(field_name: str, fmt: str = "<i") -> Any:
            return struct.unpack_from(fmt, buf, f[field_name])[0]

        return name, getter, present_set

    def _arr_len(self, arr: int) -> int:
        raw = self._read(arr + ARR_LEN, 4)
        return struct.unpack("<i", raw)[0] if raw else -1

    def read_items(self, addr: int, limit: int = 200, *, sure: bool = False) -> list[int]:
        """读取 `T[]` / `List<T>` / `ReadOnlyCollection<T>` 引用元素指针列表。"""
        if not addr:
            return []
        k, name = self.class_of(addr)
        if name == "List`1":
            head = self._read(addr, 0x20)
            if not head:
                raise ReflectionError("List<T> 头部读不全")
            arr_ptr = struct.unpack_from("<Q", head, LIST_ITEMS)[0]
            n = struct.unpack_from("<i", head, LIST_SIZE)[0]
            if not arr_ptr:
                return [] if n == 0 else (_ for _ in ()).throw(ReflectionError("List<T> 内部数组为空"))
            data_addr = arr_ptr + ARR_DATA
        elif name == "ReadOnlyCollection`1":
            inner = self._ptr(addr + READONLY_LIST)
            return self.read_items(inner, limit=limit, sure=sure)
        elif name.endswith("[]"):
            data_addr = addr + ARR_DATA
            n = self._arr_len(addr)
        else:
            if sure and name:
                raise LayoutError(f"未识别的集合类型: {name}")
            raise ReflectionError(f"非集合类型: {name or '?'}")

        if not 0 <= n <= limit:
            raise ReflectionError(f"集合长度越界: {n}")
        if n == 0:
            return []
        raw = self._read(data_addr, n * 8)
        if raw is None:
            raise ReflectionError("集合元素读取失败")
        return list(struct.unpack(f"<{n}Q", raw))

    # ---- BattleViewServerData._players[0/1] & BattleStatePlayerMpo ----

    def read_battle_players(self, view_addr: int) -> tuple[int, int, int]:
        """从 `BattleViewServerData` 读取 `(_players 数组地址, _players[0] 我方 MPO, _players[1] 对手 MPO)`。"""
        _n, g, _p = self.read_obj_fields(
            view_addr, CLS_BATTLE_VIEW_SERVER_DATA, ("players",)
        )
        arr = g("players", "<Q")
        if not arr:
            raise ReflectionError("_players 为空")
        _k, cname = self.class_of(arr)
        n = self._arr_len(arr)
        if cname != f"{CLS_PLAYER_MPO}[]" or not 1 <= n <= 4:
            raise ReflectionError(f"_players 非活跃对局数组: {cname} (len={n})")
        me_ptr = self._ptr(arr + ARR_DATA)
        opp_ptr = self._ptr(arr + ARR_DATA + 8) if n >= 2 else 0
        if not me_ptr:
            raise ReflectionError("_players[0] 为空")
        return arr, me_ptr, opp_ptr

    def _collection_non_empty(self, ptr: int) -> bool:
        if not ptr:
            return False
        _k, cname = self.class_of(ptr)
        if cname == "List`1":
            head = self._read(ptr, 0x20)
            return bool(head and struct.unpack_from("<i", head, LIST_SIZE)[0] > 0)
        if cname == "ReadOnlyCollection`1":
            inner = self._ptr(ptr + READONLY_LIST)
            return self._collection_non_empty(inner)
        if cname.endswith("[]"):
            return self._arr_len(ptr) > 0
        return False

    def _read_uid_set(self, ptr: int, limit: int = 64) -> set[int] | None:
        """读取 `List<int>` / `Int32[]` / `ReadOnlyCollection<int>` / `List<CardMpo>` 中的卡牌 UniqueId 集合。"""
        if not ptr:
            return None
        _k, cname = self.class_of(ptr)
        arr_ptr = 0
        n = -1
        if cname == "List`1":
            head = self._read(ptr, 0x20)
            if not head:
                return None
            arr_ptr = struct.unpack_from("<Q", head, LIST_ITEMS)[0]
            n = struct.unpack_from("<i", head, LIST_SIZE)[0]
        elif cname == "ReadOnlyCollection`1":
            inner = self._ptr(ptr + READONLY_LIST)
            return self._read_uid_set(inner, limit=limit)
        elif cname.endswith("[]"):
            arr_ptr = ptr
            n = self._arr_len(ptr)
        else:
            return None

        if not 0 <= n <= limit:
            return None
        if n == 0:
            return set()
        if not arr_ptr:
            return None
        _ak, acname = self.class_of(arr_ptr)
        if acname in ("Int32[]", "UInt32[]"):
            raw = self._read(arr_ptr + ARR_DATA, n * 4)
            if raw is None:
                return None
            return {int(x) for x in struct.unpack(f"<{n}i", raw)}
        if acname in ("Int64[]", "UInt64[]"):
            raw = self._read(arr_ptr + ARR_DATA, n * 8)
            if raw is None:
                return None
            return {int(x) for x in struct.unpack(f"<{n}q", raw)}
        if acname.endswith("[]"):
            raw = self._read(arr_ptr + ARR_DATA, n * 8)
            if raw is None:
                return None
            out: set[int] = set()
            for obj_ptr in struct.unpack(f"<{n}Q", raw):
                if not obj_ptr:
                    continue
                ok, _oname = self.class_of(obj_ptr)
                if not ok:
                    continue
                of = self.fields(ok)
                uoff = of.get("uniqueid")
                if uoff is not None:
                    uraw = self._read(obj_ptr + uoff, 4)
                    if uraw:
                        out.add(struct.unpack("<i", uraw)[0])
            return out
        return None

    def read_battle_view_meta(self, view_addr: int) -> BattleViewMetaDict:
        """从 `BattleViewServerData` 读取回合归属、选择态与可执行操作列表等元数据。"""
        _n, g, present = self.read_obj_fields(
            view_addr,
            CLS_BATTLE_VIEW_SERVER_DATA,
            ("players",),
            optional=(
                "ismyturn",
                "isplayerturn",
                "isturnplayer",
                "turnplayerindex",
                "currentplayerindex",
                "activeplayerindex",
                "isselecting",
                "isawaitingchoice",
                "selectcardlist",
                "choicecards",
                "canplaycards",
                "canevolvecards",
                "cansuperevolvecards",
                "canfusioncards",
                "canattackfieldcards",
                "canattackleadercards",
                "attackedcards",
            ),
        )

        is_my_turn: bool | None = None
        for bfield in ("ismyturn", "isplayerturn", "isturnplayer"):
            if bfield in present:
                val = g(bfield, "<B")
                if val in (0, 1):
                    is_my_turn = bool(val)
                    break
        if is_my_turn is None:
            for ifield in ("turnplayerindex", "currentplayerindex", "activeplayerindex"):
                if ifield in present:
                    idx = int(g(ifield))
                    if idx in (0, 1):
                        is_my_turn = idx == 0
                        break

        is_awaiting_choice = False
        for cfield in ("isselecting", "isawaitingchoice"):
            if cfield in present and g(cfield, "<B") == 1:
                is_awaiting_choice = True
                break
        if not is_awaiting_choice:
            for lfield in ("selectcardlist", "choicecards"):
                if lfield in present and self._collection_non_empty(g(lfield, "<Q")):
                    is_awaiting_choice = True
                    break

        has_actionable = any(
            afield in present and self._collection_non_empty(g(afield, "<Q"))
            for afield in (
                "canplaycards",
                "canevolvecards",
                "cansuperevolvecards",
                "canfusioncards",
            )
        )
        can_atk_field = (
            self._read_uid_set(g("canattackfieldcards", "<Q"))
            if "canattackfieldcards" in present
            else None
        )
        can_atk_leader = (
            self._read_uid_set(g("canattackleadercards", "<Q"))
            if "canattackleadercards" in present
            else None
        )
        attacked_uids = (
            self._read_uid_set(g("attackedcards", "<Q"))
            if "attackedcards" in present
            else None
        )
        return {
            "is_my_turn": is_my_turn,
            "is_awaiting_choice": is_awaiting_choice,
            "has_actionable": has_actionable,
            "can_attack_field_uids": can_atk_field,
            "can_attack_leader_uids": can_atk_leader,
            "attacked_uids": attacked_uids,
        }

    def select_active_battle_view(
        self, view_addrs: Sequence[int]
    ) -> tuple[int, int, int, int] | None:
        """过滤 GC 未回收的旧局对象，返回当前活跃 `(view_addr, players_arr, me_mpo, opp_mpo)`。"""
        valid: list[tuple[int, int, int, int]] = []
        for v in view_addrs:
            try:
                arr, me_ptr, opp_ptr = self.read_battle_players(v)
                valid.append((v, arr, me_ptr, opp_ptr))
            except LayoutError:
                raise
            except ReflectionError:
                continue

        if not valid:
            return None

        # 优先切换到新出现或 _players 数组指针发生推进的对局对象
        changed_views = [
            item for item in valid if self.known_views.get(item[0]) != item[1]
        ]
        for v, arr, _me, _opp in valid:
            self.known_views[v] = arr

        if changed_views:
            # 若有非当前 active_view 的新局在推进，优先切到最新那个
            newer = [item for item in changed_views if item[0] != self.active_view]
            chosen = newer[-1] if newer else changed_views[-1]
            self.active_view = chosen[0]
            return chosen

        if self.active_view is not None:
            for item in valid:
                if item[0] == self.active_view:
                    return item

        chosen = valid[-1]
        self.active_view = chosen[0]
        return chosen

    def _read_played_card_ids(self, arr_addr: int) -> list[int]:
        if not arr_addr:
            return []
        _k, cname = self.class_of(arr_addr)
        if cname == "List`1":
            head = self._read(arr_addr, 0x20)
            if not head:
                raise ReflectionError("PlayedCardIds List 读不全")
            inner = struct.unpack_from("<Q", head, LIST_ITEMS)[0]
            n = struct.unpack_from("<i", head, LIST_SIZE)[0]
            if not 0 <= n <= 1000:
                raise ReflectionError(f"PlayedCardIds 长度异常: {n}")
            if n == 0 or not inner:
                return []
            _, inner_name = self.class_of(inner)
            stride_pair = "ValueTuple" in inner_name or "Tuple" in inner_name
            raw = self._read(inner + ARR_DATA, n * (8 if stride_pair else 4))
            if raw is None:
                raise ReflectionError("PlayedCardIds List 内容读不全")
            if stride_pair:
                return list(struct.unpack(f"<{n * 2}i", raw))[::2]
            return list(struct.unpack(f"<{n}i", raw))

        n = self._arr_len(arr_addr)
        if not 0 <= n <= 1000:
            raise ReflectionError(f"PlayedCardIds 数组长度异常: {n}")
        if n == 0:
            return []
        # ValueTuple<int, int>[]（卡号, 风格号）占 8B/项；Int32[] 占 4B/项
        is_int32 = cname in ("Int32[]", "int[]")
        raw = self._read(arr_addr + ARR_DATA, n * (4 if is_int32 else 8))
        if raw is None:
            raise ReflectionError("PlayedCardIds 数组读不全")
        if is_int32:
            return list(struct.unpack(f"<{n}i", raw))
        return list(struct.unpack(f"<{n * 2}i", raw))[::2]

    def read_battle_state(
        self,
        mpo_addr: int,
        *,
        is_opponent: bool = False,
    ) -> BattlePlayerStateDict:
        """读取 `BattleStatePlayerMpo` 完整状态；对手未公开手牌严格遵守隐私门控只记 `hand_hidden`。"""
        required = (
            "handcards",
            "fieldcards",
            "deckcount",
            "turn",
            "isfirstside",
            "isendmulligan",
            "playedcardids",
        )
        optional = (
            "life",
            "maxlife",
            "pp",
            "maxpp",
            "ep",
            "maxep",
            "sep",
            "maxsep",
            "extrapp",
            "extrappstate",
            "isusedextrappthisturn",
            "cemeterycount",
            "rally",
            "evolvecount",
            "manualevolvecount",
            "isevolvedthisturn",
            "playcount",
            "destroyedcardids",
            "result",
            "classid",
            "ismyturn",
            "isturnplayer",
            "isselecting",
            "isawaitingchoice",
        )
        _n, g, present = self.read_obj_fields(
            mpo_addr, CLS_PLAYER_MPO, required, optional=optional
        )

        hand_cards: list[RawHandCardDict] = []
        hand_hidden = 0
        for c_ptr in self.read_items(g("handcards", "<Q"), limit=40, sure=True):
            _ck, cname = self.class_of(c_ptr)
            if cname not in (CLS_HAND_CARD_MPO, ""):
                raise LayoutError(f"手牌类 {CLS_HAND_CARD_MPO} 变更为 {cname}")
            if not cname:
                continue
            if is_opponent:
                c_fields = self.fields(_ck)
                open_off = c_fields.get("isopenopponenthand")
                if open_off is None:
                    hand_hidden += 1
                    continue
                open_b = self._read(c_ptr + open_off, 1)
                if open_b != b"\x01":
                    hand_hidden += 1
                    continue
            _cn, gc, cp = self.read_obj_fields(
                c_ptr,
                CLS_HAND_CARD_MPO,
                ("uniqueid", "cardid"),
                optional=("cost", "atk", "life", "cardtype", "basecardid", "spellboostcount", "hasspellboost"),
            )
            hand_cards.append(
                {
                    "unique_id": int(gc("uniqueid")),
                    "card_id": int(gc("cardid")),
                    "cost": int(gc("cost")) if "cost" in cp else None,
                    "atk": int(gc("atk")) if "atk" in cp else None,
                    "life": int(gc("life")) if "life" in cp else None,
                    "card_type": int(gc("cardtype")) if "cardtype" in cp else None,
                    "base_card_id": int(gc("basecardid")) if "basecardid" in cp else None,
                    "spellboost": int(gc("spellboostcount")) if "spellboostcount" in cp else None,
                    "has_spellboost": bool(gc("hasspellboost", "<B")) if "hasspellboost" in cp else None,
                    "is_open_opponent": bool(is_opponent),
                }
            )

        field_cards: list[RawFieldCardDict] = []
        for c_ptr in self.read_items(g("fieldcards", "<Q"), limit=40, sure=True):
            _ck, cname = self.class_of(c_ptr)
            if cname not in (CLS_FIELD_CARD_MPO, ""):
                raise LayoutError(f"场面类 {CLS_FIELD_CARD_MPO} 变更为 {cname}")
            if not cname:
                continue
            _cn, gc, cp = self.read_obj_fields(
                c_ptr,
                CLS_FIELD_CARD_MPO,
                ("uniqueid", "cardid"),
                optional=(
                    "cost",
                    "atk",
                    "life",
                    "maxlife",
                    "cardtype",
                    "countdown",
                    "stack",
                    "evidence",
                    "evolvestate",
                    "hasguard",
                    "hasdrain",
                    "hascantattack",
                    "hascantbeattacked",
                    "hascantselect",
                    "isearthsigil",
                ),
            )
            keywords: list[str] = []
            for kw_field, kw_name in (
                ("hasguard", "ward"),
                ("hasdrain", "drain"),
                ("hascantattack", "cant_attack"),
                ("hascantbeattacked", "cant_be_attacked"),
                ("hascantselect", "cant_select"),
            ):
                if kw_field in cp and bool(gc(kw_field, "<B")):
                    keywords.append(kw_name)
            field_cards.append(
                {
                    "unique_id": int(gc("uniqueid")),
                    "card_id": int(gc("cardid")),
                    "cost": int(gc("cost")) if "cost" in cp else 0,
                    "atk": int(gc("atk")) if "atk" in cp else 0,
                    "life": int(gc("life")) if "life" in cp else 0,
                    "max_life": int(gc("maxlife")) if "maxlife" in cp else None,
                    "card_type": int(gc("cardtype")) if "cardtype" in cp else 0,
                    "countdown": int(gc("countdown")) if "countdown" in cp else None,
                    "stack": int(gc("stack")) if "stack" in cp else 0,
                    "evidence": int(gc("evidence")) if "evidence" in cp else 0,
                    "evolve_state": int(gc("evolvestate")) if "evolvestate" in cp else 0,
                    "is_earth_sigil": bool(gc("isearthsigil", "<B")) if "isearthsigil" in cp else False,
                    "keywords": keywords,
                }
            )

        deck_count = int(g("deckcount"))
        turn = int(g("turn"))
        if not (0 <= deck_count <= 200 and 0 <= turn <= 200):
            raise ReflectionError(f"对局数值异常: deck_count={deck_count}, turn={turn}")

        played_ids = self._read_played_card_ids(g("playedcardids", "<Q"))
        destroyed_ids = (
            self._read_played_card_ids(g("destroyedcardids", "<Q"))
            if "destroyedcardids" in present
            else []
        )

        return {
            "deck_count": deck_count,
            "turn": turn,
            "is_first_side": bool(g("isfirstside", "<B")),
            "is_end_mulligan": bool(g("isendmulligan", "<B")),
            "life": int(g("life")) if "life" in present else 20,
            "max_life": int(g("maxlife")) if "maxlife" in present else 20,
            "pp": int(g("pp")) if "pp" in present else 0,
            "max_pp": int(g("maxpp")) if "maxpp" in present else 0,
            "ep": int(g("ep")) if "ep" in present else 0,
            "max_ep": int(g("maxep")) if "maxep" in present else 2,
            "sep": int(g("sep")) if "sep" in present else 0,
            "max_sep": int(g("maxsep")) if "maxsep" in present else 2,
            "extra_pp": int(g("extrapp")) if "extrapp" in present else 0,
            "extra_pp_state": int(g("extrappstate")) if "extrappstate" in present else 0,
            "is_used_extra_pp_this_turn": bool(g("isusedextrappthisturn", "<B"))
            if "isusedextrappthisturn" in present
            else False,
            "cemetery_count": int(g("cemeterycount")) if "cemeterycount" in present else 0,
            "rally": int(g("rally")) if "rally" in present else 0,
            "evolve_count": int(g("evolvecount")) if "evolvecount" in present else 0,
            "manual_evolve_count": int(g("manualevolvecount")) if "manualevolvecount" in present else 0,
            "is_evolved_this_turn": bool(g("isevolvedthisturn", "<B"))
            if "isevolvedthisturn" in present
            else False,
            "play_count": int(g("playcount")) if "playcount" in present else 0,
            "result": int(g("result")) if "result" in present else 0,
            "class_id": int(g("classid")) if "classid" in present else 0,
            "is_my_turn": (
                bool(g("ismyturn", "<B"))
                if "ismyturn" in present and g("ismyturn", "<B") in (0, 1)
                else (
                    bool(g("isturnplayer", "<B"))
                    if "isturnplayer" in present and g("isturnplayer", "<B") in (0, 1)
                    else None
                )
            ),
            "is_awaiting_choice": bool(
                ("isselecting" in present and g("isselecting", "<B") == 1)
                or ("isawaitingchoice" in present and g("isawaitingchoice", "<B") == 1)
            ),
            "hand": hand_cards,
            "hand_hidden": hand_hidden,
            "field": field_cards,
            "played_card_ids": [c for c in played_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID],
            "destroyed_card_ids": [c for c in destroyed_ids if _MIN_CARD_ID <= c <= _MAX_CARD_ID],
        }

    # ---- DeckInfoList -> DeckInfo ----

    def read_deck_list_addrs(self, deck_list_addr: int) -> list[int]:
        _n, g, _p = self.read_obj_fields(
            deck_list_addr, CLS_DECK_INFO_LIST, ("deckinfodatalist",)
        )
        return self.read_items(g("deckinfodatalist", "<Q"), limit=200)

    def read_deck_info(
        self,
        deck_addr: int,
        *,
        base_of: Callable[[int], int] | None = None,
        hash_of: Mapping[int, str] | None = None,
    ) -> RawDeckInfo | None:
        _n, g, _p = self.read_obj_fields(
            deck_addr,
            CLS_DECK_INFO,
            ("cardlist", "classid", "deckformatid", "deckname", "deckid"),
        )
        mode = int(g("deckformatid"))
        if mode == CPU_DECK_MODE:
            return None
        cls_id = int(g("classid"))
        if not 0 < cls_id <= 20:
            return None

        cards: list[tuple[int, int]] = []
        for c_ptr in self.read_items(g("cardlist", "<Q"), limit=60):
            _cn, gc, _cp = self.read_obj_fields(
                c_ptr, CLS_DECK_CARD_INFO, ("cardid", "numberofsheets")
            )
            cid = int(gc("cardid"))
            cnt = int(gc("numberofsheets"))
            if cid <= 0 or not 0 < cnt <= 40:
                return None
            cards.append((cid, cnt))

        if not cards:
            return None

        conv = base_of or (lambda x: x)
        order = [int(conv(cid)) for cid, cnt in cards for _ in range(cnt)]
        if not 30 <= len(order) <= 60:
            return None

        name = self.read_il2cpp_string(g("deckname", "<Q"), max_chars=64)
        is_own = mode not in PRESET_DECK_MODES

        deck_code = ""
        if hash_of:
            counts = Counter(order)
            hashes = [hash_of.get(cid, "") for cid in sorted(counts) for _ in range(counts[cid])]
            if all(hashes):
                code_mode = mode if is_own else 1
                deck_code = f"2.{code_mode}.{cls_id}." + ".".join(hashes)

        return RawDeckInfo(
            deck_id=int(g("deckid")),
            name=name,
            class_id=cls_id,
            deck_format_id=mode,
            cards=cards,
            order=order,
            is_own=is_own,
            deck_code=deck_code,
        )

    def read_decks(
        self,
        *,
        base_of: Callable[[int], int] | None = None,
        hash_of: Mapping[int, str] | None = None,
    ) -> list[RawDeckInfo]:
        """扫描内存中所有挂在 `DeckInfoList` 下的卡组，自动过滤赛制 127 电脑卡组。"""
        hits = self.find_objects((CLS_DECK_INFO_LIST,))
        deck_addrs: dict[int, None] = {}
        for lst_addr in hits.get(CLS_DECK_INFO_LIST, ()):
            try:
                for d_addr in self.read_deck_list_addrs(lst_addr):
                    if d_addr:
                        deck_addrs[d_addr] = None
            except LayoutError:
                raise
            except ReflectionError:
                continue

        dedup: dict[str, RawDeckInfo] = {}
        for d_addr in deck_addrs:
            try:
                info = self.read_deck_info(d_addr, base_of=base_of, hash_of=hash_of)
            except LayoutError:
                raise
            except ReflectionError:
                continue
            if info is None:
                continue
            key = info.key()
            if key not in dedup or (info.is_own and not dedup[key].is_own):
                dedup[key] = info
        return list(dedup.values())

    # ---- MissionSection / MissionData / DailyMissionElementView ----

    def _read_mission_reward(self, rewards_ptr: int) -> tuple[int, int, int]:
        if not rewards_ptr:
            return 0, 0, 0
        try:
            items = self.read_items(rewards_ptr, limit=16)
        except ReflectionError:
            return 0, 0, 0
        for r_ptr in items:
            if not r_ptr:
                continue
            try:
                _n, gr, rp = self.read_obj_fields(
                    r_ptr,
                    CLS_MISSION_REWARD_DATA,
                    ("rewardtype",),
                    optional=("rewarddetailid", "rewardnumber"),
                )
                return (
                    int(gr("rewardtype")),
                    int(gr("rewarddetailid")) if "rewarddetailid" in rp else 0,
                    int(gr("rewardnumber")) if "rewardnumber" in rp else 0,
                )
            except ReflectionError:
                continue
        return 0, 0, 0

    def _parse_daily_mission_views(self, addrs: Sequence[int]) -> dict[int, dict[str, Any]]:
        """读取界面层的 `DailyMissionElementView`，补充标题与是否可免费更换 (`_changeButton`)。"""
        out: dict[int, dict[str, Any]] = {}
        for addr in addrs:
            try:
                _n, g, present = self.read_obj_fields(
                    addr,
                    CLS_DAILY_MISSION_VIEW,
                    ("missionid",),
                    optional=("missionnametext", "progresstext", "rewardtext", "changebutton", "jumpbutton"),
                )
                mid = int(g("missionid"))
                if mid <= 0:
                    continue
                title = (
                    self._read_text_or_component(g("missionnametext", "<Q"))
                    if "missionnametext" in present
                    else ""
                )
                change_ptr = g("changebutton", "<Q") if "changebutton" in present else 0
                out[mid] = {
                    "title": title,
                    "can_reroll": bool(change_ptr),
                }
            except ReflectionError:
                continue
        return out

    def read_missions(
        self,
        *,
        master: MasterMemoryReader | None = None,
    ) -> list[RawMissionItem]:
        """零 OCR 读取运行期每日/限时任务列表（`MissionSection` -> `MissionData` + `DailyMissionElementView`）。"""
        mission_defs = master.mission_definitions() if master is not None else {}
        hits = self.find_objects((CLS_MISSION_SECTION, CLS_DAILY_MISSION_VIEW))
        view_meta = self._parse_daily_mission_views(
            hits.get(CLS_DAILY_MISSION_VIEW, ())
        )

        results: dict[tuple[int, int], RawMissionItem] = {}

        for sec_addr in hits.get(CLS_MISSION_SECTION, ()):
            try:
                _n, gs, sp = self.read_obj_fields(
                    sec_addr,
                    CLS_MISSION_SECTION,
                    ("missions",),
                    optional=("sectiontype", "refreshtime", "dungeonid"),
                )
                sec_type = int(gs("sectiontype")) if "sectiontype" in sp else 0
                mission_ptrs = self.read_items(gs("missions", "<Q"), limit=128)
            except LayoutError:
                raise
            except ReflectionError:
                continue

            for m_ptr in mission_ptrs:
                if not m_ptr:
                    continue
                try:
                    _mn, gm, mp = self.read_obj_fields(
                        m_ptr,
                        CLS_MISSION_DATA,
                        ("missionid", "missionstatus", "requirecount", "progresscount"),
                        optional=(
                            "achievecondition",
                            "missionrewards",
                            "islimited",
                            "isrecommend",
                        ),
                    )
                except LayoutError:
                    raise
                except ReflectionError:
                    continue

                mid = int(gm("missionid"))
                if mid <= 0:
                    continue
                r_type, r_detail, r_num = (
                    self._read_mission_reward(gm("missionrewards", "<Q"))
                    if "missionrewards" in mp
                    else (0, 0, 0)
                )
                vinfo = view_meta.get(mid, {})
                title = str(vinfo.get("title") or "")
                if not title and mid in mission_defs:
                    title = str(mission_defs[mid].get("title") or "")

                item = RawMissionItem(
                    mission_id=mid,
                    section_type=sec_type,
                    achieve_condition=int(gm("achievecondition")) if "achievecondition" in mp else 0,
                    status=int(gm("missionstatus")),
                    progress=int(gm("progresscount")),
                    require=int(gm("requirecount")),
                    reward_type=r_type,
                    reward_detail_id=r_detail,
                    reward_number=r_num,
                    is_limited=bool(gm("islimited", "<B")) if "islimited" in mp else False,
                    title=title,
                    can_reroll=bool(vinfo.get("can_reroll", False)),
                )
                results[(sec_type, mid)] = item

        return list(results.values())

    # ---- VictoryRewardCampaign (排位宝箱 / 获胜奖励) ----

    def read_victory_chest(self) -> RawVictoryChestState:
        """读取运行期 `VictoryRewardCampaign`（排位宝箱 / 获胜奖励活动状态）。"""
        hits = self.find_objects((CLS_VICTORY_REWARD_CAMPAIGN,))
        best: RawVictoryChestState | None = None
        best_score = -1
        for addr in hits.get(CLS_VICTORY_REWARD_CAMPAIGN, ()):
            try:
                _n, g, present = self.read_obj_fields(
                    addr,
                    CLS_VICTORY_REWARD_CAMPAIGN,
                    (),
                    optional=(
                        "victorycampaignobject",
                        "victorycampaignboxnumbertext",
                        "victorycampaigndailyboxtext",
                        "victorycampaigngoldboxtext",
                        "rewardcount",
                    ),
                )
            except ReflectionError:
                continue

            if not present:
                continue

            reward_count = int(g("rewardcount")) if "rewardcount" in present else 0
            if not 0 <= reward_count <= 1000:
                continue

            obj_ptr = (
                g("victorycampaignobject", "<Q")
                if "victorycampaignobject" in present
                else 0
            )
            box_num_txt = (
                self._read_text_or_component(g("victorycampaignboxnumbertext", "<Q"))
                if "victorycampaignboxnumbertext" in present
                else ""
            )
            daily_txt = (
                self._read_text_or_component(g("victorycampaigndailyboxtext", "<Q"))
                if "victorycampaigndailyboxtext" in present
                else ""
            )
            gold_txt = (
                self._read_text_or_component(g("victorycampaigngoldboxtext", "<Q"))
                if "victorycampaigngoldboxtext" in present
                else ""
            )
            text_hits = sum(1 for t in (box_num_txt, daily_txt, gold_txt) if t)
            active = bool(obj_ptr) or reward_count > 0 or text_hits > 0
            score = text_hits * 4 + (2 if reward_count > 0 else 0) + (1 if active else 0)
            if score > best_score:
                best_score = score
                best = RawVictoryChestState(
                    campaign_active=active,
                    reward_count=reward_count,
                    box_number_text=box_num_txt,
                    daily_box_text=daily_txt,
                    gold_box_text=gold_txt,
                )

        return best if best is not None else RawVictoryChestState(campaign_active=False)
