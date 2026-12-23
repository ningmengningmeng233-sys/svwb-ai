"""零 OCR 动态 IL2CPP 反射引擎、DeckInfo 缓存、任务/宝箱读取与 MasterMemory 单测 & 实测。"""

from __future__ import annotations

import sqlite3
import struct
from collections import Counter
from pathlib import Path

import pytest

from svwb_ai.observer.il2cpp_readonly import (
    DualClientReader,
    MockBufferMemoryBackend,
)
from svwb_ai.observer.master_memory import (
    MasterMemoryReader,
    build_master_memory_bytes,
    make_lz4_block,
    pack_msgpack,
    unpack_msgpack,
    xor_asset_bytes,
)
from svwb_ai.observer.mem_reflection import (
    ARR_DATA,
    ARR_LEN,
    CLS_BATTLE_VIEW_SERVER_DATA,
    CLS_DAILY_MISSION_VIEW,
    CLS_DECK_CARD_INFO,
    CLS_DECK_INFO,
    CLS_DECK_INFO_LIST,
    CLS_FIELD_CARD_MPO,
    CLS_HAND_CARD_MPO,
    CLS_MISSION_DATA,
    CLS_MISSION_REWARD_DATA,
    CLS_MISSION_SECTION,
    CLS_PLAYER_MPO,
    CLS_VICTORY_REWARD_CAMPAIGN,
    FIELD_INFO_SIZE,
    K_ELEM,
    K_FIELDS,
    K_HEAD,
    K_NAME,
    K_NS,
    K_PARENT,
    K_SELF,
    LIST_ITEMS,
    LIST_SIZE,
    STRING_CHARS,
    STRING_LEN,
    DeckTrackerCache,
    DynamicIl2CppReader,
    LayoutError,
    RawDeckInfo,
    ReflectionError,
    deck_start,
    pick_deck,
)


# ---------------------------------------------------------------------------
# Authentic Unity 2022.3 x64 IL2CPP layout builder for MockBufferMemoryBackend
# ---------------------------------------------------------------------------


class _Il2CppArena:
    """按 Unity 2022.3.62f2 x64 真实偏移在 MockBufferMemoryBackend 构造托管堆与元数据。"""

    def __init__(self, backend: MockBufferMemoryBackend, base: int = 0x2000_0000) -> None:
        self.backend = backend
        self.cursor = base
        self.classes: dict[str, int] = {}
        self.str_klass = self.make_class("String", {}, namespace="System")

    def alloc(self, size: int, align: int = 16) -> int:
        self.cursor = (self.cursor + align - 1) & ~(align - 1)
        addr = self.cursor
        self.backend.write_bytes(addr, b"\x00" * size)
        self.cursor += size
        return addr

    def alloc_cstr(self, text: str) -> int:
        # 前导 NUL 确保 b"\x00Name\x00" 边界清晰
        raw = b"\x00" + text.encode("utf-8") + b"\x00"
        addr = self.alloc(len(raw), align=8)
        self.backend.write_bytes(addr, raw)
        return addr + 1

    def make_class(
        self,
        name: str,
        field_offsets: dict[str, int],
        *,
        namespace: str = "Wizard2",
        parent_klass: int = 0,
        valid_self: bool = True,
        valid_elem: bool = True,
    ) -> int:
        klass = self.alloc(0x140, align=16)
        name_ptr = self.alloc_cstr(name)
        ns_ptr = self.alloc_cstr(namespace)
        self.backend.write_ptr(klass + K_NAME, name_ptr)
        self.backend.write_ptr(klass + K_NS, ns_ptr)
        self.backend.write_ptr(klass + K_ELEM, klass if valid_elem else klass + 0x10)
        self.backend.write_ptr(klass + K_PARENT, parent_klass)
        self.backend.write_ptr(klass + K_SELF, klass if valid_self else klass + 0x20)

        n = len(field_offsets)
        table = self.alloc((n + 1) * FIELD_INFO_SIZE, align=16)
        self.backend.write_ptr(klass + K_FIELDS, table)
        for idx, (fname, off) in enumerate(field_offsets.items()):
            f_name_ptr = self.alloc_cstr(fname)
            entry = struct.pack("<QQQii", f_name_ptr, 0, klass, off, idx + 1)
            self.backend.write_bytes(table + idx * FIELD_INFO_SIZE, entry)
        # 哨兵项（owner != klass）
        self.backend.write_bytes(
            table + n * FIELD_INFO_SIZE, struct.pack("<QQQii", 0, 0, 0, 0, 0)
        )
        if valid_self and valid_elem:
            self.classes[name] = klass
        return klass

    def make_string(self, text: str) -> int:
        encoded = text.encode("utf-16-le")
        obj = self.alloc(STRING_CHARS + len(encoded) + 4, align=16)
        self.backend.write_ptr(obj, self.str_klass)
        self.backend.write_i32(obj + STRING_LEN, len(text))
        self.backend.write_bytes(obj + STRING_CHARS, encoded)
        return obj

    def make_ptr_array(self, elem_cls_name: str, ptrs: list[int]) -> int:
        arr_name = f"{elem_cls_name}[]"
        arr_klass = self.classes.get(arr_name) or self.make_class(arr_name, {})
        arr = self.alloc(ARR_DATA + max(len(ptrs), 1) * 8, align=16)
        self.backend.write_ptr(arr, arr_klass)
        self.backend.write_i32(arr + ARR_LEN, len(ptrs))
        for i, p in enumerate(ptrs):
            self.backend.write_ptr(arr + ARR_DATA + i * 8, p)
        return arr

    def make_list(self, ptrs: list[int]) -> int:
        list_klass = self.classes.get("List`1") or self.make_class("List`1", {})
        arr = self.make_ptr_array("Object", ptrs)
        lst = self.alloc(0x28, align=16)
        self.backend.write_ptr(lst, list_klass)
        self.backend.write_ptr(lst + LIST_ITEMS, arr)
        self.backend.write_i32(lst + LIST_SIZE, len(ptrs))
        return lst

    def make_valuetuple_pair_array(self, pairs: list[tuple[int, int]]) -> int:
        arr_name = "ValueTuple`2[]"
        arr_klass = self.classes.get(arr_name) or self.make_class(arr_name, {})
        arr = self.alloc(ARR_DATA + max(len(pairs), 1) * 8, align=16)
        self.backend.write_ptr(arr, arr_klass)
        self.backend.write_i32(arr + ARR_LEN, len(pairs))
        for i, (a, b) in enumerate(pairs):
            self.backend.write_bytes(arr + ARR_DATA + i * 8, struct.pack("<ii", a, b))
        return arr


# ---------------------------------------------------------------------------
# 1. _is_class dual-pointer validation + hole splitting + String heap classifier
# ---------------------------------------------------------------------------


def test_is_class_rejects_false_positives_and_finds_real_class():
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)

    # 伪类 1：K_SELF 对但 K_ELEM 错；伪类 2：K_ELEM 对但 K_SELF 错
    fake_bad_elem = arena.make_class(
        CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10}, valid_self=True, valid_elem=False
    )
    fake_bad_self = arena.make_class(
        CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10}, valid_self=False, valid_elem=True
    )
    real_klass = arena.make_class(
        CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10}, valid_self=True, valid_elem=True
    )

    reader = DynamicIl2CppReader(backend)
    assert reader._is_class(fake_bad_elem) is False
    assert reader._is_class(fake_bad_self) is False
    assert reader._is_class(real_klass) is True

    found = reader.find_classes((CLS_BATTLE_VIEW_SERVER_DATA,))
    assert found[CLS_BATTLE_VIEW_SERVER_DATA] == real_klass
    assert reader.str_klass == arena.str_klass


class _HoleSimBackend(MockBufferMemoryBackend):
    """在指定虚拟地址区段制造读取空洞，验证 4MB -> 64KB 精细切分不漏扫。"""

    def __init__(self, hole_start: int, hole_end: int, regions: list[tuple[int, int]]) -> None:
        super().__init__()
        self._hole_start = hole_start
        self._hole_end = hole_end
        self._explicit_regions = regions

    def read_mem(self, addr: int, size: int) -> bytes | None:
        if addr < self._hole_end and (addr + size) > self._hole_start:
            return None
        return super().read_mem(addr, size)

    def readable_ranges(
        self,
        heap: bool = True,
        *,
        max_regions: int = 16384,
    ) -> list[tuple[int, int]]:
        _ = heap
        return list(self._explicit_regions)[: max(0, int(max_regions))]


def test_hole_splitting_and_managed_heap_classification():
    base_managed = 0x3000_0000
    base_unmanaged = 0x4000_0000
    region_size = 0x4000  # 16 KB region, chunk_size=8KB, piece_size=1KB, hole at +0x1000..+0x1400
    backend = _HoleSimBackend(
        hole_start=base_managed + 0x1000,
        hole_end=base_managed + 0x1400,
        regions=[(base_managed, region_size), (base_unmanaged, 0x2000)],
    )
    backend.allocate_zero_region(base_managed, region_size)
    backend.allocate_zero_region(base_unmanaged, 0x2000)

    arena = _Il2CppArena(backend, base=base_managed + 0x100)
    k_target = arena.make_class("ProbeTarget", {"_val": 0x10})

    # 在空洞之前放 1 个对象，空洞之后放 1 个对象 + 10 个 System.String 对象
    obj_before = base_managed + 0x0E00
    backend.write_ptr(obj_before, k_target)

    obj_after = base_managed + 0x1800
    backend.write_ptr(obj_after, k_target)

    for i in range(10):
        s_addr = base_managed + 0x2000 + i * 0x40
        backend.write_ptr(s_addr, arena.str_klass)
        backend.write_i32(s_addr + STRING_LEN, 1)

    reader = DynamicIl2CppReader(backend, chunk_size=0x2000, piece_size=0x400)
    reader.klass["ProbeTarget"] = k_target
    reader.str_klass = arena.str_klass

    hits = reader.find_objects(("ProbeTarget",))
    assert reader.holes >= 1
    assert obj_before in hits["ProbeTarget"]
    assert obj_after in hits["ProbeTarget"]
    assert reader.managed[(base_managed, region_size)] is True
    assert reader.managed[(base_unmanaged, 0x2000)] is False

    # 第 2 遍应跳过非托管块，第 6 遍全扫一次
    backend._read_log.clear()
    reader.find_objects(("ProbeTarget",))
    assert not backend.was_range_read(base_unmanaged, 0x2000)

    for _ in range(4):  # passes 3, 4, 5, 6 (pass 6 triggers full rescan)
        reader.find_objects(("ProbeTarget",))
    assert backend.was_range_read(base_unmanaged, 0x2000)


# ---------------------------------------------------------------------------
# 2. BattleViewServerData._players[0/1] + stale view tracking + privacy
# ---------------------------------------------------------------------------


def test_battle_view_server_data_players_stale_tracking_and_privacy():
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)

    k_hand = arena.make_class(
        CLS_HAND_CARD_MPO,
        {
            "<UniqueId>k__BackingField": 0x10,
            "<CardId>k__BackingField": 0x14,
            "<Cost>k__BackingField": 0x18,
            "<SpellBoostCount>k__BackingField": 0x1C,
            "<HasSpellBoost>k__BackingField": 0x20,
        },
    )
    k_field = arena.make_class(
        CLS_FIELD_CARD_MPO,
        {
            "<UniqueId>k__BackingField": 0x10,
            "<CardId>k__BackingField": 0x14,
            "<Atk>k__BackingField": 0x18,
            "<Life>k__BackingField": 0x1C,
            "<MaxLife>k__BackingField": 0x20,
            "<CardType>k__BackingField": 0x24,
            "<Stack>k__BackingField": 0x28,
            "<EvolveState>k__BackingField": 0x2C,
            "<HasGuard>k__BackingField": 0x30,
            "<IsEarthSigil>k__BackingField": 0x31,
        },
    )
    k_player = arena.make_class(
        CLS_PLAYER_MPO,
        {
            "<HandCards>k__BackingField": 0x10,
            "<FieldCards>k__BackingField": 0x18,
            "<PlayedCardIds>k__BackingField": 0x20,
            "<DestroyedCardIds>k__BackingField": 0x28,
            "<DeckCount>k__BackingField": 0x30,
            "<Life>k__BackingField": 0x34,
            "<MaxLife>k__BackingField": 0x38,
            "<PP>k__BackingField": 0x3C,
            "<MaxPP>k__BackingField": 0x40,
            "<Turn>k__BackingField": 0x44,
            "<EP>k__BackingField": 0x48,
            "<MaxEP>k__BackingField": 0x4C,
            "<SEP>k__BackingField": 0x50,
            "<MaxSEP>k__BackingField": 0x54,
            "<CemeteryCount>k__BackingField": 0x58,
            "<Rally>k__BackingField": 0x5C,
            "<IsFirstSide>k__BackingField": 0x60,
            "<IsEndMulligan>k__BackingField": 0x61,
            "<Result>k__BackingField": 0x64,
        },
    )
    k_view = arena.make_class(CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10})

    def make_player_obj(turn: int, life: int, hand_cards: list[int], field_cards: list[int], plays: list[tuple[int, int]]) -> int:
        p = arena.alloc(0x70)
        backend.write_ptr(p, k_player)
        backend.write_ptr(p + 0x10, arena.make_list(hand_cards))
        backend.write_ptr(p + 0x18, arena.make_list(field_cards))
        backend.write_ptr(p + 0x20, arena.make_valuetuple_pair_array(plays))
        backend.write_ptr(p + 0x28, arena.make_valuetuple_pair_array([]))
        backend.write_i32(p + 0x30, 31)
        backend.write_i32(p + 0x34, life)
        backend.write_i32(p + 0x38, 20)
        backend.write_i32(p + 0x3C, 5)
        backend.write_i32(p + 0x40, 5)
        backend.write_i32(p + 0x44, turn)
        backend.write_i32(p + 0x48, 2)
        backend.write_i32(p + 0x4C, 2)
        backend.write_i32(p + 0x50, 2)
        backend.write_i32(p + 0x54, 2)
        backend.write_i32(p + 0x58, 4)
        backend.write_i32(p + 0x5C, 6)
        backend.write_u8(p + 0x60, 1)
        backend.write_u8(p + 0x61, 1)
        backend.write_i32(p + 0x64, 0)
        return p

    my_hc = arena.alloc(0x28)
    backend.write_ptr(my_hc, k_hand)
    backend.write_i32(my_hc + 0x10, 3)
    backend.write_i32(my_hc + 0x14, 10032120)
    backend.write_i32(my_hc + 0x18, 6)
    backend.write_i32(my_hc + 0x1C, 4)
    backend.write_u8(my_hc + 0x20, 1)

    my_fc = arena.alloc(0x40)
    backend.write_ptr(my_fc, k_field)
    backend.write_i32(my_fc + 0x10, 4)
    backend.write_i32(my_fc + 0x14, 10021110)
    backend.write_i32(my_fc + 0x18, 3)
    backend.write_i32(my_fc + 0x1C, 3)
    backend.write_i32(my_fc + 0x20, 3)
    backend.write_i32(my_fc + 0x24, 1)
    backend.write_i32(my_fc + 0x2C, 1)
    backend.write_u8(my_fc + 0x30, 1)  # HasGuard

    opp_hc = arena.alloc(0x28)
    backend.write_ptr(opp_hc, k_hand)
    backend.write_i32(opp_hc + 0x10, 43)
    backend.write_i32(opp_hc + 0x14, 10124110)

    # 旧局（已停滞）与新局（会推进 _players 数组指针）
    old_me = make_player_obj(turn=10, life=2, hand_cards=[], field_cards=[], plays=[])
    old_opp = make_player_obj(turn=10, life=12, hand_cards=[], field_cards=[], plays=[])
    old_arr = arena.make_ptr_array(CLS_PLAYER_MPO, [old_me, old_opp])
    stale_view = arena.alloc(0x20)
    backend.write_ptr(stale_view, k_view)
    backend.write_ptr(stale_view + 0x10, old_arr)

    new_me = make_player_obj(
        turn=5, life=18, hand_cards=[my_hc], field_cards=[my_fc], plays=[(10031310, 0)]
    )
    # 先手第 5 回合己方行动中：对手回合数仍为 4
    new_opp = make_player_obj(turn=4, life=16, hand_cards=[opp_hc], field_cards=[], plays=[])
    new_arr_1 = arena.make_ptr_array(CLS_PLAYER_MPO, [new_me, new_opp])
    live_view = arena.alloc(0x20)
    backend.write_ptr(live_view, k_view)
    backend.write_ptr(live_view + 0x10, new_arr_1)

    reader = DualClientReader(backend=backend, client_profile="steam_intl")
    assert reader.discover_battle_roots() is True
    assert reader.battle_view_server_data_address == live_view
    # 动态反射路径独立保存 MPO 指针，不污染旧版 me_mpo_address
    assert reader.me_mpo_address is None

    # 模拟旧局不动、新局收到新状态换新 _players 数组
    new_arr_2 = arena.make_ptr_array(CLS_PLAYER_MPO, [new_me, new_opp])
    backend.write_ptr(live_view + 0x10, new_arr_2)
    assert reader.dynamic_reader is not None
    active = reader.dynamic_reader.select_active_battle_view([stale_view, live_view])
    assert active is not None and active[0] == live_view and active[1] == new_arr_2

    backend._read_log.clear()
    frame = reader.read_frame()
    assert frame is not None
    assert frame.turn == 5
    assert frame.phase == "main"
    assert frame.is_my_turn is True
    assert frame.is_awaiting_choice is False
    assert frame.me.hp == 18
    assert frame.me.hand[0].card_id == 10032120
    assert frame.me.hand[0].spellboost == 4
    assert frame.me.field[0].evolved is True
    assert "ward" in frame.me.field[0].keywords
    assert frame.me.played_card_ids == [10031310]
    assert frame.opp.hp == 16
    assert frame.opp.hand == []
    assert frame.opp.hand_hidden == 1
    # 强隐私断言：对手未公开手牌 CardId 绝未被读取
    assert not backend.was_range_read(opp_hc + 0x14, 4)
    # 未结算时 me_result 必须为 None，绝不能伪造为 0 或判负
    assert frame.me_result is None

    # 模拟服务端写入胜负结果 Result=1 (胜) / Result=2 (负)
    backend.write_i32(new_me + 0x64, 1)
    win_frame = reader.read_frame()
    assert win_frame is not None
    assert win_frame.phase == "ended"
    assert win_frame.me_result == 1

    backend.write_i32(new_me + 0x64, 2)
    lose_frame = reader.read_frame()
    assert lose_frame is not None
    assert lose_frame.phase == "ended"
    assert lose_frame.me_result == 2

    # 旧局与本局均已终局后，discover_battle_roots 必须跳过已结束视图并清空根指针（不锁死大厅托管）
    backend.write_i32(old_me + 0x64, 2)
    assert reader.discover_battle_roots() is False
    assert reader.battle_view_server_data_address is None
    assert reader.read_frame() is None

    # 开第二局时 _players 换新数组指针且 Result=0，discover_battle_roots 立即切回活跃对局
    game2_me = make_player_obj(
        turn=1, life=20, hand_cards=[my_hc], field_cards=[], plays=[]
    )
    game2_opp = make_player_obj(turn=0, life=20, hand_cards=[opp_hc], field_cards=[], plays=[])
    game2_arr = arena.make_ptr_array(CLS_PLAYER_MPO, [game2_me, game2_opp])
    backend.write_ptr(live_view + 0x10, game2_arr)
    assert reader.discover_battle_roots() is True
    assert reader.battle_view_server_data_address == live_view
    g2_frame = reader.read_frame()
    assert g2_frame is not None
    assert g2_frame.phase == "main"
    assert g2_frame.me_result is None

    # 关键回归 (#82)：第 2 局进行中若触发重扫且 _players 尚未推进，绝不能被全局 known_views 误杀丢弃
    assert reader.discover_battle_roots() is True
    assert reader.battle_view_server_data_address == live_view
    g2_frame_after_rescan = reader.read_frame()
    assert g2_frame_after_rescan is not None
    assert g2_frame_after_rescan.phase == "main"


def test_observer_lazy_export_and_missing_lz4_clear_error(monkeypatch: pytest.MonkeyPatch):
    import svwb_ai.observer as obs_pkg
    import svwb_ai.observer.master_memory as mm_mod

    # PEP 562 延迟导出可正常访问 MasterMemoryReader 且不破坏 observer 包导入
    assert obs_pkg.MasterMemoryReader is mm_mod.MasterMemoryReader
    with pytest.raises(AttributeError):
        _ = obs_pkg.__getattr__("NoSuchExportSymbol")

    # 生成真实 LZ4 压缩的 MasterMemory 字节，再模拟运行环境缺失 lz4
    compressed_blob = build_master_memory_bytes({"CardMaster": [[10001110, 10001110]]}, compress=True)
    monkeypatch.setattr(mm_mod, "_lz4_block", None)
    reader_mm = mm_mod.MasterMemoryReader.from_bytes(compressed_blob)
    with pytest.raises(RuntimeError, match="lz4"):
        reader_mm.table("CardMaster")


def test_deck_tracker_cache_thread_safety_and_save_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    import threading

    cache = DeckTrackerCache(store_path=tmp_path / "decks.json")
    errors: list[Exception] = []

    def _writer(tid: int) -> None:
        try:
            for i in range(15):
                cid = 10021110 + (tid * 100 + i)
                deck = RawDeckInfo(
                    deck_id=tid * 100 + i + 1,
                    name=f"并发卡组_{tid}_{i}",
                    class_id=2,
                    deck_format_id=2,
                    cards=[(cid, 40)],
                    order=[cid] * 40,
                    is_own=True,
                )
                cache.update([deck])
                _ = cache.list_decks()
                _ = cache.identify_active_deck([Counter({cid: 1})], {cid})
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(cache.list_decks()) > 0

    # 保存到目录路径触发 OSError 时应记录 warning 而不是静默吞掉
    bad_dir = tmp_path / "dir_as_file"
    bad_dir.mkdir()
    bad_cache = DeckTrackerCache(store_path=bad_dir)
    sample = RawDeckInfo(1, "测试", 4, 2, [(10041310, 40)], [10041310] * 40, True)
    with caplog.at_level("WARNING"):
        bad_cache.update([sample])
    assert any("保存本地卡组缓存" in rec.getMessage() for rec in caplog.records)


def test_memory_backend_readable_ranges_base_contract_and_max_regions():
    import inspect
    from svwb_ai.observer.il2cpp_readonly import MemoryBackend, Win32ReadProcessMemoryBackend

    base_sig = inspect.signature(MemoryBackend.readable_ranges)
    win_sig = inspect.signature(Win32ReadProcessMemoryBackend.readable_ranges)
    mock_sig = inspect.signature(MockBufferMemoryBackend.readable_ranges)
    assert "max_regions" in base_sig.parameters
    assert list(base_sig.parameters) == list(win_sig.parameters) == list(mock_sig.parameters)

    mem = MockBufferMemoryBackend()
    mem.allocate_zero_region(0x1000, 0x20)
    mem.allocate_zero_region(0x2000, 0x20)
    mem.allocate_zero_region(0x3000, 0x20)
    assert len(mem.readable_ranges(heap=True, max_regions=2)) == 2
    assert len(mem.readable_ranges(max_regions=16384)) == 3


def test_layout_error_vs_reflection_error():
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)
    k_broken = arena.make_class(CLS_BATTLE_VIEW_SERVER_DATA, {"_renamedPlayers": 0x10})
    obj = arena.alloc(0x20)
    backend.write_ptr(obj, k_broken)

    rd = DynamicIl2CppReader(backend)
    with pytest.raises(LayoutError):
        rd.read_battle_players(obj)

    other_obj = arena.alloc(0x20)
    backend.write_ptr(other_obj, arena.str_klass)
    with pytest.raises(ReflectionError):
        rd.read_battle_players(other_obj)


def test_battle_view_server_data_opponent_turn_choice_and_indeterminate_never_fake_my_turn():
    """回归：对手回合 is_my_turn=False、待选弹窗 is_awaiting_choice=True、未知态绝不伪造 True。"""
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)

    k_player = arena.make_class(
        CLS_PLAYER_MPO,
        {
            "<HandCards>k__BackingField": 0x10,
            "<FieldCards>k__BackingField": 0x18,
            "<PlayedCardIds>k__BackingField": 0x20,
            "<DeckCount>k__BackingField": 0x28,
            "<Life>k__BackingField": 0x2C,
            "<Turn>k__BackingField": 0x30,
            "<IsFirstSide>k__BackingField": 0x34,
            "<IsEndMulligan>k__BackingField": 0x35,
            "<Result>k__BackingField": 0x38,
        },
    )
    k_view_explicit = arena.make_class(
        CLS_BATTLE_VIEW_SERVER_DATA,
        {
            "_players": 0x10,
            "_isMyTurn": 0x18,
            "_isSelecting": 0x19,
        },
    )

    def make_mpo(turn: int, first: int) -> int:
        p = arena.alloc(0x40)
        backend.write_ptr(p, k_player)
        backend.write_ptr(p + 0x10, arena.make_list([]))
        backend.write_ptr(p + 0x18, arena.make_list([]))
        backend.write_ptr(p + 0x20, arena.make_valuetuple_pair_array([]))
        backend.write_i32(p + 0x28, 30)
        backend.write_i32(p + 0x2C, 20)
        backend.write_i32(p + 0x30, turn)
        backend.write_u8(p + 0x34, first)
        backend.write_u8(p + 0x35, 1)  # ended mulligan
        backend.write_i32(p + 0x38, 0)
        return p

    me_p = make_mpo(turn=4, first=1)
    opp_p = make_mpo(turn=4, first=0)
    arr = arena.make_ptr_array(CLS_PLAYER_MPO, [me_p, opp_p])
    view = arena.alloc(0x28)
    backend.write_ptr(view, k_view_explicit)
    backend.write_ptr(view + 0x10, arr)
    backend.write_u8(view + 0x18, 0)  # _isMyTurn = False
    backend.write_u8(view + 0x19, 1)  # _isSelecting = True

    reader = DualClientReader(backend=backend, client_profile="cn_mumu")
    assert reader.discover_battle_roots() is True
    frame_opp = reader.read_frame()
    assert frame_opp is not None
    assert frame_opp.phase == "opponent"
    assert frame_opp.is_my_turn is False
    assert frame_opp.is_awaiting_choice is True

    # 场景 2：无显式 _isMyTurn 字段，按先手回合数 (me.turn=4, opp.turn=4 -> 对手第 4 回合) 判定
    backend2 = MockBufferMemoryBackend()
    arena2 = _Il2CppArena(backend2)
    k_p2 = arena2.make_class(
        CLS_PLAYER_MPO,
        {
            "<HandCards>k__BackingField": 0x10,
            "<FieldCards>k__BackingField": 0x18,
            "<PlayedCardIds>k__BackingField": 0x20,
            "<DeckCount>k__BackingField": 0x28,
            "<Life>k__BackingField": 0x2C,
            "<Turn>k__BackingField": 0x30,
            "<IsFirstSide>k__BackingField": 0x34,
            "<IsEndMulligan>k__BackingField": 0x35,
        },
    )
    k_v2 = arena2.make_class(CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10})

    def make_mpo2(turn: int, first: int) -> int:
        p = arena2.alloc(0x40)
        backend2.write_ptr(p, k_p2)
        backend2.write_ptr(p + 0x10, arena2.make_list([]))
        backend2.write_ptr(p + 0x18, arena2.make_list([]))
        backend2.write_ptr(p + 0x20, arena2.make_valuetuple_pair_array([]))
        backend2.write_i32(p + 0x28, 30)
        backend2.write_i32(p + 0x2C, 20)
        backend2.write_i32(p + 0x30, turn)
        backend2.write_u8(p + 0x34, first)
        backend2.write_u8(p + 0x35, 1)
        return p

    m2_me = make_mpo2(turn=4, first=1)
    m2_opp = make_mpo2(turn=4, first=0)
    v2 = arena2.alloc(0x20)
    backend2.write_ptr(v2, k_v2)
    backend2.write_ptr(v2 + 0x10, arena2.make_ptr_array(CLS_PLAYER_MPO, [m2_me, m2_opp]))

    r2 = DualClientReader(backend=backend2, client_profile="steam_intl")
    assert r2.discover_battle_roots() is True
    f2 = r2.read_frame()
    assert f2 is not None
    assert f2.phase == "opponent"
    assert f2.is_my_turn is False

    # 场景 3：无法确认回合归属（无显式字段、无可操作列表、_players 仅含 1 项缺对手回合数）-> 严禁伪造 True
    backend2.write_ptr(v2 + 0x10, arena2.make_ptr_array(CLS_PLAYER_MPO, [m2_me]))
    f_indet = r2.read_frame()
    assert f_indet is not None
    assert f_indet.phase == "unknown"
    assert f_indet.is_my_turn is False


def test_discover_records_layout_error_and_dynamic_failure_does_not_fallback_to_legacy():
    """回归：LayoutError 记录到 last_error、动态读帧失败直接返回 None 不回退旧读取器、扫描预算生效。"""
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)
    k_broken = arena.make_class(CLS_BATTLE_VIEW_SERVER_DATA, {"_renamedPlayers": 0x10})
    broken_view = arena.alloc(0x20)
    backend.write_ptr(broken_view, k_broken)

    reader = DualClientReader(backend=backend, client_profile="cn_mumu")
    assert reader.discover_battle_roots(max_scan_mb=4, timeout_sec=1.0) is False
    assert reader.last_error is not None and "LayoutError" in reader.last_error

    # 动态路径命中但读取撕裂 -> 必须直接返回 None，绝不回退旧读取器
    backend2 = MockBufferMemoryBackend()
    arena2 = _Il2CppArena(backend2)
    k_p = arena2.make_class(
        CLS_PLAYER_MPO,
        {
            "<HandCards>k__BackingField": 0x10,
            "<FieldCards>k__BackingField": 0x18,
            "<PlayedCardIds>k__BackingField": 0x20,
            "<DeckCount>k__BackingField": 0x28,
            "<Life>k__BackingField": 0x2C,
            "<Turn>k__BackingField": 0x30,
            "<IsFirstSide>k__BackingField": 0x34,
            "<IsEndMulligan>k__BackingField": 0x35,
        },
    )
    k_v = arena2.make_class(CLS_BATTLE_VIEW_SERVER_DATA, {"_players": 0x10})
    p0 = arena2.alloc(0x40)
    backend2.write_ptr(p0, k_p)
    backend2.write_ptr(p0 + 0x10, arena2.make_list([]))
    backend2.write_ptr(p0 + 0x18, arena2.make_list([]))
    backend2.write_ptr(p0 + 0x20, arena2.make_valuetuple_pair_array([]))
    backend2.write_i32(p0 + 0x28, 30)
    backend2.write_i32(p0 + 0x2C, 20)
    backend2.write_i32(p0 + 0x30, 2)
    backend2.write_u8(p0 + 0x34, 1)
    backend2.write_u8(p0 + 0x35, 1)

    arr1 = arena2.make_ptr_array(CLS_PLAYER_MPO, [p0])
    arr2 = arena2.make_ptr_array(CLS_PLAYER_MPO, [p0])
    v = arena2.alloc(0x20)
    backend2.write_ptr(v, k_v)
    backend2.write_ptr(v + 0x10, arr1)

    r2 = DualClientReader(backend=backend2, client_profile="cn_mumu", me_mpo_address=p0)
    r2.battle_view_server_data_address = v
    # 读盘二次校验 _players 指针时突变为 arr2 模拟撕裂帧 -> 即使 me_mpo_address 有效也必须返回 None
    backend2.mutate_on_read(v, trigger_read_count=4, patch_offset=0x10, new_bytes=struct.pack("<Q", arr2))
    assert r2.read_frame() is None

    # 扫描超时预算生效：deadline=0.0 时不扫堆直接返回空
    rd = DynamicIl2CppReader(backend2)
    assert rd.find_classes((CLS_BATTLE_VIEW_SERVER_DATA,), deadline=0.0) == {}


# ---------------------------------------------------------------------------
# 3. DeckInfoList -> DeckInfo + DeckTrackerCache + deck_start / pick_deck
# ---------------------------------------------------------------------------


def test_deck_info_list_skip_cpu_and_pick_deck_uid_cache(tmp_path: Path):
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)

    k_card = arena.make_class(CLS_DECK_CARD_INFO, {"CardId": 0x10, "NumberOfSheets": 0x14})
    k_deck = arena.make_class(
        CLS_DECK_INFO,
        {
            "DeckId": 0x10,
            "DeckName": 0x18,
            "ClassId": 0x20,
            "DeckFormatId": 0x24,
            "CardList": 0x28,
        },
    )
    k_list = arena.make_class(
        CLS_DECK_INFO_LIST, {"DeckFormat": 0x10, "DeckInfoDataList": 0x18}
    )

    def make_deck_obj(deck_id: int, name: str, cls_id: int, fmt_id: int, cards: list[tuple[int, int]]) -> int:
        c_ptrs = []
        for cid, cnt in cards:
            c = arena.alloc(0x20)
            backend.write_ptr(c, k_card)
            backend.write_i32(c + 0x10, cid)
            backend.write_i32(c + 0x14, cnt)
            c_ptrs.append(c)
        d = arena.alloc(0x38)
        backend.write_ptr(d, k_deck)
        backend.write_i32(d + 0x10, deck_id)
        backend.write_ptr(d + 0x18, arena.make_string(name))
        backend.write_i32(d + 0x20, cls_id)
        backend.write_i32(d + 0x24, fmt_id)
        backend.write_ptr(d + 0x28, arena.make_list(c_ptrs))
        return d

    # 自组卡组 A 与仅差 1 张的自组卡组 B、官方预设 90、电脑卡组 127
    cards_a = [(10021110, 3), (10021120, 3), (10021130, 34)]
    cards_b = [(10021110, 3), (10021120, 2), (10021140, 1), (10021130, 34)]
    d_own_a = make_deck_obj(101, "皇室快攻A", 2, 1, cards_a)
    d_own_b = make_deck_obj(102, "皇室快攻B", 2, 1, cards_b)
    d_preset = make_deck_obj(201, "官方预设皇室", 2, 90, cards_a)
    d_cpu = make_deck_obj(999, "练习电脑", 2, 127, cards_a)

    deck_list = arena.alloc(0x28)
    backend.write_ptr(deck_list, k_list)
    backend.write_i32(deck_list + 0x10, 1)
    backend.write_ptr(deck_list + 0x18, arena.make_list([d_own_a, d_own_b, d_preset, d_cpu]))

    cache_file = tmp_path / "decks_cache.json"
    reader = DualClientReader(backend=backend, deck_cache_path=cache_file)
    decks = reader.read_lobby_decks()

    # 赛制 127 必须被过滤；相同牌表的官方预设 90 让位于自组卡组
    assert all(d.deck_format_id != 127 for d in decks)
    names = {d.name for d in decks}
    assert "皇室快攻A" in names and "皇室快攻B" in names
    assert "练习电脑" not in names
    assert cache_file.is_file()

    # 重载本地持久化缓存
    reloaded = DeckTrackerCache(store_path=cache_file)
    assert len(reloaded.list_decks()) == 2

    # UID 顺序精准识别（牌表只差 1 张，UID 3 起始 + 85 号衍生 token）
    order_b = [10021110] * 3 + [10021120] * 2 + [10021140] + [10021130] * 34
    assert deck_start(order_b, {3: 10021110, 8: 10021140, 85: 90000001}) == 3
    picked, choices = reloaded.identify_active_deck(
        hands=[Counter({10021110: 1, 10021140: 1})],
        seen={10021110, 10021140},
        uids={3: 10021110, 8: 10021140, 85: 90000001},
    )
    assert picked is not None and picked.name == "皇室快攻B"
    assert choices == []

    # 降级：无 UID，仅手牌 + own 优先于 preset
    d_own_only = RawDeckInfo(1, "自组", 2, 1, cards_a, [c for c, n in cards_a for _ in range(n)], True)
    d_pre_only = RawDeckInfo(2, "预设", 2, 93, cards_a, [c for c, n in cards_a for _ in range(n)], False)
    winner, ambig = pick_deck([d_pre_only, d_own_only], [Counter({10021110: 2})], {10021110, 10021120}, None)
    assert winner is d_own_only and ambig == []


# ---------------------------------------------------------------------------
# 4. MissionSection / MissionData / DailyMissionElementView & VictoryRewardCampaign
# ---------------------------------------------------------------------------


def test_read_missions_and_victory_reward_campaign():
    backend = MockBufferMemoryBackend()
    arena = _Il2CppArena(backend)

    k_tmp = arena.make_class("TMP_Text", {"m_text": 0x10}, namespace="TMPro")
    k_reward = arena.make_class(
        CLS_MISSION_REWARD_DATA,
        {"RewardType": 0x10, "RewardDetailId": 0x14, "RewardNumber": 0x18},
    )
    k_mdata = arena.make_class(
        CLS_MISSION_DATA,
        {
            "MissionId": 0x10,
            "AchieveCondition": 0x14,
            "MissionStatus": 0x18,
            "RequireCount": 0x1C,
            "ProgressCount": 0x20,
            "MissionRewards": 0x28,
            "IsLimited": 0x30,
        },
    )
    k_msec = arena.make_class(
        CLS_MISSION_SECTION, {"SectionType": 0x10, "Missions": 0x18}
    )
    k_mview = arena.make_class(
        CLS_DAILY_MISSION_VIEW,
        {"_missionId": 0x10, "_missionNameText": 0x18, "_changeButton": 0x20},
    )
    k_victory = arena.make_class(
        CLS_VICTORY_REWARD_CAMPAIGN,
        {
            "_victoryCampaignObject": 0x10,
            "_victoryCampaignBoxNumberText": 0x18,
            "_victoryCampaignDailyBoxText": 0x20,
            "_victoryCampaignGoldBoxText": 0x28,
            "_rewardCount": 0x30,
        },
    )

    def make_tmp(text: str) -> int:
        obj = arena.alloc(0x20)
        backend.write_ptr(obj, k_tmp)
        backend.write_ptr(obj + 0x10, arena.make_string(text))
        return obj

    r1 = arena.alloc(0x20)
    backend.write_ptr(r1, k_reward)
    backend.write_i32(r1 + 0x10, 1)
    backend.write_i32(r1 + 0x14, 100)
    backend.write_i32(r1 + 0x18, 250)

    m1 = arena.alloc(0x38)
    backend.write_ptr(m1, k_mdata)
    backend.write_i32(m1 + 0x10, 8)
    backend.write_i32(m1 + 0x14, 1008)
    backend.write_i32(m1 + 0x18, 1)  # active
    backend.write_i32(m1 + 0x1C, 2)  # require
    backend.write_i32(m1 + 0x20, 1)  # progress
    backend.write_ptr(m1 + 0x28, arena.make_list([r1]))
    backend.write_u8(m1 + 0x30, 0)

    m2 = arena.alloc(0x38)
    backend.write_ptr(m2, k_mdata)
    backend.write_i32(m2 + 0x10, 28)
    backend.write_i32(m2 + 0x14, 1028)
    backend.write_i32(m2 + 0x18, 1)
    backend.write_i32(m2 + 0x1C, 1)
    backend.write_i32(m2 + 0x20, 0)
    backend.write_ptr(m2 + 0x28, arena.make_list([]))
    backend.write_u8(m2 + 0x30, 1)

    sec = arena.alloc(0x28)
    backend.write_ptr(sec, k_msec)
    backend.write_i32(sec + 0x10, 1)
    backend.write_ptr(sec + 0x18, arena.make_list([m1, m2]))

    # DailyMissionElementView 为 mission 8 提供标题和可换任务按钮；mission 28 留给 MasterMemory 补齐标题
    btn_dummy = arena.alloc(0x10)
    mv1 = arena.alloc(0x30)
    backend.write_ptr(mv1, k_mview)
    backend.write_i32(mv1 + 0x10, 8)
    backend.write_ptr(mv1 + 0x18, make_tmp("在对战中胜利2次"))
    backend.write_ptr(mv1 + 0x20, btn_dummy)

    # VictoryRewardCampaign
    camp_obj = arena.alloc(0x10)
    vc = arena.alloc(0x40)
    backend.write_ptr(vc, k_victory)
    backend.write_ptr(vc + 0x10, camp_obj)
    backend.write_ptr(vc + 0x18, make_tmp("3/5"))
    backend.write_ptr(vc + 0x20, make_tmp("今日剩余2个"))
    backend.write_ptr(vc + 0x28, arena.make_string("金箱出现中"))
    backend.write_i32(vc + 0x30, 3)

    # 合成迷你 MasterMemory 验证任务标题兜底
    mm_bytes = build_master_memory_bytes(
        {
            "CardMaster": [[10001110, 10001110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "c9hM"]],
            "MissionMaster": [[8, 8, 1, 4, 0]],
            "MasterTextLabel": [
                ["MissionNameText_0008", "在对战中胜利2次"],
                ["MissionNameText_0028", "创建【影之诗乐园】的虚拟形象"],
            ],
        }
    )
    mm = MasterMemoryReader.from_bytes(mm_bytes)

    reader = DualClientReader(backend=backend)
    missions = reader.read_daily_missions(master=mm)
    by_id = {m.mission_id: m for m in missions}
    assert set(by_id) == {8, 28}
    assert by_id[8].progress == 1 and by_id[8].require == 2
    assert by_id[8].reward_number == 250 and by_id[8].can_reroll is True
    assert by_id[8].title == "在对战中胜利2次"
    assert by_id[28].is_limited is True and by_id[28].can_reroll is False
    assert by_id[28].title == "创建【影之诗乐园】的虚拟形象"

    chest = reader.read_victory_chest()
    assert chest.campaign_active is True
    assert chest.reward_count == 3
    assert chest.box_number_text == "3/5"
    assert chest.daily_box_text == "今日剩余2个"
    assert chest.gold_box_text == "金箱出现中"


# ---------------------------------------------------------------------------
# 5. MasterMemory pure-Python MessagePack + LZ4Block + XOR + auto-discovery
# ---------------------------------------------------------------------------


def test_pure_python_msgpack_lz4_xor_and_synthetic_discovery(tmp_path: Path):
    sample = {
        "nil": None,
        "flags": [True, False],
        "ints": [0, 42, -1, -32, -128, -32768, -2_000_000_000, 255, 65535, 100_000_000, 1 << 40],
        "float": 3.5,
        "bytes": b"\x00\x01\xffabc",
        "text": "影之诗：超凡世界",
        "nested": [{"k": [1, 2, 3]}],
    }
    raw = pack_msgpack(sample)
    assert unpack_msgpack(raw, force_pure_python=True) == sample
    compressed = make_lz4_block(raw)
    assert unpack_msgpack(compressed, force_pure_python=True) == sample

    # XOR 往返（含负数 64 位种子与非 8 字节对齐长度）
    payload = b"MasterMemory-XOR-Payload-123"
    assert xor_asset_bytes(payload, 0) == payload
    seed = -5899092818519516302
    enc = xor_asset_bytes(payload, seed)
    assert enc != payload
    assert xor_asset_bytes(enc, seed) == payload

    # 合成国服明文 meta + XOR 加密 mastermemory.bytes 自动定位测试
    pdir = tmp_path / "Game_Data" / "Persistent"
    h = "ABCDEF1234567890"
    dat_file = pdir / "dat" / h[:2] / h
    dat_file.parent.mkdir(parents=True)
    mm_plain = build_master_memory_bytes(
        {
            "CardMaster": [[10001110, 10001110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "c9hM"]],
            "MissionMaster": [[1, 1, 1, 1, 0]],
            "MasterTextLabel": [["MissionNameText_0001", "使用20次随从"]],
            "BattlePassMissionMaster": [[16, 0, 0, 0]],
            "BoxGrade": [[1, 1, 1, 0, 1]],
        }
    )
    xor_e = 0x1122334455667788
    dat_file.write_bytes(xor_asset_bytes(mm_plain, xor_e))

    con = sqlite3.connect(pdir / "meta")
    con.execute("CREATE TABLE a (n TEXT, h TEXT, e INTEGER)")
    con.execute("INSERT INTO a VALUES (?, ?, ?)", ("Master/mastermemory.bytes", h, xor_e))
    con.commit()
    con.close()

    hit = MasterMemoryReader.discover_with_xor(extra_roots=[tmp_path])
    assert hit is not None
    found_path, found_xor = hit
    assert found_path == dat_file and found_xor == xor_e

    mm = MasterMemoryReader.from_file(found_path, xor_key=found_xor, force_pure_python=True)
    assert mm.card_base_map() == {10001110: 10001110}
    assert mm.card_hash_map() == {10001110: "c9hM"}
    assert mm.mission_definitions()[1]["title"] == "使用20次随从"
    assert len(mm.battle_pass_missions()) == 1
    assert len(mm.box_grades()) == 1


def test_real_local_master_memory_integration():
    path = MasterMemoryReader.discover()
    if path is None:
        pytest.skip("本机未安装国服或 Steam 影之诗WB，跳过真实 MasterMemory 集成测试")

    mm = MasterMemoryReader.from_file(path, force_pure_python=True)
    tables = mm.tables()
    assert len(tables) >= 100
    assert "CardMaster" in tables
    assert "MissionMaster" in tables
    assert "MasterTextLabel" in tables
    assert "BattlePassMissionMaster" in tables
    assert "BoxGrade" in tables

    card_base = mm.card_base_map()
    card_hash = mm.card_hash_map()
    labels = mm.text_labels()
    missions = mm.mission_definitions()
    bp = mm.battle_pass_missions()
    boxes = mm.box_grades()

    assert len(card_base) >= 5000
    assert len(card_hash) >= 5000
    assert len(labels) >= 10000
    assert len(missions) >= 11
    assert any("胜利" in m["title"] for m in missions.values())
    assert len(bp) >= 50
    assert len(boxes) >= 10
