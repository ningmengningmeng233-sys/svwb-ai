"""Task 6 TDD 测试：零注入双端 IL2CPP 感知器、防撕裂校验、隐私门控与 MatchLedger。"""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from svwb_ai import swb_core

from svwb_ai.observer.schema_extractor import DEFAULT_CN_METADATA_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
CN_METADATA_PATH = DEFAULT_CN_METADATA_PATH
SCHEMA_JSON_PATH = REPO_ROOT / "data" / "il2cpp_schema.json"


@pytest.fixture(scope="module", autouse=True)
def _ensure_bundle():
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 1064
    assert rules == 1382


# ---------------------------------------------------------------------------
# 1. Real CN v31 metadata extraction + dual-client schema persistence
# ---------------------------------------------------------------------------


def test_static_metadata_v31_extraction_on_real_cn_client():
    from svwb_ai.observer.schema_extractor import (
        build_dual_client_schema,
        extract_il2cpp_schema,
    )

    if not CN_METADATA_PATH.is_file():
        pytest.skip(f"未找到国服元数据文件: {CN_METADATA_PATH}")

    schema = extract_il2cpp_schema(CN_METADATA_PATH)
    assert schema["version"] == 31
    classes = schema["classes"]

    required_classes = {
        "BattleManagerBase": ("BattlePlayer", "BattleEnemy"),
        "BattlePlayerView": ("<DetailOpenCard>k__BackingField",),
        "BattlePlayerViewBase": ("_battlePlayer", "SelectCardList", "SelectedCardList"),
        "BattleStatePlayerMpo": (
            "<HandCards>k__BackingField",
            "<FieldCards>k__BackingField",
            "<Rally>k__BackingField",
            "<PlayedCardIds>k__BackingField",
            "<DestroyedCardIds>k__BackingField",
        ),
        "BattleHandCardMpo": (
            "<UniqueId>k__BackingField",
            "<CardId>k__BackingField",
            "<SpellBoostCount>k__BackingField",
        ),
        "BattleFieldCardMpo": (
            "<UniqueId>k__BackingField",
            "<CardId>k__BackingField",
            "<Stack>k__BackingField",
            "<Evidence>k__BackingField",
        ),
    }
    for cls_name, expected_fields in required_classes.items():
        assert cls_name in classes, f"缺少类 {cls_name}"
        field_list = classes[cls_name]
        for fname in expected_fields:
            assert fname in field_list, f"{cls_name} 缺少字段 {fname}"

    dual = build_dual_client_schema(
        cn_metadata_path=CN_METADATA_PATH,
        output_path=SCHEMA_JSON_PATH,
    )
    assert SCHEMA_JSON_PATH.is_file()
    persisted = json.loads(SCHEMA_JSON_PATH.read_text(encoding="utf-8"))
    assert "cn_mumu" in persisted["profiles"]
    assert "steam_intl" in persisted["profiles"]
    assert persisted["profiles"]["cn_mumu"]["extracted_from_binary"] is True
    assert persisted["profiles"]["cn_mumu"]["battle_root"] == "BattleManagerBase"
    assert persisted["profiles"]["steam_intl"]["battle_root"] == "BattleView"
    assert (
        "<IsOpenOpponentHand>k__BackingField"
        in persisted["profiles"]["steam_intl"]["classes"]["HandCardView"]
    )
    assert dual["profiles"]["cn_mumu"]["classes"]["BattleStatePlayerMpo"]


# ---------------------------------------------------------------------------
# Helpers to build an authentic IL2CPP object graph inside MockBufferMemoryBackend
# ---------------------------------------------------------------------------


class _MockLayoutBuilder:
    """在 MockBufferMemoryBackend 中按真实 Il2CppClass + FieldInfo 布局构造对象。"""

    def __init__(self, backend) -> None:
        self.backend = backend
        self.cursor = 0x1000_0000

    def alloc(self, size: int, align: int = 16) -> int:
        self.cursor = (self.cursor + align - 1) & ~(align - 1)
        addr = self.cursor
        self.backend.write_bytes(addr, b"\x00" * size)
        self.cursor += size
        return addr

    def alloc_cstr(self, text: str) -> int:
        raw = text.encode("ascii") + b"\x00"
        addr = self.alloc(len(raw), align=8)
        self.backend.write_bytes(addr, raw)
        return addr

    def make_class(
        self,
        name: str,
        field_offsets: dict[str, int],
        parent_klass: int = 0,
    ) -> int:
        klass = self.alloc(256, align=16)
        name_ptr = self.alloc_cstr(name)
        self.backend.write_ptr(klass + 16, name_ptr)
        self.backend.write_ptr(klass + 88, parent_klass)

        n = len(field_offsets)
        table = self.alloc((n + 1) * 32, align=16)
        self.backend.write_ptr(klass + 128, table)
        for idx, (fname, offset) in enumerate(field_offsets.items()):
            f_name_ptr = self.alloc_cstr(fname)
            entry = struct.pack("<QQQii", f_name_ptr, 0, klass, offset, idx + 1)
            self.backend.write_bytes(table + idx * 32, entry)
        # Sentinel entry whose owner != klass
        self.backend.write_bytes(table + n * 32, struct.pack("<QQQii", 0, 0, 0, 0, 0))
        return klass

    def make_list(self, item_ptrs: list[int], capacity: int = 16) -> tuple[int, int]:
        cap = max(capacity, len(item_ptrs), 4)
        array_addr = self.alloc(32 + cap * 8, align=16)
        self.backend.write_i32(array_addr + 24, cap)
        for idx, ptr in enumerate(item_ptrs):
            self.backend.write_ptr(array_addr + 32 + idx * 8, ptr)
        list_addr = self.alloc(32, align=16)
        self.backend.write_ptr(list_addr + 16, array_addr)
        self.backend.write_i32(list_addr + 24, len(item_ptrs))
        return list_addr, array_addr


def _build_steam_mock_scene(
    *,
    opp_cards: list[tuple[int, int, int]],
    ally_cards: list[tuple[int, int]] | None = None,
):
    from svwb_ai.observer.il2cpp_readonly import MockBufferMemoryBackend

    backend = MockBufferMemoryBackend(process_id=4321, identity=99887766)
    lb = _MockLayoutBuilder(backend)

    klass_hand_card = lb.make_class(
        "HandCardView",
        {
            "<UniqueId>k__BackingField": 0x10,
            "<CardId>k__BackingField": 0x14,
            "<IsOpenOpponentHand>k__BackingField": 0x18,
            "<Cost>k__BackingField": 0x1C,
        },
    )
    klass_player_base = lb.make_class(
        "BattlePlayerView",
        {
            "_handCards": 0x20,
            "_fieldCards": 0x28,
            "_life": 0x30,
            "_pp": 0x34,
            "_maxPp": 0x38,
            "_ep": 0x3C,
            "_sep": 0x40,
            "_deckCount": 0x44,
            "_cemeteryCount": 0x48,
            "_classId": 0x4C,
        },
    )
    klass_oppo = lb.make_class(
        "BattlePlayerViewOppo",
        {
            "_returnDeckRegisteredCards": 0x50,
        },
        parent_klass=klass_player_base,
    )
    klass_battle_view = lb.make_class(
        "BattleView",
        {
            "_allyPlayer": 0x10,
            "_oppoPlayer": 0x18,
            "IsReceivedResponseBattleEnd": 0x20,
            "_isRetired": 0x21,
            "_isFinishResultCutin": 0x22,
            "<IsFinishedMulligan>k__BackingField": 0x23,
            "_turn": 0x24,
            "_isMyTurn": 0x28,
            "_isFirst": 0x29,
            "_isAwaitingChoice": 0x2A,
        },
    )

    opp_card_ptrs: list[int] = []
    opp_card_id_addrs: list[tuple[int, int, int]] = []
    for uid, cid, is_open in opp_cards:
        c = lb.alloc(0x30)
        backend.write_ptr(c, klass_hand_card)
        backend.write_i32(c + 0x10, uid)
        backend.write_i32(c + 0x14, cid)
        backend.write_u8(c + 0x18, is_open)
        backend.write_i32(c + 0x1C, 2)
        opp_card_ptrs.append(c)
        opp_card_id_addrs.append((c + 0x10, c + 0x14, is_open))

    opp_hand_list, opp_hand_array = lb.make_list(opp_card_ptrs)
    opp_field_list, _ = lb.make_list([])
    opp_ret_list, _ = lb.make_list([])

    oppo = lb.alloc(0x60)
    backend.write_ptr(oppo, klass_oppo)
    backend.write_ptr(oppo + 0x20, opp_hand_list)
    backend.write_ptr(oppo + 0x28, opp_field_list)
    backend.write_i32(oppo + 0x30, 20)
    backend.write_i32(oppo + 0x34, 0)
    backend.write_i32(oppo + 0x38, 3)
    backend.write_i32(oppo + 0x3C, 2)
    backend.write_i32(oppo + 0x40, 2)
    backend.write_i32(oppo + 0x44, 30)
    backend.write_i32(oppo + 0x48, 0)
    backend.write_i32(oppo + 0x4C, 7)
    backend.write_ptr(oppo + 0x50, opp_ret_list)

    ally_card_ptrs: list[int] = []
    for uid, cid in (ally_cards or [(101, 10021110)]):
        c = lb.alloc(0x30)
        backend.write_ptr(c, klass_hand_card)
        backend.write_i32(c + 0x10, uid)
        backend.write_i32(c + 0x14, cid)
        backend.write_u8(c + 0x18, 1)
        backend.write_i32(c + 0x1C, 1)
        ally_card_ptrs.append(c)

    ally_hand_list, _ = lb.make_list(ally_card_ptrs)
    ally_field_list, _ = lb.make_list([])

    ally = lb.alloc(0x60)
    backend.write_ptr(ally, klass_player_base)
    backend.write_ptr(ally + 0x20, ally_hand_list)
    backend.write_ptr(ally + 0x28, ally_field_list)
    backend.write_i32(ally + 0x30, 20)
    backend.write_i32(ally + 0x34, 3)
    backend.write_i32(ally + 0x38, 3)
    backend.write_i32(ally + 0x3C, 2)
    backend.write_i32(ally + 0x40, 2)
    backend.write_i32(ally + 0x44, 31)
    backend.write_i32(ally + 0x48, 0)
    backend.write_i32(ally + 0x4C, 2)

    view = lb.alloc(0x40)
    backend.write_ptr(view, klass_battle_view)
    backend.write_ptr(view + 0x10, ally)
    backend.write_ptr(view + 0x18, oppo)
    backend.write_u8(view + 0x20, 0)
    backend.write_u8(view + 0x21, 0)
    backend.write_u8(view + 0x22, 0)
    backend.write_u8(view + 0x23, 1)  # IsFinishedMulligan
    backend.write_i32(view + 0x24, 3)  # turn
    backend.write_u8(view + 0x28, 1)  # isMyTurn
    backend.write_u8(view + 0x29, 0)  # isFirst (0 = me went first)
    backend.write_u8(view + 0x2A, 0)  # isAwaitingChoice

    return {
        "backend": backend,
        "lb": lb,
        "view": view,
        "opp_hand_list": opp_hand_list,
        "opp_hand_array": opp_hand_array,
        "opp_card_ptrs": opp_card_ptrs,
        "opp_card_id_addrs": opp_card_id_addrs,
        "klass_hand_card": klass_hand_card,
    }


# ---------------------------------------------------------------------------
# 2. Torn read rejection + Opponent hand privacy guard (Review Focus #3)
# ---------------------------------------------------------------------------


def test_torn_memory_read_discarded_safely_and_opponent_privacy():
    from svwb_ai.observer.il2cpp_readonly import DualClientReader

    # (a0) 正向对照组：未撕裂的完整内存快照可以正常读出
    scene_ok = _build_steam_mock_scene(
        opp_cards=[(201, 90071110, 1), (202, 90071110, 1)]
    )
    reader_ok = DualClientReader(
        backend=scene_ok["backend"],
        client_profile="steam_intl",
        root_address=scene_ok["view"],
    )
    frame_ok = reader_ok.read_frame()
    assert frame_ok is not None
    assert [c.card_id for c in frame_ok.opp.hand] == [90071110, 90071110]

    # (a1) 列表头 count=2 在第二次校验回读时突变为 count=3 -> 必须返回 None 丢弃撕裂帧
    scene1 = _build_steam_mock_scene(
        opp_cards=[(201, 90071110, 1), (202, 90071110, 1)]
    )
    backend1 = scene1["backend"]
    opp_hand_list = scene1["opp_hand_list"]
    # 第一次读列表头(opp_hand_list, 32B)返回 count=2，第二次校验读该区域时改成 count=3
    backend1.mutate_on_read(
        opp_hand_list,
        trigger_read_count=2,
        patch_offset=24,
        new_bytes=struct.pack("<i", 3),
    )
    reader1 = DualClientReader(
        backend=backend1,
        client_profile="steam_intl",
        root_address=scene1["view"],
    )
    assert reader1.read_frame() is None

    # (a2) 槽位指针在校验回读时发生变化 -> 同样必须返回 None
    scene2 = _build_steam_mock_scene(
        opp_cards=[(201, 90071110, 1), (202, 90071110, 1)]
    )
    backend2 = scene2["backend"]
    opp_hand_array = scene2["opp_hand_array"]
    backend2.mutate_on_read(
        opp_hand_array + 32,
        trigger_read_count=2,
        patch_offset=8,
        new_bytes=struct.pack("<Q", scene2["opp_card_ptrs"][0]),
    )
    reader2 = DualClientReader(
        backend=backend2,
        client_profile="steam_intl",
        root_address=scene2["view"],
    )
    assert reader2.read_frame() is None

    # (a3) 重复 UniqueId（幽灵卡冲突）-> 必须返回 None
    scene3 = _build_steam_mock_scene(
        opp_cards=[(201, 90071110, 1), (201, 90071110, 1)]
    )
    reader3 = DualClientReader(
        backend=scene3["backend"],
        client_profile="steam_intl",
        root_address=scene3["view"],
    )
    assert reader3.read_frame() is None

    # (b) 对手手牌隐私门控：第 1 张 IsOpenOpponentHand=0 (内存含 10124110)，第 2 张 IsOpenOpponentHand=1 (90071110)
    scene_priv = _build_steam_mock_scene(
        opp_cards=[(301, 10124110, 0), (302, 90071110, 1)]
    )
    backend_priv = scene_priv["backend"]
    hidden_uid_addr, hidden_cid_addr, _ = scene_priv["opp_card_id_addrs"][0]

    reader_priv = DualClientReader(
        backend=backend_priv,
        client_profile="steam_intl",
        root_address=scene_priv["view"],
    )
    frame = reader_priv.read_frame()
    assert frame is not None
    assert frame.opp.hand_hidden == 1
    assert [c.card_id for c in frame.opp.hand] == [90071110]
    assert 10124110 not in [c.card_id for c in frame.opp.hand]
    # 强合规断言：隐藏手牌的 UniqueId 和 CardId 内存地址压根没有被读取！
    assert not backend_priv.was_range_read(hidden_cid_addr, 4)
    assert not backend_priv.was_range_read(hidden_uid_addr, 4)


def test_cn_mumu_mpo_reflection_and_privacy():
    from svwb_ai.observer.il2cpp_readonly import DualClientReader, MockBufferMemoryBackend

    backend = MockBufferMemoryBackend(process_id=8888, identity=55443322)
    lb = _MockLayoutBuilder(backend)

    klass_hand_mpo = lb.make_class(
        "BattleHandCardMpo",
        {
            "<UniqueId>k__BackingField": 0x10,
            "<CardId>k__BackingField": 0x14,
            "<Cost>k__BackingField": 0x18,
            "<SpellBoostCount>k__BackingField": 0x1C,
            "<HasSpellBoost>k__BackingField": 0x20,
        },
    )
    klass_field_mpo = lb.make_class(
        "BattleFieldCardMpo",
        {
            "<UniqueId>k__BackingField": 0x10,
            "<CardId>k__BackingField": 0x14,
            "<Atk>k__BackingField": 0x18,
            "<Life>k__BackingField": 0x1C,
            "<MaxLife>k__BackingField": 0x20,
            "<CardType>k__BackingField": 0x24,
            "<Countdown>k__BackingField": 0x28,
            "<Stack>k__BackingField": 0x2C,
            "<Evidence>k__BackingField": 0x30,
            "<EvolveState>k__BackingField": 0x34,
            "<IsEarthSigil>k__BackingField": 0x38,
        },
    )
    klass_mpo = lb.make_class(
        "BattleStatePlayerMpo",
        {
            "<HandCards>k__BackingField": 0x10,
            "<FieldCards>k__BackingField": 0x18,
            "<DeckCount>k__BackingField": 0x20,
            "<Life>k__BackingField": 0x24,
            "<MaxLife>k__BackingField": 0x28,
            "<PP>k__BackingField": 0x2C,
            "<MaxPP>k__BackingField": 0x30,
            "<Turn>k__BackingField": 0x34,
            "<EP>k__BackingField": 0x38,
            "<MaxEP>k__BackingField": 0x3C,
            "<SEP>k__BackingField": 0x40,
            "<MaxSEP>k__BackingField": 0x44,
            "<CemeteryCount>k__BackingField": 0x48,
            "<Rally>k__BackingField": 0x4C,
            "<IsEndMulligan>k__BackingField": 0x50,
            "<IsFirstSide>k__BackingField": 0x51,
            "<PlayedCardIds>k__BackingField": 0x58,
            "<DestroyedCardIds>k__BackingField": 0x60,
        },
    )
    klass_pview = lb.make_class(
        "BattlePlayerView",
        {"<IsSelecting>k__BackingField": 0x10},
    )
    klass_bplayer = lb.make_class(
        "BattlePlayer",
        {"<PlayerBattleView>k__BackingField": 0x10},
    )
    klass_bm = lb.make_class(
        "BattleManagerBase",
        {
            "BattlePlayer": 0x10,
            "BattlePlayerState": 0x18,
            "BattleEnemyState": 0x20,
            "<IsMulliganEnd>k__BackingField": 0x28,
            "<IsPlayerRetire>k__BackingField": 0x29,
            "IsFirst": 0x2A,
        },
    )

    me_hc = lb.alloc(0x28)
    backend.write_ptr(me_hc, klass_hand_mpo)
    backend.write_i32(me_hc + 0x10, 501)
    backend.write_i32(me_hc + 0x14, 10032120)
    backend.write_i32(me_hc + 0x18, 7)
    backend.write_i32(me_hc + 0x1C, 3)
    backend.write_u8(me_hc + 0x20, 1)

    me_fc = lb.alloc(0x40)
    backend.write_ptr(me_fc, klass_field_mpo)
    backend.write_i32(me_fc + 0x10, 502)
    backend.write_i32(me_fc + 0x14, 90031210)
    backend.write_i32(me_fc + 0x2C, 4)  # Stack = 4
    backend.write_i32(me_fc + 0x30, 2)  # Evidence = 2
    backend.write_u8(me_fc + 0x38, 1)  # IsEarthSigil = True

    opp_hc = lb.alloc(0x28)
    backend.write_ptr(opp_hc, klass_hand_mpo)
    backend.write_i32(opp_hc + 0x10, 601)
    backend.write_i32(opp_hc + 0x14, 10124110)

    me_hand_list, _ = lb.make_list([me_hc])
    me_field_list, _ = lb.make_list([me_fc])
    opp_hand_list, _ = lb.make_list([opp_hc])
    opp_field_list, _ = lb.make_list([])

    me_mpo = lb.alloc(0x70)
    backend.write_ptr(me_mpo, klass_mpo)
    backend.write_ptr(me_mpo + 0x10, me_hand_list)
    backend.write_ptr(me_mpo + 0x18, me_field_list)
    backend.write_i32(me_mpo + 0x20, 32)
    backend.write_i32(me_mpo + 0x24, 19)
    backend.write_i32(me_mpo + 0x28, 20)
    backend.write_i32(me_mpo + 0x2C, 4)
    backend.write_i32(me_mpo + 0x30, 4)
    backend.write_i32(me_mpo + 0x34, 4)
    backend.write_i32(me_mpo + 0x38, 2)
    backend.write_i32(me_mpo + 0x3C, 2)
    backend.write_i32(me_mpo + 0x40, 2)
    backend.write_i32(me_mpo + 0x44, 2)
    backend.write_i32(me_mpo + 0x48, 3)
    backend.write_i32(me_mpo + 0x4C, 5)
    backend.write_u8(me_mpo + 0x50, 1)
    backend.write_u8(me_mpo + 0x51, 1)

    opp_mpo = lb.alloc(0x70)
    backend.write_ptr(opp_mpo, klass_mpo)
    backend.write_ptr(opp_mpo + 0x10, opp_hand_list)
    backend.write_ptr(opp_mpo + 0x18, opp_field_list)
    backend.write_i32(opp_mpo + 0x20, 33)
    backend.write_i32(opp_mpo + 0x24, 18)
    backend.write_i32(opp_mpo + 0x28, 20)
    backend.write_u8(opp_mpo + 0x50, 1)

    pview = lb.alloc(0x20)
    backend.write_ptr(pview, klass_pview)
    backend.write_u8(pview + 0x10, 1)  # IsSelecting = True -> 契约 A 弹窗态

    bplayer = lb.alloc(0x20)
    backend.write_ptr(bplayer, klass_bplayer)
    backend.write_ptr(bplayer + 0x10, pview)

    bm = lb.alloc(0x40)
    backend.write_ptr(bm, klass_bm)
    backend.write_ptr(bm + 0x10, bplayer)
    backend.write_ptr(bm + 0x18, me_mpo)
    backend.write_ptr(bm + 0x20, opp_mpo)
    backend.write_u8(bm + 0x28, 1)
    backend.write_u8(bm + 0x29, 0)
    backend.write_u8(bm + 0x2A, 1)

    reader = DualClientReader(backend=backend, client_profile="cn_mumu", root_address=bm)
    frame = reader.read_frame()
    assert frame is not None
    assert frame.client_profile == "cn_mumu"
    assert frame.is_awaiting_choice is True
    assert frame.turn == 4
    assert frame.me.rally == 5
    assert frame.me.hand[0].spellboost == 3
    assert frame.me.field[0].stack == 4
    assert frame.me.field[0].evidence == 2
    assert frame.opp.hand_hidden == 1
    assert frame.opp.hand == []
    assert not backend.was_range_read(opp_hc + 0x14, 4)


# ---------------------------------------------------------------------------
# 3. MatchLedger tracking, mid_match_degraded lock & Contract A shadow mode
# ---------------------------------------------------------------------------


def test_ledger_tracks_spellboost_rally_and_mid_match_degraded_flag(tmp_path):
    from svwb_ai.observer.il2cpp_readonly import (
        RawBattleFrame,
        RawFieldCard,
        RawHandCard,
        RawPlayerSnapshot,
    )
    from svwb_ai.observer.ledger import MatchLedger

    replay_file = tmp_path / "match_replay.jsonl"
    deck_40 = [10031310, 10032120, 10021110, 10124110] * 10
    ledger = MatchLedger(deck_list=deck_40, replay_path=replay_file)

    # 场景 A：从 turn=0, phase="mulligan" 开始喂帧
    f0 = RawBattleFrame(
        client_profile="cn_mumu",
        timestamp_ms=1000,
        turn=0,
        first=0,
        phase="mulligan",
        is_my_turn=True,
        is_awaiting_choice=False,
        me=RawPlayerSnapshot(
            class_id=3,
            hp=20,
            max_hp=20,
            pp=0,
            max_pp=0,
            evo=2,
            max_evo=2,
            super_evo=2,
            max_super_evo=2,
            deck_count=36,
            hand=[
                RawHandCard(unique_id=1, card_id=10031310, cost=1),  # 智慧光辉(法术)
                RawHandCard(unique_id=2, card_id=10032120, cost=10),  # 魔焰毁灭者(魔力增幅)
                RawHandCard(unique_id=3, card_id=10021110, cost=1),  # 须臾剑士
                RawHandCard(unique_id=4, card_id=70124110, cost=2),  # 异画雷维翁的迅雷·阿尔贝尔
            ],
        ),
        opp=RawPlayerSnapshot(class_id=2, hp=20, max_hp=20, deck_count=36, hand_hidden=4),
    )
    s0 = ledger.ingest_frame(f0)
    assert ledger.mid_match_degraded is False
    assert s0.mid_match_degraded is False
    assert s0.live_spec_dict["phase"] == "mulligan"
    # 验证 70124110 自动归一化为 10124110 且可通过 swb_core.live_build
    assert 10124110 in s0.live_spec_dict["me"]["hand"]
    assert 70124110 not in s0.live_spec_dict["me"]["hand"]
    gm = swb_core.live_build(json.dumps(s0.live_spec_dict))
    assert int(np.frombuffer(gm.observation_v3(0), dtype=np.uint8)[swb_core.OBS_OFF_PHASE]) == 0

    # Turn 1 main: 我方打出法术 10031310，并召唤 10021110 与异画 70124110 进场，同时放置土之魔片
    f1 = RawBattleFrame(
        client_profile="cn_mumu",
        timestamp_ms=2000,
        turn=1,
        first=0,
        phase="main",
        is_my_turn=True,
        is_awaiting_choice=False,
        me=RawPlayerSnapshot(
            class_id=3,
            hp=20,
            max_hp=20,
            pp=2,
            max_pp=4,
            evo=2,
            max_evo=2,
            super_evo=2,
            max_super_evo=2,
            deck_count=35,
            cemetery_count=1,
            rally=2,
            hand=[
                RawHandCard(unique_id=2, card_id=10032120, cost=9),
            ],
            field=[
                RawFieldCard(unique_id=3, card_id=10021110, atk=1, hp=1, max_hp=1, card_type="随从", summoned_this_turn=True),
                RawFieldCard(unique_id=4, card_id=70124110, atk=3, hp=2, max_hp=2, card_type="随从", summoned_this_turn=True),
                RawFieldCard(unique_id=5, card_id=90031210, atk=0, hp=0, max_hp=0, card_type="护符", stack=2),
            ],
            played_card_ids=[10031310, 10021110, 70124110],
        ),
        opp=RawPlayerSnapshot(class_id=2, hp=19, max_hp=20, deck_count=35, hand_hidden=4),
    )
    s1 = ledger.ingest_frame(f1)
    assert s1.mid_match_degraded is False
    # 法术 10031310 施放后手牌 10032120 的 spellboost 精确 +1
    assert s1.live_spec_dict["me"]["hand_info"][0]["spellboost"] == 1
    # 随从进场 entered 精确累加，异画 70124110 归一化为 10124110
    assert s1.live_spec_dict["me"]["entered"] == [10021110, 10124110]
    g_main = swb_core.live_build(json.dumps(s1.live_spec_dict))
    obs_main = np.frombuffer(g_main.observation_v3(0), dtype=np.uint8)
    assert int(obs_main[swb_core.OBS_OFF_COOPERATION]) == 2
    assert int(obs_main[swb_core.OBS_OFF_EARTH_SIGILS]) == 2

    # 场景 C：契约 A 弹窗影子模式
    legal_before = g_main.legal_actions()
    assert len(legal_before) > 0
    f_popup_ok = RawBattleFrame(
        client_profile="cn_mumu",
        timestamp_ms=2200,
        turn=1,
        first=0,
        phase="main",
        is_my_turn=True,
        is_awaiting_choice=True,
        me=f1.me,
        opp=f1.opp,
        observed_action=legal_before[0],
    )
    s_pop_ok = ledger.ingest_frame(f_popup_ok)
    assert ledger.in_popup_shadow_mode is True
    assert s_pop_ok.in_popup_shadow_mode is True
    assert s_pop_ok.desync_need_cancel is False

    # 传入一个绝对非法的动作 -> 触发失步标志 desync_need_cancel = True
    f_popup_bad = RawBattleFrame(
        client_profile="cn_mumu",
        timestamp_ms=2400,
        turn=1,
        first=0,
        phase="main",
        is_my_turn=True,
        is_awaiting_choice=True,
        me=f1.me,
        opp=f1.opp,
        observed_action=999999,
    )
    s_pop_bad = ledger.ingest_frame(f_popup_bad)
    assert s_pop_bad.desync_need_cancel is True

    # 场景 D：JSONL 录像导出检查
    assert replay_file.is_file()
    lines = [json.loads(line) for line in replay_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4
    assert lines[1]["live_spec"]["me"]["entered"] == [10021110, 10124110]

    # 场景 B：中途第 4 回合直接接入 -> mid_match_degraded == True，直到收到新局 mulligan 才恢复 False
    degraded_ledger = MatchLedger()
    f_mid = RawBattleFrame(
        client_profile="steam_intl",
        timestamp_ms=5000,
        turn=4,
        first=0,
        phase="main",
        is_my_turn=True,
        is_awaiting_choice=False,
        me=RawPlayerSnapshot(class_id=2, hp=16, max_hp=20, pp=4, max_pp=4, deck_count=28),
        opp=RawPlayerSnapshot(class_id=4, hp=17, max_hp=20, deck_count=29, hand_hidden=5),
    )
    s_mid = degraded_ledger.ingest_frame(f_mid)
    assert degraded_ledger.mid_match_degraded is True
    assert s_mid.mid_match_degraded is True

    # 新局 mulligan 到达 -> 自动清零恢复 False
    s_new = degraded_ledger.ingest_frame(f0)
    assert degraded_ledger.mid_match_degraded is False
    assert s_new.mid_match_degraded is False

    # 场景 E：Task 8 测试辅助构造函数 MatchLedger.for_test
    t_deg = MatchLedger.for_test(mid_match_degraded=True)
    assert t_deg.mid_match_degraded is True
    t_ok = MatchLedger.for_test(mid_match_degraded=False)
    assert t_ok.mid_match_degraded is False


# ---------------------------------------------------------------------------
# 4. Zero-injection static AST security audit across entire svwb_ai/
# ---------------------------------------------------------------------------


def test_zero_injection_static_ast_audit():
    banned_modules = {"frida"}
    banned_symbols = {
        "WriteProcessMemory",
        "CreateRemoteThread",
        "VirtualAllocEx",
        "NtWriteVirtualMemory",
        "SetWindowsHookEx",
        "SetWindowsHookExA",
        "SetWindowsHookExW",
        "LoadLibrary",
        "LoadLibraryA",
        "LoadLibraryW",
    }

    svwb_pkg = REPO_ROOT / "svwb_ai"
    py_files = sorted(svwb_pkg.rglob("*.py"))
    assert len(py_files) > 0

    violations: list[str] = []
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in banned_modules:
                        violations.append(f"{py_file}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in banned_modules:
                    violations.append(f"{py_file}:{node.lineno} from {node.module} import ...")
            elif isinstance(node, ast.Attribute):
                if node.attr in banned_symbols:
                    violations.append(f"{py_file}:{node.lineno} attr .{node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in banned_symbols:
                    violations.append(f"{py_file}:{node.lineno} name {node.id}")

    assert violations == [], f"发现违禁注入 API 引用: {violations}"
