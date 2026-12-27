"""Set 10011 (Ver 1.11.0) 新增 7 张高频核心卡（索引 990..996）机制与 9 套 ONNX 兼容性 TDD 单测。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from svwb_ai import swb_core
from svwb_ai.cards.master_sync import CardNormalizer

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
CATALOG_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "catalog.json"
MODELS_DIR = REPO_ROOT / "models"

# Action-112-v2 constants (mirroring vendor/swb-core/src/env.rs)
END_TURN = 0
PLAY_OFFSET = 1
ATTACK_OFFSET = 10
TARGETS_PER_ATTACKER = 6
EVOLVE_OFFSET = 40
CHOICE_OFFSET = 45
MODE_PLAY_OFFSET = 79
SUPER_EVOLVE_OFFSET = 106

# Target 7 Set 10011 cards (strictly at indices 990..996)
CARD_PUPPET_MASS_PROD = 11172310   # 990: 人偶增产 (2c 超越者 法术)
CARD_ICE_PUPPETEER = 11172110      # 991: 冰块人偶师 (4c 3/3 超越者 随从 灵气)
CARD_FESTIVAL_PUP = 11171110       # 992: 庆典小狗狗 (1c 1/1 超越者 随从 守护)
CARD_JASPER = 11172120             # 993: 奉献·贾丝珀 (2c 1/1 超越者 随从)
CARD_DRESSED_ELF = 11111110        # 994: 盛装精灵 (2c 1/1 精灵 随从)
CARD_SNOW_AETHER = 11164120        # 995: 白雪之翼·埃忒耳 (3c 2/3 主教 随从 守护)
CARD_LAZLI = 11173110              # 996: 欢愉接续者·拉姿莉 (2c 2/2 超越者 随从 守护 爆能4/10)

# Existing tokens & helper cards in bundle.json
TOKEN_PUPPET = 90071110            # 悬丝傀儡 (0c 1/1 人偶 突进)
TOKEN_ENH_PUPPET = 90071120        # 改良型·悬丝傀儡 (1c 3/3 人偶 突进)
TOKEN_ANALYZING_ART = 90071130     # 解析的创造物 (1c 1/1 创造物)
TOKEN_CASTLE_ART = 90072120        # 城堡创造物 (3c 1/5 创造物 守护)
TOKEN_OMEGA_ART = 90074110         # 卓越创造物Ω (10c 10/10 创造物 疾驰 守护 灵气)
TOKEN_FAIRY = 90011110             # 妖精 (1c 1/1 妖精 突进)

CARD_FIGHTER = 10311120            # 妖精剑的后继者 (2c 1/3 普通随从)
CARD_WARD_GOLIATH = 10001130       # 激震的歌利亚 (4/5 守护)
CARD_INSIGHT = 10031310            # 智慧光辉 (1c 法术)
CARD_EARTH_SIGIL = 90031210        # 大地的魔片 (1c 护符)
CARD_HAVEN_5C = 10161130           # 指明目标的光辉天使 (5c 随从)
CARD_LIAM_9C = 10173130            # 疯狂的创造者·历亚姆 (9c 随从)
CARD_FLAME_DEST_10C = 10032120     # 魔焰毁灭者 (10c 随从)
CARD_ENEMY_SINGLE_PING = 10561110  # 先见的神官 (进化时选敌方随从打 2)

ALL_NINE_PASSED_ONNX_MODELS: tuple[str, ...] = (
    "dragon_ramp",
    "rune_experiment",
    "r_portal_orchis_s11",
    "sword_midrange",
    "u_forest_aggro_s11",
    "u_nightmare_aggro_s11",
    "u_rune_atao_spellboost_s11",
    "u_rune_spellboost_std",
    "u_rune_sylva_spell_s11",
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_bundle():
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 997
    assert rules == 1298


def _attack_action(attacker_slot: int, target_slot: int) -> int:
    return ATTACK_OFFSET + attacker_slot * TARGETS_PER_ATTACKER + target_slot


def _build_main_spec(
    *,
    class_id: int = 7,
    me_hp: int = 20,
    me_hand: list[int],
    me_hand_info: list[dict] | None = None,
    me_board: list[dict] | None = None,
    opp_board: list[dict] | None = None,
    me_deck: list[int] | None = None,
    me_pp: int = 10,
    me_max_pp: int | None = None,
    me_evo: int = 2,
    me_super_evo: int = 2,
    turns_started: int = 7,
    opp_hp: int = 20,
) -> dict:
    deck = me_deck if me_deck is not None else [CARD_FIGHTER] * 25
    max_pp = me_max_pp if me_max_pp is not None else max(me_pp, 10)
    return {
        "seed": 42,
        "turn": turns_started * 2 - 1,
        "first": 0,
        "phase": "main",
        "me": {
            "class_id": class_id,
            "hp": me_hp,
            "pp": me_pp,
            "max_pp": max_pp,
            "evo": me_evo,
            "super_evo": me_super_evo,
            "turns_started": turns_started,
            "hand": me_hand,
            "hand_info": me_hand_info or [],
            "board": me_board or [],
            "deck": deck,
            "deck_list": deck,
        },
        "opp": {
            "class_id": 6,
            "hp": opp_hp,
            "pp": 0,
            "max_pp": turns_started,
            "turns_started": turns_started - 1,
            "board": opp_board or [],
            "hand_hidden": 4,
            "deck_count": 25,
        },
    }


# ---------------------------------------------------------------------------
# 1. Indices 0..989 byte-for-byte unchanged & 990..996 append-only contract
# ---------------------------------------------------------------------------


def test_bundle_0_to_989_byte_for_byte_unchanged_and_indices_990_to_996():
    raw = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    cards = raw["cards"]
    assert len(cards) == 997
    assert len(cards) < 1024

    proc = subprocess.run(
        ["git", "show", "HEAD:vendor/swb-core/data/bundle.json"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        head_bundle = json.loads(proc.stdout.decode("utf-8"))
        head_cards = head_bundle["cards"]
        assert len(head_cards) == 990
        assert [c["card_id"] for c in cards[:990]] == [c["card_id"] for c in head_cards[:990]]
        assert json.dumps(cards[:990], ensure_ascii=False, separators=(",", ":")) == json.dumps(
            head_cards[:990], ensure_ascii=False, separators=(",", ":")
        )

    expected = [
        (990, CARD_PUPPET_MASS_PROD, "人偶增产", 7, "超越者", 2, "法术", None, None),
        (991, CARD_ICE_PUPPETEER, "冰块人偶师", 7, "超越者", 4, "随从", 3, 3),
        (992, CARD_FESTIVAL_PUP, "庆典小狗狗", 7, "超越者", 1, "随从", 1, 1),
        (993, CARD_JASPER, "奉献·贾丝珀", 7, "超越者", 2, "随从", 1, 1),
        (994, CARD_DRESSED_ELF, "盛装精灵", 1, "精灵", 2, "随从", 1, 1),
        (995, CARD_SNOW_AETHER, "白雪之翼·埃忒耳", 6, "主教", 3, "随从", 2, 3),
        (996, CARD_LAZLI, "欢愉接续者·拉姿莉", 7, "超越者", 2, "随从", 2, 2),
    ]
    for idx, cid, name, cls_id, cls_name, cost, ctype, atk, life in expected:
        c = cards[idx]
        assert c["card_id"] == cid
        assert c["name"] == name
        assert c["card_set_id"] == 10011
        assert c["class_id"] == cls_id and c["class_name"] == cls_name
        assert c["cost"] == cost and c["card_type"] == ctype
        assert c["attack"] == atk and c["life"] == life
        assert c["is_collectible"] is True

    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for _, cid, *_ in expected:
        assert cid in cat["collectible"]
        assert cid in cat["trainable"]

    CardNormalizer.default.cache_clear()
    norm = CardNormalizer.default()
    assert len(norm.known_bundle_ids) == 997
    for _, cid, name, *_ in expected:
        assert norm.card_name_cn(cid) == name
        assert norm.to_base_id(cid + 60_000_000) == (cid, True)


# ---------------------------------------------------------------------------
# 2. Card 990: 11172310 人偶增产 — add 3 Puppets (90071110) + overflow
# ---------------------------------------------------------------------------


def test_puppet_mass_production_adds_three_and_handles_hand_full():
    spec = _build_main_spec(me_hand=[CARD_PUPPET_MASS_PROD], me_pp=5)
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    v = json.loads(swb_core.live_view(g, 0))
    assert v["me"]["pp"] == 3
    assert v["me"]["hand"] == [TOKEN_PUPPET, TOKEN_PUPPET, TOKEN_PUPPET]

    # 8 张手牌打出人偶增产（打出后剩 7 张 -> 补 2 张到手牌满 9 张，1 张溢出进墓地）
    spec_ov = _build_main_spec(
        me_hand=[CARD_PUPPET_MASS_PROD] + [CARD_FIGHTER] * 7,
        me_pp=5,
    )
    gov = swb_core.live_build(json.dumps(spec_ov))
    gov.step(PLAY_OFFSET + 0)
    vov = json.loads(swb_core.live_view(gov, 0))
    assert len(vov["me"]["hand"]) == 9
    assert vov["me"]["hand"].count(TOKEN_PUPPET) == 2
    assert vov["me"]["graveyard"].count(TOKEN_PUPPET) == 1


# ---------------------------------------------------------------------------
# 3. Card 991: 11172110 冰块人偶师 — Aura, Fanfare, Evolve grants Puppets Ward
# ---------------------------------------------------------------------------


def _assert_intrinsic_kw_active(bundle_card_id: int, unit_view: dict, kw: str) -> None:
    """live_view 的 kw 字段仅包含额外赋予的词条；固有词条需结合 bundle 印制与 kw_removed 校验。"""
    cards = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))["cards"]
    cdef = next(c for c in cards if c["card_id"] == bundle_card_id)
    assert kw in cdef["keywords"]
    assert kw not in unit_view.get("kw_removed", [])


def _assert_ward_blocks_leader_attack(board_card_id: int, *, atk: int = 2, hp: int = 3) -> None:
    """实战验证敌方随从无法越过带【守护】的目标攻击主战者。"""
    spec = _build_main_spec(
        class_id=2,
        me_hand=[],
        me_board=[{"kind": "unit", "card": CARD_FIGHTER, "atk": 3, "hp": 5, "summoned_this_turn": False, "can_attack": True}],
        opp_board=[{"kind": "unit", "card": board_card_id, "atk": atk, "hp": hp}],
        me_pp=5,
        turns_started=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    acts = g.legal_actions()
    assert _attack_action(0, 0) not in acts  # 被守护阻挡，不能直击主战者
    assert _attack_action(0, 1) in acts      # 必须先攻击该守护随从


def test_ice_puppeteer_aura_fanfare_and_evolve_ward_for_puppets_only():
    spec = _build_main_spec(
        me_hand=[CARD_ICE_PUPPETEER, TOKEN_PUPPET],
        me_board=[{"kind": "unit", "card": CARD_FIGHTER, "atk": 1, "hp": 3}],
        me_pp=10,
        me_evo=2,
        turns_started=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    v = json.loads(swb_core.live_view(g, 0))
    assert v["me"]["pp"] == 6
    assert [u["card"] for u in v["me"]["board"]] == [CARD_FIGHTER, CARD_ICE_PUPPETEER, TOKEN_ENH_PUPPET]
    _assert_intrinsic_kw_active(CARD_ICE_PUPPETEER, v["me"]["board"][1], "灵气")
    assert v["me"]["hand"] == [TOKEN_PUPPET, TOKEN_ENH_PUPPET]

    # 再打出一张悬丝傀儡，随后进化冰块人偶师：仅人偶获得守护，普通随从与自身不获得守护
    g.step(PLAY_OFFSET + 0)
    g.step(EVOLVE_OFFSET + 1)
    ve = json.loads(swb_core.live_view(g, 0))
    by_card = {u["card"]: u for u in ve["me"]["board"]}
    assert "守护" not in by_card[CARD_FIGHTER]["kw"]
    assert "守护" not in by_card[CARD_ICE_PUPPETEER]["kw"]
    _assert_intrinsic_kw_active(CARD_ICE_PUPPETEER, by_card[CARD_ICE_PUPPETEER], "灵气")
    assert by_card[CARD_ICE_PUPPETEER]["atk"] == 5 and by_card[CARD_ICE_PUPPETEER]["hp"] == 5
    assert "守护" in by_card[TOKEN_ENH_PUPPET]["kw"]
    assert "守护" in by_card[TOKEN_PUPPET]["kw"]

    # 验证敌方单体进化直伤不能指定带灵气的冰块人偶师
    spec_aura = _build_main_spec(
        class_id=6,
        me_hand=[CARD_ENEMY_SINGLE_PING],
        opp_board=[
            {"kind": "unit", "card": CARD_ICE_PUPPETEER, "atk": 3, "hp": 3},
            {"kind": "unit", "card": CARD_FIGHTER, "atk": 1, "hp": 3},
        ],
        me_pp=5,
        me_evo=2,
        turns_started=5,
    )
    ga = swb_core.live_build(json.dumps(spec_aura))
    ga.step(PLAY_OFFSET + 0)
    # 10561110 入场曲选敌方随从打 2：因冰块人偶师有【灵气】，合法目标仅有 1 个（普通随从）
    assert ga.legal_actions() == [CHOICE_OFFSET + 0]
    ga.step(CHOICE_OFFSET + 0)
    va = json.loads(swb_core.live_view(ga, 0))
    assert va["opp"]["board"][0]["hp"] == 3
    assert va["opp"]["board"][1]["hp"] == 1


# ---------------------------------------------------------------------------
# 4. Card 992: 11171110 庆典小狗狗 — Ward + +0/+X distinct artifact entries
# ---------------------------------------------------------------------------


def test_festival_pup_ward_and_distinct_artifact_entry_scaling():
    # Case A: 未有创造物进场 -> 1/1 守护
    spec0 = _build_main_spec(me_hand=[CARD_FESTIVAL_PUP, CARD_FIGHTER], me_pp=5)
    g0 = swb_core.live_build(json.dumps(spec0))
    g0.step(PLAY_OFFSET + 1)  # 非创造物随从进场不应计数
    g0.step(PLAY_OFFSET + 0)
    v0 = json.loads(swb_core.live_view(g0, 0))
    pup0 = next(u for u in v0["me"]["board"] if u["card"] == CARD_FESTIVAL_PUP)
    _assert_intrinsic_kw_active(CARD_FESTIVAL_PUP, pup0, "守护")
    _assert_ward_blocks_leader_attack(CARD_FESTIVAL_PUP, atk=1, hp=1)
    assert pup0["atk"] == 1 and pup0["hp"] == 1

    # Case B: 2 个同名城堡创造物 + 1 个解析的创造物 + 1 个非创造物随从 -> X=2 -> 1/3
    spec2 = _build_main_spec(
        me_hand=[TOKEN_CASTLE_ART, TOKEN_CASTLE_ART, TOKEN_ANALYZING_ART, CARD_FIGHTER, CARD_FESTIVAL_PUP],
        me_pp=10,
    )
    g2 = swb_core.live_build(json.dumps(spec2))
    for _ in range(5):
        g2.step(PLAY_OFFSET + 0)
    v2 = json.loads(swb_core.live_view(g2, 0))
    pup2 = next(u for u in v2["me"]["board"] if u["card"] == CARD_FESTIVAL_PUP)
    _assert_intrinsic_kw_active(CARD_FESTIVAL_PUP, pup2, "守护")
    assert pup2["atk"] == 1 and pup2["hp"] == 3


# ---------------------------------------------------------------------------
# 5. Card 993: 11172120 奉献·贾丝珀 — Barrier Castle + super_evolve hand copy
# ---------------------------------------------------------------------------


def test_jasper_fanfare_barrier_castle_and_super_evolve_artifact_copy():
    spec = _build_main_spec(
        me_hand=[CARD_JASPER, TOKEN_OMEGA_ART, CARD_FIGHTER],
        me_pp=10,
        me_super_evo=2,
        turns_started=7,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    v1 = json.loads(swb_core.live_view(g, 0))
    # 手牌末尾应新增城堡创造物（90072120）且携带【屏障】
    assert v1["me"]["hand"][-1] == TOKEN_CASTLE_ART
    assert "屏障" in v1["me"]["hand_info"][-1].get("kw", [])

    # 超进化贾丝珀：手牌中有 10c 卓越创造物Ω(>5)、普通随从、以及 3c 城堡创造物(<=5)
    # 应仅匹配 3c 城堡创造物并召唤其复制（且保留【屏障】！），手牌城堡本身仍在
    g.step(SUPER_EVOLVE_OFFSET + 0)
    # 若弹出单选则选中唯一候选；若引擎自动选中则直接完成
    if CHOICE_OFFSET in g.legal_actions():
        g.step(CHOICE_OFFSET + 0)
    v2 = json.loads(swb_core.live_view(g, 0))
    assert v2["me"]["board"][0]["super_evolved"] is True
    assert len(v2["me"]["board"]) == 2
    copied = v2["me"]["board"][1]
    assert copied["card"] == TOKEN_CASTLE_ART
    assert copied["barrier"] == 1
    assert "屏障" in copied["kw"]
    _assert_intrinsic_kw_active(TOKEN_CASTLE_ART, copied, "守护")
    _assert_ward_blocks_leader_attack(TOKEN_CASTLE_ART, atk=1, hp=5)
    # 原手牌城堡仍在，且仍能正常打出并具备屏障
    assert TOKEN_CASTLE_ART in v2["me"]["hand"]

    # 边界：手牌无 <=5 创造物随从时超进化安全空放不 panic
    spec_none = _build_main_spec(
        me_hand=[TOKEN_OMEGA_ART, CARD_FIGHTER],
        me_board=[{"kind": "unit", "card": CARD_JASPER, "atk": 1, "hp": 1}],
        me_pp=5,
        me_super_evo=2,
        turns_started=7,
    )
    gn = swb_core.live_build(json.dumps(spec_none))
    gn.step(SUPER_EVOLVE_OFFSET + 0)
    vn = json.loads(swb_core.live_view(gn, 0))
    assert vn["me"]["board"][0]["super_evolved"] is True
    assert len(vn["me"]["board"]) == 1


# ---------------------------------------------------------------------------
# 6. Card 994: 11111110 盛装精灵 — add 2 Fairies + evolve +X/+X other own cards
# ---------------------------------------------------------------------------


def test_dressed_elf_adds_two_fairies_and_evolve_scales_with_other_board_cards():
    spec = _build_main_spec(
        class_id=1,
        me_hand=[CARD_DRESSED_ELF],
        me_board=[
            {"kind": "unit", "card": CARD_FIGHTER, "atk": 1, "hp": 3},
            {"kind": "amulet", "card": CARD_EARTH_SIGIL},
        ],
        me_pp=5,
        me_evo=2,
        turns_started=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    v1 = json.loads(swb_core.live_view(g, 0))
    assert v1["me"]["hand"] == [TOKEN_FAIRY, TOKEN_FAIRY]
    elf_slot = [u["card"] for u in v1["me"]["board"]].index(CARD_DRESSED_ELF)
    g.step(EVOLVE_OFFSET + elf_slot)
    v2 = json.loads(swb_core.live_view(g, 0))
    # 1/1 -> 进化 +2/+2 -> 3/3 -> 再按己方其他卡牌数(1随从+1护符=2) +2/+2 -> 5/5！
    elf = v2["me"]["board"][elf_slot]
    assert elf["atk"] == 5 and elf["hp"] == 5


# ---------------------------------------------------------------------------
# 7. Card 995: 11164120 白雪之翼·埃忒耳 — Ward, tutor >=5c follower, evo ping 2
# ---------------------------------------------------------------------------


def test_snow_aether_ward_fanfare_tutor_5plus_and_evolve_damage_2():
    spec = _build_main_spec(
        class_id=6,
        me_hand=[CARD_SNOW_AETHER],
        me_deck=[CARD_INSIGHT, CARD_FIGHTER, CARD_FIGHTER, CARD_HAVEN_5C, CARD_INSIGHT],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 5, "max_hp": 5}],
        me_pp=5,
        me_evo=2,
        turns_started=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    v1 = json.loads(swb_core.live_view(g, 0))
    _assert_intrinsic_kw_active(CARD_SNOW_AETHER, v1["me"]["board"][0], "守护")
    _assert_ward_blocks_leader_attack(CARD_SNOW_AETHER, atk=2, hp=3)
    assert v1["me"]["hand"] == [CARD_HAVEN_5C]

    g.step(EVOLVE_OFFSET + 0)
    assert g.legal_actions() == [CHOICE_OFFSET + 0]
    g.step(CHOICE_OFFSET + 0)
    v2 = json.loads(swb_core.live_view(g, 0))
    assert v2["me"]["board"][0]["atk"] == 4 and v2["me"]["board"][0]["hp"] == 5
    assert v2["opp"]["board"][0]["hp"] == 3

    # 边界：敌方空场进化安全完成
    spec_empty = _build_main_spec(
        class_id=6,
        me_hand=[CARD_SNOW_AETHER],
        me_deck=[CARD_FIGHTER] * 5,
        opp_board=[],
        me_pp=5,
        me_evo=2,
        turns_started=5,
    )
    ge = swb_core.live_build(json.dumps(spec_empty))
    ge.step(PLAY_OFFSET + 0)
    ge.step(EVOLVE_OFFSET + 0)
    ve = json.loads(swb_core.live_view(ge, 0))
    assert ve["me"]["hand"] == []
    assert ve["me"]["board"][0]["evolved"] is True


# ---------------------------------------------------------------------------
# 8. Card 996: 11173110 欢愉接续者·拉姿莉 — Ward, Enhance 4 & Enhance 10
# ---------------------------------------------------------------------------


def test_lazli_normal_enhance4_and_enhance10_with_turn_end_cost_revert():
    # (a) 2..3 PP：普通打出 2/2 守护，不进化不抽牌
    spec_n = _build_main_spec(
        me_hand=[CARD_LAZLI],
        me_deck=[CARD_FLAME_DEST_10C, CARD_FIGHTER],
        me_pp=3,
        me_max_pp=3,
        me_evo=2,
    )
    gn = swb_core.live_build(json.dumps(spec_n))
    assert (PLAY_OFFSET + 0) in gn.legal_actions()
    gn.step(PLAY_OFFSET + 0)
    vn = json.loads(swb_core.live_view(gn, 0))
    assert vn["me"]["pp"] == 1
    assert vn["me"]["board"][0]["atk"] == 2 and vn["me"]["board"][0]["hp"] == 2
    assert vn["me"]["board"][0]["evolved"] is False
    _assert_intrinsic_kw_active(CARD_LAZLI, vn["me"]["board"][0], "守护")
    _assert_ward_blocks_leader_attack(CARD_LAZLI, atk=2, hp=2)
    assert vn["me"]["hand"] == []

    # (b) 4..9 PP：爆能强化 4 -> 花 4 PP 进场并自动进化为 4/4（不消耗 EP！）
    spec_e4 = _build_main_spec(
        me_hand=[CARD_LAZLI],
        me_deck=[CARD_FLAME_DEST_10C, CARD_FIGHTER],
        me_pp=6,
        me_max_pp=6,
        me_evo=2,
    )
    g4 = swb_core.live_build(json.dumps(spec_e4))
    assert (PLAY_OFFSET + 0) not in g4.legal_actions()
    assert (MODE_PLAY_OFFSET + 0) in g4.legal_actions()
    g4.step(MODE_PLAY_OFFSET + 0)
    v4 = json.loads(swb_core.live_view(g4, 0))
    assert v4["me"]["pp"] == 2
    assert v4["me"]["evo"] == 2  # 效果进化不消耗 EP
    assert v4["me"]["board"][0]["evolved"] is True
    assert v4["me"]["board"][0]["atk"] == 4 and v4["me"]["board"][0]["hp"] == 4
    assert v4["me"]["hand"] == []

    # (c) 10 PP：爆能强化 10 -> 花 10 PP 不自动进化，抽费用最高随从（10c > 9c > 2c）且本回合费用变 0
    spec_e10 = _build_main_spec(
        me_hand=[CARD_LAZLI],
        me_deck=[CARD_FIGHTER, CARD_LIAM_9C, CARD_FLAME_DEST_10C, CARD_FIGHTER],
        me_pp=10,
        me_max_pp=10,
        me_evo=2,
    )
    g10 = swb_core.live_build(json.dumps(spec_e10))
    assert (MODE_PLAY_OFFSET + 0) in g10.legal_actions()
    g10.step(MODE_PLAY_OFFSET + 0)
    v10 = json.loads(swb_core.live_view(g10, 0))
    assert v10["me"]["pp"] == 0
    assert v10["me"]["board"][0]["evolved"] is False
    assert v10["me"]["hand"] == [CARD_FLAME_DEST_10C]
    assert v10["me"]["hand_info"][0]["cost"] == 0
    assert (PLAY_OFFSET + 0) in g10.legal_actions()  # 0 费现在立刻可以打出！

    # 若不打出、结束回合到下回合，本回合 0 费效果过期恢复为 10 费
    g10.step(END_TURN)
    g10.step(END_TURN)
    v10_next = json.loads(swb_core.live_view(g10, 0))
    idx_fd = v10_next["me"]["hand"].index(CARD_FLAME_DEST_10C)
    assert v10_next["me"]["hand_info"][idx_fd]["cost"] == 10

    # (d) 边界：牌库无随从 & 手牌满 9 张爆牌时不 panic
    for deck, hand in [
        ([CARD_INSIGHT] * 5, [CARD_LAZLI]),
        ([CARD_FLAME_DEST_10C] * 5, [CARD_LAZLI] + [CARD_FIGHTER] * 8),
    ]:
        spec_edge = _build_main_spec(me_hand=hand, me_deck=deck, me_pp=10, me_max_pp=10)
        ge = swb_core.live_build(json.dumps(spec_edge))
        ge.step(MODE_PLAY_OFFSET + 0)
        ve = json.loads(swb_core.live_view(ge, 0))
        assert ve["me"]["pp"] == 0


# ---------------------------------------------------------------------------
# 9. All 9 existing PASSED ONNX models backward compatibility smoke test
# ---------------------------------------------------------------------------


def test_all_nine_existing_passed_onnx_models_load_and_infer_cleanly():
    spec = _build_main_spec(
        class_id=3,
        me_hand=[CARD_INSIGHT, CARD_FIGHTER],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 5}],
        me_pp=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8).reshape(1, 1024).copy()
    legal = g.legal_actions()
    mask = np.zeros((1, 112), dtype=np.bool_)
    mask[0, legal] = True

    for model_id in ALL_NINE_PASSED_ONNX_MODELS:
        report_path = MODELS_DIR / model_id / "eval_report.json"
        onnx_path = MODELS_DIR / model_id / "model.onnx"
        assert report_path.is_file(), f"missing eval_report.json for {model_id}"
        assert onnx_path.is_file(), f"missing model.onnx for {model_id}"
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        assert rep.get("passed") is True

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = {inp.name for inp in sess.get_inputs()}
        obs_in = obs[:, :896] if sess.get_inputs()[0].shape[-1] == 896 else obs
        feeds = {"obs_v3" if "obs_v3" in in_names else sess.get_inputs()[0].name: obs_in}
        if "action_mask" in in_names:
            feeds["action_mask"] = mask
        outputs = sess.run(None, feeds)
        assert all(np.isfinite(np.asarray(o)).all() for o in outputs), f"NaN/Inf output in {model_id}"
        logits = next(np.asarray(o) for o in outputs if np.asarray(o).shape[-1] == 112).reshape(112)
        masked_logits = np.where(mask[0], logits, -1e9)
        best_action = int(np.argmax(masked_logits))
        assert best_action in legal
