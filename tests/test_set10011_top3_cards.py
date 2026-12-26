"""Set 10011 (Ver 1.11.0) 3 张超高杠杆虹卡（11174110 / 11114120 / 11154120）机制与无损扩容 TDD 单测。"""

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
SUPER_EVOLVE_OFFSET = 106

# Target Set 10011 Legendary cards (strictly at indices 987, 988, 989)
CARD_WINTER_ORCHIS = 11174110   # 凛冬之心·奥契丝&枷薇 (9c 5/5 超越者 随从)
EMBLEM_WINTER_ORCHIS = "11174112"
CARD_PIYASHI = 11114120         # 美丽女王·皮雅希 (5c 2/2 精灵 随从)
CARD_HOLY_CERBERUS = 11154120   # 圣夜狱焰·凯尔贝洛斯 (2c 2/2 梦魇 随从)

# Existing tokens in bundle.json
TOKEN_LLOYD = 90074120          # 洛伊德 (3c 1/6 人偶 守护)
TOKEN_VICTORIA = 90074130       # 维多利亚 (3c 6/1 人偶 突进+攻击时)
TOKEN_PUPPET = 90071110         # 悬丝傀儡 (0c 1/1 人偶 突进)
TOKEN_ENH_PUPPET = 90071120     # 改良型·悬丝傀儡 (1c 3/3 人偶 突进)
TOKEN_COCO = 90054120           # 守卫犬的左腕·可可 (1c 1/2 突进+谢幕曲)
TOKEN_MIMI = 90054110           # 守卫犬的右腕·米米 (1c 2/1 突进+谢幕曲)

# Helper cards already in bundle.json
CARD_FIGHTER = 10311120         # 妖精剑的后继者 (2c 1/3 无关键词无种族无爆能随从)
CARD_WARD_GOLIATH = 10001130    # 激震的歌利亚 (4/5 守护)
CARD_INSIGHT = 10031310         # 智慧光辉 (1c 法术: 抽 1)
CARD_EARTH_SIGIL = 90031210     # 大地的魔片 (1c 土之印 护符)

SIX_PASSED_ONNX_MODELS: tuple[str, ...] = (
    "u_rune_sylva_spell_s11",
    "u_rune_atao_spellboost_s11",
    "u_rune_spellboost_std",
    "dragon_ramp",
    "rune_experiment",
    "sword_midrange",
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_bundle():
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 990
    assert rules == 1288


def _attack_action(attacker_slot: int, target_slot: int) -> int:
    """target_slot=0 表示敌方主战者，1..5 表示敌方场上 0..4 号位。"""
    return ATTACK_OFFSET + attacker_slot * TARGETS_PER_ATTACKER + target_slot


def _build_main_spec(
    *,
    class_id: int = 7,
    me_hp: int = 20,
    me_hand: list[int],
    me_hand_info: list[dict] | None = None,
    me_board: list[dict] | None = None,
    me_emblems: list[dict] | None = None,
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
            "emblems": me_emblems or [],
            "deck": deck,
            "deck_list": deck,
        },
        "opp": {
            "class_id": 2,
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
# 1. Indices 0..986 byte-for-byte unchanged & 987..989 append-only contract
# ---------------------------------------------------------------------------


def test_bundle_0_to_986_byte_for_byte_unchanged_and_indices_987_to_989():
    raw = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    cards = raw["cards"]
    assert len(cards) == 990
    assert len(cards) < 1024

    # 校验与 git HEAD 的前 987 张卡（索引 0..986）100% 字节级一致
    proc = subprocess.run(
        ["git", "show", "HEAD:vendor/swb-core/data/bundle.json"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        head_bundle = json.loads(proc.stdout.decode("utf-8"))
        head_cards = head_bundle["cards"]
        assert len(head_cards) >= 987
        assert [c["card_id"] for c in cards[:987]] == [c["card_id"] for c in head_cards[:987]]
        assert json.dumps(cards[:987], ensure_ascii=False, separators=(",", ":")) == json.dumps(
            head_cards[:987], ensure_ascii=False, separators=(",", ":")
        )

    assert cards[987]["card_id"] == CARD_WINTER_ORCHIS
    assert cards[987]["name"] == "凛冬之心·奥契丝&枷薇"
    assert cards[987]["card_set_id"] == 10011
    assert cards[987]["class_id"] == 7 and cards[987]["class_name"] == "超越者"
    assert cards[987]["cost"] == 9 and cards[987]["attack"] == 5 and cards[987]["life"] == 5
    assert cards[987]["card_type"] == "随从" and cards[987]["is_collectible"] is True

    assert cards[988]["card_id"] == CARD_PIYASHI
    assert cards[988]["name"] == "美丽女王·皮雅希"
    assert cards[988]["card_set_id"] == 10011
    assert cards[988]["class_id"] == 1 and cards[988]["class_name"] == "精灵"
    assert cards[988]["cost"] == 5 and cards[988]["attack"] == 2 and cards[988]["life"] == 2
    assert cards[988]["card_type"] == "随从" and cards[988]["is_collectible"] is True

    assert cards[989]["card_id"] == CARD_HOLY_CERBERUS
    assert cards[989]["name"] == "圣夜狱焰·凯尔贝洛斯"
    assert cards[989]["card_set_id"] == 10011
    assert cards[989]["class_id"] == 5 and cards[989]["class_name"] == "梦魇"
    assert cards[989]["cost"] == 2 and cards[989]["attack"] == 2 and cards[989]["life"] == 2
    assert cards[989]["card_type"] == "随从" and cards[989]["is_collectible"] is True

    # catalog.json & CardNormalizer (data/card_id_map.json) 同步检查
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for cid in (CARD_WINTER_ORCHIS, CARD_PIYASHI, CARD_HOLY_CERBERUS):
        assert cid in cat["collectible"]
        assert cid in cat["trainable"]

    CardNormalizer.default.cache_clear()
    norm = CardNormalizer.default()
    assert len(norm.known_bundle_ids) == 990
    assert norm.card_name_cn(CARD_WINTER_ORCHIS) == "凛冬之心·奥契丝&枷薇"
    assert norm.card_name_cn(CARD_PIYASHI) == "美丽女王·皮雅希"
    assert norm.card_name_cn(CARD_HOLY_CERBERUS) == "圣夜狱焰·凯尔贝洛斯"
    for variant_id, base_id in [
        (71174110, CARD_WINTER_ORCHIS),
        (11174111, CARD_WINTER_ORCHIS),
        (11174112, CARD_WINTER_ORCHIS),
        (71114120, CARD_PIYASHI),
        (71154120, CARD_HOLY_CERBERUS),
    ]:
        assert norm.to_base_id(variant_id) == (base_id, True)


# ---------------------------------------------------------------------------
# 2. Card 1 (987): 11174110 凛冬之心·奥契丝&枷薇 — Fanfare strict order & Emblem
# ---------------------------------------------------------------------------


def test_winter_orchis_fanfare_strict_order_emblem_11174112_and_board_overflow():
    spec = _build_main_spec(
        class_id=7,
        me_hand=[CARD_WINTER_ORCHIS, TOKEN_PUPPET, TOKEN_PUPPET, TOKEN_PUPPET, CARD_FIGHTER],
        me_pp=10,
        opp_hp=20,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)

    v = json.loads(swb_core.live_view(g, 0))
    assert v["me"]["pp"] == 1  # 10 - 9 = 1
    # 永久纹章 11174112 已先挂载
    assert len(v["me"]["emblems"]) == 1
    assert v["me"]["emblems"][0]["id"] == EMBLEM_WINTER_ORCHIS
    assert v["me"]["emblems"][0]["countdown"] is None

    # 场上依次为：奥契丝(5/5 无战斗词条)、洛伊德(1/6 疾驰+守护)、维多利亚(6/1 疾驰+守护)
    board = v["me"]["board"]
    assert [u["card"] for u in board] == [CARD_WINTER_ORCHIS, TOKEN_LLOYD, TOKEN_VICTORIA]

    orchis, lloyd, victoria = board[0], board[1], board[2]
    assert orchis["atk"] == 5 and orchis["hp"] == 5
    assert orchis["can_attack"] is False
    assert orchis["kw"] == []

    # 洛伊德原本自带守护，纹章赋予疾驰+守护 -> 立刻可直击敌方主战者
    assert lloyd["atk"] == 1 and lloyd["hp"] == 6
    assert "疾驰" in lloyd["kw"]
    assert lloyd["can_attack"] is True and lloyd["leader_attack"] is True

    # 维多利亚(6/1)原本仅突进，因先挂纹章再召唤，进场瞬间获疾驰+守护 -> 同回合立刻可打脸斩杀！
    assert victoria["atk"] == 6 and victoria["hp"] == 1
    assert "疾驰" in victoria["kw"] and "守护" in victoria["kw"]
    assert victoria["can_attack"] is True and victoria["leader_attack"] is True

    acts = g.legal_actions()
    assert _attack_action(0, 0) not in acts  # 奥契丝本体未进化不能打脸
    assert _attack_action(1, 0) in acts      # 洛伊德可打脸
    assert _attack_action(2, 0) in acts      # 维多利亚可打脸

    # 6/1 维多利亚 + 1/6 洛伊德同回合直接攻击敌方主战者：20 - 6 - 1 = 13
    g.step(_attack_action(2, 0))
    g.step(_attack_action(1, 0))
    v_after_hit = json.loads(swb_core.live_view(g, 0))
    assert v_after_hit["opp"]["hp"] == 13

    # 验证普通进化奥契丝无额外效果（不加傀儡入手，面板 5/5 -> 7/7）
    g_reg_evo = g.clone_game()
    hand_before_evo = json.loads(swb_core.live_view(g_reg_evo, 0))["me"]["hand"]
    g_reg_evo.step(EVOLVE_OFFSET + 0)
    v_reg_evo = json.loads(swb_core.live_view(g_reg_evo, 0))
    assert v_reg_evo["me"]["board"][0]["atk"] == 7 and v_reg_evo["me"]["board"][0]["hp"] == 7
    assert v_reg_evo["me"]["hand"] == hand_before_evo

    # 验证纹章无每回合次数上限，且仅对『人偶』随从生效：
    # 连续打出 3 张 0 费悬丝傀儡（均获疾驰+守护）+ 1 张非人偶随从（不获疾驰/守护）
    spec_crest = _build_main_spec(
        class_id=7,
        me_hand=[TOKEN_PUPPET, TOKEN_PUPPET, TOKEN_PUPPET, CARD_FIGHTER],
        me_emblems=[{"id": EMBLEM_WINTER_ORCHIS, "countdown": None}],
        me_pp=10,
        opp_hp=20,
    )
    gc = swb_core.live_build(json.dumps(spec_crest))
    for _ in range(4):
        gc.step(PLAY_OFFSET + 0)
    vc = json.loads(swb_core.live_view(gc, 0))
    for slot in range(3):
        u = vc["me"]["board"][slot]
        assert u["card"] == TOKEN_PUPPET
        assert "疾驰" in u["kw"] and "守护" in u["kw"]
        assert u["leader_attack"] is True
    non_puppet = vc["me"]["board"][3]
    assert non_puppet["card"] == CARD_FIGHTER
    assert non_puppet["kw"] == [] and non_puppet["can_attack"] is False

    # 战场已有 4 随从 + 已有纹章 11174112 时再打出凛冬奥契丝：
    # 奥契丝占第 5 格满场，纹章唯一不重复叠加，召唤洛伊德/维多利亚安全截断不 panic
    spec_overflow = _build_main_spec(
        class_id=7,
        me_hand=[CARD_WINTER_ORCHIS],
        me_board=[{"kind": "unit", "card": CARD_FIGHTER, "atk": 1, "hp": 3} for _ in range(4)],
        me_emblems=[{"id": EMBLEM_WINTER_ORCHIS, "countdown": None}],
        me_pp=10,
        opp_hp=20,
    )
    gov = swb_core.live_build(json.dumps(spec_overflow))
    gov.step(PLAY_OFFSET + 0)
    vc2 = json.loads(swb_core.live_view(gov, 0))
    assert len(vc2["me"]["board"]) == 5
    assert vc2["me"]["board"][4]["card"] == CARD_WINTER_ORCHIS
    assert len(vc2["me"]["emblems"]) == 1  # unique / ignore stacking


# ---------------------------------------------------------------------------
# 3. Card 1 (987): Super Evolve adds Bane puppets & persists across turns/clone/live
# ---------------------------------------------------------------------------


def test_winter_orchis_super_evolve_bane_puppets_persist_across_turns_and_hand_full():
    spec = _build_main_spec(
        class_id=7,
        me_hand=[CARD_WINTER_ORCHIS],
        opp_board=[
            {"kind": "unit", "card": CARD_FIGHTER, "atk": 10, "hp": 20, "max_hp": 20},
            {"kind": "unit", "card": CARD_FIGHTER, "atk": 10, "hp": 20, "max_hp": 20},
        ],
        me_pp=9,
        me_super_evo=2,
        turns_started=7,
    )
    g = swb_core.live_build(json.dumps(spec))
    g.step(PLAY_OFFSET + 0)
    assert (SUPER_EVOLVE_OFFSET + 0) in g.legal_actions()
    g.step(SUPER_EVOLVE_OFFSET + 0)

    # obs_v3 字节长度严格保持 1024 不变
    obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8)
    assert obs.shape == (1024,)

    v = json.loads(swb_core.live_view(g, 0))
    assert v["me"]["board"][0]["super_evolved"] is True
    assert v["me"]["board"][0]["atk"] == 8 and v["me"]["board"][0]["hp"] == 8
    assert v["me"]["hand"] == [TOKEN_ENH_PUPPET, TOKEN_PUPPET]
    assert "必杀" in v["me"]["hand_info"][0].get("kw", [])
    assert "必杀" in v["me"]["hand_info"][1].get("kw", [])

    # 1) LiveSpec 往返持久化：live_view -> live_build 后打出，依然带【必杀】
    g_rebuilt = swb_core.live_build(json.dumps(v))
    # 先送掉场上维多利亚腾出格子（6/1 撞 10/20，敌方仍存活剩高血量）
    g_rebuilt.step(_attack_action(2, 1))
    assert len(json.loads(swb_core.live_view(g_rebuilt, 0))["opp"]["board"]) == 2
    # 打出 0 费带【必杀】的悬丝傀儡 (hand slot 1) 进场，并用 1/1 必杀傀儡单换高血巨怪！
    g_rebuilt.step(PLAY_OFFSET + 1)
    v_rb = json.loads(swb_core.live_view(g_rebuilt, 0))
    puppet_on_board = v_rb["me"]["board"][2]
    assert puppet_on_board["card"] == TOKEN_PUPPET
    assert "必杀" in puppet_on_board["kw"]
    assert "疾驰" in puppet_on_board["kw"] and "守护" in puppet_on_board["kw"]
    g_rebuilt.step(_attack_action(2, 1))
    v_killed = json.loads(swb_core.live_view(g_rebuilt, 0))
    assert len(v_killed["opp"]["board"]) == 1  # 第一个 10/20 巨怪已被 1/1 必杀傀儡直接破坏！

    # 2) 跨回合 + clone_game() 持久化：结束我方回合 -> 敌方空过 -> 下回合克隆后再打出改良型·悬丝傀儡
    g_next = g.clone_game()
    # 先腾出 2 个格子：维多利亚(slot 2) 与洛伊德(slot 1) 分别撞两个 10/20 自杀
    g_next.step(_attack_action(2, 1))
    g_next.step(_attack_action(1, 2))
    g_next.step(END_TURN)
    g_next.step(END_TURN)  # 对手空过回到我方下一回合
    g_cloned = g_next.clone_game()
    # 打出跨回合留存的改良型·悬丝傀儡 (hand slot 0) 与悬丝傀儡 (hand slot 0)
    g_cloned.step(PLAY_OFFSET + 0)
    g_cloned.step(PLAY_OFFSET + 0)
    v_next = json.loads(swb_core.live_view(g_cloned, 0))
    enh_unit = next(u for u in v_next["me"]["board"] if u["card"] == TOKEN_ENH_PUPPET)
    pup_unit = next(u for u in v_next["me"]["board"] if u["card"] == TOKEN_PUPPET)
    assert "必杀" in enh_unit["kw"] and "疾驰" in enh_unit["kw"] and "守护" in enh_unit["kw"]
    assert "必杀" in pup_unit["kw"] and "疾驰" in pup_unit["kw"] and "守护" in pup_unit["kw"]
    # 改良型·悬丝傀儡撞第二个 10/19 巨怪，必杀直接破坏
    enh_slot = [u["card"] for u in v_next["me"]["board"]].index(TOKEN_ENH_PUPPET)
    g_cloned.step(_attack_action(enh_slot, 2))
    assert len(json.loads(swb_core.live_view(g_cloned, 0))["opp"]["board"]) == 1

    # 3) 手牌满 8 张 / 9 张时超进化奥契丝不 panic（第 9 张正常赋必杀，溢出牌进墓地）
    for init_hand_n in (8, 9):
        spec_full = _build_main_spec(
            class_id=7,
            me_hand=[CARD_FIGHTER] * init_hand_n,
            me_board=[{"kind": "unit", "card": CARD_WINTER_ORCHIS, "atk": 5, "hp": 5}],
            me_pp=10,
            me_super_evo=2,
            turns_started=7,
        )
        gf = swb_core.live_build(json.dumps(spec_full))
        gf.step(SUPER_EVOLVE_OFFSET + 0)
        vf = json.loads(swb_core.live_view(gf, 0))
        assert len(vf["me"]["hand"]) == 9
        if init_hand_n == 8:
            assert vf["me"]["hand"][8] == TOKEN_ENH_PUPPET
            assert "必杀" in vf["me"]["hand_info"][8].get("kw", [])
            assert TOKEN_PUPPET in vf["me"]["graveyard"]
        else:
            assert TOKEN_ENH_PUPPET in vf["me"]["graveyard"]
            assert TOKEN_PUPPET in vf["me"]["graveyard"]


# ---------------------------------------------------------------------------
# 4. Card 2 (988): 11114120 美丽女王·皮雅希 — Fanfare & Unlimited Board Listener
# ---------------------------------------------------------------------------


def test_piyashi_fanfare_and_board_listener_all_card_types_no_cap_and_empty_enemy():
    spec = _build_main_spec(
        class_id=1,
        me_hand=[CARD_PIYASHI, CARD_FIGHTER, CARD_INSIGHT, CARD_EARTH_SIGIL, CARD_INSIGHT],
        me_deck=[CARD_INSIGHT] * 10,
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 6, "max_hp": 6}],
        me_pp=7,
        me_max_pp=7,
        opp_hp=20,
    )
    g = swb_core.live_build(json.dumps(spec))

    # 1. 打出皮雅希（5 费）：7 - 5 + 2 = 4 PP，抽 2 张牌；皮雅希自身进场绝不触发自己的监听器！
    g.step(PLAY_OFFSET + 0)
    v1 = json.loads(swb_core.live_view(g, 0))
    assert v1["me"]["pp"] == 4
    assert len(v1["me"]["hand"]) == 6  # 原剩余 4 张 + 抽 2 张
    assert v1["me"]["board"][0]["card"] == CARD_PIYASHI
    assert v1["me"]["board"][0]["atk"] == 2 and v1["me"]["board"][0]["hp"] == 2
    assert v1["opp"]["board"][0]["hp"] == 6  # 未触发自身！

    # 2. 同回合连续使用 3 张不同种类其他牌（随从 + 法术 + 护符），每次随机敌方随从打 2，无次数上限！
    # (a) 打出随从 CARD_FIGHTER (2 费): 敌方 6 -> 4 血
    g.step(PLAY_OFFSET + 0)
    assert json.loads(swb_core.live_view(g, 0))["opp"]["board"][0]["hp"] == 4

    # (b) 打出法术 CARD_INSIGHT (1 费): 敌方 4 -> 2 血
    g.step(PLAY_OFFSET + 0)
    assert json.loads(swb_core.live_view(g, 0))["opp"]["board"][0]["hp"] == 2

    # (c) 打出护符 CARD_EARTH_SIGIL (1 费): 敌方 2 -> 0 血被破坏离场！
    g.step(PLAY_OFFSET + 0)
    v_cleared = json.loads(swb_core.live_view(g, 0))
    assert v_cleared["opp"]["board"] == []
    assert v_cleared["opp"]["hp"] == 20  # 仅打敌方随从，绝不误伤主战者

    # 3. 敌方空场（0 随从）时再使用其他卡牌：安全空放不崩溃，主战者血量不变
    spec_empty = _build_main_spec(
        class_id=1,
        me_hand=[CARD_INSIGHT],
        me_board=[{"kind": "unit", "card": CARD_PIYASHI, "atk": 2, "hp": 2}],
        opp_board=[],
        me_pp=5,
        opp_hp=20,
    )
    ge = swb_core.live_build(json.dumps(spec_empty))
    ge.step(PLAY_OFFSET + 0)
    ve = json.loads(swb_core.live_view(ge, 0))
    assert ve["opp"]["hp"] == 20
    assert ve["opp"]["board"] == []


# ---------------------------------------------------------------------------
# 5. Card 3 (989): 11154120 圣夜狱焰·凯尔贝洛斯 — Fanfare, Evolve & Super-Evolve
# ---------------------------------------------------------------------------


def test_holy_night_cerberus_fanfare_evolve_and_super_evolve():
    spec = _build_main_spec(
        class_id=5,
        me_hp=20,
        me_hand=[CARD_HOLY_CERBERUS],
        me_pp=6,
        me_evo=2,
        me_super_evo=2,
        turns_started=7,
    )
    g = swb_core.live_build(json.dumps(spec))

    # 1. 入场曲：自伤 1 (20 -> 19) + 加 1 张『守卫犬的左腕·可可』(90054120) 到手牌
    g.step(PLAY_OFFSET + 0)
    v_fan = json.loads(swb_core.live_view(g, 0))
    assert v_fan["me"]["pp"] == 4
    assert v_fan["me"]["hp"] == 19
    assert v_fan["me"]["board"][0]["card"] == CARD_HOLY_CERBERUS
    assert v_fan["me"]["board"][0]["atk"] == 2 and v_fan["me"]["board"][0]["hp"] == 2
    assert v_fan["me"]["hand"] == [TOKEN_COCO]

    # 2a. 分支 A — 普通进化：4/4，再自伤 1 (19 -> 18) + 加 1 张『守卫犬的右腕·米米』(90054110) 到手牌
    g_evo = g.clone_game()
    g_evo.step(EVOLVE_OFFSET + 0)
    v_evo = json.loads(swb_core.live_view(g_evo, 0))
    assert v_evo["me"]["board"][0]["evolved"] is True and v_evo["me"]["board"][0]["super_evolved"] is False
    assert v_evo["me"]["board"][0]["atk"] == 4 and v_evo["me"]["board"][0]["hp"] == 4
    assert v_evo["me"]["hp"] == 18
    assert v_evo["me"]["hand"] == [TOKEN_COCO, TOKEN_MIMI]

    # 2b. 分支 B — 超进化：5/5，遵循 SVWB 规则同样触发【进化时】自伤 1 (19 -> 18) + 加 1 张米米（且不重复触发两次）
    g_sevo = g.clone_game()
    g_sevo.step(SUPER_EVOLVE_OFFSET + 0)
    v_sevo = json.loads(swb_core.live_view(g_sevo, 0))
    assert v_sevo["me"]["board"][0]["super_evolved"] is True
    assert v_sevo["me"]["board"][0]["atk"] == 5 and v_sevo["me"]["board"][0]["hp"] == 5
    assert v_sevo["me"]["hp"] == 18
    assert v_sevo["me"]["hand"] == [TOKEN_COCO, TOKEN_MIMI]


# ---------------------------------------------------------------------------
# 6. Existing 6 PASSED ONNX models backward compatibility smoke test
# ---------------------------------------------------------------------------


def test_six_existing_passed_onnx_models_load_and_infer_cleanly():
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

    for model_id in SIX_PASSED_ONNX_MODELS:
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
