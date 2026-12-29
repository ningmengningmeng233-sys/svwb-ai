"""Set 10011 (Ver 1.11.0) 「纯增」5 张核心新卡机制 + Rust GrantIgnoresWard + 国服路径探测单测。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from svwb_ai import swb_core
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.observer.master_memory import MasterMemoryReader, _discover_cn_pc11_roots
from svwb_ai.observer.schema_extractor import (
    DEFAULT_CN_METADATA_PATH,
    discover_cn_metadata_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"

# Action-112-v2 constants (mirroring vendor/swb-core/src/env.rs)
END_TURN = 0
PLAY_OFFSET = 1
ATTACK_OFFSET = 10
TARGETS_PER_ATTACKER = 6
EVOLVE_OFFSET = 40
CHOICE_OFFSET = 45

# Set 10011 target cards
CARD_CUPID_SHOT = 11102310       # 丘比特的一击 (1费 中立 法术: 敌方随从或主战者打1)
CARD_WINTER_OWL = 11132120       # 寒空的魔法猫头鹰 (2费 1/1 巫师 随从: 入场曲/进化时 抽1+手牌全增幅1)
CARD_SEA_WALK = 11132310         # 海上漫步 (3费 巫师 法术: 增幅-1费; 选我方1随从无视守护)
CARD_DOROTHY = 11134120          # 极夜的轨迹·桃乐丝 (12费 6/6 巫师 随从: 增幅-1费; 入场曲回手抽6增幅6)
CARD_PHANTOM_ASSAULT = 11131310  # 幻影强袭 (7费 巫师 法术: 增幅-1费; 破坏敌方1随从)

# Existing helper cards
CARD_WARD_GOLIATH = 10001130     # 激震的歌利亚 (4/5 守护)
CARD_STORM_CENTAUR = 10021130    # 人马骑士 (7/5 疾驰)
CARD_INSIGHT = 10031310          # 智慧光辉 (1费 抽1)

PURE_SPELLBOOST_40: list[int] = (
    [11102310] * 3
    + [10031310] * 3
    + [10534110] * 3
    + [10131320] * 3
    + [11132120] * 3
    + [10832310] * 3
    + [10133310] * 3
    + [11132310] * 3
    + [10833310] * 3
    + [10834110] * 1
    + [10901110] * 3
    + [10133320] * 3
    + [11134120] * 3
    + [10134310] * 3
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_bundle():
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 1064
    assert rules == 1382


def _build_main_spec(
    *,
    me_hand: list[int],
    me_hand_info: list[dict] | None = None,
    me_board: list[dict] | None = None,
    opp_board: list[dict] | None = None,
    me_deck: list[int] | None = None,
    me_pp: int = 10,
    me_evo: int = 2,
    turns_started: int = 5,
    opp_hp: int = 20,
) -> dict:
    deck = me_deck if me_deck is not None else [CARD_INSIGHT] * 20
    return {
        "seed": 42,
        "turn": turns_started * 2 - 1,
        "first": 0,
        "phase": "main",
        "me": {
            "class_id": 3,
            "hp": 20,
            "pp": me_pp,
            "max_pp": me_pp,
            "evo": me_evo,
            "super_evo": 2,
            "turns_started": turns_started,
            "hand": me_hand,
            "hand_info": me_hand_info or [],
            "board": me_board or [],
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


def _attack_action(attacker_slot: int, target_slot: int) -> int:
    """target_slot=0 表示敌方主战者，1..5 表示敌方场上 0..4 号位。"""
    return ATTACK_OFFSET + attacker_slot * TARGETS_PER_ATTACKER + target_slot


# ---------------------------------------------------------------------------
# 1. Bundle append-only layout & CardNormalizer integrity
# ---------------------------------------------------------------------------


def test_bundle_append_only_indices_and_normalizer():
    raw = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    cards = raw["cards"]
    assert len(cards) == 1064
    assert len(cards) < 2048

    # 校验既有 0..981 索引锚点零位移（保护已有 ONNX 模型 Embedding 索引）
    assert cards[0]["card_id"] == 10001110
    assert cards[980]["card_id"] == 90074310
    assert cards[981]["card_id"] == 90074320

    by_id = {c["card_id"]: c for c in cards}
    for cid in (
        CARD_CUPID_SHOT,
        CARD_WINTER_OWL,
        CARD_SEA_WALK,
        CARD_DOROTHY,
        CARD_PHANTOM_ASSAULT,
    ):
        assert cid in by_id
        assert by_id[cid]["card_set_id"] == 10011
        assert by_id[cid]["is_collectible"] is True

    CardNormalizer.default.cache_clear()
    norm = CardNormalizer.default()
    assert len(norm.known_bundle_ids) == 1064
    assert norm.card_name_cn(CARD_CUPID_SHOT) == "丘比特的一击"
    assert norm.card_name_cn(CARD_WINTER_OWL) == "寒空的魔法猫头鹰"
    assert norm.card_name_cn(CARD_SEA_WALK) == "海上漫步"
    assert norm.card_name_cn(CARD_DOROTHY) == "极夜的轨迹·桃乐丝"
    assert norm.card_name_cn(CARD_PHANTOM_ASSAULT) == "幻影强袭"


# ---------------------------------------------------------------------------
# 2. Card 1: 11102310 丘比特的一击
# ---------------------------------------------------------------------------


def test_cupid_shot_damages_enemy_leader_or_unit_and_spellboosts():
    # (a) 对敌方主战者打 1 + 触发手牌魔力增幅
    spec_face = _build_main_spec(
        me_hand=[CARD_CUPID_SHOT, CARD_DOROTHY],
        me_hand_info=[{}, {"spellboost": 0}],
        me_pp=5,
        opp_hp=20,
    )
    g = swb_core.live_build(json.dumps(spec_face))
    assert (PLAY_OFFSET + 0) in g.legal_actions()
    g.step(PLAY_OFFSET + 0)
    # 无敌方随从时唯一目标为敌方主战者（可能自动结算或弹出单选项）
    if CHOICE_OFFSET in g.legal_actions():
        g.step(CHOICE_OFFSET)
    v = json.loads(swb_core.live_view(g, 0))
    assert v["opp"]["hp"] == 19
    assert v["me"]["pp"] == 4
    assert v["me"]["hand"] == [CARD_DOROTHY]
    assert v["me"]["hand_info"][0]["spellboost"] == 1

    # (b) 敌方场上有随从时可选敌方随从打 1（4/5 -> 4/4）
    spec_unit = _build_main_spec(
        me_hand=[CARD_CUPID_SHOT],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 5}],
        me_pp=5,
        opp_hp=20,
    )
    g2 = swb_core.live_build(json.dumps(spec_unit))
    g2.step(PLAY_OFFSET + 0)
    # 存在 2 个目标（敌方随从与敌方主战者），分别尝试两个分支验证均合法且各扣 1 血
    choices = [a for a in g2.legal_actions() if CHOICE_OFFSET <= a < CHOICE_OFFSET + 16]
    assert len(choices) == 2
    outcomes = []
    for act in choices:
        branch = g2.clone_game()
        branch.step(act)
        vb = json.loads(swb_core.live_view(branch, 0))
        outcomes.append((vb["opp"]["hp"], vb["opp"]["board"][0]["hp"]))
    assert (19, 5) in outcomes
    assert (20, 4) in outcomes


# ---------------------------------------------------------------------------
# 3. Card 2: 11132120 寒空的魔法猫头鹰
# ---------------------------------------------------------------------------


def test_winter_owl_fanfare_and_evolve_draw_and_spellboost():
    spec = _build_main_spec(
        me_hand=[CARD_WINTER_OWL, CARD_DOROTHY],
        me_hand_info=[{}, {"spellboost": 0}],
        me_deck=[CARD_DOROTHY] * 10,
        me_pp=6,
        me_evo=2,
        turns_started=5,
    )
    g = swb_core.live_build(json.dumps(spec))
    # 1. 打出寒空的魔法猫头鹰：消耗 2 费，入场曲抽 1 + 手牌全增幅 1
    g.step(PLAY_OFFSET + 0)
    v1 = json.loads(swb_core.live_view(g, 0))
    assert v1["me"]["pp"] == 4
    assert len(v1["me"]["board"]) == 1
    assert v1["me"]["board"][0]["card"] == CARD_WINTER_OWL
    assert v1["me"]["board"][0]["atk"] == 1 and v1["me"]["board"][0]["hp"] == 1
    assert len(v1["me"]["hand"]) == 2  # 原桃乐丝 + 抽到的 1 张
    assert v1["me"]["hand"][0] == CARD_DOROTHY
    assert v1["me"]["hand_info"][0]["spellboost"] == 1
    assert v1["me"]["hand_info"][1]["spellboost"] == 1  # 抽完后再全体增幅

    # 2. 进化寒空的魔法猫头鹰：3/3，进化时再抽 1 + 手牌全增幅 1
    assert (EVOLVE_OFFSET + 0) in g.legal_actions()
    g.step(EVOLVE_OFFSET + 0)
    v2 = json.loads(swb_core.live_view(g, 0))
    assert v2["me"]["board"][0]["evolved"] is True
    assert v2["me"]["board"][0]["atk"] == 3 and v2["me"]["board"][0]["hp"] == 3
    assert len(v2["me"]["hand"]) == 3
    assert v2["me"]["hand_info"][0]["spellboost"] == 2
    assert v2["me"]["hand_info"][1]["spellboost"] == 2
    assert v2["me"]["hand_info"][2]["spellboost"] == 1


# ---------------------------------------------------------------------------
# 4. Card 3: 11132310 海上漫步 + GrantIgnoresWard 绕墙直击 + LiveSpec 往返
# ---------------------------------------------------------------------------


def test_sea_walk_requires_own_unit_cost_reduction_and_bypasses_ward():
    # (a) 我方空场时海上漫步不可打出（requires_target: true, target: own_unit）
    spec_empty = _build_main_spec(
        me_hand=[CARD_SEA_WALK],
        me_hand_info=[{"spellboost": 3}],
        me_board=[],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 5}],
        me_pp=5,
    )
    g_empty = swb_core.live_build(json.dumps(spec_empty))
    assert (PLAY_OFFSET + 0) not in g_empty.legal_actions()

    # (b) 我方有可攻击随从 + 敌方有守护随从：
    #     打出前不能打脸；3 次增幅后海上漫步 0 费，打出赋予我方随从无视守护 -> 可直接斩杀/打脸！
    spec = _build_main_spec(
        me_hand=[CARD_SEA_WALK],
        me_hand_info=[{"spellboost": 3}],
        me_board=[
            {
                "kind": "unit",
                "card": CARD_STORM_CENTAUR,
                "atk": 7,
                "hp": 5,
                "summoned_this_turn": False,
                "can_attack": True,
            }
        ],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 5}],
        me_pp=1,  # 检验 3 次增幅后确实降为 0 费（远低于原费 3 费）
        opp_hp=20,
    )
    g = swb_core.live_build(json.dumps(spec))
    # 打出海上漫步前：被守护阻挡，不能直击敌方主战者（target_slot=0），只能撞 1 号位守护
    acts_before = g.legal_actions()
    assert _attack_action(0, 0) not in acts_before
    assert _attack_action(0, 1) in acts_before
    assert (PLAY_OFFSET + 0) in acts_before

    # 打出 0 费海上漫步并选定我方 0 号位人马骑士
    g.step(PLAY_OFFSET + 0)
    if CHOICE_OFFSET in g.legal_actions():
        g.step(CHOICE_OFFSET)

    v_after_spell = json.loads(swb_core.live_view(g, 0))
    assert v_after_spell["me"]["pp"] == 1  # 0 费打出，PP 未扣
    assert v_after_spell["me"]["board"][0]["ignores_ward"] is True

    # 现在可直接无视守护直击敌方主战者！
    acts_after = g.legal_actions()
    assert _attack_action(0, 0) in acts_after
    g.step(_attack_action(0, 0))
    v_hit = json.loads(swb_core.live_view(g, 0))
    assert v_hit["opp"]["hp"] == 13  # 20 - 7 = 13
    assert v_hit["opp"]["board"][0]["hp"] == 5  # 守护随从安然无恙

    # (c) LiveSpec round-trip: live_build 读取 granted_ignores_ward=True 同样可直接穿墙
    rebuilt = swb_core.live_build(json.dumps(v_after_spell))
    assert _attack_action(0, 0) in rebuilt.legal_actions()


# ---------------------------------------------------------------------------
# 5. Card 4: 11134120 极夜的轨迹·桃乐丝
# ---------------------------------------------------------------------------


def test_dorothy_spellboost_discount_and_return_draw6_boost6_no_pp_restore():
    spec = _build_main_spec(
        me_hand=[CARD_DOROTHY, CARD_INSIGHT, CARD_CUPID_SHOT],
        me_hand_info=[{"spellboost": 8}, {}, {}],  # 12 - 8 = 4 费
        me_deck=[CARD_PHANTOM_ASSAULT] * 12,
        me_pp=6,
    )
    g = swb_core.live_build(json.dumps(spec))
    assert (PLAY_OFFSET + 0) in g.legal_actions()
    g.step(PLAY_OFFSET + 0)

    v = json.loads(swb_core.live_view(g, 0))
    # 消耗 4 费（6 -> 2），绝不回复 PP
    assert v["me"]["pp"] == 2
    # 场上出现 6/6 桃乐丝
    assert len(v["me"]["board"]) == 1
    assert v["me"]["board"][0]["card"] == CARD_DOROTHY
    assert v["me"]["board"][0]["atk"] == 6 and v["me"]["board"][0]["hp"] == 6
    # 手牌其余 2 张洗回牌组（12 + 2 - 6 = 8 张剩余牌组），抽 6 张且每张被增幅 6 次
    assert len(v["me"]["deck"]) == 8
    assert len(v["me"]["hand"]) == 6
    assert all(info["spellboost"] == 6 for info in v["me"]["hand_info"])
    # 抽到的 7 费幻影强袭经 6 次增幅后费用应降为 1 费
    for cid, info in zip(v["me"]["hand"], v["me"]["hand_info"]):
        if cid == CARD_PHANTOM_ASSAULT:
            assert info["cost"] == 1


# ---------------------------------------------------------------------------
# 6. Card 5: 11131310 幻影强袭
# ---------------------------------------------------------------------------


def test_phantom_assault_requires_enemy_unit_discount_and_destroys():
    # (a) 敌方空场时不可打出
    spec_empty = _build_main_spec(
        me_hand=[CARD_PHANTOM_ASSAULT],
        me_hand_info=[{"spellboost": 5}],  # 7 - 5 = 2 费
        opp_board=[],
        me_pp=5,
    )
    g_empty = swb_core.live_build(json.dumps(spec_empty))
    assert (PLAY_OFFSET + 0) not in g_empty.legal_actions()

    # (b) 敌方有高血随从时，5 次增幅 2 费打出直接破坏并增幅其余手牌
    spec = _build_main_spec(
        me_hand=[CARD_PHANTOM_ASSAULT, CARD_DOROTHY],
        me_hand_info=[{"spellboost": 5}, {"spellboost": 0}],
        opp_board=[{"kind": "unit", "card": CARD_WARD_GOLIATH, "atk": 4, "hp": 10, "max_hp": 10}],
        me_pp=4,
    )
    g = swb_core.live_build(json.dumps(spec))
    assert (PLAY_OFFSET + 0) in g.legal_actions()
    g.step(PLAY_OFFSET + 0)
    if CHOICE_OFFSET in g.legal_actions():
        g.step(CHOICE_OFFSET)

    v = json.loads(swb_core.live_view(g, 0))
    assert v["me"]["pp"] == 2  # 4 - 2 = 2
    assert v["opp"]["board"] == []  # 目标随从已被破坏离场
    assert v["me"]["hand"] == [CARD_DOROTHY]
    assert v["me"]["hand_info"][0]["spellboost"] == 1


# ---------------------------------------------------------------------------
# 7. Full 40-card 「纯增」 deck simulation smoke test
# ---------------------------------------------------------------------------


def test_pure_spellboost_40_card_deck_full_games():
    assert len(PURE_SPELLBOOST_40) == 40
    for seed in (101, 202, 303):
        g = swb_core.Game(PURE_SPELLBOOST_40, 3, PURE_SPELLBOOST_40, 3, seed)
        g.reset(seed)
        steps = 0
        while not (g.terminated or g.truncated) and steps < 400:
            acts = g.legal_actions()
            assert acts
            # 优先出牌/选择/攻击，避免无限空过
            g.step(acts[-1] if len(acts) > 1 and acts[0] == END_TURN else acts[0])
            steps += 1
        obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8)
        assert obs.shape == (1024,)
        assert steps > 5


# ---------------------------------------------------------------------------
# 8. CN Ver 1.11.0 (F:\pc11110 / newest F:\pc11*) auto-discovery
# ---------------------------------------------------------------------------


def test_cn_ver1110_auto_discovery_prioritizes_pc11110_and_newest(tmp_path: Path):
    rel_meta = Path(r"MuMu模拟器x影之诗高清版_Data\il2cpp_data\Metadata\global-metadata.dat")
    old_meta = tmp_path / "pc111015" / rel_meta
    new_meta = tmp_path / "pc11110" / rel_meta
    old_meta.parent.mkdir(parents=True)
    new_meta.parent.mkdir(parents=True)
    old_meta.write_bytes(b"old")
    new_meta.write_bytes(b"new")
    # 故意把旧版 pc111015 的 mtime 设得比 pc11110 更新（模拟旧目录被修复/触碰），验证版本号仍绝对优先
    os.utime(old_meta, (1_900_000_000, 1_900_000_000))
    os.utime(new_meta, (1_700_000_000, 1_700_000_000))

    picked = discover_cn_metadata_path(tmp_path)
    assert picked == new_meta

    # 同理 MasterMemory 搜索根列表：即使 pc111015 的 meta mtime 更新，仍必须把 pc11110 排在前面
    old_p = tmp_path / "pc111015" / "MuMu模拟器x影之诗高清版_Data" / "Persistent" / "meta"
    new_p = tmp_path / "pc11110" / "MuMu模拟器x影之诗高清版_Data" / "Persistent" / "meta"
    old_p.parent.mkdir(parents=True)
    new_p.parent.mkdir(parents=True)
    old_p.write_bytes(b"m1")
    new_p.write_bytes(b"m2")
    os.utime(old_p, (1_900_000_000, 1_900_000_000))
    os.utime(new_p, (1_700_000_000, 1_700_000_000))

    roots = _discover_cn_pc11_roots(tmp_path)
    idx_new = roots.index(new_p.parent)
    idx_old = roots.index(old_p.parent)
    assert idx_new < idx_old

    # 再验证未来版本 pc11120 即使 mtime 更旧也优先于 pc11110
    future_meta = tmp_path / "pc11120" / rel_meta
    future_meta.parent.mkdir(parents=True)
    future_meta.write_bytes(b"future")
    os.utime(future_meta, (1_600_000_000, 1_600_000_000))
    assert discover_cn_metadata_path(tmp_path) == future_meta

    # 若本机存在真实 F:\pc11110，验证默认路径指向它且 MasterMemory 含全部 5 张 11 弹新卡
    if Path(r"F:\pc11110").is_dir():
        assert "pc11110" in str(DEFAULT_CN_METADATA_PATH).lower()
        hit = MasterMemoryReader.discover_with_xor()
        assert hit is not None
        assert "pc11110" in str(hit[0]).lower()
        mm = MasterMemoryReader.from_file(hit[0], xor_key=hit[1], force_pure_python=True)
        card_map = mm.card_base_map()
        for cid in (
            CARD_CUPID_SHOT,
            CARD_WINTER_OWL,
            CARD_SEA_WALK,
            CARD_DOROTHY,
            CARD_PHANTOM_ASSAULT,
        ):
            assert cid in card_map
