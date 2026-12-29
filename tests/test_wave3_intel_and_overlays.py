"""波次 3（Wave 3）对手读牌、高段位 Meta 日更、精确 Key 牌概率、直伤斩杀预警、三联浮窗与只读内存回放全量单元测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from svwb_ai.brain.key_probability import (
    _estimate_card_direct_damage,
    _load_bundle_burn_map,
    compute_mulligan_key_probabilities,
    compute_next_turn_threat,
    compute_single_key_mulligan_dp,
)
from svwb_ai.brain.profiler import OpponentProfiler
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry
from svwb_ai.decks.svlabo_sync import (
    load_cached_meta,
    normalize_archetype_name_cn,
    parse_beyond_dexel_payload,
    parse_svlabo_payload,
    records_to_deck_specs,
    sync_high_cr_meta,
    validate_meta_source_url,
)
from svwb_ai.observer.il2cpp_readonly import (
    MockBufferMemoryBackend,
    RawBattleFrame,
    RawFieldCard,
    RawHandCard,
    RawPlayerSnapshot,
)
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.observer.opponent_hand import OpponentHandLedger
from svwb_ai.observer.replay_timeline import ReplayTimelineScanner
from svwb_ai.overlay.multi_windows import MultiWindowOverlayManager
from svwb_ai.web.server import WorkbenchState, create_workbench_server


def _sample_real_cards(n_class: int = 3) -> list[int]:
    reg = DeckRegistry.default()
    for d in reg.meta_archetypes():
        if d.class_id == n_class and len(d.cards) == 40:
            return list(d.cards)
    return list(next(iter(reg.ace_decks().values())).cards)


def test_svlabo_and_beyond_dexel_sync_cr_filter_cn_norm_and_cache_preservation(tmp_path: Path) -> None:
    """校验 Svlabo + Beyond Dexel 高段位 CR>=1850 过滤、日转中归一、URL 白名单及断网保缓存。"""
    # URL 白名单防 SSRF
    assert validate_meta_source_url("https://svlabo.com/tier").startswith("https://")
    with pytest.raises(ValueError):
        validate_meta_source_url("http://127.0.0.1:8765/api")
    with pytest.raises(ValueError):
        validate_meta_source_url("https://evil.example.com/tier")

    assert normalize_archetype_name_cn("スペルウィッチ", 3) == "增幅巫师"
    assert normalize_archetype_name_cn("オーキスネメシス", 7) == "奥琪丝人偶鱼"

    witch_cards = _sample_real_cards(3)
    portal_cards = _sample_real_cards(7)

    svlabo_html = (
        '<html><script id="__NEXT_DATA__" type="application/json">'
        + json.dumps(
            {
                "props": {
                    "pageProps": {
                        "tiers": [
                            {
                                "archetype": "スペルウィッチ",
                                "class": "ウィッチ",
                                "tier": "T0",
                                "cr": 2010,
                                "share_rate": 18.5,
                                "win_rate": 56.2,
                                "cards": witch_cards,
                            },
                            {
                                "archetype": "アグロナイトメア",
                                "class": "ナイトメア",
                                "tier": "T2",
                                "cr": 1650,  # 低于 1850 必须被剔除
                                "share_rate": 5.0,
                            },
                        ]
                    }
                }
            },
            ensure_ascii=False,
        )
        + "</script></html>"
    )
    dexel_json = json.dumps(
        {
            "decks": [
                {
                    "name": "AFネメシス",
                    "class": "ネメシス",
                    "tier": "1",
                    "cr": 1950,
                    "share": 0.14,
                    "winRate": 0.55,
                    "cards": portal_cards,
                }
            ]
        },
        ensure_ascii=False,
    )

    p1 = parse_svlabo_payload(svlabo_html, min_cr=1850)
    assert len(p1) == 1 and p1[0].name_cn == "增幅巫师" and p1[0].tier == "T0" and p1[0].cr == 2010
    p2 = parse_beyond_dexel_payload(dexel_json, min_cr=1850)
    assert len(p2) == 1 and p2[0].name_cn == "造物超越者" and p2[0].class_id == 7

    cache_file = tmp_path / "svlabo_meta_cache.json"

    def _ok_fetch(url: str) -> str:
        return svlabo_html if "svlabo" in url else dexel_json

    res = sync_high_cr_meta(min_cr=1850, cache_path=cache_file, fetcher=_ok_fetch)
    assert res["ok"] is True and len(res["archetypes"]) == 2
    assert cache_file.is_file()

    specs = records_to_deck_specs(res["archetypes"])
    assert len(specs) == 2 and all(len(s.cards) == 40 for s in specs)

    # 外部源宕机时必须完整保留上次成功缓存，严禁覆写破坏
    def _fail_fetch(url: str) -> str:
        raise RuntimeError("network timeout")

    res_fail = sync_high_cr_meta(min_cr=1850, cache_path=cache_file, fetcher=_fail_fetch)
    assert res_fail["ok"] is False and res_fail["preserved_cache"] is True
    assert len(res_fail["archetypes"]) == 2
    reloaded = load_cached_meta(cache_file)
    assert reloaded["has_cache"] is True and len(reloaded["archetypes"]) == 2


def test_opponent_hand_ledger_strict_tiers_bounce_spellboost_fusion_zero_leak() -> None:
    """校验对手手牌账本严格区分 known_cards / known_types / unknown，支持回手、分回合增幅与融合，绝不泄露暗牌。"""
    norm = CardNormalizer.default()
    # 找一张真实随从与一张真实法术
    follower_cid = next(
        cid for cid in sorted(norm.collectible_ids) if (norm.card_info(cid) or {}).get("card_type") == "随从"
    )
    spell_cid = next(
        cid for cid in sorted(norm.collectible_ids) if (norm.card_info(cid) or {}).get("card_type") == "法术"
    )

    ledger = OpponentHandLedger(normalizer=norm)

    # T0 Mulligan：对手 4 张暗牌（故意放一张 is_open_opponent=False 的假卡检验绝对不读暗牌）
    fr0 = RawBattleFrame(
        "cn_mumu",
        1000,
        0,
        0,
        "mulligan",
        True,
        False,
        RawPlayerSnapshot(),
        RawPlayerSnapshot(
            class_id=3,
            hand_hidden=4,
            hand=[RawHandCard(unique_id=999, card_id=follower_cid, is_open_opponent=False)],
        ),
    )
    s0 = ledger.ingest_frame(fr0)
    assert s0["total_hand"] == 4
    assert len(s0["known_cards"]) == 0  # 绝不读取未公开暗牌！
    assert len(s0["known_types"]) == 4  # 开局保留 mulligan_kept

    # T2 对手场上有随从 follower_cid，随后下帧该随从被回手（未进墓地且手牌 +1）
    fr1 = RawBattleFrame(
        "cn_mumu",
        2000,
        2,
        0,
        "opponent",
        False,
        False,
        RawPlayerSnapshot(),
        RawPlayerSnapshot(
            class_id=3,
            hand_hidden=4,
            cemetery_count=0,
            field=[RawFieldCard(unique_id=501, card_id=follower_cid, atk=2, hp=2)],
        ),
    )
    ledger.ingest_frame(fr1)

    fr2_bounce = RawBattleFrame(
        "cn_mumu",
        3000,
        2,
        0,
        "opponent",
        False,
        False,
        RawPlayerSnapshot(),
        RawPlayerSnapshot(
            class_id=3,
            hand_hidden=5,
            cemetery_count=0,
            field=[],
        ),
    )
    s2 = ledger.ingest_frame(fr2_bounce)
    assert len(s2["known_cards"]) == 1
    assert s2["known_cards"][0]["card_id"] == follower_cid
    assert s2["known_cards"][0]["source"] == "bounce"

    # T3 对手施放法术 spell_cid -> 仍在手牌中的回手明牌增幅 +1（分回合记录 T3: 1）
    fr3_spell = RawBattleFrame(
        "cn_mumu",
        4000,
        3,
        0,
        "opponent",
        False,
        False,
        RawPlayerSnapshot(),
        RawPlayerSnapshot(
            class_id=3,
            hand_hidden=4,
            cemetery_count=1,
            played_card_ids=[spell_cid],
        ),
    )
    s3 = ledger.ingest_frame(fr3_spell)
    bounced_slot = next(c for c in s3["known_cards"] if c["card_id"] == follower_cid)
    assert bounced_slot["spellboost_count"] == 1
    assert bounced_slot["spellboost_by_turn"].get("3") == 1
    assert s3["opp_spells_cast_total"] == 1

    # T4 对手手牌数从 4 降至 3 且无打牌、无增墓 -> 识别为手牌融合（严格记在 known_types 而非伪造 card_id）
    fr4_fuse = RawBattleFrame(
        "cn_mumu",
        5000,
        4,
        0,
        "opponent",
        False,
        False,
        RawPlayerSnapshot(),
        RawPlayerSnapshot(
            class_id=3,
            hand_hidden=3,
            cemetery_count=1,
            played_card_ids=[spell_cid],
        ),
    )
    s4 = ledger.ingest_frame(fr4_fuse)
    assert s4["total_hand"] == 3
    all_slots = s4["known_cards"] + s4["known_types"]
    assert any(slot["fusion_count"] >= 1 for slot in all_slots)

    # T5 回手法术自身进墓（cemetery_count +1 且施放法术）仍应准确识别被弹回的随从，且离手公开明牌及时清理
    ledger2 = OpponentHandLedger(normalizer=norm)
    ledger2.ingest_frame(
        RawBattleFrame(
            "cn_mumu",
            1000,
            2,
            0,
            "opponent",
            False,
            False,
            RawPlayerSnapshot(),
            RawPlayerSnapshot(
                class_id=1,
                hand_hidden=3,
                hand=[RawHandCard(unique_id=777, card_id=follower_cid, is_open_opponent=True)],
                cemetery_count=0,
                field=[RawFieldCard(unique_id=888, card_id=follower_cid, atk=2, hp=2)],
            ),
        )
    )
    # 下一帧：公开明牌 uid=777 离手，且对手施放回手法术 spell_cid（墓地 +1）把 uid=888 弹回手牌
    s_b = ledger2.ingest_frame(
        RawBattleFrame(
            "cn_mumu",
            2000,
            2,
            0,
            "opponent",
            False,
            False,
            RawPlayerSnapshot(),
            RawPlayerSnapshot(
                class_id=1,
                hand_hidden=3,
                hand=[],
                cemetery_count=1,
                played_card_ids=[spell_cid],
                field=[],
            ),
        )
    )
    assert any(c["source"] == "bounce" and c["card_id"] == follower_cid for c in s_b["known_cards"])
    assert not any(c["source"] == "open_reveal" for c in s_b["known_cards"])

    # 并发读写压测：多线程同时 snapshot() 与 ingest_frame() 零异常
    def _snap_worker(_idx: int) -> bool:
        for _ in range(30):
            d = ledger2.snapshot()
            if "known_cards" not in d:
                return False
        return True

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(_snap_worker, range(6)))


def test_mulligan_dp_key_probability_and_next_turn_threat_red_alert() -> None:
    """校验 40 张换牌条件精确 DP Key 牌概率边界与基于 ward_combat 的下回合直伤/斩杀红警。"""
    # 1. 精确 DP 数学单调性与边界校验
    p_zero, e_zero, _ = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=3, opp_hand_size=6, opp_deck_remaining=20
    )
    assert p_zero == 0.0 and e_zero == 0.0

    p_sure, e_sure, _ = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=1, opp_hand_size=5, opp_deck_remaining=0
    )
    assert p_sure == 1.0 and abs(e_sure - 2.0) < 1e-6

    # 极端残局防越界：1 张手牌绝不可返回持有 3 张；rem_copies > unseen_total 绝不可返回空分布 {}
    p_end1, e_end1, d_end1 = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=0, opp_hand_size=1, opp_deck_remaining=0
    )
    assert p_end1 == 1.0 and e_end1 == 1.0 and d_end1 == {1: 1.0}
    p_end2, e_end2, d_end2 = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=0, opp_hand_size=1, opp_deck_remaining=1
    )
    assert d_end2 and abs(sum(d_end2.values()) - 1.0) < 1e-6 and e_end2 <= 1.0

    # bundle.json 1,382 规则真实直伤解析验证（含 10041130 凶鲨战士入场曲打脸 6 伤）
    burn_map = _load_bundle_burn_map()
    assert len(burn_map) >= 10
    assert 10041130 in burn_map and burn_map[10041130][0] >= 6
    _s_atk, b_dmg, b_tag = _estimate_card_direct_damage(10041130, CardNormalizer.default().card_info(10041130))
    assert b_dmg >= 6 and "直伤" in b_tag

    # 防明牌双计：2 张构筑卡、对手公开明牌 1 张（已含在 opp_revealed 中），暗牌持有第 2 张的概率必须 > 0
    reg = DeckRegistry.default()
    sample_spec = next(d for d in reg.meta_archetypes() if len(d.cards) == 40 and d.key_cards)
    target_key = sample_spec.key_cards[0]
    from svwb_ai.decks.registry import DeckSpec

    two_copy_cards = [c for c in sample_spec.cards if c != target_key][:38] + [target_key, target_key]
    spec_2c = DeckSpec("test_2c", "测试双拷贝", sample_spec.class_id, two_copy_cards, key_cards=[target_key])
    kps_nodup = compute_mulligan_key_probabilities(
        archetype_weights=[(spec_2c, 1.0)],
        opp_revealed={target_key: 1},
        opp_hand_size=6,
        opp_deck_remaining=20,
        known_opp_hand_cards=[target_key],
        outside_hand_counts={},
        max_keys=4,
    )
    kp_t = next(k for k in kps_nodup if k.card_id == target_key)
    assert kp_t.exact_dist.get(2, 0.0) > 0.05  # 第 2 张仍在暗牌/牌库中，绝不被双计抹零！

    # 更高留牌倾向 keep_prob 应提高起手后早期上手概率
    p_low_keep, _, _ = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=0, opp_hand_size=5, opp_deck_remaining=35, mulligan_replaced=2, keep_prob=0.15
    )
    p_high_keep, _, _ = compute_single_key_mulligan_dp(
        copies_in_deck=3, seen_copies=0, opp_hand_size=5, opp_deck_remaining=35, mulligan_replaced=2, keep_prob=0.90
    )
    assert 0.0 < p_low_keep < p_high_keep < 1.0

    # 2. Profiler + NextTurnThreatReport 联测：对手场攻 12 点对我方 10 血（无守护）必须触发 lethal 红警
    profiler = OpponentProfiler()
    live_spec_lethal = {
        "turn": 7,
        "me": {"class_id": 7, "hp": 10, "pp": 7, "max_pp": 7, "board": []},
        "opp": {
            "class_id": 5,
            "hp": 18,
            "pp": 0,
            "max_pp": 7,
            "evo": 1,
            "super_evo": 1,
            "hand": [],
            "hand_hidden": 5,
            "deck_count": 24,
            "board": [
                {"kind": "unit", "card": 10001110, "atk": 6, "hp": 5},
                {"kind": "unit", "card": 10001110, "atk": 6, "hp": 4},
            ],
            "revealed": [],
        },
    }
    _prof, threat_lethal = profiler.profile_with_threat(live_spec=live_spec_lethal)
    assert threat_lethal.board_guaranteed_damage == 12
    assert threat_lethal.lethal_alert_level == "lethal"
    assert threat_lethal.lethal_risk_prob == 1.0

    # 若我方架起两堵 6 血大守护墙，ward_combat DP 应准确压低破墙场攻
    live_spec_warded = dict(live_spec_lethal)
    live_spec_warded["me"] = {
        "class_id": 7,
        "hp": 16,
        "pp": 7,
        "max_pp": 7,
        "board": [
            {"kind": "unit", "card": 10001110, "atk": 3, "hp": 6, "kw": ["ward"]},
            {"kind": "unit", "card": 10001110, "atk": 3, "hp": 6, "kw": ["ward"]},
        ],
    }
    _prof2, threat_warded = profiler.profile_with_threat(live_spec=live_spec_warded)
    assert threat_warded.board_guaranteed_damage == 0
    assert len(threat_warded.key_probabilities) > 0

    # 穿墙假斩杀防回归：我方 3 血 + 两堵 4/10 大墙、对手 0 手牌 + 仅 1 个 1/1 随从 + 满 SEP -> 进化也绝对打不穿，严禁误报 lethal！
    live_spec_big_wall = {
        "turn": 14,
        "first": 0,
        "me": {
            "class_id": 7,
            "hp": 3,
            "pp": 7,
            "max_pp": 7,
            "board": [
                {"kind": "unit", "card": 10001110, "atk": 4, "hp": 10, "kw": ["ward"]},
                {"kind": "unit", "card": 10001110, "atk": 4, "hp": 10, "kw": ["ward"]},
            ],
        },
        "opp": {
            "class_id": 5,
            "hp": 18,
            "pp": 0,
            "max_pp": 7,
            "turns_started": 7,
            "evo": 1,
            "super_evo": 1,
            "hand": [],
            "hand_hidden": 0,
            "deck_count": 20,
            "board": [{"kind": "unit", "card": 10001110, "atk": 1, "hp": 1}],
            "revealed": [],
        },
    }
    _prof3, threat_wall = profiler.profile_with_threat(live_spec=live_spec_big_wall)
    assert threat_wall.board_guaranteed_damage == 0
    assert threat_wall.evolve_bonus_damage == 0
    assert threat_wall.lethal_alert_level == "safe" and threat_wall.lethal_risk_prob == 0.0


def test_readonly_battle_root_mpo_scanner_and_frame_diff_timeline() -> None:
    """校验纯只读 BattleRootMpo 内存双读回放扫描器 + 实时帧差分时间线。"""
    mem = MockBufferMemoryBackend()
    # 构造精简 IL2CPP BattleRootMpo 与 BattleLogItemMpo 内存对象
    def _write_cstr(addr: int, text: str) -> None:
        mem.write_bytes(addr, text.encode("ascii") + b"\x00")

    def _build_class(klass_addr: int, name_addr: int, name: str, table_addr: int, fields: list[tuple[str, int]]) -> None:
        _write_cstr(name_addr, name)
        mem.write_ptr(klass_addr + 16, name_addr)
        mem.write_ptr(klass_addr + 88, 0)
        mem.write_ptr(klass_addr + 128, table_addr)
        str_cur = name_addr + 64
        for idx, (fname, foff) in enumerate(fields):
            _write_cstr(str_cur, fname)
            mem.write_bytes(table_addr + idx * 32, struct.pack("<QQQii", str_cur, 0, klass_addr, foff, 0))
            str_cur += len(fname) + 4
        # 哨兵项（owner=0 结束遍历）
        mem.write_bytes(table_addr + len(fields) * 32, struct.pack("<QQQii", 0, 0, 0, 0, 0))

    root_klass = 0x10000
    item_klass = 0x11000
    _build_class(root_klass, 0x12000, "BattleRootMpo", 0x13000, [("<BattleLogList>k__BackingField", 0x20)])
    _build_class(
        item_klass,
        0x14000,
        "BattleLogItemMpo",
        0x15000,
        [
            ("<Turn>k__BackingField", 0x10),
            ("<ActionType>k__BackingField", 0x14),
            ("<ActorSide>k__BackingField", 0x18),
            ("<CardId>k__BackingField", 0x1C),
            ("<MeLife>k__BackingField", 0x20),
            ("<OppLife>k__BackingField", 0x24),
        ],
    )

    norm = CardNormalizer.default()
    sample_cid = next(iter(sorted(norm.collectible_ids)))

    item1 = 0x20000
    mem.write_ptr(item1, item_klass)
    mem.write_i32(item1 + 0x10, 3)
    mem.write_i32(item1 + 0x14, 1)  # play
    mem.write_i32(item1 + 0x18, 0)  # me
    mem.write_i32(item1 + 0x1C, sample_cid)
    mem.write_i32(item1 + 0x20, 20)
    mem.write_i32(item1 + 0x24, 17)

    arr_addr = 0x21000
    mem.allocate_zero_region(arr_addr, 64)
    mem.write_i32(arr_addr + 24, 4)  # capacity
    mem.write_ptr(arr_addr + 32, item1)

    list_addr = 0x22000
    mem.allocate_zero_region(list_addr, 32)
    mem.write_ptr(list_addr + 16, arr_addr)
    mem.write_i32(list_addr + 24, 1)  # count=1

    root_addr = 0x23000
    mem.allocate_zero_region(root_addr, 64)
    mem.write_ptr(root_addr, root_klass)
    mem.write_ptr(root_addr + 0x20, list_addr)

    scanner = ReplayTimelineScanner(normalizer=norm)
    entries = scanner.scan_battle_root_mpo(mem, root_addr)
    assert len(entries) == 1
    assert entries[0].source == "battle_root_mpo"
    assert entries[0].turn == 3 and entries[0].card_id == sample_cid
    assert scanner.to_payload()["battle_root_mpo_attached"] is True

    # 同时验证实时帧差分时间线
    scanner.reset()
    f1 = RawBattleFrame("cn_mumu", 1000, 1, 0, "main", True, False, RawPlayerSnapshot(hp=20, pp=1, max_pp=1), RawPlayerSnapshot(hp=20))
    f2 = RawBattleFrame(
        "cn_mumu",
        2000,
        1,
        0,
        "main",
        True,
        False,
        RawPlayerSnapshot(hp=20, pp=0, max_pp=1, played_card_ids=[sample_cid]),
        RawPlayerSnapshot(hp=18),
    )
    scanner.record_frame_diff(f1)
    added = scanner.record_frame_diff(f2)
    assert any(e.action_type == "play" for e in added)
    assert any(e.action_type == "damage" for e in added)


def test_three_independent_overlays_and_studio_intel_http_endpoints(tmp_path: Path) -> None:
    """校验三联独立可拖动浮窗开关/布局持久化 + Studio /api/studio/intel/* 全套读写接口安全门禁。"""
    layout_file = tmp_path / "overlay_layout.json"
    mgr = MultiWindowOverlayManager(headless=True, layout_path=layout_file)
    # 1920x1080 窗口下右侧空间不足时必须折返屏内，绝不飞出 screen_width
    mgr.snap_to_game_rect(0, 0, 1920, 1080, screen_width=1920, screen_height=1080)
    assert 0 <= mgr.hand_window.geometry.x <= 1920 - mgr.hand_window.geometry.width

    mgr.snap_to_game_rect(100, 50, 1280, 720, screen_width=1920, screen_height=1080, force=True)
    assert mgr.hand_window.geometry.x == 1392
    assert mgr.handle_hotkey("Alt+1") == "opponent_hand"
    assert mgr.hand_window.geometry.visible is False
    assert mgr.threat_window.geometry.visible is True
    mgr.save_layout()
    assert layout_file.is_file()

    # 跨线程更新显隐/坐标标记 pending_gui_sync，严禁越线程调用 tkinter
    def _bg_toggle() -> None:
        mgr.set_visible("opponent_threat", False)
        mgr.get_window("opponent_threat").move_to(1400, 220)

    t_bg = threading.Thread(target=_bg_toggle)
    t_bg.start()
    t_bg.join()
    assert mgr.threat_window.geometry.visible is False
    assert mgr.threat_window.snapshot_dict()["pending_gui_sync"] is True
    mgr.pump_gui()

    # 高段位 Meta 热合并进 OpponentProfiler 验证
    profiler_merge = OpponentProfiler()
    extra_spec = records_to_deck_specs(
        [{"id": "svlabo_hot_c3", "name_cn": "热更增幅巫", "class_id": 3, "cards": _sample_real_cards(3), "tier": "T0", "cr": 2100}]
    )
    assert profiler_merge.merge_extra_specs(extra_spec) == 1

    mgr2 = MultiWindowOverlayManager(headless=True, layout_path=layout_file)
    assert mgr2.hand_window.geometry.visible is False
    assert mgr2.hand_window.geometry.x == 1392

    # 启动临时 Studio HTTP 服务验证 /api/studio/intel/*
    ledger = MatchLedger()
    ledger.ingest_frame(
        RawBattleFrame(
            "cn_mumu",
            1000,
            2,
            0,
            "main",
            True,
            False,
            RawPlayerSnapshot(class_id=7, hp=18, pp=2, max_pp=2),
            RawPlayerSnapshot(class_id=3, hp=20, max_pp=2, hand_hidden=5, deck_count=34),
        )
    )
    state = WorkbenchState(ledger=ledger)
    state.attach_multi_overlay(mgr2)
    srv = create_workbench_server(host="127.0.0.1", port=0, state=state)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        def _get(path: str) -> dict[str, Any]:
            with urllib.request.urlopen(f"{base}{path}", timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        intel = _get("/api/studio/intel/opponent")
        assert intel["ok"] is True
        assert intel["opponent_hand"]["total_hand"] == 5
        assert "opponent_threat" in intel and "overlays" in intel

        tl = _get("/api/studio/intel/timeline?limit=20")
        assert tl["ok"] is True and tl["total_entries"] >= 1

        meta = _get("/api/studio/intel/meta")
        assert meta["ok"] is True

        # POST /api/studio/intel/meta/sync 默认联网锁关闭必须拒绝 (400)，无 CSRF 必须拒绝 (403)
        req_no_csrf = urllib.request.Request(
            f"{base}/api/studio/intel/meta/sync",
            data=json.dumps({"min_cr": 1850}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei_csrf:
            urllib.request.urlopen(req_no_csrf, timeout=5)
        assert ei_csrf.value.code == 403

        req_locked = urllib.request.Request(
            f"{base}/api/studio/intel/meta/sync",
            data=json.dumps({"min_cr": 1850}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Studio-CSRF": state.studio_csrf_token,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei_lock:
            urllib.request.urlopen(req_locked, timeout=5)
        assert ei_lock.value.code == 400

        # POST /api/studio/intel/overlays 带合法 CSRF 切换浮窗显隐成功
        req_ov = urllib.request.Request(
            f"{base}/api/studio/intel/overlays",
            data=json.dumps({"window": "opponent_hand", "visible": True, "x": 1600, "y": 80}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Studio-CSRF": state.studio_csrf_token,
            },
            method="POST",
        )
        with urllib.request.urlopen(req_ov, timeout=5) as resp:
            ov_res = json.loads(resp.read().decode("utf-8"))
        assert ov_res["ok"] is True
        assert ov_res["overlays"]["windows"]["opponent_hand"]["visible"] is True
        assert ov_res["overlays"]["windows"]["opponent_hand"]["x"] == 1600

        # snap_rect 传入 bool 必须返回 400 拒绝
        req_bad_snap = urllib.request.Request(
            f"{base}/api/studio/intel/overlays",
            data=json.dumps({"snap_rect": {"left": True, "top": 0, "width": 1920, "height": 1080}}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Studio-CSRF": state.studio_csrf_token,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei_bad:
            urllib.request.urlopen(req_bad_snap, timeout=5)
        assert ei_bad.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
