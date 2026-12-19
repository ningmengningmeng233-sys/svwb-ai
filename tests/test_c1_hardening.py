"""针对绿 C1 深度审计揪出硬伤的专项回归测试。"""

from __future__ import annotations

import struct
from pathlib import Path

from svwb_ai import swb_core
from svwb_ai.actuator.coords import BoardCoordMapper
from svwb_ai.actuator.executor import ActuatorController, _has_state_advanced
from svwb_ai.actuator.human_mouse import HumanMouseDriver, MockMouseBackend
from svwb_ai.brain.router import BrainRouter
from svwb_ai.decks import DeckRegistry
from svwb_ai.observer.il2cpp_readonly import DualClientReader, MockBufferMemoryBackend
from svwb_ai.observer.ledger import LedgerSnapshot
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.gates import GateConfig, evaluate_five_gates
from svwb_ai.rl.model import EntityActionNet


def test_gate_crn_uses_real_heuristic_teacher_not_random(tmp_path: Path):
    ensure_bundle_loaded()
    net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)
    ckpt = net.save_checkpoint(tmp_path / "mini.pt")
    rep = evaluate_five_gates(
        "sword_midrange",
        ckpt,
        None,
        GateConfig(
            legality_games=4,
            lethal_limit=2,
            tactical_limit=2,
            crn_pairs=1,
            crn_vs_teacher=True,
            crn_teacher_worlds=1,
            crn_teacher_beam=4,
            crn_teacher_reply=False,
            require_tactical_gate=False,
            require_winrate_gain=False,
            threads=2,
        ),
    )
    assert rep.details["eval_opponent"] == "heuristic_teacher"
    assert rep.crn_games == 2
    assert 0.0 <= rep.candidate_winrate <= 1.0
    assert 0.0 <= rep.baseline_winrate <= 1.0
    assert abs((rep.candidate_winrate - rep.baseline_winrate) - rep.winrate_delta) < 1e-6


def test_router_same_turn_plan_cache_accelerates_followup_step():
    ensure_bundle_loaded()
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    opp = reg.meta_archetypes()[0]
    router = BrainRouter(registry=reg)

    g = swb_core.new_game(dragon.cards, dragon.class_id, opp.cards, opp.class_id, 42, 0)
    t_fast = swb_core.Teacher(worlds=1, beam=4, reply=False, threads=1, seed=1)
    # 推进到一个有多步同回合规划的非斩杀局面
    cached_hit = False
    for _ in range(50):
        if g.terminated:
            break
        if g.decision_player == 0 and len(g.legal_actions()) > 2:
            dec1 = router.decide(g, dragon.cards, dragon.class_id, opp.class_id, {}, time_budget_ms=900)
            g.step(dec1.recommended_action)
            if not g.terminated and g.decision_player == 0 and len(dec1.steps_cn) >= 2:
                dec2 = router.decide(g, dragon.cards, dragon.class_id, opp.class_id, {}, time_budget_ms=900)
                if dec2.elapsed_ms < 25.0:
                    cached_hit = True
                    break
        else:
            g.step(t_fast.act(g))
    assert cached_hit, "同回合确定性后续步骤应命中规划缓存并在 <25ms 内返回"


def test_observer_discover_battle_roots_zero_hp_and_inferred_class():
    mem = MockBufferMemoryBackend()
    mem.allocate_zero_region(0x10000000, 0x8000)
    # 1. 写入类名字符串区
    name_mpo = 0x10000100
    name_hand = 0x10000200
    name_field = 0x10000240
    mem.write_bytes(name_mpo - 1, b"\x00BattleStatePlayerMpo\x00")
    mem.write_bytes(name_hand - 1, b"\x00BattleHandCardMpo\x00")
    mem.write_bytes(name_field - 1, b"\x00BattleFieldCardMpo\x00")

    # 2. 构造 BattleHandCardMpo Klass & FieldInfo
    klass_hand = 0x10001000
    ft_hand = 0x10001200
    mem.write_bytes(klass_hand + 16, struct.pack("<Q", name_hand))
    mem.write_bytes(klass_hand + 128, struct.pack("<Q", ft_hand))
    hand_fields = [
        ("<UniqueId>k__BackingField", 0x10),
        ("<CardId>k__BackingField", 0x14),
    ]
    str_cursor = 0x10002000
    for idx, (fname, off) in enumerate(hand_fields):
        b = fname.encode("ascii") + b"\x00"
        mem.write_bytes(str_cursor, b)
        mem.write_bytes(ft_hand + idx * 32, struct.pack("<QQQii", str_cursor, 0, klass_hand, off, 0))
        str_cursor += len(b) + 4

    # 3. 构造 BattleStatePlayerMpo Klass & FieldInfo
    klass_mpo = 0x10003000
    ft_mpo = 0x10003200
    mem.write_bytes(klass_mpo + 16, struct.pack("<Q", name_mpo))
    mem.write_bytes(klass_mpo + 128, struct.pack("<Q", ft_mpo))
    mpo_fields = [
        ("<HandCards>k__BackingField", 0x10),
        ("<FieldCards>k__BackingField", 0x18),
        ("<PlayedCardIds>k__BackingField", 0x20),
        ("<DestroyedCardIds>k__BackingField", 0x28),
        ("<DeckCount>k__BackingField", 0x30),
        ("<Life>k__BackingField", 0x34),
        ("<MaxLife>k__BackingField", 0x38),
        ("<Turn>k__BackingField", 0x3C),
        ("<IsEndMulligan>k__BackingField", 0x40),
    ]
    for idx, (fname, off) in enumerate(mpo_fields):
        b = fname.encode("ascii") + b"\x00"
        mem.write_bytes(str_cursor, b)
        mem.write_bytes(ft_mpo + idx * 32, struct.pack("<QQQii", str_cursor, 0, klass_mpo, off, 0))
        str_cursor += len(b) + 4

    # 4. 构造手牌对象（龙族卡牌 10041310）与手牌 List
    card_obj = 0x10005000
    mem.write_bytes(card_obj, struct.pack("<Q", klass_hand))
    mem.write_bytes(card_obj + 0x10, struct.pack("<ii", 101, 10041310))

    hand_arr = 0x10005100
    mem.write_bytes(hand_arr + 0x18, struct.pack("<i", 4))
    mem.write_bytes(hand_arr + 0x20, struct.pack("<Q", card_obj))
    hand_list = 0x10005200
    mem.write_bytes(hand_list + 0x10, struct.pack("<Qi", hand_arr, 1))

    empty_arr = 0x10005300
    mem.write_bytes(empty_arr + 0x18, struct.pack("<i", 4))
    empty_list = 0x10005400
    mem.write_bytes(empty_list + 0x10, struct.pack("<Qi", empty_arr, 0))

    # 5. 构造活体 BattleStatePlayerMpo（生命值故意为 0，验证不再被错误写成 20！）
    mpo_obj = 0x10006000
    mem.write_bytes(mpo_obj, struct.pack("<Q", klass_mpo))
    mem.write_bytes(mpo_obj + 0x10, struct.pack("<Q", hand_list))
    mem.write_bytes(mpo_obj + 0x18, struct.pack("<Q", empty_list))
    mem.write_bytes(mpo_obj + 0x20, struct.pack("<Q", empty_list))
    mem.write_bytes(mpo_obj + 0x28, struct.pack("<Q", empty_list))
    mem.write_bytes(mpo_obj + 0x30, struct.pack("<iiii", 28, 0, 20, 6))
    mem.write_bytes(mpo_obj + 0x40, b"\x01")

    # 注意：不手工传任何 root_address / me_mpo_address！全靠 discover_battle_roots 自动找到！
    reader = DualClientReader(backend=mem, client_profile="cn_mumu")
    assert reader.discover_battle_roots(max_scan_mb=4, timeout_sec=1.0) is True
    assert reader.me_mpo_address == mpo_obj

    frame = reader.read_frame()
    assert frame is not None
    assert frame.me.hp == 0, "hp=0 绝不能被 or 20 篡改为 20"
    assert frame.phase == "ended"
    assert frame.me.class_id == 4, "应从龙族手牌 10041310 自动反推出龙族 class_id=4"


def test_executor_mulligan_toggles_and_target_click_and_opponent_guard():
    mock_mouse = MockMouseBackend()
    coords = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    driver = HumanMouseDriver(backend=mock_mouse, clock_fn=lambda: 0.0, sleep_fn=lambda _: None)
    ctrl = ActuatorController(coords=coords, mouse=driver, clock_fn=lambda: 0.0, sleep_fn=lambda _: None)

    mull_snap = LedgerSnapshot(
        timestamp_ms=1,
        turn=0,
        phase="mulligan",
        mid_match_degraded=False,
        in_popup_shadow_mode=False,
        desync_need_cancel=False,
        desync_reason=None,
        live_spec_dict={"me": {"hand": [1, 2, 3, 4], "board": []}, "opp": {"board": []}},
    )
    # 动作 45 + 0b0101 (=50) 表示换第 0 和第 2 张起手牌再点确定
    mv = ctrl._perform_ui_action(50, mull_snap)
    assert mv.completed is True
    assert mock_mouse.left_down_count == 3  # slot 0, slot 2, confirm

    # 场上选目标必须点 opp_board_slot 而非 choice_slot
    mock_mouse.moves.clear()
    mock_mouse.left_clicks.clear()
    main_snap = LedgerSnapshot(
        timestamp_ms=2,
        turn=4,
        phase="main",
        mid_match_degraded=False,
        in_popup_shadow_mode=True,
        desync_need_cancel=False,
        desync_reason=None,
        live_spec_dict={"me": {"hand": [1], "board": [1]}, "opp": {"board": [1, 2]}},
    )
    mv2 = ctrl._perform_ui_action(46, main_snap, action_desc={"target": {"side": "opp", "slot": 1}})
    assert mv2.completed is True
    expected_pt = coords.opp_board_slot(1, 2)
    last_click = mock_mouse.left_clicks[-1]
    assert abs(last_click[0] - expected_pt[0]) <= 8 and abs(last_click[1] - expected_pt[1]) <= 8

    # 对手回合帧不应被非 END_TURN 动作误判为己方动作生效
    opp_snap = LedgerSnapshot(
        timestamp_ms=3,
        turn=4,
        phase="opponent",
        mid_match_degraded=False,
        in_popup_shadow_mode=False,
        desync_need_cancel=False,
        desync_reason=None,
        live_spec_dict={"me": {"hand": [1], "board": [1]}, "opp": {"board": [1, 2]}},
    )
    assert _has_state_advanced(main_snap, opp_snap, action_id=1) is False
    assert _has_state_advanced(main_snap, opp_snap, action_id=0) is True
