"""零 OCR 每日任务调度器、宝箱续打钩子、16:9 大厅坐标与状态核验驱动全量单元测试。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pytest

from svwb_ai.actuator.coords import BoardCoordMapper, load_coord_overrides
from svwb_ai.actuator.human_mouse import VK_F12, HumanMouseDriver, MockMouseBackend
from svwb_ai.missions import (
    AutomationMode,
    AutopilotConfig,
    AutopilotGuardState,
    ChestFarmConfig,
    ChestFarmHook,
    ChestFarmState,
    DeckCandidate,
    DefaultChestFarmHook,
    MissionCategory,
    MissionItemStatus,
    MissionScheduler,
    ZeroOcrLobbyDriver,
)


@dataclass
class _FakeRawMission:
    mission_id: int
    section_type: int = 1
    achieve_condition: int = 1
    status: int = 0
    progress: int = 0
    require: int = 2
    reward_type: int = 1
    reward_detail_id: int = 0
    reward_number: int = 50
    is_limited: bool = False
    title: str = ""
    can_reroll: bool = True


@dataclass
class _FakeRawDeck:
    deck_id: int
    name: str
    class_id: int
    deck_format_id: int
    cards: list[int]
    order: int = 0
    is_own: bool = True
    deck_code: str = ""


@dataclass
class _FakeVictoryChest:
    campaign_active: bool = True
    reward_count: int = 1
    box_number_text: str = "1/5"
    daily_box_text: str = "1/5"
    gold_box_text: str = "0/1"


def _sample_decks() -> list[Any]:
    return [
        _FakeRawDeck(deck_id=101, name="龙族·跳费疾驰", class_id=4, deck_format_id=2, cards=[10041310] * 40, order=0, is_own=True),
        _FakeRawDeck(deck_id=102, name="皇家·协作中速", class_id=2, deck_format_id=2, cards=[10021110] * 40, order=1, is_own=True),
        _FakeRawDeck(deck_id=103, name="巫师·土之秘术", class_id=3, deck_format_id=2, cards=[10031210] * 40, order=2, is_own=True),
        _FakeRawDeck(deck_id=104, name="精灵·虫妖连击", class_id=1, deck_format_id=2, cards=[10011110] * 40, order=3, is_own=True),
        # 赛制 127 电脑卡组必须被过滤，绝不可被选为主教出战卡组
        _FakeRawDeck(deck_id=999, name="CPU主教预设", class_id=6, deck_format_id=127, cards=[10061110] * 40, order=4, is_own=False),
    ]


def _make_driver_with_states(states: list[dict[str, Any]], *, advance_on_click: bool = True):
    backend = MockMouseBackend(start_pos=(500, 500))
    fake_now = [0.0]

    def _clock() -> float:
        return fake_now[0]

    def _sleep(dt: float) -> None:
        fake_now[0] += max(0.005, dt)

    mouse = HumanMouseDriver(
        backend=backend,
        duration_range_ms=(20, 30),
        steps=4,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    coords = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    idx = [0]

    def _reader() -> dict[str, Any]:
        pos = min(idx[0], len(states) - 1)
        return dict(states[pos])

    if advance_on_click:
        orig_left_up = backend.send_left_up

        def _wrapped_left_up() -> None:
            orig_left_up()
            if idx[0] < len(states) - 1:
                idx[0] += 1

        backend.send_left_up = _wrapped_left_up  # type: ignore[method-assign]

    driver = ZeroOcrLobbyDriver(
        coords,
        mouse,
        state_reader=_reader,
        poll_interval_sec=0.02,
        verify_timeout_sec=0.3,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    return driver, backend


# ---------------------------------------------------------------------------
# 1. 16:9 Lobby Coordinates & JSON Override Profile
# ---------------------------------------------------------------------------


def test_coords_lobby_16_9_letterbox_and_json_override(tmp_path: Path):
    m1080 = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    m_ultrawide = BoardCoordMapper.from_client_rect(0, 0, 2560, 1080)
    m_tall = BoardCoordMapper.from_client_rect(0, 0, 1080, 1920)

    # 校验全部新增大厅坐标均严格落在各自 16:9 有效区域内且互相不重叠
    lobby_pts = [
        m1080.lobby_home_button(),
        m1080.lobby_missions_button(),
        m1080.lobby_battle_button(),
        m1080.mission_tab_daily(),
        m1080.mission_slot_card(0),
        m1080.mission_reroll_button(0),
        m1080.mission_reroll_confirm_button(),
        m1080.mission_claim_button(None),
        m1080.mission_close_button(),
        m1080.mode_ranked_button(),
        m1080.mode_rotation_tab(),
        m1080.mode_unlimited_tab(),
        m1080.mode_solo_practice_button(),
        m1080.deck_select_open_button(),
        m1080.deck_slot(3),
        m1080.deck_confirm_button(),
        m1080.queue_start_match_button(),
        m1080.queue_cancel_match_button(),
        m1080.chest_reward_confirm_button(),
    ]
    assert len(set(lobby_pts)) == len(lobby_pts)
    for x, y in lobby_pts:
        assert 0 < x < 1920
        assert 0 < y < 1080

    # 21:9 超宽屏自动扣除左右 320px 黑边，所有大厅按钮均落在有效 16:9 视口 (320, 2240) 内
    ux_btn, _ = m_ultrawide.lobby_missions_button()
    ux_start, _ = m_ultrawide.queue_start_match_button()
    assert 320 < ux_btn < 2240
    assert 320 < ux_start < 2240

    # 竖屏自动扣除上下黑边
    _, ty = m_tall.queue_start_match_button()
    assert 656 <= ty <= 656 + 608

    # JSON 覆盖加载支持两种格式并校验范围
    ov_path = tmp_path / "coords.json"
    ov_path.write_text(
        json.dumps(
            {
                "version": 1,
                "coords": {
                    "lobby_missions_button": [0.10, 0.20],
                    "queue_start_match_button": {"rx": 0.80, "ry": 0.90},
                },
            }
        ),
        encoding="utf-8",
    )
    overrides = load_coord_overrides(ov_path)
    assert overrides["lobby_missions_button"] == (0.10, 0.20)
    assert overrides["queue_start_match_button"] == (0.80, 0.90)

    custom = m1080.with_override_file(ov_path)
    assert custom.lobby_missions_button() == (192, 216)
    assert custom.queue_start_match_button() == (1536, 972)
    # 既有战斗坐标 100% 保持不变
    assert custom.end_turn_button() == m1080.end_turn_button()

    bad_path = tmp_path / "bad_coords.json"
    bad_path.write_text(json.dumps({"lobby_missions_button": [1.5, 0.2]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_coord_overrides(bad_path)

    # 未知覆盖键不得静默忽略，必须抛 ValueError
    typo_path = tmp_path / "typo_coords.json"
    typo_path.write_text(json.dumps({"lobby_mission_buton": [0.1, 0.2]}), encoding="utf-8")
    with pytest.raises(ValueError, match="未知坐标覆盖键"):
        load_coord_overrides(typo_path)
    with pytest.raises(ValueError, match="未知坐标覆盖键"):
        m1080.with_overrides({"nonexistent_button": (0.2, 0.3)})

    # bool / str / None 等非数值覆盖坐标必须统一抛 ValueError（绝不逃逸 TypeError）
    for bad_val in ([True, 0.2], [0.2, False], ["0.2", 0.3], [None, 0.3], {"rx": "0.1", "ry": 0.2}):
        with pytest.raises(ValueError):
            m1080.with_overrides({"lobby_missions_button": bad_val})

    # post_match_continue_button 与 rematch_button 共用单一真源
    overridden_rematch = m1080.with_overrides({"rematch_button": (0.75, 0.85)})
    assert overridden_rematch.post_match_continue_button() == overridden_rematch.rematch_button() == (1440, 918)


@pytest.mark.parametrize("total_slots", [1, 2, 3, 4, 5, 6])
def test_mission_slot_coords_evenly_distributed_in_bounds_and_distinct(total_slots: int):
    m1080 = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    card_pts = [m1080.mission_slot_card(idx, total_slots=total_slots) for idx in range(total_slots)]
    reroll_pts = [m1080.mission_slot_reroll(idx, total_slots=total_slots) for idx in range(total_slots)]
    claim_pts = [m1080.mission_slot_claim(idx, total_slots=total_slots) for idx in range(total_slots)]

    # 别名与原方法完全一致
    for idx in range(total_slots):
        assert reroll_pts[idx] == m1080.mission_reroll_button(idx, total_slots=total_slots)
        assert claim_pts[idx] == m1080.mission_claim_button(idx, total_slots=total_slots)

    # 严禁静默钳位重合：所有槽位互异、严格单调递增、落在 [0.30, 0.80] 纵向安全区内
    for pts in (card_pts, reroll_pts, claim_pts):
        assert len(set(pts)) == total_slots
        ys = [y for _, y in pts]
        assert ys == sorted(ys)
        for x, y in pts:
            assert 0 < x < 1920
            ry = y / 1080.0
            assert 0.29 < ry < 0.81
            assert 0.0 < ry < 1.0


def test_mission_slot_coords_reject_out_of_range_and_excess_slots():
    m1080 = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    with pytest.raises(ValueError):
        m1080.mission_slot_reroll(-1, total_slots=3)
    with pytest.raises(ValueError):
        m1080.mission_slot_reroll(3, total_slots=3)
    with pytest.raises(ValueError):
        m1080.mission_slot_claim(4, total_slots=4)
    with pytest.raises(ValueError):
        m1080.mission_slot_card(0, total_slots=0)
    with pytest.raises(ValueError):
        m1080.mission_slot_reroll(0, total_slots=7)


def test_deck_slot_bounds_reject_out_of_range_and_no_silent_clamping():
    m1080 = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    pts = [m1080.deck_slot(idx, total_slots=8) for idx in range(8)]
    assert len(set(pts)) == 8
    for idx, (x, y) in enumerate(pts):
        assert m1080.deck_select_slot(idx, total_slots=8) == (x, y)
        assert 0 < x < 1920
        assert 0 < y < 1080

    with pytest.raises(ValueError):
        m1080.deck_slot(-1, total_slots=8)
    with pytest.raises(ValueError):
        m1080.deck_slot(8, total_slots=8)
    with pytest.raises(ValueError):
        m1080.deck_select_slot(4, total_slots=4)
    with pytest.raises(ValueError):
        m1080.deck_slot(0, total_slots=0)
    with pytest.raises(ValueError):
        m1080.deck_slot(0, total_slots=9)


# ---------------------------------------------------------------------------
# 2. Duck-Typed Mission Classification
# ---------------------------------------------------------------------------


def test_classify_mission_duck_typing_dict_and_dataclass():
    sched = MissionScheduler()

    m_class_win = sched.classify_mission(
        _FakeRawMission(mission_id=1, title="用龙族在对战中胜利2次", progress=1, require=2, reward_number=50)
    )
    assert m_class_win.category == MissionCategory.BATTLE_CLASS_WIN
    assert m_class_win.required_class_id == 4
    assert m_class_win.status == MissionItemStatus.ACTIVE
    assert m_class_win.remaining == 1

    m_play = sched.classify_mission({"mission_id": 2, "title": "使用20次随从", "progress": 20, "require": 20, "status": 2})
    assert m_play.category == MissionCategory.BATTLE_PLAY_CARDS
    assert m_play.status == MissionItemStatus.CLAIMABLE
    assert m_play.remaining == 0

    m_evolve = sched.classify_mission({"mission_id": 3, "title": "在对战中进化3次", "progress": 3, "require": 3, "status": 3})
    assert m_evolve.category == MissionCategory.BATTLE_EVOLVE
    assert m_evolve.status == MissionItemStatus.CLEARED

    m_park = sched.classify_mission(_FakeRawMission(mission_id=4, title="创建【影之诗乐园】的虚拟形象", require=1))
    assert m_park.category == MissionCategory.NON_BATTLE_PARK
    assert m_park.status == MissionItemStatus.NEEDS_MANUAL
    assert m_park.needs_manual is True

    m_pack = sched.classify_mission({"mission_id": 5, "title": "购买卡包1次", "require": 1})
    assert m_pack.category == MissionCategory.NON_BATTLE_OTHER
    assert m_pack.needs_manual is True

    m_solo = sched.classify_mission({"mission_id": 6, "title": "在单人练习模式获胜1次", "require": 1})
    assert m_solo.category == MissionCategory.SOLO_PRACTICE
    assert m_solo.required_mode == "solo"


# ---------------------------------------------------------------------------
# 3. Value+Winrate Joint Reroll Priority & Missing-Deck Fallback
# ---------------------------------------------------------------------------


def test_reroll_priority_value_winrate_and_missing_deck_fallback():
    sched = MissionScheduler()
    ace_models = {"dragon_ramp": {"class_id": 4}, "sword_midrange": {"class_id": 2}, "rune_experiment": {"class_id": 3}}
    decks = _sample_decks()

    missions = [
        _FakeRawMission(mission_id=10, title="用龙族在对战中胜利2次", require=2, reward_number=70, can_reroll=True),
        _FakeRawMission(mission_id=11, title="用精灵在对战中胜利3次", require=3, reward_number=20, can_reroll=True),
        _FakeRawMission(mission_id=12, title="创建【影之诗乐园】的虚拟形象", require=1, reward_number=20, can_reroll=True),
    ]
    plan = sched.build_plan(missions, decks, ace_models, reroll_available=True)

    # 非对战乐园任务换任务优先级最高
    assert plan.reroll_candidate is not None
    assert plan.reroll_candidate.mission_id == 12
    assert plan.items[2].status == MissionItemStatus.NEEDS_MANUAL

    # 换完变成非主力职业（精灵有自组卡组）与缺卡组职业（主教只有 127 CPU 卡组）
    missions_after_reroll = [
        _FakeRawMission(mission_id=10, title="用龙族在对战中胜利2次", require=2, reward_number=70, can_reroll=False),
        _FakeRawMission(mission_id=11, title="用精灵在对战中胜利3次", require=3, reward_number=20, can_reroll=False),
        _FakeRawMission(mission_id=13, title="用主教在对战中胜利2次", require=2, reward_number=50, can_reroll=False),
    ]
    plan2 = sched.build_plan(missions_after_reroll, decks, ace_models, reroll_available=False)
    assert plan2.reroll_candidate is None
    # 主教仅有 127 CPU 卡组被过滤 -> 必须明确标记 NEEDS_MANUAL 并跳过
    assert plan2.items[2].status == MissionItemStatus.NEEDS_MANUAL
    assert "主教" in plan2.items[2].manual_reason
    # 精灵有自组卡组 -> 匹配 rust_search
    assert plan2.items[1].selected_deck is not None
    assert plan2.items[1].selected_deck.class_id == 1
    assert plan2.items[1].engine_mode == "rust_search"
    # 下一步优先打龙族王牌模型 + 无限天梯
    assert plan2.next_playable is not None
    assert plan2.next_playable.mission_id == 10
    assert plan2.next_playable.engine_mode == "ace_model"
    assert plan2.next_playable.required_mode == "unlimited_ranked"

    # 若只剩下主力高奖励任务且仍有 reroll_available=True，也不应盲目浪费每日换任务次数
    plan_only_ace = sched.build_plan(
        [_FakeRawMission(mission_id=10, title="用龙族在对战中胜利2次", require=2, reward_number=70, can_reroll=True)],
        decks,
        ace_models,
        reroll_available=True,
    )
    assert plan_only_ace.reroll_candidate is None


# ---------------------------------------------------------------------------
# 4. Dual Completion Modes: Stop-When-Done vs Continue-Chest-Farm
# ---------------------------------------------------------------------------


def test_completion_mode_stop_when_missions_done():
    cfg = AutopilotConfig(enabled=True, automation_mode=AutomationMode.STOP_WHEN_MISSIONS_DONE)
    sched = MissionScheduler(config=cfg)
    ace_models = {2, 3, 4}
    decks = _sample_decks()

    # 1) 有可领奖任务时优先领奖
    p_claim = sched.build_plan(
        [
            {"mission_id": 1, "title": "使用20次随从", "progress": 20, "require": 20, "status": 2},
            {"mission_id": 2, "title": "在对战中胜利2次", "progress": 1, "require": 2, "status": 0},
        ],
        decks,
        ace_models,
    )
    d1 = sched.next_decision(p_claim)
    assert d1.action == "claim_mission"
    assert d1.claim_slots == [0]

    # 2) 任务全部清完并领完（仅剩 1 个不可自动的乐园任务），默认按清完即停模式停机
    p_done = sched.build_plan(
        [
            {"mission_id": 1, "title": "使用20次随从", "progress": 20, "require": 20, "status": 3},
            {"mission_id": 2, "title": "在对战中胜利2次", "progress": 2, "require": 2, "status": 3},
            {"mission_id": 3, "title": "购买卡包1次", "progress": 0, "require": 1, "status": 0},
        ],
        decks,
        ace_models,
    )
    d2 = sched.next_decision(p_done)
    assert d2.action == "stop_done"
    assert d2.should_continue is False
    summ = sched.summary(p_done)
    assert summ.status_code == "done"
    assert summ.cleared_count == 2
    assert summ.needs_manual_count == 1

    # 3) 全仓全是人工任务时直接提示 wait_manual 不死循环
    p_manual_only = sched.build_plan(
        [{"mission_id": 9, "title": "在影之诗乐园拍照1次", "progress": 0, "require": 1, "status": 0}],
        decks,
        ace_models,
    )
    d3 = sched.next_decision(p_manual_only)
    assert d3.action == "wait_manual"
    assert sched.summary(p_manual_only).status_code == "needs_manual_only"


def test_completion_mode_continue_chest_farm_and_custom_hook():
    cfg = AutopilotConfig(
        enabled=True,
        automation_mode=AutomationMode.CONTINUE_CHEST_FARM,
        max_games=10,
        chest_farm=ChestFarmConfig(enabled=True, chest_daily_limit=3, preferred_queue_mode="unlimited_ranked"),
    )
    hook = DefaultChestFarmHook()
    sched = MissionScheduler(config=cfg, chest_hook=hook)
    ace_models = {2, 3, 4}
    decks = _sample_decks()

    p_done = sched.build_plan(
        [{"mission_id": 1, "title": "在对战中胜利2次", "progress": 2, "require": 2, "status": 3}],
        decks,
        ace_models,
    )
    chest_state = ChestFarmState(campaign_active=True, chests_opened_today=1, reward_count=1)
    d_farm = sched.next_decision(p_done, chest_state)
    assert d_farm.action == "farm_chest"
    assert d_farm.should_continue is True
    assert d_farm.queue_mode == "unlimited_ranked"
    assert d_farm.deck is not None and d_farm.deck.class_id == 4  # 最高胜率龙族王牌卡组(0.60)
    assert sched.summary(p_done, chest_state).status_code == "farming_chests"

    # 领到第 3 个宝箱后达到上限自动停机
    hook.on_match_finished(won=True, chest_opened=True, chest_state=chest_state)
    hook.on_match_finished(won=True, chest_opened=True, chest_state=chest_state)
    assert chest_state.chests_opened_today == 3
    d_limit = sched.next_decision(p_done, chest_state)
    assert d_limit.action == "stop_done"
    assert "宝箱上限" in d_limit.reason_cn

    # 验证 ChestFarmHook 协议可扩展自定义策略
    class _VetoHook:
        def should_continue(self, chest_state: ChestFarmState, guard: AutopilotGuardState, config: AutopilotConfig) -> tuple[bool, str]:
            return False, "当前处于维护前停机窗口，跳过刷宝箱"

        def select_chest_deck(self, owned_decks: list[DeckCandidate], ace_models: Any) -> DeckCandidate | None:
            return owned_decks[0] if owned_decks else None

        def on_match_finished(self, won: bool, chest_opened: bool, chest_state: ChestFarmState) -> None:
            return None

    custom_hook = _VetoHook()
    assert isinstance(custom_hook, ChestFarmHook)
    sched_custom = MissionScheduler(config=cfg, chest_hook=custom_hook)
    sched_custom.build_plan([], decks, ace_models)
    d_veto = sched_custom.next_decision(p_done, _FakeVictoryChest(reward_count=0))
    assert d_veto.action == "stop_done"
    assert "停机窗口" in d_veto.reason_cn


# ---------------------------------------------------------------------------
# 5. Guardrails: 6 Consecutive Losses, Read Failures, Unknown Popup, F12
# ---------------------------------------------------------------------------


def test_guardrails_6_losses_read_failures_popup_and_f12():
    sched = MissionScheduler(config=AutopilotConfig(enabled=True, max_consecutive_losses=6, max_games=30))
    plan = sched.build_plan(
        [{"mission_id": 1, "title": "在对战中胜利5次", "progress": 0, "require": 5, "status": 0}],
        _sample_decks(),
        {4},
    )

    # 输 5 局后赢 1 局，连败清零且不熔断
    for _ in range(5):
        g = sched.record_match_result(won=False)
        assert g.paused is False
    g_win = sched.record_match_result(won=True)
    assert g_win.consecutive_losses == 0 and g_win.paused is False

    # 连续输满 6 局 -> 触发 6 连败熔断
    for _ in range(6):
        g = sched.record_match_result(won=False)
    assert g.paused is True
    assert g.tripped_breaker == "consecutive_losses"
    assert "6" in g.pause_reason
    assert sched.next_decision(plan).action == "stop_paused"

    # 重置后测试连续读盘失败熔断（默认 3 次）
    sched.reset_guard()
    assert sched.record_read_failure("RPM error").paused is False
    assert sched.record_read_failure("RPM error").paused is False
    g_rf = sched.record_read_failure("RPM error")
    assert g_rf.paused is True
    assert g_rf.tripped_breaker == "read_failures"

    # 测试未知弹窗 & 断线 & F12 急停
    sched.reset_guard()
    g_pop = sched.record_unknown_popup("maintenance_dialog")
    assert g_pop.paused is True and g_pop.tripped_breaker == "unknown_popup"

    sched.reset_guard()
    g_disc = sched.record_disconnect("timeout")
    assert g_disc.paused is True and g_disc.tripped_breaker == "disconnect"

    sched.reset_guard()
    g_f12 = sched.record_emergency_stop()
    assert g_f12.paused is True and g_f12.emergency_stopped is True and g_f12.tripped_breaker == "f12_estop"


# ---------------------------------------------------------------------------
# 6. ZeroOcrLobbyDriver State-Verified Happy Paths & Safety Aborts
# ---------------------------------------------------------------------------


def test_lobby_driver_state_verified_happy_paths():
    # (a) 打开任务 -> 换任务（含二次确认） -> 领奖
    states_a = [
        {"screen": "lobby", "missions": []},
        {
            "screen": "missions",
            "missions": [{"mission_id": 12, "status": 0, "can_reroll": True, "claimable": False}],
            "reroll_count": 0,
        },
        {"screen": "reroll_confirm", "missions": [{"mission_id": 12, "status": 0, "can_reroll": True}], "reroll_count": 0},
        {
            "screen": "missions",
            "missions": [{"mission_id": 25, "status": 2, "can_reroll": False, "claimable": True}],
            "reroll_count": 1,
        },
        {
            "screen": "missions",
            "missions": [{"mission_id": 25, "status": 3, "can_reroll": False, "claimable": False}],
            "reroll_count": 1,
        },
    ]
    drv_a, backend_a = _make_driver_with_states(states_a)
    res_open = drv_a.open_missions()
    assert res_open.ok is True and res_open.status == "ok"
    res_reroll = drv_a.reroll_mission(0)
    assert res_reroll.ok is True and res_reroll.state_after["reroll_count"] == 1
    res_claim = drv_a.claim_mission(0)
    assert res_claim.ok is True
    assert len(backend_a.left_clicks) == 4  # open + reroll + confirm + claim

    # (b) 切卡组 + 无限天梯排位
    states_b = [
        {"screen": "missions", "selected_deck_id": 102, "queue_mode": "rotation_ranked"},
        {"screen": "lobby", "selected_deck_id": 102, "queue_mode": "rotation_ranked"},
        {"screen": "deck_select", "selected_deck_id": 102, "queue_mode": "rotation_ranked"},
        {"screen": "deck_confirm", "highlighted_deck_id": 101, "selected_deck_id": 101},
        {"screen": "lobby", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "mode_select", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "ranked_rotation", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "ranked_unlimited", "selected_deck_id": 101, "queue_mode": "unlimited_ranked"},
        {"screen": "matching", "selected_deck_id": 101, "queue_mode": "unlimited_ranked"},
    ]
    drv_b, _ = _make_driver_with_states(states_b)
    sel = drv_b.select_deck(0, expected_deck_id=101)
    assert sel.ok is True and sel.state_after["selected_deck_id"] == 101
    q_res = drv_b.queue_unlimited_ranked()
    assert q_res.ok is True and q_res.state_after["screen"] == "matching"

    # (c) 宝箱领奖弹窗确认
    states_c = [
        {"screen": "chest_popup", "chest_popup_open": True},
        {"screen": "ranked_unlimited", "chest_popup_open": False},
    ]
    drv_c, _ = _make_driver_with_states(states_c)
    chest_res = drv_c.confirm_chest_reward()
    assert chest_res.ok is True and chest_res.state_after["chest_popup_open"] is False


def test_lobby_driver_aborts_on_unadvanced_state_popup_read_failure_and_f12():
    sched = MissionScheduler()

    # 1. 点击后状态未推进 -> 中止并报错
    drv_stuck, backend_stuck = _make_driver_with_states(
        [{"screen": "lobby"}],
        advance_on_click=False,
    )
    res_stuck = drv_stuck.open_missions(scheduler=sched)
    assert res_stuck.ok is False and res_stuck.status == "state_not_advanced"
    assert len(backend_stuck.left_clicks) == 1

    # 2. 遇到未知弹窗 -> 零盲点，直接熔断不点击
    drv_pop, backend_pop = _make_driver_with_states([{"screen": "unknown_modal"}])
    res_pop = drv_pop.open_missions(scheduler=sched)
    assert res_pop.ok is False and res_pop.status == "unknown_popup"
    assert len(backend_pop.left_clicks) == 0
    assert sched.guard.paused is True and sched.guard.tripped_breaker == "unknown_popup"

    # 3. 遇到断线重连 -> 零盲点，直接熔断不点击
    sched.reset_guard()
    drv_disc, backend_disc = _make_driver_with_states([{"screen": "disconnected", "disconnected": True}])
    res_disc = drv_disc.queue_unlimited_ranked(scheduler=sched)
    assert res_disc.ok is False and res_disc.status == "disconnected"
    assert len(backend_disc.left_clicks) == 0
    assert sched.guard.paused is True and sched.guard.tripped_breaker == "disconnect"

    # 4. 读盘异常 / 无 state_reader -> 绝不盲点
    sched.reset_guard()
    drv_no_reader = ZeroOcrLobbyDriver(
        BoardCoordMapper.from_client_rect(0, 0, 1920, 1080),
        HumanMouseDriver(backend=MockMouseBackend(), sleep_fn=lambda _: None),
        state_reader=None,
    )
    res_nr = drv_no_reader.claim_mission(0, scheduler=sched)
    assert res_nr.ok is False and res_nr.status == "read_failure"

    # 5. F12 急停触发 -> 立即中止，绝不点击
    sched.reset_guard()
    drv_f12, backend_f12 = _make_driver_with_states([{"screen": "lobby"}, {"screen": "missions"}])
    backend_f12.press_key(VK_F12)
    res_f12 = drv_f12.open_missions(scheduler=sched)
    assert res_f12.ok is False and res_f12.status == "emergency_stopped"
    assert len(backend_f12.left_clicks) == 0
    assert sched.guard.emergency_stopped is True


def test_lobby_driver_execute_decision_dispatch():
    sched = MissionScheduler(
        config=AutopilotConfig(
            enabled=True,
            automation_mode=AutomationMode.CONTINUE_CHEST_FARM,
            chest_farm=ChestFarmConfig(enabled=True, chest_daily_limit=3),
        )
    )
    decks = [
        DeckCandidate(
            deck_id=101,
            name="龙族·跳费疾驰",
            class_id=4,
            is_ace=True,
            expected_winrate=0.60,
            slot_index=0,
        )
    ]
    plan = sched.build_plan(
        [{"mission_id": 1, "title": "用龙族在对战中胜利2次", "progress": 0, "require": 2, "status": 0}],
        decks,
        {4},
    )
    dec_queue = sched.next_decision(plan)
    assert dec_queue.action == "queue_match"

    states = [
        {"screen": "lobby", "selected_deck_id": 999, "queue_mode": "rotation_ranked"},
        {"screen": "deck_select", "selected_deck_id": 999, "queue_mode": "rotation_ranked"},
        {"screen": "deck_confirm", "highlighted_deck_id": 101, "selected_deck_id": 101},
        {"screen": "lobby", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "mode_select", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "ranked_rotation", "selected_deck_id": 101, "queue_mode": "rotation_ranked"},
        {"screen": "ranked_unlimited", "selected_deck_id": 101, "queue_mode": "unlimited_ranked"},
        {"screen": "matching", "selected_deck_id": 101, "queue_mode": "unlimited_ranked"},
    ]
    drv, _ = _make_driver_with_states(states)
    res_q = drv.execute_decision(dec_queue, scheduler=sched)
    assert res_q.ok is True and res_q.state_after["screen"] == "matching"

    # stop_done 调度动作应返回 noop 且不点击
    plan_done = sched.build_plan(
        [{"mission_id": 1, "title": "用龙族在对战中胜利2次", "progress": 2, "require": 2, "status": 3}],
        decks,
        {4},
    )
    dec_stop = sched.next_decision(plan_done, ChestFarmState(chests_opened_today=3))
    assert dec_stop.action == "stop_done"
    res_stop = drv.execute_decision(dec_stop, scheduler=sched)
    assert res_stop.ok is True and res_stop.status == "noop"


def test_scheduler_normalizes_real_raw_deck_info_and_to_dict():
    from svwb_ai.observer.mem_reflection import RawDeckInfo

    raw_cards_pairs = [(10041310, 3), (10042310, 3), (10143120, 34)]
    flat_order = [10041310] * 3 + [10042310] * 3 + [10143120] * 34
    raw_obj = RawDeckInfo(
        deck_id=77,
        name="真实反射龙族",
        class_id=4,
        deck_format_id=2,
        cards=raw_cards_pairs,
        order=flat_order,
        is_own=True,
        deck_code="SVWB-DRG",
    )
    raw_no_order = RawDeckInfo(
        deck_id=78,
        name="无order仅pairs皇家",
        class_id=2,
        deck_format_id=2,
        cards=[(10021110, 20), (10022110, 20)],
        order=[],
        is_own=True,
    )

    sched = MissionScheduler()
    plan = sched.build_plan(
        [
            {"mission_id": 1, "title": "用龙族在对战中胜利2次", "progress": 0, "require": 2, "status": 0},
            {"mission_id": 2, "title": "用皇家护卫在对战中胜利2次", "progress": 0, "require": 2, "status": 0},
        ],
        [raw_obj, raw_no_order.to_dict()],
        {4, 2},
    )

    dragon_deck = plan.items[0].selected_deck
    assert dragon_deck is not None
    assert len(dragon_deck.cards) == 40
    assert dragon_deck.cards == flat_order
    assert dragon_deck.slot_index is None

    sword_deck = plan.items[1].selected_deck
    assert sword_deck is not None
    assert len(sword_deck.cards) == 40
    assert sword_deck.cards.count(10021110) == 20
    assert sword_deck.cards.count(10022110) == 20
