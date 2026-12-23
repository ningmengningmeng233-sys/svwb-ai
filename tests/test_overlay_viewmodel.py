"""Task 7: Windows 影子参谋悬浮窗与 ViewModel TDD 测试。"""

from __future__ import annotations

from svwb_ai.brain.router import BrainDecision, TurnStepAdvice
from svwb_ai.observer.ledger import LedgerSnapshot
from svwb_ai.overlay.advisor_window import ShadowAdvisorOverlay, format_mission_overlay_line
from svwb_ai.overlay.view_model import AdvisorViewModel, MissionOverlayInfo


def _make_snapshot(
    *,
    turn: int = 3,
    phase: str = "main",
    mid_match_degraded: bool = False,
    in_popup_shadow_mode: bool = False,
    desync_need_cancel: bool = False,
    desync_reason: str | None = None,
    played: list[int] | None = None,
    live_spec_dict: dict | None = None,
) -> LedgerSnapshot:
    spec = (
        live_spec_dict
        if live_spec_dict is not None
        else {
            "turn": turn,
            "phase": phase,
            "me": {
                "class_id": 4,
                "pp": 4,
                "max_pp": 4,
                "hp": 20,
                "hand": [10411101, 10411102],
                "board": [],
                "played": list(played or []),
            },
            "opp": {
                "class_id": 2,
                "hp": 18,
                "hand_count": 5,
                "board": [],
            },
        }
    )
    return LedgerSnapshot(
        timestamp_ms=1000,
        turn=turn,
        phase=phase,
        mid_match_degraded=mid_match_degraded,
        in_popup_shadow_mode=in_popup_shadow_mode,
        desync_need_cancel=desync_need_cancel,
        desync_reason=desync_reason,
        live_spec_dict=spec,
    )


def _make_decision(
    *,
    steps: list[TurnStepAdvice] | None = None,
    is_lethal: bool = False,
    win_prob: float = 0.62,
) -> BrainDecision:
    step_list = steps if steps is not None else [
        TurnStepAdvice(action_id=1, text_cn="打出【龙之启示】", q_value=0.35),
        TurnStepAdvice(action_id=10, text_cn="用【水龙神巫女】攻击对手主战者", q_value=0.42),
        TurnStepAdvice(action_id=0, text_cn="结束回合", q_value=0.10),
    ]
    return BrainDecision(
        recommended_action=step_list[0].action_id if step_list else 0,
        win_prob=win_prob,
        is_lethal=is_lethal,
        steps_cn=step_list,
        routed_model="ramp_dragon_v1",
        opp_top_archetypes=[("超越法", 0.72), ("土片法", 0.28)],
        opp_warnings_cn=["对手已累计增幅，注意下回合直伤"],
        elapsed_ms=85.0,
    )


def test_multistep_turn_progression_strikes_done_and_highlights_next() -> None:
    """Case 1: 正常回合多步操作，打完第 1 步后自动划掉第 1 步并高亮第 2 步。"""
    vm = AdvisorViewModel()
    snap1 = _make_snapshot(turn=4, phase="main", played=[])
    dec1 = _make_decision()

    state1 = vm.update_from_snapshot(snap1, dec1)
    assert state1.mode == "playing"
    assert len(state1.steps) == 3
    assert state1.steps[0].strikethrough is False
    assert state1.steps[0].highlighted is True
    assert state1.steps[0].status == "current"
    assert state1.steps[1].highlighted is False
    assert state1.steps[1].status == "pending"

    # 玩家打出了第 1 步，剩余规划从第 2 步开始
    snap2 = _make_snapshot(turn=4, phase="main", played=[10411101])
    dec2 = _make_decision(
        steps=[
            TurnStepAdvice(action_id=10, text_cn="用【水龙神巫女】攻击对手主战者", q_value=0.48),
            TurnStepAdvice(action_id=0, text_cn="结束回合", q_value=0.12),
        ]
    )
    state2 = vm.update_from_snapshot(snap2, dec2)
    assert len(state2.steps) == 3
    assert state2.steps[0].text_cn == "打出【龙之启示】"
    assert state2.steps[0].strikethrough is True
    assert state2.steps[0].highlighted is False
    assert state2.steps[0].status == "done"

    assert state2.steps[1].text_cn == "用【水龙神巫女】攻击对手主战者"
    assert state2.steps[1].strikethrough is False
    assert state2.steps[1].highlighted is True
    assert state2.steps[1].status == "current"
    assert state2.steps[2].status == "pending"


def test_lethal_alert_sets_lethal_banner_style() -> None:
    """Case 2: 发现斩杀时 banner_style == 'lethal_alert'。"""
    vm = AdvisorViewModel()
    snap = _make_snapshot(turn=7, phase="main")
    dec = _make_decision(is_lethal=True, win_prob=1.0)

    state = vm.update_from_snapshot(snap, dec)
    assert state.banner_style == "lethal_alert"
    assert state.mode == "lethal"
    assert "斩杀" in state.banner_text


def test_mid_match_degraded_shows_exact_banner() -> None:
    """Case 3: mid_match_degraded == True 时显示规定降级横幅并锁定代打。"""
    vm = AdvisorViewModel()
    snap = _make_snapshot(turn=5, phase="main", mid_match_degraded=True)
    dec = _make_decision()

    state = vm.update_from_snapshot(snap, dec)
    assert state.mid_match_degraded is True
    assert state.actuator_locked is True
    assert state.banner_style == "degraded_warning"
    assert state.banner_text == "中途接入 · 近似参谋（下一局自动恢复完整记牌与代打解锁）"


def test_popup_desync_prompt_and_idle_standby_state() -> None:
    """Case 4: 弹窗失步显示友好提示，游戏未启动或大厅空闲时显示待命状态。"""
    vm = AdvisorViewModel()

    # 未启动（snap=None）
    standby_none = vm.update_from_snapshot(None, None)
    assert standby_none.mode == "standby"
    assert standby_none.banner_style == "standby"
    assert standby_none.steps == []

    # 大厅空闲
    lobby_snap = _make_snapshot(turn=0, phase="lobby", live_spec_dict={})
    standby_lobby = vm.update_from_snapshot(lobby_snap, None)
    assert standby_lobby.mode == "standby"
    assert standby_lobby.banner_style == "standby"

    # 弹窗失步
    desync_snap = _make_snapshot(
        turn=4,
        phase="main",
        in_popup_shadow_mode=True,
        desync_need_cancel=True,
        desync_reason="融合选择弹窗超时",
    )
    desync_state = vm.update_from_snapshot(desync_snap, None)
    assert desync_state.mode == "desync"
    assert desync_state.banner_style == "desync_prompt"
    assert desync_state.desync_need_cancel is True
    assert "请完成或右键取消当前选择" in desync_state.banner_text


def test_headless_overlay_init_toggles_and_render() -> None:
    """Case 5: 无头模式下 ShadowAdvisorOverlay 初始化、Alt+S/Alt+T 切换与渲染不崩溃。"""
    vm = AdvisorViewModel()
    overlay = ShadowAdvisorOverlay(view_model=vm, headless=True)

    assert overlay.headless is True
    assert overlay.is_visible is True
    assert overlay.is_click_through is True

    # Alt+S 切换显隐
    overlay.handle_hotkey("Alt+S")
    assert overlay.is_visible is False
    overlay.handle_hotkey("Alt+S")
    assert overlay.is_visible is True

    # Alt+T 切换鼠标穿透
    overlay.handle_hotkey("Alt+T")
    assert overlay.is_click_through is False
    overlay.handle_hotkey("Alt+T")
    assert overlay.is_click_through is True

    state = vm.update_from_snapshot(_make_snapshot(turn=2, phase="main"), _make_decision())
    overlay.render(state)
    assert overlay.render_count == 1
    assert overlay.last_state == state
    overlay.close()


def test_mission_overlay_info_four_ui_states_distinguished() -> None:
    """Case 6: MissionOverlayInfo 强类型四态（loading/empty/error/normal）区分清晰且冻结。"""
    vm = AdvisorViewModel()
    infos = [
        MissionOverlayInfo(ui_state="loading", mission_summary="正在读取大厅任务"),
        MissionOverlayInfo(ui_state="empty"),
        MissionOverlayInfo(ui_state="error", mission_summary="内存读取失败", guard_alert="连续读盘失败熔断"),
        MissionOverlayInfo(
            ui_state="normal",
            mission_summary="每日任务 2/3",
            chest_farm_text="宝箱续打 1/5",
            deck_sync_hint="出战卡组：跳费龙",
        ),
    ]
    rendered_styles = {}
    for info in infos:
        st = vm.update_from_snapshot(None, None, mission_info=info)
        assert st.mission_ui_state == info.ui_state
        assert st.mission_info == info
        assert st.mission_summary == info.mission_summary
        assert st.guard_alert == info.guard_alert
        text, bg, fg = format_mission_overlay_line(st.mission_info)
        rendered_styles[info.ui_state] = (text, bg, fg)

    # loading 与 empty、error、normal 样式与文案均明确区分
    assert "⏳" in rendered_styles["loading"][0]
    assert "待同步" in rendered_styles["empty"][0]
    assert "❌" in rendered_styles["error"][0]
    assert "每日任务 2/3" in rendered_styles["normal"][0]
    assert rendered_styles["loading"][2] != rendered_styles["empty"][2]
    assert rendered_styles["error"][1] != rendered_styles["normal"][1]

    # guard_alert 与任务同步 error 态严格独立：熔断暂停不应伪装为任务同步失败
    from svwb_ai.web.server import WorkbenchState

    wb = WorkbenchState()
    wb.update_missions_runtime(
        missions=[{"mission_id": 1, "title": "在对战中胜利2次", "progress": 1, "require": 2, "status": 0}],
        guard_state={"paused": True, "pause_reason": "连续失败 6 局触发安全熔断"},
        error="",
    )
    info_guard = wb.overlay_mission_info_snapshot()
    assert info_guard.ui_state == "normal"
    assert "6 局" in info_guard.guard_alert

    st_legacy = vm.update_from_snapshot(None, None, mission_summary="每日任务 1/3", guard_alert="F12 急停")
    assert st_legacy.mission_ui_state == "normal"
    assert st_legacy.guard_alert == "F12 急停"
