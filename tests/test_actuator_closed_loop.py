"""Task 8 TDD 测试：16:9 黑边坐标解算、拟人贝塞尔鼠标、闭环校验执行器、F12 急停与控制台风控门禁。"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

from svwb_ai.actuator.coords import BoardCoordMapper
from svwb_ai.actuator.executor import ActuatorConfig, ActuatorController
from svwb_ai.actuator.human_mouse import (
    VK_F11,
    VK_F12,
    HumanMouseDriver,
    MockMouseBackend,
)
from svwb_ai.observer.ledger import LedgerSnapshot, MatchLedger
from svwb_ai.web.server import WorkbenchState, create_workbench_server


def _make_snap(
    *,
    turn: int = 3,
    phase: str = "main",
    pp: int = 3,
    mid_match_degraded: bool = False,
    in_popup_shadow_mode: bool = False,
    desync_need_cancel: bool = False,
    played: list[int] | None = None,
    hand: list[int] | None = None,
    ally_board: list[dict[str, Any]] | None = None,
    opp_board: list[dict[str, Any]] | None = None,
    timestamp_ms: int = 1000,
) -> LedgerSnapshot:
    return LedgerSnapshot(
        timestamp_ms=timestamp_ms,
        turn=turn,
        phase=phase,
        mid_match_degraded=mid_match_degraded,
        in_popup_shadow_mode=in_popup_shadow_mode,
        desync_need_cancel=desync_need_cancel,
        desync_reason="失步" if desync_need_cancel else None,
        live_spec_dict={
            "turn": turn,
            "first": 0,
            "phase": phase,
            "me": {
                "class_id": 4,
                "hp": 20,
                "max_hp": 20,
                "pp": pp,
                "max_pp": 3,
                "evo": 2,
                "super_evo": 2,
                "hand": hand if hand is not None else [10411101, 10411102, 10411103],
                "played": list(played or []),
                "board": ally_board if ally_board is not None else [{"kind": "unit", "card": 10411101}],
            },
            "opp": {
                "class_id": 2,
                "hp": 20,
                "max_hp": 20,
                "board": opp_board if opp_board is not None else [{"kind": "unit", "card": 10211101}],
            },
        },
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. 16:9 Letterbox & Dynamic Slot Coordinate Mapper
# ---------------------------------------------------------------------------


def test_coord_mapper_16_9_letterbox_and_dynamic_slots():
    m1080 = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    m2k_offset = BoardCoordMapper.from_client_rect(100, 50, 2560, 1440)
    m_ultrawide = BoardCoordMapper.from_client_rect(0, 0, 2560, 1080)
    m_tall = BoardCoordMapper.from_client_rect(20, 40, 1080, 1920)

    # 21:9 超宽黑边扣除验证：有效 16:9 区域应为 1920x1080，左右各留 320px 黑边
    assert m_ultrawide.active_w == pytest.approx(1920.0, abs=1.0)
    assert m_ultrawide.active_h == pytest.approx(1080.0, abs=1.0)
    assert m_ultrawide.origin_x == pytest.approx(320.0, abs=1.0)
    ux_left, _ = m_ultrawide.hand_slot(0, total_hand=9)
    ux_right, _ = m_ultrawide.hand_slot(8, total_hand=9)
    assert 320 < ux_left < ux_right < 2240

    # 竖屏上下黑边扣除验证：有效 16:9 高度应为 607.5，居中于 y=40+656.25
    assert m_tall.active_w == pytest.approx(1080.0, abs=1.0)
    assert m_tall.active_h == pytest.approx(607.5, abs=1.0)
    _, ty = m_tall.end_turn_button()
    assert 40 + 656 <= ty <= 40 + 656 + 608

    # 9 张手牌与 5 个随从槽位严格单调递增且落在有效客户区内
    hx = [m1080.hand_slot(i, total_hand=9)[0] for i in range(9)]
    assert hx == sorted(hx) and len(set(hx)) == 9
    assert all(0 < x < 1920 for x in hx)

    bx = [m2k_offset.ally_board_slot(i, total_units=5)[0] for i in range(5)]
    assert bx == sorted(bx) and len(set(bx)) == 5
    assert all(100 < x < 2660 for x in bx)

    ox = [m2k_offset.opp_board_slot(i, total_units=5)[0] for i in range(5)]
    assert ox == sorted(ox) and len(set(ox)) == 5
    assert all(100 < x < 2660 for x in ox)

    # 关键战斗交互坐标齐全且位于有效 16:9 战斗区内
    key_points = [
        m1080.fusion_button(),
        m1080.fusion_confirm_button(),
        m1080.fusion_cancel_button(),
        m1080.evolve_orb(),
        m1080.super_evolve_orb(),
        m1080.extra_pp_orb(),
        m1080.end_turn_button(),
        m1080.rematch_button(),
        m1080.opp_leader(),
        m1080.ally_leader(),
    ]
    assert len(set(key_points)) == len(key_points)
    for x, y in key_points:
        assert 0 < x < 1920
        assert 0 < y < 1080
    assert len(m1080.fusion_step_buttons()) == 3


# ---------------------------------------------------------------------------
# 2. Mid-match degraded mode hard locks out actuator (Review Focus #4)
# ---------------------------------------------------------------------------


def test_mid_match_degraded_locks_out_actuator():
    ledger = MatchLedger.for_test(mid_match_degraded=True)
    ctrl = ActuatorController.for_test()
    ok, msg = ctrl.enable(ledger)
    assert ok is False and "中途接入" in msg and ctrl.is_enabled is False

    # 生产默认实例未确认小号风险前必须拒绝开启
    prod_ctrl = ActuatorController()
    assert prod_ctrl.is_enabled is False
    clean_ledger = MatchLedger.for_test(mid_match_degraded=False)
    ok_no_ack, msg_no_ack = prod_ctrl.enable(clean_ledger)
    assert ok_no_ack is False and prod_ctrl.is_enabled is False
    assert "风险" in msg_no_ack or "小号" in msg_no_ack

    # 下一局 Mulligan 恢复完整记账且确认风险后可解锁
    ok_unlocked, _ = ctrl.enable(clean_ledger)
    assert ok_unlocked is True and ctrl.is_enabled is True


# ---------------------------------------------------------------------------
# 3. Popup 2.5s desync cancel, unknown_modal breaker, F12 <50ms halt, >80px yield
# ---------------------------------------------------------------------------


def test_actuator_popup_desync_cancel_and_f12_halt():
    # (a) 模拟执行融合/选目标动作后 2.5s 内 poll_snapshot_fn 状态未推进 -> 触发 right_click_cancel()
    fake_now = [0.0]

    def fake_clock() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        fake_now[0] += max(0.01, dt)

    backend_a = MockMouseBackend(start_pos=(960, 540))
    mouse_a = HumanMouseDriver(
        backend=backend_a,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
        duration_range_ms=(180, 220),
    )
    ctrl_a = ActuatorController.for_test(
        mouse=mouse_a,
        config=ActuatorConfig(
            enabled=False,
            risk_acknowledged=True,
            desync_timeout_sec=2.5,
            poll_interval_sec=0.25,
        ),
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )
    clean_ledger = MatchLedger.for_test(mid_match_degraded=False)
    ok, _ = ctrl_a.enable(clean_ledger)
    assert ok is True

    snap_before = _make_snap(turn=3, phase="main", pp=3)
    res_desync = ctrl_a.execute_single_action_closed_loop(
        79,  # 特殊模式/融合动作
        snap_before,
        lambda: snap_before,  # 2.5s 内始终不推进
    )
    assert res_desync.status == "desync_cancelled_replan"
    assert res_desync.right_clicked_cancel is True
    assert len(backend_a.right_clicks) == 1
    assert fake_now[0] >= 2.5

    # 正常状态推进则不应右键取消
    backend_ok = MockMouseBackend(start_pos=(960, 540))
    ctrl_ok = ActuatorController.for_test(
        mouse=HumanMouseDriver(backend=backend_ok, sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    )
    assert ctrl_ok.enable(clean_ledger)[0] is True
    snap_after = _make_snap(turn=3, phase="main", pp=1, played=[10411101], timestamp_ms=1200)
    res_ok = ctrl_ok.execute_single_action_closed_loop(1, snap_before, lambda: snap_after)
    assert res_ok.status == "success"
    assert len(backend_ok.right_clicks) == 0

    # (b) 模拟遇到非标准局外界面 (lifecycle == "unknown_modal") -> 立即安全熔断停机
    backend_b = MockMouseBackend(start_pos=(960, 540))
    ctrl_b = ActuatorController.for_test(
        mouse=HumanMouseDriver(backend=backend_b, sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    )
    assert ctrl_b.enable(clean_ledger)[0] is True
    modal_snap = _make_snap(turn=3, phase="unknown_modal")
    res_modal = ctrl_b.execute_single_action_closed_loop(
        1,
        snap_before,
        lambda: modal_snap,
    )
    assert res_modal.status == "circuit_breaker_tripped"
    assert ctrl_b.is_enabled is False

    # (c) 模拟触发 F12 急停信号 -> 50ms 内中断贝塞尔移动并退回只读参谋模式
    backend_c = MockMouseBackend(start_pos=(100, 100))
    mouse_c = HumanMouseDriver(
        backend=backend_c,
        duration_range_ms=(420, 480),
        steps=40,
    )
    ctrl_c = ActuatorController.for_test(mouse=mouse_c)
    assert ctrl_c.enable(clean_ledger)[0] is True

    pressed_at: list[float] = []

    def _trigger_f12_soon() -> None:
        time.sleep(0.012)
        pressed_at.append(time.perf_counter())
        backend_c.press_key(VK_F12)

    t = threading.Thread(target=_trigger_f12_soon, daemon=True)
    t.start()
    res_f12 = ctrl_c.execute_single_action_closed_loop(
        0,
        snap_before,
        lambda: snap_after,
    )
    t_done = time.perf_counter()
    t.join(timeout=1.0)
    assert len(pressed_at) == 1
    halt_latency_ms = (t_done - pressed_at[0]) * 1000.0
    assert res_f12.status == "emergency_stopped"
    assert ctrl_c.is_enabled is False
    assert halt_latency_ms < 50.0, f"F12 急停耗时 {halt_latency_ms:.1f}ms 超过 50ms 上限"
    assert len(backend_c.left_clicks) == 0

    # F11 暂停切换验证
    mouse_c.reset_emergency_stop()
    backend_c.release_key(VK_F12)
    backend_c.press_key(VK_F11)
    assert mouse_c.poll_hotkeys() == "paused"

    # (d) 模拟用户物理鼠标偏移 > 80px -> 礼让暂停且绝不点击
    backend_d = MockMouseBackend(start_pos=(200, 200))
    yield_slept: list[float] = []

    def _on_step(step_idx: int, pos: tuple[int, int]) -> None:
        if step_idx == 3:
            # 用户突然抢动物理鼠标 > 80px
            backend_d.cursor_pos = (pos[0] + 120, pos[1] + 5)

    backend_d.on_move_hook = _on_step
    mouse_d = HumanMouseDriver(
        backend=backend_d,
        user_override_threshold_px=80.0,
        user_yield_pause_sec=3.0,
        sleep_fn=lambda dt: yield_slept.append(dt),
        duration_range_ms=(200, 240),
        steps=15,
    )
    ctrl_d = ActuatorController.for_test(
        mouse=mouse_d,
        sleep_fn=lambda dt: yield_slept.append(dt),
    )
    assert ctrl_d.enable(clean_ledger)[0] is True
    res_yield = ctrl_d.execute_single_action_closed_loop(0, snap_before, lambda: snap_after)
    assert res_yield.status == "user_override_paused"
    assert len(backend_d.left_clicks) == 0
    assert any(dt >= 3.0 for dt in yield_slept)

    # (e) 局数与连败自动停机阈值验证
    ctrl_cap = ActuatorController.for_test(
        config=ActuatorConfig(risk_acknowledged=True, max_games=5, max_losses=2)
    )
    assert ctrl_cap.enable(clean_ledger)[0] is True
    ctrl_cap.record_match_result(won=False)
    assert ctrl_cap.is_enabled is True
    ctrl_cap.record_match_result(won=False)
    assert ctrl_cap.is_enabled is False


# ---------------------------------------------------------------------------
# 4. Web Workbench API: Risk Ack + Mid-Match Lock + Stop Caps
# ---------------------------------------------------------------------------


def test_web_actuator_api_requires_risk_ack_and_respects_mid_match_lock():
    degraded_ledger = MatchLedger.for_test(mid_match_degraded=True)
    wb_state = WorkbenchState(ledger=degraded_ledger)
    server = create_workbench_server("127.0.0.1", 0, state=wb_state)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. 默认关闭，且 GET /api/status 返回 actuator 默认状态
        code, st = _http_json(f"{base_url}/api/status")
        assert code == 200 and st["ok"] is True
        assert st["actuator"]["is_enabled"] is False
        assert st["actuator"]["risk_acknowledged"] is False

        # 2. 未勾选小号风险确认 -> 拒绝开启
        code, bad_ack = _http_json(
            f"{base_url}/api/actuator/config",
            method="POST",
            payload={"enabled": True, "risk_acknowledged": False},
        )
        assert code == 400
        assert bad_ack["ok"] is False
        assert wb_state.get_actuator_status()["is_enabled"] is False

        # 3. 勾选了风险确认，但处于中途接入降级态 -> 必须硬性拒绝并提示"中途接入"
        code, mid_locked = _http_json(
            f"{base_url}/api/actuator/config",
            method="POST",
            payload={"enabled": True, "risk_acknowledged": True},
        )
        assert code == 400
        assert mid_locked["ok"] is False
        assert "中途接入" in mid_locked["error"]
        assert wb_state.get_actuator_status()["is_enabled"] is False

        # 4. 恢复完整记账后，带风险确认与阈值配置可正常开启并保存，随后可手动关闭
        wb_state.attach_ledger(MatchLedger.for_test(mid_match_degraded=False))
        code, ok_res = _http_json(
            f"{base_url}/api/actuator/config",
            method="POST",
            payload={
                "enabled": True,
                "risk_acknowledged": True,
                "max_games": 12,
                "max_losses": 2,
                "skip_reward_overlay": True,
            },
        )
        assert code == 200
        assert ok_res["ok"] is True
        act = ok_res["actuator"]
        assert act["is_enabled"] is True
        assert act["risk_acknowledged"] is True
        assert act["max_games"] == 12
        assert act["max_losses"] == 2
        assert act["skip_reward_overlay"] is True

        code, off_res = _http_json(
            f"{base_url}/api/actuator/config",
            method="POST",
            payload={"enabled": False},
        )
        assert code == 200
        assert off_res["actuator"]["is_enabled"] is False
    finally:
        server.shutdown()
        server.server_close()
