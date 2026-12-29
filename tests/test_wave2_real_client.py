"""波次 2（Wave 2）三端零卡死实机自动化与安全后台升级全量单元测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

from svwb_ai.actuator.background_win32 import (
    BackgroundModeConfig,
    SafeBackgroundWindowController,
    build_watchdog_restore_script,
)
from svwb_ai.actuator.coords import KNOWN_COORD_OVERRIDE_KEYS, BoardCoordMapper
from svwb_ai.actuator.executor import ActuatorConfig, ActuatorController
from svwb_ai.actuator.human_mouse import HumanMouseDriver, MockMouseBackend
from svwb_ai.actuator.visual_calibrator import (
    compute_roi_mae,
    detect_breathing_light_peak,
    fan_blind_probe,
    find_green_gem_clusters,
    has_visual_advance,
    run_self_check,
)
from svwb_ai.brain.router import BrainDecision
from svwb_ai.missions.lobby_driver import ZeroOcrLobbyDriver, select_non_main_class_task_deck
from svwb_ai.missions.models import AutopilotDecision
from svwb_ai.observer.il2cpp_readonly import (
    DualClientReader,
    MockBufferMemoryBackend,
    RawBattleFrame,
    RawPlayerSnapshot,
)
from svwb_ai.observer.ledger import LedgerSnapshot, MatchLedger
from svwb_ai.observer.vm_guest import (
    GuestPhysicalMemory,
    MuMuVmGuestMemoryBackend,
    bonferroni_poisson_significant,
    discover_pml4_candidates,
    find_primary_guest_ram_segments,
    fnv1a_64,
    load_vm_guest_offsets,
)
from svwb_ai.run_advisor import build_ranked_candidates
from svwb_ai.utils.atomic_io import atomic_write_json
from svwb_ai.utils.win_guards import (
    SingleInstanceMutex,
    WinJobGuard,
    WindowRectFollower,
    check_elevation_preflight,
    translate_win32_error_cn,
)
from svwb_ai.web.studio_data import StudioDataStore
from svwb_ai.web.studio_jobs import StudioJobManager


def test_coords_verified_1080p_defaults_and_combat_overrides() -> None:
    """校验 Wave 2 全量战斗覆盖键与实测 1920x1080 精确默认坐标。"""
    for req_key in (
        "evolve_orb",
        "super_evolve_orb",
        "fusion_confirm_button",
        "end_turn_button",
        "opp_leader",
        "steam_right_panel_close",
        "ally_board_slot_0",
        "hand_slot_0",
        "reconnect_confirm_button",
    ):
        assert req_key in KNOWN_COORD_OVERRIDE_KEYS

    m = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080, client_profile="steam_intl")
    assert m.evolve_orb() == (839, 775)
    assert m.super_evolve_orb() == (1075, 775)
    assert m.fusion_confirm_button() == (1150, 838)
    assert m.end_turn_button() == (1743, 509)
    assert m.opp_leader() == (969, 96)
    assert m.lobby_missions_button() == (1822, 408)
    assert m.steam_right_panel_close() == (80, 520)

    # 校验 x(N, i) = 959 + trunc(227 * (2*i + 1 - N) / 2), y = 675
    assert m.ally_board_slot(0, total_units=1) == (959, 675)
    assert m.ally_board_slot(0, total_units=2) == (959 - 113, 675)
    assert m.ally_board_slot(1, total_units=2) == (959 + 113, 675)
    assert m.ally_board_slot(0, total_units=3) == (959 - 227, 675)
    assert m.ally_board_slot(2, total_units=3) == (959 + 227, 675)

    # 战斗键覆盖可生效
    ov = m.with_overrides({"end_turn_button": (0.90, 0.50), "evolve_orb": (0.40, 0.70)})
    assert ov.end_turn_button() == (1728, 540)
    assert ov.evolve_orb() == (768, 756)


def test_vm_guest_4level_pml4_translation_fnv1a_poisson_and_canary_tlb() -> None:
    """校验 MuMu 12 零驱动四级 x86_64 页表翻译（4KB + 2MB 大页）、FNV-1a/Poisson 显著性与 999ms TLB 金丝雀淘汰。"""
    assert fnv1a_64(b"shadowverse") != fnv1a_64(b"shadowverse2")
    sig, pval = bonferroni_poisson_significant(observed_k=6, expected_lambda=0.001, num_hypotheses=10)
    assert sig is True and pval < 0.01

    offsets = load_vm_guest_offsets(None)
    assert offsets["life_max"] == 99 and offsets["min_primary_hva_mb"] == 64

    # 仅保留 >=64MB 主 RAM 块
    segs = find_primary_guest_ram_segments([(0x100000, 8 * 1024 * 1024), (0x40000000, 128 * 1024 * 1024)])
    assert len(segs) == 1 and segs[0].hva_start == 0x40000000 and segs[0].gpa_start == 0

    # 在 Mock 宿主机内存构建真实 4 级页表：CR3=0x1000 -> PDPT=0x2000 -> PD=0x3000 -> PT=0x4000 -> Data=0x5000
    host = MockBufferMemoryBackend()
    hva_base = 0x1000_0000
    ram_size = 0x20_000  # 128 KB 模拟物理 RAM
    host.allocate_zero_region(hva_base, ram_size)

    cr3_gpa = 0x1000
    pdpt_gpa = 0x2000
    pd_gpa = 0x3000
    pt_gpa = 0x4000
    data_gpa_1 = 0x5000
    data_gpa_2 = 0x6000

    # PML4[0] -> PDPT (用户半区), PML4[256] -> PDPT (内核半区)
    host.write_ptr(hva_base + cr3_gpa + 0 * 8, pdpt_gpa | 0x3)
    host.write_ptr(hva_base + cr3_gpa + 256 * 8, pdpt_gpa | 0x3)
    # PDPT[0] -> PD
    host.write_ptr(hva_base + pdpt_gpa + 0 * 8, pd_gpa | 0x3)
    # PD[0] -> PT (4KB), PD[1] -> 2MB 大页 (PS=0x80) 映射至 GPA 0x0
    host.write_ptr(hva_base + pd_gpa + 0 * 8, pt_gpa | 0x3)
    host.write_ptr(hva_base + pd_gpa + 1 * 8, 0x0 | 0x83)
    # PT[5] -> data_gpa_1 (GVA = 0x5000)
    host.write_ptr(hva_base + pt_gpa + 5 * 8, data_gpa_1 | 0x3)
    host.write_bytes(hva_base + data_gpa_1 + 0x10, b"SVWB_MUMU_V2")
    host.write_bytes(hva_base + data_gpa_2 + 0x10, b"SVWB_NEWPAGE")

    # 额外放置 2 个相同内核指纹的 PML4 模拟多进程共享内核页表簇
    for extra_cr3 in (0x8000, 0x9000):
        host.write_ptr(hva_base + extra_cr3 + 0 * 8, pdpt_gpa | 0x3)
        host.write_ptr(hva_base + extra_cr3 + 256 * 8, pdpt_gpa | 0x3)

    from svwb_ai.observer.vm_guest import GuestRamSegment

    now_box = [1000.0]
    gram = GuestPhysicalMemory(
        host,
        [GuestRamSegment(gpa_start=0, hva_start=hva_base, size=ram_size)],
        cache_ttl_ms=50.0,
        clock_ms_fn=lambda: now_box[0],
    )
    cands = discover_pml4_candidates(gram, max_scan_bytes=ram_size)
    assert len(cands) == 3
    assert cands[0].cluster_size == 3 and cands[0].significant is True

    vm = MuMuVmGuestMemoryBackend(host, gram, cr3_gpa, tlb_ttl_ms=999.0, clock_ms_fn=lambda: now_box[0])
    assert vm.read_mem(0x5010, 12) == b"SVWB_MUMU_V2"
    assert vm.tlb_misses == 1
    # 500ms 内命中 TLB（且 50ms 块 TTL 自然过期后能看到同页内实时刷新数据）
    host.write_bytes(hva_base + data_gpa_1 + 0x10, b"SVWB_FRAME_2")
    now_box[0] = 1500.0
    assert vm.read_mem(0x5010, 12) == b"SVWB_FRAME_2"
    assert vm.tlb_hits == 1
    # 1000ms 后模拟 PTE 变更：绝不手动 clear_cache，靠 50ms TTL + 金丝雀 bypass_cache 自然淘汰并读到新页
    host.write_ptr(hva_base + pt_gpa + 5 * 8, data_gpa_2 | 0x3)
    now_box[0] = 2500.0
    assert vm.read_mem(0x5010, 12) == b"SVWB_NEWPAGE"
    assert vm.canary_evictions == 1

    # 2MB 大页翻译 (GVA = 0x200000 + 0x5010 -> GPA 0x5010) 且不同 4KB 偏移复用同一 2MB 大页 TLB 条目
    tr_2m = vm.translate_gva(0x200000 + 0x5010)
    assert tr_2m is not None and tr_2m[0] == 0x5010
    hits_before = vm.tlb_hits
    tr_2m_b = vm.translate_gva(0x200000 + 0x7020)
    assert tr_2m_b is not None and tr_2m_b[0] == 0x7020
    assert vm.tlb_hits == hits_before + 1

    # 多线程并发读取压测：8 线程同时触发缓存/TLB 读取与淘汰，严禁 KeyError 或数据损坏
    def _hammer(worker_idx: int) -> bool:
        for step in range(40):
            if step % 5 == 0:
                now_box[0] += 10.0
            res_a = vm.read_mem(0x5010, 12)
            res_b = gram.read_gpa(data_gpa_2 + 0x10, 12)
            if res_a != b"SVWB_NEWPAGE" or res_b != b"SVWB_NEWPAGE":
                return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(_hammer, range(8)))


def test_safe_background_mode_default_off_black_screen_rollback_and_watchdog() -> None:
    """校验安全后台模式默认关闭、黑屏 3 帧自动回退并完整恢复原始 GWL_EXSTYLE 与 Alpha=255。"""

    class _FakeWinApi:
        def __init__(self) -> None:
            self.exstyle = 0x00040000
            self.alpha = 255
            self.messages: list[tuple[int, int, int]] = []
            self.next_frames: list[np.ndarray] = []

        def get_exstyle(self, hwnd: int) -> int:
            return self.exstyle

        def set_exstyle(self, hwnd: int, exstyle: int) -> bool:
            self.exstyle = exstyle
            return True

        def set_layered_alpha(self, hwnd: int, alpha: int) -> bool:
            self.alpha = alpha
            return True

        def post_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
            self.messages.append((msg, wparam, lparam))
            return True

        def capture_window_rgb(self, hwnd: int) -> np.ndarray | None:
            return self.next_frames.pop(0) if self.next_frames else np.zeros((32, 32, 3), dtype=np.uint8)

    api = _FakeWinApi()
    # 1. 默认配置严禁启用
    ctrl_off = SafeBackgroundWindowController(hwnd=12345, api=api)
    ok_off, _ = ctrl_off.enable()
    assert ok_off is False and ctrl_off.is_active is False

    # 2. 显式开启后可投递 PostMessage，连续 3 帧黑屏自动回滚并还原样式与透明度
    ctrl = SafeBackgroundWindowController(
        hwnd=12345,
        config=BackgroundModeConfig(enabled=True, max_consecutive_black_frames=3, spawn_parent_watchdog=False),
        api=api,
    )
    ok_on, _ = ctrl.enable()
    assert ok_on is True and ctrl.is_active is True and api.alpha == 0
    assert ctrl.post_click(500, 300) is True and len(api.messages) == 3

    api.next_frames = [
        np.full((16, 16, 3), 120, dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
    ]
    fr, rb = ctrl.capture_frame_with_guard()
    assert fr is not None and rb is False
    for _ in range(2):
        _, rb = ctrl.capture_frame_with_guard()
        assert rb is False
    _, rb3 = ctrl.capture_frame_with_guard()
    assert rb3 is True and ctrl.is_active is False and api.alpha == 255 and api.exstyle == 0x00040000

    # 高位 64-bit HWND 看门狗脚本声明了完整 Win64 签名、零轮询 WaitForSingleObject 与 SWP_FRAMECHANGED
    script = build_watchdog_restore_script(9999, 0x80010452, 0x00040000)
    assert "wt.HWND" in script
    assert "WaitForSingleObject" in script
    assert "SetWindowPos" in script
    assert "SetLayeredWindowAttributes(hwin, 0, wt.BYTE(255), wt.DWORD(2))" in script
    assert "2147550290" in script  # 0x80010452 无符号保留

    # F12 急停与手动关闭必须立即恢复后台透明窗口，且后台激活时点击走客户区相对坐标
    ctrl_bg2 = SafeBackgroundWindowController(
        hwnd=0x80010452,
        config=BackgroundModeConfig(enabled=True, max_consecutive_black_frames=3, spawn_parent_watchdog=False),
        api=api,
    )
    ok_bg2, _ = ctrl_bg2.enable()
    assert ok_bg2 is True and api.alpha == 0
    exec_bg = ActuatorController.for_test(
        coords=BoardCoordMapper.from_client_rect(100, 50, 1920, 1080),
    )
    exec_bg.background_controller = ctrl_bg2
    api.messages.clear()
    mv_bg = exec_bg._dispatch_click((500, 350))
    assert mv_bg.completed is True and len(api.messages) == 3
    # lParam = (cy << 16) | cx where cx=500-100=400, cy=350-50=300
    expected_lparam = ((300 & 0xFFFF) << 16) | (400 & 0xFFFF)
    assert api.messages[0][2] == expected_lparam
    # 后台拖拽与后台右键取消均走客户区相对坐标，绝不抛 TypeError 或抢占用户物理鼠标
    api.messages.clear()
    mv_drag = exec_bg._dispatch_drag((500, 950), (960, 540))
    assert mv_drag.completed is True and len(api.messages) >= 3
    assert api.messages[0][2] == (((900 & 0xFFFF) << 16) | (400 & 0xFFFF))
    assert api.messages[-1][2] == (((490 & 0xFFFF) << 16) | (860 & 0xFFFF))
    api.messages.clear()
    mv_rc = exec_bg.dispatch_right_click_cancel()
    assert mv_rc.completed is True and len(api.messages) == 3 and api.messages[1][0] == 0x0204
    exec_bg.on_emergency_stop()
    assert ctrl_bg2.is_active is False and api.alpha == 255 and api.exstyle == 0x00040000


def test_executor_five_primitives_blacklist_evolve_credit_and_end_turn_retry() -> None:
    """校验执行器 5 大闭环原语：融合 800ms 确认、Steam 关浮层、进化 4.5s 对账、回合结束 3 次重试、同回合 2 次失败拉黑切备选。"""
    now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    cfg = ActuatorConfig(
        enabled=False,
        risk_acknowledged=True,
        desync_timeout_sec=0.3,
        evolve_credit_timeout_sec=0.9,
        fusion_confirm_delay_sec=0.8,
        end_turn_max_retries=3,
        action_blacklist_threshold=2,
        poll_interval_sec=0.1,
        client_profile="steam_intl",
    )
    mock_mouse_backend = MockMouseBackend(start_pos=(960, 540))
    drv = HumanMouseDriver(backend=mock_mouse_backend, duration_range_ms=(5, 10), steps=3, clock_fn=_clock, sleep_fn=_sleep)
    ctrl = ActuatorController(coords=BoardCoordMapper.from_client_rect(0, 0, 1920, 1080, client_profile="steam_intl"), mouse=drv, config=cfg, clock_fn=_clock, sleep_fn=_sleep)
    ctrl.enable(MatchLedger.for_test(mid_match_degraded=False))

    base_spec = {
        "turn": 4,
        "me": {"hp": 20, "evo": 2, "super_evo": 2, "evolved_this_turn": False, "hand": [10001110, 10001120], "board": [{"kind": "unit"}]},
        "opp": {"hp": 20, "board": []},
    }
    def _mk_snap(turn: int, phase: str, spec: dict[str, Any], *, is_animating: bool = False) -> LedgerSnapshot:
        return LedgerSnapshot(
            timestamp_ms=1000,
            turn=turn,
            phase=phase,
            mid_match_degraded=False,
            in_popup_shadow_mode=False,
            desync_need_cancel=False,
            desync_reason=None,
            live_spec_dict=spec,
            is_animating=is_animating,
        )

    snap_before = _mk_snap(4, "main", base_spec)

    # 1. 进化 4.5s pending_credit 对账（动画中 is_animating=True 但 EP 已从 2 降至 1 -> 视为推进成功）
    evo_after_spec = {
        "turn": 4,
        "me": {"hp": 20, "evo": 1, "super_evo": 2, "evolved_this_turn": True, "hand": [10001110, 10001120], "board": [{"kind": "unit"}]},
        "opp": {"hp": 20, "board": []},
    }
    evo_polls = [
        _mk_snap(4, "main", base_spec, is_animating=True),
        _mk_snap(4, "main", evo_after_spec, is_animating=True),
    ]
    res_evo = ctrl.execute_single_action_closed_loop(40, snap_before, lambda: evo_polls.pop(0) if evo_polls else _mk_snap(4, "main", evo_after_spec))
    assert res_evo.status == "success"

    # 2. 融合 800ms 确认等待
    sleeps.clear()
    mv_fuse = ctrl._perform_ui_action(79, snap_before, action_desc={"kind": "fusion", "material_slot": 1})
    assert mv_fuse.completed is True
    assert any(abs(s - 0.8) < 1e-6 for s in sleeps)

    # 3. 回合结束 3 次重试：前两次不推进，第 3 次推进进入 opponent
    et_calls = [0]

    def _poll_et():
        et_calls[0] += 1
        if et_calls[0] >= 8:
            return _mk_snap(4, "opponent", base_spec)
        return snap_before

    res_et = ctrl.execute_single_action_closed_loop(0, snap_before, _poll_et)
    assert res_et.status == "success"

    # 4. 同回合 2 次失败拉黑并切 Top-K 备选；下回合自动清空
    assert ctrl.record_turn_action_failure(4, 1) == 1
    assert ctrl.is_action_blacklisted(4, 1) is False
    assert ctrl.record_turn_action_failure(4, 1) == 2
    assert ctrl.is_action_blacklisted(4, 1) is True
    assert ctrl.select_non_blacklisted_action(4, [1, 2, 0]) == 2
    assert ctrl.select_non_blacklisted_action(5, [1, 2, 0]) == 1

    # 5. 真实 BrainDecision(action_q=...) 构建有序候选 + main 阶段末尾追加 END_TURN(0) 兜底
    bd = BrainDecision(
        recommended_action=1,
        win_prob=0.62,
        is_lethal=False,
        steps_cn=[],
        routed_model="test_model",
        opp_top_archetypes=[],
        opp_warnings_cn=[],
        elapsed_ms=12.0,
        action_q={1: 0.72, 2: 0.65, 3: 0.50},
    )
    ranked = build_ranked_candidates(bd, "main")
    assert ranked == [1, 2, 3, 0]
    ctrl.record_turn_action_failure(5, 1)
    ctrl.record_turn_action_failure(5, 1)
    assert ctrl.select_non_blacklisted_action(5, ranked) == 2
    ctrl.record_turn_action_failure(5, 2)
    ctrl.record_turn_action_failure(5, 2)
    ctrl.record_turn_action_failure(5, 3)
    ctrl.record_turn_action_failure(5, 3)
    assert ctrl.select_non_blacklisted_action(5, ranked) == 0

    # 6. Steam 出牌进入 popup_shadow_mode（入场曲选目标）时严禁点击关闭浮层，避免误点目标
    popup_snap = LedgerSnapshot(
        timestamp_ms=1100,
        turn=4,
        phase="main",
        mid_match_degraded=False,
        in_popup_shadow_mode=True,
        desync_need_cancel=False,
        desync_reason=None,
        live_spec_dict=base_spec,
        is_animating=False,
    )
    close_calls = [0]
    orig_close_panel = ctrl.close_steam_right_panel

    def _spy_close_panel():
        close_calls[0] += 1
        return orig_close_panel()

    ctrl.close_steam_right_panel = _spy_close_panel  # type: ignore[method-assign]
    res_popup = ctrl.execute_single_action_closed_loop(1, snap_before, lambda: popup_snap)
    assert res_popup.status == "success" and close_calls[0] == 0

    # 7. 进化对账后若仍在动画中，下一次出招先等待进化动画落定再发送键鼠，避免撞上锁输入期
    assert ctrl._pending_evolve_credit is None
    evo_polls_2 = [
        _mk_snap(4, "main", evo_after_spec, is_animating=True),
    ]
    res_evo2 = ctrl.execute_single_action_closed_loop(40, snap_before, lambda: evo_polls_2.pop(0) if evo_polls_2 else _mk_snap(4, "main", evo_after_spec, is_animating=True))
    assert res_evo2.status == "success" and ctrl._pending_evolve_credit is not None
    settled_spec = {
        "turn": 4,
        "me": {"hp": 20, "evo": 1, "super_evo": 2, "evolved_this_turn": True, "hand": [10001110], "board": [{"kind": "unit", "evolved": True}]},
        "opp": {"hp": 18, "board": []},
    }
    wait_polls = [
        _mk_snap(4, "main", evo_after_spec, is_animating=True),
        _mk_snap(4, "main", settled_spec, is_animating=False),
        _mk_snap(4, "main", settled_spec, is_animating=False),
    ]
    res_after_evo = ctrl.execute_single_action_closed_loop(
        10,
        _mk_snap(4, "main", evo_after_spec, is_animating=True),
        lambda: wait_polls.pop(0) if wait_polls else _mk_snap(4, "main", settled_spec, is_animating=False),
    )
    assert res_after_evo.status == "success" and ctrl._pending_evolve_credit is None


def test_lobby_bounded_loop_double_confirm_reconnect_daily_and_anti_pollution() -> None:
    """校验大厅有界自循环、And 双确认、右半区重连与非主职业防污染任务卡组选择。"""
    state_box: dict[str, Any] = {"screen": "disconnected", "disconnected": True, "free_pack_claimed": False}

    class _FakeDriverMouse(HumanMouseDriver):
        def click(self, target_xy: tuple[int, int]):
            if state_box["screen"] == "disconnected":
                state_box["screen"] = "lobby"
                state_box["disconnected"] = False
            elif state_box["screen"] == "lobby":
                state_box["free_pack_claimed"] = True
                state_box["screen"] = "pack_done"
            return super().click(target_xy)

    drv = _FakeDriverMouse(backend=MockMouseBackend(), duration_range_ms=(5, 10), steps=2, sleep_fn=lambda _: None)
    lobby = ZeroOcrLobbyDriver(
        BoardCoordMapper.from_client_rect(0, 0, 1920, 1080),
        drv,
        state_reader=lambda: dict(state_box),
        poll_interval_sec=0.01,
        verify_timeout_sec=0.2,
        sleep_fn=lambda _: None,
    )

    # 有界自循环：先自动右半区重连 -> 领每日免费卡包 -> stop_done
    def _step(st: dict[str, Any]) -> AutopilotDecision:
        if not st.get("free_pack_claimed"):
            return AutopilotDecision(action="daily_free_pack", reason_cn="领取每日免费卡包")
        return AutopilotDecision(action="stop_done", reason_cn="完成")

    loop_res = lobby.run_bounded_self_loop(_step, max_steps=6)
    assert loop_res["final_status"] == "stop_done"
    assert loop_res["steps_executed"] == 2

    # And 双确认安全阀：仅当两条件同为 True 才通过
    state_box["screen"] = "lobby"
    res_fail = lobby.click_with_and_double_confirm(
        lobby.coords.daily_free_pack_button(),
        lambda b, a: a["screen"] != b["screen"],
        lambda b, a: False,
        step_name_cn="测试双确认拒绝",
    )
    assert res_fail.ok is False and res_fail.status == "state_not_advanced"

    # 已领日常福利、已处于 matching 态与重连遇维护弹窗的严格安全边界
    state_box["free_pack_claimed"] = True
    state_box["screen"] = "lobby"
    res_noop_pack = lobby.claim_daily_free_pack()
    assert res_noop_pack.ok is True and res_noop_pack.status == "noop"

    state_box["screen"] = "matching"
    res_noop_queue = lobby.queue_unlimited_ranked()
    assert res_noop_queue.ok is True and res_noop_queue.status == "noop"

    maint_states = [
        {"screen": "disconnected", "disconnected": True},
        {"screen": "maintenance", "disconnected": False},
    ]
    lobby_maint = ZeroOcrLobbyDriver(
        BoardCoordMapper.from_client_rect(0, 0, 1920, 1080),
        HumanMouseDriver(backend=MockMouseBackend(), duration_range_ms=(5, 10), steps=2, sleep_fn=lambda _: None),
        state_reader=lambda: maint_states.pop(0) if len(maint_states) > 1 else maint_states[0],
        poll_interval_sec=0.01,
        verify_timeout_sec=0.2,
        sleep_fn=lambda _: None,
    )
    res_maint = lobby_maint.attempt_right_half_reconnect(max_attempts=1)
    assert res_maint.ok is False and res_maint.status == "unknown_popup"

    # 非主职业防污染卡组选择
    decks = [
        {"id": "main_witch", "class_id": 3, "is_main_ranked": True},
        {"id": "task_dragon", "class_id": 4, "is_main_ranked": False},
    ]
    picked = select_non_main_class_task_deck(decks, required_class_id=None, main_class_ids={3})
    assert picked is not None and picked["id"] == "task_dragon"


def test_reader_ui_screen_stall_rescan_visual_calibrator_atomic_io_and_win_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """校验真实 UI Screen 状态机、25s 停滞/牌库突跳重扫、微秒视觉自检、5次重试原子落盘与 Win32 守护工具。"""
    # 1. DualClientReader UI Screen 检测 + 25s 停滞与 deck_count 突跳重扫
    reader = DualClientReader(backend=MockBufferMemoryBackend())
    assert reader.detect_ui_screen(in_battle=True) == "battle"
    assert reader.detect_ui_screen(ui_view_names=["DailyMissionElementView"]) == "missions"
    assert reader.detect_ui_screen(ui_view_names=["DeckSelectView"]) == "deck_select"
    assert reader.detect_ui_screen(ui_view_names=["BattleModeSelectView"]) == "mode_select"
    assert reader.detect_ui_screen(ui_view_names=["NetworkErrorDialog"]) == "disconnected"
    assert reader.detect_ui_screen(ui_view_names=["MaintenanceDialog"]) == "unknown_popup"
    assert reader.detect_ui_screen(chest_state={"campaign_active": True, "reward_count": 1}) == "chest_popup"

    # 不传 ui_view_names 时基于真实存活且激活的 UI View 对象探测屏幕（自动忽略已销毁 m_CachedPtr=0 或隐藏实例）
    class _FakeDynUi:
        def __init__(self, hits_map: dict[str, list[int]], active_flags: dict[int, tuple[int, bytes]]) -> None:
            self._hits = hits_map
            self._flags = active_flags

        def find_objects(self, names: Any, **kwargs: Any) -> dict[str, list[int]]:
            return {n: list(self._hits.get(n, [])) for n in names}

        def class_of(self, addr: int) -> tuple[int, str]:
            return (0x1000, "MockView")

        def fields(self, k: int) -> dict[str, int]:
            return {"m_cachedptr": 0x10, "_isopen": 0x18}

        def _ptr(self, addr: int) -> int:
            return self._flags.get(addr - 0x10, (0, b"\x00"))[0]

        def _read(self, addr: int, n: int) -> bytes | None:
            return self._flags.get(addr - 0x18, (0, b"\x00"))[1]

    fake_dyn_inactive = _FakeDynUi(
        {"DeckSelectView": [0x2000], "DailyMissionElementView": [0x3000]},
        {0x2000: (0, b"\x01"), 0x3000: (0x9999, b"\x00")},
    )
    assert reader.detect_ui_screen(dynamic_reader=fake_dyn_inactive) == "lobby"
    fake_dyn_active = _FakeDynUi(
        {"DeckSelectView": [0x2000], "DailyMissionElementView": [0x3000]},
        {0x2000: (0, b"\x01"), 0x3000: (0x9999, b"\x01")},
    )
    assert reader.detect_ui_screen(dynamic_reader=fake_dyn_active) == "missions"

    # _parallel_scan_needle：非对齐伪命中紧邻 8 字节对齐真实指针时绝不漏检，且跨块重叠不重复返回
    scan_mem = MockBufferMemoryBackend()
    scan_base = 0x1000_0000
    scan_mem.allocate_zero_region(scan_base, 64)
    needle8 = b"\xAA\xAA\xAA\xAA\xAA\xAA\xAA\xAA"
    scan_mem.write_bytes(scan_base + 4, b"\xAA" * 12)  # pos=4 非对齐伪命中，pos=8 为真实 8 字节对齐命中
    scan_reader = DualClientReader(backend=scan_mem)
    found_hits = scan_reader._parallel_scan_needle(
        [(scan_base, 64), (scan_base, 64)],
        [needle8],
        deadline=1e18,
        max_bytes=1024,
        align=8,
        max_hits=8,
    )
    assert found_hits == [scan_base + 8]

    fr1 = RawBattleFrame("cn_mumu", 1000, 3, 0, "main", True, False, RawPlayerSnapshot(deck_count=20), RawPlayerSnapshot())
    assert reader.note_frame_progress(fr1, now=10.0) is False
    assert reader.should_force_rescan(now=30.0)[0] is False
    forced, reason = reader.should_force_rescan(now=36.0)
    assert forced is True and reason == "stall_timeout_25s"

    fr_jump = RawBattleFrame("cn_mumu", 2000, 1, 0, "main", True, False, RawPlayerSnapshot(deck_count=36), RawPlayerSnapshot())
    assert reader.note_frame_progress(fr_jump, now=37.0) is True
    forced2, reason2 = reader.should_force_rescan(now=37.1)
    assert forced2 is True and reason2 == "deck_count_jump"

    # 2. 微秒级视觉校准器 `--self-check` 全绿
    vis = run_self_check()
    assert vis["passed"] is True
    assert vis["elapsed_ms"] < 2000.0

    # 3. atomic_io 5 次 PermissionError 重试退避
    import os as _os

    real_replace = _os.replace
    calls = [0]

    def _flaky_replace(src: Any, dst: Any) -> None:
        calls[0] += 1
        if calls[0] <= 2:
            raise PermissionError("simulated AV lock")
        real_replace(src, dst)

    monkeypatch.setattr("svwb_ai.utils.atomic_io.os.replace", _flaky_replace)
    monkeypatch.setattr("svwb_ai.utils.atomic_io.time.sleep", lambda _: None)
    out_json = tmp_path / "retry.json"
    atomic_write_json(out_json, {"ok": True})
    assert calls[0] == 3 and out_json.is_file()

    # 4. Win32 守护工具：错误翻译、提权预检、JobObject、单实例互斥锁、窗口矩形跟随
    assert "管理员" in translate_win32_error_cn(5)
    assert "NTSTATUS" in translate_win32_error_cn(0xC0000123)
    elev = check_elevation_preflight()
    assert "is_elevated" in elev and "message_cn" in elev

    with WinJobGuard() as jg:
        assert isinstance(jg.active, bool)

    m1 = SingleInstanceMutex(tmp_path, tag="unit_test_mutex")
    m2 = SingleInstanceMutex(tmp_path, tag="unit_test_mutex")
    assert m1.acquire() is True
    assert m2.acquire() is False and m2.already_running is True
    m1.release()
    assert m2.acquire() is True
    m2.release()

    rects = [(0, 0, 1920, 1080), (0, 0, 1920, 1080), (100, 50, 1280, 720)]
    seen_rects: list[tuple[int, int, int, int]] = []
    follower = WindowRectFollower(lambda: rects.pop(0) if rects else None, seen_rects.append)
    assert follower.poll_once() is True
    assert follower.poll_once() is False
    assert follower.poll_once() is True
    assert seen_rects == [(0, 0, 1920, 1080), (100, 50, 1280, 720)]

    # 5. StudioJobManager.shutdown() 必须关闭并清空 WinJobGuard
    jm = StudioJobManager(data_store=StudioDataStore(repo_root=tmp_path), persist_history=False)
    assert jm._job_guard is not None
    jm.shutdown()
    assert jm._job_guard is None
