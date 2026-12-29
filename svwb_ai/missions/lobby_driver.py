"""零 OCR 状态核验大厅驱动：所有点击前后强制校验内存状态，遇未推进/未知弹窗/F12 立即安全中止。"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

from svwb_ai.actuator.coords import BoardCoordMapper
from svwb_ai.actuator.human_mouse import HumanMouseDriver
from svwb_ai.missions.models import AutopilotDecision
from svwb_ai.missions.scheduler import MissionScheduler, _get_field

_UNSAFE_POPUP_SCREENS = frozenset(
    {
        "unknown_modal",
        "unknown_popup",
        "error_modal",
        "maintenance",
        "ban_notice",
        "unexpected_dialog",
    }
)

_DISCONNECT_SCREENS = frozenset(
    {
        "disconnected",
        "disconnect",
        "reconnect",
        "reconnecting",
        "network_error",
    }
)


@dataclass(frozen=True, slots=True)
class LobbyActionResult:
    """单步大厅点击与状态核验结果。"""

    ok: bool
    status: str  # "ok" | "emergency_stopped" | "state_not_advanced" | "unknown_popup" | "disconnected" | "read_failure" | "mouse_aborted" | "noop"
    message_cn: str
    state_before: Any = None
    state_after: Any = None
    elapsed_ms: float = 0.0


def _screen_name(state: Any) -> str:
    val = _get_field(state, "screen", "lifecycle", "phase", default="")
    return str(val or "").strip().lower()


def _queue_mode_name(state: Any) -> str:
    val = _get_field(state, "queue_mode", "format", "battle_format", default="")
    return str(val or "").strip().lower()


def _extract_missions(state: Any) -> list[Any]:
    missions = _get_field(state, "missions", default=None)
    if isinstance(missions, list):
        return missions
    return []


def _mission_sig(state: Any, slot_index: int) -> tuple[Any, Any, Any, int]:
    missions = _extract_missions(state)
    reroll_count = int(_get_field(state, "reroll_count", default=0) or 0)
    if 0 <= slot_index < len(missions):
        m = missions[slot_index]
        mid = _get_field(m, "mission_id", "MissionId", "id", default=None)
        can_r = _get_field(m, "can_reroll", "rerollable", default=None)
        st = _get_field(m, "status", "MissionStatus", default=None)
        return (mid, can_r, st, reroll_count)
    return (None, None, None, reroll_count)


def _claimable_count(state: Any) -> int:
    cnt = 0
    for m in _extract_missions(state):
        st = _get_field(m, "status", "MissionStatus", default=0)
        cb = _get_field(m, "claimable", default=None)
        if cb is True or str(st).strip().lower() in ("claimable", "ready") or st == 2:
            cnt += 1
    return cnt


def _cleared_count(state: Any) -> int:
    cnt = 0
    for m in _extract_missions(state):
        st = _get_field(m, "status", "MissionStatus", default=0)
        cl = _get_field(m, "cleared", "clear", default=None)
        if cl is True or str(st).strip().lower() in ("cleared", "claimed", "received") or st in (3, 4):
            cnt += 1
    return cnt


class ZeroOcrLobbyDriver:
    """基于 16:9 归一化坐标与内存读盘前后核验的零盲点大厅驱动。"""

    def __init__(
        self,
        coords: BoardCoordMapper,
        mouse: HumanMouseDriver,
        *,
        emergency_stop: Callable[[], bool] | Any | None = None,
        state_reader: Callable[[], Any] | None = None,
        poll_interval_sec: float = 0.04,
        verify_timeout_sec: float = 2.0,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.coords = coords
        self.mouse = mouse
        self.emergency_stop = emergency_stop
        self.state_reader = state_reader
        self.poll_interval_sec = max(0.005, float(poll_interval_sec))
        self.verify_timeout_sec = max(0.05, float(verify_timeout_sec))
        self._clock = clock_fn or time.perf_counter
        self._sleep = sleep_fn or time.sleep

    def is_emergency_stopped(self) -> bool:
        if self.mouse.is_emergency_stopped():
            return True
        if self.emergency_stop is not None:
            if callable(self.emergency_stop):
                return bool(self.emergency_stop())
            if hasattr(self.emergency_stop, "is_set"):
                return bool(self.emergency_stop.is_set())
        return False

    def _read_state(self) -> tuple[Any, str | None]:
        if self.state_reader is None:
            return None, "未提供 state_reader，禁止盲点操作"
        try:
            st = self.state_reader()
        except Exception as exc:  # noqa: BLE001
            return None, f"读取内存状态异常: {exc}"
        if st is None:
            return None, "内存状态读取返回 None"
        read_ok = _get_field(st, "read_ok", default=True)
        if read_ok is False:
            err = _get_field(st, "error", "reason", default="read_ok=False")
            return None, f"内存读取标记失败: {err}"
        return st, None

    @staticmethod
    def _detect_unsafe(state: Any) -> tuple[str, str] | None:
        scr = _screen_name(state)
        if bool(_get_field(state, "disconnected", default=False)) or scr in _DISCONNECT_SCREENS:
            return ("disconnected", f"检测到断线或重连状态（{scr or 'disconnected'}）")
        if bool(_get_field(state, "unknown_popup", default=False)) or scr in _UNSAFE_POPUP_SCREENS:
            return ("unknown_popup", f"检测到未知弹窗或非预期界面（{scr or 'unknown_popup'}）")
        return None

    def _abort_unsafe(
        self,
        kind: str,
        reason: str,
        *,
        state_before: Any = None,
        state_after: Any = None,
        scheduler: MissionScheduler | None = None,
        t0: float,
    ) -> LobbyActionResult:
        if scheduler is not None:
            if kind == "disconnected":
                scheduler.record_disconnect(reason)
            else:
                scheduler.record_unknown_popup(reason)
        return LobbyActionResult(
            ok=False,
            status=kind,
            message_cn=f"{reason}，已立即安全中止操作（零盲点）",
            state_before=state_before,
            state_after=state_after,
            elapsed_ms=(self._clock() - t0) * 1000.0,
        )

    def _click_and_verify(
        self,
        target: tuple[int, int],
        verify_fn: Callable[[Any, Any], bool],
        *,
        step_name_cn: str,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        t0 = self._clock()
        if self.is_emergency_stopped():
            if scheduler is not None:
                scheduler.record_emergency_stop()
            return LobbyActionResult(
                ok=False,
                status="emergency_stopped",
                message_cn=f"{step_name_cn}前检测到 F12 急停，已立即中止",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        state_before, read_err = self._read_state()
        if state_before is None:
            if scheduler is not None:
                scheduler.record_read_failure(read_err or "读盘失败")
            return LobbyActionResult(
                ok=False,
                status="read_failure",
                message_cn=f"{step_name_cn}前读盘失败（{read_err}），已安全中止",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        unsafe_before = self._detect_unsafe(state_before)
        if unsafe_before is not None:
            return self._abort_unsafe(
                unsafe_before[0],
                unsafe_before[1],
                state_before=state_before,
                scheduler=scheduler,
                t0=t0,
            )

        mv = self.mouse.click(target)
        if not mv.completed:
            if mv.reason == "emergency_stop":
                if scheduler is not None:
                    scheduler.record_emergency_stop()
                return LobbyActionResult(
                    ok=False,
                    status="emergency_stopped",
                    message_cn=f"{step_name_cn}移动期间触发 F12 急停，已中断点击",
                    state_before=state_before,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )
            return LobbyActionResult(
                ok=False,
                status="mouse_aborted",
                message_cn=f"{step_name_cn}因鼠标让位/暂停中断（{mv.reason}）",
                state_before=state_before,
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        deadline = self._clock() + self.verify_timeout_sec
        last_after: Any = None
        saw_valid_after = False
        last_err: str | None = None

        while True:
            if self.is_emergency_stopped():
                if scheduler is not None:
                    scheduler.record_emergency_stop()
                return LobbyActionResult(
                    ok=False,
                    status="emergency_stopped",
                    message_cn=f"{step_name_cn}核验期间触发 F12 急停，已立即中止",
                    state_before=state_before,
                    state_after=last_after,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )

            state_after, err_after = self._read_state()
            if state_after is None:
                last_err = err_after
            else:
                saw_valid_after = True
                last_after = state_after
                unsafe_after = self._detect_unsafe(state_after)
                if unsafe_after is not None:
                    return self._abort_unsafe(
                        unsafe_after[0],
                        unsafe_after[1],
                        state_before=state_before,
                        state_after=state_after,
                        scheduler=scheduler,
                        t0=t0,
                    )
                if verify_fn(state_before, state_after):
                    return LobbyActionResult(
                        ok=True,
                        status="ok",
                        message_cn=f"{step_name_cn}成功且内存状态已核验推进",
                        state_before=state_before,
                        state_after=state_after,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                    )

            if self._clock() >= deadline:
                if not saw_valid_after:
                    if scheduler is not None:
                        scheduler.record_read_failure(last_err or "点击后读盘失败")
                    return LobbyActionResult(
                        ok=False,
                        status="read_failure",
                        message_cn=f"{step_name_cn}后无法回读内存状态（{last_err}），已安全中止",
                        state_before=state_before,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                    )
                return LobbyActionResult(
                    ok=False,
                    status="state_not_advanced",
                    message_cn=f"{step_name_cn}后内存状态在 {self.verify_timeout_sec:.1f}s 内未推进，已中止操作",
                    state_before=state_before,
                    state_after=last_after,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )

            self._sleep(self.poll_interval_sec)

    # ------------------------------------------------------------------
    # High-level verified lobby operations
    # ------------------------------------------------------------------

    def open_missions(self, *, scheduler: MissionScheduler | None = None) -> LobbyActionResult:
        """点击打开每日任务面板并核验进入 missions 状态。"""
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"打开任务前读盘失败（{err}）")
        if _screen_name(st) == "missions":
            return LobbyActionResult(True, "noop", "当前已处于任务面板", state_before=st, state_after=st)

        return self._click_and_verify(
            self.coords.lobby_missions_button(),
            lambda before, after: (
                _screen_name(after) == "missions"
                or bool(_get_field(after, "missions_opened", default=False))
            ),
            step_name_cn="打开每日任务面板",
            scheduler=scheduler,
        )

    def reroll_mission(
        self,
        slot_index: int,
        *,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """点击指定槽位换任务按钮，并在需要二次确认时点击确定，核验槽位状态变化。"""
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"换任务前读盘失败（{err}）")

        if _screen_name(st) in ("lobby", "home"):
            opened = self.open_missions(scheduler=scheduler)
            if not opened.ok:
                return opened
            st = opened.state_after or st

        mission_count = len(_extract_missions(st))
        total_slots = max(mission_count, slot_index + 1) if mission_count > 0 else max(3, slot_index + 1)

        def _reroll_changed(before: Any, after: Any) -> bool:
            if _screen_name(after) == "reroll_confirm":
                return True
            sig_b = _mission_sig(before, slot_index)
            sig_a = _mission_sig(after, slot_index)
            return (
                sig_a[0] != sig_b[0]
                or (sig_b[1] is True and sig_a[1] is False)
                or sig_a[3] > sig_b[3]
            )

        res = self._click_and_verify(
            self.coords.mission_reroll_button(slot_index, total_slots=total_slots),
            _reroll_changed,
            step_name_cn=f"点击任务槽位#{slot_index}更换按钮",
            scheduler=scheduler,
        )
        if not res.ok:
            return res

        if _screen_name(res.state_after) == "reroll_confirm":
            sig_before_confirm = _mission_sig(res.state_before, slot_index)
            return self._click_and_verify(
                self.coords.mission_reroll_confirm_button(),
                lambda before, after: (
                    _screen_name(after) != "reroll_confirm"
                    and (
                        _mission_sig(after, slot_index)[0] != sig_before_confirm[0]
                        or _mission_sig(after, slot_index)[1] is False
                        or _mission_sig(after, slot_index)[3] > sig_before_confirm[3]
                    )
                ),
                step_name_cn=f"确认更换任务槽位#{slot_index}",
                scheduler=scheduler,
            )
        return res

    def claim_mission(
        self,
        slot_index: int | None = None,
        *,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """点击任务领奖（单槽位或一键全部领取）并核验可领数量下降或已领数量上升。"""
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"领奖前读盘失败（{err}）")

        if _screen_name(st) in ("lobby", "home"):
            opened = self.open_missions(scheduler=scheduler)
            if not opened.ok:
                return opened
            st = opened.state_after or st

        def _claim_verified(before: Any, after: Any) -> bool:
            if _claimable_count(after) < _claimable_count(before):
                return True
            if _cleared_count(after) > _cleared_count(before):
                return True
            if slot_index is not None:
                return _mission_sig(after, slot_index)[2] != _mission_sig(before, slot_index)[2]
            return False

        label = f"领取任务槽位#{slot_index}奖励" if slot_index is not None else "一键领取全部任务奖励"
        if slot_index is not None:
            mission_count = len(_extract_missions(st))
            total_slots = max(mission_count, slot_index + 1) if mission_count > 0 else max(3, slot_index + 1)
            target_pt = self.coords.mission_claim_button(slot_index, total_slots=total_slots)
        else:
            target_pt = self.coords.mission_claim_button(None)
        return self._click_and_verify(
            target_pt,
            _claim_verified,
            step_name_cn=label,
            scheduler=scheduler,
        )

    def select_deck(
        self,
        slot_index: int,
        *,
        expected_deck_id: int | str | None = None,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """进入卡组选择并选中目标槽位卡组，核验当前出战卡组已切换。"""
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"切换卡组前读盘失败（{err}）")

        cur_deck = _get_field(st, "selected_deck_id", "active_deck_id", default=None)
        if expected_deck_id is not None and cur_deck == expected_deck_id:
            return LobbyActionResult(True, "noop", "当前已选中目标卡组", state_before=st, state_after=st)

        if _screen_name(st) == "missions":
            closed = self._click_and_verify(
                self.coords.mission_close_button(),
                lambda before, after: _screen_name(after) != "missions",
                step_name_cn="关闭任务面板",
                scheduler=scheduler,
            )
            if not closed.ok:
                return closed
            st = closed.state_after

        if _screen_name(st) != "deck_select":
            opened = self._click_and_verify(
                self.coords.deck_select_open_button(),
                lambda before, after: _screen_name(after) == "deck_select",
                step_name_cn="打开卡组选择界面",
                scheduler=scheduler,
            )
            if not opened.ok:
                return opened

        def _deck_picked(before: Any, after: Any) -> bool:
            new_deck = _get_field(after, "selected_deck_id", "active_deck_id", default=None)
            highlighted = _get_field(after, "highlighted_deck_id", default=None)
            if expected_deck_id is not None:
                if new_deck == expected_deck_id or highlighted == expected_deck_id:
                    return True
            if new_deck is not None and new_deck != _get_field(before, "selected_deck_id", "active_deck_id", default=None):
                return True
            return _screen_name(after) == "deck_confirm"

        res = self._click_and_verify(
            self.coords.deck_slot(slot_index),
            _deck_picked,
            step_name_cn=f"点选卡组槽位#{slot_index}",
            scheduler=scheduler,
        )
        if not res.ok:
            return res

        if _screen_name(res.state_after) in ("deck_select", "deck_confirm"):
            return self._click_and_verify(
                self.coords.deck_confirm_button(),
                lambda before, after: (
                    _screen_name(after) not in ("deck_select", "deck_confirm")
                    and (
                        expected_deck_id is None
                        or _get_field(after, "selected_deck_id", "active_deck_id", default=None) == expected_deck_id
                    )
                ),
                step_name_cn="确认出战卡组",
                scheduler=scheduler,
            )
        return res

    def queue_unlimited_ranked(
        self,
        *,
        queue_mode: str = "unlimited_ranked",
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """从大厅/任务/模式页逐级核验导航至无限天梯（或指定/单人）并点击开始匹配。"""
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"开始匹配前读盘失败（{err}）")

        scr = _screen_name(st)
        if scr in ("matching", "queueing", "battle", "mulligan"):
            return LobbyActionResult(
                True,
                "noop",
                f"当前已处于 {scr} 状态，无需重复点击开始匹配",
                state_before=st,
                state_after=st,
            )
        if scr == "missions":
            res = self._click_and_verify(
                self.coords.mission_close_button(),
                lambda before, after: _screen_name(after) != "missions",
                step_name_cn="关闭任务面板",
                scheduler=scheduler,
            )
            if not res.ok:
                return res
            st = res.state_after
            scr = _screen_name(st)

        if scr in ("lobby", "home"):
            res = self._click_and_verify(
                self.coords.lobby_battle_button(),
                lambda before, after: _screen_name(after) not in ("lobby", "home"),
                step_name_cn="进入对战模式选择",
                scheduler=scheduler,
            )
            if not res.ok:
                return res
            st = res.state_after
            scr = _screen_name(st)

        if scr == "mode_select":
            btn = (
                self.coords.mode_solo_practice_button()
                if queue_mode == "solo"
                else self.coords.mode_ranked_button()
            )
            res = self._click_and_verify(
                btn,
                lambda before, after: _screen_name(after) != "mode_select",
                step_name_cn="选择阶位对战" if queue_mode != "solo" else "选择单人练习",
                scheduler=scheduler,
            )
            if not res.ok:
                return res
            st = res.state_after
            scr = _screen_name(st)

        if queue_mode == "unlimited_ranked":
            cur_mode = _queue_mode_name(st)
            if cur_mode != "unlimited_ranked" and scr != "ranked_unlimited":
                res = self._click_and_verify(
                    self.coords.mode_unlimited_tab(),
                    lambda before, after: (
                        _queue_mode_name(after) == "unlimited_ranked"
                        or _screen_name(after) == "ranked_unlimited"
                    ),
                    step_name_cn="切换至无限模式（Unlimited）",
                    scheduler=scheduler,
                )
                if not res.ok:
                    return res

        return self._click_and_verify(
            self.coords.queue_start_match_button(),
            lambda before, after: _screen_name(after) in ("matching", "queueing", "battle", "mulligan"),
            step_name_cn=f"点击开始匹配（{queue_mode}）",
            scheduler=scheduler,
        )

    def confirm_chest_reward(
        self,
        *,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """确认排位胜利宝箱奖励弹窗并核验弹窗关闭。"""
        return self._click_and_verify(
            self.coords.chest_reward_confirm_button(),
            lambda before, after: (
                not bool(_get_field(after, "chest_popup_open", "pending_chest", default=False))
                and _screen_name(after) != "chest_popup"
            ),
            step_name_cn="确认排位宝箱奖励",
            scheduler=scheduler,
        )

    def execute_decision(
        self,
        decision: AutopilotDecision,
        *,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """按调度器输出执行单步大厅动作。"""
        act = decision.action
        if act in ("stop_paused", "stop_done", "wait_manual"):
            return LobbyActionResult(
                ok=True,
                status="noop",
                message_cn=decision.reason_cn,
            )
        if act == "confirm_chest":
            return self.confirm_chest_reward(scheduler=scheduler)
        if act == "claim_mission":
            slot = decision.claim_slots[0] if len(decision.claim_slots) == 1 else None
            return self.claim_mission(slot_index=slot, scheduler=scheduler)
        if act == "reroll_mission":
            if decision.reroll_slot is None:
                return LobbyActionResult(False, "noop", "缺少 reroll_slot，跳过更换")
            return self.reroll_mission(decision.reroll_slot, scheduler=scheduler)
        if act in ("queue_match", "farm_chest"):
            if decision.deck is not None and decision.deck.slot_index is not None:
                sel = self.select_deck(
                    decision.deck.slot_index,
                    expected_deck_id=decision.deck.deck_id,
                    scheduler=scheduler,
                )
                if not sel.ok:
                    return sel
            return self.queue_unlimited_ranked(
                queue_mode=decision.queue_mode or "unlimited_ranked",
                scheduler=scheduler,
            )
        if act == "daily_free_pack":
            return self.claim_daily_free_pack(scheduler=scheduler)
        if act == "battle_pass_claim":
            return self.claim_battle_pass_rewards(scheduler=scheduler)
        if act == "park_claim":
            return self.claim_park_rewards(scheduler=scheduler)
        if act == "reconnect":
            return self.attempt_right_half_reconnect(scheduler=scheduler)
        return LobbyActionResult(False, "noop", f"未知调度动作: {act}")

    # ------------------------------------------------------------------
    # Wave 2 扩展：有界自循环 / And 双确认安全阀 / 右半区重连 / 日常福利 / 非主职业防污染卡组选择
    # ------------------------------------------------------------------

    def click_with_and_double_confirm(
        self,
        target: tuple[int, int],
        memory_verify_fn: Callable[[Any, Any], bool],
        secondary_verify_fn: Callable[[Any, Any], bool],
        *,
        step_name_cn: str,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        """And 双确认安全阀：必须同时满足内存状态推进 AND 第二确认条件（如局部视觉帧差/二次字段）才放行。"""
        return self._click_and_verify(
            target,
            lambda before, after: bool(memory_verify_fn(before, after)) and bool(secondary_verify_fn(before, after)),
            step_name_cn=f"[双确认]{step_name_cn}",
            scheduler=scheduler,
        )

    def attempt_right_half_reconnect(
        self,
        *,
        scheduler: MissionScheduler | None = None,
        max_attempts: int = 2,
    ) -> LobbyActionResult:
        """断线重连安全恢复：仅点击右半区确认坐标（规避左半区放弃/取消键），核验退出断线态。"""
        t0 = self._clock()
        attempts = max(1, min(4, int(max_attempts)))
        for idx in range(attempts):
            if self.is_emergency_stopped():
                return LobbyActionResult(False, "emergency_stopped", "重连前检测到 F12 急停", elapsed_ms=(self._clock() - t0) * 1000.0)
            st_before, err = self._read_state()
            if st_before is None:
                return LobbyActionResult(False, "read_failure", f"重连读盘失败: {err}", elapsed_ms=(self._clock() - t0) * 1000.0)
            if _screen_name(st_before) not in _DISCONNECT_SCREENS and not bool(_get_field(st_before, "disconnected", default=False)):
                return LobbyActionResult(True, "ok", "客户端已恢复在线连接", state_before=st_before, state_after=st_before, elapsed_ms=(self._clock() - t0) * 1000.0)
            pt = self.coords.reconnect_confirm_button()
            # 硬约束：重连确认点必须位于有效 16:9 画面右半区，防止误点左侧取消/退赛
            if pt[0] <= self.coords.origin_x + self.coords.active_w * 0.5:
                return LobbyActionResult(False, "state_not_advanced", f"重连确认点 x={pt[0]} 未落于右半区，已拒绝点击", state_before=st_before)
            mv = self.mouse.click(pt)
            if not mv.completed:
                return LobbyActionResult(False, "mouse_aborted", f"重连点击中断 ({mv.reason})", state_before=st_before)
            deadline = self._clock() + self.verify_timeout_sec
            while self._clock() < deadline:
                if self.is_emergency_stopped():
                    if scheduler is not None:
                        scheduler.record_emergency_stop()
                    return LobbyActionResult(
                        False,
                        "emergency_stopped",
                        "重连核验期间触发 F12 急停，已立即中止",
                        state_before=st_before,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                    )
                st_after, _ = self._read_state()
                if st_after is not None:
                    unsafe_after = self._detect_unsafe(st_after)
                    if unsafe_after is not None and unsafe_after[0] != "disconnected":
                        return self._abort_unsafe(
                            unsafe_after[0],
                            unsafe_after[1],
                            state_before=st_before,
                            state_after=st_after,
                            scheduler=scheduler,
                            t0=t0,
                        )
                    if unsafe_after is None:
                        return LobbyActionResult(
                            True,
                            "ok",
                            f"第 {idx + 1} 次右半区重连确认成功，客户端已恢复",
                            state_before=st_before,
                            state_after=st_after,
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                        )
                self._sleep(self.poll_interval_sec)
        if scheduler is not None:
            scheduler.record_disconnect("右半区重连多次重试仍未恢复")
        return LobbyActionResult(False, "disconnected", "右半区重连多次重试后仍处于断线状态", elapsed_ms=(self._clock() - t0) * 1000.0)

    def _claim_daily_reward(
        self,
        *,
        flag_key: str,
        target: tuple[int, int],
        step_name_cn: str,
        noop_msg_cn: str,
        scheduler: MissionScheduler | None = None,
    ) -> LobbyActionResult:
        st, err = self._read_state()
        if st is None:
            if scheduler is not None:
                scheduler.record_read_failure(err or "读盘失败")
            return LobbyActionResult(False, "read_failure", f"{step_name_cn}前读盘失败（{err}）")
        if bool(_get_field(st, flag_key, default=False)):
            return LobbyActionResult(True, "noop", noop_msg_cn, state_before=st, state_after=st)
        return self._click_and_verify(
            target,
            lambda b, a: (
                (not bool(_get_field(b, flag_key, default=False)))
                and (bool(_get_field(a, flag_key, default=False)) or _screen_name(a) != _screen_name(b))
            ),
            step_name_cn=step_name_cn,
            scheduler=scheduler,
        )

    def claim_daily_free_pack(self, *, scheduler: MissionScheduler | None = None) -> LobbyActionResult:
        """领取每日免费卡包并核验 False -> True 状态跃迁（已领状态直接返回 noop）。"""
        return self._claim_daily_reward(
            flag_key="free_pack_claimed",
            target=self.coords.daily_free_pack_button(),
            step_name_cn="领取每日免费卡包",
            noop_msg_cn="今日免费卡包已领取，无需重复点击",
            scheduler=scheduler,
        )

    def claim_battle_pass_rewards(self, *, scheduler: MissionScheduler | None = None) -> LobbyActionResult:
        """一键领取通行证已达成奖励并核验 False -> True 状态跃迁（已领状态直接返回 noop）。"""
        return self._claim_daily_reward(
            flag_key="battle_pass_claimed",
            target=self.coords.battle_pass_claim_button(),
            step_name_cn="一键领取通行证奖励",
            noop_msg_cn="通行证当前奖励已领取，无需重复点击",
            scheduler=scheduler,
        )

    def claim_park_rewards(self, *, scheduler: MissionScheduler | None = None) -> LobbyActionResult:
        """领取广场/乐园每日宝箱奖励并核验 False -> True 状态跃迁（已领状态直接返回 noop）。"""
        return self._claim_daily_reward(
            flag_key="park_claimed",
            target=self.coords.park_chest_button(),
            step_name_cn="领取乐园每日宝箱",
            noop_msg_cn="乐园每日宝箱已领取，无需重复点击",
            scheduler=scheduler,
        )

    def run_bounded_self_loop(
        self,
        step_fn: Callable[[Any], AutopilotDecision | None],
        *,
        max_steps: int = 12,
        max_stagnant_steps: int = 2,
        scheduler: MissionScheduler | None = None,
    ) -> dict[str, Any]:
        """有界大厅自循环：严格限制最大步数与停滞次数，遇 F12 / 未知弹窗 / 连续无推进立即熔断退出。"""
        cap = max(1, min(64, int(max_steps)))
        stag_cap = max(1, int(max_stagnant_steps))
        stagnant = 0
        history: list[dict[str, Any]] = []
        last_status = "noop"

        for step_idx in range(cap):
            if self.is_emergency_stopped():
                last_status = "emergency_stopped"
                break
            st, err = self._read_state()
            if st is None:
                last_status = "read_failure"
                history.append({"step": step_idx, "status": last_status, "message": err or ""})
                break
            unsafe = self._detect_unsafe(st)
            if unsafe is not None:
                if unsafe[0] == "disconnected":
                    rec = self.attempt_right_half_reconnect(scheduler=scheduler)
                    history.append({"step": step_idx, "action": "reconnect", "ok": rec.ok, "status": rec.status, "message": rec.message_cn})
                    if not rec.ok:
                        last_status = rec.status
                        break
                    continue
                last_status = unsafe[0]
                history.append({"step": step_idx, "status": last_status, "message": unsafe[1]})
                break

            decision = step_fn(st)
            if decision is None or decision.action in ("stop_done", "stop_paused", "wait_manual"):
                last_status = decision.action if decision is not None else "done"
                break

            res = self.execute_decision(decision, scheduler=scheduler)
            last_status = res.status
            history.append(
                {
                    "step": step_idx,
                    "action": decision.action,
                    "ok": res.ok,
                    "status": res.status,
                    "message": res.message_cn,
                }
            )
            if not res.ok:
                if res.status in ("emergency_stopped", "unknown_popup", "disconnected", "read_failure"):
                    break
                stagnant += 1
                if stagnant >= stag_cap:
                    last_status = "stagnation_aborted"
                    break
            else:
                stagnant = 0

        return {
            "steps_executed": len(history),
            "max_steps": cap,
            "final_status": last_status,
            "history": history,
        }


def select_non_main_class_task_deck(
    decks: list[dict[str, Any]],
    *,
    required_class_id: int | None,
    main_class_ids: set[int] | frozenset[int] = frozenset(),
) -> dict[str, Any] | None:
    """非主职业防污染任务卡组选择器：优先选择匹配任务职业且不在主力冲分职业集合中的专用任务卡组。"""
    if not decks:
        return None
    if required_class_id is not None:
        matched = [d for d in decks if int(d.get("class_id", 0)) == int(required_class_id)]
        if matched:
            non_ranked = [d for d in matched if not bool(d.get("is_main_ranked", False))]
            return non_ranked[0] if non_ranked else matched[0]
        return None
    # 通用任务（如“进行3场对战”）：避开主力冲分职业，防污染主力职业胜率统计
    non_main = [
        d for d in decks
        if int(d.get("class_id", 0)) not in main_class_ids and not bool(d.get("is_main_ranked", False))
    ]
    return non_main[0] if non_main else decks[0]
