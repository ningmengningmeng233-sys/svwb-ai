"""闭环状态校验自动出牌执行器：中途接入硬锁、2.5s 失步右键取消、未知弹窗熔断与局数/连败停机。"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

from svwb_ai.actuator.coords import BoardCoordMapper
from svwb_ai.actuator.human_mouse import HumanMouseDriver, MockMouseBackend, MouseMoveResult
from svwb_ai.brain.router import (
    CHOICE_OFFSET,
    END_TURN,
    EVOLVE_OFFSET,
    GRAVEYARD_NEXT_PAGE,
    GRAVEYARD_PREV_PAGE,
    GRAVEYARD_SLOT_OFFSET,
    MAX_SPECIAL_MODES,
    MODE_PLAY_OFFSET,
    PLAY_OFFSET,
    SUPER_EVOLVE_OFFSET,
    TARGETS_PER_ATTACKER,
    USE_EXTRA_PP,
    ATTACK_OFFSET,
)
from svwb_ai.observer.ledger import LedgerSnapshot, MatchLedger

_ALLOWED_BATTLE_LIFECYCLES = frozenset(
    {"mulligan", "main", "opponent", "ended", "battle", "idle", "lobby", ""}
)


@dataclass
class ActuatorConfig:
    """自动代打执行器风控与运行配置（默认关闭，需显式小号风险确认）。"""

    enabled: bool = False
    risk_acknowledged: bool = False
    max_games: int = 20
    max_losses: int = 3
    skip_reward_overlay: bool = False
    desync_timeout_sec: float = 2.5
    poll_interval_sec: float = 0.08
    user_yield_pause_sec: float = 3.0


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """单步闭环执行结果。"""

    status: str
    action_id: int
    message_cn: str
    right_clicked_cancel: bool = False
    elapsed_ms: float = 0.0
    snap_after: LedgerSnapshot | None = None


def _is_non_battle_modal(lifecycle: str | None) -> bool:
    if lifecycle is None:
        return False
    lc = str(lifecycle).strip().lower()
    if not lc:
        return False
    if lc == "reward_overlay":
        return False
    if lc in _ALLOWED_BATTLE_LIFECYCLES:
        return False
    return True


def _extract_lifecycle(obj: Any) -> tuple[LedgerSnapshot | None, str | None]:
    if obj is None:
        return None, None
    if isinstance(obj, str):
        return None, obj
    if isinstance(obj, tuple) and len(obj) == 2:
        snap_part, lc_part = obj
        lc = str(lc_part) if lc_part is not None else getattr(snap_part, "phase", None)
        return snap_part, lc
    lc_attr = getattr(obj, "lifecycle", None)
    phase = getattr(obj, "phase", None)
    return obj, (str(lc_attr) if lc_attr is not None else (str(phase) if phase is not None else None))


def _has_state_advanced(
    before: LedgerSnapshot,
    after: LedgerSnapshot,
    *,
    action_id: int | None = None,
) -> bool:
    if bool(getattr(after, "is_animating", False)):
        return False
    # 非结束回合动作若意外落入对手回合，绝不误判为己方动作成功推进
    if action_id != END_TURN and after.phase == "opponent":
        return False
    if after.turn != before.turn or after.phase != before.phase:
        return True
    if after.in_popup_shadow_mode != before.in_popup_shadow_mode:
        return True
    if after.live_spec_dict != before.live_spec_dict:
        return True
    return False


class ActuatorController:
    """闭环状态校验拟人自动执行器。"""

    def __init__(
        self,
        *,
        coords: BoardCoordMapper | None = None,
        mouse: HumanMouseDriver | None = None,
        config: ActuatorConfig | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.coords: BoardCoordMapper = coords or BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
        self.config: ActuatorConfig = config or ActuatorConfig()
        self._clock = clock_fn or time.perf_counter
        self._sleep = sleep_fn or time.sleep
        self.mouse: HumanMouseDriver = mouse or HumanMouseDriver(
            user_yield_pause_sec=self.config.user_yield_pause_sec,
            clock_fn=self._clock,
            sleep_fn=sleep_fn,
        )
        self.mouse.set_emergency_stop_callback(self.on_emergency_stop)

        self._is_enabled: bool = False
        self.lock_reason: str | None = "默认关闭（只读参谋模式）"
        self.games_played: int = 0
        self.losses_streak: int = 0
        self.total_losses: int = 0

    @classmethod
    def for_test(
        cls,
        *,
        coords: BoardCoordMapper | None = None,
        mouse: HumanMouseDriver | None = None,
        config: ActuatorConfig | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> ActuatorController:
        """构造使用 MockMouseBackend 的确定性测试控制器（默认已勾选风险确认、初始关闭）。"""
        cfg = config or ActuatorConfig(
            enabled=False,
            risk_acknowledged=True,
            desync_timeout_sec=2.5,
            poll_interval_sec=0.05,
        )
        drv = mouse or HumanMouseDriver(
            backend=MockMouseBackend(start_pos=(960, 540)),
            duration_range_ms=(20, 30),
            steps=6,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
        return cls(
            coords=coords or BoardCoordMapper.from_client_rect(0, 0, 1920, 1080),
            mouse=drv,
            config=cfg,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )

    @property
    def is_enabled(self) -> bool:
        return self._is_enabled

    def on_emergency_stop(self) -> None:
        """F12 全局急停回调：<50ms 内强制退回只读参谋模式。"""
        self._is_enabled = False
        self.config.enabled = False
        self.lock_reason = "已触发 F12 紧急急停，退回只读参谋模式"

    def disable(self, reason: str = "用户手动关闭") -> None:
        self._is_enabled = False
        self.config.enabled = False
        self.lock_reason = reason

    def update_config(
        self,
        *,
        risk_acknowledged: bool | None = None,
        max_games: int | None = None,
        max_losses: int | None = None,
        skip_reward_overlay: bool | None = None,
    ) -> None:
        if risk_acknowledged is not None:
            self.config.risk_acknowledged = bool(risk_acknowledged)
        if max_games is not None:
            self.config.max_games = max(1, int(max_games))
        if max_losses is not None:
            self.config.max_losses = max(1, int(max_losses))
        if skip_reward_overlay is not None:
            self.config.skip_reward_overlay = bool(skip_reward_overlay)

    def enable(
        self,
        ledger: MatchLedger,
        *,
        risk_acknowledged: bool | None = None,
    ) -> tuple[bool, str]:
        """校验中途接入状态、小号风险确认与停机阈值后方允许开启自动代打。"""
        if risk_acknowledged is not None:
            self.config.risk_acknowledged = bool(risk_acknowledged)

        # Review Focus #4: 对局中途接入必须硬性拒绝，直到下一局 Mulligan 自动解锁
        if ledger.mid_match_degraded:
            self._is_enabled = False
            self.config.enabled = False
            msg = "当前为对局中途接入，缺少开局与前序记牌历史，已硬性锁定自动代打；请等待下一局开局换牌（Mulligan）后自动解锁"
            self.lock_reason = msg
            return False, msg

        if not self.config.risk_acknowledged:
            self._is_enabled = False
            self.config.enabled = False
            msg = "开启自动代打前必须先勾选确认「仅限小号环境使用、自担封号风险」提示"
            self.lock_reason = msg
            return False, msg

        if self.games_played >= self.config.max_games:
            self._is_enabled = False
            self.config.enabled = False
            msg = f"已达到最大自动对局上限（{self.games_played}/{self.config.max_games}），已自动停机"
            self.lock_reason = msg
            return False, msg

        if self.losses_streak >= self.config.max_losses:
            self._is_enabled = False
            self.config.enabled = False
            msg = f"已触发连败停机阈值（连败 {self.losses_streak}/{self.config.max_losses} 局），已自动停机"
            self.lock_reason = msg
            return False, msg

        self.mouse.reset_emergency_stop()
        self.mouse.start_win32_hotkey_listener()
        self._is_enabled = True
        self.config.enabled = True
        self.lock_reason = None
        return True, "自动代打已开启（F12 可随时 50ms 急停，F11 暂停，移鼠 >80px 自动礼让 3 秒）"

    def record_match_result(self, *, won: bool) -> None:
        """记录对局胜负并在达到局数或连败上限时自动停机。"""
        self.games_played += 1
        if won:
            self.losses_streak = 0
        else:
            self.losses_streak += 1
            self.total_losses += 1

        if self.losses_streak >= self.config.max_losses:
            self.disable(f"已触发连败自动停机（连败 {self.losses_streak} 局）")
        elif self.games_played >= self.config.max_games:
            self.disable(f"已达到最大自动对局数（{self.games_played} 局）自动停机")

    def check_lifecycle_or_trip(self, lifecycle: str | None) -> bool:
        """检测是否出现非标准局外弹窗（如 unknown_modal），出现即熔断停机。"""
        if _is_non_battle_modal(lifecycle):
            self.disable(f"检测到非标准局外界面（{lifecycle}），已安全熔断停机")
            return False
        return True

    def handle_reward_overlay(self) -> bool:
        """若开启了连排跳过常规奖励遮罩，则点击安全跳过区域。"""
        if not self._is_enabled or not self.config.skip_reward_overlay:
            return False
        mv = self.mouse.click(self.coords.reward_skip_point())
        return mv.completed

    def status_dict(self, ledger: MatchLedger | None = None) -> dict[str, Any]:
        return {
            "is_enabled": self._is_enabled,
            "risk_acknowledged": self.config.risk_acknowledged,
            "max_games": self.config.max_games,
            "max_losses": self.config.max_losses,
            "skip_reward_overlay": self.config.skip_reward_overlay,
            "games_played": self.games_played,
            "losses_streak": self.losses_streak,
            "total_losses": self.total_losses,
            "mid_match_degraded": bool(ledger.mid_match_degraded) if ledger is not None else False,
            "lock_reason": self.lock_reason,
            "is_paused": self.mouse.is_paused,
        }

    def close(self) -> None:
        self.mouse.stop_hotkey_listener()

    def _perform_ui_action(
        self,
        action_id: int,
        snap: LedgerSnapshot,
        action_desc: dict[str, Any] | None = None,
    ) -> MouseMoveResult:
        """将 swb-core action-112-v2 编码映射为 16:9 键鼠点击/拖拽序列。"""
        aid = int(action_id)
        spec = snap.live_spec_dict or {}
        me = spec.get("me") or {}
        opp = spec.get("opp") or {}
        hand = me.get("hand") or []
        ally_board = me.get("board") or []
        opp_board = opp.get("board") or []
        total_hand = max(1, len(hand))
        total_ally = max(1, len(ally_board))
        total_opp = max(1, len(opp_board))

        if aid == END_TURN:
            return self.mouse.click(self.coords.end_turn_button())

        if aid == USE_EXTRA_PP:
            return self.mouse.click(self.coords.extra_pp_orb())

        if PLAY_OFFSET <= aid < ATTACK_OFFSET:
            hi = aid - PLAY_OFFSET
            return self.mouse.drag(
                self.coords.hand_slot(hi, total_hand),
                self.coords.board_play_drop_zone(),
            )

        if ATTACK_OFFSET <= aid < EVOLVE_OFFSET:
            rel = aid - ATTACK_OFFSET
            ai = rel // TARGETS_PER_ATTACKER
            ts = rel % TARGETS_PER_ATTACKER
            start_pt = self.coords.ally_board_slot(ai, total_ally)
            end_pt = (
                self.coords.opp_leader()
                if ts == 0
                else self.coords.opp_board_slot(ts - 1, total_opp)
            )
            return self.mouse.drag(start_pt, end_pt)

        if EVOLVE_OFFSET <= aid < CHOICE_OFFSET:
            bi = aid - EVOLVE_OFFSET
            mv = self.mouse.click(self.coords.evolve_orb())
            if not mv.completed:
                return mv
            return self.mouse.click(self.coords.ally_board_slot(bi, total_ally))

        if CHOICE_OFFSET <= aid < GRAVEYARD_PREV_PAGE:
            ci = aid - CHOICE_OFFSET
            if snap.phase == "mulligan":
                # 4-bit 换牌掩码：逐一点选要换掉的起手牌，再点确定按钮
                for slot_idx in range(4):
                    if (ci >> slot_idx) & 1:
                        mv = self.mouse.click(self.coords.mulligan_slot(slot_idx))
                        if not mv.completed:
                            return mv
                return self.mouse.click(self.coords.mulligan_confirm_button())
            # 根据动作语义判断指向目标：场上敌方/我方随从或敌方主战者优先点真实棋盘槽位
            if isinstance(action_desc, dict):
                tgt = action_desc.get("target") or action_desc
                t_kind = str(tgt.get("kind", "")).lower()
                t_side = str(tgt.get("side", "")).lower()
                t_slot = tgt.get("slot")
                if t_kind == "leader" or t_side == "opp_leader":
                    return self.mouse.click(self.coords.opp_leader())
                if t_side in ("opp", "enemy", "opponent") and isinstance(t_slot, int):
                    return self.mouse.click(self.coords.opp_board_slot(t_slot, total_opp))
                if t_side in ("me", "ally", "self") and isinstance(t_slot, int):
                    return self.mouse.click(self.coords.ally_board_slot(t_slot, total_ally))
            return self.mouse.click(self.coords.choice_slot(ci))

        if aid == GRAVEYARD_PREV_PAGE:
            return self.mouse.click(self.coords.graveyard_prev_page())

        if aid == GRAVEYARD_NEXT_PAGE:
            return self.mouse.click(self.coords.graveyard_next_page())

        if GRAVEYARD_SLOT_OFFSET <= aid < MODE_PLAY_OFFSET:
            slot = aid - GRAVEYARD_SLOT_OFFSET
            return self.mouse.click(self.coords.graveyard_slot(slot))

        if MODE_PLAY_OFFSET <= aid < SUPER_EVOLVE_OFFSET:
            rel = aid - MODE_PLAY_OFFSET
            hi = rel // MAX_SPECIAL_MODES
            mode_slot = rel % MAX_SPECIAL_MODES
            mv = self.mouse.click(self.coords.hand_slot(hi, total_hand))
            if not mv.completed:
                return mv
            return self.mouse.click(self.coords.mode_button(mode_slot))

        if SUPER_EVOLVE_OFFSET <= aid < USE_EXTRA_PP:
            bi = aid - SUPER_EVOLVE_OFFSET
            mv = self.mouse.click(self.coords.super_evolve_orb())
            if not mv.completed:
                return mv
            return self.mouse.click(self.coords.ally_board_slot(bi, total_ally))

        return MouseMoveResult(False, "unsupported_action", 0.0)

    def execute_single_action_closed_loop(
        self,
        action_id: int,
        snap_before: LedgerSnapshot,
        poll_snapshot_fn: Callable[[], Any],
        *,
        lifecycle: str | None = None,
        lifecycle_fn: Callable[[], str] | None = None,
        action_desc: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """执行单步 UI 动作并轮询回读状态：2.5s 未推进自动右键取消，遇 unknown_modal 熔断，F12 50ms 急停。"""
        t0 = self._clock()
        if snap_before.mid_match_degraded:
            self.disable("对局中途接入降级态，已硬性锁定自动代打")
            return ExecutionResult(
                status="locked_out",
                action_id=int(action_id),
                message_cn="中途接入降级状态禁止自动操作",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        if not self._is_enabled:
            return ExecutionResult(
                status="locked_out",
                action_id=int(action_id),
                message_cn=self.lock_reason or "自动代打未开启",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        init_lc = lifecycle if lifecycle is not None else (lifecycle_fn() if lifecycle_fn else snap_before.phase)
        if not self.check_lifecycle_or_trip(init_lc):
            return ExecutionResult(
                status="circuit_breaker_tripped",
                action_id=int(action_id),
                message_cn=self.lock_reason or "检测到未知弹窗，安全熔断停机",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        mv = self._perform_ui_action(action_id, snap_before, action_desc=action_desc)
        if not mv.completed:
            if mv.reason == "emergency_stop":
                self.on_emergency_stop()
                return ExecutionResult(
                    status="emergency_stopped",
                    action_id=int(action_id),
                    message_cn="触发 F12 紧急急停，已中断移动并退回只读参谋模式",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )
            if mv.reason == "user_override_yield":
                return ExecutionResult(
                    status="user_override_paused",
                    action_id=int(action_id),
                    message_cn=f"检测到真人移动鼠标（偏移 {mv.displacement_px:.0f}px > 80px），已暂停礼让",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )
            if mv.reason == "paused":
                return ExecutionResult(
                    status="paused",
                    action_id=int(action_id),
                    message_cn="F11 暂停中，跳过本次自动点击",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )
            return ExecutionResult(
                status="unsupported_action",
                action_id=int(action_id),
                message_cn=f"不支持的动作编号 #{action_id}",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        # 闭环状态回读校验（最多等待 2.5s）
        deadline = self._clock() + float(self.config.desync_timeout_sec)
        poll_dt = max(0.01, float(self.config.poll_interval_sec))
        while True:
            if self.mouse.is_emergency_stopped():
                self.on_emergency_stop()
                return ExecutionResult(
                    status="emergency_stopped",
                    action_id=int(action_id),
                    message_cn="轮询期间触发 F12 急停，已立即停机",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )

            polled = poll_snapshot_fn()
            snap_next, polled_lc = _extract_lifecycle(polled)
            cur_lc = lifecycle_fn() if lifecycle_fn is not None else polled_lc
            if not self.check_lifecycle_or_trip(cur_lc):
                return ExecutionResult(
                    status="circuit_breaker_tripped",
                    action_id=int(action_id),
                    message_cn=self.lock_reason or "检测到非标准局外弹窗，已安全熔断停机",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    snap_after=snap_next,
                )

            if snap_next is not None:
                if snap_next.mid_match_degraded:
                    self.disable("检测到中途接入降级态，自动锁定")
                    return ExecutionResult(
                        status="locked_out",
                        action_id=int(action_id),
                        message_cn="状态退化为中途接入，已锁定自动代打",
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        snap_after=snap_next,
                    )
                if snap_next.desync_need_cancel:
                    self.mouse.right_click_cancel()
                    return ExecutionResult(
                        status="desync_cancelled_replan",
                        action_id=int(action_id),
                        message_cn="检测到弹窗影子状态失步，已发送右键取消并退回重算",
                        right_clicked_cancel=True,
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        snap_after=snap_next,
                    )
                if _has_state_advanced(snap_before, snap_next, action_id=int(action_id)):
                    return ExecutionResult(
                        status="success",
                        action_id=int(action_id),
                        message_cn=f"动作 #{action_id} 执行成功且状态已推进",
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        snap_after=snap_next,
                    )

            if self._clock() >= deadline:
                # Review Focus #5: 2.5s 状态未推进 -> 立刻放弃剩余动作队列，发一次右键取消退回主阶段重算
                self.mouse.right_click_cancel()
                return ExecutionResult(
                    status="desync_cancelled_replan",
                    action_id=int(action_id),
                    message_cn="2.5 秒内内存状态未推进，已自动右键取消并退回重读重算",
                    right_clicked_cancel=True,
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    snap_after=snap_next,
                )

            self._sleep(poll_dt)
