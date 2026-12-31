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
    {"mulligan", "main", "opponent", "ended", "battle", "idle", "lobby", "unknown", ""}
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
    evolve_credit_timeout_sec: float = 4.5
    fusion_confirm_delay_sec: float = 0.8
    end_turn_max_retries: int = 3
    action_blacklist_threshold: int = 2
    poll_interval_sec: float = 0.08
    user_yield_pause_sec: float = 3.0
    client_profile: str = "cn_mumu"
    background_mode_enabled: bool = False
    allow_mid_match: bool = False
    expand_hand_before_play: bool = False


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
        self._blacklist_turn: int | None = None
        self._turn_action_failures: dict[int, int] = {}
        self._pending_evolve_credit: dict[str, Any] | None = None
        self.background_controller: Any = None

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

    def _restore_background_if_active(self, reason: str) -> None:
        if self.background_controller is not None:
            try:
                self.background_controller.restore(reason)
            except Exception:
                pass

    def on_emergency_stop(self) -> None:
        """F12 全局急停回调：<50ms 内强制退回只读参谋模式并立刻恢复后台透明窗口。"""
        self._is_enabled = False
        self.config.enabled = False
        self._pending_evolve_credit = None
        self.lock_reason = "已触发 F12 紧急急停，退回只读参谋模式"
        self._restore_background_if_active("F12 急停强制恢复窗口")

    def disable(self, reason: str = "用户手动关闭") -> None:
        self._is_enabled = False
        self.config.enabled = False
        self._pending_evolve_credit = None
        self.lock_reason = reason
        self._restore_background_if_active(reason)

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

        # Review Focus #4: 对局中途接入必须硬性拒绝，直到下一局 Mulligan 自动解锁（除非显式开启私人房 allow_mid_match）
        if ledger.mid_match_degraded and not self.config.allow_mid_match:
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

    def _dispatch_click(
        self,
        screen_xy: tuple[int, int],
        *,
        hover_sec: float = 0.0,
    ) -> MouseMoveResult:
        """统一点击路由：安全后台模式激活时将屏幕坐标换算为客户区坐标经 PostMessage 投递，否则走拟人键鼠。"""
        bg = self.background_controller
        if bg is not None and bool(getattr(bg, "is_active", False)):
            if self.mouse.is_emergency_stopped():
                return MouseMoveResult(False, "emergency_stop", 0.0)
            if self.mouse.is_paused:
                return MouseMoveResult(False, "paused", 0.0)
            cx = int(screen_xy[0]) - int(self.coords.client_left)
            cy = int(screen_xy[1]) - int(self.coords.client_top)
            ok = bool(bg.post_click(cx, cy))
            return MouseMoveResult(ok, "ok" if ok else "bg_post_failed", 0.0)
        if hover_sec > 0.0:
            return self.mouse.click(screen_xy, hover_before_click_sec=hover_sec)
        return self.mouse.click(screen_xy)

    def _dispatch_right_click(
        self,
        screen_xy: tuple[int, int],
        *,
        hover_sec: float = 0.0,
    ) -> MouseMoveResult:
        """统一右键点击路由（护符启动/取消弹窗等 Unity 右键交互）。"""
        bg = self.background_controller
        if bg is not None and bool(getattr(bg, "is_active", False)):
            if self.mouse.is_emergency_stopped():
                return MouseMoveResult(False, "emergency_stop", 0.0)
            if self.mouse.is_paused:
                return MouseMoveResult(False, "paused", 0.0)
            cx = int(screen_xy[0]) - int(self.coords.client_left)
            cy = int(screen_xy[1]) - int(self.coords.client_top)
            ok = bool(bg.post_click(cx, cy, button="right"))
            return MouseMoveResult(ok, "ok" if ok else "bg_post_failed", 0.0)
        return self.mouse.right_click(screen_xy, hover_before_click_sec=hover_sec)

    def _dispatch_drag(
        self,
        start_xy: tuple[int, int],
        end_xy: tuple[int, int],
        *,
        hold_sec: float | None = None,
        settle_sec: float | None = None,
    ) -> MouseMoveResult:
        """统一拖拽路由：安全后台模式激活时换算为客户区坐标经 PostMessage 投递，否则走拟人贝塞尔拖拽。"""
        bg = self.background_controller
        if bg is not None and bool(getattr(bg, "is_active", False)):
            if self.mouse.is_emergency_stopped():
                return MouseMoveResult(False, "emergency_stop", 0.0)
            if self.mouse.is_paused:
                return MouseMoveResult(False, "paused", 0.0)
            cx0 = int(start_xy[0]) - int(self.coords.client_left)
            cy0 = int(start_xy[1]) - int(self.coords.client_top)
            cx1 = int(end_xy[0]) - int(self.coords.client_left)
            cy1 = int(end_xy[1]) - int(self.coords.client_top)
            ok = bool(bg.post_drag((cx0, cy0), (cx1, cy1)))
            return MouseMoveResult(ok, "ok" if ok else "bg_post_failed", 0.0)
        if hold_sec is not None or settle_sec is not None:
            return self.mouse.drag(
                start_xy,
                end_xy,
                hold_before_move_sec=hold_sec,
                settle_before_release_sec=settle_sec,
            )
        return self.mouse.drag(start_xy, end_xy)

    def dispatch_right_click_cancel(self) -> MouseMoveResult:
        """统一右键取消路由：安全后台模式激活时向游戏客户区安全点发送后台右键，严禁抢占用户前台光标。"""
        bg = self.background_controller
        if bg is not None and bool(getattr(bg, "is_active", False)):
            if self.mouse.is_emergency_stopped():
                return MouseMoveResult(False, "emergency_stop", 0.0)
            sx, sy = self.coords.steam_right_panel_close()
            cx = int(sx) - int(self.coords.client_left)
            cy = int(sy) - int(self.coords.client_top)
            ok = bool(bg.post_click(cx, cy, button="right"))
            return MouseMoveResult(ok, "ok" if ok else "bg_post_failed", 0.0)
        if self.config.expand_hand_before_play:
            return self.mouse.right_click_cancel(self.coords.hand_collapse_safe_point())
        return self.mouse.right_click_cancel()

    def handle_reward_overlay(self) -> bool:
        """若开启了连排跳过常规奖励遮罩，则点击安全跳过区域。"""
        if not self._is_enabled or not self.config.skip_reward_overlay:
            return False
        mv = self._dispatch_click(self.coords.reward_skip_point())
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

    def reset_turn_blacklist(self, turn: int) -> None:
        """进入新回合时清空上回合单动作失败拉黑计数。"""
        if self._blacklist_turn != int(turn):
            self._blacklist_turn = int(turn)
            self._turn_action_failures.clear()

    def record_turn_action_failure(self, turn: int, action_id: int) -> int:
        """记录同回合单动作失步次数；达到阈值（默认 2 次）自动拉黑该动作。"""
        self.reset_turn_blacklist(turn)
        aid = int(action_id)
        cnt = self._turn_action_failures.get(aid, 0) + 1
        self._turn_action_failures[aid] = cnt
        return cnt

    def is_action_blacklisted(self, turn: int, action_id: int) -> bool:
        if self._blacklist_turn != int(turn):
            return False
        return self._turn_action_failures.get(int(action_id), 0) >= max(
            1, int(self.config.action_blacklist_threshold)
        )

    def select_non_blacklisted_action(self, turn: int, ranked_actions: list[int]) -> int | None:
        """从 Top-K 排序候选动作中跳过同回合已拉黑动作，返回首个可用备选动作。"""
        self.reset_turn_blacklist(turn)
        for aid in ranked_actions:
            if not self.is_action_blacklisted(turn, int(aid)):
                return int(aid)
        return None

    def close_steam_right_panel(self) -> MouseMoveResult:
        """国际服 Steam 客户端点击左缘安全空白位关闭右侧卡牌详情浮层。"""
        return self._dispatch_click(self.coords.steam_right_panel_close())

    def _is_pending_evolve_settled(self, snap: LedgerSnapshot | None, pending: dict[str, Any]) -> bool:
        if snap is None:
            return False
        if snap.turn != int(pending.get("turn", -1)):
            return True
        if bool(getattr(snap, "is_animating", False)):
            return False
        slot = pending.get("slot")
        board = ((snap.live_spec_dict or {}).get("me") or {}).get("board") or []
        if isinstance(slot, int) and 0 <= slot < len(board) and isinstance(board[slot], dict):
            unit = board[slot]
            if pending.get("super"):
                return bool(unit.get("super_evolved") or unit.get("evolved"))
            return bool(unit.get("evolved") or unit.get("super_evolved"))
        return True

    def _await_pending_evolve_credit(
        self,
        snap_before: LedgerSnapshot,
        poll_snapshot_fn: Callable[[], Any],
    ) -> None:
        """在执行下一次输入前消化遗留进化动画窗口，避免抢在 4.5s 锁输入期间发拖拽。"""
        pending = self._pending_evolve_credit
        if not pending:
            return
        if snap_before.turn != int(pending.get("turn", -1)) or self._is_pending_evolve_settled(snap_before, pending):
            self._pending_evolve_credit = None
            return
        deadline = float(pending.get("deadline", self._clock()))
        poll_dt = max(0.01, float(self.config.poll_interval_sec))
        while self._clock() < deadline:
            if self.mouse.is_emergency_stopped():
                self.on_emergency_stop()
                return
            polled = poll_snapshot_fn()
            snap_cur, _ = _extract_lifecycle(polled)
            if self._is_pending_evolve_settled(snap_cur, pending):
                break
            self._sleep(poll_dt)
        self._pending_evolve_credit = None

    def _has_evolve_credit_reconciled(self, before: LedgerSnapshot, after: LedgerSnapshot, is_super: bool) -> bool:
        """4.5s 进化动画期间提前核对 EP/SEP 扣减或场上进化标记，避免误判失步重发。"""
        b_me = (before.live_spec_dict or {}).get("me") or {}
        a_me = (after.live_spec_dict or {}).get("me") or {}
        key = "super_evo" if is_super else "evo"
        if int(a_me.get(key, 0)) < int(b_me.get(key, 0)):
            return True
        if bool(a_me.get("evolved_this_turn")) and not bool(b_me.get("evolved_this_turn")):
            return True
        return False

    def close(self) -> None:
        if self.background_controller is not None:
            try:
                self.background_controller.restore("执行器关闭恢复")
            except Exception:
                pass
        self.mouse.stop_hotkey_listener()

    def _dispatch_followup_choice(
        self,
        sub_aid: int,
        sub_desc: dict[str, Any],
        *,
        total_hand: int,
        total_ally: int,
        total_opp: int,
        post_play_hand_delta: int = 0,
    ) -> MouseMoveResult:
        """执行出牌/进化后的链式子选择（模式选择弹窗或场上/主战者/手牌指向目标，含 Unity 悬停高亮防抖）。"""
        hover_dt = 0.12 if self.config.expand_hand_before_play else 0.0
        opt = sub_desc.get("option") if isinstance(sub_desc.get("option"), dict) else {}
        tgt = opt.get("target") if isinstance(opt.get("target"), dict) else {}
        owner = str(tgt.get("owner") or "").lower()
        zone = str(tgt.get("zone") or "").lower()
        slot = tgt.get("slot")
        if zone == "leader":
            pt = self.coords.opp_leader() if owner == "opponent" else self.coords.ally_leader()
            return self._dispatch_click(pt, hover_sec=hover_dt)
        if zone == "board" and isinstance(slot, int):
            if owner == "opponent":
                pt = (
                    self.coords.live_opp_board_slot(slot, total_opp)
                    if self.config.expand_hand_before_play
                    else self.coords.opp_board_slot(slot, total_opp)
                )
            else:
                pt = (
                    self.coords.live_ally_board_slot(slot, total_ally)
                    if self.config.expand_hand_before_play
                    else self.coords.ally_board_slot(slot, total_ally)
                )
            return self._dispatch_click(pt, hover_sec=hover_dt)
        if zone == "hand" and owner == "self" and isinstance(slot, int):
            eff_hand = max(1, int(total_hand) + int(post_play_hand_delta))
            pt = (
                self.coords.hand_slot_expanded(slot, eff_hand)
                if self.config.expand_hand_before_play
                else self.coords.hand_slot(slot, eff_hand)
            )
            return self._dispatch_click(pt, hover_sec=hover_dt)
        oi = int(sub_desc.get("option_index", max(0, int(sub_aid) - CHOICE_OFFSET)))
        oc = int(sub_desc.get("option_count", sub_desc.get("_real_option_count", 2)))
        pt = (
            self.coords.live_choice_slot(oi, oc)
            if self.config.expand_hand_before_play
            else self.coords.choice_slot(oi, oc)
        )
        return self._dispatch_click(pt, hover_sec=hover_dt)

    def _compute_followup_wait_sec(
        self,
        follow_up_choices: list[tuple[int, dict[str, Any]]],
        *,
        played_cost: int = 0,
    ) -> float:
        """按出牌费用与子选择类型动态计算弹窗/入场动画等待时长（高费随从与选牌目标等待更充分）。"""
        if not self.config.expand_hand_before_play:
            return 0.45
        has_hand_tgt = any(
            str((((d or {}).get("option") or {}).get("target") or {}).get("zone") or "").lower() == "hand"
            for _, d in follow_up_choices
        )
        has_board_tgt = any(
            str((((d or {}).get("option") or {}).get("target") or {}).get("zone") or "").lower() in ("board", "leader")
            for _, d in follow_up_choices
        )
        if played_cost >= 6 and (has_board_tgt or has_hand_tgt):
            return 1.15
        if has_hand_tgt:
            return 0.95
        return 0.80

    def _perform_ui_action(
        self,
        action_id: int,
        snap: LedgerSnapshot,
        action_desc: dict[str, Any] | None = None,
        follow_up_choices: list[tuple[int, dict[str, Any]]] | None = None,
    ) -> MouseMoveResult:
        """将 swb-core action-112-v2 编码映射为 16:9 键鼠点击/拖拽序列。"""
        aid = int(action_id)
        spec = snap.live_spec_dict or {}
        me = spec.get("me") or {}
        opp = spec.get("opp") or {}
        hand = me.get("hand") or []
        hand_info = me.get("hand_info") or []
        ally_board = me.get("board") or []
        opp_board = opp.get("board") or []
        total_hand = max(1, len(hand))
        total_ally = max(1, len(ally_board))
        total_opp = max(1, len(opp_board))

        if aid == END_TURN:
            if self.config.expand_hand_before_play:
                # 先点左侧空白收起可能遮挡回合结束钮的右侧详情浮层
                mv_clear = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_clear.completed:
                    return mv_clear
                self._sleep(0.16)
                return self._dispatch_click(self.coords.end_turn_button(), hover_sec=0.10)
            return self._dispatch_click(self.coords.end_turn_button())

        if aid == USE_EXTRA_PP:
            return self._dispatch_click(
                self.coords.extra_pp_orb(),
                hover_sec=0.12 if self.config.expand_hand_before_play else 0.0,
            )

        if PLAY_OFFSET <= aid < ATTACK_OFFSET:
            hi = aid - PLAY_OFFSET
            played_cost = 0
            if 0 <= hi < len(hand_info) and isinstance(hand_info[hi], dict):
                try:
                    played_cost = int(hand_info[hi].get("cost") or 0)
                except (TypeError, ValueError):
                    played_cost = 0
            has_mode_fu = bool(
                follow_up_choices
                and any(
                    str((d or {}).get("choice_kind") or "").lower() in ("mode", "generic")
                    and not isinstance(((d or {}).get("option") or {}).get("target"), dict)
                    for _, d in follow_up_choices
                )
            )
            if self.config.expand_hand_before_play:
                mv_col = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_col.completed:
                    return mv_col
                self._sleep(0.14)
                mv_exp = self._dispatch_click(self.coords.hand_compact_slot(hi, total_hand))
                if not mv_exp.completed:
                    return mv_exp
                self._sleep(0.30)
                start_pt = self.coords.hand_slot_expanded(hi, total_hand)
                drop_pt = (
                    self.coords.mode_drop_zone()
                    if has_mode_fu
                    else self.coords.board_play_drop_zone()
                )
            else:
                start_pt = self.coords.hand_slot(hi, total_hand)
                drop_pt = self.coords.board_play_drop_zone()
            mv_root = self._dispatch_drag(start_pt, drop_pt)
            if mv_root.completed and follow_up_choices:
                self._sleep(self._compute_followup_wait_sec(follow_up_choices, played_cost=played_cost))
                for sub_aid, sub_desc in follow_up_choices:
                    mv_sub = self._dispatch_followup_choice(
                        sub_aid,
                        sub_desc,
                        total_hand=total_hand,
                        total_ally=total_ally,
                        total_opp=total_opp,
                        post_play_hand_delta=-1,
                    )
                    if not mv_sub.completed:
                        return mv_sub
                    self._sleep(0.35)
            return mv_root

        if ATTACK_OFFSET <= aid < EVOLVE_OFFSET:
            rel = aid - ATTACK_OFFSET
            ai = rel // TARGETS_PER_ATTACKER
            ts = rel % TARGETS_PER_ATTACKER
            if self.config.expand_hand_before_play and ai == 0:
                mv_clr = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_clr.completed:
                    return mv_clr
                self._sleep(0.12)
            start_pt = (
                self.coords.live_ally_board_slot(ai, total_ally)
                if self.config.expand_hand_before_play
                else self.coords.ally_board_slot(ai, total_ally)
            )
            end_pt = (
                self.coords.opp_leader()
                if ts == 0
                else (
                    self.coords.live_opp_board_slot(ts - 1, total_opp)
                    if self.config.expand_hand_before_play
                    else self.coords.opp_board_slot(ts - 1, total_opp)
                )
            )
            if self.config.expand_hand_before_play and ts == 0:
                return self._dispatch_drag(start_pt, end_pt, hold_sec=0.12, settle_sec=0.13)
            return self._dispatch_drag(start_pt, end_pt)

        if EVOLVE_OFFSET <= aid < CHOICE_OFFSET:
            bi = aid - EVOLVE_OFFSET
            is_activate = isinstance(action_desc, dict) and str(action_desc.get("type") or "").lower() == "activate"
            evo_pt = (
                self.coords.live_ally_board_slot(bi, total_ally)
                if self.config.expand_hand_before_play
                else self.coords.ally_board_slot(bi, total_ally)
            )
            if is_activate:
                if self.config.expand_hand_before_play:
                    # SVWB PC 端护符启动：悬停后右键护符，再点右侧金色启动钮
                    mv_a = self._dispatch_right_click(evo_pt, hover_sec=0.14)
                    if not mv_a.completed:
                        return mv_a
                    self._sleep(0.35)
                    mv_evo = self._dispatch_click(self.coords.amulet_activate_button(), hover_sec=0.12)
                else:
                    mv_evo = self._dispatch_click(evo_pt)
            elif self.config.expand_hand_before_play:
                # SVWB PC 端进化必须先清浮层，再从 EP 能量球长按拖拽至目标随从
                mv_clr = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_clr.completed:
                    return mv_clr
                self._sleep(0.12)
                mv_evo = self._dispatch_drag(
                    self.coords.live_evolve_orb(),
                    evo_pt,
                    hold_sec=0.15,
                    settle_sec=0.11,
                )
            else:
                mv = self._dispatch_click(self.coords.evolve_orb())
                if not mv.completed:
                    return mv
                mv_evo = self._dispatch_click(evo_pt)
            if mv_evo.completed and follow_up_choices:
                self._sleep(0.85 if self.config.expand_hand_before_play else 0.55)
                for sub_aid, sub_desc in follow_up_choices:
                    mv_sub = self._dispatch_followup_choice(
                        sub_aid,
                        sub_desc,
                        total_hand=total_hand,
                        total_ally=total_ally,
                        total_opp=total_opp,
                    )
                    if not mv_sub.completed:
                        return mv_sub
                    self._sleep(0.35)
            return mv_evo

        if CHOICE_OFFSET <= aid < GRAVEYARD_PREV_PAGE:
            ci = aid - CHOICE_OFFSET
            if snap.phase == "mulligan":
                # 4-bit 换牌掩码：实机模式向上拖入「交换」框，模拟模式保持点击兼容，最后点「决定」
                for slot_idx in range(4):
                    if (ci >> slot_idx) & 1:
                        pt = self.coords.mulligan_slot(slot_idx)
                        if self.config.expand_hand_before_play:
                            drop_pt = (pt[0], int(round(self.coords.origin_y + 0.305 * self.coords.active_h)))
                            mv = self._dispatch_drag(pt, drop_pt)
                        else:
                            mv = self._dispatch_click(pt)
                        if not mv.completed:
                            return mv
                        if self.config.expand_hand_before_play:
                            self._sleep(0.15)
                return self._dispatch_click(self.coords.mulligan_confirm_button())
            # 根据动作语义判断指向目标：场上敌方/我方随从或敌方主战者优先点真实棋盘槽位
            if isinstance(action_desc, dict):
                tgt = action_desc.get("target") or action_desc
                t_kind = str(tgt.get("kind", "")).lower()
                t_side = str(tgt.get("side", "")).lower()
                t_slot = tgt.get("slot")
                if t_kind == "leader" or t_side == "opp_leader":
                    return self._dispatch_click(self.coords.opp_leader())
                if t_side in ("opp", "enemy", "opponent") and isinstance(t_slot, int):
                    return self._dispatch_click(self.coords.opp_board_slot(t_slot, total_opp))
                if t_side in ("me", "ally", "self") and isinstance(t_slot, int):
                    return self._dispatch_click(self.coords.ally_board_slot(t_slot, total_ally))
            return self._dispatch_click(self.coords.choice_slot(ci))

        if aid == GRAVEYARD_PREV_PAGE:
            return self._dispatch_click(self.coords.graveyard_prev_page())

        if aid == GRAVEYARD_NEXT_PAGE:
            return self._dispatch_click(self.coords.graveyard_next_page())

        if GRAVEYARD_SLOT_OFFSET <= aid < MODE_PLAY_OFFSET:
            slot = aid - GRAVEYARD_SLOT_OFFSET
            return self._dispatch_click(self.coords.graveyard_slot(slot))

        if MODE_PLAY_OFFSET <= aid < SUPER_EVOLVE_OFFSET:
            rel = aid - MODE_PLAY_OFFSET
            hi = rel // MAX_SPECIAL_MODES
            mode_slot = rel % MAX_SPECIAL_MODES
            is_fusion = isinstance(action_desc, dict) and (
                str(action_desc.get("kind", "")).lower() in ("fusion", "fuse")
                or str(action_desc.get("mode", "")).lower() in ("fusion", "fuse")
                or str(action_desc.get("mode_type", "")).lower() in ("fusion", "fuse")
                or str(action_desc.get("type", "")).lower() == "begin_fusion"
            )
            if self.config.expand_hand_before_play and not is_fusion:
                # 激奏/结晶/爆能强化：在 SVWB PC 端同样通过展开手牌并拖拽至战场触发，若有竖排模式窗再点对应条目
                mv_col = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_col.completed:
                    return mv_col
                self._sleep(0.14)
                mv_exp = self._dispatch_click(self.coords.hand_compact_slot(hi, total_hand))
                if not mv_exp.completed:
                    return mv_exp
                self._sleep(0.30)
                start_pt = self.coords.hand_slot_expanded(hi, total_hand)
                drop_pt = (
                    self.coords.mode_drop_zone()
                    if follow_up_choices
                    else self.coords.board_play_drop_zone()
                )
                mode_cost = 0
                if isinstance(action_desc, dict):
                    try:
                        mode_cost = int(action_desc.get("mode_cost") or 0)
                    except (TypeError, ValueError):
                        mode_cost = 0
                mv_root = self._dispatch_drag(start_pt, drop_pt)
                if mv_root.completed and follow_up_choices:
                    self._sleep(self._compute_followup_wait_sec(follow_up_choices, played_cost=mode_cost))
                    for sub_aid, sub_desc in follow_up_choices:
                        mv_sub = self._dispatch_followup_choice(
                            sub_aid,
                            sub_desc,
                            total_hand=total_hand,
                            total_ally=total_ally,
                            total_opp=total_opp,
                            post_play_hand_delta=-1,
                        )
                        if not mv_sub.completed:
                            return mv_sub
                        self._sleep(0.35)
                return mv_root
            if self.config.expand_hand_before_play:
                mv_col = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_col.completed:
                    return mv_col
                self._sleep(0.14)
                mv_exp = self._dispatch_click(self.coords.hand_compact_slot(hi, total_hand))
                if not mv_exp.completed:
                    return mv_exp
                self._sleep(0.30)
            mv = self._dispatch_click(
                self.coords.hand_slot_expanded(hi, total_hand)
                if self.config.expand_hand_before_play
                else self.coords.hand_slot(hi, total_hand),
                hover_sec=0.10 if self.config.expand_hand_before_play else 0.0,
            )
            if not mv.completed:
                return mv
            if is_fusion:
                mv2 = self._dispatch_click(
                    self.coords.fusion_button(),
                    hover_sec=0.10 if self.config.expand_hand_before_play else 0.0,
                )
                if not mv2.completed:
                    return mv2
                mat_slot = action_desc.get("material_slot") if isinstance(action_desc, dict) else None
                if mat_slot is None and follow_up_choices:
                    fu_tgt = ((follow_up_choices[0][1].get("option") or {}).get("target") or {})
                    if isinstance(fu_tgt, dict) and isinstance(fu_tgt.get("slot"), int):
                        mat_slot = int(fu_tgt["slot"])
                if isinstance(mat_slot, int):
                    mv_m = self._dispatch_click(
                        self.coords.hand_slot_expanded(mat_slot, total_hand)
                        if self.config.expand_hand_before_play
                        else self.coords.hand_slot(mat_slot, total_hand),
                        hover_sec=0.10 if self.config.expand_hand_before_play else 0.0,
                    )
                    if not mv_m.completed:
                        return mv_m
                # 800ms 融合确认防抖：等待融合动画展开后再点击实测确认钮 (1150, 838)
                self._sleep(max(0.0, float(self.config.fusion_confirm_delay_sec)))
                return self._dispatch_click(
                    self.coords.fusion_confirm_button(),
                    hover_sec=0.10 if self.config.expand_hand_before_play else 0.0,
                )
            return self._dispatch_click(self.coords.mode_button(mode_slot))

        if SUPER_EVOLVE_OFFSET <= aid < USE_EXTRA_PP:
            bi = aid - SUPER_EVOLVE_OFFSET
            sevo_pt = (
                self.coords.live_ally_board_slot(bi, total_ally)
                if self.config.expand_hand_before_play
                else self.coords.ally_board_slot(bi, total_ally)
            )
            if self.config.expand_hand_before_play:
                # SVWB PC 端超进化先清浮层，再从 SEP 能量球长按拖拽至目标随从
                mv_clr = self._dispatch_click(self.coords.hand_collapse_safe_point())
                if not mv_clr.completed:
                    return mv_clr
                self._sleep(0.12)
                mv_sevo = self._dispatch_drag(
                    self.coords.live_super_evolve_orb(),
                    sevo_pt,
                    hold_sec=0.15,
                    settle_sec=0.11,
                )
            else:
                mv = self._dispatch_click(self.coords.super_evolve_orb())
                if not mv.completed:
                    return mv
                mv_sevo = self._dispatch_click(sevo_pt)
            if mv_sevo.completed and follow_up_choices:
                self._sleep(0.85 if self.config.expand_hand_before_play else 0.55)
                for sub_aid, sub_desc in follow_up_choices:
                    mv_sub = self._dispatch_followup_choice(
                        sub_aid,
                        sub_desc,
                        total_hand=total_hand,
                        total_ally=total_ally,
                        total_opp=total_opp,
                    )
                    if not mv_sub.completed:
                        return mv_sub
                    self._sleep(0.35)
            return mv_sevo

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
        follow_up_choices: list[tuple[int, dict[str, Any]]] | None = None,
    ) -> ExecutionResult:
        """执行单步 UI 动作并轮询回读状态：2.5s 未推进自动右键取消，遇 unknown_modal 熔断，F12 50ms 急停。"""
        t0 = self._clock()
        if snap_before.mid_match_degraded and not self.config.allow_mid_match:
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

        if self._pending_evolve_credit is not None:
            self._await_pending_evolve_credit(snap_before, poll_snapshot_fn)
            if not self._is_enabled:
                return ExecutionResult(
                    status="emergency_stopped",
                    action_id=int(action_id),
                    message_cn=self.lock_reason or "进化动画等待期间触发急停",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )

        mv = self._perform_ui_action(
            action_id,
            snap_before,
            action_desc=action_desc,
            follow_up_choices=follow_up_choices,
        )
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
            if mv.reason == "bg_post_failed":
                return ExecutionResult(
                    status="bg_post_failed",
                    action_id=int(action_id),
                    message_cn="后台 PostMessage 投递失败（窗口可能已失活或已回退前台）",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                )
            return ExecutionResult(
                status="unsupported_action",
                action_id=int(action_id),
                message_cn=f"不支持的动作编号 #{action_id}",
                elapsed_ms=(self._clock() - t0) * 1000.0,
            )

        # 闭环状态回读校验（进化类支持 4.5s pending_credit 对账，回合结束支持最多 3 次重试）
        aid_int = int(action_id)
        is_evo_action = (EVOLVE_OFFSET <= aid_int < CHOICE_OFFSET) or (SUPER_EVOLVE_OFFSET <= aid_int < USE_EXTRA_PP)
        is_super_evo = SUPER_EVOLVE_OFFSET <= aid_int < USE_EXTRA_PP
        if is_evo_action:
            evo_slot = (aid_int - SUPER_EVOLVE_OFFSET) if is_super_evo else (aid_int - EVOLVE_OFFSET)
            self._pending_evolve_credit = {
                "turn": snap_before.turn,
                "action_id": aid_int,
                "slot": evo_slot,
                "super": is_super_evo,
                "deadline": self._clock() + max(float(self.config.desync_timeout_sec), float(self.config.evolve_credit_timeout_sec)),
            }
            wait_sec = max(float(self.config.desync_timeout_sec), float(self.config.evolve_credit_timeout_sec))
        else:
            wait_sec = float(self.config.desync_timeout_sec)

        max_attempts = max(1, int(self.config.end_turn_max_retries)) if aid_int == END_TURN else 1
        poll_dt = max(0.01, float(self.config.poll_interval_sec))
        snap_next: LedgerSnapshot | None = None

        for attempt in range(max_attempts):
            if attempt > 0:
                mv_retry = self._perform_ui_action(
                    aid_int,
                    snap_before,
                    action_desc=action_desc,
                    follow_up_choices=follow_up_choices,
                )
                if not mv_retry.completed:
                    break
            attempt_start = self._clock()
            deadline = attempt_start + wait_sec
            end_turn_confirmed = False
            while True:
                if self.mouse.is_emergency_stopped():
                    self.on_emergency_stop()
                    return ExecutionResult(
                        status="emergency_stopped",
                        action_id=aid_int,
                        message_cn="轮询期间触发 F12 急停，已立即停机",
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                    )
                if (
                    aid_int == END_TURN
                    and self.config.expand_hand_before_play
                    and not end_turn_confirmed
                    and (self._clock() - attempt_start) >= 0.65
                    and (snap_next is None or snap_next.phase == "main")
                ):
                    end_turn_confirmed = True
                    self._dispatch_click(self.coords.end_turn_confirm_button(), hover_sec=0.10)

                polled = poll_snapshot_fn()
                snap_next, polled_lc = _extract_lifecycle(polled)
                cur_lc = lifecycle_fn() if lifecycle_fn is not None else polled_lc
                if not self.check_lifecycle_or_trip(cur_lc):
                    return ExecutionResult(
                        status="circuit_breaker_tripped",
                        action_id=aid_int,
                        message_cn=self.lock_reason or "检测到非标准局外弹窗，已安全熔断停机",
                        elapsed_ms=(self._clock() - t0) * 1000.0,
                        snap_after=snap_next,
                    )

                if snap_next is not None:
                    if snap_next.mid_match_degraded and not self.config.allow_mid_match:
                        self.disable("检测到中途接入降级态，自动锁定")
                        return ExecutionResult(
                            status="locked_out",
                            action_id=aid_int,
                            message_cn="状态退化为中途接入，已锁定自动代打",
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                            snap_after=snap_next,
                        )
                    if snap_next.desync_need_cancel:
                        self.dispatch_right_click_cancel()
                        self.record_turn_action_failure(snap_before.turn, aid_int)
                        return ExecutionResult(
                            status="desync_cancelled_replan",
                            action_id=aid_int,
                            message_cn="检测到弹窗影子状态失步，已发送右键取消并退回重算",
                            right_clicked_cancel=True,
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                            snap_after=snap_next,
                        )
                    if _has_state_advanced(snap_before, snap_next, action_id=aid_int) or (
                        is_evo_action and self._has_evolve_credit_reconciled(snap_before, snap_next, is_super_evo)
                    ):
                        if is_evo_action and self._pending_evolve_credit is not None:
                            if self._is_pending_evolve_settled(snap_next, self._pending_evolve_credit):
                                self._pending_evolve_credit = None
                        else:
                            self._pending_evolve_credit = None
                        if (
                            self.config.client_profile == "steam_intl"
                            and (PLAY_OFFSET <= aid_int < ATTACK_OFFSET)
                            and not snap_next.in_popup_shadow_mode
                        ):
                            self.close_steam_right_panel()
                        return ExecutionResult(
                            status="success",
                            action_id=aid_int,
                            message_cn=f"动作 #{aid_int} 执行成功且状态已推进",
                            elapsed_ms=(self._clock() - t0) * 1000.0,
                            snap_after=snap_next,
                        )

                if self._clock() >= deadline:
                    break

                self._sleep(poll_dt)

        # 超时未推进 -> 记录同回合失败次数（满 2 次自动拉黑切 Top-K 备选），发右键取消退回重算
        self._pending_evolve_credit = None
        fails = self.record_turn_action_failure(snap_before.turn, aid_int)
        self.dispatch_right_click_cancel()
        return ExecutionResult(
            status="desync_cancelled_replan",
            action_id=aid_int,
            message_cn=(
                f"{wait_sec:.1f} 秒内内存状态未推进（本回合该动作第 {fails} 次失败），"
                "已自动右键取消并退回重读重算"
            ),
            right_clicked_cancel=True,
            elapsed_ms=(self._clock() - t0) * 1000.0,
            snap_after=snap_next,
        )
