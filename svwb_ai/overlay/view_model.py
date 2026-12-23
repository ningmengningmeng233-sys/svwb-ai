"""影子参谋悬浮窗状态管理（AdvisorViewModel）：步骤自动划销、斩杀高亮、降级锁定与失步提示。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from svwb_ai.brain.router import BrainDecision, TurnStepAdvice
from svwb_ai.observer.ledger import LedgerSnapshot

MID_MATCH_DEGRADED_BANNER = "中途接入 · 近似参谋（下一局自动恢复完整记牌与代打解锁）"
DESYNC_FRIENDLY_PROMPT = "请完成或右键取消当前选择"
STANDBY_PHASES = frozenset({"", "idle", "lobby", "none", "title"})
MissionUiState = Literal["loading", "empty", "error", "normal"]


@dataclass(frozen=True, slots=True)
class MissionOverlayInfo:
    """悬浮窗每日任务、宝箱续打、卡组同步与风控告警的强类型状态载荷。"""

    ui_state: MissionUiState = "empty"
    mission_summary: str = ""
    chest_farm_text: str = ""
    deck_sync_hint: str = ""
    guard_alert: str = ""


@dataclass(frozen=True)
class OverlayStepItem:
    """悬浮窗单步操作展示项。"""

    step_number: int
    action_id: int
    text_cn: str
    q_value: float
    status: str  # "done" | "current" | "pending"
    strikethrough: bool
    highlighted: bool


@dataclass(frozen=True)
class OverlayRenderState:
    """悬浮窗完整不可变渲染状态。"""

    mode: str  # "standby" | "playing" | "lethal" | "degraded" | "desync"
    visible: bool
    click_through: bool
    banner_style: str  # "standby" | "normal" | "lethal_alert" | "degraded_warning" | "desync_prompt"
    banner_text: str
    status_text: str
    turn: int
    phase: str
    win_prob: float | None
    win_prob_text: str
    routed_model: str
    opp_archetype_text: str
    opp_warnings_cn: list[str] = field(default_factory=list)
    steps: list[OverlayStepItem] = field(default_factory=list)
    mid_match_degraded: bool = False
    desync_need_cancel: bool = False
    actuator_locked: bool = False
    mission_ui_state: MissionUiState = "empty"
    mission_info: MissionOverlayInfo = field(default_factory=MissionOverlayInfo)
    mission_summary: str = ""
    chest_farm_text: str = ""
    deck_sync_hint: str = ""
    guard_alert: str = ""


def _step_signature(step: TurnStepAdvice) -> tuple[int, str]:
    return (int(step.action_id), str(step.text_cn))


def _extract_played_count(snap: LedgerSnapshot) -> int:
    me = snap.live_spec_dict.get("me") if isinstance(snap.live_spec_dict, dict) else None
    if not isinstance(me, dict):
        return 0
    played = me.get("played")
    if isinstance(played, list):
        return len(played)
    used = me.get("cards_used_this_turn")
    if isinstance(used, list):
        return len(used)
    return 0


def _format_opp_archetype(decision: BrainDecision | None) -> str:
    if decision is None or not decision.opp_top_archetypes:
        return "对手流派：推理中..."
    parts = [f"{name} {prob * 100:.0f}%" for name, prob in decision.opp_top_archetypes[:2]]
    return "对手推测：" + " / ".join(parts)


class AdvisorViewModel:
    """将实时记账快照与精算决策转换为悬浮窗渲染状态。"""

    def __init__(self, *, visible: bool = True, click_through: bool = True) -> None:
        self.visible: bool = bool(visible)
        self.click_through: bool = bool(click_through)
        self._active_turn: int | None = None
        self._planned_steps: list[TurnStepAdvice] = []
        self._completed_count: int = 0
        self._last_played_count: int = 0

    def toggle_visibility(self) -> bool:
        """切换悬浮窗显隐（Alt+S）。"""
        self.visible = not self.visible
        return self.visible

    def toggle_click_through(self) -> bool:
        """切换鼠标点击穿透（Alt+T）。"""
        self.click_through = not self.click_through
        return self.click_through

    def _reset_turn_plan(self, turn: int, steps: list[TurnStepAdvice], played_count: int) -> None:
        self._active_turn = turn
        self._planned_steps = list(steps)
        self._completed_count = 0
        self._last_played_count = played_count

    def _sync_step_progression(
        self,
        snap: LedgerSnapshot,
        decision: BrainDecision | None,
    ) -> list[OverlayStepItem]:
        played_count = _extract_played_count(snap)
        incoming = list(decision.steps_cn) if decision is not None else []

        if self._active_turn != snap.turn:
            self._reset_turn_plan(snap.turn, incoming, played_count)
        elif incoming:
            if not self._planned_steps:
                self._reset_turn_plan(snap.turn, incoming, played_count)
            else:
                planned_sigs = [_step_signature(s) for s in self._planned_steps]
                incoming_sigs = [_step_signature(s) for s in incoming]

                if incoming_sigs == planned_sigs:
                    if played_count > self._last_played_count:
                        delta = played_count - self._last_played_count
                        self._completed_count = min(
                            len(self._planned_steps),
                            self._completed_count + delta,
                        )
                        self._last_played_count = played_count
                else:
                    # 检查新规划是否为当前规划的后续子序列（玩家已完成前序步骤）
                    matched_offset: int | None = None
                    max_start = len(planned_sigs) - len(incoming_sigs)
                    for offset in range(1, max_start + 1):
                        if planned_sigs[offset : offset + len(incoming_sigs)] == incoming_sigs:
                            matched_offset = offset
                            break

                    if matched_offset is not None:
                        self._completed_count = max(self._completed_count, matched_offset)
                        self._last_played_count = played_count
                    else:
                        self._reset_turn_plan(snap.turn, incoming, played_count)
        elif self._planned_steps and played_count > self._last_played_count:
            delta = played_count - self._last_played_count
            self._completed_count = min(len(self._planned_steps), self._completed_count + delta)
            self._last_played_count = played_count

        items: list[OverlayStepItem] = []
        for idx, step in enumerate(self._planned_steps):
            if idx < self._completed_count:
                status = "done"
                strikethrough = True
                highlighted = False
            elif idx == self._completed_count:
                status = "current"
                strikethrough = False
                highlighted = True
            else:
                status = "pending"
                strikethrough = False
                highlighted = False

            items.append(
                OverlayStepItem(
                    step_number=idx + 1,
                    action_id=int(step.action_id),
                    text_cn=str(step.text_cn),
                    q_value=float(step.q_value),
                    status=status,
                    strikethrough=strikethrough,
                    highlighted=highlighted,
                )
            )
        return items

    def update_from_snapshot(
        self,
        snap: LedgerSnapshot | None,
        decision: BrainDecision | None,
        mission_info: MissionOverlayInfo | None = None,
        *,
        mission_summary: str | None = None,
        chest_farm_text: str | None = None,
        deck_sync_hint: str | None = None,
        guard_alert: str | None = None,
    ) -> OverlayRenderState:
        """根据最新记账快照、精算决策与结构化任务信息计算悬浮窗渲染状态。"""
        if mission_info is not None:
            resolved = MissionOverlayInfo(
                ui_state=mission_info.ui_state,
                mission_summary=str(
                    mission_info.mission_summary if mission_summary is None else (mission_summary or "")
                ),
                chest_farm_text=str(
                    mission_info.chest_farm_text if chest_farm_text is None else (chest_farm_text or "")
                ),
                deck_sync_hint=str(
                    mission_info.deck_sync_hint if deck_sync_hint is None else (deck_sync_hint or "")
                ),
                guard_alert=str(
                    mission_info.guard_alert if guard_alert is None else (guard_alert or "")
                ),
            )
        else:
            m_sum = str(mission_summary or "")
            c_txt = str(chest_farm_text or "")
            d_hint = str(deck_sync_hint or "")
            g_alert = str(guard_alert or "")
            # guard_alert 属于风控熔断告警，与任务同步错误 ui_state="error" 严格分离
            inferred_state: MissionUiState = "normal" if (m_sum or c_txt or d_hint) else "empty"
            resolved = MissionOverlayInfo(
                ui_state=inferred_state,
                mission_summary=m_sum,
                chest_farm_text=c_txt,
                deck_sync_hint=d_hint,
                guard_alert=g_alert,
            )

        state = self._compute_base_state(snap, decision)
        return replace(
            state,
            mission_ui_state=resolved.ui_state,
            mission_info=resolved,
            mission_summary=resolved.mission_summary,
            chest_farm_text=resolved.chest_farm_text,
            deck_sync_hint=resolved.deck_sync_hint,
            guard_alert=resolved.guard_alert,
        )

    def _compute_base_state(
        self,
        snap: LedgerSnapshot | None,
        decision: BrainDecision | None,
    ) -> OverlayRenderState:
        """计算核心对局/待命渲染状态。"""
        if snap is None or snap.phase in STANDBY_PHASES or not snap.live_spec_dict:
            self._active_turn = None
            self._planned_steps = []
            self._completed_count = 0
            self._last_played_count = 0
            return OverlayRenderState(
                mode="standby",
                visible=self.visible,
                click_through=self.click_through,
                banner_style="standby",
                banner_text="待命中 · 等待对局开始",
                status_text="未检测到进行中的对局（大厅空闲或游戏未启动），已就绪待命",
                turn=0,
                phase=snap.phase if snap is not None else "idle",
                win_prob=None,
                win_prob_text="胜率：--",
                routed_model="未激活",
                opp_archetype_text="对手流派：待检测",
                opp_warnings_cn=[],
                steps=[],
                mid_match_degraded=False,
                desync_need_cancel=False,
                actuator_locked=False,
            )

        steps = self._sync_step_progression(snap, decision)
        win_prob = float(decision.win_prob) if decision is not None else None
        win_prob_text = f"胜率：{win_prob * 100:.1f}%" if win_prob is not None else "胜率：计算中"
        routed_model = decision.routed_model if decision is not None else "通用启发式"
        opp_archetype_text = _format_opp_archetype(decision)
        opp_warnings = list(decision.opp_warnings_cn) if decision is not None else []

        if snap.desync_need_cancel:
            reason = snap.desync_reason or "弹窗选目标状态与影子推演不一致"
            return OverlayRenderState(
                mode="desync",
                visible=self.visible,
                click_through=self.click_through,
                banner_style="desync_prompt",
                banner_text=DESYNC_FRIENDLY_PROMPT,
                status_text=f"{reason}，{DESYNC_FRIENDLY_PROMPT}",
                turn=snap.turn,
                phase=snap.phase,
                win_prob=win_prob,
                win_prob_text=win_prob_text,
                routed_model=routed_model,
                opp_archetype_text=opp_archetype_text,
                opp_warnings_cn=opp_warnings,
                steps=steps,
                mid_match_degraded=bool(snap.mid_match_degraded),
                desync_need_cancel=True,
                actuator_locked=True,
            )

        if decision is not None and decision.is_lethal:
            return OverlayRenderState(
                mode="lethal",
                visible=self.visible,
                click_through=self.click_through,
                banner_style="lethal_alert",
                banner_text="⚡ 发现斩杀路线！请按高亮步骤依次出牌",
                status_text=f"第 {snap.turn} 回合 · 已锁定斩杀序列（共 {len(steps)} 步）",
                turn=snap.turn,
                phase=snap.phase,
                win_prob=win_prob,
                win_prob_text=win_prob_text,
                routed_model=routed_model,
                opp_archetype_text=opp_archetype_text,
                opp_warnings_cn=opp_warnings,
                steps=steps,
                mid_match_degraded=bool(snap.mid_match_degraded),
                desync_need_cancel=False,
                actuator_locked=bool(snap.mid_match_degraded),
            )

        if snap.mid_match_degraded:
            return OverlayRenderState(
                mode="degraded",
                visible=self.visible,
                click_through=self.click_through,
                banner_style="degraded_warning",
                banner_text=MID_MATCH_DEGRADED_BANNER,
                status_text=f"第 {snap.turn} 回合 · 仅提供只读参谋建议（自动代打已锁定）",
                turn=snap.turn,
                phase=snap.phase,
                win_prob=win_prob,
                win_prob_text=win_prob_text,
                routed_model=routed_model,
                opp_archetype_text=opp_archetype_text,
                opp_warnings_cn=opp_warnings,
                steps=steps,
                mid_match_degraded=True,
                desync_need_cancel=False,
                actuator_locked=True,
            )

        return OverlayRenderState(
            mode="playing",
            visible=self.visible,
            click_through=self.click_through,
            banner_style="normal",
            banner_text=f"影子参谋已同步 · 第 {snap.turn} 回合",
            status_text="Alt+S 显隐 · Alt+T 穿透切换",
            turn=snap.turn,
            phase=snap.phase,
            win_prob=win_prob,
            win_prob_text=win_prob_text,
            routed_model=routed_model,
            opp_archetype_text=opp_archetype_text,
            opp_warnings_cn=opp_warnings,
            steps=steps,
            mid_match_degraded=False,
            desync_need_cancel=False,
            actuator_locked=False,
        )
