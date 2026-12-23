"""零 OCR 每日任务调度、宝箱续打钩子与托管风控数据模型。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Mapping, Protocol, runtime_checkable


def to_jsonable(value: Any) -> Any:
    """统一将 dataclass(含 slots=True) / Enum / 嵌套容器转换为 JSON 可序列化结构。"""
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return to_jsonable(value.to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return {k: to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    return value


def to_plain_dict(item: Any) -> dict[str, Any]:
    """统一将 dict / .to_dict() 对象 / @dataclass(slots=True) 转为纯 JSON 安全字典。"""
    if isinstance(item, Mapping):
        return {str(k): to_jsonable(v) for k, v in item.items()}
    if hasattr(item, "to_dict") and callable(item.to_dict):
        raw = item.to_dict()
        if isinstance(raw, Mapping):
            return {str(k): to_jsonable(v) for k, v in raw.items()}
    if is_dataclass(item) and not isinstance(item, type):
        return {k: to_jsonable(v) for k, v in asdict(item).items()}
    raise ValueError(f"不支持的条目类型: {type(item).__name__}")


class AutomationMode(str, Enum):
    """每日任务清完后的托管完成模式。"""

    STOP_WHEN_MISSIONS_DONE = "stop_when_missions_done"
    CONTINUE_CHEST_FARM = "continue_chest_farm"


class MissionItemStatus(str, Enum):
    """单条每日任务在调度器中的归一化状态。"""

    ACTIVE = "active"
    CLAIMABLE = "claimable"
    CLEARED = "cleared"
    NEEDS_MANUAL = "needs_manual"
    SKIPPED = "skipped"


class MissionCategory(str, Enum):
    """每日任务类型分类。"""

    BATTLE_WIN = "battle_win"
    BATTLE_CLASS_WIN = "battle_class_win"
    BATTLE_PLAY_CARDS = "battle_play_cards"
    BATTLE_EVOLVE = "battle_evolve"
    BATTLE_DRAW = "battle_draw"
    SOLO_PRACTICE = "solo_practice"
    NON_BATTLE_PARK = "non_battle_park"
    NON_BATTLE_OTHER = "non_battle_other"
    UNKNOWN = "unknown"


@dataclass
class DeckCandidate:
    """账号可用出战卡组候选。"""

    deck_id: int | str
    name: str
    class_id: int
    deck_format_id: int = 0
    cards: list[int] = field(default_factory=list)
    is_own: bool = True
    is_ace: bool = False
    ace_model_id: str | None = None
    expected_winrate: float = 0.50
    deck_code: str = ""
    slot_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MissionEvalItem:
    """单条任务经过零 OCR 分类、价值/胜率评估与卡组匹配后的结构化结果。"""

    mission_id: int
    slot_index: int = 0
    title: str = ""
    category: MissionCategory = MissionCategory.UNKNOWN
    status: MissionItemStatus = MissionItemStatus.ACTIVE
    progress: int = 0
    require: int = 1
    remaining: int = 1
    reward_type: int = 0
    reward_detail_id: int = 0
    reward_number: int = 0
    reward_value_score: float = 0.0
    required_class_id: int | None = None
    required_mode: str = "unlimited_ranked"
    can_reroll: bool = False
    reroll_priority: float = 0.0
    reroll_reason: str = ""
    selected_deck: DeckCandidate | None = None
    engine_mode: str = "none"  # "ace_model" | "rust_search" | "none"
    needs_manual: bool = False
    manual_reason: str = ""
    is_limited: bool = False
    achieve_condition: int = 0
    raw_status: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["status"] = self.status.value
        return d


@dataclass
class MissionPlan:
    """一轮每日任务扫描后的联合调度计划。"""

    items: list[MissionEvalItem] = field(default_factory=list)
    claimable_items: list[MissionEvalItem] = field(default_factory=list)
    reroll_candidate: MissionEvalItem | None = None
    next_playable: MissionEvalItem | None = None
    manual_items: list[MissionEvalItem] = field(default_factory=list)
    cleared_items: list[MissionEvalItem] = field(default_factory=list)
    all_auto_done: bool = False
    recommended_deck: DeckCandidate | None = None
    recommended_queue_mode: str = "unlimited_ranked"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [x.to_dict() for x in self.items],
            "claimable_items": [x.to_dict() for x in self.claimable_items],
            "reroll_candidate": self.reroll_candidate.to_dict() if self.reroll_candidate else None,
            "next_playable": self.next_playable.to_dict() if self.next_playable else None,
            "manual_items": [x.to_dict() for x in self.manual_items],
            "cleared_items": [x.to_dict() for x in self.cleared_items],
            "all_auto_done": self.all_auto_done,
            "recommended_deck": self.recommended_deck.to_dict() if self.recommended_deck else None,
            "recommended_queue_mode": self.recommended_queue_mode,
            "notes": list(self.notes),
        }


@dataclass
class ChestFarmConfig:
    """宝箱/BP 续打配置。"""

    enabled: bool = False
    chest_daily_limit: int = 5
    preferred_queue_mode: str = "unlimited_ranked"
    min_expected_winrate: float = 0.45
    prefer_ace_deck: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChestFarmState:
    """排位宝箱活动运行期状态。"""

    campaign_active: bool = False
    chests_opened_today: int = 0
    reward_count: int = 0
    box_number_text: str = ""
    daily_box_text: str = ""
    gold_box_text: str = ""
    games_farmed: int = 0
    last_chest_opened: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutopilotConfig:
    """每日任务与宝箱续打总控配置。"""

    enabled: bool = False
    automation_mode: AutomationMode = AutomationMode.STOP_WHEN_MISSIONS_DONE
    default_queue_mode: str = "unlimited_ranked"
    max_games: int = 30
    max_consecutive_losses: int = 6
    max_consecutive_read_failures: int = 3
    reroll_non_ace_classes: bool = True
    reroll_low_reward_threshold: float = 40.0
    reroll_min_priority: float = 30.0
    chest_farm: ChestFarmConfig = field(default_factory=ChestFarmConfig)
    ace_winrates: dict[int, float] = field(default_factory=lambda: {2: 0.58, 3: 0.57, 4: 0.60})

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["automation_mode"] = self.automation_mode.value
        return d


@dataclass
class AutopilotGuardState:
    """托管安全护栏与熔断状态。"""

    paused: bool = False
    pause_reason: str = ""
    emergency_stopped: bool = False
    games_played: int = 0
    consecutive_losses: int = 0
    total_losses: int = 0
    total_wins: int = 0
    consecutive_read_failures: int = 0
    unknown_popup_count: int = 0
    tripped_breaker: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutopilotDecision:
    """调度器输出给大厅驱动/主循环的下一步确定性动作。"""

    action: str  # "stop_paused" | "stop_done" | "claim_mission" | "reroll_mission" | "queue_match" | "farm_chest" | "confirm_chest" | "wait_manual"
    reason_cn: str
    mission: MissionEvalItem | None = None
    deck: DeckCandidate | None = None
    queue_mode: str = "unlimited_ranked"
    engine_mode: str = "none"
    claim_slots: list[int] = field(default_factory=list)
    reroll_slot: int | None = None
    should_continue: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason_cn": self.reason_cn,
            "mission": self.mission.to_dict() if self.mission else None,
            "deck": self.deck.to_dict() if self.deck else None,
            "queue_mode": self.queue_mode,
            "engine_mode": self.engine_mode,
            "claim_slots": list(self.claim_slots),
            "reroll_slot": self.reroll_slot,
            "should_continue": self.should_continue,
        }


@dataclass
class AutopilotSummary:
    """面向 Web 控制台 / 悬浮窗 / CLI 的结构化托管总览。"""

    status_code: str  # "paused" | "done" | "needs_manual_only" | "farming_chests" | "running" | "empty"
    headline_cn: str
    automation_mode: AutomationMode
    total_missions: int
    cleared_count: int
    claimable_count: int
    active_auto_count: int
    needs_manual_count: int
    games_played: int
    wins: int
    losses: int
    consecutive_losses: int
    chests_opened_today: int
    chest_daily_limit: int
    guard_paused: bool
    guard_reason: str
    next_action: str
    manual_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["automation_mode"] = self.automation_mode.value
        return d


@runtime_checkable
class ChestFarmHook(Protocol):
    """宝箱/BP 续打策略钩子协议（支持未来按时间窗、段位、活动状态扩展）。"""

    def should_continue(
        self,
        chest_state: ChestFarmState,
        guard: AutopilotGuardState,
        config: AutopilotConfig,
    ) -> tuple[bool, str]: ...

    def select_chest_deck(
        self,
        owned_decks: list[DeckCandidate],
        ace_models: Any,
    ) -> DeckCandidate | None: ...

    def on_match_finished(
        self,
        won: bool,
        chest_opened: bool,
        chest_state: ChestFarmState,
    ) -> None: ...


ChestFarmPolicy = ChestFarmHook


class DefaultChestFarmHook:
    """默认宝箱续打策略：任务全清后切至最高胜率王牌卡组续排无限天梯直到上限。"""

    def should_continue(
        self,
        chest_state: ChestFarmState,
        guard: AutopilotGuardState,
        config: AutopilotConfig,
    ) -> tuple[bool, str]:
        if guard.paused:
            return False, guard.pause_reason or "托管处于熔断暂停状态"
        if config.automation_mode != AutomationMode.CONTINUE_CHEST_FARM and not config.chest_farm.enabled:
            return False, "当前为清完即停模式"
        if guard.games_played >= config.max_games:
            return (
                False,
                f"已达到最大对局数上限（{guard.games_played}/{config.max_games}），自动停机",
            )
        if chest_state.chests_opened_today >= config.chest_farm.chest_daily_limit:
            return (
                False,
                f"已达到每日宝箱上限（{chest_state.chests_opened_today}/{config.chest_farm.chest_daily_limit}），自动停机",
            )
        return (
            True,
            f"任务已清完，继续排{config.chest_farm.preferred_queue_mode}刷宝箱/BP"
            f"（今日宝箱 {chest_state.chests_opened_today}/{config.chest_farm.chest_daily_limit}）",
        )

    def select_chest_deck(
        self,
        owned_decks: list[DeckCandidate],
        ace_models: Any,
    ) -> DeckCandidate | None:
        playable = [d for d in owned_decks if int(d.deck_format_id) != 127]
        if not playable:
            return None

        ace_class_ids, ace_model_ids = _extract_ace_identifiers(ace_models)
        scored: list[tuple[tuple[int, int, float, int], DeckCandidate]] = []
        for idx, d in enumerate(playable):
            is_ace = bool(
                d.is_ace
                or (d.ace_model_id and d.ace_model_id in ace_model_ids)
                or (d.class_id in ace_class_ids)
            )
            key = (
                1 if is_ace else 0,
                1 if d.is_own else 0,
                float(d.expected_winrate),
                -idx,
            )
            scored.append((key, d))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]

    def on_match_finished(
        self,
        won: bool,
        chest_opened: bool,
        chest_state: ChestFarmState,
    ) -> None:
        chest_state.games_farmed += 1
        chest_state.last_chest_opened = bool(chest_opened)
        if chest_opened:
            chest_state.chests_opened_today += 1


def _extract_ace_identifiers(ace_models: Any) -> tuple[set[int], set[str]]:
    """从字典/集合/列表中统一提取王牌职业 ID 与模型 ID。"""
    class_ids: set[int] = set()
    model_ids: set[str] = set()
    _known_prefix_to_class = {
        "elf": 1,
        "forest": 1,
        "sword": 2,
        "royal": 2,
        "rune": 3,
        "witch": 3,
        "dragon": 4,
        "abyss": 5,
        "nightmare": 5,
        "shadow": 5,
        "blood": 5,
        "haven": 6,
        "bishop": 6,
        "portal": 7,
        "nemesis": 7,
    }

    def _consume_token(tok: Any) -> None:
        if isinstance(tok, int):
            class_ids.add(int(tok))
            return
        s = str(tok).strip()
        if not s:
            return
        if s.isdigit():
            class_ids.add(int(s))
            return
        model_ids.add(s)
        low = s.lower()
        for prefix, cid in _known_prefix_to_class.items():
            if low.startswith(prefix) or f"_{prefix}" in low:
                class_ids.add(cid)

    if ace_models is None:
        return class_ids, model_ids
    if isinstance(ace_models, dict):
        for k, v in ace_models.items():
            _consume_token(k)
            if isinstance(v, dict) and "class_id" in v:
                try:
                    class_ids.add(int(v["class_id"]))
                except (TypeError, ValueError):
                    pass
            elif hasattr(v, "class_id"):
                try:
                    class_ids.add(int(getattr(v, "class_id")))
                except (TypeError, ValueError):
                    pass
    elif isinstance(ace_models, (list, tuple, set, frozenset)):
        for item in ace_models:
            _consume_token(item)
    return class_ids, model_ids
