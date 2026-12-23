"""零 OCR 每日任务联合调度器：价值+胜率换任务排序、全职业卡组匹配、无限天梯队列、宝箱续打与熔断护栏。"""

from __future__ import annotations

import re
from typing import Any

from svwb_ai.missions.models import (
    AutopilotConfig,
    AutopilotDecision,
    AutopilotGuardState,
    AutopilotSummary,
    AutomationMode,
    ChestFarmHook,
    ChestFarmState,
    DeckCandidate,
    DefaultChestFarmHook,
    MissionCategory,
    MissionEvalItem,
    MissionItemStatus,
    MissionPlan,
    _extract_ace_identifiers,
)

CLASS_NAMES_CN: dict[int, str] = {
    0: "中立",
    1: "精灵",
    2: "皇家护卫",
    3: "巫师",
    4: "龙族",
    5: "梦魇",
    6: "主教",
    7: "超越者",
}

_CLASS_KEYWORDS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (1, ("精灵", "妖精", "forestcraft", "forest", "elf")),
    (2, ("皇家护卫", "皇家", "皇室", "swordcraft", "sword", "royal")),
    (3, ("巫师", "法师", "runecraft", "rune", "witch")),
    (4, ("龙族", "dragoncraft", "dragon")),
    (5, ("梦魇", "死灵", "吸血鬼", "abysscraft", "nightmare", "abyss", "shadow", "blood")),
    (6, ("主教", "havencraft", "haven", "bishop")),
    (7, ("超越者", "复仇者", "鱼丸", "portalcraft", "portal", "nemesis")),
)

_PARK_KEYWORDS = (
    "影之诗乐园",
    "乐园",
    "虚拟形象",
    "广场",
    "拍照",
    "换装",
    "好友",
    "avatar",
    "park",
    "plaza",
)

_NON_BATTLE_OTHER_KEYWORDS = (
    "购买卡包",
    "卡包",
    "买包",
    "双选",
    "大赛",
    "竞技场",
    "分解",
    "合成",
    "商店",
    "2pick",
    "take two",
    "take_two",
    "buypack",
    "buy_pack",
    "grand prix",
    "shop",
)

_SOLO_KEYWORDS = (
    "单人",
    "练习模式",
    "练习",
    "剧情",
    "电脑",
    "solo",
    "practice",
    "story",
)

_ROTATION_KEYWORDS = ("指定系列", "指定模式", "rotation")


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _detect_class_from_title(title: str) -> int | None:
    low = title.lower()
    for cid, kws in _CLASS_KEYWORDS:
        for kw in kws:
            if kw in low:
                # 避免“龙族”被误判到无关词，中文直接子串匹配，英文边界匹配
                if kw.isascii():
                    if re.search(rf"\b{re.escape(kw)}\b", low):
                        return cid
                else:
                    return cid
    # 单字“龙”仅在明确“使用龙/用龙/龙胜利”上下文触发，避免“沙龙”等干扰
    if re.search(r"(?:用|使用|以)龙(?:获胜|胜利|对战|完成|进行)", title):
        return 4
    return None


def _extract_flat_deck_cards(raw: Any) -> list[int]:
    """兼容 RawDeckInfo(order=平铺40张, cards=[(cid,cnt)]) 与普通列表/字典结构。"""
    order_raw = _get_field(raw, "order", "CardIdList", default=None)
    if isinstance(order_raw, (list, tuple)) and len(order_raw) > 0:
        flat_order = [
            int(c)
            for c in order_raw
            if (isinstance(c, int) and not isinstance(c, bool))
            or (isinstance(c, str) and c.strip().isdigit())
        ]
        if flat_order:
            return flat_order

    cards_raw = _get_field(raw, "cards", "CardList", default=[]) or []
    flat_cards: list[int] = []
    if isinstance(cards_raw, (list, tuple)):
        for entry in cards_raw:
            if isinstance(entry, (tuple, list)) and len(entry) == 2:
                cid = _to_int(entry[0], 0)
                cnt = max(0, _to_int(entry[1], 0))
                if cid > 0 and cnt > 0:
                    flat_cards.extend([cid] * cnt)
            elif isinstance(entry, dict):
                cid = _to_int(_get_field(entry, "card_id", "CardId", "id", default=0), 0)
                cnt = max(1, _to_int(_get_field(entry, "count", "NumberOfSheets", "qty", default=1), 1))
                if cid > 0:
                    flat_cards.extend([cid] * cnt)
            elif isinstance(entry, int) and not isinstance(entry, bool):
                flat_cards.append(int(entry))
            elif isinstance(entry, str) and entry.strip().isdigit():
                flat_cards.append(int(entry.strip()))
    return flat_cards


def _normalize_deck_candidate(
    raw: Any,
    ace_class_ids: set[int],
    ace_model_ids: set[str],
    ace_winrates: dict[int, float],
) -> DeckCandidate | None:
    if isinstance(raw, DeckCandidate):
        if int(raw.deck_format_id) == 127:
            return None
        is_ace = bool(
            raw.is_ace
            or (raw.ace_model_id and raw.ace_model_id in ace_model_ids)
            or (raw.class_id in ace_class_ids)
        )
        wr = float(raw.expected_winrate)
        if is_ace and wr == 0.50 and raw.class_id in ace_winrates:
            wr = float(ace_winrates[raw.class_id])
        return DeckCandidate(
            deck_id=raw.deck_id,
            name=raw.name,
            class_id=int(raw.class_id),
            deck_format_id=int(raw.deck_format_id),
            cards=list(raw.cards),
            is_own=bool(raw.is_own),
            is_ace=is_ace,
            ace_model_id=raw.ace_model_id,
            expected_winrate=wr,
            deck_code=raw.deck_code,
            slot_index=raw.slot_index,
        )

    deck_format_id = _to_int(_get_field(raw, "deck_format_id", "DeckFormatId", "format_id", default=0), 0)
    if deck_format_id == 127:
        return None
    deck_id = _get_field(raw, "deck_id", "DeckId", "id", default=0)
    name = str(_get_field(raw, "name", "DeckName", default=f"卡组#{deck_id}"))
    class_id = _to_int(_get_field(raw, "class_id", "ClassId", default=0), 0)
    cards = _extract_flat_deck_cards(raw)
    is_own = bool(_get_field(raw, "is_own", default=deck_format_id not in (90, 93)))
    ace_model_id = _get_field(raw, "ace_model_id", default=None)
    is_ace = bool(
        _get_field(raw, "is_ace", default=False)
        or (ace_model_id and str(ace_model_id) in ace_model_ids)
        or (class_id in ace_class_ids)
    )
    default_wr = ace_winrates.get(class_id, 0.50) if is_ace else 0.48
    expected_winrate = _to_float(_get_field(raw, "expected_winrate", "winrate", default=default_wr), default_wr)
    deck_code = str(_get_field(raw, "deck_code", default=""))
    slot_raw = _get_field(raw, "slot_index", "slot", default=None)
    slot_index = int(slot_raw) if isinstance(slot_raw, int) and not isinstance(slot_raw, bool) else None
    return DeckCandidate(
        deck_id=deck_id,
        name=name,
        class_id=class_id,
        deck_format_id=deck_format_id,
        cards=cards,
        is_own=is_own,
        is_ace=is_ace,
        ace_model_id=str(ace_model_id) if ace_model_id else None,
        expected_winrate=expected_winrate,
        deck_code=deck_code,
        slot_index=slot_index,
    )


class MissionScheduler:
    """零 OCR 每日任务价值+胜率联合调度器与托管安全风控核心。"""

    def __init__(
        self,
        config: AutopilotConfig | None = None,
        chest_hook: ChestFarmHook | None = None,
    ) -> None:
        self.config: AutopilotConfig = config or AutopilotConfig()
        self.chest_hook: ChestFarmHook = chest_hook or DefaultChestFarmHook()
        self.guard: AutopilotGuardState = AutopilotGuardState()
        self._last_owned_decks: list[DeckCandidate] = []
        self._last_ace_models: Any = None

    def reset_guard(self) -> None:
        """重置熔断器与连续失败计数（由人工确认后解锁）。"""
        self.guard = AutopilotGuardState()

    def record_emergency_stop(self, reason: str = "触发 F12 全局急停，已立即暂停托管") -> AutopilotGuardState:
        self.guard.paused = True
        self.guard.emergency_stopped = True
        self.guard.tripped_breaker = "f12_estop"
        self.guard.pause_reason = reason
        return self.guard

    def record_match_result(self, won: bool, *, chest_opened: bool = False) -> AutopilotGuardState:
        """记录对局结果并检查 6 连败熔断与最大对局数停机。"""
        self.guard.games_played += 1
        self.guard.consecutive_read_failures = 0
        if won:
            self.guard.total_wins += 1
            self.guard.consecutive_losses = 0
        else:
            self.guard.total_losses += 1
            self.guard.consecutive_losses += 1

        if self.guard.consecutive_losses >= self.config.max_consecutive_losses:
            self.guard.paused = True
            self.guard.tripped_breaker = "consecutive_losses"
            self.guard.pause_reason = (
                f"触发连续失败熔断（连败 {self.guard.consecutive_losses}/"
                f"{self.config.max_consecutive_losses} 局），已自动暂停托管"
            )
        elif self.guard.games_played >= self.config.max_games:
            self.guard.paused = True
            self.guard.tripped_breaker = "max_games"
            self.guard.pause_reason = (
                f"已达到最大自动对局上限（{self.guard.games_played}/"
                f"{self.config.max_games}），已安全停机"
            )
        return self.guard

    def record_read_failure(self, reason: str) -> AutopilotGuardState:
        """记录连续读盘/反射失败，达到阈值即熔断暂停。"""
        self.guard.consecutive_read_failures += 1
        if self.guard.consecutive_read_failures >= self.config.max_consecutive_read_failures:
            self.guard.paused = True
            self.guard.tripped_breaker = "read_failures"
            self.guard.pause_reason = (
                f"连续 {self.guard.consecutive_read_failures} 次读取游戏内存失败"
                f"（{reason}），已安全熔断暂停托管"
            )
        return self.guard

    def record_unknown_popup(self, reason: str) -> AutopilotGuardState:
        """遇到未知弹窗或断线重连遮罩立即熔断暂停，零盲点。"""
        self.guard.unknown_popup_count += 1
        self.guard.paused = True
        self.guard.tripped_breaker = "unknown_popup"
        self.guard.pause_reason = f"检测到未知弹窗或异常界面（{reason}），已熔断暂停托管并停止点击"
        return self.guard

    def record_disconnect(self, reason: str = "连接已断开") -> AutopilotGuardState:
        """检测到网络断线/重连弹窗立即熔断暂停。"""
        self.guard.paused = True
        self.guard.tripped_breaker = "disconnect"
        self.guard.pause_reason = f"检测到游戏断线或重连状态（{reason}），已安全暂停托管"
        return self.guard

    def classify_mission(self, item: dict[str, Any] | Any) -> MissionEvalItem:
        """对单条 RawMissionItem 或 dict 进行零 OCR 分类、状态归一与奖励价值估值。"""
        mission_id = _to_int(_get_field(item, "mission_id", "MissionId", "id", default=0), 0)
        slot_index = _to_int(_get_field(item, "slot_index", "slot", default=0), 0)
        title = str(_get_field(item, "title", "mission_name", "name", "text", default=f"任务#{mission_id}")).strip()
        achieve_condition = _to_int(_get_field(item, "achieve_condition", "AchieveCondition", default=0), 0)
        progress = max(0, _to_int(_get_field(item, "progress", "ProgressCount", "current", default=0), 0))
        require = max(1, _to_int(_get_field(item, "require", "RequireCount", "target", default=1), 1))
        remaining = max(0, require - progress)

        reward_type = _to_int(_get_field(item, "reward_type", "RewardType", default=0), 0)
        reward_detail_id = _to_int(_get_field(item, "reward_detail_id", "RewardDetailId", default=0), 0)
        reward_number = max(0, _to_int(_get_field(item, "reward_number", "RewardNumber", "reward_amount", default=0), 0))
        can_reroll = bool(_get_field(item, "can_reroll", "rerollable", "change_enabled", default=False))
        is_limited = bool(_get_field(item, "is_limited", "IsLimited", default=False))

        raw_status_val = _get_field(item, "status", "MissionStatus", "raw_status", default=0)
        raw_status_int = _to_int(raw_status_val, 0) if not isinstance(raw_status_val, str) else 0
        claimable_flag = _get_field(item, "claimable", default=None)
        cleared_flag = _get_field(item, "clear", "cleared", default=None)

        status = self._resolve_status(
            raw_status_val=raw_status_val,
            claimable_flag=claimable_flag,
            cleared_flag=cleared_flag,
            progress=progress,
            require=require,
        )
        if status in (MissionItemStatus.CLAIMABLE, MissionItemStatus.CLEARED):
            remaining = 0

        reward_value_explicit = _get_field(item, "reward_value", "reward_value_score", default=None)
        if reward_value_explicit is not None:
            reward_value_score = _to_float(reward_value_explicit, 30.0)
        else:
            reward_value_score = self._estimate_reward_value(reward_type, reward_number, title)

        # 分类与职业/模式判定
        explicit_cat = _get_field(item, "category", default=None)
        explicit_cls = _get_field(item, "required_class_id", "class_id", default=None)
        required_class_id = _to_int(explicit_cls, 0) if explicit_cls is not None else None
        if required_class_id is not None and not (1 <= required_class_id <= 7):
            required_class_id = None

        category = self._resolve_category(
            explicit_cat=explicit_cat,
            title=title,
            achieve_condition=achieve_condition,
            explicit_class_id=required_class_id,
        )
        if required_class_id is None and category in (
            MissionCategory.BATTLE_CLASS_WIN,
            MissionCategory.BATTLE_PLAY_CARDS,
            MissionCategory.BATTLE_EVOLVE,
            MissionCategory.BATTLE_DRAW,
        ):
            detected_cls = _detect_class_from_title(title)
            if detected_cls is not None:
                required_class_id = detected_cls
                if category == MissionCategory.BATTLE_WIN:
                    category = MissionCategory.BATTLE_CLASS_WIN

        if category == MissionCategory.BATTLE_WIN and required_class_id is not None:
            category = MissionCategory.BATTLE_CLASS_WIN

        explicit_mode = _get_field(item, "required_mode", "mode", default=None)
        if explicit_mode:
            required_mode = str(explicit_mode)
        elif category in (MissionCategory.NON_BATTLE_PARK, MissionCategory.NON_BATTLE_OTHER, MissionCategory.UNKNOWN):
            required_mode = "manual"
        elif category == MissionCategory.SOLO_PRACTICE:
            required_mode = "solo"
        elif any(kw in title.lower() for kw in _ROTATION_KEYWORDS):
            required_mode = "rotation_ranked"
        else:
            required_mode = self.config.default_queue_mode

        needs_manual = status == MissionItemStatus.NEEDS_MANUAL
        manual_reason = ""
        if category in (MissionCategory.NON_BATTLE_PARK, MissionCategory.NON_BATTLE_OTHER, MissionCategory.UNKNOWN):
            needs_manual = True
            if status == MissionItemStatus.ACTIVE:
                status = MissionItemStatus.NEEDS_MANUAL
            if category == MissionCategory.NON_BATTLE_PARK:
                manual_reason = f"任务「{title}」属于影之诗乐园/社交玩法，已标记为需人工处理并跳过"
            elif category == MissionCategory.NON_BATTLE_OTHER:
                manual_reason = f"任务「{title}」属于买包/双选/大赛等非标准对战任务，已标记为需人工处理并跳过"
            else:
                manual_reason = f"未识别任务类型「{title}」，为防止误操作已标记人工处理"

        eval_item = MissionEvalItem(
            mission_id=mission_id,
            slot_index=slot_index,
            title=title,
            category=category,
            status=status,
            progress=progress,
            require=require,
            remaining=remaining,
            reward_type=reward_type,
            reward_detail_id=reward_detail_id,
            reward_number=reward_number,
            reward_value_score=reward_value_score,
            required_class_id=required_class_id,
            required_mode=required_mode,
            can_reroll=can_reroll,
            is_limited=is_limited,
            achieve_condition=achieve_condition,
            raw_status=raw_status_int,
            needs_manual=needs_manual,
            manual_reason=manual_reason,
        )
        self._score_reroll_priority(eval_item)
        return eval_item

    def build_plan(
        self,
        raw_missions: list[Any],
        owned_decks: list[Any],
        ace_models: Any,
        *,
        reroll_available: bool = True,
    ) -> MissionPlan:
        """结合账号卡组、王牌模型与奖励/胜率，生成联合换任务+出战+领奖计划。"""
        ace_class_ids, ace_model_ids = _extract_ace_identifiers(ace_models)
        decks: list[DeckCandidate] = []
        for raw_deck in owned_decks or []:
            cand = _normalize_deck_candidate(raw_deck, ace_class_ids, ace_model_ids, self.config.ace_winrates)
            if cand is not None:
                decks.append(cand)
        self._last_owned_decks = list(decks)
        self._last_ace_models = ace_models

        evaluated: list[MissionEvalItem] = []
        for idx, raw_m in enumerate(raw_missions or []):
            ev = self.classify_mission(raw_m)
            # 若上游未显式提供 slot_index，则按列表顺序补全槽位编号
            if _get_field(raw_m, "slot_index", "slot", default=None) is None:
                ev.slot_index = idx
            self._match_deck_and_rescore(ev, decks, ace_class_ids)
            evaluated.append(ev)

        claimable_items = [m for m in evaluated if m.status == MissionItemStatus.CLAIMABLE]
        cleared_items = [m for m in evaluated if m.status == MissionItemStatus.CLEARED]
        manual_items = [m for m in evaluated if m.status == MissionItemStatus.NEEDS_MANUAL]
        playable_items = [
            m
            for m in evaluated
            if m.status == MissionItemStatus.ACTIVE and not m.needs_manual and m.selected_deck is not None
        ]

        # 换任务候选：仅从 ACTIVE / NEEDS_MANUAL 且 can_reroll=True 的任务中择优
        reroll_candidate: MissionEvalItem | None = None
        if reroll_available:
            reroll_pool = [
                m
                for m in evaluated
                if m.can_reroll
                and m.status in (MissionItemStatus.ACTIVE, MissionItemStatus.NEEDS_MANUAL)
                and m.reroll_priority >= self.config.reroll_min_priority
            ]
            if reroll_pool:
                reroll_pool.sort(key=lambda m: (-m.reroll_priority, m.slot_index))
                reroll_candidate = reroll_pool[0]

        # 选出下一个最优先出战的任务：优先无限天梯（非 solo）、王牌模型卡组、剩余步数最少、同职业可一石多鸟
        next_playable: MissionEvalItem | None = None
        if playable_items:
            playable_items.sort(
                key=lambda m: (
                    0 if m.required_mode == self.config.default_queue_mode else 1,
                    0 if m.engine_mode == "ace_model" else 1,
                    -float(m.selected_deck.expected_winrate if m.selected_deck else 0.0),
                    m.remaining,
                    m.slot_index,
                )
            )
            next_playable = playable_items[0]

        all_auto_done = (len(claimable_items) == 0) and (len(playable_items) == 0)
        recommended_deck = (
            next_playable.selected_deck
            if next_playable is not None
            else self.chest_hook.select_chest_deck(decks, ace_models)
        )
        recommended_queue_mode = (
            next_playable.required_mode if next_playable is not None else self.config.default_queue_mode
        )

        notes: list[str] = []
        if reroll_candidate is not None:
            notes.append(f"建议免费更换槽位#{reroll_candidate.slot_index}「{reroll_candidate.title}」({reroll_candidate.reroll_reason})")
        if manual_items:
            notes.append(f"已跳过 {len(manual_items)} 个需人工处理任务")
        if all_auto_done:
            notes.append("当前所有可自动完成的每日任务已清空")

        return MissionPlan(
            items=evaluated,
            claimable_items=claimable_items,
            reroll_candidate=reroll_candidate,
            next_playable=next_playable,
            manual_items=manual_items,
            cleared_items=cleared_items,
            all_auto_done=all_auto_done,
            recommended_deck=recommended_deck,
            recommended_queue_mode=recommended_queue_mode,
            notes=notes,
        )

    def next_decision(
        self,
        plan: MissionPlan,
        chest_state: ChestFarmState | dict[str, Any] | Any | None = None,
    ) -> AutopilotDecision:
        """根据调度计划、宝箱状态与风控护栏输出下一步确定性动作。"""
        if self.guard.paused:
            return AutopilotDecision(
                action="stop_paused",
                reason_cn=self.guard.pause_reason or "托管已触发安全熔断暂停",
                should_continue=False,
            )

        cs = self.normalize_chest_state(chest_state)
        pending_chest_popup = bool(_get_field(chest_state, "chest_popup_open", "pending_chest", default=False))
        if pending_chest_popup:
            return AutopilotDecision(
                action="confirm_chest",
                reason_cn="检测到排位宝箱奖励弹窗，先核验并确认领箱",
                should_continue=True,
            )

        if plan.claimable_items:
            slots = [m.slot_index for m in plan.claimable_items]
            return AutopilotDecision(
                action="claim_mission",
                reason_cn=f"有 {len(plan.claimable_items)} 个任务已完成待领奖，优先领取任务奖励",
                mission=plan.claimable_items[0],
                claim_slots=slots,
                should_continue=True,
            )

        if plan.reroll_candidate is not None:
            rc = plan.reroll_candidate
            return AutopilotDecision(
                action="reroll_mission",
                reason_cn=f"优先免费更换高换价值任务「{rc.title}」（{rc.reroll_reason}）",
                mission=rc,
                reroll_slot=rc.slot_index,
                should_continue=True,
            )

        if plan.next_playable is not None:
            if self.guard.games_played >= self.config.max_games:
                return AutopilotDecision(
                    action="stop_done",
                    reason_cn=f"已达到最大自动对局数上限（{self.guard.games_played}/{self.config.max_games}），安全停机",
                    should_continue=False,
                )
            np_item = plan.next_playable
            deck = np_item.selected_deck
            mode = np_item.required_mode or self.config.default_queue_mode
            engine_cn = "王牌神经网络" if np_item.engine_mode == "ace_model" else "纯 Rust 搜索引擎"
            deck_name = deck.name if deck else "默认卡组"
            return AutopilotDecision(
                action="queue_match",
                reason_cn=f"使用「{deck_name}」（{engine_cn}）排 {mode} 完成任务「{np_item.title}」",
                mission=np_item,
                deck=deck,
                queue_mode=mode,
                engine_mode=np_item.engine_mode,
                should_continue=True,
            )

        # 所有可自动清任务已完成（或全部为人工任务）
        if self.config.automation_mode == AutomationMode.CONTINUE_CHEST_FARM or self.config.chest_farm.enabled:
            should_farm, farm_reason = self.chest_hook.should_continue(cs, self.guard, self.config)
            if should_farm:
                farm_deck = self.chest_hook.select_chest_deck(self._last_owned_decks, self._last_ace_models)
                if farm_deck is None:
                    return AutopilotDecision(
                        action="wait_manual",
                        reason_cn="每日任务已清完，但未找到可用于刷宝箱的卡组，请先同步大厅卡组",
                        should_continue=False,
                    )
                return AutopilotDecision(
                    action="farm_chest",
                    reason_cn=farm_reason,
                    deck=farm_deck,
                    queue_mode=self.config.chest_farm.preferred_queue_mode or self.config.default_queue_mode,
                    engine_mode="ace_model" if farm_deck.is_ace else "rust_search",
                    should_continue=True,
                )
            return AutopilotDecision(
                action="stop_done",
                reason_cn=farm_reason,
                should_continue=False,
            )

        # 清完即停模式
        if plan.manual_items and not plan.cleared_items and len(plan.manual_items) == len(plan.items):
            return AutopilotDecision(
                action="wait_manual",
                reason_cn=f"全部 {len(plan.manual_items)} 个任务均需人工处理（非对战或缺少对应职业卡组），已跳过停机",
                should_continue=False,
            )

        return AutopilotDecision(
            action="stop_done",
            reason_cn="所有可自动完成的每日任务已清完并领奖，按「清完即停」模式停机",
            should_continue=False,
        )

    def summary(
        self,
        plan: MissionPlan,
        chest_state: ChestFarmState | dict[str, Any] | Any | None = None,
    ) -> AutopilotSummary:
        """生成面向控制台与悬浮窗的结构化托管汇总。"""
        cs = self.normalize_chest_state(chest_state)
        dec = self.next_decision(plan, cs)
        active_auto = [
            m for m in plan.items if m.status == MissionItemStatus.ACTIVE and not m.needs_manual
        ]

        if self.guard.paused:
            status_code = "paused"
            headline = self.guard.pause_reason or "托管已暂停"
        elif not plan.items:
            status_code = "empty"
            headline = "暂无每日任务数据，请在大厅打开任务列表同步"
        elif dec.action == "farm_chest":
            status_code = "farming_chests"
            headline = dec.reason_cn
        elif dec.action == "wait_manual":
            status_code = "needs_manual_only"
            headline = dec.reason_cn
        elif dec.action == "stop_done":
            status_code = "done"
            headline = dec.reason_cn
        else:
            status_code = "running"
            headline = dec.reason_cn

        manual_hints = [
            m.manual_reason or f"任务「{m.title}」需人工处理"
            for m in plan.manual_items
        ]
        return AutopilotSummary(
            status_code=status_code,
            headline_cn=headline,
            automation_mode=self.config.automation_mode,
            total_missions=len(plan.items),
            cleared_count=len(plan.cleared_items),
            claimable_count=len(plan.claimable_items),
            active_auto_count=len(active_auto),
            needs_manual_count=len(plan.manual_items),
            games_played=self.guard.games_played,
            wins=self.guard.total_wins,
            losses=self.guard.total_losses,
            consecutive_losses=self.guard.consecutive_losses,
            chests_opened_today=cs.chests_opened_today,
            chest_daily_limit=self.config.chest_farm.chest_daily_limit,
            guard_paused=self.guard.paused,
            guard_reason=self.guard.pause_reason,
            next_action=dec.action,
            manual_hints=manual_hints,
        )

    @staticmethod
    def normalize_chest_state(
        chest_state: ChestFarmState | dict[str, Any] | Any | None,
    ) -> ChestFarmState:
        if chest_state is None:
            return ChestFarmState()
        if isinstance(chest_state, ChestFarmState):
            return chest_state
        campaign_active = bool(_get_field(chest_state, "campaign_active", default=False))
        reward_count = _to_int(_get_field(chest_state, "reward_count", default=0), 0)
        chests_opened_today = _to_int(
            _get_field(chest_state, "chests_opened_today", "opened_today", default=reward_count),
            reward_count,
        )
        return ChestFarmState(
            campaign_active=campaign_active,
            chests_opened_today=max(0, chests_opened_today),
            reward_count=max(0, reward_count),
            box_number_text=str(_get_field(chest_state, "box_number_text", default="")),
            daily_box_text=str(_get_field(chest_state, "daily_box_text", default="")),
            gold_box_text=str(_get_field(chest_state, "gold_box_text", default="")),
            games_farmed=_to_int(_get_field(chest_state, "games_farmed", default=0), 0),
            last_chest_opened=bool(_get_field(chest_state, "last_chest_opened", default=False)),
        )

    # ------------------------------------------------------------------
    # Internal classification & scoring helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_status(
        *,
        raw_status_val: Any,
        claimable_flag: Any,
        cleared_flag: Any,
        progress: int,
        require: int,
    ) -> MissionItemStatus:
        if isinstance(raw_status_val, MissionItemStatus):
            return raw_status_val
        if isinstance(raw_status_val, str):
            s = raw_status_val.strip().lower()
            if s in ("cleared", "claimed", "received", "done"):
                return MissionItemStatus.CLEARED
            if s in ("claimable", "ready", "completed", "complete"):
                return MissionItemStatus.CLAIMABLE
            if s in ("needs_manual", "manual"):
                return MissionItemStatus.NEEDS_MANUAL
            if s in ("skipped", "skip"):
                return MissionItemStatus.SKIPPED
        if claimable_flag is True:
            return MissionItemStatus.CLAIMABLE
        if cleared_flag is True and claimable_flag is not True:
            return MissionItemStatus.CLEARED
        if isinstance(raw_status_val, int):
            if raw_status_val in (3, 4):
                return MissionItemStatus.CLEARED
            if raw_status_val == 2:
                return MissionItemStatus.CLAIMABLE
        if require > 0 and progress >= require:
            return MissionItemStatus.CLAIMABLE
        return MissionItemStatus.ACTIVE

    @staticmethod
    def _estimate_reward_value(reward_type: int, reward_number: int, title: str) -> float:
        low = title.lower()
        if reward_number <= 0:
            return 30.0
        if reward_type in (3, 4, 5) or "卡包" in title or "pack" in low:
            return float(reward_number) * 100.0
        if reward_type == 2:
            return float(reward_number) * 0.4
        return float(reward_number)

    @staticmethod
    def _resolve_category(
        *,
        explicit_cat: Any,
        title: str,
        achieve_condition: int,
        explicit_class_id: int | None,
    ) -> MissionCategory:
        if isinstance(explicit_cat, MissionCategory):
            return explicit_cat
        if isinstance(explicit_cat, str) and explicit_cat.strip():
            try:
                return MissionCategory(explicit_cat.strip().lower())
            except ValueError:
                pass

        low = title.lower()
        if any(kw in low for kw in _PARK_KEYWORDS):
            return MissionCategory.NON_BATTLE_PARK
        if any(kw in low for kw in _NON_BATTLE_OTHER_KEYWORDS):
            return MissionCategory.NON_BATTLE_OTHER
        if any(kw in low for kw in _SOLO_KEYWORDS):
            return MissionCategory.SOLO_PRACTICE

        detected_cls = explicit_class_id or _detect_class_from_title(title)
        if any(kw in low for kw in ("进化", "超进化", "evolve")):
            return MissionCategory.BATTLE_EVOLVE
        if any(kw in low for kw in ("抽牌", "抽卡", "draw")):
            return MissionCategory.BATTLE_DRAW
        if any(kw in low for kw in ("使用", "随从", "法术", "护符", "play", "follower", "spell", "amulet")):
            return MissionCategory.BATTLE_PLAY_CARDS
        if detected_cls is not None and any(kw in low for kw in ("胜", "赢", "win", "victory", "对战")):
            return MissionCategory.BATTLE_CLASS_WIN
        if detected_cls is not None:
            return MissionCategory.BATTLE_CLASS_WIN
        if any(kw in low for kw in ("胜", "赢", "win", "victory", "对战", "ranked", "阶位")):
            return MissionCategory.BATTLE_WIN
        if achieve_condition > 0:
            # 未知 achieve_condition 且标题无任何对战线索，保守标记 UNKNOWN 交人工确认
            return MissionCategory.UNKNOWN
        return MissionCategory.UNKNOWN

    def _score_reroll_priority(
        self,
        item: MissionEvalItem,
        *,
        deck_winrate: float | None = None,
        has_deck: bool = True,
        is_ace_engine: bool = True,
    ) -> None:
        reasons: list[str] = []
        if item.category in (
            MissionCategory.NON_BATTLE_PARK,
            MissionCategory.NON_BATTLE_OTHER,
            MissionCategory.UNKNOWN,
        ):
            score = 100.0
            reasons.append("非对战或无法自动完成任务")
        elif not has_deck:
            score = 90.0
            reasons.append("缺少对应职业可用卡组")
        elif item.category == MissionCategory.SOLO_PRACTICE:
            score = 70.0
            reasons.append("单人练习模式耗时且非无限天梯")
        elif not is_ace_engine and self.config.reroll_non_ace_classes:
            wr = deck_winrate if deck_winrate is not None else 0.48
            score = 55.0 + max(0.0, (0.60 - wr) * 40.0)
            reasons.append(f"无王牌专精模型（预估胜率 {wr:.0%}）")
        else:
            score = 10.0

        # 耗时惩罚：需要胜场多或操作次数多
        if item.category in (MissionCategory.BATTLE_WIN, MissionCategory.BATTLE_CLASS_WIN, MissionCategory.SOLO_PRACTICE):
            time_pen = min(25.0, float(item.remaining) * 4.0)
        else:
            time_pen = min(15.0, float(item.remaining) * 0.5)
        if time_pen >= 12.0:
            reasons.append(f"剩余 {item.remaining} 次耗时较高")
        score += time_pen

        # 低奖励惩罚
        if 0.0 < item.reward_value_score < self.config.reroll_low_reward_threshold:
            low_pen = (self.config.reroll_low_reward_threshold - item.reward_value_score) * 0.5
            score += low_pen
            reasons.append(f"奖励价值偏低({item.reward_value_score:.0f})")

        item.reroll_priority = round(score, 2)
        item.reroll_reason = "；".join(reasons) if reasons else "主力高效对战任务"

    def _match_deck_and_rescore(
        self,
        item: MissionEvalItem,
        decks: list[DeckCandidate],
        ace_class_ids: set[int],
    ) -> None:
        if item.status in (MissionItemStatus.CLAIMABLE, MissionItemStatus.CLEARED, MissionItemStatus.SKIPPED):
            item.engine_mode = "none"
            return

        if item.category in (
            MissionCategory.NON_BATTLE_PARK,
            MissionCategory.NON_BATTLE_OTHER,
            MissionCategory.UNKNOWN,
        ):
            item.needs_manual = True
            item.status = MissionItemStatus.NEEDS_MANUAL
            item.engine_mode = "none"
            self._score_reroll_priority(item, has_deck=False, is_ace_engine=False)
            return

        # 匹配可用卡组
        if item.required_class_id is not None:
            class_decks = [d for d in decks if d.class_id == item.required_class_id]
            if not class_decks:
                cls_cn = CLASS_NAMES_CN.get(item.required_class_id, f"职业#{item.required_class_id}")
                item.needs_manual = True
                item.status = MissionItemStatus.NEEDS_MANUAL
                item.manual_reason = f"账号当前没有{cls_cn}可用卡组，无法自动打完「{item.title}」，已跳过"
                item.selected_deck = None
                item.engine_mode = "none"
                self._score_reroll_priority(item, has_deck=False, is_ace_engine=False)
                return
            chosen = self._pick_best_deck(class_decks, ace_class_ids)
        else:
            if not decks:
                item.needs_manual = True
                item.status = MissionItemStatus.NEEDS_MANUAL
                item.manual_reason = f"尚未缓存到任何可用卡组，无法执行「{item.title}」，请先进入大厅同步卡组"
                item.selected_deck = None
                item.engine_mode = "none"
                self._score_reroll_priority(item, has_deck=False, is_ace_engine=False)
                return
            chosen = self._pick_best_deck(decks, ace_class_ids)

        item.selected_deck = chosen
        is_ace = bool(chosen.is_ace or chosen.class_id in ace_class_ids)
        item.engine_mode = "ace_model" if is_ace else "rust_search"
        self._score_reroll_priority(
            item,
            deck_winrate=chosen.expected_winrate,
            has_deck=True,
            is_ace_engine=is_ace,
        )

    @staticmethod
    def _pick_best_deck(
        candidates: list[DeckCandidate],
        ace_class_ids: set[int],
    ) -> DeckCandidate:
        def _rank(d: DeckCandidate) -> tuple[int, int, float]:
            is_ace = 1 if (d.is_ace or d.class_id in ace_class_ids) else 0
            is_own = 1 if d.is_own else 0
            return (is_ace, is_own, float(d.expected_winrate))

        return max(candidates, key=_rank)
