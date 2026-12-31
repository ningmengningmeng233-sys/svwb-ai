"""全程事件记账状态机（MatchLedger）：帧差分增量、中途接入硬锁、契约 A 弹窗影子跟随与 JSONL 录像。"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from svwb_ai import swb_core
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.observer.il2cpp_readonly import (
    RawBattleFrame,
    RawFieldCard,
    RawPlayerSnapshot,
)
from svwb_ai.observer.opponent_hand import OpponentHandLedger
from svwb_ai.observer.replay_timeline import ReplayTimelineScanner

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class LedgerSnapshot:
    timestamp_ms: int
    turn: int
    phase: str
    mid_match_degraded: bool
    in_popup_shadow_mode: bool
    desync_need_cancel: bool
    desync_reason: str | None
    live_spec_dict: dict[str, Any]
    is_animating: bool = False


@dataclass
class _SideTracker:
    seen_board_uids: set[int] = field(default_factory=set)
    board_uid_to_card: dict[int, tuple[int, str]] = field(default_factory=dict)
    board_uid_born_turn: dict[int, int] = field(default_factory=dict)
    evolved_uids: set[int] = field(default_factory=set)
    hand_uid_to_card: dict[int, int] = field(default_factory=dict)
    hand_spellboost: dict[int, int] = field(default_factory=dict)
    deducted_uids: set[int] = field(default_factory=set)
    remaining_deck: list[int] = field(default_factory=list)
    entered: list[int] = field(default_factory=list)
    played: list[int] = field(default_factory=list)
    graveyard: list[int] = field(default_factory=list)
    destroyed_followers: list[int] = field(default_factory=list)
    destroyed_amulets: list[int] = field(default_factory=list)
    revealed: list[int] = field(default_factory=list)
    prev_played_len: int = 0
    prev_destroyed_len: int = 0
    prev_cemetery_count: int = 0
    last_turn_seen: int = -1
    cards_used_this_turn: list[int] = field(default_factory=list)


class MatchLedger:
    """将外部只读原始帧序列整理为精确完整的 `swb_core.live_build` 契约状态。"""

    def __init__(
        self,
        *,
        deck_list: list[int] | None = None,
        normalizer: CardNormalizer | None = None,
        replay_path: Path | None = None,
    ) -> None:
        self.normalizer = normalizer or CardNormalizer.default()
        self.replay_path = Path(replay_path) if replay_path is not None else None
        self._raw_deck_list = [int(c) for c in (deck_list or [])]

        self.mid_match_degraded: bool = False
        self.in_popup_shadow_mode: bool = False
        self.desync_need_cancel: bool = False
        self.desync_reason: str | None = None

        self._match_seen: bool = False
        self._last_turn: int = -1
        self._last_phase: str = ""
        self._me = _SideTracker()
        self._opp = _SideTracker()
        self._lock = threading.RLock()
        self._last_idle_live_spec: dict[str, Any] | None = None
        self._last_snapshot: LedgerSnapshot | None = None
        self._shadow_game: Any = None
        self.opp_hand_ledger = OpponentHandLedger(normalizer=self.normalizer)
        self.replay_timeline = ReplayTimelineScanner(normalizer=self.normalizer)

    def latest_snapshot(self) -> LedgerSnapshot | None:
        """线程安全只读访问最近一帧记账快照，供 HTTP 与多浮窗并发读取。"""
        with self._lock:
            return self._last_snapshot

    @classmethod
    def for_test(
        cls,
        *,
        mid_match_degraded: bool = False,
        in_popup_shadow_mode: bool = False,
        desync_need_cancel: bool = False,
        deck_list: list[int] | None = None,
        normalizer: CardNormalizer | None = None,
    ) -> MatchLedger:
        """供下游执行器与测试构造指定降级/弹窗状态的辅助构造函数。"""
        ledger = cls(deck_list=deck_list, normalizer=normalizer)
        ledger._match_seen = True
        ledger.mid_match_degraded = bool(mid_match_degraded)
        ledger.in_popup_shadow_mode = bool(in_popup_shadow_mode)
        ledger.desync_need_cancel = bool(desync_need_cancel)
        return ledger

    def _norm(self, raw_id: int, class_id: int) -> int:
        base_id, _ = self.normalizer.to_base_id(int(raw_id), fallback_class_id=class_id)
        return base_id

    def _card_type(self, base_id: int) -> str:
        info = self.normalizer.card_info(base_id)
        return str(info.get("card_type", "随从")) if info else "随从"

    def _fallback_follower(self, class_id: int) -> int:
        # 使用 CardNormalizer 职业降级占位（保证一定存在于 bundle 且为随从）
        base_id, _ = self.normalizer.to_base_id(-1, fallback_class_id=class_id)
        return base_id

    def _reset_match_state(self, me_class_id: int) -> None:
        self._me = _SideTracker()
        self._opp = _SideTracker()
        if self._raw_deck_list:
            self._me.remaining_deck = [
                self._norm(cid, me_class_id) for cid in self._raw_deck_list
            ]
        self._last_idle_live_spec = None
        self._shadow_game = None
        self.in_popup_shadow_mode = False
        self.desync_need_cancel = False
        self.desync_reason = None
        self.opp_hand_ledger.reset()
        self.replay_timeline.reset()

    def _is_fresh_mulligan(self, frame: RawBattleFrame) -> bool:
        return frame.phase == "mulligan" or (
            frame.turn == 0 and not frame.me.is_end_mulligan
        )

    def _update_match_lifecycle(self, frame: RawBattleFrame) -> None:
        fresh_mull = self._is_fresh_mulligan(frame)
        if not self._match_seen:
            self._match_seen = True
            self._reset_match_state(frame.me.class_id)
            self.mid_match_degraded = not fresh_mull
            if self.mid_match_degraded:
                _LOGGER.warning(
                    "对局中途接入感知（turn=%s, phase=%s），已置 mid_match_degraded=True 锁定自动出牌，直到下一局 Mulligan 自动解锁。",
                    frame.turn,
                    frame.phase,
                )
        elif (
            (frame.phase == "mulligan" and self._last_phase != "mulligan")
            or (frame.turn == 0 and self._last_turn > 0)
        ):
            self._reset_match_state(frame.me.class_id)
            self.mid_match_degraded = False

        self._last_turn = frame.turn
        self._last_phase = frame.phase

    def _consume_from_remaining_deck(self, tracker: _SideTracker, base_id: int) -> None:
        try:
            tracker.remaining_deck.remove(base_id)
        except ValueError:
            pass

    def _process_side(
        self,
        snap: RawPlayerSnapshot,
        tracker: _SideTracker,
        *,
        is_me: bool,
        turn: int,
    ) -> dict[str, Any]:
        cls_id = int(snap.class_id)
        if tracker.last_turn_seen != turn:
            tracker.cards_used_this_turn = []
            tracker.last_turn_seen = turn

        # 1. 处理已打出卡牌（用于推进 played 与统计施放法术触发的魔力增幅）
        spells_cast = 0
        norm_played = [self._norm(c, cls_id) for c in snap.played_card_ids]
        played_grew = len(norm_played) > tracker.prev_played_len
        if played_grew:
            new_played = norm_played[tracker.prev_played_len :]
            tracker.prev_played_len = len(norm_played)
            for cid in new_played:
                tracker.played.append(cid)
                tracker.cards_used_this_turn.append(cid)
                if not is_me and cid not in tracker.revealed:
                    tracker.revealed.append(cid)
                if self._card_type(cid) == "法术":
                    spells_cast += 1

        # 2. 处理手牌差分（若无 played_card_ids 列表，则从离手进入非场上的法术推断施放）
        current_hand_uids: dict[int, int] = {}
        current_field_uids = {fc.unique_id for fc in snap.field}
        for hc in snap.hand:
            if not is_me and not hc.is_open_opponent:
                continue
            base_cid = self._norm(hc.card_id, cls_id)
            current_hand_uids[hc.unique_id] = base_cid
            if is_me and hc.unique_id not in tracker.deducted_uids:
                tracker.deducted_uids.add(hc.unique_id)
                self._consume_from_remaining_deck(tracker, base_cid)

        if not played_grew and not snap.played_card_ids:
            for prev_uid, prev_cid in tracker.hand_uid_to_card.items():
                if (
                    prev_uid not in current_hand_uids
                    and prev_uid not in current_field_uids
                ):
                    tracker.played.append(prev_cid)
                    tracker.cards_used_this_turn.append(prev_cid)
                    if self._card_type(prev_cid) == "法术":
                        spells_cast += 1

        # 3. 逐张手牌维护 spellboost 与 LiveHand 契约
        hand_ids: list[int] = []
        hand_info: list[dict[str, Any]] = []
        next_spellboost: dict[int, int] = {}
        for hc in snap.hand:
            if not is_me and not hc.is_open_opponent:
                continue
            base_cid = current_hand_uids[hc.unique_id]
            hand_ids.append(base_cid)
            if is_me:
                was_in_hand = hc.unique_id in tracker.hand_uid_to_card
                prev_sb = tracker.hand_spellboost.get(hc.unique_id, 0)
                if hc.has_spellboost is False:
                    sb = 0
                else:
                    tracked_sb = prev_sb + (spells_cast if was_in_hand else 0)
                    sb = max(tracked_sb, int(hc.spellboost or 0))
                next_spellboost[hc.unique_id] = sb
                info_entry: dict[str, Any] = {
                    "spellboost": sb,
                    "fusion_used": bool(hc.fusion_used),
                }
                if hc.cost is not None:
                    info_entry["cost"] = max(0, int(hc.cost))
                hand_info.append(info_entry)

        tracker.hand_uid_to_card = current_hand_uids
        tracker.hand_spellboost = next_spellboost

        # 4. 场上实体与全程进场（entered -> cooperation）累加
        board_specs: list[dict[str, Any]] = []
        next_board_map: dict[int, tuple[int, str]] = {}
        for fc in snap.field:
            base_cid = self._norm(fc.card_id, cls_id)
            if is_me and fc.unique_id not in tracker.deducted_uids:
                tracker.deducted_uids.add(fc.unique_id)
                self._consume_from_remaining_deck(tracker, base_cid)
            if not is_me and base_cid not in tracker.revealed:
                tracker.revealed.append(base_cid)

            ctype = self._card_type(base_cid)
            kind = "amulet" if ctype == "护符" else "unit"
            if fc.unique_id not in tracker.seen_board_uids:
                tracker.seen_board_uids.add(fc.unique_id)
                if kind == "unit" and ctype == "随从":
                    tracker.entered.append(base_cid)
            if fc.unique_id not in tracker.board_uid_born_turn:
                tracker.board_uid_born_turn[fc.unique_id] = int(turn)
            next_board_map[fc.unique_id] = (base_cid, kind)

            if fc.evolved or fc.super_evolved:
                tracker.evolved_uids.add(fc.unique_id)

            born_this_turn = bool(fc.summoned_this_turn) or (
                tracker.board_uid_born_turn.get(fc.unique_id) == int(turn)
            )
            board_specs.append(
                self._format_board_card(
                    fc,
                    base_cid,
                    kind,
                    summoned_this_turn=born_this_turn,
                )
            )

        # 5. 已破坏随从 / 护符 & 墓场累加
        norm_destroyed = [self._norm(c, cls_id) for c in snap.destroyed_card_ids]
        if len(norm_destroyed) > tracker.prev_destroyed_len:
            new_dest = norm_destroyed[tracker.prev_destroyed_len :]
            tracker.prev_destroyed_len = len(norm_destroyed)
            for cid in new_dest:
                tracker.graveyard.append(cid)
                if self._card_type(cid) == "护符":
                    tracker.destroyed_amulets.append(cid)
                else:
                    tracker.destroyed_followers.append(cid)
        elif snap.cemetery_count > tracker.prev_cemetery_count:
            for prev_uid, (prev_cid, prev_kind) in tracker.board_uid_to_card.items():
                if prev_uid not in current_field_uids:
                    tracker.graveyard.append(prev_cid)
                    if prev_kind == "amulet":
                        tracker.destroyed_amulets.append(prev_cid)
                    else:
                        tracker.destroyed_followers.append(prev_cid)
        tracker.prev_cemetery_count = snap.cemetery_count
        tracker.board_uid_to_card = next_board_map

        # 若 MPO 提供的 Rally 高于当前观测到的 entered（例如 80ms 间隔内突进随从进场即换掉），补齐计数
        if snap.rally > len(tracker.entered):
            fb_unit = self._fallback_follower(cls_id)
            while len(tracker.entered) < snap.rally:
                tracker.entered.append(fb_unit)

        followers_evolved = max(
            int(snap.evolve_count),
            int(snap.manual_evolve_count),
            len(tracker.evolved_uids),
        )

        # 6. 构造精确对齐 swb_core.live_build 的 LiveSide
        side_dict: dict[str, Any] = {
            "class_id": cls_id,
            "hp": int(snap.hp),
            "max_hp": max(int(snap.max_hp), int(snap.hp), 1),
            "pp": max(0, int(snap.pp)),
            "max_pp": max(0, int(snap.max_pp)),
            "evo": max(0, int(snap.evo)),
            "super_evo": max(0, int(snap.super_evo)),
            "evolved_this_turn": bool(snap.is_evolved_this_turn),
            "cards_played_this_turn": max(
                int(snap.play_count), len(tracker.cards_used_this_turn)
            ),
            "cards_used_this_turn": list(tracker.cards_used_this_turn),
            "shadows": max(0, int(snap.cemetery_count)),
            "hand": hand_ids,
            "played": list(tracker.played),
            "entered": list(tracker.entered),
            "followers_evolved_this_match": followers_evolved,
            "destroyed_followers": list(tracker.destroyed_followers),
            "destroyed_amulets": list(tracker.destroyed_amulets),
            "graveyard": list(tracker.graveyard),
            "board": board_specs,
        }
        if snap.faiths:
            side_dict["faiths"] = list(snap.faiths)
        if is_me:
            side_dict["hand_info"] = hand_info
            deck_count = max(0, int(snap.deck_count))
            if self._raw_deck_list:
                rem = list(tracker.remaining_deck)
                if len(rem) > deck_count:
                    rem = rem[:deck_count]
                elif len(rem) < deck_count:
                    fb = self._fallback_follower(cls_id)
                    rem.extend([fb] * (deck_count - len(rem)))
                side_dict["deck"] = rem
                side_dict["deck_list"] = [
                    self._norm(c, cls_id) for c in self._raw_deck_list
                ]
            else:
                fb = self._fallback_follower(cls_id)
                side_dict["deck"] = [fb] * deck_count
        else:
            side_dict["hand_hidden"] = max(0, int(snap.hand_hidden))
            side_dict["deck_count"] = max(0, int(snap.deck_count))
            side_dict["revealed"] = list(tracker.revealed)

        return side_dict

    def _format_board_card(
        self,
        fc: RawFieldCard,
        base_cid: int,
        kind: str,
        *,
        summoned_this_turn: bool | None = None,
    ) -> dict[str, Any]:
        if kind == "amulet":
            return {
                "kind": "amulet",
                "card": base_cid,
                "countdown": fc.countdown,
                "activated": False,
                "earth_sigil_count": max(0, int(fc.stack)),
                "clue_count": max(0, int(fc.evidence)),
            }
        hp = max(1, int(fc.hp))
        max_hp = max(int(fc.max_hp or hp), hp, 1)
        unit: dict[str, Any] = {
            "kind": "unit",
            "card": base_cid,
            "atk": max(0, int(fc.atk)),
            "hp": hp,
            "max_hp": max_hp,
            "summoned_this_turn": bool(
                fc.summoned_this_turn if summoned_this_turn is None else summoned_this_turn
            ),
            "attacked": bool(fc.attacked),
            "evolved": bool(fc.evolved),
            "super_evolved": bool(fc.super_evolved),
        }
        _KW_TO_SWB_RT = {
            "storm": "疾驰",
            "疾驰": "疾驰",
            "rush": "突进",
            "突进": "突进",
            "ward": "守护",
            "守护": "守护",
            "bane": "必杀",
            "必杀": "必杀",
            "ambush": "潜行",
            "潜行": "潜行",
            "drain": "吸血",
            "吸血": "吸血",
            "barrier": "屏障",
            "屏障": "屏障",
            "intimidate": "威慑",
            "威慑": "威慑",
            "aura": "灵气",
            "灵气": "灵气",
            "cant_select": "灵气",
        }
        if fc.keywords:
            mapped_kw: list[str] = []
            for raw_k in fc.keywords:
                cn_k = _KW_TO_SWB_RT.get(str(raw_k).strip().lower()) or _KW_TO_SWB_RT.get(str(raw_k).strip())
                if cn_k and cn_k not in mapped_kw:
                    mapped_kw.append(cn_k)
            if mapped_kw:
                unit["kw"] = mapped_kw
        if fc.can_attack is not None:
            unit["can_attack"] = bool(fc.can_attack)
        if fc.leader_attack is not None:
            unit["leader_attack"] = bool(fc.leader_attack)
        return unit

    def _build_live_spec(
        self,
        frame: RawBattleFrame,
        me_dict: dict[str, Any],
        opp_dict: dict[str, Any],
    ) -> dict[str, Any]:
        is_mull = frame.phase == "mulligan"
        turn = 0 if is_mull else max(1, int(frame.turn))
        if is_mull:
            me_turns, opp_turns = 0, 0
        elif frame.first == 0:
            me_turns = max(1, (turn + 1) // 2)
            opp_turns = max(0, turn // 2)
        else:
            opp_turns = max(1, (turn + 1) // 2)
            me_turns = max(1, turn // 2)
        me_dict["turns_started"] = me_turns
        opp_dict["turns_started"] = opp_turns

        return {
            "turn": turn,
            "first": 0 if frame.first == 0 else 1,
            "phase": "mulligan" if is_mull else "main",
            "me": me_dict,
            "opp": opp_dict,
        }

    def step_shadow(self, action: int) -> bool:
        """契约 A 弹窗期间在影子 Game 上单步推进，非法或失步立即置 desync_need_cancel。"""
        if self._shadow_game is None:
            self.desync_need_cancel = True
            self.desync_reason = "影子引擎尚未建立"
            return False
        try:
            legal = self._shadow_game.legal_actions()
            if action not in legal:
                self.desync_need_cancel = True
                self.desync_reason = f"观测动作 {action} 不在影子合法动作集内"
                return False
            self._shadow_game.step(int(action))
            return True
        except Exception as exc:
            self.desync_need_cancel = True
            self.desync_reason = f"影子步进异常: {exc}"
            return False

    def _handle_popup_shadow(
        self, frame: RawBattleFrame, live_spec: dict[str, Any]
    ) -> None:
        if not frame.is_awaiting_choice:
            self.in_popup_shadow_mode = False
            self._shadow_game = None
            self.desync_need_cancel = False
            self.desync_reason = None
            self._last_idle_live_spec = copy.deepcopy(live_spec)
            return

        if not self.in_popup_shadow_mode:
            self.in_popup_shadow_mode = True
            self.desync_need_cancel = False
            self.desync_reason = None
            base_spec = self._last_idle_live_spec or live_spec
            try:
                self._shadow_game = swb_core.live_build(json.dumps(base_spec))
            except Exception as exc:
                self._shadow_game = None
                self.desync_need_cancel = True
                self.desync_reason = f"影子构建失败: {exc}"
                return

        if frame.observed_action is not None:
            self.step_shadow(int(frame.observed_action))

    def ingest_frame(self, frame: RawBattleFrame) -> LedgerSnapshot:
        """吞入一帧经防撕裂校验的 RawBattleFrame 并输出记账快照（线程安全）。"""
        with self._lock:
            self._update_match_lifecycle(frame)
            me_dict = self._process_side(
                frame.me, self._me, is_me=True, turn=frame.turn
            )
            opp_dict = self._process_side(
                frame.opp, self._opp, is_me=False, turn=frame.turn
            )
            live_spec = self._build_live_spec(frame, me_dict, opp_dict)
            self._handle_popup_shadow(frame, live_spec)

            snapshot = LedgerSnapshot(
                timestamp_ms=frame.timestamp_ms,
                turn=frame.turn,
                phase=frame.phase,
                mid_match_degraded=self.mid_match_degraded,
                in_popup_shadow_mode=self.in_popup_shadow_mode,
                desync_need_cancel=self.desync_need_cancel,
                desync_reason=self.desync_reason,
                live_spec_dict=live_spec,
                is_animating=bool(getattr(frame, "is_animating", False)),
            )
            self._last_snapshot = snapshot
            self.opp_hand_ledger.ingest_frame(frame)
            self.replay_timeline.record_frame_diff(frame)
            if self.replay_path is not None:
                self.append_jsonl(self.replay_path, snapshot)
            return snapshot

    def get_opponent_hand_summary(self) -> dict[str, Any]:
        """返回严格分层（known_cards / known_types / unknown）的对手手牌公开情报摘要。"""
        return self.opp_hand_ledger.snapshot()

    def get_replay_timeline_payload(self, *, limit: int = 120) -> dict[str, Any]:
        """返回纯只读对局回放时间线 JSON 载荷。"""
        return self.replay_timeline.to_payload(limit=limit)

    def append_jsonl(
        self, path: Path | None = None, snapshot: LedgerSnapshot | None = None
    ) -> Path:
        """追加写入一帧标准化对局录像到 .jsonl 文件。"""
        target = Path(path) if path is not None else self.replay_path
        if target is None:
            raise ValueError("未指定 replay_path")
        snap = snapshot or self._last_snapshot
        if snap is None:
            raise ValueError("尚无可用 LedgerSnapshot")
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_ms": snap.timestamp_ms,
            "turn": snap.turn,
            "phase": snap.phase,
            "mid_match_degraded": snap.mid_match_degraded,
            "in_popup_shadow_mode": snap.in_popup_shadow_mode,
            "desync_need_cancel": snap.desync_need_cancel,
            "desync_reason": snap.desync_reason,
            "live_spec": snap.live_spec_dict,
        }
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return target
