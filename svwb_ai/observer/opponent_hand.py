"""严格分层对手手牌推理账本（known_cards / known_types / unknown）。

合规与零暗牌红线：
- 严禁读取或猜测对手未公开手牌的底层内存 CardId / UniqueId；
- `known_cards` 仅来源于完全公开的游戏事件：回手（场上消失且未进破坏/非施法增墓而手牌净增）、
  客户端显式公开明牌（`is_open_opponent=True`）或公开入场衍生；
- `known_types` 仅来源于合法公开观测：开局换牌保留（`mulligan_kept`）、本回合抽牌（`topdeck`）、
  分回合统计对手施放法术触发的魔力增幅（`spellboost_count`）、融合手牌消耗（`fusion_target`）；
- 全程受 `threading.RLock()` 保护，支持 120ms 主线程写入与 HTTP 多线程并发只读安全访问。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import threading
from typing import Any, Literal

from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.observer.il2cpp_readonly import RawBattleFrame, RawPlayerSnapshot

HandSlotTier = Literal["known_card", "known_type", "unknown"]


@dataclass
class OpponentHandSlot:
    """对手单张手牌的公开情报槽位。"""

    slot_id: int
    tier: HandSlotTier = "unknown"
    card_id: int | None = None
    card_name_cn: str = ""
    cost: int | None = None
    source: str = "draw"  # "mulligan_kept" | "draw" | "bounce" | "open_reveal" | "fusion_target"
    drawn_turn: int = 0
    last_updated_turn: int = 0
    is_topdeck: bool = False
    spellboost_count: int = 0
    spellboost_by_turn: dict[int, int] = field(default_factory=dict)
    fusion_count: int = 0
    known_tags: list[str] = field(default_factory=list)
    open_uid: int | None = None

    def to_dict(self, current_turn: int) -> dict[str, Any]:
        age = max(0, int(current_turn) - int(self.drawn_turn))
        tags = list(self.known_tags)
        if self.spellboost_count > 0:
            sb_tag = f"增幅+{self.spellboost_count}"
            if sb_tag not in tags:
                tags.append(sb_tag)
        if self.fusion_count > 0:
            f_tag = f"融合×{self.fusion_count}"
            if f_tag not in tags:
                tags.append(f_tag)
        if self.is_topdeck and "本回合抽牌" not in tags:
            tags.append("本回合抽牌")
        return {
            "slot_id": self.slot_id,
            "tier": self.tier,
            "card_id": self.card_id if self.tier == "known_card" else None,
            "card_name_cn": self.card_name_cn if self.tier == "known_card" else "",
            "cost": self.cost,
            "source": self.source,
            "drawn_turn": self.drawn_turn,
            "age_turns": age,
            "is_topdeck": self.is_topdeck,
            "spellboost_count": self.spellboost_count,
            "spellboost_by_turn": {str(k): v for k, v in sorted(self.spellboost_by_turn.items())},
            "fusion_count": self.fusion_count,
            "tags": tags,
        }


class OpponentHandLedger:
    """严格区分公开明牌（known_cards）与推断属性（known_types）的线程安全对手手牌追踪器。"""

    def __init__(self, *, normalizer: CardNormalizer | None = None) -> None:
        self._norm = normalizer or CardNormalizer.default()
        self._lock = threading.RLock()
        self._next_slot_id: int = 1
        self._slots: list[OpponentHandSlot] = []
        self._initialized: bool = False
        self._current_turn: int = 0
        self._last_opp_turn_seen: int = -1
        self._last_phase: str = ""
        self._prev_hand_total: int = 0
        self._prev_played_len: int = 0
        self._prev_destroyed_len: int = 0
        self._prev_cemetery_count: int = 0
        self._prev_field_uids: dict[int, int] = {}
        self._mulligan_replaced_est: int = 2
        self._total_spells_cast_by_opp: int = 0
        self._spells_by_turn: dict[int, int] = {}

    @property
    def mulligan_replaced_est(self) -> int:
        with self._lock:
            return int(self._mulligan_replaced_est)

    def reset(self) -> None:
        with self._lock:
            self._next_slot_id = 1
            self._slots.clear()
            self._initialized = False
            self._current_turn = 0
            self._last_opp_turn_seen = -1
            self._last_phase = ""
            self._prev_hand_total = 0
            self._prev_played_len = 0
            self._prev_destroyed_len = 0
            self._prev_cemetery_count = 0
            self._prev_field_uids.clear()
            self._mulligan_replaced_est = 2
            self._total_spells_cast_by_opp = 0
            self._spells_by_turn.clear()

    def _alloc_slot(
        self,
        *,
        tier: HandSlotTier,
        source: str,
        drawn_turn: int,
        card_id: int | None = None,
        cost: int | None = None,
        is_topdeck: bool = False,
        tags: list[str] | None = None,
        open_uid: int | None = None,
    ) -> OpponentHandSlot:
        sid = self._next_slot_id
        self._next_slot_id += 1
        cid_clean = int(card_id) if (tier == "known_card" and card_id and int(card_id) > 0) else None
        name_cn = self._norm.card_name_cn(cid_clean) if cid_clean is not None else ""
        if cost is None and cid_clean is not None:
            info = self._norm.card_info(cid_clean)
            if info and info.get("cost") is not None:
                cost = int(info["cost"])
        return OpponentHandSlot(
            slot_id=sid,
            tier=tier,
            card_id=cid_clean,
            card_name_cn=name_cn,
            cost=cost,
            source=source,
            drawn_turn=int(drawn_turn),
            last_updated_turn=int(drawn_turn),
            is_topdeck=bool(is_topdeck),
            known_tags=list(tags or ()),
            open_uid=open_uid,
        )

    def _norm_id(self, raw_id: int, class_id: int) -> int:
        base_id, _ = self._norm.to_base_id(int(raw_id), fallback_class_id=int(class_id))
        return int(base_id)

    def _is_spell(self, base_id: int) -> bool:
        info = self._norm.card_info(base_id)
        return bool(info and str(info.get("card_type", "")) == "法术")

    def _total_hand_count(self, opp: RawPlayerSnapshot) -> int:
        open_cnt = sum(1 for c in opp.hand if c.is_open_opponent and c.card_id > 0)
        return max(0, open_cnt + max(0, int(opp.hand_hidden)))

    def ingest_frame(self, frame: RawBattleFrame) -> dict[str, Any]:
        """吞入单帧公开观测，更新对手手牌分层账本并返回只读摘要字典。"""
        with self._lock:
            opp = frame.opp
            turn = max(0, int(frame.turn))
            self._current_turn = turn
            total_hand = self._total_hand_count(opp)
            cls_id = int(opp.class_id)

            if turn != self._last_opp_turn_seen:
                for slot in self._slots:
                    slot.is_topdeck = False
                self._last_opp_turn_seen = turn

            open_cards = [c for c in opp.hand if c.is_open_opponent and c.card_id > 0]
            current_open_uids = {c.unique_id for c in open_cards}
            cur_field_uids = {fc.unique_id: self._norm_id(fc.card_id, cls_id) for fc in opp.field}

            # 初始首帧
            if not self._initialized:
                self._initialized = True
                src = "mulligan_kept" if frame.phase == "mulligan" or turn == 0 else "draw"
                base_tier: HandSlotTier = "known_type" if src == "mulligan_kept" else "unknown"
                base_tags = ["开局起手"] if src == "mulligan_kept" else []
                for hc in open_cards:
                    bcid = self._norm_id(hc.card_id, cls_id)
                    self._slots.append(
                        self._alloc_slot(
                            tier="known_card",
                            source="open_reveal",
                            drawn_turn=turn,
                            card_id=bcid,
                            cost=hc.cost,
                            tags=["公开明牌"],
                            open_uid=hc.unique_id,
                        )
                    )
                hidden_n = max(0, total_hand - len(self._slots))
                for _ in range(hidden_n):
                    self._slots.append(
                        self._alloc_slot(
                            tier=base_tier,
                            source=src,
                            drawn_turn=turn,
                            tags=list(base_tags),
                        )
                    )
                self._last_phase = frame.phase
                self._prev_hand_total = len(self._slots)
                self._prev_played_len = len(opp.played_card_ids)
                self._prev_destroyed_len = len(opp.destroyed_card_ids)
                self._prev_cemetery_count = int(opp.cemetery_count)
                self._prev_field_uids = cur_field_uids
                return self.snapshot()

            # 0. 开局换牌 -> 首回合过渡估算（公开手牌无法见对方具体换牌张数时，以规范 2 张期望更新，
            #    并将初始手牌标记为开局保留/换牌，严禁无依据全部标死为全留）
            if self._last_phase == "mulligan" and frame.phase != "mulligan":
                self._mulligan_replaced_est = 2

            # 1. 处理新打出的公开卡牌与分回合魔力增幅
            norm_played = [self._norm_id(c, cls_id) for c in opp.played_card_ids]
            new_played: list[int] = []
            if len(norm_played) > self._prev_played_len:
                new_played = norm_played[self._prev_played_len :]
                self._prev_played_len = len(norm_played)

            spells_this_frame = 0
            for played_cid in new_played:
                self._consume_played_card(played_cid)
                if self._is_spell(played_cid):
                    spells_this_frame += 1

            if spells_this_frame > 0:
                self._total_spells_cast_by_opp += spells_this_frame
                self._spells_by_turn[turn] = self._spells_by_turn.get(turn, 0) + spells_this_frame
                for slot in self._slots:
                    slot.spellboost_count += spells_this_frame
                    slot.spellboost_by_turn[turn] = slot.spellboost_by_turn.get(turn, 0) + spells_this_frame
                    if slot.tier == "unknown":
                        slot.tier = "known_type"
                    slot.last_updated_turn = turn

            # 2. 先清理已离手的客户端公开明牌（open_uid 不再存在于当前公开列表中）
            self._slots = [
                s for s in self._slots if (s.open_uid is None or s.open_uid in current_open_uids)
            ]

            # 3. 精准回手检测：排除本帧已破坏随从；即使本帧打了回手法术（法术自身进墓导致 cemetery_count +1），
            #    仅扣除本帧非施法新增墓地数后，仍准确识别被弹回手牌的随从为 known_card (bounce)！
            norm_dest = [self._norm_id(c, cls_id) for c in opp.destroyed_card_ids]
            new_dest_counts: Counter[int] = Counter()
            if len(norm_dest) > self._prev_destroyed_len:
                new_dest_counts = Counter(norm_dest[self._prev_destroyed_len :])
            cem_delta = max(0, int(opp.cemetery_count) - self._prev_cemetery_count)
            cem_non_spell = max(0, cem_delta - spells_this_frame)

            bounced_cids: list[int] = []
            disappeared = [
                (uid, cid)
                for uid, cid in self._prev_field_uids.items()
                if uid not in cur_field_uids
            ]
            if disappeared:
                rem_dest = Counter(new_dest_counts)
                non_dest_disappeared: list[int] = []
                for _uid, prev_cid in disappeared:
                    if rem_dest[prev_cid] > 0:
                        rem_dest[prev_cid] -= 1
                    else:
                        non_dest_disappeared.append(prev_cid)
                # 若无破坏列表（如仅靠墓地差分），按非施法墓地增量剔除已阵亡单位，剩余即为回手牌
                if not new_dest_counts and cem_non_spell > 0:
                    bounced_cids = non_dest_disappeared[cem_non_spell:]
                else:
                    bounced_cids = non_dest_disappeared

            # 4. 同步新增的显式公开明牌（is_open_opponent=True）
            existing_open_uids = {s.open_uid for s in self._slots if s.open_uid is not None}
            for hc in open_cards:
                if hc.unique_id not in existing_open_uids:
                    bcid = self._norm_id(hc.card_id, cls_id)
                    upgraded = False
                    if len(self._slots) >= total_hand:
                        for s in self._slots:
                            if s.tier != "known_card":
                                s.tier = "known_card"
                                s.card_id = bcid
                                s.card_name_cn = self._norm.card_name_cn(bcid)
                                s.cost = hc.cost
                                s.source = "open_reveal"
                                s.open_uid = hc.unique_id
                                if "公开明牌" not in s.known_tags:
                                    s.known_tags.append("公开明牌")
                                s.last_updated_turn = turn
                                upgraded = True
                                break
                    if not upgraded:
                        self._slots.append(
                            self._alloc_slot(
                                tier="known_card",
                                source="open_reveal",
                                drawn_turn=turn,
                                card_id=bcid,
                                cost=hc.cost,
                                is_topdeck=(not frame.is_my_turn),
                                tags=["公开明牌"],
                                open_uid=hc.unique_id,
                            )
                        )
                    existing_open_uids.add(hc.unique_id)

            # 5. 补齐手牌净增（优先记为回手明牌，其余记为新抽/本回合抽牌）
            delta = total_hand - len(self._slots)
            if delta > 0:
                for bcid in bounced_cids[:delta]:
                    self._slots.append(
                        self._alloc_slot(
                            tier="known_card",
                            source="bounce",
                            drawn_turn=turn,
                            card_id=bcid,
                            is_topdeck=False,
                            tags=["回手明牌"],
                        )
                    )
                rem_add = total_hand - len(self._slots)
                for _ in range(max(0, rem_add)):
                    is_td = (not frame.is_my_turn) and turn >= 1
                    self._slots.append(
                        self._alloc_slot(
                            tier="known_type" if is_td else "unknown",
                            source="draw",
                            drawn_turn=turn,
                            is_topdeck=is_td,
                        )
                    )
            elif delta < 0:
                drop_n = -delta
                is_likely_fusion = (
                    (not new_played)
                    and (cem_non_spell == 0)
                    and (not new_dest_counts)
                    and total_hand >= 1
                )
                for _ in range(drop_n):
                    if not self._slots:
                        break
                    idx_rm = next((i for i, s in enumerate(self._slots) if s.tier != "known_card"), 0)
                    self._slots.pop(idx_rm)
                if is_likely_fusion and self._slots:
                    host_slot = self._slots[0]
                    host_slot.fusion_count += drop_n
                    if host_slot.tier == "unknown":
                        host_slot.tier = "known_type"
                    if "融合目标" not in host_slot.known_tags:
                        host_slot.known_tags.append("融合目标")
                    host_slot.last_updated_turn = turn

            self._last_phase = frame.phase
            self._prev_hand_total = len(self._slots)
            self._prev_destroyed_len = len(opp.destroyed_card_ids)
            self._prev_cemetery_count = int(opp.cemetery_count)
            self._prev_field_uids = cur_field_uids
            return self.snapshot()

    def _consume_played_card(self, base_cid: int) -> None:
        for i, s in enumerate(self._slots):
            if s.tier == "known_card" and s.card_id == base_cid:
                self._slots.pop(i)
                return
        for i, s in enumerate(self._slots):
            if s.tier != "known_card":
                self._slots.pop(i)
                return
        if self._slots:
            self._slots.pop(0)

    def snapshot(self) -> dict[str, Any]:
        """返回严格分层、线程安全且 JSON 可序列化的对手手牌情报视图。"""
        with self._lock:
            known_cards: list[dict[str, Any]] = []
            known_types: list[dict[str, Any]] = []
            unknown_slots: list[dict[str, Any]] = []

            for s in self._slots:
                row = s.to_dict(self._current_turn)
                if s.tier == "known_card":
                    known_cards.append(row)
                elif s.tier == "known_type":
                    known_types.append(row)
                else:
                    unknown_slots.append(row)

            total = len(self._slots)
            parts: list[str] = [f"对手手牌 {total} 张"]
            if known_cards:
                names = "、".join(c["card_name_cn"] for c in known_cards[:3] if c["card_name_cn"])
                parts.append(f"明牌 {len(known_cards)} 张（{names}）" if names else f"明牌 {len(known_cards)} 张")
            if known_types:
                parts.append(f"特征追踪 {len(known_types)} 张")
            if unknown_slots:
                parts.append(f"未知 {len(unknown_slots)} 张")

            return {
                "turn": self._current_turn,
                "total_hand": total,
                "known_cards": known_cards,
                "known_types": known_types,
                "unknown_count": len(unknown_slots),
                "unknown_slots": unknown_slots,
                "mulligan_replaced_est": self._mulligan_replaced_est,
                "opp_spells_cast_total": self._total_spells_cast_by_opp,
                "opp_spells_by_turn": {str(k): v for k, v in sorted(self._spells_by_turn.items())},
                "summary_cn": " · ".join(parts),
            }
