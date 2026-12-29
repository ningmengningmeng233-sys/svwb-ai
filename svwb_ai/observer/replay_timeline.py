"""纯只读 `BattleRootMpo` 内存回放时间线扫描器与实时对局帧差分时间线。

特点：
- 严格纯外部只读（仅 `ReadProcessMemory` 双读校验），绝不写入游戏内存或注入 DLL；
- 支持从国服/国际服堆中直接反射读取 `BattleRootMpo`（`<BattleLogList>k__BackingField` / `<ActionLogs>k__BackingField`）；
- 同时支持基于 `RawBattleFrame` 实时差分自动生成逐回合中文动作时间线，确保任意客户端版本均可无感使用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import struct
import threading
import time
from typing import Any, Sequence

from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.observer.il2cpp_readonly import (
    Il2CppInspector,
    MemoryBackend,
    RawBattleFrame,
)

_ACTION_TYPE_MAP: dict[int, tuple[str, str]] = {
    1: ("play", "打出"),
    2: ("attack", "攻击"),
    3: ("evolve", "进化"),
    4: ("super_evolve", "超进化"),
    5: ("end_turn", "结束回合"),
    6: ("draw", "抽牌"),
    7: ("damage", "造成伤害"),
    8: ("fusion", "融合"),
}


@dataclass(frozen=True)
class ReplayTimelineEntry:
    """单条标准化只读对局回放时间线事件。"""

    seq: int
    turn: int
    actor: str  # "me" | "opp" | "system"
    action_type: str  # "play" | "attack" | "evolve" | "super_evolve" | "end_turn" | "damage" | "phase"
    card_id: int | None
    card_name_cn: str
    target_card_id: int | None
    target_name_cn: str
    me_hp: int
    opp_hp: int
    me_pp: int
    opp_pp: int
    summary_cn: str
    timestamp_ms: int
    source: str = "frame_diff"  # "battle_root_mpo" | "frame_diff"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReplayTimelineScanner:
    """纯只读 BattleRootMpo 内存回放扫描器 + 实时帧差分时间线聚合器。"""

    def __init__(
        self,
        *,
        normalizer: CardNormalizer | None = None,
        max_entries: int = 500,
    ) -> None:
        self._norm = normalizer or CardNormalizer.default()
        self._max_entries = max(32, int(max_entries))
        self._lock = threading.RLock()
        self._entries: list[ReplayTimelineEntry] = []
        self._next_seq: int = 1
        self._root_mpo_addr: int | None = None
        self._prev_frame: RawBattleFrame | None = None
        self._prev_me_played: int = 0
        self._prev_opp_played: int = 0
        self._prev_me_evolved: set[int] = set()
        self._prev_opp_evolved: set[int] = set()
        self._last_turn: int = -1
        self._last_phase: str = ""

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._next_seq = 1
            self._root_mpo_addr = None
            self._prev_frame = None
            self._prev_me_played = 0
            self._prev_opp_played = 0
            self._prev_me_evolved.clear()
            self._prev_opp_evolved.clear()
            self._last_turn = -1
            self._last_phase = ""

    def _append_locked(self, entry: ReplayTimelineEntry) -> None:
        self._entries.append(entry)
        if len(self._entries) > self._max_entries:
            del self._entries[: len(self._entries) - self._max_entries]

    def _make_entry_locked(
        self,
        *,
        turn: int,
        actor: str,
        action_type: str,
        card_id: int | None,
        target_card_id: int | None,
        me_hp: int,
        opp_hp: int,
        me_pp: int,
        opp_pp: int,
        summary_cn: str,
        timestamp_ms: int,
        source: str,
    ) -> ReplayTimelineEntry:
        seq = self._next_seq
        self._next_seq += 1
        cname = self._norm.card_name_cn(int(card_id)) if card_id and int(card_id) > 0 else ""
        tname = self._norm.card_name_cn(int(target_card_id)) if target_card_id and int(target_card_id) > 0 else ""
        return ReplayTimelineEntry(
            seq=seq,
            turn=int(turn),
            actor=actor,
            action_type=action_type,
            card_id=int(card_id) if card_id and int(card_id) > 0 else None,
            card_name_cn=cname,
            target_card_id=int(target_card_id) if target_card_id and int(target_card_id) > 0 else None,
            target_name_cn=tname,
            me_hp=int(me_hp),
            opp_hp=int(opp_hp),
            me_pp=int(me_pp),
            opp_pp=int(opp_pp),
            summary_cn=summary_cn,
            timestamp_ms=int(timestamp_ms),
            source=source,
        )

    def scan_battle_root_mpo(
        self,
        backend: MemoryBackend,
        root_addr: int,
        *,
        inspector: Il2CppInspector | None = None,
    ) -> list[ReplayTimelineEntry]:
        """纯只读解析已定位的 `BattleRootMpo` 内存对象中的对局回放动作列表（含双读校验）。"""
        if not root_addr or not backend.is_alive():
            return []
        ins = inspector or Il2CppInspector(backend)
        if not (
            ins.instance_of(root_addr, "BattleRootMpo")
            or ins.instance_of(root_addr, "BattleReplayRootMpo")
            or ins.instance_of(root_addr, "BattleLogRootMpo")
        ):
            return []

        list_field = ""
        klass = backend.read_ptr(root_addr)
        if not klass:
            return []
        flds = ins.fields_for(klass)
        for cand in (
            "<BattleLogList>k__BackingField",
            "<ActionLogs>k__BackingField",
            "<TurnLogs>k__BackingField",
            "_battleLogList",
            "_actionLogs",
        ):
            if cand in flds:
                list_field = cand
                break
        if not list_field:
            return []

        now_ms = int(time.time() * 1000)

        def _read_checked_i32(
            item_addr: int,
            primary: str,
            fallback: str | None,
            checks: list[tuple[int, bytes]],
            *,
            register_check: bool = True,
        ) -> int | None:
            """单次读取 4 字节并同时用于解包与防撕裂二次回读校验，彻底消除 TOCTOU 窗口。"""
            for fname in (primary, fallback) if fallback else (primary,):
                slot = ins.member(item_addr, fname)
                if not slot:
                    continue
                raw = backend.read_mem(slot, 4)
                if raw is None or len(raw) != 4:
                    continue
                if register_check:
                    checks.append((slot, raw))
                return int(struct.unpack("<i", raw)[0])
            return None

        def _parse_log_item(item_addr: int, checks: list[tuple[int, bytes]]) -> dict[str, Any] | None:
            turn_v = _read_checked_i32(item_addr, "<Turn>k__BackingField", "_turn", checks)
            act_v = _read_checked_i32(item_addr, "<ActionType>k__BackingField", "_actionType", checks)
            actor_v = _read_checked_i32(item_addr, "<ActorSide>k__BackingField", "_actorSide", checks)
            cid_v = _read_checked_i32(item_addr, "<CardId>k__BackingField", "_cardId", checks)
            tid_v = _read_checked_i32(item_addr, "<TargetCardId>k__BackingField", "_targetCardId", checks, register_check=False)
            me_hp_v = _read_checked_i32(item_addr, "<MeLife>k__BackingField", "_meLife", checks, register_check=False)
            opp_hp_v = _read_checked_i32(item_addr, "<OppLife>k__BackingField", "_oppLife", checks, register_check=False)
            me_pp_v = _read_checked_i32(item_addr, "<MePP>k__BackingField", "_mePP", checks, register_check=False)
            opp_pp_v = _read_checked_i32(item_addr, "<OppPP>k__BackingField", "_oppPP", checks, register_check=False)
            if act_v is None and cid_v is None:
                return None
            return {
                "turn": max(0, int(turn_v or 0)),
                "action_code": int(act_v or 1),
                "actor_side": int(actor_v or 0),
                "card_id": int(cid_v or 0),
                "target_card_id": int(tid_v or 0),
                "me_hp": int(me_hp_v if me_hp_v is not None else 20),
                "opp_hp": int(opp_hp_v if opp_hp_v is not None else 20),
                "me_pp": int(me_pp_v or 0),
                "opp_pp": int(opp_pp_v or 0),
            }

        raw_logs = ins.read_verified_object_list(
            root_addr,
            list_field,
            _parse_log_item,
            max_count=self._max_entries,
            max_capacity=max(64, self._max_entries * 2),
        )
        if raw_logs is None:
            return []

        with self._lock:
            self._root_mpo_addr = int(root_addr)
            self._entries.clear()
            self._next_seq = 1
            for row in raw_logs:
                act_type, act_cn = _ACTION_TYPE_MAP.get(row["action_code"], ("play", "操作"))
                actor = "me" if row["actor_side"] == 0 else ("opp" if row["actor_side"] == 1 else "system")
                actor_cn = "我方" if actor == "me" else ("对手" if actor == "opp" else "系统")
                cid = row["card_id"] or None
                tid = row["target_card_id"] or None
                cname = self._norm.card_name_cn(cid) if cid else ""
                tname = self._norm.card_name_cn(tid) if tid else ""
                if cname and tname:
                    summary = f"T{row['turn']} {actor_cn}{act_cn}【{cname}】→【{tname}】"
                elif cname:
                    summary = f"T{row['turn']} {actor_cn}{act_cn}【{cname}】"
                else:
                    summary = f"T{row['turn']} {actor_cn}{act_cn}"
                entry = self._make_entry_locked(
                    turn=row["turn"],
                    actor=actor,
                    action_type=act_type,
                    card_id=cid,
                    target_card_id=tid,
                    me_hp=row["me_hp"],
                    opp_hp=row["opp_hp"],
                    me_pp=row["me_pp"],
                    opp_pp=row["opp_pp"],
                    summary_cn=summary,
                    timestamp_ms=now_ms,
                    source="battle_root_mpo",
                )
                self._append_locked(entry)
            return list(self._entries)

    def try_sync_from_dynamic_reader(
        self,
        backend: MemoryBackend | None,
        dynamic_reader: Any,
        *,
        inspector: Il2CppInspector | None = None,
        max_scan_bytes: int = 32 * 1024 * 1024,
        timeout_sec: float = 0.25,
    ) -> list[ReplayTimelineEntry]:
        """在实机主循环中按需尝试通过 DynamicIl2CppReader 发现并读取存活的 BattleRootMpo 对象。"""
        if backend is None or not backend.is_alive():
            return []
        with self._lock:
            existing_root = self._root_mpo_addr
        if existing_root:
            res = self.scan_battle_root_mpo(backend, existing_root, inspector=inspector)
            if res:
                return res
            with self._lock:
                self._root_mpo_addr = None
        if dynamic_reader is None or not hasattr(dynamic_reader, "find_objects"):
            return []
        try:
            hits = dynamic_reader.find_objects(
                ("BattleRootMpo", "BattleReplayRootMpo", "BattleLogRootMpo"),
                max_scan_bytes=max_scan_bytes,
                deadline=time.monotonic() + max(0.05, float(timeout_sec)),
            )
        except Exception:
            return []
        for cname in ("BattleRootMpo", "BattleReplayRootMpo", "BattleLogRootMpo"):
            for addr in hits.get(cname) or ():
                res = self.scan_battle_root_mpo(backend, int(addr), inspector=inspector)
                if res:
                    return res
        return []

    def record_frame_diff(self, frame: RawBattleFrame) -> list[ReplayTimelineEntry]:
        """基于实时只读 RawBattleFrame 增量差分生成标准化中文动作时间线（若已挂接 BattleRootMpo 则避免重复追加）。"""
        with self._lock:
            # 换局重置
            if (frame.phase == "mulligan" and self._last_phase != "mulligan") or (
                frame.turn == 0 and self._last_turn > 0
            ):
                self.reset()

            if self._root_mpo_addr is not None:
                self._prev_frame = frame
                self._last_turn = max(0, int(frame.turn))
                self._last_phase = frame.phase
                return []

            added: list[ReplayTimelineEntry] = []
            turn = max(0, int(frame.turn))
            ts = int(frame.timestamp_ms or int(time.time() * 1000))

            if self._last_turn != turn or self._last_phase != frame.phase:
                if frame.phase in ("main", "opponent", "ended"):
                    phase_label = {
                        "main": f"T{turn} 我方回合开始（PP {frame.me.pp}/{frame.me.max_pp}）",
                        "opponent": f"T{turn} 对手回合开始（对手最大 PP {frame.opp.max_pp}）",
                        "ended": f"对局结束（我方 {frame.me.hp} 血 vs 对手 {frame.opp.hp} 血）",
                    }[frame.phase]
                    entry = self._make_entry_locked(
                        turn=turn,
                        actor="system",
                        action_type="phase",
                        card_id=None,
                        target_card_id=None,
                        me_hp=frame.me.hp,
                        opp_hp=frame.opp.hp,
                        me_pp=frame.me.pp,
                        opp_pp=frame.opp.pp,
                        summary_cn=phase_label,
                        timestamp_ms=ts,
                        source="frame_diff",
                    )
                    self._append_locked(entry)
                    added.append(entry)

            # 1. 新打出的卡牌
            for actor, side, prev_len_attr in (
                ("me", frame.me, "_prev_me_played"),
                ("opp", frame.opp, "_prev_opp_played"),
            ):
                prev_len = int(getattr(self, prev_len_attr))
                if len(side.played_card_ids) > prev_len:
                    new_ids = side.played_card_ids[prev_len:]
                    setattr(self, prev_len_attr, len(side.played_card_ids))
                    actor_cn = "我方" if actor == "me" else "对手"
                    for raw_cid in new_ids:
                        base_id, _ = self._norm.to_base_id(int(raw_cid), fallback_class_id=side.class_id)
                        cname = self._norm.card_name_cn(base_id)
                        entry = self._make_entry_locked(
                            turn=turn,
                            actor=actor,
                            action_type="play",
                            card_id=base_id,
                            target_card_id=None,
                            me_hp=frame.me.hp,
                            opp_hp=frame.opp.hp,
                            me_pp=frame.me.pp,
                            opp_pp=frame.opp.pp,
                            summary_cn=f"T{turn} {actor_cn}打出【{cname}】",
                            timestamp_ms=ts,
                            source="frame_diff",
                        )
                        self._append_locked(entry)
                        added.append(entry)

            # 2. 新进化 / 超进化随从
            for actor, side, seen_set in (
                ("me", frame.me, self._prev_me_evolved),
                ("opp", frame.opp, self._prev_opp_evolved),
            ):
                actor_cn = "我方" if actor == "me" else "对手"
                for fc in side.field:
                    if (fc.evolved or fc.super_evolved) and fc.unique_id not in seen_set:
                        seen_set.add(fc.unique_id)
                        base_id, _ = self._norm.to_base_id(int(fc.card_id), fallback_class_id=side.class_id)
                        cname = self._norm.card_name_cn(base_id)
                        atype = "super_evolve" if fc.super_evolved else "evolve"
                        acn = "超进化" if fc.super_evolved else "进化"
                        entry = self._make_entry_locked(
                            turn=turn,
                            actor=actor,
                            action_type=atype,
                            card_id=base_id,
                            target_card_id=None,
                            me_hp=frame.me.hp,
                            opp_hp=frame.opp.hp,
                            me_pp=frame.me.pp,
                            opp_pp=frame.opp.pp,
                            summary_cn=f"T{turn} {actor_cn}{acn}【{cname}】({fc.atk}/{fc.hp})",
                            timestamp_ms=ts,
                            source="frame_diff",
                        )
                        self._append_locked(entry)
                        added.append(entry)

            # 3. 血量变化事件（掉血/回血）
            if self._prev_frame is not None:
                d_me = frame.me.hp - self._prev_frame.me.hp
                d_opp = frame.opp.hp - self._prev_frame.opp.hp
                if d_opp < 0:
                    entry = self._make_entry_locked(
                        turn=turn,
                        actor="me",
                        action_type="damage",
                        card_id=None,
                        target_card_id=None,
                        me_hp=frame.me.hp,
                        opp_hp=frame.opp.hp,
                        me_pp=frame.me.pp,
                        opp_pp=frame.opp.pp,
                        summary_cn=f"T{turn} 对手主战者受到 {-d_opp} 点伤害（剩余 {frame.opp.hp} 血）",
                        timestamp_ms=ts,
                        source="frame_diff",
                    )
                    self._append_locked(entry)
                    added.append(entry)
                if d_me < 0:
                    entry = self._make_entry_locked(
                        turn=turn,
                        actor="opp",
                        action_type="damage",
                        card_id=None,
                        target_card_id=None,
                        me_hp=frame.me.hp,
                        opp_hp=frame.opp.hp,
                        me_pp=frame.me.pp,
                        opp_pp=frame.opp.pp,
                        summary_cn=f"T{turn} 我方主战者受到 {-d_me} 点伤害（剩余 {frame.me.hp} 血）",
                        timestamp_ms=ts,
                        source="frame_diff",
                    )
                    self._append_locked(entry)
                    added.append(entry)

            self._prev_frame = frame
            self._last_turn = turn
            self._last_phase = frame.phase
            return added

    def entries(self, *, limit: int = 120) -> list[ReplayTimelineEntry]:
        with self._lock:
            n = max(1, int(limit))
            return list(self._entries[-n:])

    def to_payload(self, *, limit: int = 120) -> dict[str, Any]:
        with self._lock:
            items = self._entries[-max(1, int(limit)) :]
            return {
                "ok": True,
                "source": "battle_root_mpo" if self._root_mpo_addr else "frame_diff",
                "battle_root_mpo_attached": bool(self._root_mpo_addr),
                "total_entries": len(self._entries),
                "entries": [e.to_dict() for e in items],
            }
