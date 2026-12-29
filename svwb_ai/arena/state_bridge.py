"""SV AiRENA (Season 11 / Ver 1.11.0) OpenAPI <-> swb_core 状态与动作双向桥接器。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from svwb_ai import swb_core
from svwb_ai.arena.sync_arena import (
    DEFAULT_BUNDLE_PATH,
    load_bundle_cards,
    resolve_arena_class_id,
)
from svwb_ai.cards.master_sync import CardNormalizer

_LOGGER = logging.getLogger(__name__)

# swb_core action-112-v2 固定分段常量
ACTION_SIZE = 112
END_TURN = 0
PLAY_OFFSET = 1
ATTACK_OFFSET = 10
TARGETS_PER_ATTACKER = 6
EVOLVE_OFFSET = 40
CHOICE_OFFSET = 45
GRAVEYARD_PREV_PAGE = 61
GRAVEYARD_NEXT_PAGE = 62
GRAVEYARD_SLOT_OFFSET = 63
MODE_PLAY_OFFSET = 79
MAX_SPECIAL_MODES = 3
SUPER_EVOLVE_OFFSET = 106
USE_EXTRA_PP = 111

# kw.rs 接受的 9 个运行时随从关键词
VALID_RT_KEYWORDS: frozenset[str] = frozenset({
    "疾驰",
    "突进",
    "守护",
    "必杀",
    "潜行",
    "吸血",
    "屏障",
    "威慑",
    "灵气",
})

_ARENA_KW_STR_MAP: dict[str, str] = {
    "守護": "守护",
    "守护": "守护",
    "疾走": "疾驰",
    "疾驰": "疾驰",
    "突進": "突进",
    "突进": "突进",
    "必殺": "必杀",
    "必杀": "必杀",
    "毁灭": "必杀",
    "潜伏": "潜行",
    "潜行": "潜行",
    "ドレイン": "吸血",
    "吸血": "吸血",
    "虹吸": "吸血",
    "バリア": "屏障",
    "屏障": "屏障",
    "障壁": "屏障",
    "威圧": "威慑",
    "威慑": "威慑",
    "オーラ": "灵气",
    "灵气": "灵气",
    "光纹": "灵气",
    "光紋": "灵气",
    "无敌": "灵气",
}

_ARENA_KW_BIT_MAP: tuple[tuple[int, str], ...] = (
    (1, "守护"),
    (2, "疾驰"),
    (4, "突进"),
    (8, "必杀"),
    (16, "吸血"),
    (32, "屏障"),
    (128, "灵气"),
    (256, "威慑"),
    (512, "潜行"),
)

_STAT_SUFFIX_RE = re.compile(r"^(?P<name>.+?)\((?P<atk>-?\d+)/(?P<hp>-?\d+)\)$")
_PAREN_TRAIL_RE = re.compile(r"[（(](?P<extra>[^（）()]*)[）)]\s*$")
_MULLIGAN_COUNT_RE = re.compile(r"(\d+)\s*枚交換")
_MODE_INDEX_RE = re.compile(r"モード\s*(\d+)")
_TARGET_QUOTE_RE = re.compile(r"対象[：:]\s*(?P<side>敵|自陣|自分|相手)?(?:の)?『(?P<target>[^』]+)』")

_BUILTIN_JP_CARD_ALIASES: dict[str, int] = {
    "ウィンターハート・オーキス＆ツヴァイ": 11174110,
    "ウィンターハート・オーキス&ツヴァイ": 11174110,
    "紋章：ウィンターハート・オーキス＆ツヴァイ": 11174110,
    "纹章：凛冬之心·奥契丝&枷薇": 11174110,
    "キレイの女王・ピアシィ": 11114120,
    "聖夜の獄炎・ケルベロス": 11154120,
}


class UnsupportedArenaStateError(ValueError):
    """当观战帧或局面包含当前 bundle.json 未收录卡牌且开启 strict_cards 时抛出。"""


@dataclass(frozen=True)
class _BundleMeta:
    bundle_path: Path
    cards_by_id: dict[int, dict[str, Any]]
    emblem_ids: frozenset[str]
    emblem_by_source_card: dict[int, str]
    faith_source_cards: frozenset[int]
    faith_by_id: dict[str, int]
    clue_cards: frozenset[int]
    spellboost_cost_cards: frozenset[int]
    cn_name_to_id: dict[str, int]
    normalizer: CardNormalizer


@lru_cache(maxsize=4)
def _get_bundle_meta(bundle_path_str: str) -> _BundleMeta:
    bpath = Path(bundle_path_str)
    swb_core.load_bundle(str(bpath))
    raw = json.loads(bpath.read_text(encoding="utf-8"))
    cards_list = raw.get("cards", raw) if isinstance(raw, dict) else raw
    cards_by_id = {int(c["card_id"]): c for c in cards_list}

    emblem_ids: set[str] = set()
    emblem_by_src: dict[int, str] = {}
    if isinstance(raw, dict):
        for item in raw.get("emblem_defs") or []:
            edef = item[1] if isinstance(item, list) and len(item) == 2 else item
            if isinstance(edef, dict):
                eid = str(edef.get("emblem_id") or "")
                scid = edef.get("source_card_id")
                if eid:
                    emblem_ids.add(eid)
                    if scid is not None:
                        emblem_by_src.setdefault(int(scid), eid)

    faith_srcs: set[int] = set()
    faith_by_id: dict[str, int] = {}
    if isinstance(raw, dict):
        for item in raw.get("faith_defs") or []:
            fdef = item[1] if isinstance(item, list) and len(item) == 2 else item
            if isinstance(fdef, dict) and fdef.get("source_card_id") is not None:
                scid = int(fdef["source_card_id"])
                faith_srcs.add(scid)
                fid = str(fdef.get("faith_id") or fdef.get("id") or "").strip()
                if fid:
                    faith_by_id[fid] = scid

    clue_cards: set[int] = set()
    sb_cost_cards: set[int] = set()
    cn_name_to_id: dict[str, int] = {}
    for cid, c in cards_by_id.items():
        cname = str(c.get("name") or "").strip()
        if cname and (cname not in cn_name_to_id or cid < cn_name_to_id[cname]):
            cn_name_to_id[cname] = cid
        kws = set(c.get("keywords") or []) | set(c.get("ability_keywords") or []) | set(c.get("abilities") or [])
        if "证据" in kws or "证据" in str(c.get("tribe_name") or ""):
            clue_cards.add(cid)
        if "魔力增幅" in kws:
            sb_cost_cards.add(cid)

    for jp_alias, target_cid in _BUILTIN_JP_CARD_ALIASES.items():
        if target_cid in cards_by_id:
            cn_name_to_id.setdefault(jp_alias, target_cid)

    norm = CardNormalizer({"cards": {str(k): v for k, v in cards_by_id.items()}})
    return _BundleMeta(
        bundle_path=bpath,
        cards_by_id=cards_by_id,
        emblem_ids=frozenset(emblem_ids),
        emblem_by_source_card=emblem_by_src,
        faith_source_cards=frozenset(faith_srcs),
        faith_by_id=faith_by_id,
        clue_cards=frozenset(clue_cards),
        spellboost_cost_cards=frozenset(sb_cost_cards),
        cn_name_to_id=cn_name_to_id,
        normalizer=norm,
    )


def ensure_swb_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[int, dict[str, Any]]:
    """确保 swb_core 已加载 bundle.json 并返回 `{card_id: card_dict}`。"""
    return _get_bundle_meta(str(Path(bundle_path).resolve())).cards_by_id


@dataclass
class ReplayHistoryTracker:
    """跨帧追踪单场 Spectate 复盘中的当回合进化状态、额外能量点消耗与已打出法术/墓地。"""

    last_turn_count: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0})
    last_ep: dict[int, int] = field(default_factory=lambda: {0: 2, 1: 2})
    last_sep: dict[int, int] = field(default_factory=lambda: {0: 2, 1: 2})
    last_can_extra: dict[int, bool] = field(default_factory=lambda: {0: False, 1: False})
    evolved_this_turn: dict[int, bool] = field(default_factory=lambda: {0: False, 1: False})
    super_evolved_this_turn: dict[int, bool] = field(default_factory=lambda: {0: False, 1: False})
    evolved_this_match: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0})
    extra_pp_uses: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0})
    played_cards: dict[int, list[int]] = field(default_factory=lambda: {0: [], 1: []})
    played_spells: dict[int, list[int]] = field(default_factory=lambda: {0: [], 1: []})

    def observe_frame(
        self,
        frame: dict[str, Any],
        prev_frame: dict[str, Any] | None = None,
        log_entry: dict[str, Any] | None = None,
        bundle_cards: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        for seat, skey, hkey in ((0, "first", "firstHand"), (1, "second", "secondHand")):
            p = frame.get(skey) or {}
            tc = _as_int(p.get("turnCount"), 0)
            ep = _as_int(p.get("ep"), 0)
            sep = _as_int(p.get("sep"), 0)
            can_ex = bool(p.get("canUseExtraPp", False))

            if tc != self.last_turn_count[seat]:
                self.evolved_this_turn[seat] = False
                self.super_evolved_this_turn[seat] = False
                self.last_turn_count[seat] = tc
            else:
                if ep < self.last_ep[seat]:
                    self.evolved_this_turn[seat] = True
                    self.evolved_this_match[seat] += self.last_ep[seat] - ep
                if sep < self.last_sep[seat]:
                    self.evolved_this_turn[seat] = True
                    self.super_evolved_this_turn[seat] = True
                    self.evolved_this_match[seat] += self.last_sep[seat] - sep

            if self.last_can_extra[seat] and not can_ex and tc > 0:
                # 仅在确实消耗了 ExtraPP（而非回合切换重置）时累加
                if log_entry and _as_int(log_entry.get("seat"), -1) == seat:
                    if log_entry.get("actionType") == "move":
                        self.extra_pp_uses[seat] = min(2, self.extra_pp_uses[seat] + 1)

            self.last_ep[seat] = ep
            self.last_sep[seat] = sep
            self.last_can_extra[seat] = can_ex

            if prev_frame is not None and log_entry is not None:
                if _as_int(log_entry.get("seat"), -1) == seat and log_entry.get("actionType") == "move":
                    desc = str(log_entry.get("description") or "")
                    if "プレイ" in desc:
                        prev_cnt = Counter(
                            _as_int(c.get("cardId"), 0)
                            for c in (prev_frame.get(hkey) or [])
                            if isinstance(c, dict) and _as_int(c.get("cardId"), 0) > 0
                        )
                        cur_cnt = Counter(
                            _as_int(c.get("cardId"), 0)
                            for c in (frame.get(hkey) or [])
                            if isinstance(c, dict) and _as_int(c.get("cardId"), 0) > 0
                        )
                        diff = prev_cnt - cur_cnt
                        for cid, n in diff.items():
                            for _ in range(n):
                                self.played_cards[seat].append(cid)
                                if bundle_cards and (bundle_cards.get(cid) or {}).get("card_type") == "法术":
                                    self.played_spells[seat].append(cid)
                    elif "を超進化" in desc and not self.super_evolved_this_turn[seat]:
                        self.evolved_this_turn[seat] = True
                        self.super_evolved_this_turn[seat] = True
                        self.evolved_this_match[seat] += 1
                    elif "を進化" in desc and not self.evolved_this_turn[seat]:
                        self.evolved_this_turn[seat] = True
                        self.evolved_this_match[seat] += 1


def _as_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


_VANILLA_FOLLOWER_FALLBACK_ID = 10002120
_VANILLA_AMULET_FALLBACK_ID = 10911210


def _record_unknown_card(
    unknown_sink: dict[int, dict[str, Any]] | None,
    raw_cid: int,
    *,
    zone: str,
    class_id: int,
    fallback_id: int,
    raw_obj: dict[str, Any] | None = None,
) -> None:
    if unknown_sink is None or raw_cid <= 0:
        return
    entry = unknown_sink.get(raw_cid)
    if entry is None:
        card_ref = (raw_obj or {}).get("card") if isinstance(raw_obj, dict) else None
        name = ""
        if isinstance(card_ref, dict):
            name = str(card_ref.get("name") or "")
        elif isinstance(raw_obj, dict):
            name = str(raw_obj.get("name") or "")
        entry = {
            "card_id": int(raw_cid),
            "name": name,
            "class_id": int(class_id),
            "zone": zone,
            "fallback_id": int(fallback_id),
            "cost": (raw_obj or {}).get("cost") if isinstance(raw_obj, dict) else None,
            "attack": (raw_obj or {}).get("attack") if isinstance(raw_obj, dict) else None,
            "defense": (raw_obj or {}).get("defense") if isinstance(raw_obj, dict) else None,
            "count": 0,
        }
        unknown_sink[raw_cid] = entry
    entry["count"] = int(entry.get("count", 0)) + 1


def _normalize_card_id(
    raw_id: Any,
    class_id: int,
    meta: _BundleMeta,
    *,
    strict: bool,
    prefer_vanilla: bool = False,
    prefer_amulet_vanilla: bool = False,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
    zone: str = "other",
    raw_obj: dict[str, Any] | None = None,
) -> int:
    cid = _as_int(raw_id, 0)
    if cid in meta.cards_by_id:
        return cid
    base_id, exact = meta.normalizer.to_base_id(cid, fallback_class_id=class_id)
    if not exact and strict:
        raise UnsupportedArenaStateError(f"bundle.json 未收录卡牌 ID: {raw_id!r}")
    if not exact:
        if prefer_amulet_vanilla and _VANILLA_AMULET_FALLBACK_ID in meta.cards_by_id:
            _record_unknown_card(
                unknown_sink,
                cid,
                zone=zone,
                class_id=class_id,
                fallback_id=_VANILLA_AMULET_FALLBACK_ID,
                raw_obj=raw_obj,
            )
            return _VANILLA_AMULET_FALLBACK_ID
        if prefer_vanilla and _VANILLA_FOLLOWER_FALLBACK_ID in meta.cards_by_id:
            # 场上/手牌未知随从改用纯零技能中立白板（10002120）承接真实面板/词条，避免错误继承异职业技能
            _record_unknown_card(
                unknown_sink,
                cid,
                zone=zone,
                class_id=class_id,
                fallback_id=_VANILLA_FOLLOWER_FALLBACK_ID,
                raw_obj=raw_obj,
            )
            return _VANILLA_FOLLOWER_FALLBACK_ID
        _record_unknown_card(
            unknown_sink,
            cid,
            zone=zone,
            class_id=class_id,
            fallback_id=int(base_id),
            raw_obj=raw_obj,
        )
    if base_id not in meta.cards_by_id:
        raise UnsupportedArenaStateError(f"无法归一化卡牌 ID: {raw_id!r}")
    return int(base_id)


def _parse_arena_keywords(raw_kw: Any) -> tuple[list[str], bool, bool]:
    """解析 Arena 字符串或整数位掩码关键词 -> `(rt_keywords, ignores_ward, cant_attack)`。"""
    kws, ignores_ward, cant_attack, _ = _parse_arena_keywords_ex(raw_kw)
    return kws, ignores_ward, cant_attack


def _parse_arena_keywords_ex(raw_kw: Any) -> tuple[list[str], bool, bool, int]:
    """解析 Arena 字符串/整数/列表关键词 -> `(rt_keywords, ignores_ward, cant_attack, max_attacks)`。"""
    kws: set[str] = set()
    ignores_ward = False
    cant_attack = False
    max_attacks = 1

    if isinstance(raw_kw, int) and not isinstance(raw_kw, bool):
        bits = int(raw_kw)
        for mask_bit, rt_cn in _ARENA_KW_BIT_MAP:
            if bits & mask_bit:
                kws.add(rt_cn)
        if bits & 1024:
            ignores_ward = True
        if bits & 2048:
            max_attacks = max(max_attacks, 2)
        if bits & 4096:
            max_attacks = max(max_attacks, 3)
        if bits & 8192:
            cant_attack = True
    elif isinstance(raw_kw, str) and raw_kw.strip():
        s = raw_kw.strip()
        if s.isdigit():
            return _parse_arena_keywords_ex(int(s))
        for tok in re.split(r"[\s,、/|]+", s):
            if not tok:
                continue
            if tok.isdigit():
                sub_kws, sub_ig, sub_ca, sub_ma = _parse_arena_keywords_ex(int(tok))
                kws.update(sub_kws)
                ignores_ward = ignores_ward or sub_ig
                cant_attack = cant_attack or sub_ca
                max_attacks = max(max_attacks, sub_ma)
                continue
            if tok == "守護無視":
                ignores_ward = True
            elif tok == "攻撃不可":
                cant_attack = True
            elif tok in ("2回攻撃", "二回攻击", "2回攻击"):
                max_attacks = max(max_attacks, 2)
            elif tok in ("3回攻撃", "三回攻击", "3回攻击"):
                max_attacks = max(max_attacks, 3)
            elif tok in _ARENA_KW_STR_MAP:
                kws.add(_ARENA_KW_STR_MAP[tok])
    elif isinstance(raw_kw, (list, tuple, set)):
        for item in raw_kw:
            sub_kws, sub_ig, sub_ca, sub_ma = _parse_arena_keywords_ex(item)
            kws.update(sub_kws)
            ignores_ward = ignores_ward or sub_ig
            cant_attack = cant_attack or sub_ca
            max_attacks = max(max_attacks, sub_ma)

    ordered = sorted(k for k in kws if k in VALID_RT_KEYWORDS)
    return ordered, ignores_ward, cant_attack, max_attacks


def _extract_hand_granted_keywords(hc: dict[str, Any], cdef: dict[str, Any]) -> list[str]:
    """从手牌 DTO (`keywords` / `kwMod` / `grantedKeywords`) 提取新增赋予的运行时关键词。"""
    if cdef.get("card_type") != "随从":
        return []
    parsed: set[str] = set()
    for key in ("keywords", "kwMod", "grantedKeywords"):
        raw_val = hc.get(key)
        if raw_val is not None and raw_val != "" and raw_val != 0:
            kws, _, _ = _parse_arena_keywords(raw_val)
            parsed.update(kws)
    if not parsed:
        return []
    printed = {str(k) for k in (cdef.get("keywords") or []) if str(k) in VALID_RT_KEYWORDS}
    return sorted(k for k in parsed if k not in printed)


def _map_board_entry(
    raw_bc: dict[str, Any],
    class_id: int,
    meta: _BundleMeta,
    *,
    strict_cards: bool,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    card_ref = raw_bc.get("card")
    raw_cid = card_ref.get("cardId") if isinstance(card_ref, dict) else raw_bc.get("cardId")
    btype = str(raw_bc.get("type") or "").lower()
    cid = _normalize_card_id(
        raw_cid,
        class_id,
        meta,
        strict=strict_cards,
        prefer_vanilla=(btype == "follower"),
        prefer_amulet_vanilla=(btype == "amulet"),
        unknown_sink=unknown_sink,
        zone=f"board_{btype or 'unit'}",
        raw_obj=raw_bc,
    )
    cdef = meta.cards_by_id[cid]

    if btype == "amulet" or (btype != "follower" and cdef.get("card_type") != "随从"):
        stack = _as_int(raw_bc.get("stackCount"), 0)
        is_clue = cid in meta.clue_cards
        cd_raw = raw_bc.get("countdown")
        countdown = _as_int(cd_raw, 0) if cd_raw is not None else None
        return {
            "kind": "amulet",
            "card": cid,
            "countdown": countdown,
            "activated": bool(raw_bc.get("actedThisTurn") or raw_bc.get("usedThisTurn")),
            "earth_sigil_count": 0 if is_clue else max(0, stack),
            "clue_count": max(0, stack) if is_clue else 0,
        }

    kws, ignores_ward, kw_cant_atk, kw_max_attacks = _parse_arena_keywords_ex(raw_bc.get("keywords"))
    if raw_bc.get("tempStealth") and "潜行" not in kws:
        kws = sorted([*kws, "潜行"])

    base_atk = _as_int(raw_bc.get("attack"), _as_int(cdef.get("attack"), 0))
    temp_atk = _as_int(raw_bc.get("tempAtk"), 0)
    atk = max(0, base_atk + temp_atk)

    max_hp_raw = raw_bc.get("maxDefense")
    def_raw = raw_bc.get("defense")
    dmg_raw = raw_bc.get("damage")
    if def_raw is not None:
        hp = max(1, _as_int(def_raw, 1))
        max_hp = max(hp, _as_int(max_hp_raw, hp))
    else:
        max_hp = max(1, _as_int(max_hp_raw, _as_int(cdef.get("life"), 1)))
        hp = max(1, max_hp - max(0, _as_int(dmg_raw, 0)))

    attacks_done = _as_int(raw_bc.get("attacksThisTurn"), 0)
    max_attacks = max(kw_max_attacks, 2 if raw_bc.get("tempAttack2") else 1)
    attacks_remaining = max(0, max_attacks - attacks_done)
    attacked = attacks_remaining <= 0

    evolved = bool(raw_bc.get("isEvolved") or raw_bc.get("isSuperEvolved"))
    super_evolved = bool(raw_bc.get("isSuperEvolved"))
    cant_attack = bool(raw_bc.get("cantAttack")) or kw_cant_atk
    summoned_this_turn = bool(raw_bc.get("playedThisTurn", False))

    kw_removed: list[str] = []
    if raw_bc.get("abilitiesLost"):
        for pk in cdef.get("keywords") or []:
            if pk in VALID_RT_KEYWORDS and pk not in kws:
                kw_removed.append(pk)

    eff_kws = set(kws)
    if not raw_bc.get("abilitiesLost"):
        eff_kws |= {str(pk) for pk in (cdef.get("keywords") or [])}
    eff_kws -= set(kw_removed)
    has_storm = "疾驰" in eff_kws
    has_rush = "突进" in eff_kws
    if cant_attack or attacked:
        can_attack_flag = False
        leader_attack_flag = False
    elif summoned_this_turn:
        can_attack_flag = bool(has_storm or has_rush or evolved or super_evolved)
        leader_attack_flag = bool(has_storm)
    else:
        can_attack_flag = True
        leader_attack_flag = True

    unit_dict: dict[str, Any] = {
        "kind": "unit",
        "card": cid,
        "atk": atk,
        "hp": hp,
        "max_hp": max_hp,
        "summoned_this_turn": summoned_this_turn,
        "attacked": attacked,
        "attacks_remaining": attacks_remaining,
        "can_attack": can_attack_flag,
        "leader_attack": leader_attack_flag,
        "evolved": evolved,
        "super_evolved": super_evolved,
        "kw": kws,
        "kw_removed": kw_removed,
        "ignores_ward": ignores_ward,
    }
    if "屏障" in kws:
        unit_dict["barrier"] = 1
    return unit_dict


_DEFAULT_JP_CARD_NAMES_PATH = Path(__file__).resolve().parents[2] / "data" / "arena_jp_card_names.json"


@lru_cache(maxsize=2)
def _load_default_jp_card_names(path_str: str = str(_DEFAULT_JP_CARD_NAMES_PATH)) -> dict[str, int]:
    """加载离线 S11 日文卡名 -> cardId 映射表（缺失或损坏时静默回退为空表）。"""
    path = Path(path_str)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    mapping = raw.get("jp_to_id") if isinstance(raw, dict) else None
    if not isinstance(mapping, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in mapping.items():
        if isinstance(k, str) and k.strip():
            iv = _as_strict_int(v)
            if iv is not None and 10_000_000 <= iv <= 99_999_999:
                out[k.strip()] = iv
    return out


def _harvest_card_names_from_payload(payload: Any, dst: dict[str, int]) -> None:
    """从实时对局状态帧中增量采集可见卡牌的 `(name, cardId)` 映射，供纹章与动作描述反查。"""
    if isinstance(payload, dict):
        cid = _as_strict_int(payload.get("cardId"))
        if cid is None:
            cid = _as_strict_int(payload.get("card_id"))
        raw_name = payload.get("name") or payload.get("cardName")
        if cid is not None and 10_000_000 <= cid <= 99_999_999 and isinstance(raw_name, str):
            nm = raw_name.strip()
            if nm and nm not in dst:
                dst[nm] = cid
        for v in payload.values():
            if isinstance(v, (dict, list)):
                _harvest_card_names_from_payload(v, dst)
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, (dict, list)):
                _harvest_card_names_from_payload(item, dst)


def _parse_mulligan_option_id(option_id: str) -> list[int] | None:
    """解析 `swb_core` 换牌选项 ID -> 要重抽的手牌下标列表（升序 `0..3`）。

    支持：
    - Rust `swb_core` 原生 4-bit 位掩码 `mulligan:0`..`mulligan:15`（`bit i == 1` 表示更换第 `i` 张）；
    - 兼容字面 `mulligan:none` / `mulligan:`（全留 `[]`）及逗号索引 `mulligan:0,2`。
    """
    oid = str(option_id or "").strip()
    if not oid.startswith("mulligan:"):
        return None
    rest = oid.split(":", 1)[1].strip()
    if not rest or rest == "none":
        return []
    if "," in rest:
        indices: list[int] = []
        for tok in rest.split(","):
            tok_s = tok.strip()
            if not tok_s.isdigit():
                return None
            idx = int(tok_s)
            if not (0 <= idx < 4):
                return None
            if idx not in indices:
                indices.append(idx)
        return sorted(indices)
    if rest.isdigit():
        mask = int(rest)
        if 0 <= mask < 16:
            return [i for i in range(4) if (mask & (1 << i)) != 0]
    return None


def _map_crests(
    raw_crests: list[Any],
    meta: _BundleMeta,
    card_name_lookup: dict[str, int] | None,
    *,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
    zone: str = "crest",
    class_id: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    emblems: list[dict[str, Any]] = []
    faiths: list[dict[str, Any]] = []
    seen_emblems: set[str] = set()
    seen_faiths: set[int] = set()
    lookup = card_name_lookup or {}

    def _add_emblem(eid: str, cd: int | None) -> None:
        if eid in seen_emblems or (len(emblems) + len(faiths)) >= 5:
            return
        seen_emblems.add(eid)
        emblems.append({"id": eid, "countdown": cd})

    def _add_faith(scid: int, val: int) -> None:
        if scid in seen_faiths or (len(emblems) + len(faiths)) >= 5:
            return
        seen_faiths.add(scid)
        faiths.append({"id": int(scid), "value": val})

    for cr in raw_crests or []:
        if not isinstance(cr, dict):
            continue
        raw_name = str(cr.get("definition") or cr.get("name") or "").strip()
        if not raw_name:
            continue
        cd_raw = cr.get("countdown")
        countdown = _as_int(cd_raw, 0) if cd_raw is not None else None
        faith_val = _as_int(cr.get("faith"), 0)

        # 1. 直接匹配 emblem_id / faith_id（兼容半角 : 与全角 ： 前缀）
        cand_id = re.split(r"[:：]", raw_name, maxsplit=1)[-1].strip()
        if raw_name in meta.emblem_ids:
            _add_emblem(raw_name, countdown)
            continue
        if cand_id in meta.emblem_ids:
            _add_emblem(cand_id, countdown)
            continue
        if f"winterfest_{cand_id}" in meta.emblem_ids:
            _add_emblem(f"winterfest_{cand_id}", countdown)
            continue
        if raw_name in meta.faith_by_id:
            _add_faith(meta.faith_by_id[raw_name], faith_val)
            continue
        if cand_id in meta.faith_by_id:
            _add_faith(meta.faith_by_id[cand_id], faith_val)
            continue

        # 2. 通过日文/中文源卡名或显式 sourceCardId 反查 source_card_id
        stripped_name = raw_name
        for pfx in (
            "クレスト：",
            "クレスト:",
            "紋章：",
            "纹章：",
            "紋章:",
            "纹章:",
            "Crest：",
            "Crest:",
            "信仰：",
            "信仰:",
            "Faith：",
            "Faith:",
        ):
            if stripped_name.startswith(pfx):
                stripped_name = stripped_name[len(pfx) :].strip()
                break
        src_cid = (
            lookup.get(raw_name)
            or lookup.get(cand_id)
            or lookup.get(stripped_name)
            or meta.cn_name_to_id.get(raw_name)
            or meta.cn_name_to_id.get(stripped_name)
        )
        if src_cid is None:
            raw_scid = cr.get("sourceCardId") if cr.get("sourceCardId") is not None else cr.get("cardId")
            if raw_scid is not None:
                src_cid = _as_int(raw_scid, 0) or None
        if src_cid is not None:
            if src_cid in meta.faith_source_cards:
                _add_faith(int(src_cid), faith_val)
                continue
            emb_id = meta.emblem_by_source_card.get(int(src_cid))
            if emb_id:
                _add_emblem(emb_id, countdown)
                continue

        # 3. 未匹配纹章上报至 unknown_sink（确定性 blake2b 哈希，跨进程零漂移）
        if unknown_sink is not None:
            det_hash = int.from_bytes(hashlib.blake2b(raw_name.encode("utf-8"), digest_size=4).digest(), "little")
            unk_cid = int(src_cid) if src_cid and src_cid > 0 else (900_000_000 + (det_hash % 99_999_999))
            _record_unknown_card(
                unknown_sink,
                unk_cid,
                zone=zone,
                class_id=class_id,
                fallback_id=0,
                raw_obj={"name": raw_name, **cr},
            )

    return emblems, faiths


def _approximate_remaining_deck(
    initial_deck: list[int],
    consumed_ids: list[int],
    target_deck_count: int,
) -> list[int]:
    """由 40 张初始牌表减去可见手牌/场面/墓地/已打出牌，对齐至 target_deck_count。"""
    rem_counter = Counter(initial_deck)
    for cid in consumed_ids:
        if rem_counter[cid] > 0:
            rem_counter[cid] -= 1
    rem: list[int] = []
    for cid, cnt in sorted(rem_counter.items()):
        if cnt > 0:
            rem.extend([cid] * cnt)
    want = max(0, int(target_deck_count))
    if len(rem) > want:
        rem = rem[:want]
    elif len(rem) < want and initial_deck:
        pad_pool = sorted(initial_deck)
        idx = 0
        while len(rem) < want:
            rem.append(pad_pool[idx % len(pad_pool)])
            idx += 1
    return sorted(rem)


def build_card_name_lookup_from_spectate(
    spectate_resp: dict[str, Any],
    *,
    extra_lookup: dict[str, int] | None = None,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
) -> dict[str, int]:
    """从单场或全局词表提取 `{日文/中文卡名: card_id}` 映射。"""
    meta = _get_bundle_meta(str(Path(bundle_path).resolve()))
    out: dict[str, int] = dict(meta.cn_name_to_id)
    if extra_lookup:
        out.update(extra_lookup)

    for fr in spectate_resp.get("replayFrames") or []:
        if not isinstance(fr, dict):
            continue
        for hk in ("firstHand", "secondHand"):
            for hc in fr.get(hk) or []:
                if isinstance(hc, dict) and hc.get("name") and hc.get("cardId"):
                    out[str(hc["name"]).strip()] = _as_int(hc["cardId"])
        for sk in ("first", "second"):
            p = fr.get(sk) or {}
            for bc in p.get("board") or []:
                if isinstance(bc, dict) and bc.get("name") and bc.get("cardId"):
                    out[str(bc["name"]).strip()] = _as_int(bc["cardId"])
    return out


def spectate_frame_to_live_spec(
    frame: dict[str, Any],
    seat: int,
    first_deck: list[int],
    second_deck: list[int],
    first_class: int,
    second_class: int,
    *,
    card_name_lookup: dict[str, int] | None = None,
    history: ReplayHistoryTracker | None = None,
    reveal_opponent_hand: bool = True,
    strict_cards: bool = True,
    seed: int = 0,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """将 `SpectateFrameDto` 映射为 `swb_core.live_build` 接受的 `LiveSpec` dict（`seat` 为当前行动视角 0/1）。"""
    if seat not in (0, 1):
        raise ValueError(f"seat 必须为 0 或 1，收到: {seat!r}")
    meta = _get_bundle_meta(str(Path(bundle_path).resolve()))

    norm_first_deck = [
        _normalize_card_id(c, first_class, meta, strict=strict_cards, unknown_sink=unknown_sink, zone="spectate_first_deck")
        for c in first_deck
    ]
    norm_second_deck = [
        _normalize_card_id(c, second_class, meta, strict=strict_cards, unknown_sink=unknown_sink, zone="spectate_second_deck")
        for c in second_deck
    ]

    raw_phase = str(frame.get("phase") or "playing").lower()
    is_mulligan = raw_phase.startswith("mulligan")
    swb_phase = "mulligan" if is_mulligan else "main"

    def _build_side(side_seat: int, is_viewer: bool) -> dict[str, Any]:
        skey = "first" if side_seat == 0 else "second"
        hkey = "firstHand" if side_seat == 0 else "secondHand"
        cls_id = int(first_class if side_seat == 0 else second_class)
        init_deck = norm_first_deck if side_seat == 0 else norm_second_deck

        p = frame.get(skey) or {}
        raw_hand = frame.get(hkey)

        hand_ids: list[int] = []
        hand_info: list[dict[str, Any]] = []
        if isinstance(raw_hand, list) and (is_viewer or reveal_opponent_hand):
            for hc in raw_hand[:9]:
                if not isinstance(hc, dict):
                    continue
                cid = _normalize_card_id(
                    hc.get("cardId"),
                    cls_id,
                    meta,
                    strict=strict_cards,
                    unknown_sink=unknown_sink,
                    zone="spectate_hand",
                    raw_obj=hc,
                )
                hand_ids.append(cid)
                info: dict[str, Any] = {
                    "spellboost": max(0, _as_int(hc.get("boosts"), 0)),
                    "fusion_used": bool(hc.get("fusedThisTurn", False)),
                }
                if hc.get("cost") is not None:
                    info["cost"] = max(0, _as_int(hc.get("cost"), 0))
                granted_kw = _extract_hand_granted_keywords(hc, meta.cards_by_id[cid])
                if granted_kw:
                    info["kw"] = granted_kw
                hand_info.append(info)
            if is_mulligan and is_viewer and len(hand_ids) > 4:
                hand_ids = hand_ids[:4]
                hand_info = hand_info[:4]

        pub_hand_count = max(0, _as_int(p.get("handCount"), len(hand_ids)))
        hand_hidden = 0 if is_viewer else max(0, pub_hand_count - len(hand_ids))

        board_entries = [
            _map_board_entry(bc, cls_id, meta, strict_cards=strict_cards, unknown_sink=unknown_sink)
            for bc in (p.get("board") or [])[:5]
            if isinstance(bc, dict)
        ]

        destroyed_raw = [
            _normalize_card_id(cid, cls_id, meta, strict=strict_cards, unknown_sink=unknown_sink, zone="spectate_destroyed")
            for cid in (p.get("destroyedFollowerCardIds") or [])
        ]
        destroyed_followers = [
            cid for cid in destroyed_raw if (meta.cards_by_id.get(cid) or {}).get("card_type") == "随从"
        ]
        destroyed_amulets = [
            cid for cid in destroyed_raw if (meta.cards_by_id.get(cid) or {}).get("card_type") == "护符"
        ]
        played_spells = list(history.played_spells[side_seat]) if history is not None else []
        played_all = list(history.played_cards[side_seat]) if history is not None else []

        graveyard_ids = list(destroyed_raw) + [
            cid for cid in played_spells if cid in meta.cards_by_id
        ]
        shadows = max(len(graveyard_ids), _as_int(p.get("graveyardCount"), 0))

        # 构造满足 rally (cooperation) 计数的 entered 列表（swb-core 2.2.0 严格校验 entered 仅含随从）
        board_follower_ids = [
            b["card"]
            for b in board_entries
            if b["kind"] == "unit" and (meta.cards_by_id.get(b["card"]) or {}).get("card_type") == "随从"
        ]
        entered_ids = list(destroyed_followers) + board_follower_ids
        rally_val = max(0, _as_int(p.get("rally"), len(entered_ids)))
        if len(entered_ids) < rally_val:
            filler_follower = next(
                (cid for cid in init_deck if (meta.cards_by_id.get(cid) or {}).get("card_type") == "随从"),
                None,
            )
            if filler_follower is not None:
                entered_ids.extend([filler_follower] * (rally_val - len(entered_ids)))

        turns_started = max(0, _as_int(p.get("turnCount"), 0))
        if not is_mulligan and is_viewer and turns_started <= 0:
            turns_started = 1

        can_extra = bool(p.get("canUseExtraPp", False))
        if side_seat == 0:
            extra_uses = 0
            can_extra = False
        elif history is not None:
            extra_uses = history.extra_pp_uses[side_seat]
            if can_extra and extra_uses >= 2:
                extra_uses = 1
        else:
            if can_extra:
                extra_uses = 0 if turns_started <= 5 else 1
            else:
                extra_uses = 1 if turns_started <= 5 else 2

        evo_turn = history.evolved_this_turn[side_seat] if history is not None else False
        sevo_turn = history.super_evolved_this_turn[side_seat] if history is not None else False
        evo_match = (
            history.evolved_this_match[side_seat]
            if history is not None
            else sum(1 for b in board_entries if b.get("evolved"))
        )

        emblems, faiths = _map_crests(
            p.get("crests") or [],
            meta,
            card_name_lookup,
            unknown_sink=unknown_sink,
            zone="spectate_crest",
            class_id=cls_id,
        )
        deck_count = max(0, _as_int(p.get("deckCount"), max(0, len(init_deck) - len(hand_ids))))
        consumed = hand_ids + [b["card"] for b in board_entries] + destroyed_followers + played_spells
        rem_deck = _approximate_remaining_deck(init_deck, consumed, deck_count) if is_viewer else []
        revealed = sorted(set(played_all + [b["card"] for b in board_entries] + destroyed_followers))

        return {
            "class_id": cls_id,
            "hp": max(0, _as_int(p.get("life"), 20)),
            "max_hp": max(1, _as_int(p.get("maxLife"), 20)),
            "pp": max(0, _as_int(p.get("pp"), 0)),
            "max_pp": max(0, _as_int(p.get("maxPp"), 0)),
            "evo": max(0, _as_int(p.get("ep"), 0)),
            "super_evo": max(0, _as_int(p.get("sep"), 0)),
            "turns_started": turns_started,
            "evolved_this_turn": bool(evo_turn),
            "super_evolved_this_turn": bool(sevo_turn),
            "cards_played_this_turn": max(0, _as_int(p.get("combo"), 0)),
            "shadows": shadows,
            "extra_pp_available": can_extra,
            "extra_pp_uses": extra_uses,
            "hand": hand_ids,
            "hand_info": hand_info if (is_viewer or reveal_opponent_hand) else [],
            "hand_hidden": hand_hidden,
            "deck": rem_deck,
            "deck_count": deck_count,
            "deck_list": list(init_deck) if is_viewer else [],
            "revealed": [] if is_viewer else revealed,
            "graveyard": graveyard_ids,
            "played": played_all,
            "entered": entered_ids,
            "followers_evolved_this_match": evo_match,
            "destroyed_followers": destroyed_followers,
            "destroyed_amulets": destroyed_amulets,
            "emblems": emblems,
            "faiths": faiths,
            "board": board_entries,
        }

    me_side = _build_side(seat, True)
    opp_side = _build_side(1 - seat, False)
    global_turn = _as_int(
        frame.get("turnCount"),
        me_side["turns_started"] + opp_side["turns_started"],
    )
    if not is_mulligan:
        global_turn = max(1, global_turn, me_side["turns_started"] + opp_side["turns_started"])

    return {
        "seed": int(seed),
        "turn": global_turn,
        "first": 0 if seat == 0 else 1,
        "phase": swb_phase,
        "me": me_side,
        "opp": opp_side,
    }


def _extract_card_ids_from_refs(
    entries: list[Any] | None,
    cls_id: int,
    meta: _BundleMeta,
    strict: bool,
    *,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
    zone: str = "other",
) -> list[int]:
    out: list[int] = []
    for item in entries or []:
        raw_cid: Any = None
        if isinstance(item, int) and not isinstance(item, bool):
            raw_cid = item
        elif isinstance(item, dict):
            cref = item.get("card")
            raw_cid = cref.get("cardId") if isinstance(cref, dict) else item.get("cardId")
        if raw_cid is None:
            continue
        try:
            out.append(
                _normalize_card_id(
                    raw_cid,
                    cls_id,
                    meta,
                    strict=strict,
                    unknown_sink=unknown_sink,
                    zone=zone,
                    raw_obj=item if isinstance(item, dict) else None,
                )
            )
        except UnsupportedArenaStateError:
            if strict:
                raise
    return out


def _infer_class_from_card_ids_with_confidence(
    raw_ids: list[int],
    meta: _BundleMeta,
    fallback: int = 3,
) -> tuple[int, bool]:
    counts: Counter[int] = Counter()
    for cid in raw_ids:
        c = meta.cards_by_id.get(int(cid))
        if c is None:
            base, exact = meta.normalizer.to_base_id(int(cid), fallback_class_id=0)
            c = meta.cards_by_id.get(base) if exact else None
        if c is not None:
            cls = int(c.get("class_id", 0))
            if 1 <= cls <= 7:
                counts[cls] += 1
    if counts:
        return counts.most_common(1)[0][0], True
    return fallback, False


def _infer_class_from_card_ids(raw_ids: list[int], meta: _BundleMeta, fallback: int = 3) -> int:
    cls_id, _ = _infer_class_from_card_ids_with_confidence(raw_ids, meta, fallback=fallback)
    return cls_id


def game_state_to_live_spec(
    state_resp: dict[str, Any],
    own_deck_cards: list[int] | None = None,
    *,
    own_class: int | None = None,
    opp_class: int | None = None,
    card_name_lookup: dict[str, int] | None = None,
    strict_cards: bool = False,
    seed: int = 0,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    unknown_sink: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """将实时对战 `GameStateResponse` (`BattleStateDto`) 映射为 `swb_core.live_build` JSON（严格隐藏对手暗牌）。"""
    meta = _get_bundle_meta(str(Path(bundle_path).resolve()))
    your_seat = _as_int(state_resp.get("yourSeat"), 0)
    battle = state_resp.get("battle") or {}
    me_raw = (battle.get("first") if your_seat == 0 else battle.get("second")) or {}
    opp_raw = (battle.get("second") if your_seat == 0 else battle.get("first")) or {}

    raw_phase = str(state_resp.get("phase") or "playing").lower()
    is_mulligan = raw_phase.startswith("mulligan")
    swb_phase = "mulligan" if is_mulligan else "main"

    # 推断双方职业 ID
    if own_class is None:
        probe_own = list(own_deck_cards or [])
        for src in (me_raw.get("initialDeck"), me_raw.get("hand"), me_raw.get("board"), me_raw.get("publicSpent")):
            for item in src or []:
                if isinstance(item, dict):
                    cref = item.get("card")
                    cid = cref.get("cardId") if isinstance(cref, dict) else item.get("cardId")
                    if cid is not None:
                        probe_own.append(_as_int(cid))
        own_cls = _infer_class_from_card_ids(probe_own, meta, fallback=3)
    else:
        own_cls = int(own_class)

    if opp_class is None:
        probe_opp: list[int] = []
        for src in (
            opp_raw.get("initialDeck"),
            opp_raw.get("publicSpent"),
            opp_raw.get("board"),
            opp_raw.get("destroyedFollowers"),
            opp_raw.get("publicHand"),
        ):
            for item in src or []:
                if isinstance(item, dict):
                    cref = item.get("card")
                    cid = cref.get("cardId") if isinstance(cref, dict) else item.get("cardId")
                    if cid is not None:
                        probe_opp.append(_as_int(cid))
                elif isinstance(item, int) and not isinstance(item, bool):
                    probe_opp.append(int(item))
        opp_cls, opp_class_confident = _infer_class_from_card_ids_with_confidence(
            probe_opp, meta, fallback=6 if own_cls == 3 else 3
        )
    else:
        opp_cls = int(opp_class)
        opp_class_confident = True

    # 我方手牌
    me_hand_ids: list[int] = []
    me_hand_info: list[dict[str, Any]] = []
    for hc in (me_raw.get("hand") or [])[:9]:
        if not isinstance(hc, dict):
            continue
        cref = hc.get("card")
        raw_cid = cref.get("cardId") if isinstance(cref, dict) else hc.get("cardId")
        htype = str(
            (cref.get("type") if isinstance(cref, dict) else None)
            or hc.get("type")
            or hc.get("cardType")
            or ""
        ).lower()
        cid = _normalize_card_id(
            raw_cid,
            own_cls,
            meta,
            strict=strict_cards,
            prefer_vanilla=(htype == "follower"),
            prefer_amulet_vanilla=(htype == "amulet"),
            unknown_sink=unknown_sink,
            zone="own_hand",
            raw_obj=hc,
        )
        boosts = max(0, _as_int(hc.get("boosts"), 0))
        info: dict[str, Any] = {
            "spellboost": boosts,
            "fusion_used": bool(hc.get("fusedThisTurn", False)),
        }
        if hc.get("cost") is not None:
            info["cost"] = max(0, _as_int(hc.get("cost"), 0))
        else:
            cost_mod = _as_int(hc.get("costModifier"), 0) + _as_int(hc.get("tempCostDelta"), 0)
            if cost_mod != 0:
                base_cost = _as_int(meta.cards_by_id[cid].get("cost"), 0)
                sb_disc = boosts if cid in meta.spellboost_cost_cards else 0
                info["cost"] = max(0, base_cost - sb_disc + cost_mod)
        granted_kw = _extract_hand_granted_keywords(hc, meta.cards_by_id[cid])
        if granted_kw:
            info["kw"] = granted_kw
        me_hand_ids.append(cid)
        me_hand_info.append(info)

    if is_mulligan and len(me_hand_ids) > 4:
        me_hand_ids = me_hand_ids[:4]
        me_hand_info = me_hand_info[:4]

    # 我方牌库与初始牌表
    init_deck = (
        [
            _normalize_card_id(
                c,
                own_cls,
                meta,
                strict=strict_cards,
                unknown_sink=unknown_sink,
                zone="own_deck_cards",
            )
            for c in own_deck_cards
        ]
        if own_deck_cards
        else _extract_card_ids_from_refs(
            me_raw.get("initialDeck"),
            own_cls,
            meta,
            strict_cards,
            unknown_sink=unknown_sink,
            zone="me_initial_deck",
        )
    )
    me_board = [
        _map_board_entry(bc, own_cls, meta, strict_cards=strict_cards, unknown_sink=unknown_sink)
        for bc in (me_raw.get("board") or [])[:5]
        if isinstance(bc, dict)
    ]
    me_destroyed = _extract_card_ids_from_refs(
        me_raw.get("destroyedFollowers"),
        own_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="me_destroyed",
    )
    me_spent = _extract_card_ids_from_refs(
        me_raw.get("publicSpent"),
        own_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="me_spent",
    )

    if me_raw.get("deck") is not None:
        me_deck = _extract_card_ids_from_refs(
            me_raw.get("deck"),
            own_cls,
            meta,
            strict_cards,
            unknown_sink=unknown_sink,
            zone="me_deck",
        )
    else:
        me_deck_cnt = max(0, _as_int(me_raw.get("deckCount"), max(0, len(init_deck) - len(me_hand_ids))))
        me_deck = _approximate_remaining_deck(
            init_deck,
            me_hand_ids + [b["card"] for b in me_board] + me_spent,
            me_deck_cnt,
        )
    if not init_deck:
        init_deck = sorted(me_deck + me_hand_ids)

    # 对手公开手牌 + 严格隐藏暗牌计数
    opp_pub_hand = _extract_card_ids_from_refs(
        opp_raw.get("publicHand"),
        opp_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="opp_pub_hand",
    )
    opp_total_hand = max(0, _as_int(opp_raw.get("handCount"), len(opp_pub_hand)))
    opp_pub_hand = opp_pub_hand[: min(9, opp_total_hand)]
    opp_hand_hidden = max(0, opp_total_hand - len(opp_pub_hand))

    opp_board = [
        _map_board_entry(bc, opp_cls, meta, strict_cards=strict_cards, unknown_sink=unknown_sink)
        for bc in (opp_raw.get("board") or [])[:5]
        if isinstance(bc, dict)
    ]
    opp_destroyed = _extract_card_ids_from_refs(
        opp_raw.get("destroyedFollowers"),
        opp_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="opp_destroyed",
    )
    opp_spent = _extract_card_ids_from_refs(
        opp_raw.get("publicSpent"),
        opp_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="opp_spent",
    )
    # 仅把真实已识别的对手卡传入 revealed，避免未知新卡降级占位符污染贝叶斯对手卡组画像
    _raw_opp_known: set[int] = set()
    for _src in (opp_raw.get("publicSpent"), opp_raw.get("board"), opp_raw.get("destroyedFollowers")):
        for _item in _src or []:
            if isinstance(_item, dict):
                _cr = _item.get("card")
                _rc = _as_int(_cr.get("cardId") if isinstance(_cr, dict) else _item.get("cardId"), 0)
            else:
                _rc = _as_int(_item, 0)
            if _rc in meta.cards_by_id:
                _raw_opp_known.add(_rc)
            elif _rc > 0:
                _base_known, _ex_known = meta.normalizer.to_base_id(_rc, fallback_class_id=opp_cls)
                if _ex_known and _base_known in meta.cards_by_id:
                    _raw_opp_known.add(int(_base_known))
                elif unknown_sink is None or _rc not in unknown_sink:
                    _record_unknown_card(
                        unknown_sink,
                        _rc,
                        zone="opp_public",
                        class_id=opp_cls,
                        fallback_id=int(_base_known),
                        raw_obj=_item if isinstance(_item, dict) else None,
                    )
    opp_revealed = [
        cid for cid in (list(opp_spent) + [b["card"] for b in opp_board])
        if cid in _raw_opp_known and cid not in (_VANILLA_FOLLOWER_FALLBACK_ID, _VANILLA_AMULET_FALLBACK_ID)
    ]

    def _extra_pp_state(raw_p: dict[str, Any], is_second: bool) -> tuple[bool, int]:
        if not is_second:
            return False, 0
        early_used = bool(raw_p.get("extraPpEarlyUsed", False))
        late_used = bool(raw_p.get("extraPpLateUsed", False))
        used_this_turn = bool(raw_p.get("extraPpUsedThisTurn", False))
        uses = int(early_used) + int(late_used)
        if "canUseExtraPp" in raw_p:
            avail = bool(raw_p.get("canUseExtraPp"))
        else:
            tc = max(1, _as_int(raw_p.get("turnCount"), 1))
            avail = (not used_this_turn) and ((tc <= 5 and not early_used) or (tc >= 6 and not late_used))
        if avail and uses >= 2:
            uses = 1
        return avail, uses

    me_is_second = bool(me_raw.get("isSecond", your_seat == 1))
    opp_is_second = bool(opp_raw.get("isSecond", your_seat == 0))
    me_ex_avail, me_ex_uses = _extra_pp_state(me_raw, me_is_second)
    opp_ex_avail, opp_ex_uses = _extra_pp_state(opp_raw, opp_is_second)

    me_emblems, me_faiths = _map_crests(
        me_raw.get("crests") or [],
        meta,
        card_name_lookup,
        unknown_sink=unknown_sink,
        zone="me_crest",
        class_id=own_cls,
    )
    opp_emblems, opp_faiths = _map_crests(
        opp_raw.get("crests") or [],
        meta,
        card_name_lookup,
        unknown_sink=unknown_sink,
        zone="opp_crest",
        class_id=opp_cls,
    )

    def _build_entered(destroyed: list[int], board: list[dict[str, Any]], rally: int, fallback_pool: list[int]) -> list[int]:
        ent = [
            cid for cid in destroyed if (meta.cards_by_id.get(cid) or {}).get("card_type") == "随从"
        ] + [
            b["card"]
            for b in board
            if b["kind"] == "unit" and (meta.cards_by_id.get(b["card"]) or {}).get("card_type") == "随从"
        ]
        if len(ent) < rally:
            ff = next(
                (cid for cid in fallback_pool if (meta.cards_by_id.get(cid) or {}).get("card_type") == "随从"),
                None,
            )
            if ff is not None:
                ent.extend([ff] * (rally - len(ent)))
        return ent

    me_turns = max(0 if is_mulligan else 1, _as_int(me_raw.get("turnCount"), 0 if is_mulligan else 1))
    opp_turns = max(0, _as_int(opp_raw.get("turnCount"), 0))
    me_evo_turn = bool(me_raw.get("evolvedThisTurn", False))
    me_sevo_turn = me_evo_turn and any(
        b.get("super_evolved") and b.get("summoned_this_turn") for b in me_board
    )

    me_side = {
        "class_id": own_cls,
        "hp": max(0, _as_int(me_raw.get("life"), 20)),
        "max_hp": max(1, _as_int(me_raw.get("maxLife"), 20)),
        "pp": max(0, _as_int(me_raw.get("pp"), 0)),
        "max_pp": max(0, _as_int(me_raw.get("maxPp"), 0)),
        "evo": max(0, _as_int(me_raw.get("ep"), 0)),
        "super_evo": max(0, _as_int(me_raw.get("sep"), 0)),
        "turns_started": me_turns,
        "evolved_this_turn": me_evo_turn,
        "super_evolved_this_turn": me_sevo_turn,
        "cards_played_this_turn": max(0, _as_int(me_raw.get("combo"), 0)),
        "shadows": max(len(me_destroyed), _as_int(me_raw.get("graveyardCount"), 0)),
        "extra_pp_available": me_ex_avail,
        "extra_pp_uses": me_ex_uses,
        "hand": me_hand_ids,
        "hand_info": me_hand_info,
        "hand_hidden": 0,
        "deck": me_deck,
        "deck_count": len(me_deck),
        "deck_list": init_deck,
        "revealed": [],
        "graveyard": list(me_destroyed) + [c for c in me_spent if (meta.cards_by_id.get(c) or {}).get("card_type") == "法术"],
        "played": me_spent,
        "entered": _build_entered(me_destroyed, me_board, _as_int(me_raw.get("rally"), 0), init_deck),
        "destroyed_followers": me_destroyed,
        "emblems": me_emblems,
        "faiths": me_faiths,
        "board": me_board,
    }

    opp_init = _extract_card_ids_from_refs(
        opp_raw.get("initialDeck"),
        opp_cls,
        meta,
        strict_cards,
        unknown_sink=unknown_sink,
        zone="opp_initial_deck",
    )
    opp_side = {
        "class_id": opp_cls,
        "opp_class_confident": bool(opp_class_confident),
        "hp": max(0, _as_int(opp_raw.get("life"), 20)),
        "max_hp": max(1, _as_int(opp_raw.get("maxLife"), 20)),
        "pp": max(0, _as_int(opp_raw.get("pp"), 0)),
        "max_pp": max(0, _as_int(opp_raw.get("maxPp"), 0)),
        "evo": max(0, _as_int(opp_raw.get("ep"), 0)),
        "super_evo": max(0, _as_int(opp_raw.get("sep"), 0)),
        "turns_started": opp_turns,
        "evolved_this_turn": bool(opp_raw.get("evolvedThisTurn", False)),
        "super_evolved_this_turn": False,
        "cards_played_this_turn": max(0, _as_int(opp_raw.get("combo"), 0)),
        "shadows": max(len(opp_destroyed), _as_int(opp_raw.get("graveyardCount"), 0)),
        "extra_pp_available": opp_ex_avail,
        "extra_pp_uses": opp_ex_uses,
        "hand": opp_pub_hand,
        "hand_info": [],
        "hand_hidden": opp_hand_hidden,
        "deck": [],
        "deck_count": max(0, _as_int(opp_raw.get("deckCount"), 30)),
        "deck_list": [],
        "revealed": opp_revealed,
        "graveyard": list(opp_destroyed) + [c for c in opp_spent if (meta.cards_by_id.get(c) or {}).get("card_type") == "法术"],
        "played": opp_spent,
        "entered": _build_entered(opp_destroyed, opp_board, _as_int(opp_raw.get("rally"), 0), opp_init or opp_revealed),
        "destroyed_followers": opp_destroyed,
        "emblems": opp_emblems,
        "faiths": opp_faiths,
        "board": opp_board,
    }

    total_turns = _as_int(battle.get("totalTurns"), me_turns + opp_turns)
    if not is_mulligan:
        total_turns = max(1, total_turns, me_turns + opp_turns)

    return {
        "seed": int(seed),
        "turn": total_turns,
        "first": 0 if your_seat == 0 else 1,
        "phase": swb_phase,
        "opp_class_confident": bool(opp_class_confident),
        "me": me_side,
        "opp": opp_side,
    }


def _split_name_and_stats(raw_label: str) -> tuple[str, tuple[int, int] | None]:
    txt = raw_label.strip()
    m = _STAT_SUFFIX_RE.match(txt)
    if m:
        return m.group("name").strip(), (int(m.group("atk")), int(m.group("hp")))
    return txt, None


def _strip_trailing_parens(desc: str) -> tuple[str, str]:
    txt = desc.strip()
    extras: list[str] = []
    while True:
        m = _PAREN_TRAIL_RE.search(txt)
        if not m:
            break
        extras.append(m.group("extra"))
        txt = txt[: m.start()].strip()
    return txt, "，".join(reversed(extras))


def _describe_action_dict(game: swb_core.Game, action_id: int) -> dict[str, Any]:
    try:
        parsed = json.loads(swb_core.describe_action(game, int(action_id)))
        return parsed if isinstance(parsed, dict) else {}
    except (RuntimeError, ValueError, TypeError) as exc:
        _LOGGER.debug("describe_action 解析跳过 (action=%s): %s", action_id, exc, exc_info=True)
        return {}


def _match_board_slot(
    board_t: list[dict[str, Any]],
    board_next: list[dict[str, Any]],
    subject_name: str,
    stats: tuple[int, int] | None,
    lookup: dict[str, int],
    predicate_fn: Any,
) -> list[int]:
    want_cid = lookup.get(subject_name)
    matched: list[int] = []
    for idx, bc in enumerate(board_t[:5]):
        if not isinstance(bc, dict):
            continue
        bc_name = str(bc.get("name") or "").strip()
        bc_cid = _as_int(bc.get("cardId"), 0)
        if subject_name and bc_name and bc_name != subject_name:
            if want_cid is None or bc_cid != want_cid:
                continue
        elif want_cid is not None and not bc_name and bc_cid != want_cid:
            continue
        if stats is not None:
            if (_as_int(bc.get("attack"), -999), _as_int(bc.get("defense"), -999)) != stats:
                continue
        if predicate_fn(idx, bc, board_next):
            matched.append(idx)
    return matched


def _find_played_hand_slot(
    hand_t: list[dict[str, Any]],
    hand_next: list[dict[str, Any]],
    subject_name: str,
    stats: tuple[int, int] | None,
    lookup: dict[str, int],
) -> list[int]:
    """利用手牌移除前后前缀保序与 `(cardId, cost, boosts)` 对齐定位精确打出的手牌槽位 `0..8`。"""
    want_cid = lookup.get(subject_name)

    def _sig(hc: dict[str, Any]) -> tuple[int, int, int, bool]:
        return (
            _as_int(hc.get("cardId"), 0),
            _as_int(hc.get("cost"), -1),
            _as_int(hc.get("boosts"), 0),
            bool(hc.get("fused", False)),
        )

    candidates: list[int] = []
    for hi, hc in enumerate(hand_t[:9]):
        if not isinstance(hc, dict):
            continue
        hname = str(hc.get("name") or "").strip()
        hcid = _as_int(hc.get("cardId"), 0)
        if subject_name and hname and hname != subject_name:
            if want_cid is None or hcid != want_cid:
                continue
        elif want_cid is not None and hcid != want_cid:
            continue
        candidates.append(hi)

    if len(candidates) <= 1:
        return candidates

    # 多张同名卡在手：优先检查移除第 hi 张后与 hand_next 的最长前缀一致性（抽牌总在末尾追加）
    next_cids = [_as_int(c.get("cardId"), 0) for c in hand_next if isinstance(c, dict)]
    next_sigs = [_sig(c) for c in hand_next if isinstance(c, dict)]

    best_scores: list[tuple[int, int, int]] = []
    for hi in candidates:
        rem_t = [c for idx, c in enumerate(hand_t) if idx != hi and isinstance(c, dict)]
        rem_cids = [_as_int(c.get("cardId"), 0) for c in rem_t]
        rem_sigs = [_sig(c) for c in rem_t]

        # 前缀 cardId 完全一致长度（打出不弃牌时前缀 100% 保持原位，新抽牌追加在末尾）
        pref_cid = 0
        for a, b in zip(rem_cids, next_cids):
            if a == b:
                pref_cid += 1
            else:
                break
        # 考虑打出法术会给剩余手牌 spellboost +1，优先匹配非同名或精确 boosts 递增
        pref_exact = 0
        for a, b in zip(rem_sigs, next_sigs):
            if a[0] == b[0] and (a[2] == b[2] or a[2] + 1 == b[2]):
                pref_exact += 1
            else:
                break
        best_scores.append((pref_exact, pref_cid, -hi))

    best_scores.sort(reverse=True)
    top_exact, top_cid, top_neg_hi = best_scores[0]
    return [-neg_hi for ex, pc, neg_hi in best_scores if ex == top_exact and pc == top_cid][:1]


def recover_replay_action(
    game: swb_core.Game,
    frame_t: dict[str, Any],
    frame_next: dict[str, Any],
    log_entry: dict[str, Any],
    card_name_lookup: dict[str, int] | None = None,
) -> int | None:
    """从 `ActionLogEntryDto` 与前后帧差分恢复 `0..111` 动作，严格校验在 `game.legal_actions()` 内。"""
    if game.terminated:
        return None
    legal_list = [int(a) for a in game.legal_actions()]
    if not legal_list:
        return None
    legal = set(legal_list)
    lookup = card_name_lookup or {}

    seat = _as_int(log_entry.get("seat"), 0)
    skey = "first" if seat == 0 else "second"
    okey = "second" if seat == 0 else "first"
    hkey = "firstHand" if seat == 0 else "secondHand"

    side_t = frame_t.get(skey) or {}
    side_next = frame_next.get(skey) or {}
    opp_t = frame_t.get(okey) or {}
    opp_next = frame_next.get(okey) or {}
    hand_t = [c for c in (frame_t.get(hkey) or []) if isinstance(c, dict)]
    hand_next = [c for c in (frame_next.get(hkey) or []) if isinstance(c, dict)]
    board_t = [c for c in (side_t.get("board") or []) if isinstance(c, dict)]
    board_next = [c for c in (side_next.get("board") or []) if isinstance(c, dict)]
    opp_board_t = [c for c in (opp_t.get("board") or []) if isinstance(c, dict)]
    opp_board_next = [c for c in (opp_next.get("board") or []) if isinstance(c, dict)]

    atype = str(log_entry.get("actionType") or "").strip().lower()
    raw_desc = str(log_entry.get("description") or "").strip()

    # 0. 待决子选择（排除开局 mulligan 换牌阶段，避免 45..60 换牌选项被提前截胡）
    if atype != "mulligan" and all(
        (CHOICE_OFFSET <= a < GRAVEYARD_PREV_PAGE) or (GRAVEYARD_SLOT_OFFSET <= a < MODE_PLAY_OFFSET)
        for a in legal
    ):
        return _recover_pending_subchoice(game, legal_list, raw_desc, hand_t, board_t, opp_board_t, lookup)

    # 1. 结束回合
    if atype == "end_turn" or "ターン終了" in raw_desc:
        return END_TURN if END_TURN in legal else None

    # 2. 开局换牌（仅在完全无歧义时恢复，否则返回 None 跳过）
    if atype == "mulligan":
        if "全キープ" in raw_desc or "0 枚交換" in raw_desc:
            for a in sorted(legal):
                if CHOICE_OFFSET <= a < GRAVEYARD_PREV_PAGE:
                    d = _describe_action_dict(game, a)
                    oid = str((d.get("option") or {}).get("option_id") or "")
                    if _parse_mulligan_option_id(oid) == []:
                        return a
            return CHOICE_OFFSET if CHOICE_OFFSET in legal else None
        m_cnt = _MULLIGAN_COUNT_RE.search(raw_desc)
        if m_cnt and len(hand_t) == 4 and len(hand_next) == 4:
            k_swapped = int(m_cnt.group(1))
            changed = [
                i for i in range(4)
                if _as_int(hand_t[i].get("cardId"), -1) != _as_int(hand_next[i].get("cardId"), -2)
            ]
            if len(changed) == k_swapped:
                for a in sorted(legal):
                    if CHOICE_OFFSET <= a < GRAVEYARD_PREV_PAGE:
                        d = _describe_action_dict(game, a)
                        oid = str((d.get("option") or {}).get("option_id") or "")
                        if _parse_mulligan_option_id(oid) == changed:
                            return a
        return None

    if atype != "move":
        return None

    core_desc, extra_note = _strip_trailing_parens(raw_desc)

    # 3. 额外能量点（独立动作，或 Arena 自动消耗 ExtraPP 时在 swb_core 需先执行 111）
    used_extra_pp = (
        "エクストラPP" in extra_note
        or "エクストラPP" in core_desc
        or (bool(side_t.get("canUseExtraPp")) and not bool(side_next.get("canUseExtraPp")))
    )
    if "エクストラPP" in core_desc and "プレイ" not in core_desc:
        return USE_EXTRA_PP if USE_EXTRA_PP in legal else None

    if used_extra_pp and USE_EXTRA_PP in legal:
        try:
            sim = game.clone_game()
            sim.step(USE_EXTRA_PP)
            # 确认步进 111 后对应的出牌动作在 swb_core 中合法
            follow = recover_replay_action(sim, frame_t, frame_next, log_entry, lookup)
            if follow is not None:
                return USE_EXTRA_PP
        except (RuntimeError, ValueError) as exc:
            _LOGGER.debug("ExtraPP 预步进恢复跳过: %s", exc, exc_info=True)

    # 4. 超进化 (`<unit>を超進化`)
    if core_desc.endswith("を超進化"):
        subj, stats = _split_name_and_stats(core_desc[: -len("を超進化")])
        slots = _match_board_slot(
            board_t,
            board_next,
            subj,
            stats,
            lookup,
            lambda i, bt, bn: (
                not bool(bt.get("isSuperEvolved"))
                and (i >= len(bn) or bool(bn[i].get("isSuperEvolved")) or bn[i].get("cardId") != bt.get("cardId"))
            ),
        )
        valid = [SUPER_EVOLVE_OFFSET + bi for bi in slots if (SUPER_EVOLVE_OFFSET + bi) in legal]
        if len(valid) > 1:
            exact = [
                SUPER_EVOLVE_OFFSET + bi
                for bi in slots
                if bi < len(board_next)
                and not bool(board_t[bi].get("isSuperEvolved"))
                and bool(board_next[bi].get("isSuperEvolved"))
                and (SUPER_EVOLVE_OFFSET + bi) in legal
            ]
            if len(exact) == 1:
                return exact[0]
        return valid[0] if len(valid) == 1 else None

    # 5. 普通进化 (`<unit>を進化`)
    if core_desc.endswith("を進化"):
        subj, stats = _split_name_and_stats(core_desc[: -len("を進化")])
        slots = _match_board_slot(
            board_t,
            board_next,
            subj,
            stats,
            lookup,
            lambda i, bt, bn: (
                not bool(bt.get("isEvolved"))
                and (i >= len(bn) or bool(bn[i].get("isEvolved")) or bn[i].get("cardId") != bt.get("cardId"))
            ),
        )
        valid = [
            EVOLVE_OFFSET + bi
            for bi in slots
            if (EVOLVE_OFFSET + bi) in legal and _describe_action_dict(game, EVOLVE_OFFSET + bi).get("type") == "evolve"
        ]
        if len(valid) > 1:
            exact = [
                EVOLVE_OFFSET + bi
                for bi in slots
                if bi < len(board_next)
                and not bool(board_t[bi].get("isEvolved"))
                and bool(board_next[bi].get("isEvolved"))
                and (EVOLVE_OFFSET + bi) in legal
            ]
            if len(exact) == 1:
                return exact[0]
        return valid[0] if len(valid) == 1 else None

    # 6. 启动护符 (`<amulet>をアクト`)
    if core_desc.endswith("をアクト"):
        subj, stats = _split_name_and_stats(core_desc[: -len("をアクト")])
        slots = _match_board_slot(
            board_t,
            board_next,
            subj,
            stats,
            lookup,
            lambda i, bt, _bn: str(bt.get("type") or "").lower() == "amulet",
        )
        valid = [
            EVOLVE_OFFSET + bi
            for bi in slots
            if (EVOLVE_OFFSET + bi) in legal and _describe_action_dict(game, EVOLVE_OFFSET + bi).get("type") == "activate"
        ]
        if len(valid) > 1:
            exact = [
                EVOLVE_OFFSET + bi
                for bi in slots
                if (
                    bi >= len(board_next)
                    or (not bool(board_t[bi].get("actedThisTurn")) and bool(board_next[bi].get("actedThisTurn")))
                )
                and (EVOLVE_OFFSET + bi) in legal
            ]
            if len(exact) == 1:
                return exact[0]
        return valid[0] if len(valid) == 1 else None

    # 7. 攻击敌方主战者 (`<att>でリーダーを攻撃`)
    if core_desc.endswith("でリーダーを攻撃"):
        subj, stats = _split_name_and_stats(core_desc[: -len("でリーダーを攻撃")])
        slots = _match_board_slot(board_t, board_next, subj, stats, lookup, lambda _i, _bt, _bn: True)
        valid = [ATTACK_OFFSET + ai * TARGETS_PER_ATTACKER for ai in slots if (ATTACK_OFFSET + ai * TARGETS_PER_ATTACKER) in legal]
        if len(valid) > 1:
            exact = [
                ATTACK_OFFSET + ai * TARGETS_PER_ATTACKER
                for ai in slots
                if ai < len(board_next)
                and _as_int(board_next[ai].get("attacksThisTurn"), 0) > _as_int(board_t[ai].get("attacksThisTurn"), 0)
                and (ATTACK_OFFSET + ai * TARGETS_PER_ATTACKER) in legal
            ]
            if len(exact) == 1:
                return exact[0]
            # 若同名等身材攻击者完全对称，取第一个变化槽位
            if exact:
                return exact[0]
        return valid[0] if len(valid) == 1 else (valid[0] if valid and stats is not None else None)

    # 8. 攻击敌方随从 (`<att>で<tgt>を攻撃`)
    if core_desc.endswith("を攻撃") and "で" in core_desc:
        body = core_desc[: -len("を攻撃")]
        # 从左向右枚举 `で` 分割点（防止卡名本身含 `で`）
        pair_candidates: list[int] = []
        exact_candidates: list[int] = []
        for split_pos in [m.start() for m in re.finditer("で", body)]:
            att_raw = body[:split_pos]
            tgt_raw = body[split_pos + 1 :]
            if not att_raw or not tgt_raw:
                continue
            att_name, att_stats = _split_name_and_stats(att_raw)
            tgt_name, tgt_stats = _split_name_and_stats(tgt_raw)
            att_slots = _match_board_slot(board_t, board_next, att_name, att_stats, lookup, lambda _i, _bt, _bn: True)
            tgt_slots = _match_board_slot(opp_board_t, opp_board_next, tgt_name, tgt_stats, lookup, lambda _i, _bt, _bn: True)
            for ai in att_slots:
                for ti in tgt_slots:
                    act = ATTACK_OFFSET + ai * TARGETS_PER_ATTACKER + (1 + ti)
                    if act not in legal:
                        continue
                    pair_candidates.append(act)
                    att_changed = (
                        ai >= len(board_next)
                        or board_next[ai].get("cardId") != board_t[ai].get("cardId")
                        or _as_int(board_next[ai].get("attacksThisTurn"), 0) > _as_int(board_t[ai].get("attacksThisTurn"), 0)
                        or _as_int(board_next[ai].get("defense"), 0) < _as_int(board_t[ai].get("defense"), 0)
                    )
                    tgt_changed = (
                        ti >= len(opp_board_next)
                        or opp_board_next[ti].get("cardId") != opp_board_t[ti].get("cardId")
                        or _as_int(opp_board_next[ti].get("defense"), 0) < _as_int(opp_board_t[ti].get("defense"), 0)
                        or ("バリア" in str(opp_board_t[ti].get("keywords") or "") and "バリア" not in str(opp_board_next[ti].get("keywords") or ""))
                    )
                    if att_changed and tgt_changed:
                        exact_candidates.append(act)
        uniq_exact = sorted(set(exact_candidates))
        if len(uniq_exact) == 1:
            return uniq_exact[0]
        uniq_all = sorted(set(pair_candidates))
        if len(uniq_all) == 1:
            return uniq_all[0]
        return None

    # 9. 融合 (`<base>に<mat>を融合`)
    if core_desc.endswith("を融合") and "に" in core_desc:
        body = core_desc[: -len("を融合")]
        for split_pos in [m.start() for m in re.finditer("に", body)]:
            base_raw = body[:split_pos]
            if not base_raw:
                continue
            base_name, base_stats = _split_name_and_stats(base_raw)
            want_base_cid = lookup.get(base_name)
            for hi, hc in enumerate(hand_t[:9]):
                hname = str(hc.get("name") or "").strip()
                hcid = _as_int(hc.get("cardId"), 0)
                if hname != base_name and (want_base_cid is None or hcid != want_base_cid):
                    continue
                if base_stats is not None:
                    # 融合日志里像 `没入の実験体(2/2)` 可能是素材而非基底，基底一般无身材后缀
                    pass
                for k in range(MAX_SPECIAL_MODES):
                    act = MODE_PLAY_OFFSET + hi * MAX_SPECIAL_MODES + k
                    if act not in legal:
                        continue
                    try:
                        sim = game.clone_game()
                        sim.step(act)
                        sim_acts = sim.legal_actions()
                        if sim_acts and CHOICE_OFFSET <= sim_acts[0] < GRAVEYARD_PREV_PAGE:
                            d0 = _describe_action_dict(sim, sim_acts[0])
                            if d0.get("choice_kind") == "fusion":
                                return act
                    except (RuntimeError, ValueError) as exc:
                        _LOGGER.debug("融合候选预步进跳过 (act=%d): %s", act, exc, exc_info=True)
                        continue
        return None

    # 10. 打出手牌（普通 / 爆能强化 / 结晶护符 / 激奏法术）
    play_suffixes: tuple[tuple[str, str], ...] = (
        ("をエンハンスでプレイ", "enhance"),
        ("をエンハンスプレイ", "enhance"),
        ("をアミュレットとしてプレイ", "amulet"),
        ("を結晶でプレイ", "amulet"),
        ("をアクセラレートでプレイ", "accelerate"),
        ("をアクセラレートプレイ", "accelerate"),
        ("をスペルとしてプレイ", "accelerate"),
        ("をプレイ", "normal"),
    )
    for suffix, play_kind in play_suffixes:
        if core_desc.endswith(suffix):
            subj_raw = core_desc[: -len(suffix)]
            subj, stats = _split_name_and_stats(subj_raw)
            h_slots = _find_played_hand_slot(hand_t, hand_next, subj, stats, lookup)
            if not h_slots:
                return None
            hi = h_slots[0]
            if play_kind == "normal":
                norm_act = PLAY_OFFSET + hi
                if norm_act in legal:
                    return norm_act
                return None

            # 特殊模式：79 + hi * 3 + k
            sp_cands = [
                MODE_PLAY_OFFSET + hi * MAX_SPECIAL_MODES + k
                for k in range(MAX_SPECIAL_MODES)
                if (MODE_PLAY_OFFSET + hi * MAX_SPECIAL_MODES + k) in legal
            ]
            if len(sp_cands) == 1:
                return sp_cands[0]
            if len(sp_cands) > 1:
                # 步进克隆比对剩余 PP 与场上面板类型（护符 vs 随从）消歧
                want_pp = _as_int(side_next.get("pp"), -1)
                matched_sp: list[int] = []
                for cand in sp_cands:
                    try:
                        sim = game.clone_game()
                        sim.step(cand)
                        view = json.loads(swb_core.live_view(sim, 0))
                        sim_me = view.get("me") or {}
                        if want_pp >= 0 and _as_int(sim_me.get("pp"), -2) != want_pp:
                            continue
                        if play_kind == "amulet":
                            b_after = sim_me.get("board") or []
                            if not any(b.get("kind") == "amulet" for b in b_after):
                                continue
                        matched_sp.append(cand)
                    except (RuntimeError, ValueError) as exc:
                        _LOGGER.debug("特殊模式候选预步进跳过 (cand=%d): %s", cand, exc, exc_info=True)
                        continue
                if len(matched_sp) == 1:
                    return matched_sp[0]
                return sp_cands[0]
            # 某些自动爆能卡在 swb_core 中只有唯一模式时走 PLAY_OFFSET + hi
            norm_act = PLAY_OFFSET + hi
            if play_kind == "enhance" and norm_act in legal:
                return norm_act
            return None

    return None


def _recover_pending_subchoice(
    game: swb_core.Game,
    legal_list: list[int],
    raw_desc: str,
    hand_t: list[dict[str, Any]],
    board_t: list[dict[str, Any]],
    opp_board_t: list[dict[str, Any]],
    lookup: dict[str, int],
) -> int | None:
    """在 `game` 处于无随机确定性 `pending_choice` 时，仅当战报明确写出唯一目标/模式/融合素材时恢复子选择。"""
    if len(legal_list) == 1:
        return legal_list[0]

    d0 = _describe_action_dict(game, legal_list[0])
    ckind = str(d0.get("choice_kind") or "")

    # 1. 模式选择：`（モード2：...）` -> 1-based -> option_index = m - 1
    if ckind == "mode":
        m_mode = _MODE_INDEX_RE.search(raw_desc)
        if m_mode:
            want_oi = int(m_mode.group(1)) - 1
            for a in legal_list:
                da = _describe_action_dict(game, a)
                if da.get("option_index") == want_oi:
                    return a
        return None

    # 2. 融合单素材选择：`<base>に<mat>を融合`（枚举全部 `に` 分割点以防基底卡名含 `に`）
    if ckind == "fusion" and "を融合" in raw_desc and "に" in raw_desc:
        core_desc, _ = _strip_trailing_parens(raw_desc)
        body = core_desc[: -len("を融合")]
        want_cid: int | None = None
        mat_name = ""
        for m_ni in re.finditer("に", body):
            mat_cand, _ = _split_name_and_stats(body[m_ni.end() :])
            cid_cand = lookup.get(mat_cand)
            if cid_cand is not None:
                want_cid = cid_cand
                mat_name = mat_cand
                break
        if want_cid is None:
            mat_raw = body.split("に", 1)[1]
            mat_name, _ = _split_name_and_stats(mat_raw)
            want_cid = lookup.get(mat_name)
        matched_acts: list[int] = []
        for a in legal_list:
            da = _describe_action_dict(game, a)
            tgt = (da.get("option") or {}).get("target") or {}
            if not isinstance(tgt, dict) or tgt.get("zone") != "hand":
                continue
            slot = _as_int(tgt.get("slot"), -1)
            tcid = _as_int(tgt.get("card"), 0)
            if 0 <= slot < len(hand_t) and str(hand_t[slot].get("name") or "").strip() == mat_name:
                matched_acts.append(a)
            elif want_cid is not None and tcid == want_cid:
                matched_acts.append(a)
        return matched_acts[0] if len(matched_acts) == 1 else None

    # 3. 单目标场面选择：`（対象：敵『<tgt>』）` / `（対象：自陣『<tgt>』）`
    m_tgt = _TARGET_QUOTE_RE.search(raw_desc)
    if m_tgt and ckind == "board":
        side_tag = m_tgt.group("side") or ""
        tgt_raw = m_tgt.group("target")
        tgt_name, tgt_stats = _split_name_and_stats(tgt_raw)
        want_owner = "opponent" if side_tag in ("敵", "相手") else "self" if side_tag in ("自陣", "自分") else None
        want_cid = lookup.get(tgt_name)

        matched_acts = []
        for a in legal_list:
            da = _describe_action_dict(game, a)
            tgt = (da.get("option") or {}).get("target") or {}
            if not isinstance(tgt, dict):
                continue
            owner = tgt.get("owner")
            if want_owner and owner != want_owner:
                continue
            if tgt.get("zone") == "board":
                slot = _as_int(tgt.get("slot"), -1)
                tcid = _as_int(tgt.get("card"), 0)
                ref_board = opp_board_t if owner == "opponent" else board_t
                if 0 <= slot < len(ref_board):
                    bc = ref_board[slot]
                    bname = str(bc.get("name") or "").strip()
                    if bname != tgt_name and (want_cid is None or tcid != want_cid):
                        continue
                    if tgt_stats is not None and (_as_int(bc.get("attack"), -1), _as_int(bc.get("defense"), -1)) != tgt_stats:
                        continue
                    matched_acts.append(a)
        if len(matched_acts) == 1:
            return matched_acts[0]

    return None


def _as_strict_int(val: Any) -> int | None:
    """严格整数解析：仅接受 int（非 bool）或纯整数字符串，拒绝 list/dict/float 静默折成 0。"""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


@dataclass(frozen=True)
class NormalizedChoices:
    """规范化后的服务端 `legalAction.choices` 多级合法候选表。"""

    levels: tuple[tuple[int, ...], ...] = ()
    valid: bool = True
    error_reason: str = ""

    @property
    def depth(self) -> int:
        return len(self.levels)


_CHOICE_LEVEL_KEYS = ("choices", "options", "candidates", "values", "indices")
_CHOICE_ITEM_KEYS = ("index", "choice", "optionIndex", "value", "id")


def _parse_single_choice_item(item: Any) -> int | None:
    """从单个选项（整数或单选项字典）中提取合法整数索引；不可识别返回 None。"""
    iv = _as_strict_int(item)
    if iv is not None:
        return iv
    if isinstance(item, dict):
        for key in _CHOICE_ITEM_KEYS:
            if key in item:
                iv = _as_strict_int(item.get(key))
                if iv is not None:
                    return iv
    return None


def _parse_choice_level(raw_level: Any) -> tuple[int, ...] | None:
    """解析单级候选集合（支持 list[int]、list[dict] 或带列表键的 dict）。"""
    if isinstance(raw_level, dict):
        for key in _CHOICE_LEVEL_KEYS:
            if isinstance(raw_level.get(key), (list, tuple)):
                return _parse_choice_level(raw_level[key])
        single = _parse_single_choice_item(raw_level)
        return (single,) if single is not None else None
    if not isinstance(raw_level, (list, tuple)) or len(raw_level) == 0:
        return None
    out: list[int] = []
    for elem in raw_level:
        iv = _parse_single_choice_item(elem)
        if iv is None:
            return None
        out.append(iv)
    return tuple(out)


def _normalize_legal_choices(raw_choices: Any) -> NormalizedChoices:
    """规范化服务端 `legalActions[].choices`：支持单层 `list[int]`、多层 `list[list[int]]` 与 `list[dict]`。

    绝不将嵌套 list/dict 用 `_as_int` 静默折成 `0`；遇无法识别的结构返回 `valid=False`。
    """
    if raw_choices is None:
        return NormalizedChoices(levels=(), valid=True)
    if isinstance(raw_choices, (list, tuple)):
        if len(raw_choices) == 0:
            return NormalizedChoices(levels=(), valid=True)
        first = raw_choices[0]
        # 情况 1：多层嵌套列表 [[0, 1], [0, 1, 2]] 或 [[{...}], [{...}]]
        if isinstance(first, (list, tuple)):
            levels: list[tuple[int, ...]] = []
            for sub in raw_choices:
                parsed = _parse_choice_level(sub)
                if parsed is None:
                    return NormalizedChoices(
                        levels=(),
                        valid=False,
                        error_reason="invalid_nested_choice_level",
                    )
                levels.append(parsed)
            return NormalizedChoices(levels=tuple(levels), valid=True)
        # 情况 2：字典列表（可能是“多级描述符列表”或“单级选项字典列表”）
        if isinstance(first, dict):
            has_nested_level_key = any(
                isinstance(d, dict) and any(isinstance(d.get(k), (list, tuple)) for k in _CHOICE_LEVEL_KEYS)
                for d in raw_choices
            )
            if has_nested_level_key:
                levels = []
                for sub in raw_choices:
                    parsed = _parse_choice_level(sub)
                    if parsed is None:
                        return NormalizedChoices(
                            levels=(),
                            valid=False,
                            error_reason="invalid_dict_choice_level",
                        )
                    levels.append(parsed)
                return NormalizedChoices(levels=tuple(levels), valid=True)
            parsed_single = _parse_choice_level(raw_choices)
            if parsed_single is not None:
                return NormalizedChoices(levels=(parsed_single,), valid=True)
            return NormalizedChoices(
                levels=(),
                valid=False,
                error_reason="unrecognized_choice_dict_items",
            )
        # 情况 3：单层整数列表 [0, 1, 2]
        parsed_flat = _parse_choice_level(raw_choices)
        if parsed_flat is not None:
            return NormalizedChoices(levels=(parsed_flat,), valid=True)
        return NormalizedChoices(
            levels=(),
            valid=False,
            error_reason="invalid_flat_choice_items",
        )
    if isinstance(raw_choices, dict):
        parsed_dict = _parse_choice_level(raw_choices)
        if parsed_dict is not None:
            return NormalizedChoices(levels=(parsed_dict,), valid=True)
        return NormalizedChoices(
            levels=(),
            valid=False,
            error_reason="unrecognized_choice_dict",
        )
    return NormalizedChoices(
        levels=(),
        valid=False,
        error_reason=f"unsupported_choice_type:{type(raw_choices).__name__}",
    )


def _resolve_choices_for_legal(
    raw_la_choices: Any,
    chosen_indices: list[int] | None = None,
) -> tuple[list[int] | None, str | None]:
    """根据规范化后的服务端候选表逐级校验并组装合法 `choices: list[int]`。

    返回 `(choices_or_none, error_or_note)`：
    - 若服务端无需 choices，返回 `(None, None)`；
    - 若服务端 choices 结构非法，返回 `(None, "invalid_legal_choices:...")`；
    - 若合法，返回长度严格等于层级数的 `list[int]`（每级都在该级合法候选内）。
    """
    norm = _normalize_legal_choices(raw_la_choices)
    if not norm.valid:
        return None, f"invalid_legal_choices:{norm.error_reason}"
    if not norm.levels:
        return None, None

    resolved: list[int] = []
    note: str | None = None
    provided = list(chosen_indices) if chosen_indices is not None else []
    for lvl_idx, allowed in enumerate(norm.levels):
        if lvl_idx < len(provided):
            cand = _as_strict_int(provided[lvl_idx])
            if cand is not None and cand in allowed:
                resolved.append(cand)
                continue
        note = "choice_level_defaulted"
        resolved.append(int(allowed[0]))
    return resolved, note


def legal_action_signature(action: dict[str, Any]) -> tuple[Any, ...]:
    """为 `legalAction` 或 `SubmitActionRequest` 生成稳定、可哈希的动作身份签名（用于 400 黑名单）。"""
    atype = str(action.get("actionType") or "")
    if atype == "mulligan":
        raw_ret = action.get("returnIndices")
        if raw_ret is None:
            raw_ret = action.get("choices")
        ret = tuple(sorted(_as_int(x) for x in raw_ret)) if isinstance(raw_ret, list) else ()
        return (atype, ret)
    if atype == "end_turn":
        return (atype,)
    return (
        atype,
        str(action.get("moveKind") or ""),
        _as_strict_int(action.get("index")),
        _as_strict_int(action.get("cardId")),
        _as_strict_int(action.get("target")),
        _as_strict_int(action.get("targetCardId")),
    )


def _format_submit_from_legal(
    expected_seq: int,
    la: dict[str, Any],
    *,
    override_choices: list[int] | None = None,
    override_return_indices: list[int] | None = None,
    notes_out: list[str] | None = None,
) -> dict[str, Any]:
    atype = str(la.get("actionType") or "end_turn")
    req: dict[str, Any] = {
        "expectedSeq": int(expected_seq),
        "actionType": atype,
    }
    if atype == "mulligan":
        ret = override_return_indices
        if ret is None:
            raw_ch = la.get("returnIndices")
            if raw_ch is None:
                raw_ch = la.get("choices")
            if isinstance(raw_ch, list):
                parsed_ret: list[int] = []
                for x in raw_ch:
                    ix = _as_strict_int(x)
                    if ix is not None:
                        parsed_ret.append(ix)
                ret = parsed_ret
            else:
                ret = []
        req["returnIndices"] = ret
        return req

    if atype == "end_turn":
        return req

    mk = la.get("moveKind")
    if mk is not None:
        req["moveKind"] = str(mk)
    if la.get("index") is not None:
        req["index"] = _as_int(la.get("index"))
    if la.get("cardId") is not None:
        req["cardId"] = _as_int(la.get("cardId"))
    if la.get("target") is not None:
        req["target"] = _as_int(la.get("target"))
    if la.get("targetCardId") is not None:
        req["targetCardId"] = _as_int(la.get("targetCardId"))

    raw_la_choices = la.get("choices")
    norm = _normalize_legal_choices(raw_la_choices)
    if not norm.valid:
        raise ValueError(f"legalAction.choices 结构无法解析 ({norm.error_reason}): {raw_la_choices!r}")

    if norm.levels:
        resolved, choice_note = _resolve_choices_for_legal(raw_la_choices, override_choices)
        if choice_note and notes_out is not None:
            notes_out.append(choice_note)
        if resolved is not None:
            req["choices"] = resolved
    elif override_choices is not None:
        # 仅当调用方显式指定 override_choices 且 la 未携带 choices 定义时，保持显式透传校验
        strict_ov = [_as_strict_int(x) for x in override_choices]
        if any(x is None for x in strict_ov):
            raise ValueError(f"override_choices 含非整数项: {override_choices!r}")
        if raw_la_choices is None:
            # SV AiRENA 规范：legalActions[].choices 为 null 时不得发送冗余 choices
            pass
        elif strict_ov:
            req["choices"] = [int(x) for x in strict_ov if x is not None]
    return req


def _quick_summary_score(probe: swb_core.Game, dp0: int = 0) -> float:
    """基于 swb_core.summary 的 1-ply 轻量局面启发式打分（供子选择与融合素材择优共用）。"""
    if probe.terminated:
        if probe.winner == dp0:
            return 1e6
        if probe.winner is not None:
            return -1e6
    summ = swb_core.summary(probe)
    players = summ.get("players") or []
    if len(players) != 2:
        return 0.0
    me_s = players[dp0]
    op_s = players[1 - dp0]
    return float(
        (int(me_s.get("hp", 0)) - int(op_s.get("hp", 0))) * 1.5
        + sum(int(u.get("atk", 0)) + int(u.get("hp", 0)) for u in me_s.get("board", []) if u.get("kind") == "unit")
        - sum(int(u.get("atk", 0)) + int(u.get("hp", 0)) for u in op_s.get("board", []) if u.get("kind") == "unit")
        + len(me_s.get("hand", [])) * 0.6
    )


def _extract_subchoice_indices(
    game: swb_core.Game,
    root_action_id: int,
    follow_up_actions: list[int] | None,
    legal_first_choices: Any,
    *,
    notes_out: list[str] | None = None,
) -> tuple[list[int] | None, int | None]:
    """沿 `follow_up_actions` 步进克隆以提取融合目标槽位或完整多级选择索引 `choices`。"""
    norm = _normalize_legal_choices(legal_first_choices)
    if not norm.valid:
        raise ValueError(f"无法解析服务端 legalAction.choices ({norm.error_reason})")

    try:
        sim = game.clone_game()
        dp0 = sim.decision_player
        sim.step(int(root_action_id))
    except (RuntimeError, ValueError) as exc:
        _LOGGER.debug("子选择提取根步进跳过 (act=%d): %s", root_action_id, exc, exc_info=True)
        resolved_fb, fb_note = _resolve_choices_for_legal(legal_first_choices, None)
        if fb_note and notes_out is not None:
            notes_out.append(fb_note)
        return resolved_fb, None

    chosen_indices: list[int] = []
    fusion_target_slot: int | None = None
    queue = list(follow_up_actions or [])

    for sub_aid in queue:
        if sim.terminated or sim.decision_player != dp0:
            break
        sub_legal = sim.legal_actions()
        if sub_aid not in sub_legal:
            break
        if not ((CHOICE_OFFSET <= sub_aid < GRAVEYARD_PREV_PAGE) or (GRAVEYARD_SLOT_OFFSET <= sub_aid < MODE_PLAY_OFFSET)):
            break
        d = _describe_action_dict(sim, sub_aid)
        ckind = d.get("choice_kind")
        if ckind == "confirm":
            break
        oi = d.get("option_index")
        tgt = (d.get("option") or {}).get("target") or {}
        tgt_slot = _as_strict_int(tgt.get("slot")) if isinstance(tgt, dict) else None
        if ckind == "fusion":
            # SV AiRENA 中 Fuse 的主素材槽位映射到 legalAction.target，而非 choices；
            # choices 为追加素材/确认的 0 起始相对选项，绝不能把手牌槽位 tgt_slot 塞进 chosen_indices。
            if (
                fusion_target_slot is None
                and isinstance(tgt, dict)
                and tgt.get("zone") == "hand"
                and tgt_slot is not None
            ):
                fusion_target_slot = tgt_slot
        elif isinstance(oi, int) and not isinstance(oi, bool):
            if norm.levels and len(chosen_indices) < norm.depth:
                lvl_allowed = norm.levels[len(chosen_indices)]
                if oi in lvl_allowed:
                    chosen_indices.append(int(oi))
                elif tgt_slot is not None and tgt_slot in lvl_allowed:
                    chosen_indices.append(int(tgt_slot))
                else:
                    chosen_indices.append(int(oi))
            else:
                chosen_indices.append(int(oi))
        try:
            sim.step(int(sub_aid))
        except (RuntimeError, ValueError) as exc:
            _LOGGER.debug("子选择序列步进终止 (sub_aid=%d): %s", sub_aid, exc, exc_info=True)
            break

    # 若服务端要求多级 choices 且本地队列不足，尝试在模拟器剩余 pending_choice 上自动对齐合法选项
    while norm.levels and len(chosen_indices) < norm.depth:
        if sim.terminated or sim.decision_player != dp0:
            break
        sub_legal = sim.legal_actions()
        if not sub_legal:
            break
        if not all((CHOICE_OFFSET <= a < GRAVEYARD_PREV_PAGE) or (GRAVEYARD_SLOT_OFFSET <= a < MODE_PLAY_OFFSET) for a in sub_legal):
            break
        lvl_allowed = norm.levels[len(chosen_indices)]
        candidates: list[tuple[int, int]] = []
        for a in sub_legal:
            d = _describe_action_dict(sim, a)
            if d.get("choice_kind") in ("confirm", "cancel", "fusion"):
                continue
            oi = d.get("option_index")
            tgt = (d.get("option") or {}).get("target") or {}
            tgt_slot = _as_strict_int(tgt.get("slot")) if isinstance(tgt, dict) else None
            if isinstance(oi, int) and not isinstance(oi, bool) and oi in lvl_allowed:
                candidates.append((a, int(oi)))
            elif tgt_slot is not None and tgt_slot in lvl_allowed:
                candidates.append((a, int(tgt_slot)))
        if not candidates:
            break
        picked_aid, picked_oi = candidates[0]
        if len(candidates) > 1:
            # 1-ply 轻量评估避免盲选 allowed[0]（例如人灭三恶 / 毁灭怪腕 / 最凶恶的收容融合或模式选择）
            best_score = float("-inf")
            for cand_aid, cand_oi in candidates:
                try:
                    probe = sim.clone_game()
                    probe.step(int(cand_aid))
                    score = _quick_summary_score(probe, dp0)
                    if score > best_score:
                        best_score = score
                        picked_aid, picked_oi = cand_aid, cand_oi
                except Exception:
                    continue
        chosen_indices.append(picked_oi)
        try:
            sim.step(int(picked_aid))
        except (RuntimeError, ValueError):
            break

    if norm.levels:
        resolved, choice_note = _resolve_choices_for_legal(legal_first_choices, chosen_indices)
        if choice_note and notes_out is not None:
            notes_out.append(choice_note)
        return resolved, fusion_target_slot

    # SV AiRENA 规范：候选为 0~1 项时服务端自动决定且 legalActions[].choices 为 null，
    # 此时若透传本地模拟器的冗余 [0] 会触发 400 invalid_choices，必须省略 choices。
    return None, fusion_target_slot


_SPECIAL_KIND_TO_MOVE_KIND: dict[str, str] = {
    "enhance": "PlayEnhanced",
    "enhanced": "PlayEnhanced",
    "playenhanced": "PlayEnhanced",
    "crystallize": "PlayAsAmulet",
    "amulet": "PlayAsAmulet",
    "playasamulet": "PlayAsAmulet",
    "accelerate": "PlayAsAccelerate",
    "spell": "PlayAsAccelerate",
    "playasaccelerate": "PlayAsAccelerate",
    "fusion": "Fuse",
    "fuse": "Fuse",
}


def _infer_special_move_kind(
    game: swb_core.Game,
    action_id: int,
    desc: dict[str, Any],
) -> str | None:
    """结合 `describe_action` 与克隆步进状态变化，精确推断动作 79..105 的 Arena `moveKind`。"""
    for key in ("special_kind", "mode_type", "mode"):
        raw_val = desc.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            mapped = _SPECIAL_KIND_TO_MOVE_KIND.get(raw_val.strip().lower())
            if mapped:
                return mapped

    try:
        before_view = json.loads(swb_core.live_view(game, 0))
        me_before = before_view.get("me") or {}
        pp_before = _as_int(me_before.get("pp"), -1)
        amulets_before = sum(1 for b in (me_before.get("board") or []) if b.get("kind") == "amulet")
        units_before = sum(1 for b in (me_before.get("board") or []) if b.get("kind") == "unit")
        hand_before = me_before.get("hand") or []
        hand_info_before = me_before.get("hand_info") or []
        hi = (int(action_id) - MODE_PLAY_OFFSET) // MAX_SPECIAL_MODES
        base_cost: int | None = None
        card_type: str = ""
        if 0 <= hi < len(hand_info_before) and isinstance(hand_info_before[hi], dict) and hand_info_before[hi].get("cost") is not None:
            base_cost = _as_int(hand_info_before[hi].get("cost"), -1)
        if 0 <= hi < len(hand_before):
            cid = _as_int(hand_before[hi], 0)
            cdef = _get_bundle_meta(str(DEFAULT_BUNDLE_PATH.resolve())).cards_by_id.get(cid)
            if isinstance(cdef, dict):
                card_type = str(cdef.get("card_type") or "")
                if base_cost is None:
                    base_cost = _as_int(cdef.get("cost"), -1)

        sim = game.clone_game()
        sim.step(int(action_id))
        s_acts = sim.legal_actions()
        if s_acts and CHOICE_OFFSET <= s_acts[0] < GRAVEYARD_PREV_PAGE:
            if _describe_action_dict(sim, s_acts[0]).get("choice_kind") == "fusion":
                return "Fuse"
        after_view = json.loads(swb_core.live_view(sim, 0))
        me_after = after_view.get("me") or {}
        pp_after = _as_int(me_after.get("pp"), -1)
        amulets_after = sum(1 for b in (me_after.get("board") or []) if b.get("kind") == "amulet")
        units_after = sum(1 for b in (me_after.get("board") or []) if b.get("kind") == "unit")

        spent_pp = (pp_before - pp_after) if (pp_before >= 0 and pp_after >= 0) else -1
        if card_type != "护符" and amulets_after > amulets_before:
            return "PlayAsAmulet"
        if base_cost is not None and base_cost >= 0 and spent_pp > base_cost:
            return "PlayEnhanced"
        if (
            card_type == "随从"
            and base_cost is not None
            and base_cost > 0
            and 0 <= spent_pp < base_cost
            and units_after <= units_before
            and amulets_after <= amulets_before
        ):
            return "PlayAsAccelerate"
    except (RuntimeError, ValueError, TypeError) as exc:
        _LOGGER.debug("特殊模式 moveKind 探测跳过 (aid=%d): %s", action_id, exc)
    return None


def map_swb_action_to_arena_submit(
    game: swb_core.Game,
    action_id: int,
    legal_actions: list[dict[str, Any]],
    state_resp: dict[str, Any],
    *,
    follow_up_actions: list[int] | None = None,
    fallback_reason_out: list[str] | None = None,
    forbidden_sigs: set[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """将 `swb_core` `0..111` 动作精确转换为合法的 SV AiRENA `SubmitActionRequest` 载荷（带可观测回退原因）。"""
    expected_seq = _as_int(state_resp.get("seq"), 0)
    aid = int(action_id)
    raw_valid_las = [la for la in (legal_actions or []) if isinstance(la, dict)]
    if forbidden_sigs:
        valid_las = [la for la in raw_valid_las if legal_action_signature(la) not in forbidden_sigs]
        if not valid_las:
            valid_las = raw_valid_las
    else:
        valid_las = raw_valid_las

    def _note_fallback(reason: str) -> None:
        if fallback_reason_out is not None:
            fallback_reason_out.append(reason)
        _LOGGER.warning(
            "map_swb_action_to_arena_submit 触发回退 (reason=%s, seq=%d, action_id=%d)",
            reason,
            expected_seq,
            aid,
        )

    def _safe_format(la: dict[str, Any], *, override_choices: list[int] | None = None, override_return_indices: list[int] | None = None) -> dict[str, Any] | None:
        choice_notes: list[str] = []
        try:
            req = _format_submit_from_legal(
                expected_seq,
                la,
                override_choices=override_choices,
                override_return_indices=override_return_indices,
                notes_out=choice_notes,
            )
            for note in choice_notes:
                _note_fallback(note)
            return req
        except ValueError as exc:
            _note_fallback(f"invalid_choices_unmappable:{exc}")
            return None

    if not valid_las:
        _note_fallback("empty_legal_actions")
        return {"expectedSeq": expected_seq, "actionType": "end_turn"}

    # 1. Mulligan 换牌阶段
    mulligan_las = [la for la in valid_las if la.get("actionType") == "mulligan"]
    if mulligan_las:
        ret_indices: list[int] | None = None
        if CHOICE_OFFSET <= aid < GRAVEYARD_PREV_PAGE:
            d = _describe_action_dict(game, aid)
            oid = str((d.get("option") or {}).get("option_id") or "")
            ret_indices = _parse_mulligan_option_id(oid)
        if ret_indices is not None and all(0 <= idx < 4 for idx in ret_indices):
            for la in mulligan_las:
                raw_la_ret = la.get("returnIndices")
                if raw_la_ret is None:
                    raw_la_ret = la.get("choices")
                if isinstance(raw_la_ret, list):
                    la_ch = sorted(
                        ix for ix in (_as_strict_int(x) for x in raw_la_ret) if ix is not None
                    )
                    if la_ch == ret_indices:
                        req = _safe_format(la, override_return_indices=ret_indices)
                        if req is not None:
                            return req
            # 若 legalActions 仅给单条通用 mulligan 模板（returnIndices/choices 为 None、[] 或全集 [0,1,2,3]），直接携带合法的 0..3 子集
            if len(mulligan_las) == 1:
                la0 = mulligan_las[0]
                raw0 = la0.get("returnIndices") if la0.get("returnIndices") is not None else la0.get("choices")
                is_template = raw0 is None or (
                    isinstance(raw0, list)
                    and (
                        len(raw0) == 0
                        or sorted(
                            ix for ix in (_as_strict_int(x) for x in raw0) if ix is not None
                        )
                        == [0, 1, 2, 3]
                    )
                )
                if is_template:
                    return {"expectedSeq": expected_seq, "actionType": "mulligan", "returnIndices": ret_indices}
        _note_fallback("mulligan_default_first")
        return _format_submit_from_legal(expected_seq, mulligan_las[0])

    # 2. 结束回合 (0)
    if aid == END_TURN:
        for la in valid_las:
            if la.get("actionType") == "end_turn":
                return _format_submit_from_legal(expected_seq, la)

    # 3. 额外能量点 (111)：若 Arena 暴露显式 ExtraPp 则直接提交；若 Arena 采用自动消耗，则步进 111 映射后续出牌动作
    if aid == USE_EXTRA_PP:
        for la in valid_las:
            if la.get("actionType") == "move" and la.get("moveKind") == "ExtraPp":
                req = _safe_format(la)
                if req is not None:
                    return req
        try:
            sim = game.clone_game()
            sim.step(USE_EXTRA_PP)
            next_queue = list(follow_up_actions or [])
            if next_queue:
                next_aid = next_queue[0]
                if next_aid in sim.legal_actions():
                    return map_swb_action_to_arena_submit(
                        sim,
                        next_aid,
                        valid_las,
                        state_resp,
                        follow_up_actions=next_queue[1:],
                        fallback_reason_out=fallback_reason_out,
                        forbidden_sigs=forbidden_sigs,
                    )
            # 无预缓存后续步骤时，优先挑选消耗最高（刚刚由 +1PP 解锁）的合法手牌出牌
            play_cands = [
                a for a in sim.legal_actions()
                if (PLAY_OFFSET <= a < ATTACK_OFFSET) or (MODE_PLAY_OFFSET <= a < SUPER_EVOLVE_OFFSET)
            ]
            if play_cands:
                view_after = json.loads(swb_core.live_view(sim, 0))
                me_after = view_after.get("me") or {}
                h_cards = me_after.get("hand") or []
                h_info = me_after.get("hand_info") or []
                cards_by_id = _get_bundle_meta(str(DEFAULT_BUNDLE_PATH.resolve())).cards_by_id

                def _cand_cost(act_code: int) -> tuple[int, int]:
                    if PLAY_OFFSET <= act_code < ATTACK_OFFSET:
                        slot = act_code - PLAY_OFFSET
                    else:
                        slot = (act_code - MODE_PLAY_OFFSET) // MAX_SPECIAL_MODES
                    cost_v = -1
                    if 0 <= slot < len(h_info) and isinstance(h_info[slot], dict) and h_info[slot].get("cost") is not None:
                        cost_v = _as_int(h_info[slot].get("cost"), -1)
                    elif 0 <= slot < len(h_cards):
                        cid_v = _as_int(h_cards[slot], 0)
                        cost_v = _as_int((cards_by_id.get(cid_v) or {}).get("cost"), -1)
                    return (cost_v, -act_code)

                play_cands.sort(key=_cand_cost, reverse=True)
                _note_fallback("extra_pp_auto_highest_cost_play")
                return map_swb_action_to_arena_submit(
                    sim,
                    play_cands[0],
                    valid_las,
                    state_resp,
                    fallback_reason_out=fallback_reason_out,
                    forbidden_sigs=forbidden_sigs,
                )
        except (RuntimeError, ValueError) as exc:
            _LOGGER.debug("ExtraPP 动作提交二段映射回退: %s", exc, exc_info=True)
        _note_fallback("extra_pp_unmappable")

    desc = _describe_action_dict(game, aid)

    # 4. 普通出牌 (1..9)
    if PLAY_OFFSET <= aid < ATTACK_OFFSET:
        hi = aid - PLAY_OFFSET
        want_cid = desc.get("card")
        exact = [
            la for la in valid_las
            if la.get("actionType") == "move"
            and la.get("moveKind") == "Play"
            and _as_int(la.get("index"), -1) == hi
        ]
        if not exact and want_cid is not None:
            exact = [
                la for la in valid_las
                if la.get("actionType") == "move"
                and la.get("moveKind") in ("Play", "PlayEnhanced")
                and _as_int(la.get("cardId"), -1) == int(want_cid)
            ]
        for la in exact:
            try:
                sub_notes: list[str] = []
                sub_choices, _ = _extract_subchoice_indices(
                    game, aid, follow_up_actions, la.get("choices"), notes_out=sub_notes
                )
                req = _safe_format(la, override_choices=sub_choices)
                if req is not None:
                    for note in sub_notes:
                        _note_fallback(note)
                    return req
            except ValueError as exc:
                _note_fallback(f"play_choices_unmappable:{exc}")

    # 5. 攻击 (10..39)
    if ATTACK_OFFSET <= aid < EVOLVE_OFFSET:
        rel = aid - ATTACK_OFFSET
        ai = rel // TARGETS_PER_ATTACKER
        ts = rel % TARGETS_PER_ATTACKER
        if ts == 0:
            for la in valid_las:
                if la.get("actionType") == "move" and la.get("moveKind") == "AttackLeader" and _as_int(la.get("index"), -1) == ai:
                    req = _safe_format(la)
                    if req is not None:
                        return req
        else:
            ti = ts - 1
            for la in valid_las:
                if (
                    la.get("actionType") == "move"
                    and la.get("moveKind") == "Attack"
                    and _as_int(la.get("index"), -1) == ai
                    and _as_int(la.get("target"), -1) == ti
                ):
                    req = _safe_format(la)
                    if req is not None:
                        return req

    # 6. 进化 / 启动护符 (40..44)
    if EVOLVE_OFFSET <= aid < CHOICE_OFFSET:
        bi = aid - EVOLVE_OFFSET
        want_mk = "Act" if desc.get("type") == "activate" else "Evolve"
        for la in valid_las:
            if la.get("actionType") == "move" and la.get("moveKind") == want_mk and _as_int(la.get("index"), -1) == bi:
                try:
                    sub_notes = []
                    sub_choices, _ = _extract_subchoice_indices(
                        game, aid, follow_up_actions, la.get("choices"), notes_out=sub_notes
                    )
                    req = _safe_format(la, override_choices=sub_choices)
                    if req is not None:
                        for note in sub_notes:
                            _note_fallback(note)
                        return req
                except ValueError as exc:
                    _note_fallback(f"evolve_choices_unmappable:{exc}")

    # 7. 超进化 (106..110)
    if SUPER_EVOLVE_OFFSET <= aid < USE_EXTRA_PP:
        bi = aid - SUPER_EVOLVE_OFFSET
        for la in valid_las:
            if la.get("actionType") == "move" and la.get("moveKind") == "SuperEvolve" and _as_int(la.get("index"), -1) == bi:
                try:
                    sub_notes = []
                    sub_choices, _ = _extract_subchoice_indices(
                        game, aid, follow_up_actions, la.get("choices"), notes_out=sub_notes
                    )
                    req = _safe_format(la, override_choices=sub_choices)
                    if req is not None:
                        for note in sub_notes:
                            _note_fallback(note)
                        return req
                except ValueError as exc:
                    _note_fallback(f"superevolve_choices_unmappable:{exc}")

    # 8. 特殊模式出牌 / 融合 (79..105)
    if MODE_PLAY_OFFSET <= aid < SUPER_EVOLVE_OFFSET:
        rel = aid - MODE_PLAY_OFFSET
        hi = rel // MAX_SPECIAL_MODES
        special_k = rel % MAX_SPECIAL_MODES
        _, fuse_slot = _extract_subchoice_indices(game, aid, follow_up_actions, None)
        inferred_mk = _infer_special_move_kind(game, aid, desc)

        if inferred_mk == "Fuse" or fuse_slot is not None:
            fuse_las = [
                la for la in valid_las
                if la.get("actionType") == "move"
                and la.get("moveKind") == "Fuse"
                and _as_int(la.get("index"), -1) == hi
            ]
            if fuse_las:
                ordered_fuse: list[dict[str, Any]] = []
                if fuse_slot is not None:
                    ordered_fuse = [la for la in fuse_las if _as_int(la.get("target"), -1) == fuse_slot]
                    ordered_fuse.extend(la for la in fuse_las if la not in ordered_fuse)
                elif len(fuse_las) > 1:
                    # 跨世界未达共识时，用克隆 1-ply 启发式评分择优素材槽而非盲选 fuse_las[0]
                    scored_fuse: list[tuple[float, int, dict[str, Any]]] = []
                    for f_idx, la in enumerate(fuse_las):
                        t_slot = _as_int(la.get("target"), -1)
                        sc = 0.0
                        try:
                            sim = game.clone_game()
                            sim.step(aid)
                            if not sim.terminated and sim.decision_player == 0:
                                for sub_a in sim.legal_actions():
                                    da = _describe_action_dict(sim, sub_a)
                                    opt_tgt = (da.get("option") or {}).get("target") or {}
                                    if isinstance(opt_tgt, dict) and _as_int(opt_tgt.get("slot"), -1) == t_slot:
                                        sim.step(sub_a)
                                        sc = _quick_summary_score(sim, 0)
                                        break
                        except Exception:
                            sc = 0.0
                        scored_fuse.append((sc, -f_idx, la))
                    scored_fuse.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    ordered_fuse = [item[2] for item in scored_fuse]
                else:
                    ordered_fuse = list(fuse_las)

                for la in ordered_fuse:
                    try:
                        raw_fuse_choices = la.get("choices")
                        fuse_norm = _normalize_legal_choices(raw_fuse_choices)
                        if not fuse_norm.valid:
                            raise ValueError(f"无法解析 Fuse legalAction.choices ({fuse_norm.error_reason})")
                        # SV AiRENA 协议：Fuse 的 target 已指定主素材槽位，
                        # choices（如 [0, 1, 2, 3]）为追加融合素材/确认的相对选项，0=确认单素材融合；
                        # 发送手牌槽位（如 [1]/[2]）且缺少终止选择会触发 400 invalid_choices。
                        fuse_override: list[int] | None = None
                        if len(fuse_norm.levels) == 1 and 0 in fuse_norm.levels[0]:
                            fuse_override = [0]
                        req = _safe_format(la, override_choices=fuse_override)
                        if req is not None:
                            return req
                    except ValueError as exc:
                        _note_fallback(f"fuse_choices_unmappable:{exc}")

        # 精确按推断 moveKind 匹配特殊模式（不混入普通 Play）
        sp_only_las = [
            la for la in valid_las
            if la.get("actionType") == "move"
            and la.get("moveKind") in ("PlayEnhanced", "PlayAsAmulet", "PlayAsAccelerate")
            and _as_int(la.get("index"), -1) == hi
        ]
        selected_sp: list[dict[str, Any]] = []
        if inferred_mk in ("PlayEnhanced", "PlayAsAmulet", "PlayAsAccelerate"):
            selected_sp = [la for la in sp_only_las if la.get("moveKind") == inferred_mk]
        if not selected_sp and sp_only_las:
            if len(sp_only_las) == 1:
                selected_sp = sp_only_las
            else:
                pick_idx = special_k if special_k < len(sp_only_las) else 0
                selected_sp = [sp_only_las[pick_idx]] + [la for i, la in enumerate(sp_only_las) if i != pick_idx]
                _note_fallback("special_mode_ambiguous")
        if not selected_sp:
            # 仅当无任何特殊模式合法项时，回退至同槽位普通 Play 并显式记录原因
            plain_play = [
                la for la in valid_las
                if la.get("actionType") == "move"
                and la.get("moveKind") == "Play"
                and _as_int(la.get("index"), -1) == hi
            ]
            if plain_play:
                _note_fallback("special_mode_fallback_to_play")
                selected_sp = plain_play

        for la in selected_sp:
            try:
                sub_notes = []
                ch, _ = _extract_subchoice_indices(
                    game, aid, follow_up_actions, la.get("choices"), notes_out=sub_notes
                )
                req = _safe_format(la, override_choices=ch)
                if req is not None:
                    for note in sub_notes:
                        _note_fallback(note)
                    return req
            except ValueError as exc:
                _note_fallback(f"special_choices_unmappable:{exc}")

    # 9. 确定性安全回退（记录清晰回退原因，优先非 end_turn 的安全合法动作，最后再回退 end_turn）
    want_card = desc.get("card") or desc.get("attacker")
    if want_card is not None:
        for la in valid_las:
            if _as_int(la.get("cardId"), -1) == int(want_card):
                req = _safe_format(la)
                if req is not None:
                    _note_fallback("unmapped_same_card")
                    return req

    for la in valid_las:
        if la.get("actionType") == "end_turn":
            continue
        req = _safe_format(la)
        if req is not None:
            _note_fallback("unmapped_first_legal")
            return req

    for la in valid_las:
        if la.get("actionType") == "end_turn":
            _note_fallback("unmapped_end_turn")
            return _format_submit_from_legal(expected_seq, la)

    _note_fallback("unmapped_forced_end_turn")
    return {"expectedSeq": expected_seq, "actionType": "end_turn"}


class ArenaStateBridge:
    """面向 `ArenaLiveBot` 与复盘采集器的有状态桥接封装。"""

    def __init__(
        self,
        *,
        bundle_path: Path = DEFAULT_BUNDLE_PATH,
        card_name_lookup: dict[str, int] | None = None,
        unknown_log_path: Path | str | None = None,
    ) -> None:
        self.bundle_path = Path(bundle_path).resolve()
        self._meta = _get_bundle_meta(str(self.bundle_path))
        self.card_name_lookup: dict[str, int] = dict(self._meta.cn_name_to_id)
        self.card_name_lookup.update(_load_default_jp_card_names())
        if card_name_lookup:
            self.card_name_lookup.update(card_name_lookup)
        self.unknown_cards_seen: dict[int, dict[str, Any]] = {}
        self._unknown_log_path: Path | None = Path(unknown_log_path) if unknown_log_path else None
        self._logged_unknown_ids: set[int] = set()

    @property
    def bundle_cards(self) -> dict[int, dict[str, Any]]:
        return self._meta.cards_by_id

    def register_card_names(self, mapping: dict[str, int]) -> None:
        self.card_name_lookup.update(mapping)

    def spectate_frame_to_game(
        self,
        frame: dict[str, Any],
        seat: int,
        first_deck: list[int],
        second_deck: list[int],
        first_class: int,
        second_class: int,
        *,
        history: ReplayHistoryTracker | None = None,
        reveal_opponent_hand: bool = True,
        strict_cards: bool = True,
        seed: int = 0,
    ) -> tuple[swb_core.Game, dict[str, Any]]:
        spec = spectate_frame_to_live_spec(
            frame,
            seat,
            first_deck,
            second_deck,
            first_class,
            second_class,
            card_name_lookup=self.card_name_lookup,
            history=history,
            reveal_opponent_hand=reveal_opponent_hand,
            strict_cards=strict_cards,
            seed=seed,
            bundle_path=self.bundle_path,
            unknown_sink=self.unknown_cards_seen,
        )
        game = swb_core.live_build(json.dumps(spec, ensure_ascii=False))
        return game, spec

    def game_state_to_game(
        self,
        state_resp: dict[str, Any],
        own_deck_cards: list[int] | None = None,
        *,
        own_class: int | None = None,
        opp_class: int | None = None,
        strict_cards: bool = False,
        seed: int = 0,
    ) -> tuple[swb_core.Game, dict[str, Any]]:
        _harvest_card_names_from_payload(state_resp.get("battle"), self.card_name_lookup)
        spec = game_state_to_live_spec(
            state_resp,
            own_deck_cards=own_deck_cards,
            own_class=own_class,
            opp_class=opp_class,
            card_name_lookup=self.card_name_lookup,
            strict_cards=strict_cards,
            seed=seed,
            bundle_path=self.bundle_path,
            unknown_sink=self.unknown_cards_seen,
        )
        if self.unknown_cards_seen:
            new_unknown_ids = [cid for cid in self.unknown_cards_seen if cid not in self._logged_unknown_ids]
            if new_unknown_ids:
                try:
                    from svwb_ai.arena.unknown_reporter import flush_unknown_sink

                    flush_unknown_sink(
                        {cid: self.unknown_cards_seen[cid] for cid in new_unknown_ids},
                        report_dir=self._unknown_log_path.parent if self._unknown_log_path is not None else None,
                    )
                except Exception:
                    pass
                if self._unknown_log_path is not None:
                    try:
                        self._unknown_log_path.parent.mkdir(parents=True, exist_ok=True)
                        with self._unknown_log_path.open("a", encoding="utf-8") as fh:
                            for cid in new_unknown_ids:
                                fh.write(json.dumps(self.unknown_cards_seen[cid], ensure_ascii=False) + "\n")
                                self._logged_unknown_ids.add(cid)
                    except OSError as exc:
                        self._logged_unknown_ids.update(new_unknown_ids)
                        _LOGGER.warning(
                            "写入未知卡遥测日志失败 (%s)，已忽略并节流同类告警以不影响实盘出牌: %s",
                            self._unknown_log_path,
                            exc,
                        )
                else:
                    self._logged_unknown_ids.update(new_unknown_ids)
        game = swb_core.live_build(json.dumps(spec, ensure_ascii=False))
        return game, spec

    def recover_action(
        self,
        game: swb_core.Game,
        frame_t: dict[str, Any],
        frame_next: dict[str, Any],
        log_entry: dict[str, Any],
    ) -> int | None:
        return recover_replay_action(
            game,
            frame_t,
            frame_next,
            log_entry,
            card_name_lookup=self.card_name_lookup,
        )

    def map_to_submit(
        self,
        game: swb_core.Game,
        action_id: int,
        legal_actions: list[dict[str, Any]],
        state_resp: dict[str, Any],
        *,
        follow_up_actions: list[int] | None = None,
        fallback_reason_out: list[str] | None = None,
        forbidden_sigs: set[tuple[Any, ...]] | None = None,
    ) -> dict[str, Any]:
        return map_swb_action_to_arena_submit(
            game,
            action_id,
            legal_actions,
            state_resp,
            follow_up_actions=follow_up_actions,
            fallback_reason_out=fallback_reason_out,
            forbidden_sigs=forbidden_sigs,
        )
