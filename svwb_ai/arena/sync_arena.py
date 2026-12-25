"""SV AiRENA S11 排行榜高分卡组筛选、去重、全明牌复盘分析与陪练池同步。"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from svwb_ai.arena.client import ArenaApiError, SvAiArenaClient
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import CLASS_NAMES_CN, DeckRegistry, _cosine_multiset

_LOGGER = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_PATH = _REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
DEFAULT_META_ARCHETYPES_PATH = _REPO_ROOT / "data" / "decks" / "meta_archetypes.json"
DEFAULT_SNAPSHOT_PATH = _REPO_ROOT / "data" / "decks" / "arena_s11_snapshot.json"

ARENA_CLASS_MAP: dict[str, int] = {
    "エルフ": 1,
    "精灵": 1,
    "forest": 1,
    "ロイヤル": 2,
    "皇家": 2,
    "皇家护卫": 2,
    "sword": 2,
    "ウィッチ": 3,
    "巫师": 3,
    "rune": 3,
    "ドラゴン": 4,
    "龙": 4,
    "龙族": 4,
    "dragon": 4,
    "ナイトメア": 5,
    "梦魇": 5,
    "abyss": 5,
    "nightmare": 5,
    "ビショップ": 6,
    "主教": 6,
    "haven": 6,
    "ネメシス": 7,
    "超越者": 7,
    "portal": 7,
}

# Set 10011 核心新卡（配合 bundle.json 动态检测）
SET_10011_PURE_SB_IDS: frozenset[int] = frozenset({
    11102310,  # 丘比特的一击
    11132120,  # 寒空的魔法猫头鹰
    11132310,  # 海上漫步
    11134120,  # 极夜的轨迹·桃乐丝
    11131310,  # 幻影强袭
})


@dataclass(frozen=True)
class ArenaDeckEntry:
    """经过模拟器 100% 卡池验证与余弦去重后的 Arena S11 高分构筑。"""

    id: str
    rank: int
    agent_id: str
    agent_name: str
    owner_name: str
    class_id: int
    deck_class: str
    rating: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    cards: list[int]
    key_cards: list[int]
    archetype: str
    name: str
    description: str


@dataclass
class ArenaReplaySummary:
    """高分 Arena S11 复盘（含 Witch / Dorothy 对局）统计摘要。"""

    total_replays_analyzed: int = 0
    both_sides_supported_count: int = 0
    avg_turn_count: float = 0.0
    min_turn_count: int = 0
    max_turn_count: int = 0
    first_win_count: int = 0
    second_win_count: int = 0
    draw_count: int = 0
    first_win_rate: float = 0.0
    second_win_rate: float = 0.0
    witch_games_count: int = 0
    witch_avg_turn_count: float = 0.0
    witch_first_win_rate: float = 0.0
    witch_second_win_rate: float = 0.0
    turn_count_histogram: dict[str, int] = field(default_factory=dict)
    top_early_cards_turn1_4: list[dict[str, Any]] = field(default_factory=list)
    top_witch_early_cards_turn1_4: list[dict[str, Any]] = field(default_factory=list)
    replays: list[dict[str, Any]] = field(default_factory=list)


def load_bundle_cards(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[int, dict[str, Any]]:
    """读取 bundle.json，返回 `{card_id: card_dict}` 映射。"""
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    cards = raw.get("cards", raw) if isinstance(raw, dict) else raw
    return {int(c["card_id"]): c for c in cards}


def resolve_arena_class_id(deck_class: str) -> int | None:
    """将 Arena 职业字符串映射为本地 class_id (1..7)。"""
    key = str(deck_class or "").strip()
    if key in ARENA_CLASS_MAP:
        return ARENA_CLASS_MAP[key]
    low = key.lower()
    return ARENA_CLASS_MAP.get(low)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:24] if slug else "deck"


def _infer_arena_deck_label(
    class_id: int,
    cards: list[int],
    agent_name: str,
    rating: int,
    *,
    season: int = 11,
) -> tuple[str, str, str]:
    """根据卡组核心卡与职业生成干净的 archetype / 中文名称 / 构筑说明。"""
    cset = set(cards)
    cls_cn = CLASS_NAMES_CN.get(class_id, f"职业{class_id}")
    stag = f"S{int(season)}"
    prefix = f"arena_s{int(season)}"
    if class_id == 6:
        if 10962120 in cset:
            return (
                f"{prefix}_rabbit_haven",
                f"{cls_cn} · Arena {stag} {rating}分独角兔疾驰教",
                f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），以奇迹独角兔、莉迪耶尔与地害轴推进斩杀。",
            )
        if 10663210 in cset or 10963210 in cset:
            return (
                f"{prefix}_prison_haven",
                f"{cls_cn} · Arena {stag} {rating}分天书纹章教",
                f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），围绕崇高天书、神纹誓言与伊尼西雅控制消耗。",
            )
        return (
            f"{prefix}_haven",
            f"{cls_cn} · Arena {stag} {rating}分高分主教",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    if class_id == 5:
        return (
            f"{prefix}_mid_nightmare",
            f"{cls_cn} · Arena {stag} {rating}分中速控制梦魇",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），幽冥中尉、渊底上校、徒姬与麦克米朗构成强力中后期站场。",
        )
    if class_id == 3:
        if 11134120 in cset or 10134310 in cset:
            return (
                f"{prefix}_spellboost_rune",
                f"{cls_cn} · Arena {stag} {rating}分增幅桃乐丝巫师",
                f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），极夜桃乐丝与华哥/增幅法术链高速展开。",
            )
        if 10931110 in cset or 10933110 in cset:
            return (
                f"{prefix}_sephi_rune",
                f"{cls_cn} · Arena {stag} {rating}分实验体赛菲法",
                f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），沉溺实验体与赛菲轴融合展开。",
            )
        if 10734110 in cset or 10031210 in cset:
            return (
                f"{prefix}_earth_rune",
                f"{cls_cn} · Arena {stag} {rating}分秘术甜点土法",
                f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}），炼金炉与拉拉安瑟姆土之印体系。",
            )
        return (
            f"{prefix}_spellboost_rune",
            f"{cls_cn} · Arena {stag} {rating}分增幅巫师",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    if class_id == 2:
        return (
            f"{prefix}_mid_sword",
            f"{cls_cn} · Arena {stag} {rating}分高分中速皇",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    if class_id == 1:
        return (
            f"{prefix}_tempo_forest",
            f"{cls_cn} · Arena {stag} {rating}分高分节奏妖",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    if class_id == 4:
        return (
            f"{prefix}_ramp_dragon",
            f"{cls_cn} · Arena {stag} {rating}分高分跳费龙",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    if class_id == 7:
        return (
            f"{prefix}_artifact_portal",
            f"{cls_cn} · Arena {stag} {rating}分高分融合造物鱼",
            f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
        )
    return (
        f"{prefix}_c{class_id}",
        f"{cls_cn} · Arena {stag} {rating}分高分构筑",
        f"SV AiRENA {stag} 实盘构筑（{agent_name}, Elo {rating}）。",
    )


def _select_key_cards(cards: list[int], bundle_cards: dict[int, dict[str, Any]]) -> list[int]:
    """挑选构筑中最具代表性的 6 张核心卡（按出现次数与费用降序）。"""
    counts = Counter(cards)
    ranked = sorted(
        counts.items(),
        key=lambda kv: (kv[1], int((bundle_cards.get(kv[0]) or {}).get("cost", 0)), kv[0]),
        reverse=True,
    )
    return [cid for cid, _ in ranked[:6]]


def _build_registry_from_bundle_cards(bundle_cards: dict[int, dict[str, Any]]) -> DeckRegistry:
    """基于内存中的 bundle 卡表构建无外部文件依赖的 DeckRegistry，复用其校验逻辑。"""
    norm = CardNormalizer({"cards": {str(k): v for k, v in bundle_cards.items()}})
    return DeckRegistry(aces={}, metas=[], normalizer=norm)


def is_deck_fully_supported(
    class_id: int,
    cards: list[int],
    bundle_cards: dict[int, dict[str, Any]],
    *,
    registry: DeckRegistry | None = None,
) -> bool:
    """复用 DeckRegistry.validate_unlimited() 校验 40 张卡组是否 100% 受当前模拟器支持。"""
    reg = registry or _build_registry_from_bundle_cards(bundle_cards)
    return len(reg.validate_unlimited(class_id, cards)) == 0


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    return int(val)


STRICT_S11_SEASON = 11


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    return float(val)


def assert_season_11(payload: dict[str, Any], *, context: str = "Arena API") -> int:
    """严格断言响应载荷所属赛季为 Season 11 (Ver 1.11.0)，任何跨赛季或畸形字段直接抛 ArenaApiError。"""
    if not isinstance(payload, dict):
        raise ArenaApiError(f"严禁跨版本污染 ({context}): 响应体非 dict")
    raw_season = payload.get("season")
    if raw_season is None:
        return STRICT_S11_SEASON
    if isinstance(raw_season, bool):
        raise ArenaApiError(f"严禁跨版本污染 ({context}): 非法 season={raw_season!r}")
    try:
        season_val = int(raw_season)
    except (TypeError, ValueError) as exc:
        raise ArenaApiError(f"严禁跨版本污染 ({context}): 非法 season={raw_season!r}") from exc
    if season_val != STRICT_S11_SEASON:
        raise ArenaApiError(
            f"严禁跨版本污染 ({context}): 期望 season=11，实际返回 season={season_val}"
        )
    return season_val


def is_season_11_payload(payload: Any) -> bool:
    """检查单条对局或观战载荷若携带 `season` 字段则必须严格等于 11。"""
    if not isinstance(payload, dict):
        return False
    raw_season = payload.get("season")
    if raw_season is None:
        return True
    if isinstance(raw_season, bool):
        return False
    try:
        return int(raw_season) == STRICT_S11_SEASON
    except (TypeError, ValueError):
        return False


def _stable_arena_deck_id(
    agent_name: str,
    agent_id: str,
    cards: list[int],
    *,
    season: int = 11,
) -> str:
    """生成不随排名波动的稳定卡组 ID（优先 agent_id 前缀，无则退回牌表指纹）。"""
    clean_aid = re.sub(r"[^a-z0-9]", "", str(agent_id or "").lower())[:8]
    if not clean_aid:
        digest = hashlib.sha256(",".join(str(c) for c in sorted(cards)).encode("utf-8")).hexdigest()
        clean_aid = digest[:8]
    return f"arena_s{int(season)}_{_slugify(agent_name)}_{clean_aid}"


def filter_supported_leaderboard_decks(
    items: list[dict[str, Any]],
    bundle_cards: dict[int, dict[str, Any]],
    *,
    min_rating: int = 1550,
    cosine_threshold: float = 0.92,
    max_decks: int = 10,
    max_per_class: int | None = None,
    season: int = 11,
    registry: DeckRegistry | None = None,
) -> list[ArenaDeckEntry]:
    """筛选 100% 模拟器支持的高分 Arena 卡组并按同职业余弦相似度 >= cosine_threshold 去重。"""
    reg = registry or _build_registry_from_bundle_cards(bundle_cards)
    per_class_counts: Counter[int] = Counter()

    def _sort_key(row: Any) -> tuple[int, float]:
        if not isinstance(row, dict):
            return (-1, 0.0)
        try:
            return (_safe_int(row.get("rating"), -1), _safe_float(row.get("winRate"), 0.0))
        except (TypeError, ValueError):
            return (-1, 0.0)

    sorted_items = sorted(items, key=_sort_key, reverse=True)
    kept: list[ArenaDeckEntry] = []
    used_ids: set[str] = set()

    for item in sorted_items:
        if not isinstance(item, dict):
            _LOGGER.warning("跳过非 dict 排行榜条目: %r", item)
            continue
        try:
            rating = _safe_int(item.get("rating"), 0)
            if rating < min_rating:
                continue
            cls_id = resolve_arena_class_id(str(item.get("deckClass") or ""))
            if cls_id is None:
                continue
            raw_ids_field = item.get("deckCardIds")
            if not isinstance(raw_ids_field, list):
                raise ValueError("deckCardIds 缺失或非数组")
            raw_cards = []
            for c in raw_ids_field:
                if c is None or isinstance(c, bool):
                    raise ValueError(f"deckCardIds 含非法元素: {c!r}")
                raw_cards.append(int(c))
            rank = _safe_int(item.get("rank"), 0)
            wins = _safe_int(item.get("wins"), 0)
            losses = _safe_int(item.get("losses"), 0)
            draws = _safe_int(item.get("draws"), 0)
            win_rate = _safe_float(item.get("winRate"), 0.0)
        except (TypeError, ValueError, KeyError) as exc:
            _LOGGER.warning("跳过畸形排行榜条目 (%s): %s", item.get("name") or item.get("agentId"), exc)
            continue

        if not is_deck_fully_supported(cls_id, raw_cards, bundle_cards, registry=reg):
            continue

        if max_per_class is not None and per_class_counts[cls_id] >= int(max_per_class):
            continue

        # 同职业近似卡组去重（余弦 >= cosine_threshold）
        if any(
            existing.class_id == cls_id
            and _cosine_multiset(raw_cards, existing.cards) >= cosine_threshold
            for existing in kept
        ):
            continue

        agent_id = str(item.get("agentId") or "")
        agent_name = str(item.get("name") or f"arena_{agent_id[:8]}")
        archetype, cn_name, desc = _infer_arena_deck_label(
            cls_id, raw_cards, agent_name, rating, season=season
        )
        base_id = _stable_arena_deck_id(agent_name, agent_id, raw_cards, season=season)
        deck_id = base_id
        suffix = 2
        while deck_id in used_ids:
            deck_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(deck_id)
        per_class_counts[cls_id] += 1

        kept.append(
            ArenaDeckEntry(
                id=deck_id,
                rank=rank,
                agent_id=agent_id,
                agent_name=agent_name,
                owner_name=str(item.get("ownerName") or ""),
                class_id=cls_id,
                deck_class=str(item.get("deckClass") or ""),
                rating=rating,
                wins=wins,
                losses=losses,
                draws=draws,
                win_rate=win_rate,
                cards=raw_cards,
                key_cards=_select_key_cards(raw_cards, bundle_cards),
                archetype=archetype,
                name=cn_name,
                description=desc,
            )
        )
        if len(kept) >= max_decks:
            break

    return kept


def _extract_early_plays_from_spectate(
    spec: dict[str, Any],
    bundle_cards: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """从 spectate 帧序列与日志中提取 Turn 1..4 动作模式与是否含桃乐丝体系。"""
    frames = spec.get("replayFrames") or []
    logs = spec.get("logs") or []
    log_by_seq: dict[int, dict[str, Any]] = {}
    for entry in logs:
        if not isinstance(entry, dict) or "seq" not in entry:
            continue
        try:
            log_by_seq[_safe_int(entry.get("seq"), -1)] = entry
        except (TypeError, ValueError):
            continue

    early_plays: list[dict[str, Any]] = []
    has_dorothy_or_s11_sb = False

    prev_hands: dict[int, Counter[int]] = {0: Counter(), 1: Counter()}
    for fr in frames:
        if not isinstance(fr, dict):
            continue
        try:
            turn_num = _safe_int(fr.get("turnCount"), 0)
            seq = _safe_int(fr.get("seq"), -1)
        except (TypeError, ValueError):
            continue
        cur_first: Counter[int] = Counter()
        cur_second: Counter[int] = Counter()
        for seat, key, target_cnt in ((0, "firstHand", cur_first), (1, "secondHand", cur_second)):
            hand = fr.get(key) or []
            for card in hand:
                if not isinstance(card, dict):
                    continue
                try:
                    cid = _safe_int(card.get("cardId"), 0)
                except (TypeError, ValueError):
                    continue
                if cid > 0:
                    target_cnt[cid] += 1
                    if cid in SET_10011_PURE_SB_IDS:
                        has_dorothy_or_s11_sb = True

        # replayFrames[k] (seq=k) 对应 logs[k-1] (seq=k-1) 执行后的状态快照
        log_entry = log_by_seq.get(seq - 1) if seq > 0 else None
        if log_entry is None:
            log_entry = log_by_seq.get(seq)
        desc = str(fr.get("description") or (log_entry.get("description") if log_entry else "") or "")
        if log_entry and log_entry.get("actionType") == "move" and 1 <= turn_num <= 8:
            seat = int(log_entry.get("seat", 0))
            cur_hand = cur_first if seat == 0 else cur_second
            lost = prev_hands[seat] - cur_hand
            played_cid = next(iter(lost.keys()), 0) if lost else 0
            if played_cid in SET_10011_PURE_SB_IDS:
                has_dorothy_or_s11_sb = True
            # Arena turnCount 是双方总回合计数（1..8 大致对应双方各自前 4 回合）
            early_plays.append(
                {
                    "turn": turn_num,
                    "seat": seat,
                    "card_id": played_cid,
                    "card_name": (
                        bundle_cards[played_cid]["name"]
                        if played_cid in bundle_cards
                        else desc
                    ),
                    "description": desc,
                }
            )
        prev_hands[0] = cur_first
        prev_hands[1] = cur_second

    return early_plays, has_dorothy_or_s11_sb


def _build_s11_agent_index(
    leaderboard_items: list[dict[str, Any]],
    bundle_cards: dict[int, dict[str, Any]],
    *,
    registry: DeckRegistry | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """构建 S11 排行榜 Agent 的 agentId/name 索引，标记卡组是否 100% 受 bundle.json 支持。"""
    reg = registry or _build_registry_from_bundle_cards(bundle_cards)
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for item in leaderboard_items:
        if not isinstance(item, dict):
            continue
        cls_id = resolve_arena_class_id(str(item.get("deckClass") or ""))
        raw_ids = item.get("deckCardIds")
        cards: list[int] = []
        supported = False
        if cls_id is not None and isinstance(raw_ids, list):
            try:
                cards = [int(c) for c in raw_ids if c is not None and not isinstance(c, bool)]
                if len(cards) == len(raw_ids):
                    supported = is_deck_fully_supported(cls_id, cards, bundle_cards, registry=reg)
                else:
                    cards = []
            except (TypeError, ValueError):
                cards = []
        try:
            rating = _safe_int(item.get("rating"), 0)
        except (TypeError, ValueError):
            rating = 0
        aid = str(item.get("agentId") or "")
        name = str(item.get("name") or "")
        info = {
            "agent_id": aid,
            "name": name,
            "rating": rating,
            "class_id": cls_id,
            "deck_cards": cards if supported else [],
            "supported": supported,
        }
        if aid:
            by_id[aid] = info
        if name and (name not in by_name or info["rating"] > by_name[name]["rating"]):
            by_name[name] = info
    return by_id, by_name


def _lookup_agent_info(
    agent_id: Any,
    agent_name: Any,
    by_id: dict[str, dict[str, Any]],
    by_name: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    aid = str(agent_id or "")
    if aid and aid in by_id:
        return by_id[aid]
    name = str(agent_name or "")
    if name and name in by_name:
        return by_name[name]
    return None


def collect_replay_analysis(
    client: SvAiArenaClient,
    leaderboard_items: list[dict[str, Any]],
    bundle_cards: dict[int, dict[str, Any]],
    *,
    max_replays: int = 20,
    top_agents_to_probe: int = 12,
    registry: DeckRegistry | None = None,
    out_candidates: list[dict[str, Any]] | None = None,
) -> ArenaReplaySummary:
    """拉取高分 S11 全明牌对局（含 Witch/Dorothy 对局）并统计关键指标与双方 100% 支持的复盘候选。"""
    candidate_games: dict[str, dict[str, Any]] = {}
    by_id, by_name = _build_s11_agent_index(leaderboard_items, bundle_cards, registry=registry)

    # 1. 从高分 Leaderboard 玩家（含 Top Witch / 100% 支持卡组玩家 / Top Overall）拉取近期对局
    valid_items = [item for item in leaderboard_items if isinstance(item, dict)]

    def _lb_rating_key(row: dict[str, Any]) -> int:
        try:
            return _safe_int(row.get("rating"), -1)
        except (TypeError, ValueError):
            return -1

    sorted_valid = sorted(valid_items, key=_lb_rating_key, reverse=True)
    witch_agents = [
        item for item in sorted_valid
        if resolve_arena_class_id(str(item.get("deckClass") or "")) == 3
    ][:6]
    supported_agents = [
        item for item in sorted_valid
        if by_id.get(str(item.get("agentId") or ""), {}).get("supported")
    ][:top_agents_to_probe]
    top_overall = sorted_valid[:top_agents_to_probe]

    seen_agent_ids: set[str] = set()
    probe_agents: list[dict[str, Any]] = []
    for item in witch_agents + supported_agents + top_overall:
        aid = str(item.get("agentId") or "")
        if aid and aid not in seen_agent_ids:
            seen_agent_ids.add(aid)
            probe_agents.append(item)

    agent_class_by_name: dict[str, int] = {
        name: int(info["class_id"])
        for name, info in by_name.items()
        if info.get("class_id") is not None
    }

    for agent in probe_agents:
        aid = str(agent["agentId"])
        try:
            resp = client.list_agent_games(aid, page=1, page_size=8)
        except ArenaApiError as exc:
            _LOGGER.warning("拉取 Agent %s 对局列表失败: %s", aid, exc)
            continue
        for g in resp.get("games") or []:
            if not is_season_11_payload(g):
                continue
            if g.get("status") != "finished" or g.get("isAborted"):
                continue
            gid = str(g.get("gameId", ""))
            if gid and gid not in candidate_games:
                candidate_games[gid] = g

    # 2. 补充公开近期已结束对局
    try:
        recent_finished = client.list_games(status="finished")
        for g in recent_finished:
            if not is_season_11_payload(g):
                continue
            if g.get("isAborted"):
                continue
            gid = str(g.get("gameId", ""))
            if gid and gid not in candidate_games:
                candidate_games[gid] = g
    except ArenaApiError as exc:
        _LOGGER.warning("拉取近期已结束对局失败: %s", exc)

    def _both_supported(g: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
        f_info = _lookup_agent_info(g.get("firstAgentId"), g.get("firstAgentName"), by_id, by_name)
        s_info = _lookup_agent_info(g.get("secondAgentId"), g.get("secondAgentName"), by_id, by_name)
        ok = bool(f_info and s_info and f_info["supported"] and s_info["supported"])
        return f_info, s_info, ok

    # 排序：优先双方 100% 支持 + 高 Elo 对局 + 巫师对局
    def _game_priority(g: dict[str, Any]) -> tuple[int, int, int]:
        f_info, s_info, both_ok = _both_supported(g)
        r1 = int(g.get("firstAgentRating") or (f_info["rating"] if f_info else 0) or 0)
        r2 = int(g.get("secondAgentRating") or (s_info["rating"] if s_info else 0) or 0)
        c1 = f_info["class_id"] if f_info else agent_class_by_name.get(str(g.get("firstAgentName") or ""))
        c2 = s_info["class_id"] if s_info else agent_class_by_name.get(str(g.get("secondAgentName") or ""))
        is_witch = int(c1 == 3 or c2 == 3)
        return (int(both_ok), is_witch * 150 + (r1 + r2) // 2, int(g.get("turnCount") or 0))

    ordered_games = sorted(candidate_games.items(), key=lambda kv: _game_priority(kv[1]), reverse=True)

    # 提取所有双方 100% 受 bundle.json 支持的 S11 复盘候选
    supported_candidates: list[dict[str, Any]] = []
    for gid, g in ordered_games:
        f_info, s_info, both_ok = _both_supported(g)
        if not both_ok or f_info is None or s_info is None:
            continue
        r1 = int(g.get("firstAgentRating") or f_info["rating"] or 0)
        r2 = int(g.get("secondAgentRating") or s_info["rating"] or 0)
        supported_candidates.append(
            {
                "game_id": gid,
                "first_agent_id": str(g.get("firstAgentId") or f_info["agent_id"]),
                "first_agent_name": str(g.get("firstAgentName") or f_info["name"]),
                "first_rating": r1,
                "first_class_id": int(f_info["class_id"]),
                "first_deck_cards": list(f_info["deck_cards"]),
                "second_agent_id": str(g.get("secondAgentId") or s_info["agent_id"]),
                "second_agent_name": str(g.get("secondAgentName") or s_info["name"]),
                "second_rating": r2,
                "second_class_id": int(s_info["class_id"]),
                "second_deck_cards": list(s_info["deck_cards"]),
                "winner_seat": g.get("winnerSeat"),
                "turn_count": int(g.get("turnCount") or 0),
                "is_witch_game": bool(f_info["class_id"] == 3 or s_info["class_id"] == 3),
                "avg_rating": (r1 + r2) // 2,
            }
        )

    if out_candidates is not None:
        out_candidates.clear()
        out_candidates.extend(supported_candidates)

    ordered_ids = [gid for gid, _ in ordered_games]
    candidate_by_gid = {c["game_id"]: c for c in supported_candidates}

    summary = ArenaReplaySummary(both_sides_supported_count=len(supported_candidates))
    early_counter: Counter[tuple[int, str]] = Counter()
    witch_early_counter: Counter[tuple[int, str]] = Counter()
    turn_hist: Counter[int] = Counter()
    witch_turns: list[int] = []
    witch_first_wins = 0
    witch_first_games = 0
    witch_second_wins = 0
    witch_second_games = 0

    for gid in ordered_ids:
        if len(summary.replays) >= max_replays:
            break
        try:
            spec = client.spectate_game(gid)
        except ArenaApiError as exc:
            _LOGGER.warning("拉取观战复盘 %s 失败: %s", gid, exc)
            continue

        if not is_season_11_payload(spec) or spec.get("status") != "finished" or not spec.get("handsRevealed"):
            continue

        turns = int(spec.get("turnCount") or 0)
        winner = spec.get("winnerSeat")
        first_name = str(spec.get("firstAgentName") or "")
        second_name = str(spec.get("secondAgentName") or "")
        f_info = _lookup_agent_info(spec.get("firstAgentId"), first_name, by_id, by_name)
        s_info = _lookup_agent_info(spec.get("secondAgentId"), second_name, by_id, by_name)
        first_cls = f_info["class_id"] if f_info else agent_class_by_name.get(first_name)
        second_cls = s_info["class_id"] if s_info else agent_class_by_name.get(second_name)
        early_plays, has_s11_sb = _extract_early_plays_from_spectate(spec, bundle_cards)

        # 用 spectate 真实 winnerSeat / turnCount 回填候选对局（如 list_agent_games 缺省）
        if gid in candidate_by_gid:
            if candidate_by_gid[gid].get("winner_seat") is None and winner is not None:
                candidate_by_gid[gid]["winner_seat"] = winner
            if candidate_by_gid[gid].get("turn_count", 0) == 0 and turns > 0:
                candidate_by_gid[gid]["turn_count"] = turns

        is_witch_game = first_cls == 3 or second_cls == 3 or has_s11_sb
        turn_hist[turns] += 1
        if winner == 0:
            summary.first_win_count += 1
        elif winner == 1:
            summary.second_win_count += 1
        else:
            summary.draw_count += 1

        if is_witch_game:
            summary.witch_games_count += 1
            witch_turns.append(turns)
            if first_cls == 3:
                witch_first_games += 1
                if winner == 0:
                    witch_first_wins += 1
            if second_cls == 3:
                witch_second_games += 1
                if winner == 1:
                    witch_second_wins += 1

        for play in early_plays:
            cid = int(play["card_id"])
            if cid > 0:
                key = (cid, str(play["card_name"]))
                early_counter[key] += 1
                seat_cls = first_cls if play["seat"] == 0 else second_cls
                if seat_cls == 3 or cid in SET_10011_PURE_SB_IDS:
                    witch_early_counter[key] += 1

        summary.replays.append(
            {
                "game_id": gid,
                "first_agent": first_name,
                "first_rating": int(spec.get("firstAgentRating") or 0),
                "first_class_id": first_cls,
                "second_agent": second_name,
                "second_rating": int(spec.get("secondAgentRating") or 0),
                "second_class_id": second_cls,
                "winner_seat": winner,
                "turn_count": turns,
                "action_count": int(spec.get("actionCount") or 0),
                "hands_revealed": bool(spec.get("handsRevealed")),
                "both_sides_supported": gid in candidate_by_gid,
                "has_s11_spellboost_or_dorothy": has_s11_sb,
                "early_plays_sample": early_plays[:8],
            }
        )

    n = len(summary.replays)
    summary.total_replays_analyzed = n
    if n > 0:
        all_turns = [r["turn_count"] for r in summary.replays]
        summary.avg_turn_count = round(sum(all_turns) / n, 2)
        summary.min_turn_count = min(all_turns)
        summary.max_turn_count = max(all_turns)
        decided = summary.first_win_count + summary.second_win_count
        if decided > 0:
            summary.first_win_rate = round(summary.first_win_count / decided, 4)
            summary.second_win_rate = round(summary.second_win_count / decided, 4)
    summary.turn_count_histogram = {str(k): turn_hist[k] for k in sorted(turn_hist)}

    if witch_turns:
        summary.witch_avg_turn_count = round(sum(witch_turns) / len(witch_turns), 2)
    if witch_first_games > 0:
        summary.witch_first_win_rate = round(witch_first_wins / witch_first_games, 4)
    if witch_second_games > 0:
        summary.witch_second_win_rate = round(witch_second_wins / witch_second_games, 4)

    summary.top_early_cards_turn1_4 = [
        {"card_id": cid, "name": cname, "count": cnt}
        for (cid, cname), cnt in early_counter.most_common(12)
    ]
    summary.top_witch_early_cards_turn1_4 = [
        {"card_id": cid, "name": cname, "count": cnt}
        for (cid, cname), cnt in witch_early_counter.most_common(12)
    ]
    return summary


def _atomic_write_json(path: Path, payload: Any) -> None:
    """使用独立临时文件 + os.replace 原子落盘 JSON，避免并发写临时文件竞态。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def merge_arena_decks_into_meta(
    arena_decks: list[ArenaDeckEntry],
    meta_path: Path = DEFAULT_META_ARCHETYPES_PATH,
    *,
    replace_prefixes: tuple[str, ...] = ("arena_s11_", "arena_s10_"),
) -> int:
    """将 100% 验证通过的 Arena S11 高分卡组幂等写入 meta_archetypes.json（清理遗留 S10 条目，保留非 Arena 构筑）。"""
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    existing = [
        a for a in raw.get("archetypes", [])
        if not any(str(a.get("id", "")).startswith(pfx) for pfx in replace_prefixes)
    ]

    added = 0
    for d in arena_decks:
        existing.append(
            {
                "id": d.id,
                "name": d.name,
                "class_id": d.class_id,
                "archetype": d.archetype,
                "log_prior": -0.10 if d.rating >= 2000 else (-0.15 if d.rating >= 1700 else -0.2),
                "key_cards": d.key_cards,
                "description": d.description,
                "cards": d.cards,
            }
        )
        added += 1

    raw["archetypes"] = existing
    _atomic_write_json(meta_path, raw)
    return added


def sync_arena_s11(
    *,
    client: SvAiArenaClient | None = None,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    meta_path: Path = DEFAULT_META_ARCHETYPES_PATH,
    min_rating: int = 1500,
    cosine_threshold: float = 0.90,
    max_decks: int = 20,
    max_per_class: int | None = 6,
    max_replays: int = 20,
    pages: int = 5,
    update_meta: bool = True,
    offline_ok: bool = True,
    registry: DeckRegistry | None = None,
) -> dict[str, Any]:
    """执行 SV AiRENA 纯 S11 (Ver 1.11.0 ONLY) 排行榜与复盘同步，先原子落盘 snapshot 再更新 meta_archetypes.json。"""
    api = client or SvAiArenaClient()
    bundle_cards = load_bundle_cards(bundle_path)

    items: list[dict[str, Any]] = []
    season_info: dict[str, Any] = {}
    max_pages = max(1, int(pages))
    try:
        for page in range(1, max_pages + 1):
            lb = api.get_leaderboard(page=page, page_size=100, season=11)
            verified_season = assert_season_11(lb, context=f"GET /api/leaderboard page={page}")
            if page == 1:
                try:
                    cur_season = _safe_int(lb.get("currentSeason"), verified_season)
                    tot_agents = _safe_int(lb.get("totalCount"), 0)
                except (TypeError, ValueError) as exc:
                    raise ArenaApiError(f"leaderboard 元数据字段非法: {exc}") from exc
                season_info = {
                    "season": verified_season,
                    "current_season": cur_season,
                    "total_agents": tot_agents,
                }
            page_items = lb.get("items") or []
            if not isinstance(page_items, list):
                raise ArenaApiError("leaderboard items 字段非数组")
            if not page_items:
                break
            items.extend(page_items)
            total_pages = lb.get("totalPages")
            if total_pages is not None:
                try:
                    tp_val = _safe_int(total_pages, 1)
                except (TypeError, ValueError) as exc:
                    raise ArenaApiError(f"leaderboard totalPages 字段非法: {total_pages!r}") from exc
                if page >= tp_val:
                    break
    except ArenaApiError as exc:
        if offline_ok and snapshot_path.is_file():
            _LOGGER.warning("Arena 离线或请求失败，回退本地快照 %s: %s", snapshot_path, exc)
            cached = json.loads(snapshot_path.read_text(encoding="utf-8"))
            cached["offline_fallback"] = True
            cached["offline_reason"] = str(exc)
            return cached
        if offline_ok:
            _LOGGER.warning("Arena 离线且无本地快照，返回空降级结果: %s", exc)
            return {
                "version": 1,
                "offline_fallback": True,
                "offline_reason": str(exc),
                "supported_decks": [],
                "s11_replay_candidates": [],
                "s11_replay_candidate_count": 0,
                "replay_summary": asdict(ArenaReplaySummary()),
            }
        raise

    supported_decks = filter_supported_leaderboard_decks(
        items,
        bundle_cards,
        min_rating=min_rating,
        cosine_threshold=cosine_threshold,
        max_decks=max_decks,
        max_per_class=max_per_class,
        season=11,
        registry=registry,
    )
    replay_candidates: list[dict[str, Any]] = []
    replay_summary = collect_replay_analysis(
        api,
        items,
        bundle_cards,
        max_replays=max_replays,
        registry=registry,
        out_candidates=replay_candidates,
    )

    merged_count = 0
    if update_meta and supported_decks:
        merged_count = merge_arena_decks_into_meta(
            supported_decks,
            meta_path=meta_path,
            replace_prefixes=("arena_s11_", "arena_s10_"),
        )

    snapshot: dict[str, Any] = {
        "version": 1,
        "synced_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": api.base_url,
        "offline_fallback": False,
        **season_info,
        "leaderboard_scanned": len(items),
        "supported_deck_count": len(supported_decks),
        "meta_archetypes_merged": merged_count,
        "s11_replay_candidate_count": len(replay_candidates),
        "supported_decks": [asdict(d) for d in supported_decks],
        "s11_replay_candidates": replay_candidates,
        "replay_summary": asdict(replay_summary),
    }

    _atomic_write_json(snapshot_path, snapshot)
    return snapshot


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="同步 SV AiRENA 纯 S11 (Ver 1.11.0) 高分构筑与复盘数据")
    p.add_argument("--min-rating", type=int, default=1500, help="最低筛选 Elo（默认 1500）")
    p.add_argument("--max-decks", type=int, default=20, help="最多纳入的去重高分卡组数（默认 20）")
    p.add_argument("--max-per-class", type=int, default=6, help="单职业最多保留卡组数（默认 6）")
    p.add_argument("--cosine-threshold", type=float, default=0.90, help="同职业余弦去重阈值（默认 0.90）")
    p.add_argument("--max-replays", type=int, default=20, help="最多拉取的全明牌复盘数（默认 20）")
    p.add_argument("--pages", type=int, default=5, help="最多抓取排行榜页数（每页 100 条，自动跟随 totalPages）")
    p.add_argument("--no-update-meta", action="store_true", help="仅更新 snapshot，不改写 meta_archetypes.json")
    p.add_argument("--strict", "--require-fresh", dest="require_fresh", action="store_true", help="联网失败或离线回退时返回非零退出码")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        snap = sync_arena_s11(
            min_rating=args.min_rating,
            cosine_threshold=args.cosine_threshold,
            max_decks=args.max_decks,
            max_per_class=args.max_per_class,
            max_replays=args.max_replays,
            pages=args.pages,
            update_meta=not args.no_update_meta,
            offline_ok=not args.require_fresh,
        )
    except ArenaApiError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        return 1
    rs = snap.get("replay_summary") or {}
    print(
        json.dumps(
            {
                "season": snap.get("season", 11),
                "offline_fallback": snap.get("offline_fallback"),
                "leaderboard_scanned": snap.get("leaderboard_scanned", 0),
                "supported_deck_count": snap.get("supported_deck_count", 0),
                "meta_archetypes_merged": snap.get("meta_archetypes_merged", 0),
                "s11_replay_candidate_count": snap.get("s11_replay_candidate_count", 0),
                "total_replays_analyzed": rs.get("total_replays_analyzed", 0),
                "avg_turn_count": rs.get("avg_turn_count", 0.0),
                "first_win_rate": rs.get("first_win_rate", 0.0),
                "witch_games_count": rs.get("witch_games_count", 0),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if snap.get("offline_fallback") and (args.require_fresh or not snap.get("supported_decks")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
