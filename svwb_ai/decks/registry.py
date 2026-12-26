"""无限制全卡池牌组注册中心、合法性校验与王牌卡组余弦路由。"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from svwb_ai.cards.master_sync import CardNormalizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACE_DECKS_PATH = _REPO_ROOT / "data" / "decks" / "ace_decks.json"
DEFAULT_META_ARCHETYPES_PATH = _REPO_ROOT / "data" / "decks" / "meta_archetypes.json"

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

VALID_OPPONENT_POOLS: tuple[str, ...] = ("all", "rotation_s11", "unlimited")
_ROTATION_S11_PREFIXES: tuple[str, ...] = ("arena_s11_", "r_")
_ROTATION_S11_EXACT_IDS: frozenset[str] = frozenset({"u_rune_sylva_spell_s11"})
_UNLIMITED_T0_SPELLBOOST_IDS: tuple[str, ...] = (
    "u_rune_atao_spellboost_s11",
    "u_rune_pure_spellboost_s11",
    "u_rune_water_dragon_sb_s11",
    "u_rune_spellboost_std",
    "rune_spellboost_dclimb",
)
# 每 25 格 CRN 配对中均匀分配 8 格（32%）给无限 T0 增幅对手，其余 17 格（68%）轮转覆盖其他职业
_UNLIMITED_T0_SB_SLOTS_PER_25: frozenset[int] = frozenset({0, 3, 6, 9, 12, 15, 18, 21})
_UNLIMITED_OTHER_CLASS_ORDER: tuple[int, ...] = (1, 2, 4, 5, 6, 7, 3)


def _is_rotation_s11_id(deck_id: str) -> bool:
    return deck_id.startswith(_ROTATION_S11_PREFIXES) or deck_id in _ROTATION_S11_EXACT_IDS


@dataclass(frozen=True)
class DeckSpec:
    """一套完整 40 张构筑卡组的结构化定义。"""

    id: str
    name: str
    class_id: int
    cards: list[int]
    archetype: str = "midrange"
    log_prior: float = 0.0
    key_cards: list[int] = field(default_factory=list)
    description: str = ""


def _cosine_multiset(a: list[int], b: list[int]) -> float:
    """计算两套 40 张卡组多重集的余弦相似度。"""
    if not a or not b:
        return 0.0
    ca = Counter(int(x) for x in a)
    cb = Counter(int(x) for x in b)
    dot = sum(cnt * cb[cid] for cid, cnt in ca.items() if cid in cb)
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class DeckRegistry:
    """三大王牌专精卡组与全职业主流陪练卡组池注册中心。"""

    def __init__(
        self,
        aces: dict[str, DeckSpec],
        metas: list[DeckSpec],
        normalizer: CardNormalizer | None = None,
    ) -> None:
        self._aces = dict(aces)
        self._metas = list(metas)
        self._norm = normalizer or CardNormalizer.default()

    @classmethod
    def from_files(
        cls,
        ace_path: Path = DEFAULT_ACE_DECKS_PATH,
        meta_path: Path = DEFAULT_META_ARCHETYPES_PATH,
        normalizer: CardNormalizer | None = None,
    ) -> DeckRegistry:
        """从 JSON 文件加载王牌卡组与主流构筑列表。"""
        norm = normalizer or CardNormalizer.default()
        ace_raw = json.loads(ace_path.read_text(encoding="utf-8"))
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))

        aces: dict[str, DeckSpec] = {}
        for row in ace_raw.get("decks", []):
            spec = DeckSpec(
                id=str(row["id"]),
                name=str(row["name"]),
                class_id=int(row["class_id"]),
                cards=[int(x) for x in row["cards"]],
                archetype=str(row.get("archetype", "ace")),
                log_prior=float(row.get("log_prior", 0.0)),
                key_cards=[int(x) for x in row.get("key_cards", [])],
                description=str(row.get("description", "")),
            )
            aces[spec.id] = spec

        metas: list[DeckSpec] = []
        for row in meta_raw.get("archetypes", []):
            metas.append(
                DeckSpec(
                    id=str(row["id"]),
                    name=str(row["name"]),
                    class_id=int(row["class_id"]),
                    cards=[int(x) for x in row["cards"]],
                    archetype=str(row.get("archetype", "midrange")),
                    log_prior=float(row.get("log_prior", 0.0)),
                    key_cards=[int(x) for x in row.get("key_cards", [])],
                    description=str(row.get("description", "")),
                )
            )

        return cls(aces=aces, metas=metas, normalizer=norm)

    @classmethod
    @lru_cache(maxsize=1)
    def default(cls) -> DeckRegistry:
        """返回包内默认全卡池牌组注册中心（与当前工作目录无关）。"""
        return cls.from_files(DEFAULT_ACE_DECKS_PATH, DEFAULT_META_ARCHETYPES_PATH)

    def ace_decks(self) -> dict[str, DeckSpec]:
        """返回三大首发王牌卡组字典（dragon_ramp / rune_experiment / sword_midrange）。"""
        return dict(self._aces)

    def meta_archetypes(self) -> list[DeckSpec]:
        """返回覆盖全部 7 职业的 >=25 套全卡池主流构筑列表。"""
        return list(self._metas)

    def filter_opponents(self, pool: str = "all") -> list[DeckSpec]:
        """按赛制隔离策略返回确定性对手池列表（all / rotation_s11 / unlimited）。"""
        pool_norm = str(pool).strip().lower()
        if pool_norm not in VALID_OPPONENT_POOLS:
            raise ValueError(
                f"不支持的对手池：{pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
            )

        if pool_norm == "all":
            return self.meta_archetypes()

        if pool_norm == "rotation_s11":
            seen: set[str] = set()
            rot_decks: list[DeckSpec] = []
            for spec in (*self._aces.values(), *self._metas):
                if spec.id in seen or not _is_rotation_s11_id(spec.id):
                    continue
                seen.add(spec.id)
                rot_decks.append(spec)
            if not rot_decks:
                raise RuntimeError(
                    "rotation_s11 对手池为空：未在注册表中找到任何 arena_s11_* / r_* / u_rune_sylva_spell_s11 卡组"
                )
            return rot_decks

        # pool_norm == "unlimited": 严格排除所有指定 S11 卡组，并构造每 25 格占 8 格 (32%) T0 增幅的分层序列
        unlimited_by_id: dict[str, DeckSpec] = {}
        for spec in (*self._metas, *self._aces.values()):
            if _is_rotation_s11_id(spec.id) or spec.id in unlimited_by_id:
                continue
            unlimited_by_id[spec.id] = spec

        if not unlimited_by_id:
            raise RuntimeError("unlimited 对手池为空：未在注册表中找到任何无限制卡组")

        t0_sb: list[DeckSpec] = [
            unlimited_by_id[did]
            for did in _UNLIMITED_T0_SPELLBOOST_IDS
            if did in unlimited_by_id
        ]
        t0_sb_ids = {spec.id for spec in t0_sb}

        by_class: dict[int, list[DeckSpec]] = {}
        for did, spec in unlimited_by_id.items():
            if did in t0_sb_ids:
                continue
            by_class.setdefault(int(spec.class_id), []).append(spec)

        class_order: list[int] = [c for c in _UNLIMITED_OTHER_CLASS_ORDER if c in by_class]
        for extra_cls in sorted(by_class):
            if extra_cls not in class_order:
                class_order.append(extra_cls)

        interleaved_others: list[DeckSpec] = []
        round_idx = 0
        while True:
            added = False
            for cls_id in class_order:
                bucket = by_class[cls_id]
                if round_idx < len(bucket):
                    interleaved_others.append(bucket[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1

        if not t0_sb:
            return interleaved_others
        if not interleaved_others:
            return t0_sb

        n_blocks = max(1, math.ceil(len(interleaved_others) / 17))
        stratified: list[DeckSpec] = []
        sb_cursor = 0
        other_cursor = 0
        for _ in range(n_blocks):
            for slot in range(25):
                if slot in _UNLIMITED_T0_SB_SLOTS_PER_25:
                    stratified.append(t0_sb[sb_cursor % len(t0_sb)])
                    sb_cursor += 1
                else:
                    stratified.append(interleaved_others[other_cursor % len(interleaved_others)])
                    other_cursor += 1
        return stratified

    def validate_unlimited(self, class_id: int, cards: list[int]) -> list[str]:
        """按无限制官方构筑规则校验 40 张卡组合法性，返回中文错误列表（合法为空列表）。"""
        errors: list[str] = []
        cls_id = int(class_id)
        if not (1 <= cls_id <= 7):
            errors.append(f"不支持的主职业编号：{cls_id}（需为 1..7）")

        if len(cards) != 40:
            errors.append(f"无限制构筑卡组必须恰好 40 张（当前 {len(cards)} 张）")

        counts = Counter(int(x) for x in cards)
        for cid, qty in counts.items():
            info = self._norm.card_info(cid)
            if info is None:
                errors.append(f"未知卡牌 ID：{cid}")
                continue
            name = str(info.get("name", cid))
            if not info.get("is_collectible") or int(info.get("card_set_id", 0)) == 90000:
                errors.append(f"『{name}』({cid}) 属于衍生卡或不可收藏卡，禁止编入牌组")
                continue
            card_cls = int(info.get("class_id", -1))
            if card_cls not in (cls_id, 0):
                errors.append(
                    f"『{name}』属于{CLASS_NAMES_CN.get(card_cls, card_cls)}，"
                    f"不可编入{CLASS_NAMES_CN.get(cls_id, cls_id)}牌组"
                )
            if qty > 3:
                errors.append(f"『{name}』({cid}) 超过同名 3 张上限（当前 {qty} 张）")

        return errors

    def match_ace_archetype(
        self,
        class_id: int,
        cards: list[int],
        threshold: float = 0.75,
    ) -> tuple[str | None, float]:
        """计算待测卡组与同职业王牌卡组的多重集余弦相似度，高于阈值则免重训命中。"""
        cls_id = int(class_id)
        norm_cards = [self._norm.to_base_id(int(c), fallback_class_id=cls_id)[0] for c in cards]

        best_id: str | None = None
        best_sim = 0.0
        for ace_id, spec in self._aces.items():
            if spec.class_id != cls_id:
                continue
            sim = _cosine_multiset(norm_cards, spec.cards)
            if sim > best_sim:
                best_sim = sim
                best_id = ace_id

        if best_id is not None and best_sim >= float(threshold):
            return best_id, best_sim
        return None, best_sim

    def posterior_candidates(
        self,
        class_id: int | None = None,
    ) -> list[tuple[list[int], float, list[int], list[float]]]:
        """导出可供 swb_core.PyArchPosterior 使用的 `(cards, log_prior, filler_ids, filler_weights)` 列表。"""
        out: list[tuple[list[int], float, list[int], list[float]]] = []
        for spec in self._metas:
            if class_id is not None and spec.class_id != int(class_id):
                continue
            out.append((list(spec.cards), float(spec.log_prior), [], []))
        return out
