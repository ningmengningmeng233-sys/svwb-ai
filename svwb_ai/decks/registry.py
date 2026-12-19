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
    ) -> list[tuple[list[int], float, list[int], list[int]]]:
        """导出可供 swb_core.PyArchPosterior 使用的 `(cards, log_prior, key_cards, [])` 列表。"""
        out: list[tuple[list[int], float, list[int], list[int]]] = []
        for spec in self._metas:
            if class_id is not None and spec.class_id != int(class_id):
                continue
            out.append((list(spec.cards), float(spec.log_prior), list(spec.key_cards), []))
        return out
