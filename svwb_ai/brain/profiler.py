"""贝叶斯对手卡组画像与下回合高费核心威胁预警器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from svwb_ai import swb_core
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded

_HIGH_THREAT_KEYWORDS = ("疾驰", "突进", "必杀", "守护", "直伤", "奥义", "解放奥义")


@dataclass(frozen=True)
class OpponentProfile:
    """对手卡组实时贝叶斯后验分析结果。"""

    opp_class: int
    top_archetypes: list[tuple[str, float]]
    top_archetype_ids: list[tuple[str, float]]
    warnings_cn: list[str]
    expected_remaining: dict[int, float] = field(default_factory=dict)


class OpponentProfiler:
    """基于 swb_core.PyArchPosterior 的实时对手构筑推断与下回合威胁预警。"""

    def __init__(
        self,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
        alpha: float = 0.05,
        opponent_pool: str = "all",
    ) -> None:
        ensure_bundle_loaded()
        self._norm = normalizer or CardNormalizer.default()
        self._reg = registry or DeckRegistry.default()
        self._alpha = float(alpha)
        self._opponent_pool = str(opponent_pool or "all")

        self._specs_by_class: dict[int, list[DeckSpec]] = {}
        self._entries_by_class: dict[int, list[tuple[list[int], float, list[int], list[float]]]] = {}
        self._posteriors_by_class: dict[int, swb_core.PyArchPosterior] = {}

        pool_metas = (
            self._reg.filter_opponents(self._opponent_pool)
            if self._opponent_pool != "all"
            else list(self._reg.meta_archetypes())
        )
        all_metas = list(self._reg.meta_archetypes())

        for cls_id in range(1, 8):
            specs = [m for m in pool_metas if m.class_id == cls_id]
            if not specs:
                # 兜底：若该职业在指定赛制池暂缺，退回全量池避免空信念
                specs = [m for m in all_metas if m.class_id == cls_id]
            if not specs:
                continue
            entries = [(list(s.cards), float(s.log_prior), [], []) for s in specs]
            self._specs_by_class[cls_id] = specs
            self._entries_by_class[cls_id] = entries
            self._posteriors_by_class[cls_id] = swb_core.PyArchPosterior(entries, self._alpha)

    def normalize_revealed(
        self,
        opp_class: int,
        opp_revealed: dict[int, int] | None,
    ) -> dict[int, int]:
        """将对手已亮出的异画/变体卡牌 ID 归一化为可收藏基础卡计数。"""
        if not opp_revealed:
            return {}
        out: dict[int, int] = {}
        for raw_cid, qty in opp_revealed.items():
            q = int(qty)
            if q <= 0:
                continue
            base_id, exact = self._norm.to_base_id(int(raw_cid), fallback_class_id=opp_class)
            if not exact:
                continue
            info = self._norm.card_info(base_id)
            if info is None or not info.get("is_collectible", False):
                continue
            out[base_id] = out.get(base_id, 0) + q
        return out

    def arch_belief_for_teacher(self, opp_class: int) -> dict[int, dict[str, Any]] | None:
        """生成可直接喂给 Teacher.set_belief('arch', ...) 的结构。"""
        cls_id = int(opp_class)
        entries = self._entries_by_class.get(cls_id)
        if not entries:
            return None
        return {
            cls_id: {
                "alpha": self._alpha,
                "entries": entries,
            }
        }

    def _build_warnings(
        self,
        top_spec: DeckSpec,
        expected_rem: dict[int, float],
        opp_max_pp: int,
        limit: int = 3,
    ) -> list[str]:
        next_pp = min(10, max(1, int(opp_max_pp) + 1)) if int(opp_max_pp) > 0 else 10
        key_set = set(top_spec.key_cards)

        candidates: list[tuple[float, int, float, dict[str, Any], bool]] = []
        for cid, exp_cnt in expected_rem.items():
            if exp_cnt < 0.3:
                continue
            info = self._norm.card_info(cid)
            if info is None:
                continue
            cost = int(info.get("cost", 0))
            is_key = cid in key_set
            kws = [str(k) for k in (info.get("keywords") or [])]
            has_threat_kw = any(any(hk in kw for hk in _HIGH_THREAT_KEYWORDS) for kw in kws)

            if opp_max_pp > 0:
                if cost > next_pp:
                    continue
                if cost < max(4, next_pp - 2) and not is_key and not has_threat_kw:
                    continue
            else:
                if cost < 5 and not is_key:
                    continue

            score = exp_cnt * (1.0 + 0.2 * cost)
            if is_key:
                score += 2.5
            if has_threat_kw:
                score += 1.2
            if opp_max_pp > 0 and cost == next_pp:
                score += 1.8
            candidates.append((score, cid, exp_cnt, info, is_key))

        # 若当前低费回合暂无匹配，退回到主体系关键高费牌提醒
        if not candidates:
            for cid in top_spec.key_cards:
                exp_cnt = float(expected_rem.get(cid, 0.0))
                if exp_cnt < 0.2:
                    continue
                info = self._norm.card_info(cid)
                if info is None:
                    continue
                cost = int(info.get("cost", 0))
                candidates.append((exp_cnt + cost * 0.2, cid, exp_cnt, info, True))

        candidates.sort(key=lambda item: (-item[0], -int(item[3].get("cost", 0)), item[1]))

        warnings: list[str] = []
        for _score, cid, exp_cnt, info, is_key in candidates[:limit]:
            name = self._norm.card_name_cn(cid)
            cost = int(info.get("cost", 0))
            kws = [str(k) for k in (info.get("keywords") or []) if str(k).strip()]
            kw_tag = "·".join(kws[:2]) if kws else ("核心终端" if is_key else str(info.get("card_type", "威胁")))
            if opp_max_pp > 0:
                warnings.append(
                    f"下回合（{next_pp}费）高危预警：【{name}】({cost}费/{kw_tag}，残余期望 {exp_cnt:.1f} 张)"
                )
            else:
                warnings.append(
                    f"核心威胁预警（{top_spec.name}）：【{name}】({cost}费/{kw_tag}，残余期望 {exp_cnt:.1f} 张)"
                )
        return warnings

    def profile(
        self,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        opp_max_pp: int = 0,
        opp_hand_count: int = 0,
        top_k: int = 3,
    ) -> OpponentProfile:
        """计算对手当前各主流体系后验概率及下回合高威胁中文预警。"""
        cls_id = int(opp_class)
        post = self._posteriors_by_class.get(cls_id)
        specs = self._specs_by_class.get(cls_id)
        if post is None or not specs:
            return OpponentProfile(
                opp_class=cls_id,
                top_archetypes=[],
                top_archetype_ids=[],
                warnings_cn=[],
                expected_remaining={},
            )

        norm_rev = self.normalize_revealed(cls_id, opp_revealed)
        probs = post.posterior(norm_rev)
        exp_rem = post.expected_remaining(norm_rev)

        ranked = sorted(zip(specs, probs), key=lambda pair: -pair[1])
        top_pairs = ranked[: max(1, int(top_k))]
        top_archetypes = [(spec.name, float(prob)) for spec, prob in top_pairs]
        top_archetype_ids = [(spec.id, float(prob)) for spec, prob in top_pairs]
        warnings = self._build_warnings(
            top_spec=ranked[0][0],
            expected_rem=exp_rem,
            opp_max_pp=opp_max_pp,
            limit=3,
        )
        return OpponentProfile(
            opp_class=cls_id,
            top_archetypes=top_archetypes,
            top_archetype_ids=top_archetype_ids,
            warnings_cn=warnings,
            expected_remaining={int(k): float(v) for k, v in exp_rem.items()},
        )
