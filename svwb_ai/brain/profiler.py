"""贝叶斯对手卡组画像与下回合高费核心威胁预警器。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from svwb_ai import swb_core
from svwb_ai.brain.key_probability import (
    NextTurnThreatReport,
    compute_next_turn_threat,
)
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import CLASS_NAMES_CN, DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded

_HIGH_THREAT_KEYWORDS = ("疾驰", "突进", "必杀", "守护", "直伤", "奥义", "解放奥义")
_FORBIDDEN_OPP_PRIVATE_KEYS = frozenset({"initialDeck", "initial_deck", "deck", "deck_list", "hidden_hand"})


@dataclass(frozen=True)
class OpponentProfile:
    """对手卡组实时贝叶斯后验分析结果。"""

    opp_class: int
    top_archetypes: list[tuple[str, float]]
    top_archetype_ids: list[tuple[str, float]]
    warnings_cn: list[str]
    expected_remaining: dict[int, float] = field(default_factory=dict)
    class_uncertain: bool = False
    class_priors: dict[int, float] = field(default_factory=dict)


def extract_public_opp_evidence(
    live_spec: Mapping[str, Any] | None,
    normalizer: CardNormalizer | None = None,
) -> tuple[dict[int, int], bool | None]:
    """从 live_spec 提取严格公开的对手卡牌证据（合并 destroyed/board/played/revealed，绝不读 initialDeck 或暗牌）。

    返回 `(public_card_counts, spec_opp_class_confident)`。
    """
    if not isinstance(live_spec, Mapping):
        return {}, None
    norm = normalizer or CardNormalizer.default()
    opp = live_spec.get("opp")
    if not isinstance(opp, Mapping):
        opp = {}

    # 显式校验只读公开字段，彻底忽略 _FORBIDDEN_OPP_PRIVATE_KEYS
    confident_raw = live_spec.get("opp_class_confident")
    if confident_raw is None and "class_confident" in opp:
        confident_raw = opp.get("class_confident")
    if confident_raw is None and "opp_class_confident" in opp:
        confident_raw = opp.get("opp_class_confident")
    confident: bool | None = bool(confident_raw) if isinstance(confident_raw, bool) else None

    opp_cls = int(opp.get("class_id", 0) or 0)

    def _norm_counter(seq: Any) -> Counter[int]:
        cnt: Counter[int] = Counter()
        if not isinstance(seq, (list, tuple)):
            return cnt
        for item in seq:
            raw_id: int | None = None
            if isinstance(item, Mapping):
                c_val = item.get("card")
                if isinstance(c_val, Mapping):
                    c_val = c_val.get("cardId")
                if c_val is not None:
                    raw_id = int(c_val)
                elif item.get("cardId") is not None:
                    raw_id = int(item["cardId"])
            elif isinstance(item, (int, str)):
                try:
                    raw_id = int(item)
                except ValueError:
                    raw_id = None
            if raw_id is None or raw_id <= 0:
                continue
            base_id, exact = norm.to_base_id(raw_id, fallback_class_id=opp_cls)
            if not exact:
                continue
            info = norm.card_info(base_id)
            if info is None or not info.get("is_collectible", False):
                continue
            cnt[int(base_id)] += 1
        return cnt

    c_revealed = _norm_counter(opp.get("revealed"))
    c_played = _norm_counter(opp.get("played"))
    c_board = _norm_counter(opp.get("board"))
    c_dest_f = _norm_counter(opp.get("destroyed_followers"))
    c_dest_a = _norm_counter(opp.get("destroyed_amulets"))
    c_pub_hand = _norm_counter(opp.get("hand"))  # LiveSide.hand 对对手仅存公开明牌

    # 场上存活实体 + 已破坏实体 + 公开明牌手牌 在物理上互斥，可安全相加作为下界；
    # 再与 revealed / played 取逐卡最大值，既补齐漏记的 destroyed 又避免同张牌出牌->破坏被双计。
    c_disjoint = c_board + c_dest_f + c_dest_a + c_pub_hand
    all_cids = set(c_revealed) | set(c_played) | set(c_disjoint)
    merged: dict[int, int] = {}
    for cid in all_cids:
        qty = max(c_revealed[cid], c_played[cid], c_disjoint[cid])
        if qty > 0:
            merged[cid] = min(3, int(qty))
    return merged, confident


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
        self._missing_pool_classes: set[int] = set()
        self._class_neutral_pools: dict[int, list[int]] = self._build_class_neutral_pools()

        pool_metas = (
            self._reg.filter_opponents(self._opponent_pool)
            if self._opponent_pool != "all"
            else list(self._reg.meta_archetypes())
        )

        for cls_id in range(1, 8):
            specs = [m for m in pool_metas if m.class_id == cls_id]
            if not specs:
                # 记录该职业在当前赛制池缺失原型（绝不悄悄混入跨赛制卡组，改用本职业+中立收藏卡池兜底）
                self._missing_pool_classes.add(cls_id)
                continue
            entries = [(list(s.cards), float(s.log_prior), [], []) for s in specs]
            self._specs_by_class[cls_id] = specs
            self._entries_by_class[cls_id] = entries
            self._posteriors_by_class[cls_id] = swb_core.PyArchPosterior(entries, self._alpha)

    def _build_class_neutral_pools(self) -> dict[int, list[int]]:
        """为 1..7 每个职业构建可收藏（本职业 + 中立，各 3 张）基础卡池，供缺失原型时 Pool/Arch 兜底。"""
        collectible = sorted(self._norm.collectible_ids)
        neutral_cards: list[int] = []
        by_cls: dict[int, list[int]] = {c: [] for c in range(1, 8)}
        for cid in collectible:
            info = self._norm.card_info(cid)
            if info is None or int(info.get("card_set_id", 0)) == 90000:
                continue
            c_cls = int(info.get("class_id", -1))
            if c_cls == 0:
                neutral_cards.extend([cid] * 3)
            elif 1 <= c_cls <= 7:
                by_cls[c_cls].extend([cid] * 3)
        return {cls_id: by_cls[cls_id] + neutral_cards for cls_id in range(1, 8)}

    @property
    def missing_pool_classes(self) -> set[int]:
        """返回当前赛制对手池中缺失原型的职业集合（1..7）。"""
        return set(self._missing_pool_classes)

    def pool_belief_all_classes(self) -> dict[int, list[int]]:
        """生成可直接喂给 Teacher.set_belief('pool', ...) 的 1..7 全职业+中立卡池。"""
        return {cls_id: list(cards) for cls_id, cards in self._class_neutral_pools.items() if cards}

    def uncertain_pool_belief_all_classes(self) -> dict[int, list[int]]:
        """当对手职业证据不足时，为 1..7 任意占位职业均映射到全活跃职业+中立均匀卡池，避免锁死单一猜测职业。"""
        active_classes = sorted(self._specs_by_class.keys()) or list(range(1, 8))
        merged_unique: set[int] = set()
        for cls_id in active_classes:
            merged_unique.update(self._class_neutral_pools.get(cls_id) or [])
        if not merged_unique:
            for cards in self._class_neutral_pools.values():
                merged_unique.update(cards)
        shared_pool = sorted(merged_unique)
        if not shared_pool:
            return self.pool_belief_all_classes()
        return {cls_id: list(shared_pool) for cls_id in range(1, 8)}

    def arch_belief_all_classes(self, *, include_pool_fallback: bool = True) -> dict[int, dict[str, Any]]:
        """一次性返回 1..7 全部已知职业的 Arch 后验字典，彻底根治单 Teacher 跨职业覆盖串台。

        若某职业在当前池缺失原型且 `include_pool_fallback=True`，以空 `cards=[]` 配合该职业+中立全量均匀 `filler`
        构造兜底条目（`determinize.rs` 会直接按 `filler` 均匀采样全池），避免前 40 张最小 ID 假牌偏置或退回 Oracle。
        """
        out: dict[int, dict[str, Any]] = {}
        for cls_id in range(1, 8):
            entries = self._entries_by_class.get(cls_id)
            if entries:
                out[cls_id] = {
                    "alpha": self._alpha,
                    "entries": entries,
                }
            elif include_pool_fallback:
                pool_cards = self._class_neutral_pools.get(cls_id) or []
                unique_ids = sorted(set(pool_cards))
                if unique_ids:
                    filler_w = [1.0] * len(unique_ids)
                    out[cls_id] = {
                        "alpha": self._alpha,
                        "entries": [([], 0.0, unique_ids, filler_w)],
                    }
        return out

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

    def _infer_revealed_class(self, norm_rev: Mapping[int, int]) -> int | None:
        """若对手公开卡牌中已出现明确职业卡（1..7），返回对应职业编号；仅中立或空证据返回 None。"""
        counts: Counter[int] = Counter()
        for cid, qty in norm_rev.items():
            if qty <= 0:
                continue
            info = self._norm.card_info(int(cid))
            if info is None:
                continue
            c_cls = int(info.get("class_id", 0))
            if 1 <= c_cls <= 7:
                counts[c_cls] += int(qty)
        if not counts:
            return None
        return counts.most_common(1)[0][0]

    def _profile_multi_class_uncertain(
        self,
        opp_class_hint: int,
        opp_revealed: dict[int, int] | None,
        opp_max_pp: int,
        top_k: int,
    ) -> OpponentProfile:
        """当对手职业证据不足时，保留全池多职业先验与跨职业后验，绝不强行锁死单一猜测职业。"""
        norm_rev = self.normalize_revealed(0, opp_revealed)
        active_classes = sorted(self._specs_by_class.keys())
        if not active_classes:
            return OpponentProfile(
                opp_class=opp_class_hint,
                top_archetypes=[],
                top_archetype_ids=[],
                warnings_cn=["对手职业未明：当前池无可用对手原型"],
                expected_remaining={},
                class_uncertain=True,
                class_priors={},
            )

        # 按各职业原型先验之和分配职业先验（均匀 log_prior=0 时正比于各职业原型数，或按均匀职业先验归一）
        import math

        raw_cls_weights: dict[int, float] = {}
        per_cls_probs: dict[int, list[float]] = {}
        per_cls_rem: dict[int, dict[int, float]] = {}
        for c_id in active_classes:
            post = self._posteriors_by_class[c_id]
            specs = self._specs_by_class[c_id]
            probs = [float(p) for p in post.posterior(norm_rev)]
            per_cls_probs[c_id] = probs
            per_cls_rem[c_id] = {int(k): float(v) for k, v in post.expected_remaining(norm_rev).items()}
            # 职业权重：若公开了中立卡，结合各职业原型对该中立卡的平均包含度微调似然
            prior_mass = sum(math.exp(max(-20.0, min(20.0, float(s.log_prior)))) for s in specs)
            like = 1.0
            for r_cid, r_qty in norm_rev.items():
                avg_copies = sum(
                    p * sum(1 for x in s.cards if int(x) == r_cid)
                    for s, p in zip(specs, probs)
                )
                like *= ((avg_copies + self._alpha) / (40.0 + self._alpha * 100.0)) ** r_qty
            raw_cls_weights[c_id] = max(1e-12, (prior_mass / max(1, len(specs))) * like)

        total_w = sum(raw_cls_weights.values()) or 1.0
        class_priors = {c_id: float(w / total_w) for c_id, w in raw_cls_weights.items()}

        global_ranked: list[tuple[DeckSpec, float]] = []
        merged_rem: dict[int, float] = {}
        for c_id in active_classes:
            c_prob = class_priors[c_id]
            for spec, p in zip(self._specs_by_class[c_id], per_cls_probs[c_id]):
                global_ranked.append((spec, c_prob * p))
            for cid, rem in per_cls_rem[c_id].items():
                merged_rem[cid] = merged_rem.get(cid, 0.0) + c_prob * rem

        global_ranked.sort(key=lambda pair: (-pair[1], pair[0].id))
        top_pairs = global_ranked[: max(1, int(top_k))]
        top_archetypes = [(spec.name, float(prob)) for spec, prob in top_pairs]
        top_archetype_ids = [(spec.id, float(prob)) for spec, prob in top_pairs]

        top_cls_preview = " / ".join(
            f"{CLASS_NAMES_CN.get(c, str(c))} {p * 100:.0f}%"
            for c, p in sorted(class_priors.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        )
        warnings = [f"对手职业未明（保留多职业先验：{top_cls_preview}）"]
        if global_ranked:
            warnings.extend(
                self._build_warnings(
                    top_spec=global_ranked[0][0],
                    expected_rem=merged_rem,
                    opp_max_pp=opp_max_pp,
                    limit=2,
                )
            )
        return OpponentProfile(
            opp_class=opp_class_hint,
            top_archetypes=top_archetypes,
            top_archetype_ids=top_archetype_ids,
            warnings_cn=warnings,
            expected_remaining=merged_rem,
            class_uncertain=True,
            class_priors=class_priors,
        )

    def profile(
        self,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        opp_max_pp: int = 0,
        opp_hand_count: int = 0,
        top_k: int = 3,
        *,
        opp_class_confident: bool = True,
        live_spec: Mapping[str, Any] | None = None,
    ) -> OpponentProfile:
        """计算对手当前各主流体系后验概率及下回合高威胁中文预警。"""
        merged_rev: dict[int, int] = dict(opp_revealed or {})
        confident = bool(opp_class_confident)
        if live_spec is not None:
            spec_rev, spec_conf = extract_public_opp_evidence(live_spec, self._norm)
            for cid, qty in spec_rev.items():
                merged_rev[cid] = max(int(merged_rev.get(cid, 0)), int(qty))
            if spec_conf is False:
                confident = False

        cls_id = int(opp_class)
        norm_rev = self.normalize_revealed(cls_id if 1 <= cls_id <= 7 else 0, merged_rev)
        inferred_cls = self._infer_revealed_class(norm_rev)
        if inferred_cls is not None:
            cls_id = inferred_cls
            confident = True

        if not confident or not (1 <= cls_id <= 7):
            return self._profile_multi_class_uncertain(
                opp_class_hint=cls_id,
                opp_revealed=merged_rev,
                opp_max_pp=opp_max_pp,
                top_k=top_k,
            )

        post = self._posteriors_by_class.get(cls_id)
        specs = self._specs_by_class.get(cls_id)
        if post is None or not specs:
            return OpponentProfile(
                opp_class=cls_id,
                top_archetypes=[],
                top_archetype_ids=[],
                warnings_cn=[],
                expected_remaining={},
                class_uncertain=False,
                class_priors={cls_id: 1.0} if 1 <= cls_id <= 7 else {},
            )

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
            class_uncertain=False,
            class_priors={cls_id: 1.0},
        )

    def profile_with_threat(
        self,
        *,
        live_spec: Mapping[str, Any],
        opp_class: int | None = None,
        opp_revealed: dict[int, int] | None = None,
        known_opp_hand_cards: tuple[int, ...] | list[int] = (),
        mulligan_replaced: int = 2,
        opp_class_confident: bool = True,
        top_k: int = 3,
    ) -> tuple[OpponentProfile, NextTurnThreatReport]:
        """联合输出贝叶斯对手流派画像 + 40 张换牌 DP Key 牌概率与下回合直伤斩杀预警。"""
        opp_side = live_spec.get("opp") if isinstance(live_spec.get("opp"), Mapping) else {}
        cls_val = int(opp_class if opp_class is not None else opp_side.get("class_id", 0))
        opp_max_pp = int(opp_side.get("max_pp", 0))
        opp_hand_cnt = len(opp_side.get("hand") or ()) + max(0, int(opp_side.get("hand_hidden", 0)))

        prof = self.profile(
            opp_class=cls_val,
            opp_revealed=opp_revealed,
            opp_max_pp=opp_max_pp,
            opp_hand_count=opp_hand_cnt,
            top_k=top_k,
            opp_class_confident=opp_class_confident,
            live_spec=live_spec,
        )

        # 按 top_archetype_ids 还原 (DeckSpec, weight) 列表喂给换牌 DP 引擎
        spec_by_id: dict[str, DeckSpec] = {}
        for specs_list in self._specs_by_class.values():
            for sp in specs_list:
                spec_by_id[sp.id] = sp
        arch_weights: list[tuple[DeckSpec, float]] = [
            (spec_by_id[aid], float(prob))
            for aid, prob in prof.top_archetype_ids
            if aid in spec_by_id and float(prob) > 0.0
        ]

        spec_rev, _ = extract_public_opp_evidence(live_spec, self._norm)
        merged_rev = dict(spec_rev)
        for k, v in (opp_revealed or {}).items():
            merged_rev[int(k)] = max(int(merged_rev.get(int(k), 0)), int(v))

        # 提取严格不在对手手牌中的物理互斥区域（场上 + 已破坏 + 已打出法术），防明牌双计
        outside_counts: Counter[int] = Counter()
        for zone_key in ("board", "destroyed_followers", "destroyed_amulets"):
            for item in opp_side.get(zone_key) or ():
                raw_cid = item.get("card") if isinstance(item, Mapping) else item
                if isinstance(raw_cid, Mapping):
                    raw_cid = raw_cid.get("cardId")
                try:
                    cid_i = int(raw_cid)
                except (TypeError, ValueError):
                    continue
                if cid_i > 0:
                    bid, exact = self._norm.to_base_id(cid_i, fallback_class_id=cls_val)
                    if exact:
                        outside_counts[int(bid)] += 1
        for raw_cid in opp_side.get("played") or ():
            try:
                cid_i = int(raw_cid)
            except (TypeError, ValueError):
                continue
            if cid_i > 0:
                bid, exact = self._norm.to_base_id(cid_i, fallback_class_id=cls_val)
                info = self._norm.card_info(bid) if exact else None
                if info and str(info.get("card_type", "")) == "法术":
                    outside_counts[int(bid)] += 1

        threat = compute_next_turn_threat(
            live_spec=live_spec,
            archetype_weights=arch_weights,
            opp_revealed=merged_rev,
            known_opp_hand_cards=known_opp_hand_cards,
            outside_hand_counts=outside_counts,
            mulligan_replaced=mulligan_replaced,
            normalizer=self._norm,
        )
        return prof, threat

    def merge_extra_specs(self, specs: list[DeckSpec]) -> int:
        """将高段位 Svlabo/Beyond Dexel 同步得到的 40 张合法构筑热合并进对应职业贝叶斯后验器。"""
        added = 0
        touched_classes: set[int] = set()
        for sp in specs:
            if not (1 <= sp.class_id <= 7) or len(sp.cards) != 40:
                continue
            existing = self._specs_by_class.setdefault(sp.class_id, [])
            if any(e.id == sp.id for e in existing):
                continue
            existing.append(sp)
            self._missing_pool_classes.discard(sp.class_id)
            touched_classes.add(sp.class_id)
            added += 1
        for cls_id in touched_classes:
            cls_specs = self._specs_by_class[cls_id]
            entries = [(list(s.cards), float(s.log_prior), [], []) for s in cls_specs]
            self._entries_by_class[cls_id] = entries
            self._posteriors_by_class[cls_id] = swb_core.PyArchPosterior(entries, self._alpha)
        return added
