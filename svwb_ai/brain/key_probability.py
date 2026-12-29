"""40 张卡组换牌条件精确 DP Key 牌概率引擎 + 基于 swb-core 与 ward_combat 的下回合期望直伤与斩杀红警。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from svwb_ai.brain.ward_combat import Fighter, _fighter_from_live_unit, counter_damage
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckSpec

LethalAlertLevel = Literal["safe", "caution", "danger", "lethal"]

_DECK_SIZE = 40
_OPENING_HAND = 4
_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUNDLE_PATH = _REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"

_IMMEDIATE_BURN_TRIGGERS = frozenset({"fanfare", "spell", "on_play", "play", "cast"})
_ENEMY_LEADER_TARGETS = frozenset({"enemy_leader", "both_leaders", "any_enemy", "all_enemies", "enemy_any"})


@dataclass(frozen=True)
class KeyCardProbability:
    """单张核心 Key 牌在对手手牌中的换牌条件精确后验概率。"""

    card_id: int
    card_name_cn: str
    cost: int
    total_copies_est: float
    seen_copies: int
    at_least_one_prob: float
    expected_copies: float
    exact_dist: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "card_name_cn": self.card_name_cn,
            "cost": self.cost,
            "total_copies_est": round(self.total_copies_est, 2),
            "seen_copies": self.seen_copies,
            "at_least_one_prob": round(self.at_least_one_prob, 4),
            "expected_copies": round(self.expected_copies, 3),
            "exact_dist": {str(k): round(v, 4) for k, v in sorted(self.exact_dist.items())},
        }


def _hypergeom_pmf(pop: int, successes: int, draws: int, k: int) -> float:
    if k < 0 or draws < 0 or pop < 0 or successes < 0:
        return 0.0
    if k > successes or k > draws or draws > pop or (draws - k) > (pop - successes):
        return 0.0
    denom = math.comb(pop, draws)
    if denom <= 0:
        return 0.0
    return float(math.comb(successes, k) * math.comb(pop - successes, draws - k)) / float(denom)


def default_mulligan_keep_prob(cost: int, *, is_key: bool = True) -> float:
    """根据费用估计对手在起手换牌阶段保留该 Key 牌的倾向概率。"""
    c = int(cost)
    if c <= 2:
        return 0.90 if is_key else 0.70
    if c <= 4:
        return 0.78 if is_key else 0.55
    if c <= 6:
        return 0.42 if is_key else 0.20
    return 0.18 if is_key else 0.08


def compute_single_key_mulligan_dp(
    *,
    copies_in_deck: int,
    seen_copies: int,
    opp_hand_size: int,
    opp_deck_remaining: int,
    mulligan_replaced: int = 2,
    keep_prob: float = 0.5,
    deck_size: int = _DECK_SIZE,
) -> tuple[float, float, dict[int, float]]:
    """40 张卡组换牌条件精确 DP，计算对手当前手牌持有 0..3 张目标 Key 牌的精确后验分布。

    保证在所有残局边界（含 `rem_copies > unseen_total` 或 `deck_n == 0`）均返回严格归一、非空且不超过手牌上限的合法分布。
    """
    n_total = max(1, int(deck_size))
    copies = max(0, min(3, int(copies_in_deck)))
    seen = max(0, int(seen_copies))
    hand_n = max(0, int(opp_hand_size))
    deck_n = max(0, int(opp_deck_remaining))
    unseen_total = hand_n + deck_n

    # 抽屉原理截断：未公开区域最多只能容纳 unseen_total 张未见目标牌
    rem_copies = min(max(0, copies - seen), unseen_total)
    if rem_copies <= 0 or hand_n <= 0 or unseen_total <= 0:
        return 0.0, 0.0, {0: 1.0}
    if hand_n >= unseen_total:
        eff = min(hand_n, rem_copies)
        return (1.0 if eff > 0 else 0.0), float(eff), {eff: 1.0}

    # 步骤 A：精确计算开局换牌后（4 张起手）持有 k_open 张目标牌的概率分布
    m_rep = max(0, min(_OPENING_HAND, int(mulligan_replaced)))
    m_keep = _OPENING_HAND - m_rep
    kp = min(0.98, max(0.02, float(keep_prob)))

    dp_after_mull: dict[int, float] = {k: 0.0 for k in range(copies + 1)}
    for h0 in range(min(_OPENING_HAND, copies) + 1):
        p_h0 = _hypergeom_pmf(n_total, copies, _OPENING_HAND, h0)
        if p_h0 <= 0.0:
            continue
        odds = kp / (1.0 - kp)
        raw_keep_w: dict[int, float] = {}
        for k_kept in range(max(0, m_keep - (_OPENING_HAND - h0)), min(h0, m_keep) + 1):
            w = math.comb(h0, k_kept) * math.comb(_OPENING_HAND - h0, m_keep - k_kept) * (odds**k_kept)
            raw_keep_w[k_kept] = float(w)
        z_w = sum(raw_keep_w.values()) or 1.0
        for k_kept, w in raw_keep_w.items():
            p_kept = w / z_w
            rem_pool_mull = n_total - _OPENING_HAND
            rem_succ_mull = copies - h0
            for k_redraw in range(min(m_rep, rem_succ_mull) + 1):
                p_rd = _hypergeom_pmf(rem_pool_mull, rem_succ_mull, m_rep, k_redraw)
                if p_rd > 0.0:
                    k_post = k_kept + k_redraw
                    dp_after_mull[k_post] = dp_after_mull.get(k_post, 0.0) + p_h0 * p_kept * p_rd

    # 步骤 B：从换牌后的 4 张起手演进到当前局面
    post_draws = max(0, n_total - _OPENING_HAND - deck_n)
    dp_drawn_total: dict[int, float] = {k: 0.0 for k in range(copies + 1)}
    pool_after_mull = n_total - _OPENING_HAND
    for k_mull, p_mull in dp_after_mull.items():
        if p_mull <= 0.0:
            continue
        rem_in_deck_after_mull = copies - k_mull
        actual_draws = min(post_draws, pool_after_mull)
        for k_add in range(min(actual_draws, rem_in_deck_after_mull) + 1):
            p_add = _hypergeom_pmf(pool_after_mull, rem_in_deck_after_mull, actual_draws, k_add)
            if p_add > 0.0:
                dp_drawn_total[k_mull + k_add] += p_mull * p_add

    # 步骤 C：结合当前已公开打出 seen 张与手牌保留比例，做贝叶斯条件化
    total_drawn_slots = max(hand_n + seen, min(n_total, _OPENING_HAND + post_draws))
    played_slots = max(seen, total_drawn_slots - hand_n)
    k_lo = max(0, rem_copies - deck_n)
    k_hi = min(rem_copies, hand_n)

    posterior_unnorm: dict[int, float] = {}
    for k_hand in range(k_lo, k_hi + 1):
        k_drawn_needed = seen + k_hand
        if k_drawn_needed > copies:
            continue
        p_prior_drawn = dp_drawn_total.get(k_drawn_needed, 0.0)
        if p_prior_drawn <= 0.0:
            continue
        p_split = _hypergeom_pmf(total_drawn_slots, k_drawn_needed, played_slots, seen)
        if p_split > 0.0:
            posterior_unnorm[k_hand] = p_prior_drawn * p_split

    z_post = sum(posterior_unnorm.values())
    if z_post <= 0.0:
        dist = {
            k: _hypergeom_pmf(unseen_total, rem_copies, hand_n, k)
            for k in range(k_lo, k_hi + 1)
        }
    else:
        dist = {k: float(v / z_post) for k, v in posterior_unnorm.items()}

    s_dist = sum(dist.values())
    if s_dist <= 0.0:
        dist = {k_lo: 1.0}
    else:
        dist = {k: float(v / s_dist) for k, v in dist.items() if v > 1e-9}
        if not dist:
            dist = {k_lo: 1.0}

    p_zero = float(dist.get(0, 0.0))
    at_least_one = min(1.0, max(0.0, 1.0 - p_zero))
    expected = sum(float(k) * p for k, p in dist.items())
    return at_least_one, expected, dist


def compute_mulligan_key_probabilities(
    *,
    archetype_weights: Sequence[tuple[DeckSpec, float]],
    opp_revealed: Mapping[int, int],
    opp_hand_size: int,
    opp_deck_remaining: int,
    mulligan_replaced: int = 2,
    normalizer: CardNormalizer | None = None,
    known_opp_hand_cards: Sequence[int] = (),
    outside_hand_counts: Mapping[int, int] | None = None,
    max_keys: int = 6,
) -> list[KeyCardProbability]:
    """在对手后验流派分布上混合精确 40 张换牌 DP，严禁对明牌手牌做双计。"""
    norm = normalizer or CardNormalizer.default()
    if not archetype_weights:
        return []

    total_w = sum(max(0.0, float(w)) for _, w in archetype_weights)
    if total_w <= 0.0:
        return []
    norm_arch = [(spec, max(0.0, float(w)) / total_w) for spec, w in archetype_weights if float(w) > 0.0]

    key_score: dict[int, float] = {}
    for spec, weight in norm_arch[:3]:
        for cid in spec.key_cards:
            key_score[int(cid)] = key_score.get(int(cid), 0.0) + weight * 3.0
        for cid in set(spec.cards):
            info = norm.card_info(int(cid))
            cost = int(info.get("cost", 0)) if info else 0
            if cost >= 5:
                key_score[int(cid)] = key_score.get(int(cid), 0.0) + weight * (0.3 + 0.08 * cost)

    ranked_keys = [
        cid for cid, _sc in sorted(key_score.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, int(max_keys))]
    ]
    known_hand_cnt = Counter(int(kcid) for kcid in known_opp_hand_cards if int(kcid) > 0)
    hidden_hand_n = max(0, int(opp_hand_size) - sum(known_hand_cnt.values()))

    results: list[KeyCardProbability] = []
    for cid in ranked_keys:
        info = norm.card_info(cid) or {}
        cost = int(info.get("cost", 0))
        name_cn = norm.card_name_cn(cid)
        seen_pub = int(opp_revealed.get(cid, 0))
        known_in_h = int(known_hand_cnt.get(cid, 0))
        outside_cnt = int((outside_hand_counts or {}).get(cid, 0))
        # 防双计：opp_revealed 本身已含公开明牌与回手前打牌记录，故已落位总数取 max(seen_pub, outside_cnt + known_in_h)
        seen_total_for_dp = max(seen_pub, outside_cnt + known_in_h) if known_in_h > 0 else seen_pub
        keep_p = default_mulligan_keep_prob(cost, is_key=True)

        mix_dist: dict[int, float] = {}
        est_copies = 0.0
        for spec, weight in norm_arch:
            copies_in_spec = sum(1 for x in spec.cards if int(x) == cid)
            est_copies += weight * float(copies_in_spec)
            _p1, _exp, d_sub = compute_single_key_mulligan_dp(
                copies_in_deck=copies_in_spec,
                seen_copies=seen_total_for_dp,
                opp_hand_size=hidden_hand_n,
                opp_deck_remaining=opp_deck_remaining,
                mulligan_replaced=mulligan_replaced,
                keep_prob=keep_p,
            )
            for k_hidden, pk in d_sub.items():
                k_tot = k_hidden + known_in_h
                mix_dist[k_tot] = mix_dist.get(k_tot, 0.0) + weight * pk

        s_tot = sum(mix_dist.values()) or 1.0
        mix_dist = {k: v / s_tot for k, v in mix_dist.items() if v > 1e-9}
        if not mix_dist:
            mix_dist = {known_in_h: 1.0}
        p_ge1 = min(1.0, max(0.0, 1.0 - float(mix_dist.get(0, 0.0))))
        exp_c = sum(float(k) * p for k, p in mix_dist.items())
        results.append(
            KeyCardProbability(
                card_id=cid,
                card_name_cn=name_cn,
                cost=cost,
                total_copies_est=est_copies,
                seen_copies=seen_pub,
                at_least_one_prob=p_ge1,
                expected_copies=exp_c,
                exact_dist=mix_dist,
            )
        )

    results.sort(key=lambda item: (-item.at_least_one_prob, -item.cost, item.card_id))
    return results


def _extract_enemy_leader_burn_from_ops(ops: Any, *, depth: int = 0) -> int:
    """递归解析 swb-core bundle.json rules 中的 operations，提取敌方主战者直接伤害数值。"""
    if depth > 4 or not isinstance(ops, list):
        return 0
    total = 0
    for op in ops:
        if not isinstance(op, Mapping):
            continue
        kind = str(op.get("kind") or "").lower()
        target = str(op.get("target") or "").lower()
        amount = op.get("amount")
        amt_i = int(amount) if isinstance(amount, int) and not isinstance(amount, bool) and amount > 0 else 0
        if amt_i > 0 and (
            kind in ("damage_enemy_leader", "drain_enemy_leader")
            or (kind in ("damage_leader", "damage", "damage_all", "damage_selected") and target in _ENEMY_LEADER_TARGETS)
            or (kind in ("damage_all_enemies", "split_damage_enemies") and bool(op.get("include_leader", True)))
        ):
            # 有严苛条件的分支做保守半计或取主干最大值
            total += amt_i
        for nested_key in ("then_operations", "earth_rite_operations", "necromancy_operations"):
            sub = op.get(nested_key)
            if isinstance(sub, list) and sub:
                total = max(total, _extract_enemy_leader_burn_from_ops(sub, depth=depth + 1))
        for opt_key in ("choose_one_options", "optional_operations"):
            sub_opts = op.get(opt_key)
            if isinstance(sub_opts, list):
                best_opt = 0
                for choice in sub_opts:
                    if isinstance(choice, Mapping) and isinstance(choice.get("operations"), list):
                        best_opt = max(best_opt, _extract_enemy_leader_burn_from_ops(choice["operations"], depth=depth + 1))
                    elif isinstance(choice, list):
                        best_opt = max(best_opt, _extract_enemy_leader_burn_from_ops(choice, depth=depth + 1))
                total += best_opt
    return total


@lru_cache(maxsize=1)
def _load_bundle_burn_map() -> dict[int, tuple[int, str]]:
    """一次性解析 swb-core 2.2.0 bundle.json（1,064 卡 / 1,382 规则）全部打脸直伤映射。"""
    if not _BUNDLE_PATH.is_file():
        return {}
    try:
        raw = json.loads(_BUNDLE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

    burn_map: dict[int, tuple[int, str]] = {}
    cards_by_id: dict[int, Mapping[str, Any]] = {}
    for c in raw.get("cards") or ():
        if not isinstance(c, Mapping) or c.get("card_id") is None:
            continue
        cid = int(c["card_id"])
        cards_by_id[cid] = c
        ctype = str(c.get("card_type") or "")
        tag = "法术直伤" if ctype == "法术" else "入场曲直伤"
        ff_dmg = 0
        for eff in c.get("fanfare_effects") or ():
            if isinstance(eff, list) and len(eff) >= 2 and str(eff[0]).lower() == "damage_enemy_leader":
                try:
                    ff_dmg += max(0, int(eff[1]))
                except (TypeError, ValueError):
                    pass
        if ff_dmg > 0:
            burn_map[cid] = (ff_dmg, tag)

    for rule in raw.get("rules") or ():
        if not isinstance(rule, Mapping) or rule.get("card_id") is None:
            continue
        trigger = str(rule.get("trigger") or "").lower()
        if trigger not in _IMMEDIATE_BURN_TRIGGERS:
            continue
        cid = int(rule["card_id"])
        dmg = _extract_enemy_leader_burn_from_ops(rule.get("operations"))
        if dmg <= 0:
            continue
        cinfo = cards_by_id.get(cid) or {}
        ctype = str(cinfo.get("card_type") or "")
        tag = "法术直伤" if (trigger == "spell" or ctype == "法术") else "入场曲直伤"
        prev = burn_map.get(cid)
        if prev is None or dmg > prev[0]:
            burn_map[cid] = (dmg, tag)

    return burn_map


def _estimate_card_direct_damage(
    card_id: int,
    info: Mapping[str, Any] | None,
) -> tuple[int, int, str]:
    """基于 swb-core bundle 规则与卡牌属性返回 `(storm_atk, burn_dmg, tag)`。"""
    if not info:
        return 0, 0, ""
    kws = [str(k).strip().lower() for k in (info.get("keywords") or ())]
    atk = max(0, int(info.get("attack") or 0))
    has_storm = any(k in ("storm", "疾驰") for k in kws)
    storm_atk = atk if (has_storm and atk > 0) else 0
    burn_dmg, burn_tag = _load_bundle_burn_map().get(int(card_id), (0, ""))

    if storm_atk > 0 and burn_dmg > 0:
        return storm_atk, burn_dmg, "疾驰直伤"
    if storm_atk > 0:
        return storm_atk, 0, "疾驰"
    if burn_dmg > 0:
        return 0, burn_dmg, burn_tag
    return 0, 0, ""


def _build_fighters_from_live_board(
    board: Sequence[Mapping[str, Any]],
    *,
    as_attacker: bool,
) -> tuple[Fighter, ...]:
    """统一复用 ward_combat._fighter_from_live_unit，严格兼容沉默/失能/原生印刷词条/毁灭必杀。"""
    fighters: list[Fighter] = []
    for unit in board or ():
        if not isinstance(unit, Mapping):
            continue
        if not as_attacker:
            # 仅提取带守护的防线单位
            from svwb_ai.brain.ward_combat import _effective_unit_keywords

            kws = _effective_unit_keywords(unit)
            if "ward" not in kws and "守护" not in kws:
                continue
        f = _fighter_from_live_unit(unit, require_ready=False)
        if f is not None:
            fighters.append(f)
    return tuple(fighters)


def _compute_board_damage_with_evo(
    opp_attackers: tuple[Fighter, ...],
    my_wards: tuple[Fighter, ...],
    *,
    evo_bonus: int,
    is_super_evo: bool,
) -> int:
    """严格经由 ward_combat.counter_damage 计算进化/超进化单随从后的最大破墙走脸伤害（绝不穿墙硬加）。"""
    base_dmg = int(counter_damage(opp_attackers, my_wards))
    if evo_bonus <= 0 or not opp_attackers:
        return base_dmg
    best = base_dmg
    for idx, att in enumerate(opp_attackers):
        upgraded = att._replace(
            attack=att.attack + evo_bonus,
            life=att.life + evo_bonus,
            super_evolved=(att.super_evolved or is_super_evo),
        )
        mutated = opp_attackers[:idx] + (upgraded,) + opp_attackers[idx + 1 :]
        best = max(best, int(counter_damage(mutated, my_wards)))
    return best


@dataclass(frozen=True)
class NextTurnThreatReport:
    """对手下回合期望直伤、斩杀红警与 Key 牌上手概率完整战报。"""

    my_hp: int
    opp_next_pp: int
    board_guaranteed_damage: int
    evolve_bonus_damage: int
    expected_hand_burst: float
    expected_total_damage: float
    max_plausible_damage: int
    lethal_risk_prob: float
    lethal_alert_level: LethalAlertLevel
    alert_cn: str
    key_probabilities: list[KeyCardProbability] = field(default_factory=list)
    threat_cards: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "my_hp": self.my_hp,
            "opp_next_pp": self.opp_next_pp,
            "board_guaranteed_damage": self.board_guaranteed_damage,
            "evolve_bonus_damage": self.evolve_bonus_damage,
            "expected_hand_burst": round(self.expected_hand_burst, 2),
            "expected_total_damage": round(self.expected_total_damage, 2),
            "max_plausible_damage": self.max_plausible_damage,
            "lethal_risk_prob": round(self.lethal_risk_prob, 4),
            "lethal_alert_level": self.lethal_alert_level,
            "alert_cn": self.alert_cn,
            "key_probabilities": [k.to_dict() for k in self.key_probabilities],
            "threat_cards": list(self.threat_cards),
        }


def compute_next_turn_threat(
    *,
    live_spec: Mapping[str, Any],
    archetype_weights: Sequence[tuple[DeckSpec, float]],
    opp_revealed: Mapping[int, int] | None = None,
    known_opp_hand_cards: Sequence[int] = (),
    outside_hand_counts: Mapping[int, int] | None = None,
    mulligan_replaced: int = 2,
    normalizer: CardNormalizer | None = None,
) -> NextTurnThreatReport:
    """结合 ward_combat 破墙位掩码 DP 与换牌条件 Key 牌概率，输出下回合直伤估算与斩杀红警。"""
    norm = normalizer or CardNormalizer.default()
    me = live_spec.get("me") if isinstance(live_spec.get("me"), Mapping) else {}
    opp = live_spec.get("opp") if isinstance(live_spec.get("opp"), Mapping) else {}

    my_hp = max(0, int(me.get("hp", 20)))
    opp_max_pp = max(0, int(opp.get("max_pp", 0)))
    opp_extra_pp = max(0, int(opp.get("extra_pp", 0)))
    opp_next_pp = min(10, max(1, opp_max_pp + 1)) + (1 if opp_extra_pp > 0 and opp_max_pp < 10 else 0)
    opp_evo = max(0, int(opp.get("evo", 0)))
    opp_sep = max(0, int(opp.get("super_evo", 0)))
    opp_hand_size = len(opp.get("hand") or ()) + max(0, int(opp.get("hand_hidden", 0)))
    opp_deck_rem = max(0, int(opp.get("deck_count", 30)))

    # 基于对手下回合真实个人回合数（而非全局半回合 ply）判定进化/超进化解锁
    opp_is_first = int(live_spec.get("first", 0)) == 1
    opp_turns_started = int(opp.get("turns_started", 0) or 0)
    opp_next_turn_num = (opp_turns_started + 1) if opp_turns_started > 0 else max(1, opp_next_pp)
    evo_unlock_turn = 5 if opp_is_first else 4
    se_unlock_turn = 7 if opp_is_first else 6

    can_se = opp_sep > 0 and opp_next_turn_num >= se_unlock_turn
    can_evo = opp_evo > 0 and opp_next_turn_num >= evo_unlock_turn
    evo_bonus = 3 if can_se else (2 if can_evo else 0)

    # 1. 对手现有场面下回合对我方守护防线的精确破墙走脸伤害（进化增伤同样严格过 ward_combat 校验）
    opp_attackers = _build_fighters_from_live_board(opp.get("board") or (), as_attacker=True)
    my_wards = _build_fighters_from_live_board(me.get("board") or (), as_attacker=False)
    board_dmg = int(counter_damage(opp_attackers, my_wards))
    board_with_evo = _compute_board_damage_with_evo(
        opp_attackers,
        my_wards,
        evo_bonus=evo_bonus,
        is_super_evo=can_se,
    )
    effective_evo_gain = max(0, board_with_evo - board_dmg)

    # 2. 计算换牌条件 Key 牌上手概率（防明牌双计）
    rev_map = dict(opp_revealed or {})
    if not rev_map:
        for cid in opp.get("revealed") or ():
            c_i = int(cid)
            rev_map[c_i] = rev_map.get(c_i, 0) + 1

    key_probs = compute_mulligan_key_probabilities(
        archetype_weights=archetype_weights,
        opp_revealed=rev_map,
        opp_hand_size=opp_hand_size,
        opp_deck_remaining=opp_deck_rem,
        mulligan_replaced=mulligan_replaced,
        normalizer=norm,
        known_opp_hand_cards=known_opp_hand_cards,
        outside_hand_counts=outside_hand_counts,
        max_keys=6,
    )

    # 3. 结合下回合费用预算与上手概率估算手牌爆发直伤（所有疾驰均严格过 ward_combat，烧血直伤无视守护）
    threat_cards: list[dict[str, Any]] = []
    # (single_card_net_dmg, storm_fighter_or_none, burn_dmg, prob, cost, name_cn, tag, cid)
    playable_burst_candidates: list[tuple[int, Fighter | None, int, float, int, str, str, int]] = []
    for kp in key_probs:
        info = norm.card_info(kp.card_id)
        storm_atk, burn_dmg, tag = _estimate_card_direct_damage(kp.card_id, info)
        if (storm_atk <= 0 and burn_dmg <= 0) or kp.cost > opp_next_pp or kp.at_least_one_prob <= 0.01:
            continue
        storm_fighter: Fighter | None = None
        storm_inc = 0
        if storm_atk > 0:
            storm_fighter = Fighter(
                attack=storm_atk,
                life=max(1, int((info or {}).get("life") or 3)),
                face=True,
            )
            # 计算仅加这一张疾驰随从（含若无场攻时的单张进化潜力）相对于已有场攻的净增过墙伤害
            with_single = _compute_board_damage_with_evo(
                opp_attackers + (storm_fighter,),
                my_wards,
                evo_bonus=evo_bonus,
                is_super_evo=can_se,
            )
            storm_inc = max(0, with_single - board_with_evo)
        net_single_dmg = storm_inc + burn_dmg
        if net_single_dmg > 0:
            playable_burst_candidates.append(
                (net_single_dmg, storm_fighter, burn_dmg, kp.at_least_one_prob, kp.cost, kp.card_name_cn, tag, kp.card_id)
            )

    playable_burst_candidates.sort(key=lambda x: (-x[0] * x[3], -x[0], x[4]))
    pp_left = opp_next_pp
    expected_hand_burst = 0.0
    selected_storms: list[Fighter] = []
    selected_burn_sum = 0
    lethal_hand_risk = 0.0
    rem_hp_after_board = max(0, my_hp - board_with_evo)

    for net_dmg, s_fighter, b_dmg, prob, cost, name_cn, tag, cid in playable_burst_candidates[:4]:
        threat_cards.append(
            {
                "card_id": cid,
                "name_cn": name_cn,
                "cost": cost,
                "damage": net_dmg,
                "tag": tag,
                "at_least_one_prob": round(prob, 4),
            }
        )
        if cost <= pp_left:
            expected_hand_burst += float(net_dmg) * prob
            if s_fighter is not None:
                selected_storms.append(s_fighter)
            selected_burn_sum += b_dmg
            pp_left -= cost
        if rem_hp_after_board > 0 and net_dmg >= rem_hp_after_board:
            lethal_hand_risk = 1.0 - (1.0 - lethal_hand_risk) * (1.0 - prob)

    # 整体联合评估多张疾驰 + 已有场面 + 单次进化/超进化过墙后的最高可实现伤害（绝不重复累加场攻）
    combined_board_and_storms = _compute_board_damage_with_evo(
        opp_attackers + tuple(selected_storms),
        my_wards,
        evo_bonus=evo_bonus,
        is_super_evo=can_se,
    )
    max_plausible = combined_board_and_storms + selected_burn_sum
    expected_total = float(board_with_evo) + expected_hand_burst

    if my_hp <= 0 or board_with_evo >= my_hp:
        lethal_risk = 1.0
    elif max_plausible < my_hp:
        lethal_risk = 0.0
    else:
        lethal_risk = min(0.99, max(lethal_hand_risk, (expected_total / max(1, my_hp)) * 0.55))

    if board_with_evo >= my_hp or lethal_risk >= 0.65:
        level: LethalAlertLevel = "lethal"
        alert_cn = (
            f"下回合高危斩杀红警：场攻破墙 {board_with_evo} 点，"
            f"手牌期望补伤 {expected_hand_burst:.1f} 点（最高 {max_plausible} 点 vs 我方 {my_hp} 血）"
        )
    elif max_plausible >= my_hp or lethal_risk >= 0.35:
        level = "danger"
        alert_cn = (
            f"下回合斩杀警戒：场攻破墙 {board_with_evo} + 潜在手牌爆发最高 {max_plausible} 点"
            f"（斩杀风险 {lethal_risk * 100:.0f}%，建议架墙或回血）"
        )
    elif expected_total >= max(4.0, my_hp * 0.55):
        level = "caution"
        alert_cn = f"下回合（{opp_next_pp}费）压血预警：期望直伤 {expected_total:.1f} 点，最高 {max_plausible} 点"
    else:
        level = "safe"
        alert_cn = f"下回合（{opp_next_pp}费）斩杀风险较低（期望直伤 {expected_total:.1f} 点 vs 我方 {my_hp} 血）"

    return NextTurnThreatReport(
        my_hp=my_hp,
        opp_next_pp=opp_next_pp,
        board_guaranteed_damage=board_dmg,
        evolve_bonus_damage=effective_evo_gain,
        expected_hand_burst=expected_hand_burst,
        expected_total_damage=expected_total,
        max_plausible_damage=max_plausible,
        lethal_risk_prob=lethal_risk,
        lethal_alert_level=level,
        alert_cn=alert_cn,
        key_probabilities=key_probs,
        threat_cards=threat_cards,
    )
