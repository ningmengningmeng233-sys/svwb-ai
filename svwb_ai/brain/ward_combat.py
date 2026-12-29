"""小盘面位掩码破墙、溢出直伤与下回合反杀计算器（移植并扩展自 SephieLab ward_combat）。

纯整数位掩码动态规划（零引擎克隆开销），精准建模：
- 守护（Ward）按击破顺序分配最优击打组合，最大化剩余走脸伤害；
- 屏障（Barrier）完整抵消一次非零伤害；
- 必杀（Bane）对无破坏抗性随从一击必杀；
- 多次攻击（Multi-hit）、无视守护（Ignore Ward）与超进化击飞 1 点溅射伤害（SE Splash）；
- 随机分伤（Split Packets）按进场顺序依次分配。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from typing import Any, NamedTuple


# (伤害值, 是否可打主战者, 是否必杀, 可攻击的守护位掩码)
Strike = tuple[int, bool, bool, int]
# (剩余生命值, 是否有屏障, 是否具能力破坏抗性)
Ward = tuple[int, bool, bool]


class Fighter(NamedTuple):
    """抽象盘面战斗单位，用于精准计算反杀与破墙伤害。"""

    attack: int
    life: int
    barrier: bool = False
    bane: bool = False
    protected: bool = False
    hits: int = 1
    ignore_ward: bool = False
    super_evolved: bool = False
    face: bool = True


def split_packets(total: int, followers: Iterable[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    """按进场顺序分配随机/依次分伤数据包；屏障在外部吸收整包伤害。"""
    rem = int(total)
    for uid, hp in followers:
        if rem <= 0:
            break
        hp_i = int(hp)
        if hp_i > 0:
            packet = min(hp_i, rem)
            yield int(uid), packet
            rem -= packet


@lru_cache(maxsize=4096)
def best_ward_break(
    strikes: tuple[Strike, ...],
    wards: tuple[Ward, ...],
) -> tuple[int, tuple[tuple[int, int], ...]] | None:
    """返回击破全部守护后的最大剩余走脸伤害及 `(attacker_idx, ward_idx)` 攻击序列。

    若无法清空所有守护，返回 `None`。
    """
    if not wards:
        return sum(damage for damage, face, _, _ in strikes if face and damage > 0), ()
    if len(strikes) < len(wards) + sum(1 for _, barrier, _ in wards if barrier):
        return None

    @lru_cache(maxsize=None)
    def solve(
        available: int,
        index: int,
        hp: int,
        shield: bool,
    ) -> tuple[int, tuple[tuple[int, int], ...]] | None:
        if index == len(wards):
            rem_face = sum(
                d
                for i, (d, face, _, _) in enumerate(strikes)
                if face and d > 0 and (available & (1 << i))
            )
            return rem_face, ()

        best: tuple[int, tuple[tuple[int, int], ...]] | None = None
        for i, (damage, _, bane, targets) in enumerate(strikes):
            if not (available & (1 << i)) or not (targets & (1 << index)) or damage <= 0:
                continue
            left = available ^ (1 << i)
            if shield:
                result = solve(left, index, hp, False)
            elif damage >= hp or (bane and not wards[index][2]):
                next_ward = wards[index + 1] if index + 1 < len(wards) else (0, False, False)
                result = solve(left, index + 1, next_ward[0], next_ward[1])
            else:
                result = solve(left, index, hp - damage, False)
            if result is None:
                continue
            damage_left, path = result
            if (
                best is None
                or damage_left > best[0]
                or (damage_left == best[0] and len(path) + 1 < len(best[1]))
            ):
                best = damage_left, ((i, index),) + path
        return best

    return solve((1 << len(strikes)) - 1, 0, wards[0][0], wards[0][1])


def unblocked_damage(
    attacks: list[int],
    wards: list[tuple[int, int] | tuple[int, int, bool]],
) -> int:
    """给定攻击力列表与 `(attack, life[, barrier])` 守护列表，计算最大可走脸伤害。"""
    if not attacks:
        return 0
    if not wards:
        return sum(a for a in attacks if a > 0)
    targets = tuple(sorted((int(w[1]), len(w) > 2 and bool(w[2]), False) for w in wards if int(w[1]) > 0))
    strikes = tuple((int(a), True, False, -1) for a in sorted(attacks) if int(a) > 0)
    if not strikes:
        return 0
    if not targets:
        return sum(s[0] for s in strikes)
    result = best_ward_break(strikes, targets)
    return result[0] if result is not None else 0


def _take_hit(target: Fighter, source: Fighter) -> Fighter:
    if source.attack <= 0:
        return target
    if target.barrier:
        return target._replace(barrier=False)
    life = 0 if (source.bane and not target.protected) else target.life - source.attack
    return target._replace(life=life)


@lru_cache(maxsize=4096)
def counter_damage(
    attackers: tuple[Fighter, ...],
    wards: tuple[Fighter, ...],
) -> int:
    """计算一组进攻随从对含守护防线的最大直伤（含多次攻击、无视守护与超进化击飞 1 点溅射）。"""
    if not attackers:
        return 0
    if not wards:
        return sum(max(0, a.attack) * max(0, a.hits) for a in attackers if a.face)
    if not any(a.hits > 1 or a.ignore_ward or a.super_evolved for a in attackers):
        result = best_ward_break(
            tuple((a.attack, a.face, a.bane, -1) for a in attackers),
            tuple((w.life, w.barrier, w.protected) for w in wards),
        )
        return result[0] if result is not None else 0

    # 无视守护随从可直接打脸，或协助击破守护让高攻队友走脸
    best = sum(max(0, a.attack) * max(0, a.hits) for a in attackers if a.ignore_ward and a.face)
    for i, attacker in enumerate(attackers):
        if attacker.attack <= 0 or attacker.hits <= 0 or attacker in attackers[:i]:
            continue
        for j, ward in enumerate(wards):
            if ward in wards[:j]:
                continue
            defender = _take_hit(ward, attacker)
            survivor = attacker if attacker.super_evolved else _take_hit(attacker, ward)
            rest = attackers[:i] + attackers[i + 1 :]
            if survivor.life > 0 and attacker.hits > 1:
                rest += (survivor._replace(hits=attacker.hits - 1),)
            remaining = wards[:j] + wards[j + 1 :]
            if defender.life > 0:
                remaining += (defender,)
            ping = int(attacker.super_evolved and defender.life <= 0)
            best = max(best, ping + counter_damage(rest, remaining))
    return best


@lru_cache(maxsize=1)
def _load_bundle_printed_keywords() -> dict[int, frozenset[str]]:
    """缓存 bundle.json 中每张卡牌的印刷原生词条（小写集合），补全 swb_core.live_view 仅导出后天词条的缺口。"""
    import json
    from pathlib import Path

    bpath = Path(__file__).resolve().parents[2] / "vendor" / "swb-core" / "data" / "bundle.json"
    if not bpath.is_file():
        return {}
    try:
        raw = json.loads(bpath.read_text(encoding="utf-8"))
        cards = raw.get("cards", raw) if isinstance(raw, dict) else raw
        out: dict[int, frozenset[str]] = {}
        for c in cards or ():
            if isinstance(c, Mapping) and c.get("card_id") is not None:
                kws = {str(k).strip().lower() for k in (c.get("keywords") or ()) if str(k).strip()}
                if kws:
                    out[int(c["card_id"])] = frozenset(kws)
        return out
    except Exception:
        return {}


def _effective_unit_keywords(unit: Mapping[str, Any]) -> set[str]:
    kws = {str(k).strip().lower() for k in (unit.get("kw") or ()) if str(k).strip()}
    cid_raw = unit.get("card")
    lost_printed = bool(unit.get("abilities_lost") or unit.get("printed_abilities_removed"))
    if cid_raw is not None and not lost_printed:
        try:
            printed = _load_bundle_printed_keywords().get(int(cid_raw))
            if printed:
                kws |= set(printed)
        except (TypeError, ValueError):
            pass
    removed = {str(k).strip().lower() for k in (unit.get("kw_removed") or ()) if str(k).strip()}
    if removed:
        kws -= removed
    return kws


def _fighter_from_live_unit(unit: Mapping[str, Any], *, require_ready: bool) -> Fighter | None:
    if str(unit.get("kind") or "").lower() != "unit":
        return None
    atk = int(unit.get("atk") or 0)
    hp = int(unit.get("hp") or 0)
    if hp <= 0:
        return None
    kws = _effective_unit_keywords(unit)
    is_ward = "ward" in kws or "守护" in kws
    has_storm = "storm" in kws or "疾驰" in kws
    has_rush = "rush" in kws or "突进" in kws
    evolved = bool(unit.get("evolved", False))
    super_evolved = bool(unit.get("super_evolved", False))
    can_face = True
    if require_ready:
        can_atk = unit.get("can_attack")
        attacked = bool(unit.get("attacked", False))
        if attacked or can_atk is False:
            return None
        summoned = bool(unit.get("summoned_this_turn", False))
        if summoned:
            if has_storm:
                can_face = True
            elif has_rush or evolved or super_evolved:
                can_face = False
            elif can_atk is not True:
                return None
    if unit.get("leader_attack") is False:
        can_face = False
    hits = int(unit.get("attacks_remaining") if unit.get("attacks_remaining") is not None else 1) if require_ready else 1
    if require_ready and hits <= 0:
        return None
    ignores_ward = bool(unit.get("ignores_ward", False) or unit.get("granted_ignores_ward", False))
    return Fighter(
        attack=max(0, atk),
        life=hp,
        barrier=int(unit.get("barrier") or 0) > 0 or "barrier" in kws or "屏障" in kws,
        bane="bane" in kws or "必杀" in kws or "毁灭" in kws,
        protected=bool(unit.get("effect_destroy_immunity", False)),
        hits=max(1, hits),
        ignore_ward=ignores_ward,
        super_evolved=super_evolved,
        face=can_face,
    ) if (not require_ready or atk > 0 or is_ward) else None


def estimate_board_threat(live_spec: Mapping[str, Any]) -> dict[str, Any]:
    """从 `LiveSpec` 字典计算我方当前场面可打脸直伤与敌方下回合场面反杀伤害。"""
    me = live_spec.get("me") if isinstance(live_spec.get("me"), Mapping) else {}
    opp = live_spec.get("opp") if isinstance(live_spec.get("opp"), Mapping) else {}

    me_board = me.get("board") if isinstance(me.get("board"), list) else []
    opp_board = opp.get("board") if isinstance(opp.get("board"), list) else []

    my_wards: list[Fighter] = []
    my_attackers: list[Fighter] = []
    for entry in me_board:
        if not isinstance(entry, Mapping) or str(entry.get("kind") or "").lower() != "unit":
            continue
        kws = _effective_unit_keywords(entry)
        f_def = _fighter_from_live_unit(entry, require_ready=False)
        if f_def is not None and ("ward" in kws or "守护" in kws):
            my_wards.append(f_def)
        f_atk = _fighter_from_live_unit(entry, require_ready=True)
        if f_atk is not None and f_atk.attack > 0:
            my_attackers.append(f_atk)

    opp_wards: list[Fighter] = []
    opp_next_attackers: list[Fighter] = []
    for entry in opp_board:
        if not isinstance(entry, Mapping) or str(entry.get("kind") or "").lower() != "unit":
            continue
        kws = _effective_unit_keywords(entry)
        f_all = _fighter_from_live_unit(entry, require_ready=False)
        if f_all is None:
            continue
        if "ward" in kws or "守护" in kws:
            opp_wards.append(f_all)
        if f_all.attack > 0:
            opp_next_attackers.append(f_all)

    my_hp = int(me.get("hp", 20))
    opp_hp = int(opp.get("hp", 20))
    my_board_face = counter_damage(tuple(my_attackers), tuple(opp_wards))
    opp_board_counter = counter_damage(tuple(opp_next_attackers), tuple(my_wards))
    return {
        "my_board_face_damage": int(my_board_face),
        "my_board_lethal": bool(my_board_face >= opp_hp and opp_hp > 0),
        "opp_board_counter_damage": int(opp_board_counter),
        "opp_board_lethal_threat": bool(opp_board_counter >= my_hp and my_hp > 0),
        "my_hp": my_hp,
        "opp_hp": opp_hp,
        "my_ward_count": len(my_wards),
        "opp_ward_count": len(opp_wards),
    }


__all__ = [
    "Fighter",
    "Strike",
    "Ward",
    "best_ward_break",
    "counter_damage",
    "estimate_board_threat",
    "split_packets",
    "unblocked_damage",
]
