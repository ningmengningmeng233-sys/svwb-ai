"""SV AiRENA 离线协议容错演练引擎（纯内存 Mock 客户端 + 确定性快速路由器，零外网与磁盘副作用）。"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import random
import time
from typing import TYPE_CHECKING, Any
import uuid

from svwb_ai.arena.client import ArenaAmbiguousSubmit, ArenaApiError
from svwb_ai.arena.live_bot import ArenaLiveBot
from svwb_ai.arena.state_bridge import (
    CHOICE_OFFSET,
    END_TURN,
    PLAY_OFFSET,
    ArenaStateBridge,
    legal_action_signature,
)
from svwb_ai.brain.router import BrainDecision, TurnStepAdvice

if TYPE_CHECKING:
    from svwb_ai.web.studio_types import DrillCheck, DrillRecord


def _utc_now_iso() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


class DrillFastRouter:
    """供离线容错演练使用的确定性本地路由器（基于真实 swb_core 合法动作集与 q 值排序）。"""

    def __init__(self, *, seed: int = 20261229, routed_model: str = "pure_search") -> None:
        self._rng = random.Random(int(seed))
        self._routed_model = routed_model

    def reset_game(self, game_id: str | None = None) -> None:
        return None

    def decide(
        self,
        *,
        game: Any,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int],
        time_budget_ms: int = 500,
        opp_class_confident: bool = True,
        live_spec: dict[str, Any] | None = None,
        game_id: str | None = None,
    ) -> BrainDecision:
        legal = [int(a) for a in game.legal_actions()]
        if not legal:
            legal = [END_TURN]

        mull_actions = [a for a in legal if CHOICE_OFFSET <= a < CHOICE_OFFSET + 16]
        if mull_actions:
            preferred = CHOICE_OFFSET + (1 + self._rng.randint(0, 13))
            if preferred not in mull_actions:
                preferred = mull_actions[-1]
            action_q = {
                a: round(0.60 - 0.01 * idx, 4) for idx, a in enumerate(mull_actions)
            }
            action_q[preferred] = 0.88
            return BrainDecision(
                recommended_action=preferred,
                win_prob=0.55,
                is_lethal=False,
                steps_cn=[
                    TurnStepAdvice(
                        action_id=preferred, text_cn="离线演练换牌", q_value=0.88
                    )
                ],
                routed_model=self._routed_model,
                opp_top_archetypes=[],
                opp_warnings_cn=[],
                elapsed_ms=1.0,
                action_q=action_q,
            )

        play_actions = sorted(a for a in legal if PLAY_OFFSET <= a < PLAY_OFFSET + 9)
        other_actions = [
            a for a in legal if a not in play_actions and a != END_TURN
        ]
        ranked = (
            play_actions
            + other_actions
            + ([END_TURN] if END_TURN in legal else [])
        )
        action_q: dict[int, float] = {}
        base_q = 0.82
        for idx, aid in enumerate(ranked):
            action_q[aid] = round(base_q - 0.12 * idx, 4)
        best = ranked[0]
        return BrainDecision(
            recommended_action=best,
            win_prob=0.62,
            is_lethal=False,
            steps_cn=[
                TurnStepAdvice(
                    action_id=best, text_cn="离线演练动作", q_value=action_q[best]
                )
            ],
            routed_model=self._routed_model,
            opp_top_archetypes=[],
            opp_warnings_cn=[],
            elapsed_ms=1.0,
            action_q=action_q,
        )


class DrillMockArenaClient:
    """纯内存 Mock SV AiRENA 客户端：按阶段精准注入 400 / 409 / 超时对账故障，零外网 IO。"""

    def __init__(
        self,
        *,
        game_id: str,
        deck_cards: list[int],
        class_id: int,
        inject_400: bool,
        inject_409: bool,
        inject_timeout: bool,
    ) -> None:
        self.game_id = game_id
        self.deck_cards = list(deck_cards)
        self.class_id = int(class_id)
        self.inject_400 = bool(inject_400)
        self.inject_409 = bool(inject_409)
        self.inject_timeout = bool(inject_timeout)

        self.seq = 0
        self.phase = "mulligan"
        self.status = "playing"

        self.mulligan_submitted: dict[str, Any] | None = None
        self.injected_400_fired = False
        self.rejected_400_sig: tuple[Any, ...] | None = None
        self.recovered_400_sig: tuple[Any, ...] | None = None

        self.injected_409_fired = False
        self.recovered_409_seq: int | None = None

        self.injected_timeout_fired = False
        self.reconcile_get_after_timeout = False
        self.recovered_timeout_submit = False

        self._hand_cards = [10201110, 10001120]
        self._opening_hand = (
            self.deck_cards[:4]
            if len(self.deck_cards) >= 4
            else [10201110, 10001120, 10001110, 10201110]
        )

    @staticmethod
    def _hand_entry(cid: int) -> dict[str, Any]:
        return {
            "card": {"cardId": int(cid), "form": "base"},
            "boosts": 0,
            "costModifier": 0,
            "tempCostDelta": 0,
            "atkMod": 0,
            "defMod": 0,
            "kwMod": 0,
            "fused": False,
            "fusedThisTurn": False,
            "lastWordLost": False,
        }

    def build_playing_state(self, seq: int) -> dict[str, Any]:
        """构造包含日文片假名纹章与两个合法 Play 动作的实战局面帧。"""
        hand_entries = [self._hand_entry(cid) for cid in self._hand_cards]
        legal_actions = [
            {
                "actionType": "move",
                "moveKind": "Play",
                "index": 0,
                "cardId": self._hand_cards[0],
            },
            {
                "actionType": "move",
                "moveKind": "Play",
                "index": 1,
                "cardId": self._hand_cards[1],
            },
            {"actionType": "end_turn"},
        ]
        return {
            "gameId": self.game_id,
            "status": "playing",
            "phase": "playing",
            "seq": int(seq),
            "yourSeat": 0,
            "isYourTurn": True,
            "battle": {
                "totalTurns": 4,
                "turnLimit": 80,
                "current": 0,
                "winner": None,
                "isDraw": False,
                "first": {
                    "className": "ネメシス" if self.class_id == 7 else "",
                    "isSecond": False,
                    "life": 19,
                    "maxLife": 20,
                    "pp": 5,
                    "maxPp": 5,
                    "turnCount": 3,
                    "ep": 2,
                    "sep": 2,
                    "evolvedThisTurn": False,
                    "handCount": len(hand_entries),
                    "deckCount": 32,
                    "hand": hand_entries,
                    "board": [],
                    "graveyard": [],
                    "crests": [
                        {
                            "name": "クレスト：ウィンターハート・オーキス＆ツヴァイ",
                            "countdown": None,
                        },
                    ],
                },
                "second": {
                    "className": "ビショップ",
                    "isSecond": True,
                    "life": 18,
                    "maxLife": 20,
                    "pp": 0,
                    "maxPp": 4,
                    "turnCount": 2,
                    "ep": 2,
                    "sep": 2,
                    "evolvedThisTurn": False,
                    "handCount": 4,
                    "deckCount": 33,
                    "board": [],
                    "graveyard": [],
                    "crests": [
                        {"name": "クレスト：不毛の証言", "countdown": 3},
                    ],
                    "publicHand": [],
                },
            },
            "legalActions": legal_actions,
        }

    def _build_mulligan_state(self) -> dict[str, Any]:
        hand_entries = [self._hand_entry(cid) for cid in self._opening_hand]
        all_16 = [
            {
                "actionType": "mulligan",
                "returnIndices": [i for i in range(4) if (mask & (1 << i)) != 0],
            }
            for mask in range(16)
        ]
        return {
            "gameId": self.game_id,
            "status": "playing",
            "phase": "mulligan",
            "seq": 0,
            "yourSeat": 0,
            "isYourTurn": True,
            "battle": {
                "totalTurns": 1,
                "turnLimit": 80,
                "current": 0,
                "winner": None,
                "isDraw": False,
                "first": {
                    "isSecond": False,
                    "life": 20,
                    "maxLife": 20,
                    "pp": 0,
                    "maxPp": 0,
                    "turnCount": 0,
                    "ep": 2,
                    "sep": 2,
                    "evolvedThisTurn": False,
                    "handCount": len(hand_entries),
                    "deckCount": 36,
                    "hand": hand_entries,
                    "board": [],
                    "graveyard": [],
                    "crests": [],
                },
                "second": {
                    "isSecond": True,
                    "life": 20,
                    "maxLife": 20,
                    "pp": 0,
                    "maxPp": 0,
                    "turnCount": 0,
                    "ep": 2,
                    "sep": 2,
                    "evolvedThisTurn": False,
                    "handCount": 4,
                    "deckCount": 36,
                    "board": [],
                    "graveyard": [],
                    "crests": [],
                    "publicHand": [],
                },
            },
            "legalActions": all_16,
        }

    def _build_finished_state(self) -> dict[str, Any]:
        return {
            "gameId": self.game_id,
            "status": "finished",
            "phase": "finished",
            "seq": self.seq,
            "yourSeat": 0,
            "isYourTurn": False,
            "battle": {
                "totalTurns": 5,
                "turnLimit": 80,
                "current": 0,
                "winner": 0,
                "isDraw": False,
                "first": {},
                "second": {},
            },
            "legalActions": [],
        }

    def get_game_state(
        self,
        game_id: str,
        *,
        after_seq: int | None = None,
        wait_seconds: int | None = None,
    ) -> dict[str, Any]:
        if (
            self.injected_timeout_fired
            and not self.recovered_timeout_submit
            and after_seq is None
        ):
            self.reconcile_get_after_timeout = True
        if self.status == "finished":
            return self._build_finished_state()
        if self.phase == "mulligan":
            return self._build_mulligan_state()
        return self.build_playing_state(self.seq)

    def submit_action(
        self,
        game_id: str,
        *,
        expected_seq: int,
        action_type: str,
        return_indices: list[int] | None = None,
        move_kind: str | None = None,
        index: int | None = None,
        card_id: int | None = None,
        target: Any = None,
        target_card_id: int | None = None,
        choices: Any = None,
    ) -> dict[str, Any]:
        req_dict: dict[str, Any] = {
            "expectedSeq": expected_seq,
            "actionType": action_type,
        }
        if return_indices is not None:
            req_dict["returnIndices"] = list(return_indices)
        if move_kind is not None:
            req_dict["moveKind"] = move_kind
        if index is not None:
            req_dict["index"] = index
        if card_id is not None:
            req_dict["cardId"] = card_id
        if target is not None:
            req_dict["target"] = target
        if target_card_id is not None:
            req_dict["targetCardId"] = target_card_id
        if choices is not None:
            req_dict["choices"] = choices

        if self.phase == "mulligan":
            if action_type != "mulligan":
                raise ArenaApiError("expected mulligan", status_code=400)
            self.mulligan_submitted = dict(req_dict)
            self.phase = "playing"
            self.seq = 1
            return self.build_playing_state(self.seq)

        if self.seq == 1:
            sig = legal_action_signature(req_dict)
            if self.inject_400 and not self.injected_400_fired:
                self.injected_400_fired = True
                self.rejected_400_sig = sig
                raise ArenaApiError(
                    "simulated invalid_choices error at seq=1",
                    status_code=400,
                    body='{"error":"invalid_choices","message":"simulated 400 drill fault"}',
                )
            if self.injected_400_fired and self.recovered_400_sig is None:
                self.recovered_400_sig = sig
            self.seq = 2
            return self.build_playing_state(self.seq)

        if self.seq == 2:
            if self.inject_409 and not self.injected_409_fired:
                self.injected_409_fired = True
                self.seq = 3
                raise ArenaApiError(
                    "simulated seq_mismatch conflict",
                    status_code=409,
                    body='{"error":"seq_mismatch","serverSeq":3}',
                )
            self.seq = 3
            return self.build_playing_state(self.seq)

        if self.seq == 3:
            if (
                self.injected_409_fired
                and self.recovered_409_seq is None
                and expected_seq == 3
            ):
                self.recovered_409_seq = expected_seq
            if self.inject_timeout and not self.injected_timeout_fired:
                self.injected_timeout_fired = True
                raise ArenaAmbiguousSubmit(
                    "simulated submit read timeout (response uncertain)",
                    url="mock://drill/action",
                )
            if self.injected_timeout_fired:
                self.recovered_timeout_submit = True
            self.seq = 4
            self.status = "finished"
            self.phase = "finished"
            return self._build_finished_state()

        self.status = "finished"
        self.phase = "finished"
        return self._build_finished_state()


def run_offline_fault_drill(
    *,
    bundle_path: Path,
    strategy_id: str,
    deck_cards: list[int],
    class_id: int,
    seed: int,
    inject_400: bool,
    inject_409: bool,
    inject_timeout: bool,
) -> DrillRecord:
    """运行真实 ArenaStateBridge + ArenaLiveBot 的离线容错与故障注入校验。"""
    t0 = time.perf_counter()
    drill_gid = f"drill-{seed}-{uuid.uuid4().hex[:8]}"

    bridge = ArenaStateBridge(bundle_path=bundle_path, unknown_log_path=None)
    mock_client = DrillMockArenaClient(
        game_id=drill_gid,
        deck_cards=deck_cards,
        class_id=class_id,
        inject_400=inject_400,
        inject_409=inject_409,
        inject_timeout=inject_timeout,
    )

    crest_state = mock_client.build_playing_state(seq=1)
    _, crest_spec = bridge.game_state_to_game(
        crest_state,
        own_deck_cards=deck_cards,
        own_class=class_id,
        strict_cards=False,
    )
    me_emblem_ids = [
        str(e.get("id")) for e in (crest_spec.get("me", {}).get("emblems") or [])
    ]
    opp_emblem_ids = [
        str(e.get("id")) for e in (crest_spec.get("opp", {}).get("emblems") or [])
    ]
    crest_ok = (
        "winterfest_11174112" in me_emblem_ids
        and "fruitless_testimony" in opp_emblem_ids
        and len(bridge.unknown_cards_seen) == 0
    )

    drill_router = DrillFastRouter(seed=seed, routed_model="pure_search")
    bot = ArenaLiveBot(
        client=mock_client,
        router=drill_router,
        deck_cards=deck_cards,
        own_class=class_id,
        bridge=bridge,
        time_budget_ms=300,
        poll_wait_seconds=1,
        max_polls=40,
        unknown_log_path=None,
        sleep_fn=lambda _s: None,
    )
    game_res = bot.play_one_game(game_id=drill_gid, dry_run=False)
    metrics = game_res.metrics
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    mull_fb = int(metrics.fallback_by_reason.get("mulligan_default_first", 0))
    mull_sub = mock_client.mulligan_submitted
    mull_ret = mull_sub.get("returnIndices") if isinstance(mull_sub, dict) else None
    mull_ok = (
        mull_sub is not None
        and mull_sub.get("actionType") == "mulligan"
        and isinstance(mull_ret, list)
        and all(isinstance(i, int) and 0 <= i <= 3 for i in mull_ret)
        and mull_fb == 0
    )

    checks: list[DrillCheck] = [
        {
            "name": "mulligan_bitmask_4bit",
            "injected": True,
            "passed": mull_ok,
            "detail": (
                f"换牌映射 returnIndices={mull_ret}，mulligan_default_first={mull_fb}"
                if mull_ok
                else f"换牌映射失败：submitted={mull_sub}, mulligan_default_first={mull_fb}"
            ),
        },
        {
            "name": "katakana_crest_emblem",
            "injected": True,
            "passed": crest_ok,
            "detail": (
                f"已识别片假名纹章 me={me_emblem_ids} / opp={opp_emblem_ids}，未知卡=0"
                if crest_ok
                else f"纹章识别异常：me={me_emblem_ids}, opp={opp_emblem_ids}, unknown={len(bridge.unknown_cards_seen)}"
            ),
        },
    ]

    if inject_400:
        ok_400 = (
            mock_client.injected_400_fired
            and metrics.submit_400 >= 1
            and metrics.invalid_choices >= 1
            and mock_client.recovered_400_sig is not None
            and mock_client.recovered_400_sig != mock_client.rejected_400_sig
        )
        q_alt_cnt = int(metrics.fallback_by_reason.get("alt_q_ranked_after_400", 0))
        checks.append(
            {
                "name": "fault_400_invalid_choices",
                "injected": True,
                "passed": ok_400,
                "detail": (
                    f"捕获 400(invalid_choices)={metrics.submit_400} 次，拉黑首动作并按 q 排序切换备选成功 (alt_q={q_alt_cnt})"
                    if ok_400
                    else f"400 恢复未通过：fired={mock_client.injected_400_fired}, submit_400={metrics.submit_400}"
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "fault_400_invalid_choices",
                "injected": False,
                "passed": True,
                "detail": "未启用 400 故障注入（跳过）",
            }
        )

    if inject_409:
        ok_409 = (
            mock_client.injected_409_fired
            and metrics.conflicts_409 >= 1
            and mock_client.recovered_409_seq == 3
        )
        checks.append(
            {
                "name": "fault_409_seq_mismatch",
                "injected": True,
                "passed": ok_409,
                "detail": (
                    f"捕获 409(seq_mismatch)={metrics.conflicts_409} 次，拉取最新 seq=3 重算并提交成功"
                    if ok_409
                    else f"409 恢复未通过：fired={mock_client.injected_409_fired}, conflicts_409={metrics.conflicts_409}"
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "fault_409_seq_mismatch",
                "injected": False,
                "passed": True,
                "detail": "未启用 409 故障注入（跳过）",
            }
        )

    if inject_timeout:
        ok_to = (
            mock_client.injected_timeout_fired
            and metrics.ambiguous_submits >= 1
            and mock_client.reconcile_get_after_timeout
            and mock_client.recovered_timeout_submit
        )
        checks.append(
            {
                "name": "fault_submit_timeout",
                "injected": True,
                "passed": ok_to,
                "detail": (
                    f"捕获超时悬疑提交={metrics.ambiguous_submits} 次，GET 对账确认 seq 未推进后安全重送完成终局"
                    if ok_to
                    else f"超时对账恢复未通过：fired={mock_client.injected_timeout_fired}, reconcile={mock_client.reconcile_get_after_timeout}"
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "fault_submit_timeout",
                "injected": False,
                "passed": True,
                "detail": "未启用提交超时注入（跳过）",
            }
        )

    all_passed = all(c["passed"] for c in checks) and game_res.status == "finished"
    passed_cnt = sum(1 for c in checks if c["passed"])
    return {
        "id": f"drill-{uuid.uuid4().hex[:10]}",
        "timestamp_utc": _utc_now_iso(),
        "mode": "offline_drill",
        "strategy": strategy_id,
        "seed": seed,
        "passed": all_passed,
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "summary": (
            f"离线容错演练全部通过 ({passed_cnt}/{len(checks)}) · 提交确认 {game_res.actions_submitted} 步 · 耗时 {elapsed_ms}ms"
            if all_passed
            else f"离线容错演练存在失败项 ({passed_cnt}/{len(checks)})"
        ),
    }
