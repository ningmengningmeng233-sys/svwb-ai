"""SV AiRENA (Season 11 / Ver 1.11.0) OpenAPI 自动化实战对战 Bot。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from svwb_ai.arena.client import DEFAULT_ARENA_BASE_URL, ArenaApiError, SvAiArenaClient
from svwb_ai.arena.state_bridge import ArenaStateBridge, _format_submit_from_legal
from svwb_ai.arena.sync_arena import DEFAULT_BUNDLE_PATH
from svwb_ai.brain.router import BrainDecision, BrainRouter
from svwb_ai.decks.registry import DeckRegistry

_LOGGER = logging.getLogger(__name__)
_SAFE_POLL_PATH_RE = re.compile(r"^/?(?:api/)?(?:matchmaking/[A-Za-z0-9_.-]+|join-game)$")


def _validate_poll_path(raw_poll_path: str) -> str:
    """校验服务端返回的 `pollPath` 仅允许安全的匹配/加入相对路径，自动补齐 `/api/` 前缀。"""
    cleaned = raw_poll_path.strip().split("?", 1)[0]
    if ".." in cleaned or "//" in cleaned or not _SAFE_POLL_PATH_RE.match(cleaned):
        raise ArenaApiError(f"拒绝不安全的匹配轮询路径 pollPath: {raw_poll_path!r}")
    norm = cleaned if cleaned.startswith("/") else f"/{cleaned}"
    return norm if norm.startswith("/api/") else f"/api{norm}"


@dataclass
class ArenaGameResult:
    """单场 SV AiRENA 实战对局摘要。"""

    game_id: str
    status: str
    your_seat: int
    winner_seat: int | None
    outcome: float
    turns: int
    actions_submitted: int
    dry_run: bool = False
    routed_model: str = ""
    submitted_history: list[dict[str, Any]] = field(default_factory=list)


class ArenaLiveBot:
    """连接 `SvAiArenaClient`、`ArenaStateBridge` 与 `BrainRouter` 的实战对战智能体。"""

    def __init__(
        self,
        client: SvAiArenaClient,
        router: BrainRouter | None = None,
        deck_cards: list[int] | None = None,
        *,
        own_class: int | None = None,
        bridge: ArenaStateBridge | None = None,
        time_budget_ms: int = 2400,
        poll_wait_seconds: int = 15,
        max_polls: int = 400,
    ) -> None:
        self.client = client
        self.bridge = bridge or ArenaStateBridge(bundle_path=DEFAULT_BUNDLE_PATH)
        self.router = router or BrainRouter(opponent_pool="rotation_s11", high_strength=True)
        self.deck_cards = [int(c) for c in deck_cards] if deck_cards else []
        self.own_class = int(own_class) if own_class is not None else None
        self.time_budget_ms = max(200, int(time_budget_ms))
        self.poll_wait_seconds = max(1, int(poll_wait_seconds))
        self.max_polls = max(1, int(max_polls))
        self._last_decision: BrainDecision | None = None

    @property
    def last_decision(self) -> BrainDecision | None:
        return self._last_decision

    @staticmethod
    def _fallback_legal_submit(state_resp: dict[str, Any]) -> dict[str, Any]:
        """当局面重建或模型搜索抛异常时的零崩溃合法保底动作（优先 end_turn / 空换牌 / 首条合法动作）。"""
        expected_seq = int(state_resp.get("seq") or 0)
        valid_las = [
            la for la in (state_resp.get("legalActions") or []) if isinstance(la, dict)
        ]
        for la in valid_las:
            if la.get("actionType") == "end_turn":
                return _format_submit_from_legal(expected_seq, la)
        for la in valid_las:
            if la.get("actionType") == "mulligan":
                return _format_submit_from_legal(expected_seq, la, override_return_indices=[])
        if valid_las:
            return _format_submit_from_legal(expected_seq, valid_las[0])
        return {"expectedSeq": expected_seq, "actionType": "end_turn"}

    def choose_action(self, state_resp: dict[str, Any]) -> dict[str, Any]:
        """对单个 `GameStateResponse` 执行局面重建、`BrainRouter.decide()` 搜索并输出合法 `SubmitActionRequest`。"""
        legal_actions = state_resp.get("legalActions") or []
        game, spec = self.bridge.game_state_to_game(
            state_resp,
            own_deck_cards=self.deck_cards or None,
            own_class=self.own_class,
            strict_cards=False,
        )
        me_spec = spec["me"]
        opp_spec = spec["opp"]
        my_deck = list(self.deck_cards) if self.deck_cards else list(me_spec.get("deck_list") or [])
        my_cls = int(me_spec["class_id"])
        opp_cls = int(opp_spec["class_id"])
        opp_rev_counts = dict(Counter(int(c) for c in (opp_spec.get("revealed") or [])))

        decision = self.router.decide(
            game=game,
            my_deck_cards=my_deck,
            my_class=my_cls,
            opp_class=opp_cls,
            opp_revealed=opp_rev_counts,
            time_budget_ms=self.time_budget_ms,
        )
        self._last_decision = decision
        follow_ups = [int(step.action_id) for step in decision.steps_cn[1:]]
        return self.bridge.map_to_submit(
            game=game,
            action_id=int(decision.recommended_action),
            legal_actions=legal_actions,
            state_resp=state_resp,
            follow_up_actions=follow_ups,
        )

    def _submit_request_dict(self, game_id: str, submit_req: dict[str, Any]) -> dict[str, Any]:
        return self.client.submit_action(
            game_id,
            expected_seq=int(submit_req["expectedSeq"]),
            action_type=str(submit_req["actionType"]),
            return_indices=submit_req.get("returnIndices"),
            move_kind=submit_req.get("moveKind"),
            index=submit_req.get("index"),
            card_id=submit_req.get("cardId"),
            target=submit_req.get("target"),
            target_card_id=submit_req.get("targetCardId"),
            choices=submit_req.get("choices"),
        )

    def _matchmake(self, *, room_key: str | None = None, new_game: bool = True) -> str:
        """加入队列并轮询直到匹配成功返回 `gameId`。"""
        resp = self.client.join_game(
            new_game=new_game,
            key=room_key,
            wait_seconds=self.poll_wait_seconds,
        )
        polls = 0
        while resp.get("status") != "matched" or not resp.get("gameId"):
            polls += 1
            if polls >= self.max_polls:
                raise ArenaApiError("SV AiRENA 匹配等待超时（未在最大轮询次数内匹配到对手）")
            poll_path = resp.get("pollPath")
            if isinstance(poll_path, str) and poll_path.strip():
                safe_path = _validate_poll_path(poll_path)
                resp = self.client.request_json("POST", safe_path, payload={}, require_auth=True) or {}
            else:
                time.sleep(1.0)
                resp = self.client.join_game(
                    new_game=False,
                    key=room_key,
                    wait_seconds=self.poll_wait_seconds,
                )
        return str(resp["gameId"])

    def play_one_game(
        self,
        game_id: str | None = None,
        *,
        dry_run: bool = False,
        room_key: str | None = None,
    ) -> ArenaGameResult:
        """完整托管或演练一场 SV AiRENA 实时对局（自动处理决策异常兜底、乐观锁 409 重试与轮询超时）。"""
        gid = str(game_id) if game_id else self._matchmake(room_key=room_key, new_game=True)
        after_seq: int | None = None
        actions_submitted = 0
        history: list[dict[str, Any]] = []
        last_state: dict[str, Any] = {}
        terminated_cleanly = False

        for _ in range(self.max_polls):
            state = self.client.get_game_state(
                gid,
                after_seq=after_seq,
                wait_seconds=(self.poll_wait_seconds if after_seq is not None else None),
            )
            last_state = state
            status = str(state.get("status") or "")
            phase = str(state.get("phase") or "")
            seq = int(state.get("seq") or 0)

            if status == "finished" or phase == "finished":
                terminated_cleanly = True
                break

            if not state.get("isYourTurn"):
                after_seq = seq
                continue

            try:
                submit_req = self.choose_action(state)
            except Exception as exc:
                _LOGGER.warning(
                    "choose_action 异常，回退至合法保底动作 (game_id=%s, seq=%d): %s",
                    gid,
                    seq,
                    exc,
                    exc_info=True,
                )
                submit_req = self._fallback_legal_submit(state)

            history.append(submit_req)

            if dry_run:
                terminated_cleanly = True
                break

            try:
                self._submit_request_dict(gid, submit_req)
                actions_submitted += 1
                after_seq = seq
            except ArenaApiError as exc:
                # 409 Conflict: seq 已推进，立即刷新最新 state 重算，不中断对局
                if exc.status_code == 409:
                    _LOGGER.info("动作提交遇到 409 seq 并发推进 (seq=%d)，刷新状态重试", seq)
                    after_seq = None
                    continue
                # 400 invalid_choices: 优先原动作去/补 choices 原位重试，绝不直接 end_turn 弃掉整回合
                if exc.status_code == 400 and "invalid_choices" in str(exc):
                    retry_candidates: list[dict[str, Any]] = []
                    if submit_req.get("choices"):
                        r0 = dict(submit_req)
                        r0.pop("choices", None)
                        retry_candidates.append(r0)
                        if len(submit_req["choices"]) > 1:
                            r1 = dict(submit_req)
                            r1["choices"] = [submit_req["choices"][0]]
                            retry_candidates.append(r1)
                    else:
                        for c_try in ([0], [0, 0]):
                            r_try = dict(submit_req)
                            r_try["choices"] = c_try
                            retry_candidates.append(r_try)
                    recovered = False
                    for cand_req in retry_candidates:
                        try:
                            self._submit_request_dict(gid, cand_req)
                            actions_submitted += 1
                            after_seq = seq
                            recovered = True
                            break
                        except ArenaApiError as exc2:
                            if exc2.status_code == 409:
                                after_seq = None
                                recovered = True
                                break
                            if exc2.status_code != 400:
                                raise
                    if recovered:
                        continue
                raise

        if not terminated_cleanly:
            raise ArenaApiError(
                f"SV AiRENA 对局轮询超时：达到 max_polls={self.max_polls} 仍未结束 (game_id={gid})"
            )

        your_seat = int(last_state.get("yourSeat") or 0)
        battle = last_state.get("battle") or {}
        raw_winner = battle.get("winner")
        winner_seat = int(raw_winner) if raw_winner is not None else None
        if battle.get("isBothLose"):
            outcome = -1.0
        elif winner_seat is None or battle.get("isDraw"):
            outcome = 0.0
        elif winner_seat == your_seat:
            outcome = 1.0
        else:
            outcome = -1.0

        final_status = "dry_run" if dry_run and last_state.get("status") != "finished" else str(last_state.get("status") or "finished")
        return ArenaGameResult(
            game_id=gid,
            status=final_status,
            your_seat=your_seat,
            winner_seat=winner_seat,
            outcome=outcome,
            turns=int(battle.get("totalTurns") or 0),
            actions_submitted=actions_submitted,
            dry_run=dry_run,
            routed_model=self._last_decision.routed_model if self._last_decision else "",
            submitted_history=history,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SV AiRENA S11 (Ver 1.11.0) OpenAPI 实战对战 Bot")
    p.add_argument("--base-url", default=DEFAULT_ARENA_BASE_URL, help="SV AiRENA API 地址")
    p.add_argument("--api-key", default=os.environ.get("SV_ARENA_API_KEY", ""), help="X-Api-Key（默认读取 SV_ARENA_API_KEY）")
    p.add_argument("--agent-index", type=int, default=None, help="可选 X-Agent-Index")
    p.add_argument("--deck-id", default="u_rune_sylva_spell_s11", help="本地 DeckRegistry 卡组 ID")
    p.add_argument("--game-id", default=None, help="接管已有对局 ID（留空则自动匹配）")
    p.add_argument("--room-key", default=None, help="房间匹配密钥（留空为天梯匹配）")
    p.add_argument("--time-budget-ms", type=int, default=2400, help="单步搜索预算毫秒数（>=2000 开启竞技满血深搜）")
    p.add_argument("--dry-run", action="store_true", help="仅读取一帧并打印推荐动作，不实际提交")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    reg = DeckRegistry.default()
    deck_spec = reg.ace_decks().get(args.deck_id) or next(
        (m for m in reg.meta_archetypes() if m.id == args.deck_id),
        None,
    )
    if deck_spec is None:
        parser.error(f"未在 DeckRegistry 中找到指定的卡组 ID: {args.deck_id!r}")

    deck_cards = list(deck_spec.cards)
    own_cls = int(deck_spec.class_id)

    client = SvAiArenaClient(
        base_url=args.base_url,
        api_key=args.api_key or None,
        agent_index=args.agent_index,
    )
    bot = ArenaLiveBot(
        client=client,
        deck_cards=deck_cards,
        own_class=own_cls,
        time_budget_ms=args.time_budget_ms,
    )
    try:
        res = bot.play_one_game(game_id=args.game_id, dry_run=args.dry_run, room_key=args.room_key)
    except ArenaApiError as exc:
        print(
            json.dumps(
                {"error": str(exc), "status_code": exc.status_code},
                ensure_ascii=False,
            )
        )
        return 1

    print(
        json.dumps(
            {
                "game_id": res.game_id,
                "status": res.status,
                "your_seat": res.your_seat,
                "winner_seat": res.winner_seat,
                "outcome": res.outcome,
                "turns": res.turns,
                "actions_submitted": res.actions_submitted,
                "routed_model": res.routed_model,
                "last_submit": res.submitted_history[-1] if res.submitted_history else None,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
