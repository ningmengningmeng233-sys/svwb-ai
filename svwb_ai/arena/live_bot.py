"""SV AiRENA (Season 11 / Ver 1.11.0) OpenAPI 自动化实战对战 Bot（断线续打 + 状态对账 + 演练零副作用）。"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from svwb_ai.arena.client import (
    DEFAULT_ARENA_BASE_URL,
    ArenaAmbiguousSubmit,
    ArenaApiError,
    ArenaAuthError,
    ArenaHttpError,
    ArenaNetworkError,
    Idempotency,
    SvAiArenaClient,
)
from svwb_ai.arena.state_bridge import (
    ArenaStateBridge,
    _format_submit_from_legal,
    _normalize_legal_choices,
    legal_action_signature,
)
from svwb_ai.arena.sync_arena import DEFAULT_BUNDLE_PATH
from svwb_ai.arena.transport import redact_secrets
from svwb_ai.brain.router import BrainDecision, BrainRouter
from svwb_ai.decks.registry import DeckRegistry

_LOGGER = logging.getLogger(__name__)
_SAFE_POLL_PATH_RE = re.compile(r"^/?(?:api/)?(?:matchmaking/[A-Za-z0-9_.-]+|join-game)$")
DEFAULT_UNKNOWN_LOG_PATH = Path("logs/arena_unknown_cards.jsonl")
_RETRYABLE_POLL_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def _validate_poll_path(raw_poll_path: str) -> str:
    """校验服务端返回的 `pollPath` 仅允许安全的匹配/加入相对路径，自动补齐 `/api/` 前缀。"""
    cleaned = raw_poll_path.strip().split("?", 1)[0]
    if ".." in cleaned or "//" in cleaned or not _SAFE_POLL_PATH_RE.match(cleaned):
        raise ArenaApiError(f"拒绝不安全的匹配轮询路径 pollPath: {raw_poll_path!r}")
    norm = cleaned if cleaned.startswith("/") else f"/{cleaned}"
    return norm if norm.startswith("/api/") else f"/api{norm}"


def _extract_server_seq(exc: ArenaApiError) -> int | None:
    """尝试从 409 响应体 JSON 中提取服务端当前 `seq` 以便诊断日志打印。"""
    body = getattr(exc, "body", "") or ""
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    for key in ("serverSeq", "currentSeq", "actualSeq", "seq"):
        val = parsed.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


@dataclass
class BotMetrics:
    """单场实盘对局的可观测运行指标。"""

    decision_ms: list[float] = field(default_factory=list)
    conflicts_409: int = 0
    invalid_choices: int = 0
    submit_400: int = 0
    map_fallbacks: int = 0
    fallback_by_reason: dict[str, int] = field(default_factory=dict)
    reconnects: int = 0
    ambiguous_submits: int = 0
    unknown_cards: int = 0
    history_check_skipped: int = 0
    outage_seconds: float = 0.0
    action_errors: list[str] = field(default_factory=list)

    def record_fallback(self, reason: str) -> None:
        self.map_fallbacks += 1
        self.fallback_by_reason[reason] = int(self.fallback_by_reason.get(reason, 0)) + 1

    def to_dict(self) -> dict[str, Any]:
        avg_ms = (sum(self.decision_ms) / len(self.decision_ms)) if self.decision_ms else 0.0
        max_ms = max(self.decision_ms) if self.decision_ms else 0.0
        return {
            "decision_steps": len(self.decision_ms),
            "avg_decision_ms": round(avg_ms, 1),
            "max_decision_ms": round(max_ms, 1),
            "conflicts_409": int(self.conflicts_409),
            "invalid_choices": int(self.invalid_choices),
            "submit_400": int(self.submit_400),
            "map_fallbacks": int(self.map_fallbacks),
            "fallback_by_reason": dict(self.fallback_by_reason),
            "reconnects": int(self.reconnects),
            "ambiguous_submits": int(self.ambiguous_submits),
            "unknown_cards": int(self.unknown_cards),
            "history_check_skipped": int(self.history_check_skipped),
            "outage_seconds": round(float(self.outage_seconds), 2),
            "action_errors": list(self.action_errors[:10]),
        }


class ArenaGameAbandonedError(ArenaNetworkError):
    """对局中途累计断线超出 `max_outage_s`，无法继续续上当前对局。"""

    def __init__(
        self,
        message: str,
        *,
        game_id: str,
        last_state: dict[str, Any] | None = None,
        actions_submitted: int = 0,
        submitted_history: list[dict[str, Any]] | None = None,
        metrics: BotMetrics | None = None,
    ) -> None:
        super().__init__(message)
        self.game_id = game_id
        self.last_state = dict(last_state or {})
        self.actions_submitted = int(actions_submitted)
        self.submitted_history = list(submitted_history or [])
        self.metrics = metrics or BotMetrics()


class ArenaGameTimeoutError(ArenaApiError):
    """对局达到 `max_polls` 轮询上限仍未结束。"""

    def __init__(
        self,
        message: str,
        *,
        game_id: str,
        last_state: dict[str, Any] | None = None,
        actions_submitted: int = 0,
        submitted_history: list[dict[str, Any]] | None = None,
        metrics: BotMetrics | None = None,
    ) -> None:
        super().__init__(message)
        self.game_id = game_id
        self.last_state = dict(last_state or {})
        self.actions_submitted = int(actions_submitted)
        self.submitted_history = list(submitted_history or [])
        self.metrics = metrics or BotMetrics()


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
    candidate_model: str = ""
    fallback_reason: str = ""
    submitted_history: list[dict[str, Any]] = field(default_factory=list)
    terminal_result: str = ""
    metrics: BotMetrics = field(default_factory=BotMetrics)
    recommended_action_preview: dict[str, Any] | None = None


@runtime_checkable
class ArenaGameClientProtocol(Protocol):
    """对局阶段最小客户端协议（真实 `SvAiArenaClient` 与离线演练 Mock 均满足）。"""

    def get_game_state(
        self,
        game_id: str,
        *,
        after_seq: int | None = None,
        wait_seconds: int | None = None,
    ) -> dict[str, Any]: ...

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
    ) -> dict[str, Any]: ...


@runtime_checkable
class BrainRouterProtocol(Protocol):
    """决策路由器最小协议（真实 `BrainRouter` 与离线演练路由器均满足）。"""

    def reset_game(self, game_id: str | None = None) -> None: ...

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
    ) -> BrainDecision: ...


class ArenaLiveBot:
    """连接 `SvAiArenaClient`、`ArenaStateBridge` 与 `BrainRouter` 的实战对战智能体。"""

    def __init__(
        self,
        client: SvAiArenaClient | ArenaGameClientProtocol,
        router: BrainRouter | BrainRouterProtocol | None = None,
        deck_cards: list[int] | None = None,
        *,
        own_class: int | None = None,
        bridge: ArenaStateBridge | None = None,
        time_budget_ms: int = 2400,
        poll_wait_seconds: int = 10,
        max_polls: int = 400,
        unknown_log_path: Path | str | None = DEFAULT_UNKNOWN_LOG_PATH,
        max_outage_s: float = 600.0,
        reconnect_backoff_base: float = 2.0,
        reconnect_backoff_cap: float = 30.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_game_matched: Callable[[str], None] | None = None,
        agent_id: str | None = None,
    ) -> None:
        self.client = client
        self.unknown_log_path: Path | None = Path(unknown_log_path) if unknown_log_path is not None else None
        self.bridge = bridge or ArenaStateBridge(
            bundle_path=DEFAULT_BUNDLE_PATH,
            unknown_log_path=self.unknown_log_path,
        )
        self.router = router or BrainRouter(opponent_pool="rotation_s11", high_strength=True)
        self.deck_cards = [int(c) for c in deck_cards] if deck_cards else []
        self.own_class = int(own_class) if own_class is not None else None
        self.time_budget_ms = max(200, int(time_budget_ms))
        self.poll_wait_seconds = max(1, int(poll_wait_seconds))
        self.max_polls = max(1, int(max_polls))
        self.max_outage_s = max(0.0, float(max_outage_s))
        self.reconnect_backoff_base = max(0.0, float(reconnect_backoff_base))
        self.reconnect_backoff_cap = max(self.reconnect_backoff_base, float(reconnect_backoff_cap))
        self._sleep = sleep_fn
        self.on_game_matched = on_game_matched
        self.agent_id = agent_id.strip() if isinstance(agent_id, str) and agent_id.strip() else None
        self._last_decision: BrainDecision | None = None
        self._last_game: Any = None
        self._last_metrics: BotMetrics = BotMetrics()

    @property
    def last_decision(self) -> BrainDecision | None:
        return self._last_decision

    @property
    def last_metrics(self) -> BotMetrics:
        return self._last_metrics

    @staticmethod
    def _fallback_legal_submit(
        state_resp: dict[str, Any],
        *,
        rejected_sigs: set[tuple[Any, ...]] | None = None,
    ) -> dict[str, Any]:
        """当局面重建或模型搜索抛异常时的零崩溃合法保底动作（优先 end_turn / 空换牌 / 首条合法动作）。"""
        expected_seq = int(state_resp.get("seq") or 0)
        rejected = rejected_sigs or set()
        valid_las = [
            la
            for la in (state_resp.get("legalActions") or [])
            if isinstance(la, dict) and legal_action_signature(la) not in rejected
        ]
        for la in valid_las:
            if la.get("actionType") == "end_turn":
                return _format_submit_from_legal(expected_seq, la)
        for la in valid_las:
            if la.get("actionType") == "mulligan":
                return _format_submit_from_legal(expected_seq, la, override_return_indices=[])
        for la in valid_las:
            try:
                return _format_submit_from_legal(expected_seq, la)
            except ValueError:
                continue
        return {"expectedSeq": expected_seq, "actionType": "end_turn"}

    def _call_router_decide(
        self,
        *,
        game: Any,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int],
        time_budget_ms: int,
        opp_class_confident: bool,
        live_spec: dict[str, Any],
        game_id: str | None,
    ) -> BrainDecision:
        """向 BrainRouter.decide 透传完整上下文（含 opp_class_confident/live_spec/game_id），并向后兼容精简测试桩。"""
        decide_fn = self.router.decide
        extra_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(decide_fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_var_kw or "opp_class_confident" in sig.parameters:
                extra_kwargs["opp_class_confident"] = bool(opp_class_confident)
            if has_var_kw or "live_spec" in sig.parameters:
                extra_kwargs["live_spec"] = live_spec
            if has_var_kw or "game_id" in sig.parameters:
                extra_kwargs["game_id"] = game_id
        except (TypeError, ValueError):
            extra_kwargs = {
                "opp_class_confident": bool(opp_class_confident),
                "live_spec": live_spec,
                "game_id": game_id,
            }
        return decide_fn(
            game=game,
            my_deck_cards=my_deck_cards,
            my_class=my_class,
            opp_class=opp_class,
            opp_revealed=opp_revealed,
            time_budget_ms=time_budget_ms,
            **extra_kwargs,
        )

    def choose_action(
        self,
        state_resp: dict[str, Any],
        *,
        forbidden_sigs: set[tuple[Any, ...]] | None = None,
        fallback_reason_out: list[str] | None = None,
        game_id: str | None = None,
    ) -> dict[str, Any]:
        """对单个 `GameStateResponse` 执行局面重建、`BrainRouter.decide()` 搜索并输出合法 `SubmitActionRequest`。"""
        legal_actions = state_resp.get("legalActions") or []
        eff_gid = (
            str(game_id).strip()
            if game_id is not None and str(game_id).strip()
            else (
                str(state_resp.get("gameId")).strip()
                if state_resp.get("gameId") is not None and str(state_resp.get("gameId")).strip()
                else None
            )
        )
        game, spec = self.bridge.game_state_to_game(
            state_resp,
            own_deck_cards=self.deck_cards or None,
            own_class=self.own_class,
            strict_cards=False,
        )
        self._last_game = game
        me_spec = spec["me"]
        opp_spec = spec["opp"]
        my_deck = list(self.deck_cards) if self.deck_cards else list(me_spec.get("deck_list") or [])
        my_cls = int(me_spec["class_id"])
        opp_cls = int(opp_spec["class_id"])
        opp_rev_counts = dict(Counter(int(c) for c in (opp_spec.get("revealed") or [])))
        opp_confident = bool(spec.get("opp_class_confident", opp_spec.get("opp_class_confident", True)))

        decision = self._call_router_decide(
            game=game,
            my_deck_cards=my_deck,
            my_class=my_cls,
            opp_class=opp_cls,
            opp_revealed=opp_rev_counts,
            time_budget_ms=self.time_budget_ms,
            opp_class_confident=opp_confident,
            live_spec=spec,
            game_id=eff_gid,
        )
        self._last_decision = decision
        follow_ups = [int(step.action_id) for step in decision.steps_cn[1:]]
        return self.bridge.map_to_submit(
            game=game,
            action_id=int(decision.recommended_action),
            legal_actions=legal_actions,
            state_resp=state_resp,
            follow_up_actions=follow_ups,
            fallback_reason_out=fallback_reason_out,
            forbidden_sigs=forbidden_sigs,
        )

    def _choose_alternative_after_400(
        self,
        state_resp: dict[str, Any],
        *,
        rejected_sigs: set[tuple[Any, ...]],
        metrics: BotMetrics,
        game_id: str | None = None,
    ) -> dict[str, Any] | None:
        """收到 400 后，严禁盲猜 `[0]` 或直接用 `end_turn` 掩盖错误：优先按 Rust q 价值排序挑选非黑名单次优合法动作。"""
        expected_seq = int(state_resp.get("seq") or 0)
        legal_actions = [la for la in (state_resp.get("legalActions") or []) if isinstance(la, dict)]

        # 0. 优先利用本步已算出的 Rust q 估值从高到低筛选非黑名单、非 end_turn 的高价值合法动作
        prev_dec = self._last_decision
        prev_game = self._last_game
        if prev_dec is not None and prev_game is not None and getattr(prev_dec, "action_q", None):
            rejected_root_aid = int(prev_dec.recommended_action)
            ranked_q = sorted(
                (
                    (int(aid), float(qv))
                    for aid, qv in prev_dec.action_q.items()
                    if int(aid) != 0 and int(aid) != rejected_root_aid
                ),
                key=lambda item: (-item[1], item[0]),
            )
            for cand_aid, _qv in ranked_q:
                q_fb: list[str] = []
                try:
                    cand_req = self.bridge.map_to_submit(
                        game=prev_game,
                        action_id=cand_aid,
                        legal_actions=legal_actions,
                        state_resp=state_resp,
                        fallback_reason_out=q_fb,
                        forbidden_sigs=rejected_sigs,
                    )
                except Exception:
                    continue
                if any(r.startswith("unmapped_") for r in q_fb):
                    continue
                cand_sig = legal_action_signature(cand_req)
                if cand_sig not in rejected_sigs and cand_req.get("actionType") != "end_turn":
                    for r in q_fb:
                        metrics.record_fallback(r)
                    metrics.record_fallback("alt_q_ranked_after_400")
                    return cand_req

        # 1. 尝试带着 forbidden_sigs 重新通过大脑 + 桥接映射（过滤掉黑名单动作）
        fb_reasons: list[str] = []
        try:
            t0 = time.perf_counter()
            alt = self.choose_action(
                state_resp,
                forbidden_sigs=rejected_sigs,
                fallback_reason_out=fb_reasons,
                game_id=game_id,
            )
            metrics.decision_ms.append((time.perf_counter() - t0) * 1000.0)
            for reason in fb_reasons:
                metrics.record_fallback(reason)
            alt_sig = legal_action_signature(alt)
            if alt_sig not in rejected_sigs and alt.get("actionType") != "end_turn":
                return alt
        except Exception as exc:
            _LOGGER.warning("400 后重算次优动作异常 (seq=%d): %s", expected_seq, redact_secrets(str(exc)))

        # 2. 若重算结果仍在黑名单或直接退回 end_turn，从服务端 legalActions 挑首个非黑名单且非 end_turn 的安全合法动作
        for la in legal_actions:
            if la.get("actionType") == "end_turn":
                continue
            if legal_action_signature(la) in rejected_sigs:
                continue
            norm = _normalize_legal_choices(la.get("choices"))
            if not norm.valid:
                continue
            try:
                cand = _format_submit_from_legal(expected_seq, la)
                metrics.record_fallback("alt_legal_after_400")
                return cand
            except ValueError:
                continue

        # 3. 仅当确实没有任何其他非 end_turn 合法动作时，才允许回退 end_turn 并显式记录原因
        for la in legal_actions:
            if la.get("actionType") == "end_turn" and legal_action_signature(la) not in rejected_sigs:
                metrics.record_fallback("end_turn_after_400")
                _LOGGER.warning(
                    "seq=%d 所有非结束回合合法动作均被拒或不可映射，无次优动作可用，回退 end_turn",
                    expected_seq,
                )
                return _format_submit_from_legal(expected_seq, la)
        return None

    @staticmethod
    def _find_matching_legal_action(state_resp: dict[str, Any], submit_req: dict[str, Any]) -> dict[str, Any] | None:
        target_sig = legal_action_signature(submit_req)
        for la in state_resp.get("legalActions") or []:
            if isinstance(la, dict) and legal_action_signature(la) == target_sig:
                return la
        return None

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

    def _resolve_agent_id(self, metrics: BotMetrics | None = None) -> str | None:
        if self.agent_id:
            return self.agent_id
        agent_idx = getattr(self.client, "agent_index", None)
        if agent_idx is None or not hasattr(self.client, "list_agents"):
            return None
        target_metrics = metrics if metrics is not None else self._last_metrics
        try:
            agents = self.client.list_agents()
        except ArenaAuthError:
            raise
        except ArenaApiError as exc:
            target_metrics.history_check_skipped += 1
            _LOGGER.warning("查询 list_agents 解析 agentId 失败，跳过旧局检查: %s", exc)
            return None
        for item in agents or []:
            if isinstance(item, dict) and item.get("agentIndex") == agent_idx:
                aid = str(item.get("agentId") or item.get("id") or "").strip()
                if aid:
                    self.agent_id = aid
                    return aid
        target_metrics.history_check_skipped += 1
        _LOGGER.warning("list_agents 未匹配到 agentIndex=%s 的 agentId，跳过旧局检查", agent_idx)
        return None

    def _find_playing_game_via_history(self, metrics: BotMetrics | None = None) -> str | None:
        """通过 `list_agent_games` 检查当前 Agent 是否存在尚未结束的 `playing` 旧局。"""
        if not hasattr(self.client, "list_agent_games"):
            return None
        target_metrics = metrics if metrics is not None else self._last_metrics
        aid = self._resolve_agent_id(metrics=target_metrics)
        if not aid:
            return None
        try:
            resp = self.client.list_agent_games(aid, page=1, page_size=10)
        except ArenaAuthError:
            raise
        except ArenaApiError as exc:
            target_metrics.history_check_skipped += 1
            _LOGGER.warning("查询 agent=%s 活动对局失败，跳过旧局检查: %s", aid, exc)
            return None
        games = resp.get("games") if isinstance(resp, dict) else None
        for g in games or []:
            if isinstance(g, dict) and str(g.get("status") or "").lower() == "playing":
                gid = str(g.get("gameId") or "").strip()
                if gid:
                    _LOGGER.info("发现未结束的 playing 旧局 game_id=%s，优先续打不新开匹配", gid)
                    return gid
        return None

    def _poll_until_matched(
        self,
        initial_resp: dict[str, Any],
        *,
        room_key: str | None = None,
    ) -> str:
        resp = dict(initial_resp or {})
        polls = 0
        while resp.get("status") != "matched" or not resp.get("gameId"):
            polls += 1
            if polls >= self.max_polls:
                raise ArenaApiError("SV AiRENA 匹配等待超时（未在最大轮询次数内匹配到对手）")
            poll_path = resp.get("pollPath")
            try:
                if isinstance(poll_path, str) and poll_path.strip():
                    safe_path = _validate_poll_path(poll_path)
                    if hasattr(self.client, "request_json"):
                        resp = (
                            self.client.request_json(
                                "POST",
                                safe_path,
                                query={"waitSeconds": self.poll_wait_seconds},
                                payload={},
                                require_auth=True,
                                idempotency=Idempotency.SAFE,
                            )
                            or {}
                        )
                    else:
                        resp = self.client.join_game(
                            new_game=False,
                            key=room_key,
                            wait_seconds=self.poll_wait_seconds,
                        )
                else:
                    self._sleep(min(1.0, self.reconnect_backoff_base))
                    resp = self.client.join_game(
                        new_game=False,
                        key=room_key,
                        wait_seconds=self.poll_wait_seconds,
                    )
            except ArenaAuthError:
                raise
            except ArenaNetworkError as exc:
                _LOGGER.warning("匹配轮询遇到瞬态网络中断，退避后改用 newGame=false 续查: %s", exc)
                self._sleep(min(2.0, self.reconnect_backoff_base))
                active_gid = self._find_playing_game_via_history()
                if active_gid:
                    return active_gid
                resp = self.client.join_game(
                    new_game=False,
                    key=room_key,
                    wait_seconds=self.poll_wait_seconds,
                )
        return str(resp["gameId"])

    def _matchmake(self, *, room_key: str | None = None, new_game: bool = True) -> str:
        """先查旧局再开新局：严禁旧局未清先开新匹配，且 `newGame=true` 绝不盲目重试。"""
        # 1. 先查 Agent 历史中是否已有未结束的 playing 旧局
        active_gid = self._find_playing_game_via_history()
        if active_gid:
            return active_gid

        # 2. 先以幂等安全的 new_game=False 探测是否已有进行中对局或等待中的排队
        probe_resp: dict[str, Any] | None = None
        try:
            probe_resp = self.client.join_game(
                new_game=False,
                key=room_key,
                wait_seconds=(min(self.poll_wait_seconds, 2) if new_game else self.poll_wait_seconds),
            )
        except ArenaAuthError:
            raise
        except ArenaHttpError as exc:
            if exc.status_code not in (400, 404):
                raise
            probe_resp = None

        if isinstance(probe_resp, dict):
            if probe_resp.get("status") == "matched" and probe_resp.get("gameId"):
                return str(probe_resp["gameId"])
            if probe_resp.get("pollPath") or probe_resp.get("status") in ("waiting", "queued"):
                return self._poll_until_matched(probe_resp, room_key=room_key)

        if not new_game:
            return self._poll_until_matched(probe_resp or {}, room_key=room_key)

        # 3. 确认无旧局后，仅发一次非幂等 new_game=True；遇 409 或网络不确定时转探测，绝不重复 new_game=True
        try:
            resp = self.client.join_game(
                new_game=True,
                key=room_key,
                wait_seconds=self.poll_wait_seconds,
            )
            return self._poll_until_matched(resp, room_key=room_key)
        except ArenaAuthError:
            raise
        except ArenaApiError as exc:
            if isinstance(exc, ArenaNetworkError) or exc.status_code == 409:
                _LOGGER.warning(
                    "join_game(newGame=true) 遭遇 %s，禁止重复开局，改查活动旧局与 newGame=false",
                    f"HTTP {exc.status_code}" if exc.status_code else type(exc).__name__,
                )
                active_gid = self._find_playing_game_via_history()
                if active_gid:
                    return active_gid
                fallback_resp = self.client.join_game(
                    new_game=False,
                    key=room_key,
                    wait_seconds=self.poll_wait_seconds,
                )
                return self._poll_until_matched(fallback_resp, room_key=room_key)
            raise

    def _poll_state_with_reconnect(
        self,
        game_id: str,
        *,
        after_seq: int | None,
        metrics: BotMetrics,
        last_state: dict[str, Any],
        actions_submitted: int,
        submitted_history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """在单场对局内对 `GET /state` 做断线退避续打（始终使用同一 `game_id`，重连时 `after_seq=None`）。"""
        req_after_seq = after_seq
        outage_start: float | None = None
        attempt = 0

        while True:
            try:
                state = self.client.get_game_state(
                    game_id,
                    after_seq=req_after_seq,
                    wait_seconds=(self.poll_wait_seconds if req_after_seq is not None else None),
                )
                if outage_start is not None:
                    metrics.outage_seconds += max(0.0, time.monotonic() - outage_start)
                return state
            except ArenaAuthError:
                raise
            except ArenaApiError as exc:
                is_transient = isinstance(exc, ArenaNetworkError) or (
                    isinstance(exc, ArenaHttpError) and exc.status_code in _RETRYABLE_POLL_HTTP_CODES
                )
                if not is_transient:
                    raise

                now = time.monotonic()
                if outage_start is None:
                    outage_start = now
                elapsed_outage = now - outage_start
                metrics.reconnects += 1
                req_after_seq = None

                if elapsed_outage >= self.max_outage_s:
                    metrics.outage_seconds += elapsed_outage
                    raise ArenaGameAbandonedError(
                        f"SV AiRENA 对局断线续打超出上限 max_outage_s={self.max_outage_s:.1f}s (game_id={game_id}): {exc}",
                        game_id=game_id,
                        last_state=last_state,
                        actions_submitted=actions_submitted,
                        submitted_history=submitted_history,
                        metrics=metrics,
                    ) from exc

                delay = min(
                    self.reconnect_backoff_cap,
                    self.reconnect_backoff_base * (2.0 ** min(attempt, 6)),
                )
                remaining = max(0.0, self.max_outage_s - elapsed_outage)
                sleep_s = min(delay, remaining)
                _LOGGER.warning(
                    "GET /state 瞬态中断，%.1fs 后按同一 game_id=%s (after_seq=None) 续打 [reconnect #%d]: %s",
                    sleep_s,
                    game_id,
                    metrics.reconnects,
                    exc,
                )
                if sleep_s > 0.0:
                    self._sleep(sleep_s)
                attempt += 1

    def play_one_game(
        self,
        game_id: str | None = None,
        *,
        dry_run: bool = False,
        room_key: str | None = None,
    ) -> ArenaGameResult:
        """完整托管或演练一场 SV AiRENA 实时对局（断线续打、状态对账、400 改选次优、演练零写入）。"""
        # 每次开局清空上一局缓存，防止跨局串台
        self._last_decision = None
        self._last_game = None
        metrics = BotMetrics()
        self._last_metrics = metrics
        unknown_before = len(self.bridge.unknown_cards_seen)

        # R-26：演练模式必须在 _matchmake 之前检查，严禁在无 game_id 时联网匹配
        if dry_run and not game_id:
            raise ValueError("dry_run=True 且未提供 game_id：演练模式禁止自动匹配队列（零写入副作用）")

        gid = str(game_id) if game_id else self._matchmake(room_key=room_key, new_game=True)
        # CD-02：确定本局 gid 后立刻重置 Router 跨局缓存与回合游标，杜绝旧局状态串台
        if hasattr(self.router, "reset_game"):
            self.router.reset_game(gid)
        if not dry_run and self.on_game_matched is not None:
            self.on_game_matched(gid)

        after_seq: int | None = None
        actions_submitted = 0
        history: list[dict[str, Any]] = []
        last_state: dict[str, Any] = {}
        prefetched_state: dict[str, Any] | None = None
        terminated_cleanly = False
        recommended_preview: dict[str, Any] | None = None
        rejected_sigs_by_seq: dict[int, set[tuple[Any, ...]]] = {}

        try:
            for _ in range(self.max_polls):
                if prefetched_state is not None:
                    state = prefetched_state
                    prefetched_state = None
                else:
                    state = self._poll_state_with_reconnect(
                        gid,
                        after_seq=after_seq,
                        metrics=metrics,
                        last_state=last_state,
                        actions_submitted=actions_submitted,
                        submitted_history=history,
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

                rejected_for_seq = rejected_sigs_by_seq.setdefault(seq, set())
                fb_reasons: list[str] = []
                t_dec = time.perf_counter()
                try:
                    submit_req = self.choose_action(
                        state,
                        forbidden_sigs=rejected_for_seq or None,
                        fallback_reason_out=fb_reasons,
                        game_id=gid,
                    )
                    decision_elapsed_ms = (time.perf_counter() - t_dec) * 1000.0
                    metrics.decision_ms.append(decision_elapsed_ms)
                    for reason in fb_reasons:
                        metrics.record_fallback(reason)
                except Exception as exc:
                    decision_elapsed_ms = (time.perf_counter() - t_dec) * 1000.0
                    metrics.decision_ms.append(decision_elapsed_ms)
                    metrics.record_fallback("choose_action_exception")
                    err_note = redact_secrets(f"choose_exc(seq={seq}): {type(exc).__name__}: {exc}")
                    metrics.action_errors.append(err_note)
                    _LOGGER.warning(
                        "choose_action 异常，回退至合法保底动作 (game_id=%s, seq=%d): %s",
                        gid,
                        seq,
                        redact_secrets(str(exc)),
                        exc_info=True,
                    )
                    submit_req = self._fallback_legal_submit(state, rejected_sigs=rejected_for_seq)

                if dry_run:
                    recommended_preview = dict(submit_req)
                    terminated_cleanly = True
                    break

                # 在同一 seq 上执行提交与可恢复异常处理（409 / ArenaAmbiguousSubmit / 400 黑名单改选次优）
                max_same_seq_tries = max(2, min(len(state.get("legalActions") or []) + 1, 6))
                current_req: dict[str, Any] | None = submit_req
                ambiguous_retried = False

                for _try_idx in range(max_same_seq_tries):
                    if current_req is None:
                        break
                    try:
                        submit_resp = self._submit_request_dict(gid, current_req)
                        # R-28：仅在服务端确认 2xx 后才记录到 submitted_history 与 actions_submitted
                        actions_submitted += 1
                        history.append(dict(current_req))
                        if (
                            isinstance(submit_resp, dict)
                            and "battle" in submit_resp
                            and "seq" in submit_resp
                            and int(submit_resp.get("seq") or 0) > seq
                        ):
                            prefetched_state = submit_resp
                            after_seq = None
                        else:
                            after_seq = seq
                        break
                    except ArenaAuthError:
                        raise
                    except (ArenaAmbiguousSubmit, ArenaNetworkError) as exc:
                        # N-05 / R-25 / CD-06：POST 响应未知或底层连接中断 -> 同局 GET 最新状态对账，不直接打断整局
                        metrics.ambiguous_submits += 1
                        _LOGGER.warning(
                            "POST /action 遭遇 %s (game_id=%s, expected_seq=%d)，拉取最新状态对账: %s",
                            type(exc).__name__,
                            gid,
                            seq,
                            exc,
                        )
                        reconciled = self._poll_state_with_reconnect(
                            gid,
                            after_seq=None,
                            metrics=metrics,
                            last_state=last_state,
                            actions_submitted=actions_submitted,
                            submitted_history=history,
                        )
                        rec_status = str(reconciled.get("status") or "")
                        rec_phase = str(reconciled.get("phase") or "")
                        rec_seq = int(reconciled.get("seq") or 0)

                        if rec_status == "finished" or rec_phase == "finished":
                            prefetched_state = reconciled
                            after_seq = None
                            break
                        if rec_seq > seq:
                            # 服务端已推进，不盲目重发，也不把未确认动作自动计为已确认
                            _LOGGER.info(
                                "状态对账确认 seq 已推进 (%d -> %d)，直接基于新状态重新决策",
                                seq,
                                rec_seq,
                            )
                            prefetched_state = reconciled
                            after_seq = None
                            break
                        if (
                            not ambiguous_retried
                            and rec_seq == seq
                            and reconciled.get("isYourTurn")
                            and self._find_matching_legal_action(reconciled, current_req) is not None
                        ):
                            ambiguous_retried = True
                            state = reconciled
                            last_state = reconciled
                            _LOGGER.info(
                                "状态对账确认 seq=%d 未推进且原动作仍合法，安全重送一次",
                                seq,
                            )
                            continue
                        prefetched_state = reconciled
                        after_seq = None
                        break
                    except ArenaApiError as exc:
                        # 耗尽客户端重试的 429 同样留在同局内走对账续打，避免中断整局
                        if exc.status_code == 429:
                            metrics.ambiguous_submits += 1
                            _LOGGER.warning(
                                "POST /action 遭遇 HTTP 429 限流 (game_id=%s, expected_seq=%d)，拉取最新状态对账续打: %s",
                                gid,
                                seq,
                                exc,
                            )
                            prefetched_state = self._poll_state_with_reconnect(
                                gid,
                                after_seq=None,
                                metrics=metrics,
                                last_state=last_state,
                                actions_submitted=actions_submitted,
                                submitted_history=history,
                            )
                            after_seq = None
                            break
                        # N-22：409 Conflict 记录 expected_seq / server_seq / decision_ms 后刷新状态
                        if exc.status_code == 409:
                            metrics.conflicts_409 += 1
                            server_seq = _extract_server_seq(exc)
                            _LOGGER.info(
                                "动作提交遇到 409 seq 冲突 (game_id=%s, expected_seq=%d, server_seq=%s, decision_ms=%.1fms)，刷新状态重试",
                                gid,
                                seq,
                                server_seq if server_seq is not None else "unknown",
                                decision_elapsed_ms,
                            )
                            after_seq = None
                            break
                        # N-06 / R-27：400 时记录脱敏动作与原始 legalAction，加入黑名单改选次优，严禁盲猜 [0]/[0,0]
                        if exc.status_code == 400:
                            metrics.submit_400 += 1
                            if "invalid_choices" in str(exc):
                                metrics.invalid_choices += 1
                            matched_la = self._find_matching_legal_action(state, current_req)
                            err_detail = redact_secrets(
                                f"submit_400(seq={seq}): req={current_req} legalAction={matched_la} err={exc}"
                            )
                            metrics.action_errors.append(err_detail)
                            _LOGGER.warning("动作提交被拒 HTTP 400，加入黑名单并改选次优动作: %s", err_detail)
                            rejected_for_seq.add(legal_action_signature(current_req))
                            alt_req = self._choose_alternative_after_400(
                                state,
                                rejected_sigs=rejected_for_seq,
                                metrics=metrics,
                                game_id=gid,
                            )
                            if alt_req is None:
                                raise
                            current_req = alt_req
                            continue
                        raise
        finally:
            metrics.unknown_cards = max(0, len(self.bridge.unknown_cards_seen) - unknown_before)

        if not terminated_cleanly:
            raise ArenaGameTimeoutError(
                f"SV AiRENA 对局轮询超时：达到 max_polls={self.max_polls} 仍未结束 (game_id={gid})",
                game_id=gid,
                last_state=last_state,
                actions_submitted=actions_submitted,
                submitted_history=history,
                metrics=metrics,
            )

        your_seat = int(last_state.get("yourSeat") or 0)
        battle = last_state.get("battle") or {}
        raw_winner = battle.get("winner")
        winner_seat = int(raw_winner) if raw_winner is not None else None
        if dry_run and last_state.get("status") != "finished":
            outcome = 0.0
            terminal_result = "DRY_RUN"
        elif battle.get("isBothLose"):
            outcome = -1.0
            terminal_result = "LOSS"
        elif winner_seat is None or battle.get("isDraw"):
            outcome = 0.0
            terminal_result = "DRAW"
        elif winner_seat == your_seat:
            outcome = 1.0
            terminal_result = "WIN"
        else:
            outcome = -1.0
            terminal_result = "LOSS"

        final_status = (
            "dry_run"
            if dry_run and last_state.get("status") != "finished"
            else str(last_state.get("status") or "finished")
        )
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
            candidate_model=getattr(self._last_decision, "candidate_model", "") if self._last_decision else "",
            fallback_reason=getattr(self._last_decision, "fallback_reason", "") if self._last_decision else "",
            submitted_history=history,
            terminal_result=terminal_result,
            metrics=metrics,
            recommended_action_preview=recommended_preview,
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
    p.add_argument("--poll-wait-seconds", type=int, default=10, help="长轮询等待秒数（默认 10s）")
    p.add_argument(
        "--unknown-log",
        default=str(DEFAULT_UNKNOWN_LOG_PATH),
        help="未知卡遥测 JSONL 路径（传 'none' 关闭）",
    )
    p.add_argument("--dry-run", action="store_true", help="仅读取指定 game-id 的一帧并打印推荐动作，不实际提交或匹配")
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
    unk_arg = str(args.unknown_log or "").strip()
    unk_path: Path | None = None if unk_arg.lower() in ("", "none", "off", "false") else Path(unk_arg)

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
        poll_wait_seconds=args.poll_wait_seconds,
        unknown_log_path=unk_path,
    )
    try:
        res = bot.play_one_game(game_id=args.game_id, dry_run=args.dry_run, room_key=args.room_key)
    except (ArenaApiError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "error": redact_secrets(str(exc)),
                    "status_code": getattr(exc, "status_code", None),
                },
                ensure_ascii=False,
            )
        )
        return 1

    print(
        json.dumps(
            {
                "game_id": res.game_id,
                "status": res.status,
                "terminal_result": res.terminal_result,
                "your_seat": res.your_seat,
                "winner_seat": res.winner_seat,
                "outcome": res.outcome,
                "turns": res.turns,
                "actions_submitted": res.actions_submitted,
                "routed_model": res.routed_model,
                "metrics": res.metrics.to_dict(),
                "last_submit": (
                    res.recommended_action_preview
                    if res.dry_run
                    else (res.submitted_history[-1] if res.submitted_history else None)
                ),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
