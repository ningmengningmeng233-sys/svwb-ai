"""SV AiRENA 实盘断线续打、传输层幂等重试、多层 choices 桥接与仓内连打入口综合韧性测试。"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from svwb_ai import swb_core
from svwb_ai.arena import (
    ArenaAmbiguousSubmit,
    ArenaApiError,
    ArenaAuthError,
    ArenaHttpError,
    ArenaLiveBot,
    ArenaNetworkError,
    ArenaStateBridge,
    Idempotency,
    SvAiArenaClient,
    game_state_to_live_spec,
    map_swb_action_to_arena_submit,
    run_series,
)
from svwb_ai.arena.live_bot import (
    DEFAULT_UNKNOWN_LOG_PATH,
    ArenaGameAbandonedError,
    ArenaGameTimeoutError,
)
from svwb_ai.arena.replay_dataset import _opening_hands_match_decks
from svwb_ai.arena.series import (
    ArenaSeriesRunner,
    CircuitBreaker,
    atomic_write_json,
    resolve_api_key,
)
from svwb_ai.arena.state_bridge import (
    _format_submit_from_legal,
    _normalize_legal_choices,
    _parse_arena_keywords_ex,
)
from svwb_ai.arena.transport import (
    RequestsTransport,
    TransportConnectError,
    TransportReadError,
    TransportResponse,
    redact_secrets,
)
from svwb_ai.brain.router import BrainDecision, TurnStepAdvice
from svwb_ai.decks.registry import DeckRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"


def _witch_deck() -> list[int]:
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    return list(aces["u_rune_sylva_spell_s11"].cards)


def _simple_playing_state(
    *,
    game_id: str = "g-resilience-1",
    seq: int = 2,
    is_your_turn: bool = True,
    legal_actions: list[dict[str, Any]] | None = None,
    hand: list[dict[str, Any]] | None = None,
    pp: int = 3,
) -> dict[str, Any]:
    default_hand = hand if hand is not None else [
        {
            "card": {"cardId": 10031310, "form": "base"},
            "boosts": 0,
            "costModifier": 0,
            "tempCostDelta": 0,
            "atkMod": 0,
            "defMod": 0,
            "kwMod": 0,
            "fused": False,
            "fusedThisTurn": False,
            "lastWordLost": False,
        },
        {
            "card": {"cardId": 11132120, "form": "base"},
            "boosts": 0,
            "costModifier": 0,
            "tempCostDelta": 0,
            "atkMod": 0,
            "defMod": 0,
            "kwMod": 0,
            "fused": False,
            "fusedThisTurn": False,
            "lastWordLost": False,
        },
    ]
    default_las = legal_actions if legal_actions is not None else [
        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
        {"actionType": "move", "moveKind": "Play", "index": 1, "cardId": 11132120},
        {"actionType": "end_turn"},
    ]
    return {
        "gameId": game_id,
        "status": "playing",
        "phase": "playing",
        "seq": seq,
        "yourSeat": 0,
        "isYourTurn": is_your_turn,
        "battle": {
            "totalTurns": 3,
            "turnLimit": 80,
            "current": 0 if is_your_turn else 1,
            "winner": None,
            "isDraw": False,
            "first": {
                "isSecond": False,
                "life": 20,
                "maxLife": 20,
                "pp": pp,
                "maxPp": pp,
                "turnCount": 2,
                "ep": 2,
                "sep": 2,
                "evolvedThisTurn": False,
                "handCount": len(default_hand),
                "deckCount": 34,
                "hand": default_hand,
                "board": [],
                "crests": [],
            },
            "second": {
                "isSecond": True,
                "life": 20,
                "maxLife": 20,
                "pp": 0,
                "maxPp": 2,
                "turnCount": 1,
                "ep": 2,
                "sep": 2,
                "evolvedThisTurn": False,
                "handCount": 4,
                "deckCount": 35,
                "board": [],
                "crests": [],
                "publicHand": [],
            },
        },
        "legalActions": default_las,
    }


def _finished_state(*, game_id: str = "g-resilience-1", seq: int = 10, winner: int = 0) -> dict[str, Any]:
    return {
        "gameId": game_id,
        "status": "finished",
        "phase": "finished",
        "seq": seq,
        "yourSeat": 0,
        "isYourTurn": False,
        "battle": {
            "totalTurns": 6,
            "turnLimit": 80,
            "current": 0,
            "winner": winner,
            "isDraw": False,
            "first": {},
            "second": {},
        },
        "legalActions": [],
    }


class _FixedActionRouter:
    def __init__(self, action_id: int = 1, follow_ups: list[int] | None = None, model_name: str = "stub_model") -> None:
        self.action_id = action_id
        self.follow_ups = list(follow_ups or [])
        self.model_name = model_name
        self.calls = 0

    def decide(self, game, my_deck_cards, my_class, opp_class, opp_revealed=None, time_budget_ms=1100):
        self.calls += 1
        acts = game.legal_actions()
        chosen = self.action_id if self.action_id in acts else acts[0]
        steps = [TurnStepAdvice(action_id=chosen, text_cn="主动作", q_value=0.3)]
        for fu in self.follow_ups:
            steps.append(TurnStepAdvice(action_id=fu, text_cn="子选择", q_value=0.3))
        return BrainDecision(
            recommended_action=chosen,
            win_prob=0.65,
            is_lethal=False,
            steps_cn=steps,
            routed_model=self.model_name,
            opp_top_archetypes=[],
            opp_warnings_cn=[],
            elapsed_ms=2.0,
        )


class _CountingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls):
        self.accept_count = 0
        self.state_lock = threading.Lock()
        self.route_counts: dict[str, int] = {}
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        with self.state_lock:
            self.accept_count += 1
        return sock, addr

    def handle_error(self, request, client_address):
        return None


def _start_fault_server(handler_cls) -> tuple[_CountingHTTPServer, str, threading.Thread]:
    srv = _CountingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", t


# ── 1. 传输层连接复用 + IncompleteRead + 5xx + 读超时 + 429 Retry-After + 幂等隔离 ──


def test_http_transport_pool_reuse_and_fault_injection():
    class _FaultHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return None

        def _bump(self, key: str) -> int:
            with self.server.state_lock:  # type: ignore[attr-defined]
                cnt = self.server.route_counts.get(key, 0) + 1  # type: ignore[attr-defined]
                self.server.route_counts[key] = cnt  # type: ignore[attr-defined]
                return cnt

        def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            n = self._bump(f"GET {path}")
            if path == "/api/leaderboard":
                self._send_json(200, {"season": 11, "items": [], "n": n})
                return
            if path == "/api/flaky-503":
                if n <= 2:
                    self._send_json(503, {"error": "unavailable"})
                else:
                    self._send_json(200, {"ok": True, "attempts": n})
                return
            if path == "/api/flaky-429":
                if n == 1:
                    self._send_json(429, {"error": "rate_limit"}, extra_headers={"Retry-After": "0.15"})
                else:
                    self._send_json(200, {"ok": True, "attempts": n})
                return
            if path == "/api/flaky-incomplete":
                if n == 1:
                    # 声明 Content-Length: 120 但只发 20 字节后直接掐断连接，模拟代理半截响应
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "120")
                    self.end_headers()
                    self.wfile.write(b'{"truncated_payload":')
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self._send_json(200, {"ok": True, "attempts": n})
                return
            if path == "/api/flaky-timeout":
                if n == 1:
                    time.sleep(0.55)
                    try:
                        self._send_json(200, {"late": True})
                    except OSError:
                        pass
                    return
                self._send_json(200, {"ok": True, "attempts": n})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length) if length > 0 else b""
            path = self.path.split("?", 1)[0]
            n = self._bump(f"POST {path}")
            if path == "/api/games/g-drop/action":
                # 服务端收到了 POST /action，但在回包前断流 -> 客户端必须抛 ArenaAmbiguousSubmit 且不盲重发
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "90")
                self.end_headers()
                self.wfile.write(b'{"half":')
                self.wfile.flush()
                self.close_connection = True
                return
            if path == "/api/join-game":
                self.close_connection = True
                self.connection.close()
                return
            self._send_json(200, {"ok": True, "n": n})

    srv, base_url, _ = _start_fault_server(_FaultHandler)
    transport = RequestsTransport(pool_connections=1, pool_maxsize=4, verify_tls=False, trust_env=False)
    client = SvAiArenaClient(
        base_url=base_url,
        api_key="sva_test_secret_token_never_leak",
        timeout=0.3,
        connect_timeout=2.0,
        min_interval_sec=0.0,
        transport=transport,
        safe_retry_deadline=5.0,
        max_safe_attempts=5,
    )
    try:
        # 1) 连接复用：连续 12 次 GET，服务端 TCP accept <= 2
        for _ in range(12):
            res = client.get_leaderboard(page=1, page_size=1)
            assert res["season"] == 11
        assert srv.accept_count <= 2, f"期望长连接池复用 accept<=2，实际={srv.accept_count}"

        # 2) 503 重试 2 次后成功
        r503 = client.request_json("GET", "/api/flaky-503", idempotency=Idempotency.SAFE)
        assert r503["ok"] is True and r503["attempts"] == 3

        # 3) 429 + Retry-After 退避后成功
        t0 = time.monotonic()
        r429 = client.request_json("GET", "/api/flaky-429", idempotency=Idempotency.SAFE)
        elapsed_429 = time.monotonic() - t0
        assert r429["ok"] is True and r429["attempts"] == 2
        assert elapsed_429 >= 0.12

        # 4) 半截响应体 IncompleteRead -> GET 重试成功
        r_inc = client.request_json("GET", "/api/flaky-incomplete", idempotency=Idempotency.SAFE)
        assert r_inc["ok"] is True and r_inc["attempts"] == 2

        # 5) 读超时 -> GET 重试成功
        r_to = client.request_json("GET", "/api/flaky-timeout", idempotency=Idempotency.SAFE, read_timeout=0.25)
        assert r_to["ok"] is True and r_to["attempts"] == 2

        # 6) SEQ_GUARDED (POST /action) 半截响应 -> 抛 ArenaAmbiguousSubmit 且服务端只收到 1 次（绝不盲重试）
        with pytest.raises(ArenaAmbiguousSubmit) as amb_info:
            client.submit_action("g-drop", expected_seq=5, action_type="end_turn")
        assert "sva_test_secret_token_never_leak" not in str(amb_info.value)
        assert srv.route_counts.get("POST /api/games/g-drop/action") == 1

        # 7) UNSAFE (join_game newGame=true) 断流 -> 抛 ArenaNetworkError 且服务端只收到 1 次（绝不盲重试）
        with pytest.raises(ArenaNetworkError) as unsafe_info:
            client.join_game(new_game=True)
        assert "sva_test_secret_token_never_leak" not in str(unsafe_info.value)
        assert srv.route_counts.get("POST /api/join-game") == 1
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()


def test_fake_transport_ssl_eof_incomplete_read_json_error_and_secret_redaction():
    """验证 SSL EOF、IncompleteRead、截断 JSON、401 鉴权失败均被统一包装且密钥脱敏。"""
    secret = "sva_live_top_secret_987654321"
    assert secret not in redact_secrets(f"X-Api-Key: {secret} failed url=https://x?k={secret}")

    class _FakeTransport:
        def __init__(self, script: list[Any]) -> None:
            self.script = list(script)
            self.calls: list[tuple[str, str]] = []

        def send(self, method, url, *, headers, body, connect_timeout, read_timeout):
            self.calls.append((method, url))
            nxt = self.script.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        def close(self) -> None:
            return None

    # SAFE: 依次遇到 SSLEOFError(TransportReadError) -> IncompleteRead -> 截断 JSON -> 200 成功
    ft = _FakeTransport([
        TransportReadError(f"TLS EOF with X-Api-Key: {secret}"),
        TransportConnectError("connect timed out"),
        TransportResponse(status_code=200, body=b'{"bad_json":'),
        TransportResponse(status_code=200, body=b'{"season": 11, "items": []}'),
    ])
    client = SvAiArenaClient(
        api_key=secret,
        min_interval_sec=0.0,
        transport=ft,
        safe_retry_deadline=10.0,
        max_safe_attempts=5,
    )
    client._backoff_delay = lambda attempt, **kw: 0.0  # type: ignore[method-assign]
    res = client.get_leaderboard(page=1, page_size=1)
    assert res["season"] == 11
    assert len(ft.calls) == 4

    # 401 -> ArenaAuthError 且绝不重试、绝不泄露密钥
    ft_auth = _FakeTransport([
        TransportResponse(status_code=401, body=f'{{"error":"unauthorized","key":"{secret}"}}'.encode("utf-8")),
    ])
    auth_client = SvAiArenaClient(api_key=secret, min_interval_sec=0.0, transport=ft_auth)
    with pytest.raises(ArenaAuthError) as auth_exc:
        auth_client.get_leaderboard()
    assert auth_exc.value.status_code == 401
    assert secret not in str(auth_exc.value)
    assert secret not in auth_exc.value.body
    assert len(ft_auth.calls) == 1

    # UrllibTransport 直接遇到裸 http.client.IncompleteRead 与 ssl.SSLEOFError 绝不裸异常逃逸
    seq_errors: list[BaseException] = [
        http.client.IncompleteRead(b"partial", 100),
        ssl.SSLEOFError(8, f"EOF occurred in violation of protocol {secret}"),
    ]

    def _boom_urlopen(req, timeout=10.0):
        raise seq_errors.pop(0)

    urllib_client = SvAiArenaClient(
        api_key=secret,
        min_interval_sec=0.0,
        urlopen_fn=_boom_urlopen,
        max_safe_attempts=2,
        safe_retry_deadline=5.0,
    )
    urllib_client._backoff_delay = lambda attempt, **kw: 0.0  # type: ignore[method-assign]
    with pytest.raises(ArenaNetworkError) as net_exc:
        urllib_client.get_leaderboard()
    assert secret not in str(net_exc.value)


# ── 2. POST /action 已生效但丢确认对账 + 409 seq 诊断 ──────────────────


def test_ambiguous_submit_reconciles_without_duplicate_and_409_logs_seq(caplog):
    witch_deck = _witch_deck()

    class _ReconcileClient:
        def __init__(self) -> None:
            self.server_seq = 2
            self.applied_actions: list[dict[str, Any]] = []
            self.submit_calls = 0
            self.state_after_seqs: list[int | None] = []
            self._did_409 = False

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.state_after_seqs.append(after_seq)
            if self.server_seq == 2:
                return _simple_playing_state(game_id=game_id, seq=2)
            if self.server_seq == 3:
                return _simple_playing_state(game_id=game_id, seq=3)
            return _finished_state(game_id=game_id, seq=4, winner=0)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submit_calls += 1
            if expected_seq == 2:
                # 服务端已实际应用并推进到 seq=3，但回响应前网络断流
                self.applied_actions.append({"expectedSeq": expected_seq, "actionType": action_type, **kwargs})
                self.server_seq = 3
                raise ArenaAmbiguousSubmit("响应断流，结果未知")
            if expected_seq == 3 and not self._did_409:
                self._did_409 = True
                raise ArenaHttpError(
                    "conflict",
                    status_code=409,
                    body=json.dumps({"error": "seq_conflict", "serverSeq": 4}),
                )
            self.applied_actions.append({"expectedSeq": expected_seq, "actionType": action_type, **kwargs})
            self.server_seq = 4
            return {"ok": True}

    cli = _ReconcileClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        sleep_fn=lambda _: None,
    )
    with caplog.at_level(logging.INFO):
        res = bot.play_one_game(game_id="g-reconcile")

    assert res.status == "finished"
    assert res.terminal_result == "WIN"
    # seq=2 仅生效 1 次（对账发现 seq 已推进至 3，绝不重复提交 seq=2）
    seq2_applied = [a for a in cli.applied_actions if a["expectedSeq"] == 2]
    assert len(seq2_applied) == 1
    # 未确认的 seq=2 不自动计入已确认历史；确认 2xx 的 seq=3 计入
    assert res.actions_submitted == 1
    assert len(res.submitted_history) == 1
    assert res.submitted_history[0]["expectedSeq"] == 3
    assert res.metrics.ambiguous_submits == 1
    assert res.metrics.conflicts_409 == 1
    # 验证对账拉取使用了 after_seq=None，且 409 日志含 expected_seq / server_seq / decision_ms
    assert cli.state_after_seqs.count(None) >= 2
    assert any(
        "expected_seq=3" in rec.message and "server_seq=4" in rec.message and "decision_ms=" in rec.message
        for rec in caplog.records
    )


def test_ambiguous_submit_same_seq_retries_once_and_join_409_recovers():
    witch_deck = _witch_deck()

    class _SameSeqRetryClient:
        def __init__(self) -> None:
            self.join_calls: list[bool | None] = []
            self.submit_attempts = 0
            self.done = False

        def join_game(self, *, new_game=None, key=None, wait_seconds=None):
            self.join_calls.append(new_game)
            if len(self.join_calls) == 1:
                # 首次 new_game=False 探测无旧局
                return {"status": "idle"}
            if new_game is True:
                # new_game=True 遇 409 冲突 -> 绝不重复发 new_game=True，改走 new_game=False 接回
                raise ArenaHttpError("active game exists", status_code=409)
            return {"status": "matched", "gameId": "g-recovered-409"}

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            if not self.done:
                return _simple_playing_state(game_id=game_id, seq=2)
            return _finished_state(game_id=game_id, seq=3, winner=0)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submit_attempts += 1
            if self.submit_attempts == 1:
                # 未生效但响应丢失 -> seq 仍为 2，对账后安全重送一次
                raise ArenaAmbiguousSubmit("timeout after send")
            self.done = True
            return {"ok": True}

    cli = _SameSeqRetryClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        sleep_fn=lambda _: None,
    )
    res = bot.play_one_game()
    assert res.game_id == "g-recovered-409"
    assert res.terminal_result == "WIN"
    # new_game=True 最多只发过 1 次
    assert cli.join_calls.count(True) == 1
    assert cli.submit_attempts == 2
    assert res.actions_submitted == 1
    assert len(res.submitted_history) == 1


# ── 3. 同局断流续打零 join_game + 开新局前先续旧局 + 进程重启断点接管 ──


def test_midgame_outage_reconnect_same_game_zero_join_game():
    witch_deck = _witch_deck()

    class _OutageClient:
        def __init__(self) -> None:
            self.join_calls = 0
            self.state_calls = 0
            self.after_seqs: list[int | None] = []
            self.submitted: list[dict[str, Any]] = []

        def join_game(self, **kwargs):
            self.join_calls += 1
            raise AssertionError("同局断线续打严禁调用 join_game")

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.state_calls += 1
            self.after_seqs.append(after_seq)
            if self.state_calls == 1:
                return _simple_playing_state(game_id=game_id, seq=1)
            # 第 2、3、4 次拉状态连续断流，第 5 次恢复并返回终局
            if self.state_calls in (2, 3, 4):
                raise ArenaNetworkError(f"simulated outage #{self.state_calls}")
            return _finished_state(game_id=game_id, seq=2, winner=0)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submitted.append({"game_id": game_id, "expectedSeq": expected_seq, "actionType": action_type})
            return {"ok": True}

    cli = _OutageClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        max_outage_s=60.0,
        reconnect_backoff_base=0.01,
        reconnect_backoff_cap=0.02,
        sleep_fn=lambda _: None,
    )
    res = bot.play_one_game(game_id="g-same-id")
    assert res.game_id == "g-same-id"
    assert res.terminal_result == "WIN"
    assert cli.join_calls == 0
    assert res.metrics.reconnects == 3
    # 断线重连后强制 after_seq=None
    assert cli.after_seqs[-1] is None


def test_matchmake_resumes_existing_playing_game_before_new_game():
    witch_deck = _witch_deck()

    class _ActiveGameClient:
        agent_index = 1

        def __init__(self) -> None:
            self.join_calls: list[dict[str, Any]] = []
            self.state_game_ids: list[str] = []

        def list_agents(self):
            return [{"agentIndex": 1, "agentId": "ag-self-1"}]

        def list_agent_games(self, agent_id, page=1, page_size=10):
            assert agent_id == "ag-self-1"
            return {"games": [{"gameId": "old-playing-777", "status": "playing"}]}

        def join_game(self, **kwargs):
            self.join_calls.append(dict(kwargs))
            raise AssertionError("已有 playing 旧局时严禁再调 join_game 开新局")

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.state_game_ids.append(game_id)
            return _finished_state(game_id=game_id, seq=5, winner=0)

    cli = _ActiveGameClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        sleep_fn=lambda _: None,
    )
    res = bot.play_one_game()
    assert res.game_id == "old-playing-777"
    assert res.terminal_result == "WIN"
    assert cli.join_calls == []
    assert cli.state_game_ids == ["old-playing-777"]


def test_series_process_restart_resumes_from_checkpoint_file(tmp_path):
    witch_deck = _witch_deck()
    state_file = tmp_path / "resume_state.json"
    out_jsonl = tmp_path / "ledger.jsonl"
    atomic_write_json(
        state_file,
        {"agent_index": 2, "deck_id": "u_rune_sylva_spell_s11", "game_id": "persisted-gid-42"},
    )

    class _RestartClient:
        agent_index = 2

        def __init__(self) -> None:
            self.events: list[tuple[str, Any]] = []

        def join_game(self, **kwargs):
            self.events.append(("join_game", kwargs))
            raise AssertionError("重启读取断点后首个请求必须是 get_game_state，绝不能调 join_game")

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.events.append(("get_game_state", game_id))
            return _finished_state(game_id=game_id, seq=9, winner=0)

    cli = _RestartClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        sleep_fn=lambda _: None,
    )
    summary = run_series(
        client=cli,  # type: ignore[arg-type]
        bot=bot,
        out_jsonl=out_jsonl,
        games=1,
        state_path=state_file,
        agent_index=2,
        deck_id="u_rune_sylva_spell_s11",
        sleep_fn=lambda _: None,
    )
    assert summary.exit_code == 0
    assert summary.wins == 1
    assert summary.settled_games == 1
    assert cli.events[0] == ("get_game_state", "persisted-gid-42")
    assert not state_file.exists()
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["game_id"] == "persisted-gid-42" and rows[0]["result"] == "WIN"


# ── 4. dry_run=True 零写入副作用 ────────────────────────────────────────


def test_dry_run_zero_network_without_game_id_and_readonly_with_game_id():
    witch_deck = _witch_deck()

    class _ReadOnlyAssertClient:
        def __init__(self) -> None:
            self.get_calls = 0
            self.post_calls = 0

        def join_game(self, **kwargs):
            self.post_calls += 1
            raise AssertionError("dry_run 严禁调用 join_game")

        def submit_action(self, *args, **kwargs):
            self.post_calls += 1
            raise AssertionError("dry_run 严禁调用 submit_action")

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.get_calls += 1
            return _simple_playing_state(game_id=game_id, seq=7)

    cli = _ReadOnlyAssertClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
    )

    # 1) 无 game_id 时零联网直接抛明确 ValueError
    with pytest.raises(ValueError, match="dry_run"):
        bot.play_one_game(game_id=None, dry_run=True)
    assert cli.get_calls == 0
    assert cli.post_calls == 0

    # 2) 有 game_id 时只读 GET /state + 本地决策，零 POST
    res = bot.play_one_game(game_id="g-dry-1", dry_run=True)
    assert res.dry_run is True
    assert res.status == "dry_run"
    assert res.actions_submitted == 0
    assert res.submitted_history == []
    assert res.recommended_action_preview is not None
    assert res.recommended_action_preview["actionType"] == "move"
    assert cli.get_calls == 1
    assert cli.post_calls == 0


# ── 5. 多层 choices（卡 11002110）+ 400 黑名单改选次优 + 历史口径 ────────


def test_multilevel_choices_card_11002110_and_invalid_structure_rejection():
    swb_core.load_bundle(str(BUNDLE_PATH))

    # 1) 单层 list[int]、多层 list[list[int]]、字典层级 list[dict]、选项字典列表均准确规范化
    assert _normalize_legal_choices([0, 2]).levels == ((0, 2),)
    assert _normalize_legal_choices([[0, 1], [0, 1, 2]]).levels == ((0, 1), (0, 1, 2))
    assert _normalize_legal_choices([{"choices": [0, 1]}, {"options": [1, 2]}]).levels == ((0, 1), (1, 2))
    assert _normalize_legal_choices([{"index": 2}, {"index": 4}]).levels == ((2, 4),)
    assert _normalize_legal_choices(None).levels == ()

    # 2) 无法识别的字典/嵌套结构绝不静默折成 [0]
    bad_norm = _normalize_legal_choices([{"weird_key": "abc"}])
    assert bad_norm.valid is False
    with pytest.raises(ValueError, match="choices"):
        _format_submit_from_legal(
            19,
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 11002110, "choices": [{"weird": "x"}]},
        )

    # 3) 卡 11002110 两级 choices 提交完整多级整数列表
    la_nested = {
        "actionType": "move",
        "moveKind": "Play",
        "index": 0,
        "cardId": 11002110,
        "choices": [[0, 1], [1, 2]],
    }
    req_default = _format_submit_from_legal(19, la_nested)
    assert req_default["choices"] == [0, 1]
    req_exact = _format_submit_from_legal(19, la_nested, override_choices=[1, 2])
    assert req_exact["choices"] == [1, 2]

    la_dict_levels = {
        "actionType": "move",
        "moveKind": "Play",
        "index": 0,
        "cardId": 11002110,
        "choices": [
            {"prompt": "step1", "choices": [{"index": 0}, {"index": 1}]},
            {"prompt": "step2", "choices": [{"index": 2}, {"index": 3}]},
        ],
    }
    req_dict = _format_submit_from_legal(26, la_dict_levels, override_choices=[1, 3])
    assert req_dict["choices"] == [1, 3]


def test_400_invalid_choices_blacklists_and_picks_suboptimal_without_blind_zero_or_end_turn():
    witch_deck = _witch_deck()

    class _RejectFirstActionClient:
        def __init__(self) -> None:
            self.attempts: list[dict[str, Any]] = []
            self.done = False

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            if not self.done:
                return _simple_playing_state(
                    game_id=game_id,
                    seq=19,
                    legal_actions=[
                        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
                        {"actionType": "move", "moveKind": "Play", "index": 1, "cardId": 11132120},
                        {"actionType": "end_turn"},
                    ],
                )
            return _finished_state(game_id=game_id, seq=20, winner=0)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            rec = {"expectedSeq": expected_seq, "actionType": action_type, **kwargs}
            self.attempts.append(rec)
            # 拒绝第 0 张卡（模拟 invalid_choices 400）
            if kwargs.get("index") == 0:
                raise ArenaHttpError(
                    "invalid_choices: choices 不足",
                    status_code=400,
                    body='{"error":"invalid_choices"}',
                )
            self.done = True
            return {"ok": True}

    cli = _RejectFirstActionClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
        sleep_fn=lambda _: None,
    )
    res = bot.play_one_game(game_id="g-400-alt")
    assert res.terminal_result == "WIN"
    # 严禁盲试 choices=[0] 或 [0,0]，且直接改选 index=1 的次优动作，而非 end_turn！
    assert len(cli.attempts) == 2
    assert cli.attempts[0]["index"] == 0 and cli.attempts[0].get("choices") is None
    assert cli.attempts[1]["index"] == 1 and cli.attempts[1]["actionType"] == "move"
    assert all(a.get("choices") not in ([0], [0, 0]) for a in cli.attempts)
    # submitted_history 仅记录服务端 2xx 确认的动作（index=1），绝不含 400 失败尝试
    assert res.actions_submitted == 1
    assert len(res.submitted_history) == 1
    assert res.submitted_history[0]["index"] == 1
    assert res.metrics.invalid_choices == 1
    assert res.metrics.submit_400 == 1
    assert res.metrics.fallback_by_reason.get("end_turn_after_400", 0) == 0


def test_last_decision_cleared_between_games():
    witch_deck = _witch_deck()

    class _TwoGameClient:
        def __init__(self) -> None:
            self.call = 0

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            if game_id == "g1":
                self.call += 1
                if self.call == 1:
                    return _simple_playing_state(game_id="g1", seq=1)
                return _finished_state(game_id="g1", seq=2, winner=0)
            # 第二局直接是终局（未调用 router.decide）
            return _finished_state(game_id="g2", seq=1, winner=1)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            return {"ok": True}

    cli = _TwoGameClient()
    bot = ArenaLiveBot(
        client=cli,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1, model_name="model_g1"),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
    )
    r1 = bot.play_one_game(game_id="g1")
    assert r1.routed_model == "model_g1"
    r2 = bot.play_one_game(game_id="g2")
    assert r2.routed_model == ""
    assert bot.last_decision is None


def test_special_mode_mapping_distinguishes_move_kind_and_records_fallback():
    swb_core.load_bundle(str(BUNDLE_PATH))
    witch_deck = _witch_deck()
    state = _simple_playing_state(game_id="g-sp", seq=5, pp=5)
    spec = game_state_to_live_spec(state, own_deck_cards=witch_deck, own_class=3, opp_class=5)
    game = swb_core.live_build(json.dumps(spec))

    # 模拟动作 79 (MODE_PLAY_OFFSET + 0*3 + 0) 且 legalActions 同时含普通 Play 与 PlayAsAmulet
    # 当只有一种特殊 moveKind（PlayAsAmulet）时，绝不错误落入普通 Play
    legal_actions = [
        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
        {"actionType": "move", "moveKind": "PlayAsAmulet", "index": 0, "cardId": 10031310},
        {"actionType": "end_turn"},
    ]
    reasons: list[str] = []
    req = map_swb_action_to_arena_submit(
        game,
        79,
        legal_actions,
        state,
        fallback_reason_out=reasons,
    )
    assert req["moveKind"] == "PlayAsAmulet"
    assert reasons == []

    # 若没有任何特殊模式项仅剩普通 Play，则回退至 Play 并显式记录原因
    reasons_fb: list[str] = []
    req_fb = map_swb_action_to_arena_submit(
        game,
        79,
        [
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
            {"actionType": "end_turn"},
        ],
        state,
        fallback_reason_out=reasons_fb,
    )
    assert req_fb["moveKind"] == "Play"
    assert "special_mode_fallback_to_play" in reasons_fb


# ── 6. series.py 账本 ABANDONED/TIMEOUT + 连续失败熔断 + 401 即停 ────────


def test_series_ledger_abandoned_timeout_circuit_breaker_and_auth_stop(tmp_path):
    # 1) API Key 读取与不泄露
    key_file = tmp_path / "k.txt"
    key_file.write_text("sva_file_secret_001\n", encoding="utf-8")
    assert resolve_api_key(api_key_file=key_file, env={}) == "sva_file_secret_001"
    assert resolve_api_key(api_key_file=key_file, env={"SV_ARENA_API_KEY": "sva_env_secret_002"}) == "sva_env_secret_002"
    with pytest.raises(ValueError, match="SV_ARENA_API_KEY"):
        resolve_api_key(env={})

    class _ScriptedBot:
        def __init__(self, outcomes: list[Any]) -> None:
            self.outcomes = list(outcomes)
            self.on_game_matched = None
            self.last_decision = None
            self.last_metrics = None
            self.calls = 0

        def play_one_game(self, game_id=None, *, dry_run=False, room_key=None):
            self.calls += 1
            nxt = self.outcomes.pop(0)
            if self.on_game_matched is not None:
                self.on_game_matched(f"g-{self.calls}")
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    class _DummyClient:
        agent_index = 1

        def get_leaderboard(self, page=1, page_size=1):
            return {"season": 11, "items": []}

    # 2) 连续 ABANDONED + TIMEOUT 触发熔断停止，并全部写入 JSONL 账本
    out_cb = tmp_path / "cb_ledger.jsonl"
    bot_cb = _ScriptedBot([
        ArenaGameAbandonedError("outage exceeded", game_id="g-1"),
        ArenaGameTimeoutError("轮询超时", game_id="g-2"),
        ArenaGameAbandonedError("should not run", game_id="g-3"),
    ])
    health_calls = [0]

    def _unhealthy() -> bool:
        health_calls[0] += 1
        return False

    summary_cb = ArenaSeriesRunner(
        client=_DummyClient(),  # type: ignore[arg-type]
        bot=bot_cb,  # type: ignore[arg-type]
        out_jsonl=out_cb,
        state_path=tmp_path / "cb_state.json",
        agent_index=1,
        deck_id="u_rune_sylva_spell_s11",
        breaker=CircuitBreaker(failure_threshold=2, max_consecutive_failures=2, backoff_schedule=(0.0,)),
        sleep_fn=lambda _: None,
        health_check_fn=_unhealthy,
    ).run(games=5)

    assert summary_cb.circuit_open is True
    assert summary_cb.exit_code == 3
    assert summary_cb.total_games == 2
    assert summary_cb.settled_games == 0
    assert summary_cb.abandoned == 1
    assert summary_cb.timeouts == 1
    assert summary_cb.unresolved_games == 2
    assert bot_cb.calls == 2
    assert health_calls[0] == 1
    cb_rows = [json.loads(line) for line in out_cb.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["result"] for r in cb_rows] == ["ABANDONED", "TIMEOUT"]

    # 3) 401 ArenaAuthError 立刻停止排队，不消耗后续局数
    out_auth = tmp_path / "auth_ledger.jsonl"
    bot_auth = _ScriptedBot([
        ArenaAuthError("HTTP 401 unauthorized", status_code=401),
        ArenaGameAbandonedError("must never run", game_id="g-2"),
    ])
    summary_auth = run_series(
        client=_DummyClient(),  # type: ignore[arg-type]
        bot=bot_auth,  # type: ignore[arg-type]
        out_jsonl=out_auth,
        games=5,
        state_path=tmp_path / "auth_state.json",
        sleep_fn=lambda _: None,
    )
    assert summary_auth.auth_failed is True
    assert summary_auth.exit_code == 2
    assert bot_auth.calls == 1


# ── 7. 未知卡默认开启 + 全区域上报 + 无写权限照常出牌 ──────────────────


def test_unknown_cards_default_log_all_zones_and_permission_error_tolerance(tmp_path, monkeypatch):
    witch_deck = _witch_deck()

    # 1) ArenaLiveBot 默认 unknown_log_path 开启，传 None 关闭
    class _NoopClient:
        pass

    bot_default = ArenaLiveBot(
        client=_NoopClient(),  # type: ignore[arg-type]
        router=_FixedActionRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
    )
    assert bot_default.unknown_log_path == DEFAULT_UNKNOWN_LOG_PATH
    assert bot_default.poll_wait_seconds == 10

    bot_off = ArenaLiveBot(
        client=_NoopClient(),  # type: ignore[arg-type]
        router=_FixedActionRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
    )
    assert bot_off.unknown_log_path is None

    # 2) 全区域未知卡上报 + 磁盘写权限失败不影响出牌
    blocked_log = tmp_path / "readonly_dir" / "unknown.jsonl"
    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH, unknown_log_path=blocked_log)

    orig_open = Path.open

    def _deny_unknown_open(self: Path, *args, **kwargs):
        if self == blocked_log:
            raise PermissionError("simulated read-only filesystem")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _deny_unknown_open)

    state_all_zones = _simple_playing_state(
        game_id="g-unk-zones",
        seq=8,
        hand=[{"card": {"cardId": 99880001}, "type": "follower", "cost": 2}],
        legal_actions=[{"actionType": "end_turn"}],
    )
    state_all_zones["battle"]["first"]["destroyedFollowers"] = [{"cardId": 99880002}]
    state_all_zones["battle"]["first"]["publicSpent"] = [{"cardId": 99880003}]
    state_all_zones["battle"]["first"]["crests"] = [{"name": "未知の紋章テスト", "sourceCardId": 99880004}]
    state_all_zones["battle"]["second"]["publicHand"] = [{"cardId": 99880005}]
    state_all_zones["battle"]["second"]["destroyedFollowers"] = [{"cardId": 99880006}]
    state_all_zones["battle"]["second"]["publicSpent"] = [{"cardId": 99880007}]
    state_all_zones["battle"]["second"]["crests"] = [{"name": "敵の未知紋章", "sourceCardId": 99880008}]

    bot_ro = ArenaLiveBot(
        client=_NoopClient(),  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=0),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        bridge=bridge,
    )
    # 即使写盘抛 PermissionError，choose_action 仍照常输出合法动作
    submit_req = bot_ro.choose_action(state_all_zones)
    assert submit_req == {"expectedSeq": 8, "actionType": "end_turn"}
    expected_ids = {99880001, 99880002, 99880003, 99880004, 99880005, 99880006, 99880007, 99880008}
    assert expected_ids.issubset(bridge.unknown_cards_seen.keys())


# ── 8. P1 桥接核验：_opening_hands_match_decks / 攻击次数 2048 / opp_class_confident ──


def test_opening_hands_match_decks_exact_alt_art_vs_unknown_fallback():
    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH)
    witch_deck = _witch_deck()
    assert 10031310 in witch_deck
    alt_art_id = 70031310  # 异画前缀 70xxxxxx -> 精确映射回 10031310 (is_exact=True)
    unknown_id = 99998888  # 不存在 -> 降级兜底 (is_exact=False)

    frame_alt = {
        "firstHand": [{"cardId": alt_art_id}],
        "secondHand": [{"cardId": witch_deck[0]}],
    }
    assert _opening_hands_match_decks(frame_alt, witch_deck, witch_deck, 3, 3, bridge) is True

    # 未知卡即使其降级兜底 ID 恰好在牌表里，也必须因为 is_exact=False 而严格拒绝！
    fb_id, is_exact = bridge._meta.normalizer.to_base_id(unknown_id, fallback_class_id=3)
    assert is_exact is False
    deck_with_fb = [fb_id] + witch_deck[1:]
    frame_unknown = {
        "firstHand": [{"cardId": unknown_id}],
        "secondHand": [{"cardId": witch_deck[0]}],
    }
    assert _opening_hands_match_decks(frame_unknown, deck_with_fb, witch_deck, 3, 3, bridge) is False


def test_attack_count_keywords_int_2048_equals_str_2048():
    res_int = _parse_arena_keywords_ex(2048)
    res_str = _parse_arena_keywords_ex("2048")
    res_jp = _parse_arena_keywords_ex("2回攻撃")
    assert res_int == res_str == res_jp
    assert res_int[3] == 2

    # 混合字符串位掩码与词条同样一致
    assert _parse_arena_keywords_ex(1 | 2048) == _parse_arena_keywords_ex("守護 2048")
    assert _parse_arena_keywords_ex(1 | 2048) == (["守护"], False, False, 2)


def test_opp_class_confident_flag_when_evidence_missing_vs_present():
    witch_deck = _witch_deck()
    # 1) 对手无任何已公开职业卡证据 -> opp_class_confident == False
    state_no_evidence = _simple_playing_state(game_id="g-opp-unk", seq=1)
    spec_unk = game_state_to_live_spec(state_no_evidence, own_deck_cards=witch_deck, own_class=3)
    assert spec_unk["opp_class_confident"] is False
    assert spec_unk["opp"]["opp_class_confident"] is False

    # 2) 对手公开场上出现明确的梦魇职业卡 11054120 -> opp_class_confident == True 且 class_id == 5
    state_with_evidence = _simple_playing_state(game_id="g-opp-known", seq=3)
    state_with_evidence["battle"]["second"]["publicSpent"] = [{"cardId": 11054120}]
    spec_known = game_state_to_live_spec(state_with_evidence, own_deck_cards=witch_deck, own_class=3)
    assert spec_known["opp_class_confident"] is True
    assert spec_known["opp"]["opp_class_confident"] is True
    assert spec_known["opp"]["class_id"] == 5


# ── 8. C↔D 跨模型复审回归：CD-01/02/06/08/09/10/11/15/16/17/18 ─────────


def test_live_bot_with_real_router_propagates_uncertain_class_and_resets_game(tmp_path):
    """CD-01 & CD-02：ArenaLiveBot + 真实 BrainRouter 开局立刻 reset_game(gid) 并透传 opp_class_confident=False 与 live_spec。"""
    from svwb_ai.brain.router import BrainRouter

    witch_deck = _witch_deck()
    router = BrainRouter(models_dir=tmp_path / "no_models", threads=1)
    belief_kinds_bound: list[str] = []
    orig_bind = router._bind_teacher_belief

    def _spy_bind(teacher, *, uncertain_opp_class=False):
        belief_kinds_bound.append("uncertain_pool" if uncertain_opp_class else "arch")
        return orig_bind(teacher, uncertain_opp_class=uncertain_opp_class)

    router._bind_teacher_belief = _spy_bind  # type: ignore[method-assign]
    # 预先放入一条伪造旧局缓存，验证开新局立刻 reset_game(gid) 清空
    router.reset_game("stale-old-game")
    router._plan_cache[("stale-old-game", "pure_search", "pure_search", (2, 16, False, False), b"old")] = (1.0, True, [])

    state_t1 = _simple_playing_state(
        game_id="g-cd01-real",
        seq=1,
        legal_actions=[
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": witch_deck[0]},
            {"actionType": "end_turn"},
        ],
    )
    state_end = _finished_state(game_id="g-cd01-real", seq=2, winner=0)

    class _Client:
        def __init__(self):
            self.polls = 0
            self.submitted = []

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.polls += 1
            return state_t1 if self.polls == 1 else state_end

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submitted.append((game_id, expected_seq, action_type))
            return {"ok": True}

    bot = ArenaLiveBot(
        client=_Client(),  # type: ignore[arg-type]
        router=router,
        deck_cards=witch_deck,
        own_class=3,
        time_budget_ms=400,
        unknown_log_path=None,
    )
    res = bot.play_one_game(game_id="g-cd01-real")
    assert res.status == "finished"
    assert router._game_id == "g-cd01-real"
    assert all(k[0] == "g-cd01-real" for k in router._plan_cache)
    assert bot.last_decision is not None
    assert any("多职业先验" in w for w in bot.last_decision.opp_warnings_cn)
    assert "uncertain_pool" in belief_kinds_bound
    assert "opp_class_uncertain" in res.fallback_reason


def test_seq_guarded_5xx_ambiguous_429_retry_and_network_error_reconcile():
    """CD-06：SEQ_GUARDED 对 5xx 抛 ArenaAmbiguousSubmit、对 429 按 Retry-After 安全重试；live_bot 遇 ArenaNetworkError 留在同局对账。"""
    # 1) client.submit_action: 502 -> ArenaAmbiguousSubmit
    class _Transport502:
        def send(self, method, url, *, headers, body, connect_timeout, read_timeout):
            return TransportResponse(status_code=502, body=b"bad gateway", headers={}, url=url)

        def close(self):
            pass

    cli502 = SvAiArenaClient(api_key="sva_secret_cd06", transport=_Transport502(), min_interval_sec=0.0)
    with pytest.raises(ArenaAmbiguousSubmit):
        cli502.submit_action("g-502", expected_seq=1, action_type="end_turn")

    # 2) client.submit_action: 429 Retry-After: 0 -> 安全重试并成功
    class _Transport429:
        def __init__(self):
            self.calls = 0

        def send(self, method, url, *, headers, body, connect_timeout, read_timeout):
            self.calls += 1
            if self.calls == 1:
                return TransportResponse(status_code=429, body=b"rate limited", headers={"Retry-After": "0"}, url=url)
            return TransportResponse(status_code=200, body=b'{"ok": true}', headers={}, url=url)

        def close(self):
            pass

    tr429 = _Transport429()
    cli429 = SvAiArenaClient(api_key="sva_secret_cd06", transport=tr429, min_interval_sec=0.0)
    resp429 = cli429.submit_action("g-429", expected_seq=1, action_type="end_turn")
    assert resp429 == {"ok": True}
    assert tr429.calls == 2

    # 3) live_bot: POST /action 抛 ArenaNetworkError -> 不中断整局，走同局 _poll_state_with_reconnect 对账完赛
    witch_deck = _witch_deck()
    state_s1 = _simple_playing_state(
        game_id="g-net-rec",
        seq=1,
        legal_actions=[
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": witch_deck[0]},
            {"actionType": "end_turn"},
        ],
    )
    state_fin = _finished_state(game_id="g-net-rec", seq=2, winner=0)

    class _NetErrClient:
        def __init__(self):
            self.state_calls = 0
            self.submit_calls = 0

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.state_calls += 1
            return state_s1 if self.state_calls == 1 else state_fin

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submit_calls += 1
            raise ArenaNetworkError("connect retries exhausted", url="https://api.sv-ai-arena.dev")

    c_net = _NetErrClient()
    bot = ArenaLiveBot(
        client=c_net,  # type: ignore[arg-type]
        router=_FixedActionRouter(action_id=1),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        sleep_fn=lambda _: None,
        unknown_log_path=None,
    )
    res = bot.play_one_game(game_id="g-net-rec")
    assert res.status == "finished"
    assert res.terminal_result == "WIN"
    assert res.metrics.ambiguous_submits == 1
    assert c_net.submit_calls == 1


def test_series_dry_run_guard_auth_in_breaker_none_seat_no_hard_sleep_and_ledger_order(tmp_path, monkeypatch):
    """CD-08/CD-09/CD-18/C↔D：dry_run 无 game_id 拒跑不写账本；Abandoned/Timeout 容忍 yourSeat=None 且捕获熔断 401；硬上限不白睡；先写账本再清断点。"""
    import svwb_ai.arena.series as series_mod

    class _DummyClient:
        agent_index = 1

    # 1) CD-09: dry_run=True 且无 initial_game_id -> 返回非 0 且不创建账本文件
    out_dry = tmp_path / "dry_ledger.jsonl"

    class _NeverBot:
        on_game_matched = None
        last_decision = None
        last_metrics = None

        def play_one_game(self, *args, **kwargs):
            raise AssertionError("dry_run without initial_game_id must not invoke play_one_game")

    sum_dry = ArenaSeriesRunner(
        client=_DummyClient(),  # type: ignore[arg-type]
        bot=_NeverBot(),  # type: ignore[arg-type]
        out_jsonl=out_dry,
        state_path=tmp_path / "dry_state.json",
    ).run(games=1, initial_game_id=None, dry_run=True)
    assert sum_dry.exit_code != 0
    assert not out_dry.exists()

    # 2) CD-08: Abandoned 携带 yourSeat=None 不抛 TypeError，且熔断达到硬上限不白睡 60s，并安全捕获健康检查 401
    slept: list[float] = []
    out_auth_cb = tmp_path / "auth_cb.jsonl"

    class _AbandonBot:
        def __init__(self):
            self.on_game_matched = None
            self.last_decision = BrainDecision(
                recommended_action=0,
                win_prob=0.5,
                is_lethal=False,
                steps_cn=[],
                routed_model="pure_search",
                opp_top_archetypes=[],
                opp_warnings_cn=[],
                elapsed_ms=1.0,
                candidate_model="r_witch_chimera_s11",
                fallback_reason="gate_failed:r_witch_chimera_s11",
            )
            self.last_metrics = None

        def play_one_game(self, game_id=None, *, dry_run=False, room_key=None):
            if self.on_game_matched:
                self.on_game_matched("g-none-seat")
            raise ArenaGameAbandonedError(
                "outage",
                game_id="g-none-seat",
                last_state={"yourSeat": None, "battle": {"totalTurns": 4}},
            )

    def _auth_health():
        raise ArenaAuthError("HTTP 401 in health check", status_code=401)

    sum_ab = ArenaSeriesRunner(
        client=_DummyClient(),  # type: ignore[arg-type]
        bot=_AbandonBot(),  # type: ignore[arg-type]
        out_jsonl=out_auth_cb,
        state_path=tmp_path / "ab_state.json",
        breaker=CircuitBreaker(failure_threshold=1, max_consecutive_failures=1, backoff_schedule=(60.0,)),
        sleep_fn=slept.append,
        health_check_fn=_auth_health,
    ).run(games=3)
    assert sum_ab.auth_failed is True
    assert sum_ab.exit_code == 2
    assert slept == [], "达到熔断硬上限那一击不得白睡 60 秒"
    rows = [json.loads(ln) for ln in out_auth_cb.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["result"] == "ABANDONED"
    assert rows[0]["your_seat"] is None
    assert rows[0]["candidate_model"] == "r_witch_chimera_s11"
    assert rows[0]["fallback_reason"] == "gate_failed:r_witch_chimera_s11"

    # 3) CD-18: 正常结算时必须先写账本，再清理断点文件
    order: list[str] = []
    out_ord = tmp_path / "ord.jsonl"
    state_ord = tmp_path / "ord_state.json"

    class _WinBot:
        on_game_matched = None
        last_decision = None
        last_metrics = None

        def play_one_game(self, game_id=None, *, dry_run=False, room_key=None):
            if self.on_game_matched:
                self.on_game_matched("g-win-1")
            from svwb_ai.arena.live_bot import ArenaGameResult, BotMetrics

            return ArenaGameResult(
                game_id="g-win-1",
                status="finished",
                your_seat=0,
                winner_seat=0,
                outcome=1.0,
                turns=6,
                actions_submitted=5,
                routed_model="pure_search",
                candidate_model="cand_x",
                fallback_reason="gate_failed:cand_x",
                terminal_result="WIN",
                metrics=BotMetrics(),
            )

    runner_ord = ArenaSeriesRunner(
        client=_DummyClient(),  # type: ignore[arg-type]
        bot=_WinBot(),  # type: ignore[arg-type]
        out_jsonl=out_ord,
        state_path=state_ord,
    )
    orig_append = runner_ord._append_ledger_record
    orig_clear = series_mod.clear_resume_state

    def _spy_append(rec):
        order.append("append_ledger")
        return orig_append(rec)

    def _spy_clear(p):
        order.append("clear_resume")
        return orig_clear(p)

    monkeypatch.setattr(runner_ord, "_append_ledger_record", _spy_append)
    monkeypatch.setattr(series_mod, "clear_resume_state", _spy_clear)
    sum_ord = runner_ord.run(games=1)
    assert sum_ord.wins == 1
    assert order == ["append_ledger", "clear_resume"]
    ord_row = json.loads(out_ord.read_text(encoding="utf-8").strip())
    assert ord_row["candidate_model"] == "cand_x"
    assert ord_row["fallback_reason"] == "gate_failed:cand_x"


def test_transport_disables_redirects_to_protect_api_key():
    """CD-17：RequestsTransport 与 UrllibTransport 必须禁用 3xx 重定向，防止跨主机泄露 X-Api-Key。"""
    seen_target_hits = [0]

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/secret-sink":
                seen_target_hits[0] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/secret-sink")
            self.end_headers()

    srv = _CountingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        cli_req = SvAiArenaClient(base_url=base, api_key="sva_no_leak_302", min_interval_sec=0.0)
        with pytest.raises(ArenaHttpError) as exc_req:
            cli_req.request_json("GET", "/api/test", require_auth=True)
        assert exc_req.value.status_code == 302
        cli_req.close()

        from svwb_ai.arena.transport import UrllibTransport

        cli_url = SvAiArenaClient(
            base_url=base,
            api_key="sva_no_leak_302",
            transport=UrllibTransport(),
            min_interval_sec=0.0,
        )
        with pytest.raises(ArenaHttpError) as exc_url:
            cli_url.request_json("GET", "/api/test", require_auth=True)
        assert exc_url.value.status_code == 302
        assert seen_target_hits[0] == 0, "禁止自动跟随 302 重定向发送 X-Api-Key"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_choice_defaulted_noted_unmapped_prefers_legal_q_ranked_400_and_history_warning(tmp_path, caplog):
    """CD-10/11/15/16：缺省多层 choices 记 choice_level_defaulted；未映射优先非 end_turn；400 按 Rust q 选次优；旧局检查失败打 WARNING 并计数；未知卡写失败节流告警。"""
    witch_deck = _witch_deck()
    bridge = ArenaStateBridge(unknown_log_path=None)

    # 1) CD-11: 缺少第二层 choice 时，fallback_reason_out 必须记录 choice_level_defaulted
    state_ch = _simple_playing_state(
        game_id="g-ch-def",
        seq=5,
        legal_actions=[
            {
                "actionType": "move",
                "moveKind": "Play",
                "index": 0,
                "cardId": witch_deck[0],
                "choices": [[0, 1], [2, 3]],
            },
            {"actionType": "end_turn"},
        ],
    )
    g_ch, _ = bridge.game_state_to_game(state_ch, own_deck_cards=witch_deck, own_class=3)
    fb_ch: list[str] = []
    req_ch = bridge.map_to_submit(
        g_ch,
        action_id=1,
        legal_actions=state_ch["legalActions"],
        state_resp=state_ch,
        fallback_reason_out=fb_ch,
    )
    assert req_ch["choices"] == [0, 2]
    assert "choice_level_defaulted" in fb_ch

    # 2) CD-10 (state_bridge): 无法精确映射的动作优先回退非 end_turn 合法动作（unmapped_first_legal）而非 end_turn
    state_unmap = _simple_playing_state(
        game_id="g-unmap",
        seq=6,
        legal_actions=[
            {"actionType": "end_turn"},
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": witch_deck[0]},
        ],
    )
    g_u, _ = bridge.game_state_to_game(state_unmap, own_deck_cards=witch_deck, own_class=3)
    fb_u: list[str] = []
    req_u = bridge.map_to_submit(
        g_u,
        action_id=109,  # 场上无此超进化格，触发第 9 步安全回退
        legal_actions=state_unmap["legalActions"],
        state_resp=state_unmap,
        fallback_reason_out=fb_u,
    )
    assert req_u["actionType"] == "move"
    assert "unmapped_first_legal" in fb_u

    # 3) CD-10 (live_bot): 400 后优先按 Rust action_q 从高到低挑选次优非黑名单动作（选 index=2 而非首个 index=1）
    distinct_cards = list(dict.fromkeys(witch_deck))[:3]
    state_q = _simple_playing_state(
        game_id="g-q400",
        seq=7,
        legal_actions=[
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": distinct_cards[0]},
            {"actionType": "move", "moveKind": "Play", "index": 1, "cardId": distinct_cards[1]},
            {"actionType": "move", "moveKind": "Play", "index": 2, "cardId": distinct_cards[2]},
            {"actionType": "end_turn"},
        ],
    )
    state_q["battle"]["first"]["hand"] = [
        {"cardId": distinct_cards[0], "cost": 1},
        {"cardId": distinct_cards[1], "cost": 1},
        {"cardId": distinct_cards[2], "cost": 1},
    ]

    class _QRouter:
        def decide(self, game, my_deck_cards, my_class, opp_class, opp_revealed=None, time_budget_ms=1100, **kwargs):
            return BrainDecision(
                recommended_action=1,  # index 0 (将被 400 拒绝)
                win_prob=0.7,
                is_lethal=False,
                steps_cn=[TurnStepAdvice(action_id=1, text_cn="play 0", q_value=0.9)],
                routed_model="pure_search",
                opp_top_archetypes=[],
                opp_warnings_cn=[],
                elapsed_ms=1.0,
                action_q={0: -0.5, 1: 0.9, 2: 0.1, 3: 0.8},  # action 3 (index 2) 价值远高于 action 2 (index 1)
            )

    class _ClientQ400:
        def __init__(self):
            self.calls = 0
            self.submitted = []

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.calls += 1
            return state_q if self.calls == 1 else _finished_state(game_id=game_id, seq=8, winner=0)

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submitted.append((action_type, kwargs.get("index")))
            if len(self.submitted) == 1:
                raise ArenaHttpError("invalid_choices", status_code=400)
            return {"ok": True}

    cq = _ClientQ400()
    bot_q = ArenaLiveBot(client=cq, router=_QRouter(), deck_cards=witch_deck, own_class=3, unknown_log_path=None)  # type: ignore[arg-type]
    res_q = bot_q.play_one_game(game_id="g-q400")
    assert res_q.status == "finished"
    assert cq.submitted == [("move", 0), ("move", 2)]
    assert res_q.metrics.fallback_by_reason.get("alt_q_ranked_after_400", 0) >= 1

    # 4) CD-16: list_agents / list_agent_games 失败提升为 WARNING 并计入 metrics.history_check_skipped
    class _FailHistClient:
        agent_index = 9

        def list_agents(self):
            raise ArenaNetworkError("list_agents timeout")

        def list_agent_games(self, agent_id, page=1, page_size=10):
            return {"games": []}

    bot_h = ArenaLiveBot(
        client=_FailHistClient(),  # type: ignore[arg-type]
        router=_FixedActionRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
        unknown_log_path=None,
    )
    with caplog.at_level(logging.WARNING):
        assert bot_h._find_playing_game_via_history() is None
    assert bot_h.last_metrics.history_check_skipped >= 1
    assert any("list_agents" in rec.getMessage() for rec in caplog.records)

    # 5) CD-15: 未知卡日志写失败（OSError）后同一未知卡不再每步刷屏 warning
    bad_log_path = tmp_path / "dir_as_file"
    bad_log_path.mkdir()
    b_unk = ArenaStateBridge(unknown_log_path=bad_log_path)
    state_unk = _simple_playing_state(game_id="g-unk-oserr", seq=9)
    state_unk["battle"]["first"]["hand"] = [{"cardId": 99999901, "cost": 1}]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        b_unk.game_state_to_game(state_unk, own_deck_cards=witch_deck, own_class=3)
        b_unk.game_state_to_game(state_unk, own_deck_cards=witch_deck, own_class=3)
    write_fail_warns = [r for r in caplog.records if "写入未知卡遥测日志失败" in r.getMessage()]
    assert len(write_fail_warns) == 1
