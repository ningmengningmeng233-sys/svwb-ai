"""SV AiRENA (https://sv-ai-arena.dev/) OpenAPI 客户端（连接池 + 幂等分级重试 + 全异常脱敏）。"""

from __future__ import annotations

import email.utils
import json
import random
import time
import urllib.parse
import urllib.request
from enum import Enum
from typing import Any, Callable

from svwb_ai.arena.transport import (
    RequestsTransport,
    Transport,
    TransportConnectError,
    TransportError,
    TransportReadError,
    UrllibTransport,
    redact_secrets,
)

DEFAULT_ARENA_BASE_URL = "https://api.sv-ai-arena.dev"
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRY_AFTER_SEC = 30.0


class Idempotency(str, Enum):
    """请求幂等性分类，决定客户端重试与错误升级策略。"""

    SAFE = "safe"
    SEQ_GUARDED = "seq_guarded"
    UNSAFE = "unsafe"


class ArenaApiError(RuntimeError):
    """SV AiRENA HTTP/网络请求失败异常基类（自动脱敏敏感密钥）。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str = "",
        body: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        safe_msg = redact_secrets(str(message))
        super().__init__(safe_msg)
        self.status_code = status_code
        self.url = redact_secrets(str(url))
        self.body = redact_secrets(str(body))
        self.headers: dict[str, str] = dict(headers or {})


class ArenaNetworkError(ArenaApiError):
    """底层网络连接、代理、SSL 流中断、读超时或半截响应异常。"""


class ArenaHttpError(ArenaApiError):
    """服务端返回非 2xx HTTP 状态码异常。"""


class ArenaAuthError(ArenaHttpError):
    """服务端返回 401/403 鉴权失败异常（禁止继续排队）。"""


class ArenaAmbiguousSubmit(ArenaApiError):
    """SEQ_GUARDED 动作提交已发出但响应未知，需由调用方先 GET 状态对账。"""


def _parse_retry_after(headers: dict[str, str], *, cap: float = _MAX_RETRY_AFTER_SEC) -> float | None:
    """解析 HTTP `Retry-After` 响应头（支持秒数或 HTTP-date，上限 `cap` 秒）。"""
    raw_val: str | None = None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw_val = v.strip()
            break
    if not raw_val:
        return None
    try:
        secs = float(raw_val)
        return max(0.0, min(cap, secs))
    except ValueError:
        pass
    try:
        parsed_dt = email.utils.parsedate_to_datetime(raw_val)
        if parsed_dt is not None:
            delay = parsed_dt.timestamp() - time.time()
            return max(0.0, min(cap, delay))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _coerce_idempotency(method: str, idempotency: Idempotency | str | None) -> Idempotency:
    if isinstance(idempotency, Idempotency):
        return idempotency
    if isinstance(idempotency, str):
        return Idempotency(idempotency.lower())
    if method.upper() in ("GET", "HEAD", "OPTIONS"):
        return Idempotency.SAFE
    return Idempotency.UNSAFE


class SvAiArenaClient:
    """支持有界连接池、幂等分级重试与全异常脱敏的 SV AiRENA OpenAPI 客户端。"""

    def __init__(
        self,
        base_url: str = DEFAULT_ARENA_BASE_URL,
        *,
        api_key: str | None = None,
        agent_index: int | None = None,
        timeout: float = 40.0,
        connect_timeout: float = 5.0,
        min_interval_sec: float = 0.2,
        user_agent: str = "svwb-ai/1.0",
        urlopen_fn: Callable[..., Any] | None = None,
        transport: Transport | None = None,
        verify_tls: bool = True,
        safe_retry_deadline: float = 25.0,
        max_safe_attempts: int = 6,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip() if api_key else None
        self.agent_index = agent_index
        self.timeout = max(0.1, float(timeout))
        self.connect_timeout = max(0.1, float(connect_timeout))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.user_agent = user_agent
        self.safe_retry_deadline = max(0.0, float(safe_retry_deadline))
        self.max_safe_attempts = max(1, int(max_safe_attempts))
        self._last_request_ts = 0.0

        if transport is not None:
            self._transport: Transport = transport
            self._urlopen = urlopen_fn
        elif urlopen_fn is not None:
            self._transport = UrllibTransport(urlopen_fn=urlopen_fn)
            self._urlopen = urlopen_fn
        else:
            self._urlopen = urllib.request.urlopen
            try:
                self._transport = RequestsTransport(
                    pool_connections=1,
                    pool_maxsize=4,
                    verify_tls=verify_tls,
                    trust_env=True,
                )
            except RuntimeError:  # pragma: no cover
                self._transport = UrllibTransport()

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> SvAiArenaClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:
        has_key = bool(self._api_key)
        return (
            f"SvAiArenaClient(base_url={self.base_url!r}, "
            f"has_api_key={has_key}, agent_index={self.agent_index!r})"
        )

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0.0 or self._last_request_ts <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    def _build_url(self, path: str, query: dict[str, Any] | None = None) -> str:
        clean_path = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{clean_path}"
        if query:
            filtered = {
                k: ("true" if v is True else "false" if v is False else str(v))
                for k, v in query.items()
                if v is not None
            }
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        return url

    def _build_headers(
        self,
        *,
        require_auth: bool = False,
        has_body: bool = False,
        include_agent_index: bool = True,
    ) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        elif require_auth:
            raise ArenaApiError("调用该 Arena 接口需要提供 api_key（X-Api-Key）")
        if include_agent_index and self.agent_index is not None:
            headers["X-Agent-Index"] = str(int(self.agent_index))
        return headers

    @staticmethod
    def _backoff_delay(attempt: int, *, base: float = 0.4, cap: float = 8.0) -> float:
        raw = min(cap, base * (2.0 ** attempt))
        return raw * random.uniform(0.75, 1.25)

    def request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        require_auth: bool = False,
        include_agent_index: bool = True,
        idempotency: Idempotency | str | None = None,
        read_timeout: float | None = None,
        retry_deadline: float | None = None,
    ) -> Any:
        """发送 JSON 请求并返回解析后的响应体，按幂等分类执行重试与统一脱敏异常包装。"""
        method_up = method.upper()
        idem = _coerce_idempotency(method_up, idempotency)
        url = self._build_url(path, query=query)
        has_body = payload is not None
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if has_body else None
        headers = self._build_headers(
            require_auth=require_auth,
            has_body=has_body,
            include_agent_index=include_agent_index,
        )
        eff_read_timeout = max(0.1, float(read_timeout if read_timeout is not None else self.timeout))
        eff_deadline = self.safe_retry_deadline if retry_deadline is None else max(0.0, float(retry_deadline))
        deadline_ts = time.monotonic() + eff_deadline

        if idem == Idempotency.SAFE:
            max_attempts = self.max_safe_attempts
        elif idem == Idempotency.SEQ_GUARDED:
            max_attempts = min(3, self.max_safe_attempts)
        else:
            max_attempts = 1

        last_err: ArenaApiError | None = None
        for attempt in range(max_attempts):
            self._throttle()
            try:
                resp = self._transport.send(
                    method_up,
                    url,
                    headers=headers,
                    body=data,
                    connect_timeout=self.connect_timeout,
                    read_timeout=eff_read_timeout,
                )
                self._last_request_ts = time.monotonic()
            except TransportConnectError as exc:
                self._last_request_ts = time.monotonic()
                err = ArenaNetworkError(
                    f"Arena API 连接失败 ({method_up} {path}): {exc}",
                    url=url,
                )
                if idem in (Idempotency.SAFE, Idempotency.SEQ_GUARDED) and attempt + 1 < max_attempts:
                    remaining = deadline_ts - time.monotonic()
                    if remaining > 0.0:
                        last_err = err
                        time.sleep(min(self._backoff_delay(attempt), remaining))
                        continue
                raise err from exc
            except TransportReadError as exc:
                self._last_request_ts = time.monotonic()
                if idem == Idempotency.SEQ_GUARDED:
                    raise ArenaAmbiguousSubmit(
                        f"Arena API 动作提交响应中断/超时，结果未知 ({method_up} {path}): {exc}",
                        url=url,
                    ) from exc
                err = ArenaNetworkError(
                    f"Arena API 传输中断 ({method_up} {path}): {exc}",
                    url=url,
                )
                if idem == Idempotency.SAFE and attempt + 1 < max_attempts:
                    remaining = deadline_ts - time.monotonic()
                    if remaining > 0.0:
                        last_err = err
                        time.sleep(min(self._backoff_delay(attempt), remaining))
                        continue
                raise err from exc
            except TransportError as exc:
                self._last_request_ts = time.monotonic()
                if idem == Idempotency.SEQ_GUARDED and exc.sent_uncertain:
                    raise ArenaAmbiguousSubmit(
                        f"Arena API 动作提交状态未知 ({method_up} {path}): {exc}",
                        url=url,
                    ) from exc
                err = ArenaNetworkError(
                    f"Arena API 传输异常 ({method_up} {path}): {exc}",
                    url=url,
                )
                can_retry_transport = exc.retryable and (
                    idem == Idempotency.SAFE
                    or (idem == Idempotency.SEQ_GUARDED and not exc.sent_uncertain)
                )
                if can_retry_transport and attempt + 1 < max_attempts:
                    remaining = deadline_ts - time.monotonic()
                    if remaining > 0.0:
                        last_err = err
                        time.sleep(min(self._backoff_delay(attempt), remaining))
                        continue
                raise err from exc

            # 处理 HTTP 非 2xx 状态码
            if not (200 <= resp.status_code < 300):
                body_text = resp.body.decode("utf-8", errors="replace")[:500]
                if resp.status_code in (401, 403):
                    raise ArenaAuthError(
                        f"Arena API 鉴权失败 HTTP {resp.status_code} ({method_up} {path}): {body_text}",
                        status_code=resp.status_code,
                        url=url,
                        body=body_text,
                        headers=resp.headers,
                    )
                if idem == Idempotency.SEQ_GUARDED and resp.status_code in (500, 502, 503, 504):
                    raise ArenaAmbiguousSubmit(
                        f"Arena API 动作提交返回 HTTP {resp.status_code}，服务端执行结果未知 ({method_up} {path}): {body_text}",
                        status_code=resp.status_code,
                        url=url,
                        body=body_text,
                        headers=resp.headers,
                    )
                http_err = ArenaHttpError(
                    f"Arena API HTTP {resp.status_code} ({method_up} {path}): {body_text}",
                    status_code=resp.status_code,
                    url=url,
                    body=body_text,
                    headers=resp.headers,
                )
                can_retry_http = (
                    (idem == Idempotency.SAFE and resp.status_code in _RETRYABLE_HTTP_CODES)
                    or (idem == Idempotency.SEQ_GUARDED and resp.status_code == 429)
                )
                if can_retry_http and attempt + 1 < max_attempts:
                    remaining = deadline_ts - time.monotonic()
                    if remaining > 0.0:
                        delay = (
                            _parse_retry_after(resp.headers, cap=_MAX_RETRY_AFTER_SEC)
                            if resp.status_code == 429
                            else None
                        )
                        if delay is None:
                            delay = self._backoff_delay(attempt)
                        if delay <= remaining:
                            last_err = http_err
                            time.sleep(delay)
                            continue
                raise http_err

            # 解析 JSON 响应
            if not resp.body:
                return None
            try:
                raw_text = resp.body.decode("utf-8")
                return json.loads(raw_text) if raw_text else None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if idem == Idempotency.SEQ_GUARDED:
                    raise ArenaAmbiguousSubmit(
                        f"Arena API 动作提交返回截断/非法 JSON ({method_up} {path}): {exc}",
                        status_code=resp.status_code,
                        url=url,
                        body=resp.body.decode("utf-8", errors="replace")[:200],
                    ) from exc
                json_err = ArenaNetworkError(
                    f"Arena API 响应 JSON 解析失败 ({method_up} {path}): {exc}",
                    status_code=resp.status_code,
                    url=url,
                    body=resp.body.decode("utf-8", errors="replace")[:200],
                )
                if idem == Idempotency.SAFE and attempt + 1 < max_attempts:
                    remaining = deadline_ts - time.monotonic()
                    if remaining > 0.0:
                        last_err = json_err
                        time.sleep(min(self._backoff_delay(attempt), remaining))
                        continue
                raise json_err from exc

        raise last_err or ArenaNetworkError(f"Arena API 请求重试耗尽 ({method_up} {path})", url=url)

    @staticmethod
    def _expect_dict(res: Any, endpoint: str) -> dict[str, Any]:
        if res is None:
            return {}
        if not isinstance(res, dict):
            raise ArenaApiError(
                f"Arena API 响应类型异常 ({endpoint}): 期望 dict，实际为 {type(res).__name__}"
            )
        return dict(res)

    @staticmethod
    def _expect_list(res: Any, endpoint: str) -> list[Any]:
        if res is None:
            return []
        if not isinstance(res, list):
            raise ArenaApiError(
                f"Arena API 响应类型异常 ({endpoint}): 期望 list，实际为 {type(res).__name__}"
            )
        return list(res)

    # ── 公开只读接口 ──────────────────────────────────────────────────

    def get_leaderboard(
        self,
        *,
        page: int = 1,
        page_size: int = 100,
        scope: str | None = None,
        season: int | None = None,
    ) -> dict[str, Any]:
        """获取排行榜分页数据 (`GET /api/leaderboard`)。"""
        res = self.request_json(
            "GET",
            "/api/leaderboard",
            query={"page": int(page), "pageSize": int(page_size), "scope": scope, "season": season},
            idempotency=Idempotency.SAFE,
        )
        return self._expect_dict(res, "GET /api/leaderboard")

    def list_games(self, *, status: str | None = None) -> list[dict[str, Any]]:
        """获取当前对局列表 (`GET /api/games`)，可按 status='playing'|'finished' 过滤。"""
        res = self.request_json(
            "GET",
            "/api/games",
            query={"status": status},
            idempotency=Idempotency.SAFE,
        )
        return [self._expect_dict(item, "GET /api/games[]") for item in self._expect_list(res, "GET /api/games")]

    def list_agent_games(
        self,
        agent_id: str,
        *,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """获取指定 Agent 的历史对局 (`GET /api/agents/{agentId}/games`)。"""
        safe_id = urllib.parse.quote(str(agent_id), safe="")
        res = self.request_json(
            "GET",
            f"/api/agents/{safe_id}/games",
            query={"page": int(page), "pageSize": int(page_size)},
            idempotency=Idempotency.SAFE,
        )
        return self._expect_dict(res, "GET /api/agents/{agentId}/games")

    def spectate_game(self, game_id: str) -> dict[str, Any]:
        """获取指定对局的观战/全明牌复盘数据 (`GET /api/games/{gameId}/spectate`)。"""
        safe_id = urllib.parse.quote(str(game_id), safe="")
        res = self.request_json(
            "GET",
            f"/api/games/{safe_id}/spectate",
            idempotency=Idempotency.SAFE,
        )
        return self._expect_dict(res, "GET /api/games/{gameId}/spectate")

    # ── 认证卡组 / Agent / 对战接口 ────────────────────────────────────

    def list_decks(self) -> list[dict[str, Any]]:
        """列出用户已保存的卡组 (`GET /api/deck/user-key`)。"""
        res = self.request_json(
            "GET",
            "/api/deck/user-key",
            require_auth=True,
            include_agent_index=False,
            idempotency=Idempotency.SAFE,
        )
        return [self._expect_dict(item, "GET /api/deck/user-key[]") for item in self._expect_list(res, "GET /api/deck/user-key")]

    def save_deck(self, name: str, card_ids: list[int]) -> dict[str, Any]:
        """保存或更新 40 张卡组 (`POST /api/deck/user-key`)。"""
        payload = {"name": str(name), "cardIds": [int(c) for c in card_ids]}
        res = self.request_json(
            "POST",
            "/api/deck/user-key",
            payload=payload,
            require_auth=True,
            include_agent_index=False,
            idempotency=Idempotency.UNSAFE,
        )
        return self._expect_dict(res, "POST /api/deck/user-key")

    def list_agents(self) -> list[dict[str, Any]]:
        """列出当前用户密钥下的全部 Agent (`GET /api/agent/user-key`)。"""
        res = self.request_json(
            "GET",
            "/api/agent/user-key",
            require_auth=True,
            include_agent_index=False,
            idempotency=Idempotency.SAFE,
        )
        return [self._expect_dict(item, "GET /api/agent/user-key[]") for item in self._expect_list(res, "GET /api/agent/user-key")]

    def create_agent(self, name: str, saved_deck_id: str) -> dict[str, Any]:
        """创建并绑定卡组的新 Agent (`POST /api/agent/user-key`)。"""
        payload = {"name": str(name), "savedDeckId": str(saved_deck_id)}
        res = self.request_json(
            "POST",
            "/api/agent/user-key",
            payload=payload,
            require_auth=True,
            include_agent_index=False,
            idempotency=Idempotency.UNSAFE,
        )
        return self._expect_dict(res, "POST /api/agent/user-key")

    def join_game(
        self,
        *,
        new_game: bool | None = None,
        key: str | None = None,
        wait_seconds: int | None = None,
    ) -> dict[str, Any]:
        """加入天梯或房间匹配队列 (`POST /api/join-game`)。"""
        idem = Idempotency.SAFE if new_game is False else Idempotency.UNSAFE
        read_t = max(self.timeout, float(wait_seconds) + 10.0) if wait_seconds is not None else self.timeout
        res = self.request_json(
            "POST",
            "/api/join-game",
            query={"newGame": new_game, "key": key, "waitSeconds": wait_seconds},
            payload={},
            require_auth=True,
            idempotency=idem,
            read_timeout=read_t,
        )
        return self._expect_dict(res, "POST /api/join-game")

    def get_game_state(
        self,
        game_id: str,
        *,
        after_seq: int | None = None,
        wait_seconds: int | None = None,
    ) -> dict[str, Any]:
        """轮询对局状态与合法动作列表 (`GET /api/games/{gameId}/state`)。"""
        safe_id = urllib.parse.quote(str(game_id), safe="")
        wait_s = wait_seconds if after_seq is not None else None
        read_t = max(self.timeout, float(wait_s) + 10.0) if wait_s is not None else self.timeout
        res = self.request_json(
            "GET",
            f"/api/games/{safe_id}/state",
            query={"afterSeq": after_seq, "waitSeconds": wait_s},
            require_auth=True,
            idempotency=Idempotency.SAFE,
            read_timeout=read_t,
        )
        return self._expect_dict(res, "GET /api/games/{gameId}/state")

    def submit_action(
        self,
        game_id: str,
        expected_seq: int,
        action_type: str,
        *,
        return_indices: list[int] | None = None,
        move_kind: str | None = None,
        index: int | None = None,
        card_id: int | None = None,
        target: int | None = None,
        target_card_id: int | None = None,
        choices: list[int] | None = None,
    ) -> dict[str, Any]:
        """提交对局动作 (`POST /api/games/{gameId}/action`)。"""
        safe_id = urllib.parse.quote(str(game_id), safe="")
        payload: dict[str, Any] = {
            "expectedSeq": int(expected_seq),
            "actionType": str(action_type),
        }
        if return_indices is not None:
            payload["returnIndices"] = [int(i) for i in return_indices]
        if move_kind is not None:
            payload["moveKind"] = str(move_kind)
        if index is not None:
            payload["index"] = int(index)
        if card_id is not None:
            payload["cardId"] = int(card_id)
        if target is not None:
            payload["target"] = int(target)
        if target_card_id is not None:
            payload["targetCardId"] = int(target_card_id)
        if choices is not None:
            payload["choices"] = [int(c) for c in choices]
        res = self.request_json(
            "POST",
            f"/api/games/{safe_id}/action",
            payload=payload,
            require_auth=True,
            idempotency=Idempotency.SEQ_GUARDED,
        )
        return self._expect_dict(res, "POST /api/games/{gameId}/action")

    def resign_game(self, game_id: str) -> dict[str, Any]:
        """主动投降认输 (`POST /api/games/{gameId}/resign`)。"""
        safe_id = urllib.parse.quote(str(game_id), safe="")
        res = self.request_json(
            "POST",
            f"/api/games/{safe_id}/resign",
            payload={},
            require_auth=True,
            idempotency=Idempotency.UNSAFE,
        )
        return self._expect_dict(res, "POST /api/games/{gameId}/resign")
