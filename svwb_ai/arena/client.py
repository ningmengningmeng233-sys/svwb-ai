"""SV AiRENA (https://sv-ai-arena.dev/) 零外部依赖 OpenAPI 客户端。"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

DEFAULT_ARENA_BASE_URL = "https://api.sv-ai-arena.dev"


class ArenaApiError(RuntimeError):
    """SV AiRENA HTTP/网络请求失败异常（不包含敏感密钥明文）。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str = "",
        body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url
        self.body = body


class SvAiArenaClient:
    """基于标准库 urllib.request 封装的 SV AiRENA OpenAPI 客户端。"""

    def __init__(
        self,
        base_url: str = DEFAULT_ARENA_BASE_URL,
        *,
        api_key: str | None = None,
        agent_index: int | None = None,
        timeout: float = 40.0,
        min_interval_sec: float = 0.2,
        user_agent: str = "svwb-ai/1.0",
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip() if api_key else None
        self.agent_index = agent_index
        self.timeout = float(timeout)
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.user_agent = user_agent
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._last_request_ts = 0.0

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

    def request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        require_auth: bool = False,
        include_agent_index: bool = True,
    ) -> Any:
        """发送 JSON 请求并返回解析后的响应体，对 HTTP/网络异常统一包装。"""
        url = self._build_url(path, query=query)
        has_body = payload is not None
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if has_body else None
        headers = self._build_headers(
            require_auth=require_auth,
            has_body=has_body,
            include_agent_index=include_agent_index,
        )
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())

        last_exc: Exception | None = None
        retry_delays = (0.8, 1.5, 3.0, 5.0, 8.0)
        max_attempts = len(retry_delays) + 1
        for attempt in range(max_attempts):
            self._throttle()
            try:
                with self._urlopen(req, timeout=self.timeout) as resp:
                    self._last_request_ts = time.monotonic()
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as exc:
                self._last_request_ts = time.monotonic()
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    body = ""
                if int(exc.code) in (502, 503, 504) and attempt + 1 < max_attempts:
                    last_exc = exc
                    time.sleep(retry_delays[attempt])
                    continue
                raise ArenaApiError(
                    f"Arena API HTTP {exc.code} ({method.upper()} {path}): {body or exc.reason}",
                    status_code=int(exc.code),
                    url=url,
                    body=body,
                ) from exc
            except urllib.error.URLError as exc:
                self._last_request_ts = time.monotonic()
                if attempt + 1 < max_attempts:
                    last_exc = exc
                    time.sleep(retry_delays[attempt])
                    continue
                raise ArenaApiError(
                    f"Arena API 网络不可达 ({method.upper()} {path}): {exc.reason}",
                    url=url,
                ) from exc
            except (TimeoutError, OSError, json.JSONDecodeError) as exc:
                self._last_request_ts = time.monotonic()
                if not isinstance(exc, json.JSONDecodeError) and attempt + 1 < max_attempts:
                    last_exc = exc
                    time.sleep(retry_delays[attempt])
                    continue
                raise ArenaApiError(
                    f"Arena API 请求失败 ({method.upper()} {path}): {exc}",
                    url=url,
                ) from exc
        raise ArenaApiError(f"Arena API 请求重试耗尽 ({method.upper()} {path}): {last_exc}", url=url)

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
        )
        return self._expect_dict(res, "GET /api/leaderboard")

    def list_games(self, *, status: str | None = None) -> list[dict[str, Any]]:
        """获取当前对局列表 (`GET /api/games`)，可按 status='playing'|'finished' 过滤。"""
        res = self.request_json("GET", "/api/games", query={"status": status})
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
        )
        return self._expect_dict(res, "GET /api/agents/{agentId}/games")

    def spectate_game(self, game_id: str) -> dict[str, Any]:
        """获取指定对局的观战/全明牌复盘数据 (`GET /api/games/{gameId}/spectate`)。"""
        safe_id = urllib.parse.quote(str(game_id), safe="")
        res = self.request_json("GET", f"/api/games/{safe_id}/spectate")
        return self._expect_dict(res, "GET /api/games/{gameId}/spectate")

    # ── 认证卡组 / Agent / 对战接口 ────────────────────────────────────

    def list_decks(self) -> list[dict[str, Any]]:
        """列出用户已保存的卡组 (`GET /api/deck/user-key`)。"""
        res = self.request_json("GET", "/api/deck/user-key", require_auth=True, include_agent_index=False)
        return [self._expect_dict(item, "GET /api/deck/user-key[]") for item in self._expect_list(res, "GET /api/deck/user-key")]

    def save_deck(self, name: str, card_ids: list[int]) -> dict[str, Any]:
        """保存或更新 40 张卡组 (`POST /api/deck/user-key`)。"""
        payload = {"name": str(name), "cardIds": [int(c) for c in card_ids]}
        res = self.request_json("POST", "/api/deck/user-key", payload=payload, require_auth=True, include_agent_index=False)
        return self._expect_dict(res, "POST /api/deck/user-key")

    def list_agents(self) -> list[dict[str, Any]]:
        """列出当前用户密钥下的全部 Agent (`GET /api/agent/user-key`)。"""
        res = self.request_json("GET", "/api/agent/user-key", require_auth=True, include_agent_index=False)
        return [self._expect_dict(item, "GET /api/agent/user-key[]") for item in self._expect_list(res, "GET /api/agent/user-key")]

    def create_agent(self, name: str, saved_deck_id: str) -> dict[str, Any]:
        """创建并绑定卡组的新 Agent (`POST /api/agent/user-key`)。"""
        payload = {"name": str(name), "savedDeckId": str(saved_deck_id)}
        res = self.request_json("POST", "/api/agent/user-key", payload=payload, require_auth=True, include_agent_index=False)
        return self._expect_dict(res, "POST /api/agent/user-key")

    def join_game(
        self,
        *,
        new_game: bool | None = None,
        key: str | None = None,
        wait_seconds: int | None = None,
    ) -> dict[str, Any]:
        """加入天梯或房间匹配队列 (`POST /api/join-game`)。"""
        res = self.request_json(
            "POST",
            "/api/join-game",
            query={"newGame": new_game, "key": key, "waitSeconds": wait_seconds},
            payload={},
            require_auth=True,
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
        res = self.request_json(
            "GET",
            f"/api/games/{safe_id}/state",
            query={"afterSeq": after_seq, "waitSeconds": wait_s},
            require_auth=True,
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
        )
        return self._expect_dict(res, "POST /api/games/{gameId}/resign")
