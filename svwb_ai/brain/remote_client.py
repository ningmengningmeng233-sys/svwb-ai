"""HTTP 远程大脑客户端/协议序列化工具（零第三方依赖，支持断网平滑回退本地 BrainRouter）。"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Protocol, runtime_checkable

from svwb_ai import swb_core
from svwb_ai.brain.router import BrainDecision, BrainRouter, TurnStepAdvice

_LOGGER = logging.getLogger(__name__)


@runtime_checkable
class BrainBackend(Protocol):
    """本地 BrainRouter 与远程 RemoteBrainClient 统一的推理后端协议。"""

    def decide(
        self,
        game: swb_core.Game,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        time_budget_ms: int = 1200,
    ) -> BrainDecision: ...


def serialize_decision(decision: BrainDecision) -> dict[str, Any]:
    """将 BrainDecision 编码为可 JSON 传输的标准字典。"""
    return {
        "recommended_action": int(decision.recommended_action),
        "win_prob": round(float(decision.win_prob), 4),
        "is_lethal": bool(decision.is_lethal),
        "steps_cn": [
            {
                "action_id": int(step.action_id),
                "text_cn": str(step.text_cn),
                "q_value": round(float(step.q_value), 4),
            }
            for step in decision.steps_cn
        ],
        "routed_model": str(decision.routed_model),
        "opp_top_archetypes": [
            {"name": str(name), "prob": round(float(prob), 4)}
            for name, prob in decision.opp_top_archetypes
        ],
        "opp_warnings_cn": [str(w) for w in decision.opp_warnings_cn],
        "elapsed_ms": round(float(decision.elapsed_ms), 2),
    }


def deserialize_decision(data: dict[str, Any]) -> BrainDecision:
    """将远程 JSON 响应还原为强类型 BrainDecision。"""
    if not isinstance(data, dict):
        raise ValueError("BrainDecision 响应必须为 JSON 对象")

    steps: list[TurnStepAdvice] = []
    for raw_step in data.get("steps_cn") or []:
        if not isinstance(raw_step, dict):
            continue
        steps.append(
            TurnStepAdvice(
                action_id=int(raw_step["action_id"]),
                text_cn=str(raw_step.get("text_cn", "")),
                q_value=float(raw_step.get("q_value", 0.0)),
            )
        )

    archetypes: list[tuple[str, float]] = []
    for item in data.get("opp_top_archetypes") or []:
        if isinstance(item, dict):
            archetypes.append((str(item.get("name", "")), float(item.get("prob", 0.0))))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            archetypes.append((str(item[0]), float(item[1])))

    return BrainDecision(
        recommended_action=int(data["recommended_action"]),
        win_prob=float(data.get("win_prob", 0.5)),
        is_lethal=bool(data.get("is_lethal", False)),
        steps_cn=steps,
        routed_model=str(data.get("routed_model", "remote_brain")),
        opp_top_archetypes=archetypes,
        opp_warnings_cn=[str(w) for w in (data.get("opp_warnings_cn") or [])],
        elapsed_ms=float(data.get("elapsed_ms", 0.0)),
    )


class RemoteBrainClient:
    """基于 stdlib urllib.request 的轻量 HTTP 远程推理客户端（支持本地 BrainRouter 故障回退）。"""

    def __init__(
        self,
        base_url: str,
        timeout_sec: float = 5.0,
        fallback_router: BrainRouter | None = None,
        auth_token: str | None = None,
    ) -> None:
        cleaned = str(base_url or "").strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url 不能为空")
        if "://" not in cleaned:
            cleaned = f"http://{cleaned}"
        self.base_url: str = cleaned
        self.timeout_sec: float = max(0.1, float(timeout_sec))
        self.fallback_router: BrainRouter | None = fallback_router
        self.auth_token: str | None = str(auth_token).strip() if auth_token else None
        self.last_error: str | None = None
        self.last_used_fallback: bool = False

    def _request_json(
        self,
        path: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data: bytes | None = None
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
            headers["X-Brain-Token"] = self.auth_token
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"远程响应非 JSON 对象: {path}")
        if parsed.get("ok") is False:
            raise RuntimeError(str(parsed.get("error") or "远程大脑返回错误"))
        return parsed

    def health(self) -> dict[str, Any]:
        """探测远程大脑服务健康状态与已加载模型列表。"""
        try:
            res = self._request_json("/api/brain/health", method="GET")
            self.last_error = None
            return res
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            self.last_error = str(exc)
            return {
                "ok": False,
                "status": "unreachable",
                "remote_url": self.base_url,
                "error": str(exc),
            }

    def decide(
        self,
        game: swb_core.Game,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        time_budget_ms: int = 1200,
        *,
        live_spec: dict[str, Any] | str | None = None,
    ) -> BrainDecision:
        """发送公开可见状态至远程服务器执行搜索决策，网络异常时按配置回退到本地 BrainRouter。"""
        self.last_used_fallback = False
        if isinstance(live_spec, str):
            spec_obj = json.loads(live_spec)
        elif isinstance(live_spec, dict):
            spec_obj = live_spec
        else:
            spec_obj = json.loads(swb_core.live_view(game, game.decision_player))

        payload = {
            "live_spec": spec_obj,
            "my_deck_cards": [int(c) for c in my_deck_cards],
            "my_class": int(my_class),
            "opp_class": int(opp_class),
            "opp_revealed": {
                str(int(k)): int(v) for k, v in (opp_revealed or {}).items()
            },
            "time_budget_ms": int(time_budget_ms),
        }

        try:
            res = self._request_json("/api/brain/decide", method="POST", payload=payload)
            decision = deserialize_decision(res)
            self.last_error = None
            return decision
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
        ) as exc:
            self.last_error = str(exc)
            if self.fallback_router is not None:
                _LOGGER.warning(
                    "远程大脑 (%s) 不可用，已平滑回退本地 BrainRouter：%s",
                    self.base_url,
                    exc,
                )
                self.last_used_fallback = True
                return self.fallback_router.decide(
                    game=game,
                    my_deck_cards=my_deck_cards,
                    my_class=my_class,
                    opp_class=opp_class,
                    opp_revealed=opp_revealed,
                    time_budget_ms=time_budget_ms,
                )
            raise RuntimeError(f"远程大脑推理失败 ({self.base_url}): {exc}") from exc


__all__ = [
    "BrainBackend",
    "RemoteBrainClient",
    "deserialize_decision",
    "serialize_decision",
]
