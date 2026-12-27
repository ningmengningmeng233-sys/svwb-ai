"""SV AiRENA HTTP 传输层抽象：支持 requests 有界连接池与 urllib 兜底。"""

from __future__ import annotations

import http.client
import re
import socket
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:  # pragma: no cover - 本机已安装 requests，保留无依赖兜底
    requests = None  # type: ignore[assignment]
    HTTPAdapter = None  # type: ignore[assignment,misc]

_SVA_KEY_RE = re.compile(r"sva_[A-Za-z0-9_\-]+")
_HEADER_KEY_RE = re.compile(r"(X-Api-Key\s*[:=]\s*)([^\s,;\"'\}]+)", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """脱敏任何可能出现在日志或异常文本中的 API Key / X-Api-Key 明文。"""
    if not text:
        return text
    cleaned = _SVA_KEY_RE.sub("sva_***REDACTED***", text)
    cleaned = _HEADER_KEY_RE.sub(r"\1***REDACTED***", cleaned)
    return cleaned


@dataclass(frozen=True)
class TransportResponse:
    """传输层统一原始响应对象。"""

    status_code: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    url: str = ""

    def get_header(self, name: str, default: str | None = None) -> str | None:
        target = name.lower()
        for k, v in self.headers.items():
            if k.lower() == target:
                return v
        return default


class TransportError(RuntimeError):
    """传输层网络/协议错误基类（不含密钥明文）。"""

    def __init__(
        self,
        message: str,
        *,
        url: str = "",
        retryable: bool = True,
        sent_uncertain: bool = True,
    ) -> None:
        super().__init__(redact_secrets(message))
        self.url = redact_secrets(url)
        self.retryable = bool(retryable)
        self.sent_uncertain = bool(sent_uncertain)


class TransportConnectError(TransportError):
    """连接/DNS/代理建立阶段失败：请求确定尚未送达服务端业务处理。"""

    def __init__(self, message: str, *, url: str = "", retryable: bool = True) -> None:
        super().__init__(message, url=url, retryable=retryable, sent_uncertain=False)


class TransportReadError(TransportError):
    """请求可能已发出，但响应阶段出现断流、超时、SSL EOF 或半截读取。"""

    def __init__(self, message: str, *, url: str = "", retryable: bool = True) -> None:
        super().__init__(message, url=url, retryable=retryable, sent_uncertain=True)


@runtime_checkable
class Transport(Protocol):
    """SV AiRENA 客户端传输层协议。"""

    def send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        connect_timeout: float,
        read_timeout: float,
    ) -> TransportResponse: ...

    def close(self) -> None: ...


def _walk_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    out: list[BaseException] = []
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        out.append(cur)
        for nxt in (getattr(cur, "__cause__", None), getattr(cur, "__context__", None)):
            if isinstance(nxt, BaseException):
                stack.append(nxt)
        for arg in getattr(cur, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
    return out


def _is_definite_connect_failure(exc: BaseException) -> bool:
    """判断异常链是否明确发生在请求发出前的连接建立阶段。"""
    chain = _walk_exception_chain(exc)
    for item in chain:
        if isinstance(
            item,
            (
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ssl.SSLEOFError,
                BrokenPipeError,
                ConnectionResetError,
            ),
        ):
            return False
        name = type(item).__name__
        if name in ("ReadTimeout", "ReadTimeoutError", "ProtocolError", "ChunkedEncodingError"):
            return False
    for item in chain:
        if isinstance(item, (ConnectionRefusedError, socket.gaierror)):
            return True
        name = type(item).__name__
        if name in ("ConnectTimeout", "ConnectTimeoutError", "NewConnectionError", "NameResolutionError"):
            return True
    return False


class RequestsTransport:
    """基于 requests.Session 的有界连接池传输层（启用系统代理与 TLS 证书校验）。"""

    def __init__(
        self,
        *,
        pool_connections: int = 1,
        pool_maxsize: int = 4,
        verify_tls: bool = True,
        trust_env: bool = True,
    ) -> None:
        if requests is None or HTTPAdapter is None:  # pragma: no cover
            raise RuntimeError("当前环境未安装 requests，请改用 UrllibTransport 或安装 requests>=2.31")
        self.session = requests.Session()
        self.session.trust_env = bool(trust_env)
        self.session.verify = bool(verify_tls)
        adapter = HTTPAdapter(
            pool_connections=max(1, int(pool_connections)),
            pool_maxsize=max(1, int(pool_maxsize)),
            max_retries=0,
        )
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        connect_timeout: float,
        read_timeout: float,
    ) -> TransportResponse:
        assert requests is not None
        try:
            resp = self.session.request(
                method=method.upper(),
                url=url,
                headers=headers,
                data=body,
                timeout=(max(0.1, float(connect_timeout)), max(0.1, float(read_timeout))),
                allow_redirects=False,
            )
            return TransportResponse(
                status_code=int(resp.status_code),
                body=bytes(resp.content or b""),
                headers={str(k): str(v) for k, v in resp.headers.items()},
                url=url,
            )
        except requests.exceptions.ConnectTimeout as exc:
            raise TransportConnectError(f"连接超时: {exc}", url=url) from exc
        except requests.exceptions.ReadTimeout as exc:
            raise TransportReadError(f"响应读超时: {exc}", url=url) from exc
        except requests.exceptions.SSLError as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(f"TLS 握手失败: {exc}", url=url) from exc
            raise TransportReadError(f"TLS 流中断: {exc}", url=url) from exc
        except requests.exceptions.ConnectionError as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(f"连接失败: {exc}", url=url) from exc
            raise TransportReadError(f"连接中断: {exc}", url=url) from exc
        except (
            requests.exceptions.RequestException,
            http.client.HTTPException,
            ssl.SSLError,
            TimeoutError,
            OSError,
        ) as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(f"网络请求连接异常: {exc}", url=url) from exc
            raise TransportReadError(f"网络请求传输异常: {exc}", url=url) from exc
        except TransportError:
            raise
        except Exception as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(
                    f"未预期传输连接异常 ({type(exc).__name__}): {exc}", url=url
                ) from exc
            raise TransportReadError(
                f"未预期传输异常 ({type(exc).__name__}): {exc}", url=url
            ) from exc

    def close(self) -> None:
        self.session.close()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """禁止自动跟随 3xx 重定向，防止跨主机跳转泄露 X-Api-Key。"""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


class UrllibTransport:
    """基于标准库 urllib.request 的兜底传输层（兼容自定义 urlopen_fn 注入，默认禁止 3xx 自动重定向）。"""

    def __init__(self, *, urlopen_fn: Callable[..., Any] | None = None) -> None:
        if urlopen_fn is not None:
            self._urlopen = urlopen_fn
        else:
            opener = urllib.request.build_opener(_NoRedirectHandler())
            self._urlopen = opener.open

    def send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        connect_timeout: float,
        read_timeout: float,
    ) -> TransportResponse:
        req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
        effective_timeout = max(0.1, float(read_timeout or connect_timeout))
        try:
            with self._urlopen(req, timeout=effective_timeout) as resp:
                raw = resp.read()
                raw_bytes = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
                resp_headers: dict[str, str] = {}
                hdrs = getattr(resp, "headers", None)
                if hdrs is not None and hasattr(hdrs, "items"):
                    resp_headers = {str(k): str(v) for k, v in hdrs.items()}
                status = int(getattr(resp, "status", None) or getattr(resp, "code", 200) or 200)
                return TransportResponse(
                    status_code=status,
                    body=raw_bytes,
                    headers=resp_headers,
                    url=url,
                )
        except urllib.error.HTTPError as exc:
            err_body = b""
            try:
                err_body = exc.read() or b""
            except Exception:
                err_body = b""
            err_headers: dict[str, str] = {}
            hdrs = getattr(exc, "headers", None)
            if hdrs is not None and hasattr(hdrs, "items"):
                err_headers = {str(k): str(v) for k, v in hdrs.items()}
            return TransportResponse(
                status_code=int(exc.code),
                body=err_body,
                headers=err_headers,
                url=url,
            )
        except urllib.error.URLError as exc:
            reason = exc.reason
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(f"网络不可达: {reason}", url=url) from exc
            if isinstance(
                reason,
                (
                    http.client.HTTPException,
                    ssl.SSLError,
                    TimeoutError,
                    socket.timeout,
                    ConnectionResetError,
                    BrokenPipeError,
                ),
            ):
                raise TransportReadError(f"URLError 传输中断: {reason}", url=url) from exc
            raise TransportConnectError(f"网络不可达: {reason}", url=url) from exc
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            http.client.HTTPException,
            ssl.SSLError,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(f"连接异常: {exc}", url=url) from exc
            raise TransportReadError(f"传输读异常: {exc}", url=url) from exc
        except TransportError:
            raise
        except Exception as exc:
            if _is_definite_connect_failure(exc):
                raise TransportConnectError(
                    f"未预期连接异常 ({type(exc).__name__}): {exc}", url=url
                ) from exc
            raise TransportReadError(
                f"未预期传输异常 ({type(exc).__name__}): {exc}", url=url
            ) from exc

    def close(self) -> None:
        return None
