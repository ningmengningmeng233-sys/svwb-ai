"""默认关闭、零 PII 匿名众包遥测队列与 Cloudflare Worker + R2 上报器。

硬红线：
- 默认严格关闭（`enabled=False`）；
- 未显式开启 `enabled=True` 且 `allow_network=True` 时绝不产生任何出站网络请求；
- 入队前强制经 `strip_pii_record` 深度剥离邮箱、IP、Token、API Key、路径用户名与房间口令；
- 仅允许 HTTPS 公开上报端点（防内网 SSRF），本地按日 gzip 压缩持久化队列。
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import gzip
import ipaddress
import json
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from svwb_ai.observer.client_updater import LogRedactor

_FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "email",
        "mail",
        "ip",
        "client_ip",
        "remote_addr",
        "api_key",
        "apikey",
        "token",
        "auth",
        "authorization",
        "password",
        "secret",
        "room_key",
        "username",
        "user",
        "hostname",
        "local_path",
        "file_path",
    }
)
_PRIVATE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_PRIVATE_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home.arpa")


@dataclass
class TelemetryConfig:
    """匿名众包遥测配置（默认严格关闭）。"""

    enabled: bool = False
    endpoint_url: str = ""
    max_queue_files: int = 14
    max_batch_bytes: int = 512 * 1024  # 512 KB（对齐 Cloudflare Worker 上限）


def validate_telemetry_endpoint(url: str) -> str:
    """校验众包遥测端点仅允许 HTTPS 公开域名，严禁内网/链路本地/CGNAT/IPv6 私网 SSRF。"""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("遥测端点 URL 不能为空")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if scheme != "https":
        raise ValueError("遥测端点仅允许 https 协议")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("遥测端点禁止内嵌凭据")
    if parsed.query or parsed.fragment:
        raise ValueError("遥测端点禁止携带查询参数或锚点")
    if not host or host in _PRIVATE_HOSTS:
        raise ValueError(f"遥测端点禁止指向本机或内网地址: {host}")

    # 字面量 IP 校验：使用标准库 ipaddress 拦截一切非全球路由地址（含 172.16/12、169.254/16、100.64/10、IPv6 映射地址）
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        effective = getattr(ip_obj, "ipv4_mapped", None) or ip_obj
        if not effective.is_global:
            raise ValueError(f"遥测端点禁止指向非公开路由 IP: {host}")
        return cleaned

    # 域名校验：禁止单段内网主机名、纯数字标签（如八进制 0177.0.0.1）或私网后缀
    labels = host.split(".")
    if "." not in host or any(not lbl for lbl in labels) or all(lbl.isdigit() for lbl in labels):
        raise ValueError(f"遥测端点必须为合法公开域名: {host}")
    if any(host.endswith(sfx) for sfx in _PRIVATE_SUFFIXES):
        raise ValueError(f"遥测端点禁止指向局域网/内部域名: {host}")
    return cleaned


def strip_pii_record(obj: Any) -> Any:
    """递归移除全部敏感字段键并脱敏字符串值中的邮箱、密钥、路径用户名与本机代理。"""
    if isinstance(obj, Mapping):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            sk = str(k).strip()
            if sk.lower() in _FORBIDDEN_PII_KEYS:
                continue
            clean[sk] = strip_pii_record(v)
        return clean
    if isinstance(obj, list):
        return [strip_pii_record(item) for item in obj]
    if isinstance(obj, tuple):
        return [strip_pii_record(item) for item in obj]
    if isinstance(obj, str):
        return LogRedactor.redact(obj)
    return obj


class DailyGzipTelemetryQueue:
    """本地按日 gzip 持久化零 PII 匿名遥测队列（默认不上传）。"""

    def __init__(self, queue_dir: Path, *, config: TelemetryConfig | None = None) -> None:
        self.queue_dir = Path(queue_dir).resolve()
        self.config = config or TelemetryConfig()

    def enqueue(self, record: Mapping[str, Any], *, day_utc: str | None = None) -> Path | None:
        """若 `config.enabled=False` 直接静默跳过（零磁盘写入）；开启时先剥离 PII 再按日追加 gzip JSONL。"""
        if not self.config.enabled:
            return None
        sanitized = strip_pii_record(dict(record))
        sanitized.setdefault(
            "ts_utc",
            dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        )
        day = day_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.queue_dir / f"telemetry_{day}.jsonl.gz"
        line = (json.dumps(sanitized, ensure_ascii=False) + "\n").encode("utf-8")
        with gzip.open(out_path, "ab") as fh:
            fh.write(line)
        self._prune_old_batches()
        return out_path

    def _prune_old_batches(self) -> None:
        if not self.queue_dir.is_dir():
            return
        batches = sorted(self.queue_dir.glob("telemetry_*.jsonl.gz"))
        excess = len(batches) - max(1, int(self.config.max_queue_files))
        for old in batches[: max(0, excess)]:
            try:
                old.unlink()
            except OSError:
                pass

    def pending_batches(self) -> list[Path]:
        if not self.queue_dir.is_dir():
            return []
        return sorted(self.queue_dir.glob("telemetry_*.jsonl.gz"))

    def upload_pending(
        self,
        *,
        allow_network: bool = False,
        sender: Callable[[str, bytes], int] | None = None,
    ) -> dict[str, Any]:
        """将待发批次上传至 Cloudflare Worker（需同时满足 config.enabled=True 且 allow_network=True）。"""
        if not self.config.enabled:
            return {"ok": False, "uploaded": 0, "skipped_reason": "telemetry_disabled_by_default"}
        if not allow_network:
            return {"ok": False, "uploaded": 0, "skipped_reason": "allow_network_locked"}
        url = validate_telemetry_endpoint(self.config.endpoint_url)
        batches = self.pending_batches()
        if not batches:
            return {"ok": True, "uploaded": 0, "skipped_reason": "no_pending_batches"}

        def _default_post(target_url: str, body_gz: bytes) -> int:
            import requests

            resp = requests.post(
                target_url,
                data=body_gz,
                headers={
                    "Content-Type": "application/x-ndjson",
                    "Content-Encoding": "gzip",
                    "User-Agent": "svwb-ai-telemetry/1.0",
                },
                timeout=10,
                allow_redirects=False,
            )
            return int(resp.status_code)

        post_fn = sender or _default_post
        uploaded = 0
        failed: list[str] = []
        for batch in batches:
            raw_gz = batch.read_bytes()
            if len(raw_gz) > self.config.max_batch_bytes:
                failed.append(f"{batch.name}: exceeds {self.config.max_batch_bytes}B")
                continue
            code = post_fn(url, raw_gz)
            if 200 <= code < 300:
                batch.unlink(missing_ok=True)
                uploaded += 1
            else:
                failed.append(f"{batch.name}: HTTP {code}")

        return {
            "ok": len(failed) == 0,
            "uploaded": uploaded,
            "failed": failed,
        }
