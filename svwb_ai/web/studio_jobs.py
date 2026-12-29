"""SVWB Studio AiRENA 三级安全锁、内存凭证、预检、离线演练与后台任务状态机。"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

from svwb_ai.arena.drill import run_offline_fault_drill
from svwb_ai.arena.transport import redact_secrets
from svwb_ai.utils.win_guards import WinJobGuard
from svwb_ai.web.studio_data import StudioDataStore, read_jsonl_safe
from svwb_ai.web.studio_types import (
    AirenaPreflightResult,
    AirenaStatePayload,
    DrillRecord,
    FinishedJobSnapshot,
    JobSnapshot,
    JobStatus,
    RunningJobSnapshot,
    StoppingJobSnapshot,
)

DEFAULT_API_BASE = "https://api.sv-ai-arena.dev/api"
_OFFICIAL_ARENA_HOST = "api.sv-ai-arena.dev"
_LOCAL_DEBUG_HOSTS = frozenset({"127.0.0.1", "localhost"})
_MAX_HISTORY = 50
_MAX_TAIL_LOGS = 120
_SEED_MIN = 0
_SEED_MAX = 99_999_999


@dataclass
class _ManagedJob:
    """强类型后台实战任务运行时状态（替代松散 dict，杜绝字符串键拼写漂移）。"""

    job_id: str
    mode: str
    strategy: str
    agent_index: int
    games: int
    threads: int
    room_key_set: bool
    started_at_utc: str
    out_jsonl: str
    status: JobStatus = "running"
    stop_requested: bool = False
    finished_at_utc: str | None = None
    exit_code: int | None = None
    tail_logs: list[str] = field(default_factory=list)

    def to_snapshot(self) -> JobSnapshot:
        if self.status == "running":
            snap_r: RunningJobSnapshot = {
                "job_id": self.job_id,
                "mode": self.mode,
                "strategy": self.strategy,
                "agent_index": self.agent_index,
                "games": self.games,
                "threads": self.threads,
                "room_key_set": self.room_key_set,
                "status": "running",
                "started_at_utc": self.started_at_utc,
                "finished_at_utc": None,
                "exit_code": None,
                "out_jsonl": self.out_jsonl,
                "tail_logs": list(self.tail_logs),
            }
            return snap_r
        if self.status == "stopping":
            snap_s: StoppingJobSnapshot = {
                "job_id": self.job_id,
                "mode": self.mode,
                "strategy": self.strategy,
                "agent_index": self.agent_index,
                "games": self.games,
                "threads": self.threads,
                "room_key_set": self.room_key_set,
                "status": "stopping",
                "started_at_utc": self.started_at_utc,
                "finished_at_utc": None,
                "exit_code": None,
                "out_jsonl": self.out_jsonl,
                "tail_logs": list(self.tail_logs),
            }
            return snap_s
        snap_f: FinishedJobSnapshot = {
            "job_id": self.job_id,
            "mode": self.mode,
            "strategy": self.strategy,
            "agent_index": self.agent_index,
            "games": self.games,
            "threads": self.threads,
            "room_key_set": self.room_key_set,
            "status": self.status,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc or _utc_now_iso(),
            "exit_code": int(self.exit_code) if self.exit_code is not None else -1,
            "out_jsonl": self.out_jsonl,
            "tail_logs": list(self.tail_logs),
        }
        return snap_f


def _utc_now_iso() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _require_bool(payload: dict[str, Any], key: str, default: bool) -> bool:
    if key not in payload:
        return default
    val = payload[key]
    if not isinstance(val, bool):
        raise ValueError(f"{key} 必须为布尔值")
    return val


def _require_int_in_range(
    payload: dict[str, Any],
    key: str,
    default: int,
    lo: int,
    hi: int,
) -> int:
    if key not in payload or payload[key] is None:
        return default
    raw = payload[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{key} 必须为整数（范围 {lo}..{hi}）")
    if raw < lo or raw > hi:
        raise ValueError(f"{key} 须在 {lo}..{hi} 之间")
    return raw


def mask_api_key(key: str) -> str:
    """严格脱敏 API Key，绝不返回明文。"""
    cleaned = str(key or "").strip()
    if not cleaned:
        return "<unset>（未设置）"
    if cleaned.startswith("sva_") and len(cleaned) >= 12:
        return f"sva_****...{cleaned[-4:]}"
    if len(cleaned) >= 10:
        return f"{cleaned[:3]}****...{cleaned[-4:]}"
    return "****"


def validate_airena_api_base(
    raw_url: str,
    *,
    allow_local: bool = False,
    allowed_local_ports: frozenset[int] | None = None,
) -> str:
    """校验 AiRENA API Base URL，默认仅放行官方 HTTPS 域名，严防任意本机端口 SSRF。"""
    cleaned = str(raw_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("api_base 不能为空")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("api_base 不允许包含内嵌凭据")
    if parsed.query or parsed.fragment:
        raise ValueError("api_base 不允许包含查询参数或锚点")

    if host == _OFFICIAL_ARENA_HOST:
        if scheme != "https":
            raise ValueError("官方 api.sv-ai-arena.dev 仅允许 https 协议")
        if parsed.port not in (None, 443):
            raise ValueError("官方 api.sv-ai-arena.dev 仅允许标准 443 端口")
        return cleaned

    if host in _LOCAL_DEBUG_HOSTS:
        if not allow_local:
            raise ValueError(
                "默认禁止修改 api_base 指向本机地址（防本机端口 SSRF）；仅在显式调试模式下允许"
            )
        if scheme not in ("http", "https"):
            raise ValueError("本机调试 api_base 仅允许 http 或 https 协议")
        port = parsed.port or (443 if scheme == "https" else 80)
        if allowed_local_ports is not None and port not in allowed_local_ports:
            raise ValueError("本机调试 api_base 端口不在白名单中")
        return cleaned

    raise ValueError("api_base 仅允许官方 https://api.sv-ai-arena.dev")


def _strip_api_suffix(api_base: str) -> str:
    base = api_base.rstrip("/")
    if base.endswith("/api"):
        return base[:-4]
    return base


class StudioJobManager:
    """线程安全的 AiRENA 安全锁、内存临时 Key、演练历史持久化与后台实战任务管理器。"""

    def __init__(
        self,
        *,
        data_store: StudioDataStore,
        allow_local_api_base: bool = False,
        allowed_local_ports: frozenset[int] | None = None,
        history_path: Path | None = None,
        persist_history: bool = True,
    ) -> None:
        self._data = data_store
        self._allow_local_api_base = bool(allow_local_api_base)
        self._allowed_local_ports = allowed_local_ports
        self._persist_history = bool(persist_history)
        self._history_path = (
            Path(history_path).resolve()
            if history_path is not None
            else (self._data.repo_root / "logs" / "studio_history.jsonl")
        )

        self._lock = threading.RLock()
        self._history_io_lock = threading.Lock()
        self._allow_network: bool = False
        self._allow_rated: bool = False
        self._memory_api_key: str = ""
        self._api_base: str = DEFAULT_API_BASE
        self._preflight_result: AirenaPreflightResult | None = None
        self._history: list[DrillRecord] = self._load_persisted_history()
        self._active_job: _ManagedJob | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._starting_job: bool = False
        self._job_guard: WinJobGuard | None = WinJobGuard()

    def _redact(self, text: str, *extra_secrets: str) -> str:
        cleaned = redact_secrets(str(text or ""))
        with self._lock:
            mem_key = self._memory_api_key
        for secret in (mem_key, *extra_secrets):
            if secret and secret in cleaned:
                cleaned = cleaned.replace(secret, "***REDACTED***")
        return cleaned

    def _load_persisted_history(self) -> list[DrillRecord]:
        if not self._persist_history or not self._history_path.is_file():
            return []
        rows = read_jsonl_safe(self._history_path)
        records: list[DrillRecord] = []
        for row in reversed(rows[-_MAX_HISTORY:]):
            rid = str(row.get("id") or "").strip()
            mode = str(row.get("mode") or "").strip()
            if not rid or not mode:
                continue
            checks_raw = row.get("checks")
            checks = (
                [
                    {
                        "name": str(c.get("name") or ""),
                        "injected": bool(c.get("injected", True)),
                        "passed": bool(c.get("passed", False)),
                        "detail": redact_secrets(str(c.get("detail") or "")),
                    }
                    for c in checks_raw
                    if isinstance(c, dict)
                ]
                if isinstance(checks_raw, list)
                else []
            )
            raw_seed = row.get("seed")
            seed_val: int | None = (
                raw_seed
                if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
                else None
            )
            records.append(
                {
                    "id": rid,
                    "timestamp_utc": str(row.get("timestamp_utc") or ""),
                    "mode": mode,
                    "strategy": str(row.get("strategy") or ""),
                    "seed": seed_val,
                    "passed": bool(row.get("passed", False)),
                    "elapsed_ms": float(row.get("elapsed_ms") or 0.0),
                    "checks": checks,
                    "summary": redact_secrets(str(row.get("summary") or "")),
                }
            )
        return records[:_MAX_HISTORY]

    def _persist_history_record(self, record: DrillRecord) -> None:
        """在主状态锁外串行持久化历史记录，避免阻塞轮询线程。"""
        if not self._persist_history:
            return
        with self._history_io_lock:
            try:
                self._history_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(record, ensure_ascii=False)
                with self._history_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                return

    def _record_history(self, record: DrillRecord) -> None:
        with self._lock:
            self._history.insert(0, record)
            if len(self._history) > _MAX_HISTORY:
                del self._history[_MAX_HISTORY:]
        self._persist_history_record(record)

    def get_lock_summary(self) -> tuple[bool, bool, int]:
        with self._lock:
            drill_runs = sum(
                1 for h in self._history if h["mode"] == "offline_drill"
            )
            return self._allow_network, self._allow_rated, drill_runs

    def get_airena_state(self) -> AirenaStatePayload:
        """返回 AiRENA 三级安全锁、脱敏 Key 状态、预检结果、活动任务与历史记录。"""
        strategies = self._data.build_strategy_options()
        data_isolated = self._data.is_data_isolated_from_git()
        with self._lock:
            pf_copy: AirenaPreflightResult | None = None
            if self._preflight_result is not None:
                pf = self._preflight_result
                pf_copy = {
                    "checked_at_utc": pf["checked_at_utc"],
                    "reachable": pf["reachable"],
                    "status_code": pf["status_code"],
                    "elapsed_ms": pf["elapsed_ms"],
                    "probed_url": pf["probed_url"],
                    "rules_version": pf["rules_version"],
                    "error": pf["error"],
                }
            active_snap = (
                self._active_job.to_snapshot()
                if self._active_job is not None
                else None
            )
            return {
                "ok": True,
                "locks": {
                    "allow_network": bool(self._allow_network),
                    "allow_rated": bool(self._allow_rated),
                },
                "api_base": self._api_base,
                "api_key_set": bool(self._memory_api_key),
                "api_key_masked": mask_api_key(self._memory_api_key),
                "data_dir": str((self._data.repo_root / "runs").as_posix()),
                "data_isolated": bool(data_isolated),
                "preflight": pf_copy,
                "active_job": active_snap,
                "strategies": strategies,
                "history": list(self._history),
            }

    def update_airena_locks(self, payload: dict[str, Any]) -> AirenaStatePayload:
        """更新三级安全锁与内存临时 Key（严禁落盘，严防 SSRF）。"""
        if not isinstance(payload, dict):
            raise ValueError("请求体必须为 JSON 对象")

        has_net = "allow_network" in payload
        has_rated = "allow_rated" in payload
        has_clear = "clear_key" in payload

        allow_net_val = (
            _require_bool(payload, "allow_network", False) if has_net else False
        )
        allow_rated_val = (
            _require_bool(payload, "allow_rated", False) if has_rated else False
        )
        clear_key_val = (
            _require_bool(payload, "clear_key", False) if has_clear else False
        )

        new_base: str | None = None
        if "api_base" in payload and payload["api_base"] is not None:
            new_base = validate_airena_api_base(
                str(payload["api_base"]),
                allow_local=self._allow_local_api_base,
                allowed_local_ports=self._allowed_local_ports,
            )

        with self._lock:
            if new_base is not None:
                self._api_base = new_base

            if clear_key_val:
                self._memory_api_key = ""
            elif "api_key" in payload and payload["api_key"] is not None:
                raw_key = str(payload["api_key"]).strip()
                if raw_key:
                    if "\n" in raw_key or "\r" in raw_key:
                        raise ValueError("api_key 不能包含换行符")
                    self._memory_api_key = raw_key

            if has_net:
                self._allow_network = allow_net_val
                if not self._allow_network:
                    self._allow_rated = False

            if has_rated:
                if allow_rated_val and not self._allow_network:
                    if not has_net:
                        raise ValueError(
                            "必须先开启联网安全锁（allow_network），才能开启排位锁（allow_rated）"
                        )
                    self._allow_rated = False
                else:
                    self._allow_rated = allow_rated_val

        return self.get_airena_state()

    def run_airena_preflight(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """联网预检 SV AiRENA 规则版本与接口连通性（绝不回显原始响应体，防读型 SSRF）。"""
        with self._lock:
            if not self._allow_network:
                raise ValueError(
                    "联网安全锁未开启（allow_network=false），请先开启联网安全锁后再执行预检"
                )
            base_url = validate_airena_api_base(
                self._api_base,
                allow_local=self._allow_local_api_base,
                allowed_local_ports=self._allowed_local_ports,
            )

        if requests is None:  # pragma: no cover
            raise RuntimeError("当前 Python 环境未安装 requests，无法执行联网预检")

        api_prefix = base_url if base_url.endswith("/api") else f"{base_url}/api"
        primary_url = f"{api_prefix}/rules-version"
        fallback_url = f"{api_prefix}/leaderboard?page=1&pageSize=1"
        headers = {
            "Accept": "application/json",
            "User-Agent": "svwb-studio-preflight/1.0",
        }

        t0 = time.perf_counter()
        probed_url = primary_url
        status_code: int | None = None
        reachable = False
        rules_version = ""
        error_msg = ""

        try:
            resp = requests.get(
                primary_url, headers=headers, timeout=10, allow_redirects=False
            )
            status_code = int(resp.status_code)
            if status_code == 404:
                probed_url = fallback_url
                resp = requests.get(
                    fallback_url, headers=headers, timeout=10, allow_redirects=False
                )
                status_code = int(resp.status_code)
            reachable = 200 <= status_code < 300
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    for k in (
                        "version",
                        "rulesVersion",
                        "rules_version",
                        "season",
                        "updatedAt",
                    ):
                        if parsed.get(k) is not None:
                            rules_version = self._redact(str(parsed[k]))[:64]
                            break
                    if not rules_version and "entries" in parsed:
                        rules_version = f"leaderboard_ok ({len(parsed.get('entries') or [])} entries)"
            except ValueError:
                pass
            if not reachable:
                error_msg = f"HTTP {status_code}"
        except Exception as exc:
            error_msg = self._redact(f"{type(exc).__name__}: {exc}")[:160]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        result: AirenaPreflightResult = {
            "checked_at_utc": _utc_now_iso(),
            "reachable": reachable,
            "status_code": status_code,
            "elapsed_ms": elapsed_ms,
            "probed_url": self._redact(probed_url),
            "rules_version": rules_version or ("ok" if reachable else ""),
            "error": error_msg,
        }
        with self._lock:
            self._preflight_result = result
        return {"ok": True, "preflight": result}

    def run_airena_drill(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """纯离线故障注入演练：严格校验参数类型并真实运行 ArenaStateBridge + ArenaLiveBot。"""
        body = payload if payload is not None else {}
        if not isinstance(body, dict):
            raise ValueError("请求体必须为 JSON 对象")

        strategy_raw = str(body.get("strategy") or "r_portal_af1950_s11").strip()
        inject_400 = _require_bool(body, "inject_400", True)
        inject_409 = _require_bool(body, "inject_409", True)
        inject_timeout = _require_bool(body, "inject_timeout", True)
        seed = _require_int_in_range(body, "seed", 20261229, _SEED_MIN, _SEED_MAX)

        strategy_id, deck_cards, class_id = self._data.resolve_strategy_deck(
            strategy_raw
        )
        bundle_path = (
            self._data.repo_root / "vendor" / "swb-core" / "data" / "bundle.json"
        )
        record = run_offline_fault_drill(
            bundle_path=bundle_path,
            strategy_id=strategy_id,
            deck_cards=deck_cards,
            class_id=class_id,
            seed=seed,
            inject_400=inject_400,
            inject_409=inject_409,
            inject_timeout=inject_timeout,
        )
        self._record_history(record)
        return {"ok": True, "record": record}

    def start_airena_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        """受三级安全锁严格门控的 SV AiRENA 后台实战任务启动器（锁外 Popen，密钥仅走 env）。"""
        if not isinstance(payload, dict):
            raise ValueError("请求体必须为 JSON 对象")

        mode = str(payload.get("mode") or "room").strip().lower()
        if mode not in ("room", "rated"):
            raise ValueError("mode 仅支持 room（房间对战）或 rated（排位匹配）")

        strategy_id, _, _ = self._data.resolve_strategy_deck(
            str(payload.get("strategy") or "r_portal_af1950_s11")
        )
        room_key = str(payload.get("room_key") or "").strip()
        confirm_text = str(payload.get("confirm_text") or "").strip()

        agent_index = _require_int_in_range(payload, "agent_index", 6, 0, 99)
        games = _require_int_in_range(payload, "games", 1, 1, 50)
        threads = _require_int_in_range(payload, "threads", 6, 1, 32)
        time_budget_ms = _require_int_in_range(
            payload, "time_budget_ms", 2000, 200, 10000
        )

        # 阶段 1：锁内仅做状态校验与启动占位，不执行磁盘或子进程 IO
        with self._lock:
            if not self._allow_network:
                raise ValueError(
                    "联网安全锁未开启（allow_network=false），禁止启动 AiRENA 实战任务"
                )
            if not self._memory_api_key:
                raise ValueError("尚未在内存中设置 API Key，禁止启动 AiRENA 实战任务")
            if mode == "room" and not room_key:
                raise ValueError("房间对战模式必须提供非空 room_key")
            if mode == "rated":
                if not self._allow_rated:
                    raise ValueError(
                        "排位安全锁未开启（allow_rated=false），禁止启动排位匹配"
                    )
                if confirm_text != "RATED":
                    raise ValueError("启动排位匹配必须手动输入确认口令 RATED")
            if self._starting_job or (
                self._active_job is not None
                and self._active_job.status in ("running", "stopping")
            ):
                raise ValueError(
                    "已有正在运行或正在中止的实战任务，请先等待完全停止后再启动新任务"
                )

            api_key_snapshot = self._memory_api_key
            base_url = validate_airena_api_base(
                self._api_base,
                allow_local=self._allow_local_api_base,
                allowed_local_ports=self._allowed_local_ports,
            )
            self._starting_job = True

        # 阶段 2：锁外准备输出目录并拉起子进程（密钥与房间口令仅经 env 注入）
        series_base_url = _strip_api_suffix(base_url)
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_jsonl = (
            self._data.repo_root
            / "logs"
            / f"studio_{mode}_{strategy_id}_{stamp}.jsonl"
        )

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "svwb_ai.arena.series",
            "--base-url",
            series_base_url,
            "--agent-index",
            str(agent_index),
            "--deck-id",
            strategy_id,
            "--games",
            str(games),
            "--threads",
            str(threads),
            "--out-jsonl",
            str(out_jsonl),
            "--time-budget-ms",
            str(time_budget_ms),
        ]

        child_env = dict(os.environ)
        child_env["SV_ARENA_API_KEY"] = api_key_snapshot
        if mode == "room":
            child_env["SV_ARENA_ROOM_KEY"] = room_key
        else:
            child_env.pop("SV_ARENA_ROOM_KEY", None)

        try:
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(self._data.repo_root),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            try:
                if self._job_guard is not None:
                    self._job_guard.assign_process(proc)
            except Exception:
                pass
        except Exception:
            with self._lock:
                self._starting_job = False
            raise

        started_at = _utc_now_iso()
        job_state = _ManagedJob(
            job_id=job_id,
            mode=mode,
            strategy=strategy_id,
            agent_index=agent_index,
            games=games,
            threads=threads,
            room_key_set=bool(room_key),
            started_at_utc=started_at,
            out_jsonl=out_jsonl.name,
            tail_logs=[
                f"[{started_at}] 已启动 {mode} 实战任务：{strategy_id} × {games} 局 (Agent #{agent_index}, 线程 {threads})"
            ],
        )

        with self._lock:
            self._active_proc = proc
            self._active_job = job_state
            self._starting_job = False
            job_snapshot = job_state.to_snapshot()

        watcher = threading.Thread(
            target=self._watch_job_process,
            args=(job_state, proc, api_key_snapshot, room_key),
            name=f"svwb-studio-{job_id}",
            daemon=True,
        )
        watcher.start()

        return {
            "ok": True,
            "active_job": job_snapshot,
            "state": self.get_airena_state(),
        }

    def _watch_job_process(
        self,
        job_state: _ManagedJob,
        proc: subprocess.Popen[str],
        secret_snapshot: str,
        room_key_snapshot: str,
    ) -> None:
        t0 = time.perf_counter()
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = self._redact(
                        raw_line.rstrip("\r\n"), secret_snapshot, room_key_snapshot
                    )
                    with self._lock:
                        job_state.tail_logs.append(line)
                        if len(job_state.tail_logs) > _MAX_TAIL_LOGS:
                            del job_state.tail_logs[
                                : len(job_state.tail_logs) - _MAX_TAIL_LOGS
                            ]
        finally:
            rc = proc.wait()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            finished_at = _utc_now_iso()
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None
                final_status: JobStatus = (
                    "stopped"
                    if job_state.stop_requested
                    else ("completed" if rc == 0 else "failed")
                )
                job_state.status = final_status
                job_state.finished_at_utc = finished_at
                job_state.exit_code = int(rc)
                history_rec: DrillRecord = {
                    "id": job_state.job_id,
                    "timestamp_utc": finished_at,
                    "mode": job_state.mode,
                    "strategy": job_state.strategy,
                    "seed": None,
                    "passed": final_status == "completed",
                    "elapsed_ms": elapsed_ms,
                    "checks": [],
                    "summary": (
                        f"实战任务 ({job_state.mode}) {final_status} · "
                        f"{job_state.strategy} × {job_state.games} 局 · exit={rc}"
                    ),
                }
            self._record_history(history_rec)

    @staticmethod
    def _escalate_kill_proc(
        proc: subprocess.Popen[str], timeout_s: float = 3.0
    ) -> None:
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except OSError:
                pass
        except OSError:
            pass

    def stop_airena_job(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """非阻塞安全中止正在运行的 AiRENA 实战任务子进程（超时强杀交由后台守护线程）。"""
        proc: subprocess.Popen[str] | None = None
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                proc = self._active_proc
                if self._active_job is not None:
                    self._active_job.stop_requested = True
                    self._active_job.status = "stopping"
                    self._active_job.tail_logs.append(
                        f"[{_utc_now_iso()}] 收到手动停止指令，正在异步终止任务…"
                    )

        stopped = False
        if proc is not None:
            stopped = True
            try:
                proc.terminate()
                killer = threading.Thread(
                    target=self._escalate_kill_proc,
                    args=(proc, 3.0),
                    name="svwb-studio-kill-escalator",
                    daemon=True,
                )
                killer.start()
            except OSError:
                pass

        return {
            "ok": True,
            "stopped": stopped,
            "state": self.get_airena_state(),
        }

    def shutdown(self, timeout_s: float = 3.0) -> None:
        """服务关闭 / 进程退出时同步回收活动子进程并释放 Win32 JobObject，严防孤儿残留。"""
        proc: subprocess.Popen[str] | None = None
        job_guard: WinJobGuard | None = None
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                proc = self._active_proc
                if self._active_job is not None:
                    self._active_job.stop_requested = True
                    self._active_job.status = "stopping"
            self._memory_api_key = ""
            job_guard = self._job_guard
            self._job_guard = None

        try:
            if proc is not None:
                try:
                    proc.terminate()
                    self._escalate_kill_proc(proc, timeout_s=timeout_s)
                except OSError:
                    pass
        finally:
            if job_guard is not None:
                try:
                    job_guard.close()
                except Exception:
                    pass
