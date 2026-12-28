"""SVWB-AI 本机独立 Colab 训练守护脚本（不依赖 AI 对话窗口，支持断点续拉、SHA-256 验包与异常告警）。

使用示例：
  1. 连接本机 colab-monitor MCP Server，每 180 秒拉取远端 outbox 增量（默认绝不自动新建实例）：
     python tools/colab_guard.py \\
         --run-id r_witch_chimera2005_s11_20261228_abc123 \\
         --remote-outbox /content/svwb_outbox \\
         --local-dir ./colab_mirror \\
         --backend mcp \\
         --interval-sec 180

  2. 单次离线本地目录演练 / 校验（LocalDirColabBackend）：
     python tools/colab_guard.py \\
         --run-id demo_run \\
         --remote-outbox /content/svwb_outbox \\
         --local-dir ./colab_mirror \\
         --backend local \\
         --local-source ./fake_remote_root \\
         --once

安全护栏：
  - 默认 `auto_create_runtime=False`（未显式传 `--allow-auto-create` 绝不触发新建 Colab 实例）。
  - 远端退出码 2 会被识别为「正常完成但未过门禁」，仅同步报告并停止轮询，不误报崩溃、不死循环重跑。
  - 坏包/哈希不匹配会被拒收且绝不标记为已同步，修复或重传后下次轮询会自动重新拉取。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import collections
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

# 支持直接运行 `python tools/colab_guard.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from svwb_ai.colab_pipeline.orchestrator import (  # noqa: E402
    _ensure_strict_subpath,
    _validate_safe_segment,
    compute_file_sha256,
    verify_outbox_stage,
)

DEFAULT_MCP_CONFIG_PATH = (
    Path.home()
    / "AppData"
    / "Roaming"
    / "AGY Lab"
    / "gemini"
    / "config"
    / "plugins"
    / "colab-monitor"
    / "mcp_config.json"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp.name)
    try:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if not tmp.closed:
                tmp.close()
        except Exception:
            pass
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


class ColabGuardBackend(ABC):
    """可插拔 Colab 传输后端抽象协议。"""

    auto_create_runtime: bool = False

    @abstractmethod
    def list_dir(self, remote_dir: str) -> list[dict[str, Any]]:
        """列出远端目录的直接子项：每个元素含 `name`, `path`, `is_dir`。"""

    @abstractmethod
    def read_text(self, remote_path: str) -> str | None:
        """读取远端 UTF-8 文本文件；不存在返回 None。"""

    @abstractmethod
    def download_file(self, remote_path: str, local_path: Path) -> None:
        """下载单个远端文件到指定本地路径。"""

    @abstractmethod
    def is_process_alive(self, pid: int | None, run_id: str) -> bool | None:
        """探测远端训练进程存活状态：True 存活 / False 已死 / None 无法确定。"""

    @abstractmethod
    def get_runtime_status(self) -> dict[str, Any]:
        """只读查询远端实例状态（绝不隐式新建实例）。"""

    def close(self) -> None:
        """释放后端资源（可选）。"""

    def __enter__(self) -> ColabGuardBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class LocalDirColabBackend(ColabGuardBackend):
    """基于本地源目录的离线模拟后端，用于单测与断网/坏包/死进程故障演练。"""

    def __init__(
        self,
        source_root: Path | str,
        *,
        remote_prefix: str = "/content/svwb_outbox",
        alive_checker: Callable[[int | None, str], bool | None] | None = None,
        transport_hook: Callable[[str, str], None] | None = None,
        auto_create_runtime: bool = False,
    ) -> None:
        self.source_root = Path(source_root).resolve()
        self.remote_prefix = str(remote_prefix).rstrip("/") or "/"
        self._alive_checker = alive_checker
        self._transport_hook = transport_hook
        self.auto_create_runtime = bool(auto_create_runtime)
        self.download_calls: list[tuple[str, str]] = []
        self.create_runtime_calls: int = 0

    def _resolve_local(self, remote_path: str) -> Path:
        raw = str(remote_path).replace("\\", "/").strip()
        prefix = self.remote_prefix
        if prefix != "/" and (raw == prefix or raw.startswith(prefix + "/")):
            rel = raw[len(prefix) :].lstrip("/")
        else:
            rel = raw.lstrip("/")
        candidate = (self.source_root / rel).resolve() if rel else self.source_root
        if self.source_root not in candidate.parents and candidate != self.source_root:
            raise ValueError(f"远端模拟路径越界：{remote_path!r}")
        return candidate

    def _hook(self, op: str, path: str) -> None:
        if self._transport_hook is not None:
            self._transport_hook(op, path)

    def list_dir(self, remote_dir: str) -> list[dict[str, Any]]:
        self._hook("list_dir", remote_dir)
        local_dir = self._resolve_local(remote_dir)
        if not local_dir.is_dir():
            return []
        base_remote = str(remote_dir).rstrip("/")
        entries: list[dict[str, Any]] = []
        for child in sorted(local_dir.iterdir(), key=lambda p: p.name):
            entries.append(
                {
                    "name": child.name,
                    "path": f"{base_remote}/{child.name}" if base_remote else child.name,
                    "is_dir": child.is_dir(),
                }
            )
        return entries

    def read_text(self, remote_path: str) -> str | None:
        self._hook("read_text", remote_path)
        local_file = self._resolve_local(remote_path)
        if not local_file.is_file():
            return None
        return local_file.read_text(encoding="utf-8")

    def download_file(self, remote_path: str, local_path: Path) -> None:
        self._hook("download_file", remote_path)
        src = self._resolve_local(remote_path)
        if not src.is_file():
            raise FileNotFoundError(f"远端文件不存在：{remote_path} (local={src})")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)
        self.download_calls.append((remote_path, str(local_path)))

    def is_process_alive(self, pid: int | None, run_id: str) -> bool | None:
        self._hook("is_process_alive", run_id)
        if self._alive_checker is not None:
            return self._alive_checker(pid, run_id)
        return None

    def get_runtime_status(self) -> dict[str, Any]:
        self._hook("get_runtime_status", "")
        return {
            "backend": "local",
            "source_root": str(self.source_root),
            "auto_create_runtime": self.auto_create_runtime,
        }


class McpStdioColabBackend(ColabGuardBackend):
    """基于 Python 标准库 subprocess + JSON-RPC 2.0 stdio 对接本机 colab-monitor MCP Server。"""

    def __init__(
        self,
        *,
        mcp_config_path: Path | str = DEFAULT_MCP_CONFIG_PATH,
        plugin_root: Path | str | None = None,
        data_dir: Path | str | None = None,
        account: str = "",
        session: str = "",
        auto_create_runtime: bool = False,
        timeout_sec: float = 90.0,
    ) -> None:
        self.mcp_config_path = Path(mcp_config_path)
        self.plugin_root = Path(plugin_root) if plugin_root is not None else self.mcp_config_path.parent
        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else (self.plugin_root.parent.parent / "plugin_data" / self.plugin_root.name)
        )
        self.account = str(account or "")
        self.session = str(session or "")
        self.auto_create_runtime = bool(auto_create_runtime)
        self.timeout_sec = float(timeout_sec)

        self._proc: subprocess.Popen[str] | None = None
        self._rpc_id: int = 0
        self._initialized: bool = False
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=50)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def _start_io_threads(self, proc: subprocess.Popen[str]) -> None:
        stdout_q: queue.Queue[str | None] = queue.Queue()
        stderr_buf: collections.deque[str] = collections.deque(maxlen=50)
        self._stdout_queue = stdout_q
        self._stderr_tail = stderr_buf

        def _drain_stdout() -> None:
            stream = proc.stdout
            if stream is None:
                stdout_q.put(None)
                return
            try:
                for line in iter(stream.readline, ""):
                    stdout_q.put(line)
            except Exception:
                pass
            finally:
                stdout_q.put(None)

        def _drain_stderr() -> None:
            stream = proc.stderr
            if stream is None:
                return
            try:
                for line in iter(stream.readline, ""):
                    stderr_buf.append(line.rstrip("\r\n"))
            except Exception:
                pass

        self._stdout_thread = threading.Thread(
            target=_drain_stdout,
            name="colab-mcp-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=_drain_stderr,
            name="colab-mcp-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _build_server_command(self) -> list[str]:
        if not self.mcp_config_path.is_file():
            raise FileNotFoundError(f"未找到 colab-monitor MCP 配置文件：{self.mcp_config_path}")
        raw = json.loads(self.mcp_config_path.read_text(encoding="utf-8"))
        srv = (raw.get("mcpServers") or {}).get("colab")
        if not isinstance(srv, dict):
            raise ValueError(f"mcp_config.json 缺少 mcpServers.colab 定义：{self.mcp_config_path}")
        cmd = str(srv.get("command", "")).strip()
        raw_args = srv.get("args") or []
        expanded = [
            str(a)
            .replace("${PLUGIN_ROOT}", str(self.plugin_root))
            .replace("${PLUGIN_DATA}", str(self.data_dir))
            for a in raw_args
        ]
        return [cmd, *expanded]

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._initialized:
            return
        self.close()
        cmd = self._build_server_command()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._start_io_threads(self._proc)
        self._send_rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "svwb-colab-guard", "version": "1.0.0"},
            },
        )
        self._send_notification("notifications/initialized", {})
        self._initialized = True

    def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _send_rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("colab-monitor MCP Server 未启动")
        self._rpc_id += 1
        req_id = self._rpc_id
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            self.close()
            raise RuntimeError(f"写入 MCP stdin 失败 ({method}): {exc}") from exc

        deadline = time.monotonic() + self.timeout_sec
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError(f"MCP RPC 超时 ({method}, >{self.timeout_sec:.2f}s)")
            try:
                line = self._stdout_queue.get(timeout=max(0.05, remaining))
            except queue.Empty:
                if time.monotonic() >= deadline:
                    self.close()
                    raise TimeoutError(f"MCP RPC 超时 ({method}, >{self.timeout_sec:.2f}s)")
                continue
            if line is None:
                stderr_tail = "\n".join(self._stderr_tail)[-500:]
                self.close()
                raise RuntimeError(f"colab-monitor MCP Server 提前退出：{stderr_tail}")
            line = line.strip()
            if not line:
                continue
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue
            if resp.get("id") != req_id:
                continue
            if "error" in resp and resp["error"] is not None:
                raise RuntimeError(f"MCP RPC 错误 ({method}): {resp['error']}")
            return dict(resp.get("result") or {})

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        # 严格禁止默认自动新建实例
        if tool_name == "create_colab_runtime" and not self.auto_create_runtime:
            raise PermissionError("默认禁止自动新建 Colab 实例（需显式开启 allow_auto_create）")
        safe_args = dict(arguments)
        if tool_name == "run_colab_shell" and not self.auto_create_runtime:
            safe_args["auto_create"] = False
        if self.account and "account" not in safe_args:
            safe_args["account"] = self.account
        if self.session and "session" not in safe_args and tool_name != "get_colab_status":
            safe_args["session"] = self.session

        self._ensure_started()
        result = self._send_rpc("tools/call", {"name": tool_name, "arguments": safe_args})
        if result.get("isError"):
            raise RuntimeError(f"MCP 工具调用失败 ({tool_name}): {result}")
        chunks = result.get("content") or []
        texts = [str(c.get("text", "")) for c in chunks if isinstance(c, dict) and c.get("type") == "text"]
        return "\n".join(texts)

    def list_dir(self, remote_dir: str) -> list[dict[str, Any]]:
        py_snippet = (
            "import json, os, sys; p = sys.argv[1]; "
            "out = [] if not os.path.isdir(p) else "
            "[{'name': e.name, 'path': os.path.join(p, e.name), 'is_dir': e.is_dir()} "
            "for e in sorted(os.scandir(p), key=lambda x: x.name)]; "
            "print(json.dumps(out))"
        )
        cmd = f"python3 -c {shlex.quote(py_snippet)} {shlex.quote(remote_dir)}"
        out = self.call_tool("run_colab_shell", {"command": cmd, "auto_create": self.auto_create_runtime})
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, list):
                        return parsed
                except json.JSONDecodeError:
                    continue
        return []

    def read_text(self, remote_path: str) -> str | None:
        with tempfile.TemporaryDirectory(prefix="svwb_guard_read_") as td:
            tmp_dst = Path(td) / Path(remote_path).name
            try:
                self.download_file(remote_path, tmp_dst)
            except Exception:
                return None
            if not tmp_dst.is_file():
                return None
            return tmp_dst.read_text(encoding="utf-8")

    def download_file(self, remote_path: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.call_tool(
            "colab_download_file",
            {"remote_path": str(remote_path), "local_path": str(local_path.resolve())},
        )
        if not local_path.is_file():
            raise FileNotFoundError(f"colab_download_file 执行后未在本地生成文件：{local_path}")

    def is_process_alive(self, pid: int | None, run_id: str) -> bool | None:
        if pid is None:
            return None
        cmd = f"kill -0 {int(pid)} 2>/dev/null && echo ALIVE || echo DEAD"
        try:
            out = self.call_tool("run_colab_shell", {"command": cmd, "auto_create": self.auto_create_runtime})
        except Exception:
            return None
        tokens = [line.strip() for line in out.splitlines() if line.strip()]
        if "ALIVE" in tokens:
            return True
        if "DEAD" in tokens:
            return False
        return None

    def get_runtime_status(self) -> dict[str, Any]:
        text = self.call_tool("get_colab_status", {})
        return {"backend": "mcp", "raw": text, "auto_create_runtime": self.auto_create_runtime}

    def close(self) -> None:
        proc = self._proc
        stdout_thread = self._stdout_thread
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._initialized = False
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            for th in (stdout_thread, stderr_thread):
                if th is not None and th.is_alive():
                    th.join(timeout=0.5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


@dataclass
class SyncResult:
    """单次守护同步结果摘要。"""

    run_id: str
    downloaded_stages: list[str] = field(default_factory=list)
    skipped_stages: list[str] = field(default_factory=list)
    rejected_stages: list[str] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    remote_status: str = "running"
    remote_exit_code: int | None = None
    transport_error: str | None = None


class ColabGuard:
    """本机独立守护器：增量拉取 outbox、SHA-256 验包、幂等去重、死进程与心跳告警。"""

    def __init__(
        self,
        backend: ColabGuardBackend,
        *,
        run_id: str,
        remote_outbox: str = "/content/svwb_outbox",
        local_dir: Path | str,
        heartbeat_timeout_sec: float = 600.0,
        allow_auto_create: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.backend = backend
        self.backend.auto_create_runtime = bool(allow_auto_create)
        self.run_id = _validate_safe_segment(str(run_id).strip(), "run_id")
        self.remote_outbox = str(remote_outbox).rstrip("/")
        self.local_dir = Path(local_dir).resolve()
        self.incoming_dir = self.local_dir / "incoming"
        self.mirror_dir = self.local_dir / "mirror"
        self.state_path = self.local_dir / "guard_state.json"
        self.alerts_path = self.local_dir / "alerts.jsonl"
        self.heartbeat_timeout_sec = float(heartbeat_timeout_sec)
        self.allow_auto_create = bool(allow_auto_create)
        self._clock = clock or time.time

        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.setdefault("run_id", self.run_id)
                    raw.setdefault("synced_stages", {})
                    raw.setdefault("last_sync_utc", None)
                    raw.setdefault("remote_status", "unknown")
                    raw.setdefault("remote_exit_code", None)
                    return raw
            except Exception:
                pass
        return {
            "version": 1,
            "run_id": self.run_id,
            "synced_stages": {},
            "last_sync_utc": None,
            "remote_status": "unknown",
            "remote_exit_code": None,
        }

    def _save_state(self) -> None:
        self.state["last_sync_utc"] = _utc_now_iso()
        _atomic_write_json(self.state_path, self.state)

    def _emit_alert(
        self,
        result: SyncResult,
        *,
        level: str,
        event: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        rec = {
            "timestamp_utc": _utc_now_iso(),
            "run_id": self.run_id,
            "level": level,
            "event": event,
            "message": message,
            "details": details or {},
        }
        result.alerts.append(rec)
        _append_jsonl(self.alerts_path, rec)
        print(f"[colab_guard][{level.upper()}][{event}] {message}", flush=True)

    def _is_already_synced_intact(self, stage_key: str, remote_manifest_sha: str, deck_id: str, stage: str) -> bool:
        _validate_safe_segment(deck_id, "deck_id")
        _validate_safe_segment(stage, "stage")
        recorded = self.state.get("synced_stages", {}).get(stage_key)
        if not isinstance(recorded, dict):
            return False
        if str(recorded.get("manifest_sha256", "")).lower() != remote_manifest_sha.lower():
            return False
        local_stage_dir = _ensure_strict_subpath(
            self.mirror_dir, self.mirror_dir / self.run_id / deck_id / stage, "local_stage_dir"
        )
        if not (local_stage_dir / "COMPLETED.json").is_file():
            return False
        try:
            verified = verify_outbox_stage(
                local_stage_dir,
                expected_run_id=self.run_id,
                expected_deck_id=deck_id,
                expected_stage=stage,
            )
            return verified["manifest_sha256"].lower() == remote_manifest_sha.lower()
        except Exception:
            return False

    def _inspect_heartbeat(self, run_remote_dir: str, result: SyncResult) -> None:
        hb_raw = self.backend.read_text(f"{run_remote_dir}/heartbeat.json")
        if hb_raw is None:
            result.remote_status = "no_heartbeat"
            return
        try:
            hb = json.loads(hb_raw)
            if not isinstance(hb, dict):
                raise ValueError("heartbeat.json 不是对象")
        except Exception as exc:
            self._emit_alert(
                result,
                level="warning",
                event="heartbeat_corrupted",
                message=f"无法解析远端 heartbeat.json: {exc}",
            )
            return

        done = bool(hb.get("done", False))
        exit_code = hb.get("exit_code")
        result.remote_exit_code = int(exit_code) if exit_code is not None else None

        if done:
            if result.remote_exit_code == 0:
                result.remote_status = "completed_passed"
            elif result.remote_exit_code == 2:
                # 退出码 2 是正常完成但未过门禁，绝不误判崩溃或重跑
                result.remote_status = "completed_gate_failed"
            else:
                result.remote_status = "completed_error"
                self._emit_alert(
                    result,
                    level="error",
                    event="remote_run_failed",
                    message=f"远端训练异常结束（exit_code={result.remote_exit_code}），请人工排查后决定是否续跑",
                    details={"failed_decks": hb.get("failed_decks", {})},
                )
        else:
            result.remote_status = "running"
            updated_epoch = hb.get("updated_at_epoch")
            now_ts = float(self._clock())
            if updated_epoch is not None and (now_ts - float(updated_epoch)) > self.heartbeat_timeout_sec:
                age_sec = round(now_ts - float(updated_epoch), 1)
                self._emit_alert(
                    result,
                    level="error",
                    event="heartbeat_stale",
                    message=f"远端心跳已超时 {age_sec}s（阈值 {self.heartbeat_timeout_sec:.0f}s），可能已被回收或卡死",
                    details={"age_sec": age_sec, "current_deck": hb.get("current_deck"), "current_stage": hb.get("current_stage")},
                )

            pid_raw = hb.get("pid")
            pid = int(pid_raw) if pid_raw is not None else None
            alive = self.backend.is_process_alive(pid, self.run_id)
            if alive is False:
                self._emit_alert(
                    result,
                    level="error",
                    event="remote_process_dead",
                    message=f"检测到远端训练进程 (pid={pid}) 已死亡且任务未完成（未自动新建实例）",
                    details={"pid": pid, "current_deck": hb.get("current_deck"), "current_stage": hb.get("current_stage")},
                )

        self.state["remote_status"] = result.remote_status
        self.state["remote_exit_code"] = result.remote_exit_code

    def _sync_single_stage(
        self,
        deck_id: str,
        stage: str,
        remote_stage_dir: str,
        result: SyncResult,
    ) -> None:
        try:
            safe_deck_id = _validate_safe_segment(deck_id, "deck_id")
            safe_stage = _validate_safe_segment(stage, "stage")
        except ValueError as exc:
            stage_key = f"{deck_id}/{stage}"
            result.rejected_stages.append(stage_key)
            self._emit_alert(
                result,
                level="error",
                event="unsafe_remote_entry_rejected",
                message=f"拦截非法远端阶段标识 {stage_key!r}：{exc}",
                details={"deck_id": deck_id, "stage": stage},
            )
            return

        stage_key = f"{safe_deck_id}/{safe_stage}"
        completed_text = self.backend.read_text(f"{remote_stage_dir}/COMPLETED.json")
        if completed_text is None:
            return
        try:
            completed_meta = json.loads(completed_text)
            remote_manifest_sha = str(completed_meta.get("manifest_sha256", "")).strip().lower()
            if not remote_manifest_sha:
                raise ValueError("COMPLETED.json 缺少 manifest_sha256")
        except Exception as exc:
            result.rejected_stages.append(stage_key)
            self._emit_alert(
                result,
                level="error",
                event="corrupted_stage_rejected",
                message=f"阶段 {stage_key} 的 COMPLETED.json 损坏，已拒收：{exc}",
                details={"stage_key": stage_key},
            )
            return

        if self._is_already_synced_intact(stage_key, remote_manifest_sha, safe_deck_id, safe_stage):
            result.skipped_stages.append(stage_key)
            return

        # 下载到独立暂存区 incoming/
        inc_stage_dir = _ensure_strict_subpath(
            self.incoming_dir,
            self.incoming_dir / self.run_id / safe_deck_id / safe_stage,
            "inc_stage_dir",
        )
        if inc_stage_dir.exists():
            shutil.rmtree(inc_stage_dir)
        inc_stage_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.backend.download_file(f"{remote_stage_dir}/COMPLETED.json", inc_stage_dir / "COMPLETED.json")
            self.backend.download_file(f"{remote_stage_dir}/manifest.json", inc_stage_dir / "manifest.json")
            manifest = json.loads((inc_stage_dir / "manifest.json").read_text(encoding="utf-8"))
            files = manifest.get("files")
            if not isinstance(files, list) or not files:
                raise ValueError("manifest.json 缺少 files 列表")
            for item in files:
                rel = str(item.get("path", "")).strip()
                if (
                    not rel
                    or "\x00" in rel
                    or "\\" in rel
                    or ":" in rel
                    or rel.startswith("/")
                    or ".." in Path(rel).parts
                ):
                    raise ValueError(f"manifest.json 包含非法路径：{rel!r}")
                dst_f = _ensure_strict_subpath(inc_stage_dir, inc_stage_dir / rel, "download_target")
                self.backend.download_file(f"{remote_stage_dir}/{rel}", dst_f)

            verified = verify_outbox_stage(
                inc_stage_dir,
                expected_run_id=self.run_id,
                expected_deck_id=safe_deck_id,
                expected_stage=safe_stage,
            )
        except Exception as exc:
            _ensure_strict_subpath(self.incoming_dir, inc_stage_dir, "inc_stage_dir")
            shutil.rmtree(inc_stage_dir, ignore_errors=True)
            result.rejected_stages.append(stage_key)
            self._emit_alert(
                result,
                level="error",
                event="corrupted_stage_rejected",
                message=f"阶段 {stage_key} 校验失败已拒收（未记入已同步，下次可重拉）：{exc}",
                details={"stage_key": stage_key},
            )
            return

        # 校验全部通过 -> 原子切换进本地 mirror/
        dst_stage_dir = _ensure_strict_subpath(
            self.mirror_dir,
            self.mirror_dir / self.run_id / safe_deck_id / safe_stage,
            "dst_stage_dir",
        )
        dst_stage_dir.parent.mkdir(parents=True, exist_ok=True)
        swap_tmp = _ensure_strict_subpath(
            self.mirror_dir,
            dst_stage_dir.with_name(f".{safe_stage}.swap.{os.getpid()}"),
            "swap_tmp",
        )
        if swap_tmp.exists():
            shutil.rmtree(swap_tmp)
        shutil.copytree(inc_stage_dir, swap_tmp)
        if dst_stage_dir.exists():
            shutil.rmtree(dst_stage_dir)
        os.replace(swap_tmp, dst_stage_dir)
        _ensure_strict_subpath(self.incoming_dir, inc_stage_dir, "inc_stage_dir")
        shutil.rmtree(inc_stage_dir, ignore_errors=True)

        self.state["synced_stages"][stage_key] = {
            "manifest_sha256": verified["manifest_sha256"],
            "status": verified["completed"].get("status", "completed"),
            "synced_at_utc": _utc_now_iso(),
            "local_dir": str(dst_stage_dir),
        }
        self._save_state()
        result.downloaded_stages.append(stage_key)

    def sync_once(self) -> SyncResult:
        """执行一轮增量扫描、下载、校验与心跳检测（断网异常不破坏本地状态，可自动续拉）。"""
        result = SyncResult(run_id=self.run_id)
        run_remote_dir = f"{self.remote_outbox}/{self.run_id}"
        try:
            self._inspect_heartbeat(run_remote_dir, result)
            deck_entries = self.backend.list_dir(run_remote_dir)
            for deck_item in deck_entries:
                if not deck_item.get("is_dir"):
                    continue
                raw_deck_id = str(deck_item.get("name", ""))
                if not raw_deck_id:
                    continue
                if re.fullmatch(r"_[A-Za-z0-9._-]+", raw_deck_id) and ".." not in raw_deck_id:
                    continue
                try:
                    deck_id = _validate_safe_segment(raw_deck_id, "deck_id")
                except ValueError as exc:
                    result.rejected_stages.append(raw_deck_id)
                    self._emit_alert(
                        result,
                        level="error",
                        event="unsafe_remote_entry_rejected",
                        message=f"拦截非法远端卡组目录名 {raw_deck_id!r}：{exc}",
                        details={"deck_id": raw_deck_id},
                    )
                    continue
                deck_remote = f"{run_remote_dir}/{deck_id}"
                stage_entries = self.backend.list_dir(deck_remote)
                for stage_item in stage_entries:
                    if not stage_item.get("is_dir"):
                        continue
                    raw_stage = str(stage_item.get("name", ""))
                    if not raw_stage:
                        continue
                    try:
                        stage = _validate_safe_segment(raw_stage, "stage")
                    except ValueError as exc:
                        stage_key = f"{deck_id}/{raw_stage}"
                        result.rejected_stages.append(stage_key)
                        self._emit_alert(
                            result,
                            level="error",
                            event="unsafe_remote_entry_rejected",
                            message=f"拦截非法远端阶段目录名 {stage_key!r}：{exc}",
                            details={"deck_id": deck_id, "stage": raw_stage},
                        )
                        continue
                    self._sync_single_stage(deck_id, stage, f"{deck_remote}/{stage}", result)
            self._save_state()
        except Exception as exc:
            result.transport_error = f"{type(exc).__name__}: {exc}"
            self._emit_alert(
                result,
                level="warning",
                event="sync_transport_error",
                message=f"同步通信中断（本地状态已保留，待网络恢复自动续拉）：{result.transport_error}",
            )
            self._save_state()
        return result

    def run_loop(
        self,
        *,
        interval_sec: float = 180.0,
        max_iterations: int | None = None,
        stop_when_done: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[SyncResult]:
        """按固定间隔（建议 180~300 秒）持续守护同步，远端进入终态（退出码 0/1/2）后自动停止。"""
        history: list[SyncResult] = []
        iteration = 0
        while max_iterations is None or iteration < int(max_iterations):
            iteration += 1
            res = self.sync_once()
            history.append(res)
            if stop_when_done and res.remote_status in (
                "completed_passed",
                "completed_gate_failed",
                "completed_error",
            ):
                break
            if max_iterations is not None and iteration >= int(max_iterations):
                break
            sleep_fn(max(0.0, float(interval_sec)))
        return history


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SVWB-AI 本机独立 Colab 训练守护脚本："
            "增量拉取远端 outbox、SHA-256 验包、断网续拉与死进程告警（默认严禁自动新建实例）。"
        )
    )
    parser.add_argument("--run-id", required=True, help="待监控的训练任务 run_id")
    parser.add_argument(
        "--remote-outbox",
        default="/content/svwb_outbox",
        help="远端 Colab outbox 根目录（默认 /content/svwb_outbox）",
    )
    parser.add_argument(
        "--local-dir",
        required=True,
        help="本地守护镜像与状态落盘目录（含 incoming/、mirror/、guard_state.json、alerts.jsonl）",
    )
    parser.add_argument(
        "--backend",
        choices=("mcp", "local"),
        default="mcp",
        help="传输后端：mcp（本机 colab-monitor stdio MCP）或 local（本地目录模拟）",
    )
    parser.add_argument(
        "--local-source",
        default=None,
        help="当 --backend=local 时，模拟远端 outbox 的本地源目录路径",
    )
    parser.add_argument(
        "--mcp-config",
        default=str(DEFAULT_MCP_CONFIG_PATH),
        help="colab-monitor 插件 mcp_config.json 路径",
    )
    parser.add_argument("--account", default="", help="可选：colab-monitor 指定账号")
    parser.add_argument("--session", default="", help="可选：colab-monitor 指定会话")
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=180.0,
        help="轮询间隔秒数（建议 180~300，默认 180）",
    )
    parser.add_argument(
        "--heartbeat-timeout-sec",
        type=float,
        default=600.0,
        help="远端心跳超时告警阈值（秒，默认 600）",
    )
    parser.add_argument("--once", action="store_true", help="仅执行一轮同步后退出")
    parser.add_argument(
        "--allow-auto-create",
        action="store_true",
        default=False,
        help="显式授权允许自动新建实例（默认关闭，强烈建议保持关闭）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.backend == "local":
        if not args.local_source:
            parser.error("--backend local 必须同时指定 --local-source")
        backend: ColabGuardBackend = LocalDirColabBackend(
            source_root=Path(args.local_source),
            remote_prefix=args.remote_outbox,
            auto_create_runtime=bool(args.allow_auto_create),
        )
    else:
        backend = McpStdioColabBackend(
            mcp_config_path=Path(args.mcp_config),
            account=args.account,
            session=args.session,
            auto_create_runtime=bool(args.allow_auto_create),
        )

    with backend:
        guard = ColabGuard(
            backend,
            run_id=args.run_id,
            remote_outbox=args.remote_outbox,
            local_dir=Path(args.local_dir),
            heartbeat_timeout_sec=float(args.heartbeat_timeout_sec),
            allow_auto_create=bool(args.allow_auto_create),
        )
        if args.once:
            res = guard.sync_once()
            print(json.dumps(asdict(res), ensure_ascii=False, indent=2), flush=True)
            return 0 if res.transport_error is None else 1

        history = guard.run_loop(interval_sec=float(args.interval_sec))
        last = history[-1] if history else SyncResult(run_id=args.run_id)
        print(json.dumps(asdict(last), ensure_ascii=False, indent=2), flush=True)
        return 0 if last.remote_status in ("completed_passed", "completed_gate_failed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
