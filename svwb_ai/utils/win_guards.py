"""Windows 进程树托管与单实例防并发守护（JobObject / Mutex / 动态窗口跟随 / 提权预检 / 中文错误翻译）。

在非 Windows 平台上全部提供安全降级桩实现，确保跨平台与无头单测稳定运行。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_ERROR_ALREADY_EXISTS = 183
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

# 常见 Win32 / NTSTATUS 错误码友好中文映射表
_WIN32_ERROR_CN: dict[int, str] = {
    0: "操作成功",
    2: "找不到指定文件或路径（ERROR_FILE_NOT_FOUND）",
    5: "访问被拒绝：目标进程权限高于当前进程，请以管理员身份运行或关闭高权限保护（ERROR_ACCESS_DENIED）",
    6: "进程句柄无效或目标客户端已关闭（ERROR_INVALID_HANDLE）",
    32: "文件正被其他进程占用，正在自动重试（ERROR_SHARING_VIOLATION）",
    87: "目标进程已退出或传入参数非法（ERROR_INVALID_PARAMETER）",
    183: "已存在同目录运行实例，请勿重复启动（ERROR_ALREADY_EXISTS）",
    299: "仅读取到部分内存页（目标正在切换场景或页已释放，ERROR_PARTIAL_COPY）",
    1400: "游戏窗口句柄已失效，正在重新搜索游戏窗口（ERROR_INVALID_WINDOW_HANDLE）",
    0xC0000022: "内核/安全层拒绝读取目标进程内存（STATUS_ACCESS_DENIED）",
    0xC0000005: "目标虚拟内存页不可读或已回收（STATUS_ACCESS_VIOLATION）",
    0xC000010A: "目标进程正在退出中（STATUS_PROCESS_IS_TERMINATING）",
}


def translate_win32_error_cn(err_code: int) -> str:
    """将 Win32 或 NTSTATUS 错误码翻译为通俗简体中文说明。"""
    code = int(err_code) & 0xFFFFFFFF
    if code in _WIN32_ERROR_CN:
        return _WIN32_ERROR_CN[code]
    if code & 0xC0000000 == 0xC0000000:
        return f"系统内核返回 NTSTATUS 异常 (0x{code:08X})，请检查目标客户端是否存活及权限是否匹配"
    return f"Windows 系统调用失败（错误码 {code} / 0x{code:X}）"


def check_elevation_preflight() -> dict[str, Any]:
    """检测当前进程是否具备管理员提权（TokenElevation），用于启动前预检提示。"""
    if sys.platform != "win32":
        return {
            "platform": sys.platform,
            "is_elevated": False,
            "can_read_elevated_target": False,
            "message_cn": "非 Windows 环境，跳过 TokenElevation 提权检查",
        }
    try:
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = ()
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        kernel32.CloseHandle.argtypes = (wt.HANDLE,)
        kernel32.CloseHandle.restype = wt.BOOL
        advapi32.OpenProcessToken.argtypes = (wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE))
        advapi32.OpenProcessToken.restype = wt.BOOL
        advapi32.GetTokenInformation.argtypes = (
            wt.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
        )
        advapi32.GetTokenInformation.restype = wt.BOOL
        token = wt.HANDLE()
        if not advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(),
            wt.DWORD(_TOKEN_QUERY),
            ctypes.byref(token),
        ):
            err = ctypes.get_last_error()
            return {
                "platform": "win32",
                "is_elevated": False,
                "can_read_elevated_target": False,
                "error_code": int(err),
                "message_cn": translate_win32_error_cn(err),
            }
        try:
            elev = wt.DWORD(0)
            ret_len = wt.DWORD(0)
            ok = advapi32.GetTokenInformation(
                token,
                _TOKEN_ELEVATION,
                ctypes.byref(elev),
                ctypes.sizeof(elev),
                ctypes.byref(ret_len),
            )
            is_elev = bool(ok and elev.value != 0)
            return {
                "platform": "win32",
                "is_elevated": is_elev,
                "can_read_elevated_target": is_elev,
                "message_cn": (
                    "当前已处于管理员提权态，可只读附着国服/国际服/MuMu 12 全端客户端"
                    if is_elev
                    else "当前为普通用户权限；若游戏或 MuMu 12 以管理员运行，建议同步以管理员身份启动本工具"
                ),
            }
        finally:
            kernel32.CloseHandle(token)
    except Exception as exc:  # pragma: no cover
        return {
            "platform": "win32",
            "is_elevated": False,
            "can_read_elevated_target": False,
            "message_cn": f"提权检测异常：{exc}",
        }


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount",
        "WriteOperationCount",
        "OtherOperationCount",
        "ReadTransferCount",
        "WriteTransferCount",
        "OtherTransferCount",
    )]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class WinJobGuard:
    """Win32 JobObject(KILL_ON_JOB_CLOSE) 守护：主进程意外退出时内核自动回收所有托管子进程。"""

    def __init__(self, name: str | None = None) -> None:
        self._handle: int | None = None
        self._assigned_pids: set[int] = set()
        self.name = name
        if sys.platform == "win32":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
                k32.CreateJobObjectW.restype = wt.HANDLE
                k32.SetInformationJobObject.argtypes = (wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD)
                k32.SetInformationJobObject.restype = wt.BOOL
                k32.CloseHandle.argtypes = (wt.HANDLE,)
                k32.CloseHandle.restype = wt.BOOL
                h = k32.CreateJobObjectW(None, name)
                if h:
                    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    if k32.SetInformationJobObject(
                        h,
                        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                        ctypes.byref(info),
                        ctypes.sizeof(info),
                    ):
                        self._handle = int(h)
                    else:
                        k32.CloseHandle(h)
            except Exception:
                self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    @property
    def assigned_pids(self) -> frozenset[int]:
        return frozenset(self._assigned_pids)

    def assign_pid(self, pid: int) -> bool:
        """将子进程 PID 绑定至当前 JobObject。"""
        pid_i = int(pid)
        if pid_i <= 0:
            return False
        if sys.platform != "win32" or not self._handle:
            self._assigned_pids.add(pid_i)
            return False
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        k32.OpenProcess.restype = wt.HANDLE
        k32.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
        k32.AssignProcessToJobObject.restype = wt.BOOL
        k32.CloseHandle.argtypes = (wt.HANDLE,)
        k32.CloseHandle.restype = wt.BOOL
        proc = k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid_i)
        if not proc:
            return False
        try:
            ok = bool(k32.AssignProcessToJobObject(wt.HANDLE(self._handle), proc))
            if ok:
                self._assigned_pids.add(pid_i)
            return ok
        finally:
            k32.CloseHandle(proc)

    def assign_process(self, proc: Any) -> bool:
        pid = getattr(proc, "pid", None)
        return self.assign_pid(int(pid)) if pid else False

    def close(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = (wt.HANDLE,)
                k32.CloseHandle.restype = wt.BOOL
                k32.CloseHandle(wt.HANDLE(self._handle))
            except Exception:
                pass
        self._handle = None

    def __enter__(self) -> WinJobGuard:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class SingleInstanceMutex:
    """基于目录哈希的单实例命名互斥锁（`Local\\SVWB_<DirHash>` / 可选 `Global\\`），阻止双开冲突。"""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        scope: str = "Local",
        tag: str = "advisor",
        lock_file: str | Path | None = None,
    ) -> None:
        resolved = str(Path(workspace_dir).resolve()).lower()
        digest = hashlib.sha256(f"{resolved}|{tag}".encode("utf-8")).hexdigest()[:16]
        prefix = "Global" if scope.lower() == "global" else "Local"
        self.mutex_name = f"{prefix}\\SVWB_{digest}"
        self.lock_file = Path(lock_file) if lock_file is not None else None
        self._handle: int | None = None
        self.acquired: bool = False
        self.already_running: bool = False
        self.last_error: int = 0

    def acquire(self) -> bool:
        if self.acquired:
            return True
        if sys.platform == "win32":
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateMutexW.argtypes = (ctypes.c_void_p, wt.BOOL, wt.LPCWSTR)
            k32.CreateMutexW.restype = wt.HANDLE
            k32.CloseHandle.argtypes = (wt.HANDLE,)
            k32.CloseHandle.restype = wt.BOOL
            h = k32.CreateMutexW(None, False, self.mutex_name)
            err = ctypes.get_last_error()
            if not h:
                # Global\ 返回 ERROR_ACCESS_DENIED(5) 表示已被更高权限实例持有，绝不静默降级放行双开
                if self.mutex_name.startswith("Global\\") and err == 5:
                    self.already_running = True
                    self.last_error = int(err)
                    return False
                self.last_error = int(err)
                return False
            self._handle = int(h)
            if err == _ERROR_ALREADY_EXISTS:
                self.already_running = True
                self.acquired = False
                k32.CloseHandle(wt.HANDLE(self._handle))
                self._handle = None
                return False
            self.acquired = True
        else:
            self.acquired = True

        if self.lock_file is not None:
            try:
                self.lock_file.parent.mkdir(parents=True, exist_ok=True)
                self.lock_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            except OSError:
                pass
        return True

    def release(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = (wt.HANDLE,)
                k32.CloseHandle.restype = wt.BOOL
                k32.CloseHandle(wt.HANDLE(self._handle))
            except Exception:
                pass
            self._handle = None
        if self.acquired and self.lock_file is not None:
            try:
                self.lock_file.unlink(missing_ok=True)
            except OSError:
                pass
        self.acquired = False

    def __enter__(self) -> SingleInstanceMutex:
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()


class WindowRectFollower:
    """500ms 动态窗口客户区坐标跟随器：实时检测游戏窗口移动/缩放并触发坐标映射器刷新。"""

    def __init__(
        self,
        get_rect_fn: Callable[[], tuple[int, int, int, int] | None],
        on_change: Callable[[tuple[int, int, int, int]], None],
        *,
        interval_sec: float = 0.5,
    ) -> None:
        self._get_rect = get_rect_fn
        self._on_change = on_change
        self._interval_sec = max(0.05, float(interval_sec))
        self._last_rect: tuple[int, int, int, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def last_rect(self) -> tuple[int, int, int, int] | None:
        return self._last_rect

    def poll_once(self) -> bool:
        rect = self._get_rect()
        if rect is None:
            return False
        norm = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if norm[2] < 16 or norm[3] < 9:
            return False
        if norm != self._last_rect:
            self._last_rect = norm
            self._on_change(norm)
            return True
        return False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="svwb-window-follower",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._stop.wait(self._interval_sec)

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


__all__ = [
    "SingleInstanceMutex",
    "WinJobGuard",
    "WindowRectFollower",
    "check_elevation_preflight",
    "translate_win32_error_cn",
]
