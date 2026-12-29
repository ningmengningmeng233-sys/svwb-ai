"""可选默认关闭的安全后台交互模式（Alpha=0 隐藏渲染 + PrintWindow + PostMessage + 黑屏自动回退 + 父进程看门狗）。

设计硬约束：
1. 默认严格关闭（`enabled=False`），必须显式开启；
2. 全部 Win64 User32/GDI32/Kernel32 调用严格声明 64 位 `argtypes`/`restype`，杜绝高位句柄溢出崩溃；
3. 开启前保存窗口原始 `GWL_EXSTYLE` 并启动零轮询 `WaitForSingleObject(INFINITE)` 独立恢复看门狗：主进程异常退出后 100ms 内内核即时唤醒复原窗口可见性与 `SWP_FRAMECHANGED`；
4. 后台截帧连续出现黑屏（`mean_luma < 2.0` 连续 >= 3 帧）或触发 F12 急停/关闭时，立刻恢复 `Alpha=255` 与原始 `GWL_EXSTYLE`。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from dataclasses import dataclass
import os
import subprocess
import sys
from typing import Any, Protocol

import numpy as np

_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_LWA_ALPHA = 0x00000002
_PW_RENDERFULLCONTENT = 0x00000002
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_RBUTTONDOWN = 0x0204
_WM_RBUTTONUP = 0x0205
_MK_LBUTTON = 0x0001
_MK_RBUTTON = 0x0002


def _make_lparam(x: int, y: int) -> int:
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


@dataclass
class BackgroundModeConfig:
    """后台静默模式安全配置（默认严格关闭）。"""

    enabled: bool = False
    black_screen_luma_threshold: float = 2.0
    max_consecutive_black_frames: int = 3
    spawn_parent_watchdog: bool = True
    watchdog_poll_ms: int = 50


class Win32WindowApi(Protocol):
    """可替换 Win32 窗口 API 抽象层，方便无头单元测试覆盖全部状态转移与回滚逻辑。"""

    def get_exstyle(self, hwnd: int) -> int: ...
    def set_exstyle(self, hwnd: int, exstyle: int) -> bool: ...
    def set_layered_alpha(self, hwnd: int, alpha: int) -> bool: ...
    def post_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool: ...
    def capture_window_rgb(self, hwnd: int) -> np.ndarray | None: ...


class RealWin32WindowApi:
    """严格声明 64 位 ctypes 签名的真实 Win32 User32/GDI32 窗口后台操作实现（零 DLL 注入）。"""

    def __init__(self) -> None:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        g32 = ctypes.WinDLL("gdi32", use_last_error=True)

        u32.GetWindowLongPtrW.argtypes = (wt.HWND, ctypes.c_int)
        u32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        u32.SetWindowLongPtrW.argtypes = (wt.HWND, ctypes.c_int, ctypes.c_ssize_t)
        u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        u32.SetLayeredWindowAttributes.argtypes = (wt.HWND, wt.COLORREF, wt.BYTE, wt.DWORD)
        u32.SetLayeredWindowAttributes.restype = wt.BOOL
        u32.SetWindowPos.argtypes = (wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT)
        u32.SetWindowPos.restype = wt.BOOL
        u32.PostMessageW.argtypes = (wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        u32.PostMessageW.restype = wt.BOOL
        u32.GetClientRect.argtypes = (wt.HWND, ctypes.POINTER(wt.RECT))
        u32.GetClientRect.restype = wt.BOOL
        u32.GetDC.argtypes = (wt.HWND,)
        u32.GetDC.restype = wt.HDC
        u32.ReleaseDC.argtypes = (wt.HWND, wt.HDC)
        u32.ReleaseDC.restype = ctypes.c_int
        u32.PrintWindow.argtypes = (wt.HWND, wt.HDC, wt.UINT)
        u32.PrintWindow.restype = wt.BOOL

        g32.CreateCompatibleDC.argtypes = (wt.HDC,)
        g32.CreateCompatibleDC.restype = wt.HDC
        g32.CreateCompatibleBitmap.argtypes = (wt.HDC, ctypes.c_int, ctypes.c_int)
        g32.CreateCompatibleBitmap.restype = wt.HBITMAP
        g32.SelectObject.argtypes = (wt.HDC, wt.HGDIOBJ)
        g32.SelectObject.restype = wt.HGDIOBJ
        g32.DeleteObject.argtypes = (wt.HGDIOBJ,)
        g32.DeleteObject.restype = wt.BOOL
        g32.DeleteDC.argtypes = (wt.HDC,)
        g32.DeleteDC.restype = wt.BOOL
        g32.GetDIBits.argtypes = (
            wt.HDC,
            wt.HBITMAP,
            wt.UINT,
            wt.UINT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wt.UINT,
        )
        g32.GetDIBits.restype = ctypes.c_int

        self._user32 = u32
        self._gdi32 = g32

    def get_exstyle(self, hwnd: int) -> int:
        return int(self._user32.GetWindowLongPtrW(wt.HWND(int(hwnd)), _GWL_EXSTYLE))

    def set_exstyle(self, hwnd: int, exstyle: int) -> bool:
        ctypes.set_last_error(0)
        prev = int(self._user32.SetWindowLongPtrW(wt.HWND(int(hwnd)), _GWL_EXSTYLE, ctypes.c_ssize_t(int(exstyle))))
        err = ctypes.get_last_error()
        if prev == 0 and err != 0:
            return False
        self._user32.SetWindowPos(
            wt.HWND(int(hwnd)),
            wt.HWND(0),
            0,
            0,
            0,
            0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
        )
        return True

    def set_layered_alpha(self, hwnd: int, alpha: int) -> bool:
        a = max(0, min(255, int(alpha)))
        return bool(self._user32.SetLayeredWindowAttributes(wt.HWND(int(hwnd)), 0, wt.BYTE(a), _LWA_ALPHA))

    def post_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
        return bool(self._user32.PostMessageW(wt.HWND(int(hwnd)), wt.UINT(msg), wt.WPARAM(wparam), wt.LPARAM(lparam)))

    def capture_window_rgb(self, hwnd: int) -> np.ndarray | None:
        h_win = wt.HWND(int(hwnd))
        rect = wt.RECT()
        if not self._user32.GetClientRect(h_win, ctypes.byref(rect)):
            return None
        w = max(0, int(rect.right - rect.left))
        h = max(0, int(rect.bottom - rect.top))
        if w <= 0 or h <= 0:
            return None
        hwnd_dc = self._user32.GetDC(h_win)
        if not hwnd_dc:
            return None
        mem_dc = None
        bmp = None
        old_obj = None
        try:
            mem_dc = self._gdi32.CreateCompatibleDC(hwnd_dc)
            if not mem_dc:
                return None
            bmp = self._gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            if not bmp:
                return None
            old_obj = self._gdi32.SelectObject(mem_dc, bmp)
            ok = self._user32.PrintWindow(h_win, mem_dc, _PW_RENDERFULLCONTENT)
            if not ok:
                return None

            class _BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", wt.DWORD),
                    ("biWidth", wt.LONG),
                    ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD),
                    ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD),
                    ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG),
                    ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD),
                ]

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            buf = (ctypes.c_ubyte * (w * h * 4))()
            rows = self._gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
            if rows != h:
                return None
            bgra = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
            return bgra[:, :, [2, 1, 0]].copy()
        finally:
            if mem_dc and old_obj:
                self._gdi32.SelectObject(mem_dc, old_obj)
            if bmp:
                self._gdi32.DeleteObject(bmp)
            if mem_dc:
                self._gdi32.DeleteDC(mem_dc)
            self._user32.ReleaseDC(h_win, hwnd_dc)


def build_watchdog_restore_script(parent_pid: int, hwnd: int, orig_exstyle: int, poll_ms: int = 50) -> str:
    """生成完整声明 64 位 Win32 签名的零轮询内核等待恢复脚本，支持高位 HWND 与瞬时窗口复原。"""
    _ = poll_ms
    return (
        "import ctypes\n"
        "import ctypes.wintypes as wt\n"
        f"ppid, hwnd_val, orig_ex = {int(parent_pid)}, {int(hwnd)}, {int(orig_exstyle)}\n"
        "k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "u32 = ctypes.WinDLL('user32', use_last_error=True)\n"
        "k32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)\n"
        "k32.OpenProcess.restype = wt.HANDLE\n"
        "k32.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)\n"
        "k32.WaitForSingleObject.restype = wt.DWORD\n"
        "k32.CloseHandle.argtypes = (wt.HANDLE,)\n"
        "k32.CloseHandle.restype = wt.BOOL\n"
        "u32.IsWindow.argtypes = (wt.HWND,)\n"
        "u32.IsWindow.restype = wt.BOOL\n"
        "u32.SetLayeredWindowAttributes.argtypes = (wt.HWND, wt.COLORREF, wt.BYTE, wt.DWORD)\n"
        "u32.SetLayeredWindowAttributes.restype = wt.BOOL\n"
        "u32.SetWindowLongPtrW.argtypes = (wt.HWND, ctypes.c_int, ctypes.c_ssize_t)\n"
        "u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t\n"
        "u32.SetWindowPos.argtypes = (wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT)\n"
        "u32.SetWindowPos.restype = wt.BOOL\n"
        "hproc = k32.OpenProcess(0x00100000, False, wt.DWORD(ppid))\n"
        "if hproc:\n"
        "    k32.WaitForSingleObject(hproc, wt.DWORD(0xFFFFFFFF))\n"
        "    k32.CloseHandle(hproc)\n"
        "hwin = wt.HWND(hwnd_val)\n"
        "if u32.IsWindow(hwin):\n"
        "    u32.SetLayeredWindowAttributes(hwin, 0, wt.BYTE(255), wt.DWORD(2))\n"
        "    u32.SetWindowLongPtrW(hwin, -20, ctypes.c_ssize_t(orig_ex))\n"
        "    u32.SetWindowPos(hwin, wt.HWND(0), 0, 0, 0, 0, wt.UINT(0x0037))\n"
    )


class SafeBackgroundWindowController:
    """安全后台控制器：默认关闭，支持 Alpha=0 + PrintWindow + PostMessage，遇黑屏/急停/退出自动复原。"""

    def __init__(
        self,
        hwnd: int,
        *,
        config: BackgroundModeConfig | None = None,
        api: Win32WindowApi | None = None,
    ) -> None:
        self.hwnd = int(hwnd)
        self.config = config or BackgroundModeConfig()
        self._api: Win32WindowApi = api or RealWin32WindowApi()
        self._active: bool = False
        self._orig_exstyle: int | None = None
        self._black_streak: int = 0
        self._watchdog_proc: subprocess.Popen[Any] | None = None
        self.rollback_reason: str = ""

    @property
    def is_active(self) -> bool:
        return self._active

    def enable(self) -> tuple[bool, str]:
        """启用安全后台模式（需 config.enabled=True 显式授权）。"""
        if not self.config.enabled:
            return False, "安全后台模式默认关闭（需显式开启 config.enabled=True）"
        if self._active:
            return True, "安全后台模式已处于启用状态"
        if self.hwnd <= 0:
            return False, "无效窗口句柄，禁止开启后台模式"

        orig = self._api.get_exstyle(self.hwnd)
        self._orig_exstyle = int(orig)
        if not (orig & _WS_EX_LAYERED):
            if not self._api.set_exstyle(self.hwnd, orig | _WS_EX_LAYERED):
                return False, "设置窗口 WS_EX_LAYERED 样式失败，保持前台模式"
        if not self._api.set_layered_alpha(self.hwnd, 0):
            self.restore("SetLayeredWindowAttributes 失败")
            return False, "设置窗口 Alpha=0 失败，已恢复前台模式"

        self._active = True
        self._black_streak = 0
        self.rollback_reason = ""

        if self.config.spawn_parent_watchdog and sys.platform == "win32" and isinstance(self._api, RealWin32WindowApi):
            try:
                script = build_watchdog_restore_script(
                    os.getpid(),
                    self.hwnd,
                    self._orig_exstyle,
                    poll_ms=self.config.watchdog_poll_ms,
                )
                self._watchdog_proc = subprocess.Popen(
                    [sys.executable, "-c", script],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                self._watchdog_proc = None

        return True, "安全后台模式已启用（Alpha=0 + PrintWindow + PostMessage + 退出看门狗）"

    def restore(self, reason: str = "正常退出恢复") -> None:
        """立即恢复窗口可见性与原始 GWL_EXSTYLE，并回收看门狗子进程句柄。"""
        self.rollback_reason = reason
        if self._orig_exstyle is not None and self.hwnd > 0:
            try:
                self._api.set_layered_alpha(self.hwnd, 255)
                self._api.set_exstyle(self.hwnd, self._orig_exstyle)
            except Exception:
                pass
        self._active = False
        self._black_streak = 0
        if self._watchdog_proc is not None:
            proc = self._watchdog_proc
            self._watchdog_proc = None
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def capture_frame_with_guard(self) -> tuple[np.ndarray | None, bool]:
        """采集一帧后台画面并执行黑屏检测；若触发连续黑屏则自动回退前台并返回 `(None, True)`。"""
        frame = self._api.capture_window_rgb(self.hwnd)
        is_black = frame is None or frame.size == 0 or float(np.mean(frame)) < float(self.config.black_screen_luma_threshold)
        if is_black:
            self._black_streak += 1
            if self._active and self._black_streak >= int(self.config.max_consecutive_black_frames):
                self.restore(
                    f"连续 {self._black_streak} 帧 PrintWindow 黑屏（D3D/独占渲染不兼容），已自动回退前台模式"
                )
                return None, True
            return None, False
        self._black_streak = 0
        return frame, False

    def post_click(self, client_x: int, client_y: int, *, button: str = "left") -> bool:
        """通过 PostMessage 向客户区相对坐标投递无抢焦点点击事件。"""
        if not self._active:
            return False
        lp = _make_lparam(client_x, client_y)
        self._api.post_message(self.hwnd, _WM_MOUSEMOVE, 0, lp)
        if button == "right":
            ok1 = self._api.post_message(self.hwnd, _WM_RBUTTONDOWN, _MK_RBUTTON, lp)
            ok2 = self._api.post_message(self.hwnd, _WM_RBUTTONUP, 0, lp)
            return bool(ok1 and ok2)
        ok1 = self._api.post_message(self.hwnd, _WM_LBUTTONDOWN, _MK_LBUTTON, lp)
        ok2 = self._api.post_message(self.hwnd, _WM_LBUTTONUP, 0, lp)
        return bool(ok1 and ok2)

    def post_drag(self, start_xy: tuple[int, int], end_xy: tuple[int, int], *, steps: int = 6) -> bool:
        """通过 PostMessage 序列投递分段客户区拖拽事件。"""
        if not self._active:
            return False
        x0, y0 = int(start_xy[0]), int(start_xy[1])
        x1, y1 = int(end_xy[0]), int(end_xy[1])
        if not self._api.post_message(self.hwnd, _WM_LBUTTONDOWN, _MK_LBUTTON, _make_lparam(x0, y0)):
            return False
        n = max(2, int(steps))
        for i in range(1, n):
            t = float(i) / float(n)
            cx = int(round(x0 + (x1 - x0) * t))
            cy = int(round(y0 + (y1 - y0) * t))
            self._api.post_message(self.hwnd, _WM_MOUSEMOVE, _MK_LBUTTON, _make_lparam(cx, cy))
        return bool(self._api.post_message(self.hwnd, _WM_LBUTTONUP, 0, _make_lparam(x1, y1)))

    def __enter__(self) -> SafeBackgroundWindowController:
        self.enable()
        return self

    def __exit__(self, *args: Any) -> None:
        self.restore("上下文退出恢复")


__all__ = [
    "BackgroundModeConfig",
    "RealWin32WindowApi",
    "SafeBackgroundWindowController",
    "Win32WindowApi",
    "build_watchdog_restore_script",
]
