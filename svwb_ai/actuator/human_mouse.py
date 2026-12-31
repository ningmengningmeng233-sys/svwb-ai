"""拟人贝塞尔鼠标驱动（仅 Win32 SendInput/GetCursorPos/RegisterHotKey，零注入，支持 >80px 让位与 F12 50ms 急停）。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import math
import random
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

VK_F11 = 0x7A
VK_F12 = 0x7B

_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_ABSOLUTE = 0x8000
_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_WM_HOTKEY = 0x0312
_PM_REMOVE = 0x0001


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wt.DWORD),
        ("union", _INPUT_UNION),
    ]


@dataclass(frozen=True, slots=True)
class MouseMoveResult:
    """拟人鼠标轨迹执行结果。"""

    completed: bool
    reason: str  # "ok" | "emergency_stop" | "user_override_yield" | "paused"
    elapsed_ms: float
    displacement_px: float = 0.0


class MouseInputBackend(ABC):
    """鼠标与热键输入后端抽象，保证单元测试 100% 确定性且不移动真实光标。"""

    @abstractmethod
    def get_cursor_pos(self) -> tuple[int, int]: ...

    @abstractmethod
    def send_move_abs(self, x: int, y: int) -> None: ...

    @abstractmethod
    def send_left_down(self) -> None: ...

    @abstractmethod
    def send_left_up(self) -> None: ...

    @abstractmethod
    def send_right_down(self) -> None: ...

    @abstractmethod
    def send_right_up(self) -> None: ...

    @abstractmethod
    def is_key_pressed(self, vk_code: int) -> bool: ...


class Win32MouseBackend(MouseInputBackend):
    """纯外部 Win32 SendInput + GetCursorPos + GetAsyncKeyState 实现（零 Hook/零注入）。"""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32

    def _to_abs_coords(self, x: int, y: int) -> tuple[int, int]:
        sw = max(1, int(self._user32.GetSystemMetrics(_SM_CXSCREEN)))
        sh = max(1, int(self._user32.GetSystemMetrics(_SM_CYSCREEN)))
        ax = max(0, min(65535, int(round((float(x) * 65535.0) / max(1, sw - 1)))))
        ay = max(0, min(65535, int(round((float(y) * 65535.0) / max(1, sh - 1)))))
        return ax, ay

    def _send_mouse(self, flags: int, dx: int = 0, dy: int = 0) -> None:
        inp = _INPUT()
        inp.type = _INPUT_MOUSE
        inp.union.mi = _MOUSEINPUT(
            dx=int(dx),
            dy=int(dy),
            mouseData=0,
            dwFlags=int(flags),
            time=0,
            dwExtraInfo=None,
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def get_cursor_pos(self) -> tuple[int, int]:
        pt = wt.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(pt)):
            return (0, 0)
        return (int(pt.x), int(pt.y))

    def send_move_abs(self, x: int, y: int) -> None:
        ax, ay = self._to_abs_coords(x, y)
        self._send_mouse(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, ax, ay)

    def send_left_down(self) -> None:
        self._send_mouse(_MOUSEEVENTF_LEFTDOWN)

    def send_left_up(self) -> None:
        self._send_mouse(_MOUSEEVENTF_LEFTUP)

    def send_right_down(self) -> None:
        self._send_mouse(_MOUSEEVENTF_RIGHTDOWN)

    def send_right_up(self) -> None:
        self._send_mouse(_MOUSEEVENTF_RIGHTUP)

    def is_key_pressed(self, vk_code: int) -> bool:
        state = int(self._user32.GetAsyncKeyState(int(vk_code)))
        return bool(state & 0x8000)


class MockMouseBackend(MouseInputBackend):
    """完全可控的内存模拟鼠标后端，供测试验证贝塞尔轨迹、>80px 抢鼠与 F12 急停。"""

    def __init__(self, start_pos: tuple[int, int] = (0, 0)) -> None:
        self.cursor_pos: tuple[int, int] = (int(start_pos[0]), int(start_pos[1]))
        self.moves: list[tuple[int, int]] = []
        self.left_down_count: int = 0
        self.left_up_count: int = 0
        self.left_clicks: list[tuple[int, int]] = []
        self.right_clicks: list[tuple[int, int]] = []
        self.pressed_keys: set[int] = set()
        self.on_move_hook: Callable[[int, tuple[int, int]], None] | None = None
        self._left_is_down: bool = False
        self._lock = threading.Lock()

    def press_key(self, vk_code: int) -> None:
        with self._lock:
            self.pressed_keys.add(int(vk_code))

    def release_key(self, vk_code: int) -> None:
        with self._lock:
            self.pressed_keys.discard(int(vk_code))

    def get_cursor_pos(self) -> tuple[int, int]:
        with self._lock:
            return self.cursor_pos

    def send_move_abs(self, x: int, y: int) -> None:
        pos = (int(x), int(y))
        with self._lock:
            self.cursor_pos = pos
            self.moves.append(pos)
            step_idx = len(self.moves)
        if self.on_move_hook is not None:
            self.on_move_hook(step_idx, pos)

    def send_left_down(self) -> None:
        with self._lock:
            self._left_is_down = True
            self.left_down_count += 1

    def send_left_up(self) -> None:
        with self._lock:
            if self._left_is_down:
                self.left_clicks.append(self.cursor_pos)
            self._left_is_down = False
            self.left_up_count += 1

    def send_right_down(self) -> None:
        with self._lock:
            self.right_clicks.append(self.cursor_pos)

    def send_right_up(self) -> None:
        return None

    def is_key_pressed(self, vk_code: int) -> bool:
        with self._lock:
            return int(vk_code) in self.pressed_keys


def generate_cubic_bezier_path(
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    steps: int = 24,
    rng: random.Random | None = None,
    jitter_sigma: float = 1.0,
) -> list[tuple[int, int]]:
    """生成带自然手部弧度与轻微高斯微偏移的三次贝塞尔采样轨迹。"""
    r = rng or random.Random()
    x0, y0 = float(start[0]), float(start[1])
    x3, y3 = float(end[0]), float(end[1])
    dx, dy = x3 - x0, y3 - y0
    dist = math.hypot(dx, dy)
    n = max(4, int(steps))
    if dist < 2.0:
        return [(int(round(x3)), int(round(y3)))]

    # 垂直法向偏移，构造自然人手微弧
    nx, ny = -dy / dist, dx / dist
    arc_mag = min(75.0, max(6.0, dist * 0.14)) * r.choice((-1.0, 1.0))
    c1_t = r.uniform(0.22, 0.38)
    c2_t = r.uniform(0.62, 0.80)
    x1 = x0 + dx * c1_t + nx * arc_mag * r.uniform(0.5, 1.1)
    y1 = y0 + dy * c1_t + ny * arc_mag * r.uniform(0.5, 1.1)
    x2 = x0 + dx * c2_t + nx * arc_mag * r.uniform(0.2, 0.8)
    y2 = y0 + dy * c2_t + ny * arc_mag * r.uniform(0.2, 0.8)

    pts: list[tuple[int, int]] = []
    for i in range(1, n + 1):
        raw_t = float(i) / float(n)
        # Smoothstep 缓入缓出节奏
        t = raw_t * raw_t * (3.0 - 2.0 * raw_t)
        u = 1.0 - t
        bx = (u**3) * x0 + 3 * (u**2) * t * x1 + 3 * u * (t**2) * x2 + (t**3) * x3
        by = (u**3) * y0 + 3 * (u**2) * t * y1 + 3 * u * (t**2) * y2 + (t**3) * y3
        if i < n and jitter_sigma > 0.0:
            bx += r.gauss(0.0, jitter_sigma)
            by += r.gauss(0.0, jitter_sigma)
        pts.append((int(round(bx)), int(round(by))))
    pts[-1] = (int(round(x3)), int(round(y3)))
    return pts


class HumanMouseDriver:
    """拟人贝塞尔鼠标控制器：180~480ms 节奏抖动、>80px 抢鼠礼让 3s、F11 暂停、F12 <50ms 急停。"""

    def __init__(
        self,
        backend: MouseInputBackend | None = None,
        *,
        duration_range_ms: tuple[int, int] = (180, 480),
        steps: int = 24,
        user_override_threshold_px: float = 80.0,
        user_yield_pause_sec: float = 3.0,
        seed: int | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        on_emergency_stop: Callable[[], None] | None = None,
    ) -> None:
        self.backend: MouseInputBackend = backend or Win32MouseBackend()
        self.duration_range_ms = (
            max(20, int(duration_range_ms[0])),
            max(int(duration_range_ms[0]), int(duration_range_ms[1])),
        )
        self.steps = max(4, int(steps))
        self.user_override_threshold_px = float(user_override_threshold_px)
        self.user_yield_pause_sec = float(user_yield_pause_sec)
        self._rng = random.Random(seed)
        self._clock = clock_fn or time.perf_counter
        self._custom_sleep = sleep_fn
        self._on_emergency_stop = on_emergency_stop

        self._estop_event = threading.Event()
        self._paused: bool = False
        self._f11_was_down: bool = False
        self._hotkey_thread: threading.Thread | None = None
        self._hotkey_stop_event = threading.Event()

    def set_emergency_stop_callback(self, cb: Callable[[], None] | None) -> None:
        self._on_emergency_stop = cb

    def is_emergency_stopped(self) -> bool:
        if self._estop_event.is_set():
            return True
        if self.backend.is_key_pressed(VK_F12):
            self.trigger_emergency_stop()
            return True
        return False

    @property
    def is_paused(self) -> bool:
        return self._paused

    def trigger_emergency_stop(self) -> None:
        """立即触发急停事件并回调上层控制器（<1ms 唤醒等待循环）。"""
        already = self._estop_event.is_set()
        self._estop_event.set()
        if not already and self._on_emergency_stop is not None:
            self._on_emergency_stop()

    def reset_emergency_stop(self) -> None:
        self._estop_event.clear()
        self._paused = False

    def poll_hotkeys(self) -> str:
        """检查 F12 急停与 F11 暂停热键状态。返回 'emergency_stop' | 'paused' | 'ok'。"""
        if self.is_emergency_stopped():
            return "emergency_stop"
        f11_down = self.backend.is_key_pressed(VK_F11)
        if f11_down and not self._f11_was_down:
            self._paused = not self._paused
        self._f11_was_down = f11_down
        if self._paused:
            return "paused"
        return "ok"

    def start_win32_hotkey_listener(self) -> None:
        """在 Windows 真实桌面环境启动 Win32 RegisterHotKey 轻量监听线程（仅 F11/F12）。"""
        if not isinstance(self.backend, Win32MouseBackend):
            return
        if self._hotkey_thread is not None and self._hotkey_thread.is_alive():
            return
        self._hotkey_stop_event.clear()

        def _pump() -> None:
            user32 = ctypes.windll.user32
            reg_f12 = bool(user32.RegisterHotKey(None, 1012, 0, VK_F12))
            reg_f11 = bool(user32.RegisterHotKey(None, 1011, 0, VK_F11))
            msg = wt.MSG()
            try:
                while not self._hotkey_stop_event.is_set():
                    while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
                        if msg.message == _WM_HOTKEY:
                            if msg.wParam == 1012:
                                self.trigger_emergency_stop()
                            elif msg.wParam == 1011:
                                self._paused = not self._paused
                    if user32.GetAsyncKeyState(VK_F12) & 0x8000:
                        self.trigger_emergency_stop()
                    self._hotkey_stop_event.wait(0.01)
            finally:
                if reg_f12:
                    user32.UnregisterHotKey(None, 1012)
                if reg_f11:
                    user32.UnregisterHotKey(None, 1011)

        self._hotkey_thread = threading.Thread(
            target=_pump,
            name="svwb-actuator-hotkeys",
            daemon=True,
        )
        self._hotkey_thread.start()

    def stop_hotkey_listener(self) -> None:
        self._hotkey_stop_event.set()
        if self._hotkey_thread is not None and self._hotkey_thread.is_alive():
            self._hotkey_thread.join(timeout=0.3)
        self._hotkey_thread = None

    def _sleep_interruptible(self, dt: float) -> bool:
        """可被 F12 急停 <5ms 打断的休眠；若被急停打断则返回 False。"""
        if dt <= 0:
            return not self.is_emergency_stopped()
        if self._custom_sleep is not None:
            self._custom_sleep(dt)
            return not self.is_emergency_stopped()
        end_t = self._clock() + dt
        if sys.platform == "win32":
            # Windows 10/11 原生高精度 WaitableTimer（CREATE_WAITABLE_TIMER_HIGH_RESOLUTION=0x2），
            # 不受 EcoQoS 15.6ms 节流影响且零 CPU 空转，保证 F12 急停稳定 <20ms。
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateWaitableTimerExW.argtypes = [wt.LPVOID, wt.LPCWSTR, wt.DWORD, wt.DWORD]
            k32.CreateWaitableTimerExW.restype = wt.HANDLE
            k32.SetWaitableTimer.argtypes = [
                wt.HANDLE,
                ctypes.POINTER(ctypes.c_longlong),
                wt.LONG,
                wt.LPVOID,
                wt.LPVOID,
                wt.BOOL,
            ]
            k32.SetWaitableTimer.restype = wt.BOOL
            k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
            k32.WaitForSingleObject.restype = wt.DWORD
            k32.CloseHandle.argtypes = [wt.HANDLE]
            k32.CloseHandle.restype = wt.BOOL
            h_timer = k32.CreateWaitableTimerExW(None, None, 0x00000002, 0x1F0003)
            if h_timer:
                try:
                    due = ctypes.c_longlong()
                    while True:
                        if self.is_emergency_stopped():
                            return False
                        rem = end_t - self._clock()
                        if rem <= 0:
                            return True
                        chunk_s = min(0.002, rem)
                        due.value = -max(1000, int(chunk_s * 10_000_000))
                        if k32.SetWaitableTimer(h_timer, ctypes.byref(due), 0, None, None, False):
                            k32.WaitForSingleObject(h_timer, 10)
                        else:
                            if self._estop_event.wait(chunk_s):
                                return False
                finally:
                    k32.CloseHandle(h_timer)
        while True:
            if self.is_emergency_stopped():
                return False
            rem = end_t - self._clock()
            if rem <= 0:
                return True
            if self._estop_event.wait(min(0.002, rem)):
                return False

    def move_to(self, target: tuple[int, int]) -> MouseMoveResult:
        """按三次贝塞尔轨迹将鼠标移动至 target，检测 F12 急停与 >80px 真人抢鼠。"""
        t0 = self._clock()
        hk = self.poll_hotkeys()
        if hk == "emergency_stop":
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        if hk == "paused":
            return MouseMoveResult(False, "paused", (self._clock() - t0) * 1000.0)

        start = self.backend.get_cursor_pos()
        pts = generate_cubic_bezier_path(
            start,
            target,
            steps=self.steps,
            rng=self._rng,
        )
        total_ms = self._rng.uniform(self.duration_range_ms[0], self.duration_range_ms[1])
        step_dt = (total_ms / 1000.0) / max(1, len(pts))
        expected_pos = start

        for pt in pts:
            hk = self.poll_hotkeys()
            if hk == "emergency_stop":
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
            if hk == "paused":
                return MouseMoveResult(False, "paused", (self._clock() - t0) * 1000.0)

            actual_pos = self.backend.get_cursor_pos()
            disp = math.hypot(actual_pos[0] - expected_pos[0], actual_pos[1] - expected_pos[1])
            if disp > self.user_override_threshold_px:
                self._sleep_interruptible(self.user_yield_pause_sec)
                return MouseMoveResult(
                    completed=False,
                    reason="user_override_yield",
                    elapsed_ms=(self._clock() - t0) * 1000.0,
                    displacement_px=disp,
                )

            self.backend.send_move_abs(pt[0], pt[1])
            expected_pos = (int(pt[0]), int(pt[1]))
            # 发送后立刻检测，防止钩子/线程在移动瞬间注入抢鼠偏移或 F12
            if not self._sleep_interruptible(step_dt):
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)

        return MouseMoveResult(True, "ok", (self._clock() - t0) * 1000.0)

    def click(
        self,
        target: tuple[int, int],
        *,
        hover_before_click_sec: float = 0.0,
    ) -> MouseMoveResult:
        """拟人移动并左键点击目标坐标（可选悬停等待 Unity PointerEnter 高亮）。"""
        t0 = self._clock()
        mv = self.move_to(target)
        if not mv.completed:
            return mv
        if hover_before_click_sec > 0.0:
            if not self._sleep_interruptible(float(hover_before_click_sec)):
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        if self.is_emergency_stopped():
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        self.backend.send_left_down()
        if not self._sleep_interruptible(self._rng.uniform(0.025, 0.055)):
            self.backend.send_left_up()
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        self.backend.send_left_up()
        return MouseMoveResult(True, "ok", (self._clock() - t0) * 1000.0)

    def right_click(
        self,
        target: tuple[int, int],
        *,
        hover_before_click_sec: float = 0.0,
    ) -> MouseMoveResult:
        """拟人移动并右键点击目标坐标（用于护符启动等 Unity 右键交互）。"""
        t0 = self._clock()
        mv = self.move_to(target)
        if not mv.completed:
            return mv
        if hover_before_click_sec > 0.0:
            if not self._sleep_interruptible(float(hover_before_click_sec)):
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        if self.is_emergency_stopped():
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        self.backend.send_right_down()
        if not self._sleep_interruptible(self._rng.uniform(0.030, 0.055)):
            self.backend.send_right_up()
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
        self.backend.send_right_up()
        return MouseMoveResult(True, "ok", (self._clock() - t0) * 1000.0)

    def drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        hold_before_move_sec: float | None = None,
        settle_before_release_sec: float | None = None,
    ) -> MouseMoveResult:
        """拟人移动至 start 按下左键并贝塞尔拖拽至 end 释放（异常中断时确保抬起左键）。"""
        t0 = self._clock()
        mv1 = self.move_to(start)
        if not mv1.completed:
            return mv1
        if self.is_emergency_stopped():
            return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)

        hold_dt = (
            float(hold_before_move_sec)
            if hold_before_move_sec is not None
            else self._rng.uniform(0.06, 0.09)
        )
        settle_dt = (
            float(settle_before_release_sec)
            if settle_before_release_sec is not None
            else self._rng.uniform(0.05, 0.08)
        )

        self.backend.send_left_down()
        try:
            if not self._sleep_interruptible(hold_dt):
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
            mv2 = self.move_to(end)
            if not mv2.completed:
                return mv2
            if not self._sleep_interruptible(settle_dt):
                return MouseMoveResult(False, "emergency_stop", (self._clock() - t0) * 1000.0)
            return MouseMoveResult(True, "ok", (self._clock() - t0) * 1000.0)
        finally:
            self.backend.send_left_up()

    def right_click_cancel(self, pos: tuple[int, int] | None = None) -> MouseMoveResult:
        """发送一次右键点击，取消卡住的融合/模式/选目标弹窗并退回主阶段空闲态。"""
        t0 = self._clock()
        if pos is not None:
            self.backend.send_move_abs(pos[0], pos[1])
            self._sleep_interruptible(0.03)
        self.backend.send_right_down()
        self._sleep_interruptible(0.035)
        self.backend.send_right_up()
        return MouseMoveResult(True, "ok", (self._clock() - t0) * 1000.0)
