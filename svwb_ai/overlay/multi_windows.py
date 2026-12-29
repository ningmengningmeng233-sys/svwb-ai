"""三联可独立拖动与开关的桌面情报浮窗（完整保留原鼠标穿透主参谋窗）。

三个独立桌面浮窗（置顶且 `WS_EX_NOACTIVATE` 不抢游戏焦点，允许用户自由拖动、独立显隐、自动避开屏幕越界）：
1. `OpponentHandWindow` —— 「对手手牌情报窗」（明牌 `known_cards` / 推断特征 `known_types` / 未知张数）；
2. `OpponentThreatWindow` —— 「下回合威胁与直伤预警窗」（Key 牌精确概率 + `ward_combat` 破墙场攻 + 斩杀红警）；
3. `ReplayTimelineWindow` —— 「纯只读内存回放时间线窗」（逐回合中文动作流 + 血量/费用脉络）。

线程安全设计：
- HTTP 工作线程调用 `set_visible` / `move_to` / `snap_to_game_rect` 时仅更新锁保护的几何状态并置 `_pending_gui_sync=True`，
  绝不跨线程触碰 `tkinter` 对象；由主线程每帧调用 `pump_gui()` 统一同步几何/显隐，并在 `deiconify()` 后重刷 `WS_EX_NOACTIVATE`。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import threading
from typing import Any, Mapping

from svwb_ai.utils.atomic_io import atomic_write_json

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
HWND_TOPMOST = -1
SM_CXSCREEN = 0
SM_CYSCREEN = 1

MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
HOTKEY_OPP_HAND = 201  # Alt+1
HOTKEY_OPP_THREAT = 202  # Alt+2
HOTKEY_REPLAY_TL = 203  # Alt+3

_ALERT_PALETTE: dict[str, tuple[str, str]] = {
    "safe": ("#0f172a", "#93c5fd"),
    "caution": ("#422006", "#fde68a"),
    "danger": ("#7c2d12", "#fdba74"),
    "lethal": ("#7f1d1d", "#fef08a"),
}


@dataclass
class FloatingWindowGeometry:
    """单个独立浮窗的几何位置、尺寸与显隐状态。"""

    key: str
    title: str
    x: int
    y: int
    width: int
    height: int
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_primary_screen_size() -> tuple[int, int]:
    if sys.platform != "win32":
        return 1920, 1080
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
        user32.GetSystemMetrics.restype = ctypes.c_int
        sw = int(user32.GetSystemMetrics(SM_CXSCREEN))
        sh = int(user32.GetSystemMetrics(SM_CYSCREEN))
        if sw >= 640 and sh >= 360:
            return sw, sh
    except Exception:
        pass
    return 1920, 1080


def _apply_draggable_noactivate_style(hwnd: int) -> None:
    """为独立可拖动浮窗设置置顶 + WS_EX_NOACTIVATE（不加 WS_EX_TRANSPARENT 以便自由拖动）。"""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_long.argtypes = (wt.HWND, ctypes.c_int)
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = (wt.HWND, ctypes.c_int, ctypes.c_ssize_t)
        set_long.restype = ctypes.c_ssize_t
        user32.SetWindowPos.argtypes = (
            wt.HWND,
            wt.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wt.UINT,
        )
        user32.SetWindowPos.restype = wt.BOOL

        h = wt.HWND(int(hwnd))
        base = int(get_long(h, GWL_EXSTYLE))
        styled = base | WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE
        set_long(h, GWL_EXSTYLE, ctypes.c_ssize_t(styled))
        user32.SetWindowPos(
            h,
            wt.HWND(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            wt.UINT(SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED),
        )
    except Exception:
        pass


class _BaseDraggableFloatingWindow:
    """线程安全、可独立拖动、不抢焦点的轻量 tkinter 浮窗基类（支持全无头模式供单测与 Studio 复用）。"""

    def __init__(
        self,
        geometry: FloatingWindowGeometry,
        *,
        headless: bool = True,
        master: Any = None,
    ) -> None:
        self.geometry = geometry
        self.headless = bool(headless)
        self._master = master
        self._lock = threading.RLock()
        self._gui_thread_id: int = threading.get_ident()
        self._pending_gui_sync: bool = False
        self._user_moved: bool = False
        self._win: Any = None
        self._hwnd: int = 0
        self._title_bar: Any = None
        self._header_lbl: Any = None
        self._close_btn: Any = None
        self._body_lbl: Any = None
        self._drag_start_root: tuple[int, int] = (0, 0)
        self._drag_start_win: tuple[int, int] = (0, 0)
        self.last_payload: dict[str, Any] = {}
        self.last_lines: list[str] = []
        self.render_count: int = 0
        self._closed: bool = False

        if not self.headless:
            self._init_gui()

    def _init_gui(self) -> None:
        import tkinter as tk

        self._gui_thread_id = threading.get_ident()
        win = tk.Toplevel(self._master) if self._master is not None else tk.Tk()
        win.title(self.geometry.title)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.90)
        win.configure(bg="#0f172a")
        win.geometry(f"{self.geometry.width}x{self.geometry.height}+{self.geometry.x}+{self.geometry.y}")

        title_bar = tk.Frame(win, bg="#1e293b", padx=10, pady=6)
        title_bar.pack(fill="x")
        hdr = tk.Label(
            title_bar,
            text=self.geometry.title,
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        )
        hdr.pack(side="left", fill="x", expand=True)

        close_btn = tk.Label(
            title_bar,
            text="×",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Microsoft YaHei UI", 11, "bold"),
            padx=6,
            cursor="hand2",
        )
        close_btn.pack(side="right")
        close_btn.bind("<Button-1>", lambda _e: self.set_visible(False))

        for widget in (title_bar, hdr):
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_motion)

        body = tk.Label(
            win,
            text="等待实时对局数据...",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Microsoft YaHei UI", 9),
            anchor="nw",
            justify="left",
            padx=12,
            pady=8,
            wraplength=max(160, self.geometry.width - 24),
        )
        body.pack(fill="both", expand=True)

        win.update_idletasks()
        if sys.platform == "win32":
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetParent.argtypes = (wt.HWND,)
            user32.GetParent.restype = wt.HWND
            raw_id = int(win.winfo_id())
            parent_id = int(user32.GetParent(wt.HWND(raw_id)) or 0)
            self._hwnd = parent_id or raw_id
            _apply_draggable_noactivate_style(self._hwnd)

        if not self.geometry.visible:
            win.withdraw()

        self._win = win
        self._title_bar = title_bar
        self._header_lbl = hdr
        self._close_btn = close_btn
        self._body_lbl = body

    def _on_drag_start(self, event: Any) -> None:
        if self._win is None:
            return
        self._drag_start_root = (int(event.x_root), int(event.y_root))
        self._drag_start_win = (int(self._win.winfo_x()), int(self._win.winfo_y()))

    def _on_drag_motion(self, event: Any) -> None:
        if self._win is None:
            return
        nx = self._drag_start_win[0] + int(event.x_root) - self._drag_start_root[0]
        ny = self._drag_start_win[1] + int(event.y_root) - self._drag_start_root[1]
        self.move_to(nx, ny, user_initiated=True)

    def _apply_geometry_and_visibility_on_gui_thread(self) -> None:
        if self._win is None or self._closed:
            return
        with self._lock:
            g_str = f"{self.geometry.width}x{self.geometry.height}+{self.geometry.x}+{self.geometry.y}"
            vis = self.geometry.visible
            self._pending_gui_sync = False
        self._win.geometry(g_str)
        if vis:
            self._win.deiconify()
            if sys.platform == "win32" and self._hwnd:
                _apply_draggable_noactivate_style(self._hwnd)
        else:
            self._win.withdraw()
        self._win.update_idletasks()

    def pump_gui(self) -> None:
        """必须由主 GUI 线程每帧调用，将其他线程（如 HTTP）提交的显隐与位置变更安全落盘到 tkinter。"""
        if self.headless or self._win is None or self._closed:
            return
        if threading.get_ident() != self._gui_thread_id:
            return
        with self._lock:
            need = self._pending_gui_sync
        if need:
            self._apply_geometry_and_visibility_on_gui_thread()
        else:
            try:
                self._win.update()
            except Exception:
                pass

    def move_to(self, x: int, y: int, *, user_initiated: bool = False) -> None:
        with self._lock:
            self.geometry.x = int(x)
            self.geometry.y = int(y)
            if user_initiated:
                self._user_moved = True
            on_gui_thread = (not self.headless) and (self._win is not None) and (threading.get_ident() == self._gui_thread_id)
            if not on_gui_thread:
                self._pending_gui_sync = True
                return
        self._apply_geometry_and_visibility_on_gui_thread()

    def set_visible(self, visible: bool) -> bool:
        with self._lock:
            self.geometry.visible = bool(visible)
            vis = self.geometry.visible
            on_gui_thread = (not self.headless) and (self._win is not None) and (threading.get_ident() == self._gui_thread_id)
            if not on_gui_thread:
                self._pending_gui_sync = True
                return vis
        self._apply_geometry_and_visibility_on_gui_thread()
        return vis

    def toggle_visible(self) -> bool:
        with self._lock:
            target = not self.geometry.visible
        return self.set_visible(target)

    def _apply_render(self, lines: list[str], *, header_bg: str = "#1e293b", header_fg: str = "#e2e8f0") -> None:
        with self._lock:
            self.last_lines = list(lines)
            self.render_count += 1
            if self._win is None or self._closed or threading.get_ident() != self._gui_thread_id:
                return
        if self._title_bar is not None:
            self._title_bar.configure(bg=header_bg)
        if self._header_lbl is not None:
            self._header_lbl.configure(bg=header_bg, fg=header_fg)
        if self._close_btn is not None:
            self._close_btn.configure(bg=header_bg)
        if self._body_lbl is not None:
            self._body_lbl.configure(text="\n".join(lines) if lines else "暂无数据")
        self._win.update_idletasks()
        self._win.update()

    def snapshot_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.geometry.to_dict(),
                "render_count": self.render_count,
                "preview_lines": list(self.last_lines),
                "pending_gui_sync": self._pending_gui_sync,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            win = self._win
            self._win = None
        if win is not None and threading.get_ident() == self._gui_thread_id:
            try:
                win.destroy()
            except Exception:
                pass


class OpponentHandWindow(_BaseDraggableFloatingWindow):
    """独立桌面浮窗 1：对手手牌分层情报窗（明牌 / 特征追踪 / 未知）。"""

    def __init__(self, *, headless: bool = True, master: Any = None, x: int = 1520, y: int = 60) -> None:
        super().__init__(
            FloatingWindowGeometry("opponent_hand", "对手手牌情报", x, y, 360, 250, True),
            headless=headless,
            master=master,
        )

    def update_data(self, hand_summary: Mapping[str, Any]) -> list[str]:
        with self._lock:
            self.last_payload = dict(hand_summary)
        lines: list[str] = [str(hand_summary.get("summary_cn") or "等待对局...")]
        known = list(hand_summary.get("known_cards") or ())
        typed = list(hand_summary.get("known_types") or ())
        unk = int(hand_summary.get("unknown_count", 0))
        if known:
            lines.append("【已确认明牌】")
            for c in known[:6]:
                tags = "·".join(c.get("tags") or ())
                cost_s = f"{c['cost']}费 " if c.get("cost") is not None else ""
                lines.append(f"  · {cost_s}{c.get('card_name_cn', '')} ({tags or c.get('source', '')})")
        if typed:
            lines.append("【特征追踪（非暗牌）】")
            for c in typed[:5]:
                tags = "·".join(c.get("tags") or ())
                lines.append(f"  · 槽#{c.get('slot_id')} T{c.get('drawn_turn', 0)}入 ({tags or c.get('source', '')})")
        lines.append(f"未知手牌：{unk} 张")
        self._apply_render(lines)
        return lines


class OpponentThreatWindow(_BaseDraggableFloatingWindow):
    """独立桌面浮窗 2：下回合威胁、Key 牌概率与直伤斩杀预警窗。"""

    def __init__(self, *, headless: bool = True, master: Any = None, x: int = 1520, y: int = 330) -> None:
        super().__init__(
            FloatingWindowGeometry("opponent_threat", "下回合威胁与斩杀预警", x, y, 360, 270, True),
            headless=headless,
            master=master,
        )

    def update_data(self, threat_payload: Mapping[str, Any]) -> list[str]:
        with self._lock:
            self.last_payload = dict(threat_payload)
        level = str(threat_payload.get("lethal_alert_level") or "safe")
        bg, fg = _ALERT_PALETTE.get(level, ("#1e293b", "#e2e8f0"))
        lines: list[str] = [
            str(threat_payload.get("alert_cn") or "等待对手情报..."),
            (
                f"场攻破墙：{threat_payload.get('board_guaranteed_damage', 0)} 点 | "
                f"期望总伤：{threat_payload.get('expected_total_damage', 0.0)} | "
                f"斩杀风险：{float(threat_payload.get('lethal_risk_prob', 0.0)) * 100:.0f}%"
            ),
        ]
        kprobs = list(threat_payload.get("key_probabilities") or ())
        if kprobs:
            lines.append("【核心 Key 牌上手概率（40张换牌DP）】")
            for kp in kprobs[:5]:
                pct = float(kp.get("at_least_one_prob", 0.0)) * 100.0
                lines.append(
                    f"  · [{kp.get('cost', 0)}费] {kp.get('card_name_cn', '')}：{pct:.1f}% "
                    f"(期望 {float(kp.get('expected_copies', 0.0)):.2f} 张)"
                )
        self._apply_render(lines, header_bg=bg, header_fg=fg)
        return lines


class ReplayTimelineWindow(_BaseDraggableFloatingWindow):
    """独立桌面浮窗 3：纯只读内存回放时间线窗。"""

    def __init__(self, *, headless: bool = True, master: Any = None, x: int = 1520, y: int = 620) -> None:
        super().__init__(
            FloatingWindowGeometry("replay_timeline", "纯只读对局时间线", x, y, 360, 260, True),
            headless=headless,
            master=master,
        )

    def update_data(self, timeline_payload: Mapping[str, Any]) -> list[str]:
        with self._lock:
            self.last_payload = dict(timeline_payload)
        entries = list(timeline_payload.get("entries") or ())
        src = str(timeline_payload.get("source") or "frame_diff")
        src_cn = "BattleRootMpo 只读内存" if src == "battle_root_mpo" else "实时帧差分"
        lines: list[str] = [f"来源：{src_cn} · 共 {timeline_payload.get('total_entries', len(entries))} 步"]
        for row in entries[-8:]:
            lines.append(
                f"#{row.get('seq', 0)} {row.get('summary_cn', '')} "
                f"(HP {row.get('me_hp', 20)}:{row.get('opp_hp', 20)})"
            )
        if len(lines) == 1:
            lines.append("等待首个对局动作事件...")
        self._apply_render(lines)
        return lines


class MultiWindowOverlayManager:
    """三联独立浮窗统一协调器：支持单窗独立显隐、Alt+1/2/3 全局热键、防越界贴靠、布局落盘与 Studio JSON 暴露。"""

    def __init__(
        self,
        *,
        headless: bool = True,
        master: Any = None,
        layout_path: Path | None = None,
    ) -> None:
        self.headless = bool(headless)
        self._layout_path = Path(layout_path) if layout_path is not None else None
        self._loaded_saved_layout: bool = False
        self._hotkeys_registered: bool = False
        self.hand_window = OpponentHandWindow(headless=headless, master=master)
        self.threat_window = OpponentThreatWindow(headless=headless, master=master)
        self.timeline_window = ReplayTimelineWindow(headless=headless, master=master)
        self._windows: dict[str, _BaseDraggableFloatingWindow] = {
            "opponent_hand": self.hand_window,
            "opponent_threat": self.threat_window,
            "replay_timeline": self.timeline_window,
        }
        if self._layout_path is not None and self._layout_path.is_file():
            self._loaded_saved_layout = self.load_layout(self._layout_path)
        if not self.headless:
            self.register_win32_hotkeys()

    def register_win32_hotkeys(self) -> bool:
        """注册 Alt+1 / Alt+2 / Alt+3 独立热键（仅非无头 Win32 生效）。"""
        if self.headless or sys.platform != "win32" or self._hotkeys_registered:
            return self._hotkeys_registered
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.RegisterHotKey.argtypes = (wt.HWND, ctypes.c_int, wt.UINT, wt.UINT)
            user32.RegisterHotKey.restype = wt.BOOL
            ok1 = bool(user32.RegisterHotKey(wt.HWND(0), HOTKEY_OPP_HAND, MOD_ALT | MOD_NOREPEAT, ord("1")))
            ok2 = bool(user32.RegisterHotKey(wt.HWND(0), HOTKEY_OPP_THREAT, MOD_ALT | MOD_NOREPEAT, ord("2")))
            ok3 = bool(user32.RegisterHotKey(wt.HWND(0), HOTKEY_REPLAY_TL, MOD_ALT | MOD_NOREPEAT, ord("3")))
            self._hotkeys_registered = ok1 or ok2 or ok3
        except Exception:
            self._hotkeys_registered = False
        return self._hotkeys_registered

    def poll_hotkeys(self) -> None:
        """轮询处理全局热键 Alt+1 / Alt+2 / Alt+3。"""
        if self.headless or sys.platform != "win32" or not self._hotkeys_registered:
            return
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.PeekMessageW.argtypes = (ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT)
            user32.PeekMessageW.restype = wt.BOOL
            msg = wt.MSG()
            while user32.PeekMessageW(ctypes.byref(msg), wt.HWND(0), WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                if msg.wParam == HOTKEY_OPP_HAND:
                    self.handle_hotkey("Alt+1")
                elif msg.wParam == HOTKEY_OPP_THREAT:
                    self.handle_hotkey("Alt+2")
                elif msg.wParam == HOTKEY_REPLAY_TL:
                    self.handle_hotkey("Alt+3")
        except Exception:
            pass

    def pump_gui(self) -> None:
        """在主 GUI 线程中统一应用跨线程几何/显隐变更并刷新窗口。"""
        for w in self._windows.values():
            w.pump_gui()

    def get_window(self, key: str) -> _BaseDraggableFloatingWindow:
        if key not in self._windows:
            raise ValueError(f"未知浮窗标识: {key}（支持 opponent_hand / opponent_threat / replay_timeline）")
        return self._windows[key]

    def set_visible(self, key: str, visible: bool) -> bool:
        return self.get_window(key).set_visible(visible)

    def toggle_window(self, key: str) -> bool:
        return self.get_window(key).toggle_visible()

    def handle_hotkey(self, combo: str) -> str | None:
        """支持 Alt+1 / Alt+2 / Alt+3 分别独立开关三个浮窗。"""
        norm = str(combo or "").strip().lower()
        mapping = {
            "alt+1": "opponent_hand",
            "alt+2": "opponent_threat",
            "alt+3": "replay_timeline",
        }
        key = mapping.get(norm)
        if key is not None:
            self.toggle_window(key)
        return key

    def snap_to_game_rect(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        *,
        screen_width: int | None = None,
        screen_height: int | None = None,
        force: bool = False,
    ) -> None:
        """将三联浮窗贴靠在游戏客户区边缘；若右侧超屏自动折返至左侧或屏内右缘，绝不飞出屏幕视野。"""
        if not force and (self._loaded_saved_layout or any(w._user_moved for w in self._windows.values())):
            return
        sw, sh = _get_primary_screen_size()
        eff_sw = max(640, int(screen_width if screen_width is not None else sw))
        eff_sh = max(360, int(screen_height if screen_height is not None else sh))
        win_w = self.hand_window.geometry.width

        right_x = int(left) + int(width) + 12
        left_x = int(left) - win_w - 12
        if right_x + win_w <= eff_sw:
            base_x = right_x
        elif left_x >= 12:
            base_x = left_x
        else:
            # 1920x1080 全屏时折返至屏内右上边缘，保证完全可见
            base_x = max(12, eff_sw - win_w - 16)

        base_y = max(16, min(int(top) + 20, max(16, eff_sh - 820)))
        self.hand_window.move_to(base_x, base_y)
        self.threat_window.move_to(base_x, min(eff_sh - self.threat_window.geometry.height - 12, base_y + self.hand_window.geometry.height + 12))
        self.timeline_window.move_to(
            base_x,
            min(
                eff_sh - self.timeline_window.geometry.height - 12,
                base_y + self.hand_window.geometry.height + self.threat_window.geometry.height + 24,
            ),
        )

    def update_all(
        self,
        *,
        hand_summary: Mapping[str, Any] | None = None,
        threat_payload: Mapping[str, Any] | None = None,
        timeline_payload: Mapping[str, Any] | None = None,
    ) -> None:
        if hand_summary is not None:
            self.hand_window.update_data(hand_summary)
        if threat_payload is not None:
            self.threat_window.update_data(threat_payload)
        if timeline_payload is not None:
            self.timeline_window.update_data(timeline_payload)

    def save_layout(self, path: Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self._layout_path
        if target is None:
            return None
        data = {k: w.geometry.to_dict() for k, w in self._windows.items()}
        atomic_write_json(target, data)
        return target

    def load_layout(self, path: Path | None = None) -> bool:
        target = Path(path) if path is not None else self._layout_path
        if target is None or not target.is_file():
            return False
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(raw, dict):
            return False
        loaded_any = False
        for key, win in self._windows.items():
            cfg = raw.get(key)
            if isinstance(cfg, dict):
                if isinstance(cfg.get("x"), int) and not isinstance(cfg.get("x"), bool) and isinstance(cfg.get("y"), int) and not isinstance(cfg.get("y"), bool):
                    win.move_to(cfg["x"], cfg["y"])
                    loaded_any = True
                if isinstance(cfg.get("visible"), bool):
                    win.set_visible(cfg["visible"])
                    loaded_any = True
        return loaded_any

    def to_studio_payload(self) -> dict[str, Any]:
        return {
            "windows": {
                k: w.snapshot_dict()
                for k, w in self._windows.items()
            }
        }

    def close(self) -> None:
        if self._hotkeys_registered and sys.platform == "win32":
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.UnregisterHotKey.argtypes = (wt.HWND, ctypes.c_int)
                user32.UnregisterHotKey.restype = wt.BOOL
                for hk in (HOTKEY_OPP_HAND, HOTKEY_OPP_THREAT, HOTKEY_REPLAY_TL):
                    user32.UnregisterHotKey(wt.HWND(0), hk)
            except Exception:
                pass
            self._hotkeys_registered = False
        if self._layout_path is not None:
            try:
                self.save_layout(self._layout_path)
            except Exception:
                pass
        for w in self._windows.values():
            w.close()
