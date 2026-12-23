"""Windows 原生无边框置顶穿透「影子参谋悬浮窗」（tkinter + Win32 ctypes）。"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

from svwb_ai.overlay.view_model import (
    AdvisorViewModel,
    MissionOverlayInfo,
    OverlayRenderState,
)

# Win32 窗口扩展样式常量（仅用于本进程自身悬浮窗 HWND，绝不触碰游戏进程）
GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
HWND_TOPMOST = -1

# 全局热键常量
MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
HOTKEY_TOGGLE_VISIBLE = 101  # Alt+S
HOTKEY_TOGGLE_CLICK_THROUGH = 102  # Alt+T
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001

_BANNER_COLORS: dict[str, tuple[str, str]] = {
    "standby": ("#1e293b", "#94a3b8"),
    "normal": ("#172554", "#93c5fd"),
    "lethal_alert": ("#7f1d1d", "#fde047"),
    "degraded_warning": ("#78350f", "#fcd34d"),
    "desync_prompt": ("#581c87", "#f5d0fe"),
}

_MISSION_STATE_COLORS: dict[str, tuple[str, str]] = {
    "loading": ("#1e293b", "#cbd5e1"),
    "empty": ("#0f172a", "#64748b"),
    "error": ("#450a0a", "#fca5a5"),
    "normal": ("#0f172a", "#93c5fd"),
}


def format_mission_overlay_line(info: MissionOverlayInfo) -> tuple[str, str, str]:
    """根据 `MissionOverlayInfo.ui_state` 生成区分 loading/empty/error/normal 的展示文本与配色。"""
    bg, fg = _MISSION_STATE_COLORS.get(info.ui_state, ("#0f172a", "#93c5fd"))
    parts = [
        part
        for part in (info.mission_summary, info.chest_farm_text, info.deck_sync_hint)
        if part
    ]
    joined = "  |  ".join(parts)
    if info.ui_state == "loading":
        text = f"⏳ {joined}" if joined else "⏳ 正在同步大厅任务与卡组..."
    elif info.ui_state == "error":
        text = f"❌ {joined}" if joined else "❌ 大厅任务同步异常"
    elif info.ui_state == "empty":
        text = joined or "每日任务：待同步（进入大厅自动读取）"
    else:
        text = joined
    return text, bg, fg


def _resolve_win32_hwnd(tk_root: Any) -> int:
    user32 = ctypes.windll.user32
    hwnd = int(tk_root.winfo_id())
    parent = int(user32.GetParent(hwnd))
    return parent if parent else hwnd


def _apply_win32_overlay_style(hwnd: int, *, click_through: bool) -> None:
    if sys.platform != "win32" or not hwnd:
        return
    user32 = ctypes.windll.user32
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)

    base_style = int(get_long(hwnd, GWL_EXSTYLE))
    new_style = base_style | WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE
    if click_through:
        new_style |= WS_EX_TRANSPARENT
    else:
        new_style &= ~WS_EX_TRANSPARENT
    set_long(hwnd, GWL_EXSTYLE, new_style)
    user32.SetWindowPos(
        hwnd,
        HWND_TOPMOST,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )


class ShadowAdvisorOverlay:
    """无边框置顶穿透悬浮窗（Alt+S 显隐、Alt+T 切换鼠标穿透，不抢游戏焦点）。"""

    def __init__(
        self,
        view_model: AdvisorViewModel | None = None,
        *,
        headless: bool = False,
        title: str = "SVWB 影子参谋",
        width: int = 380,
        height: int = 440,
        x: int = 24,
        y: int = 60,
    ) -> None:
        self.view_model = view_model or AdvisorViewModel()
        self.headless = bool(headless)
        self.title = title
        self.width = int(width)
        self.height = int(height)
        self.x = int(x)
        self.y = int(y)

        self.last_state: OverlayRenderState | None = None
        self.render_count: int = 0
        self._closed: bool = False
        self._hotkeys_registered: bool = False

        self._root: Any = None
        self._hwnd: int = 0
        self._banner_label: Any = None
        self._meta_label: Any = None
        self._opp_label: Any = None
        self._mission_label: Any = None
        self._guard_label: Any = None
        self._steps_frame: Any = None
        self._footer_label: Any = None
        self._font_normal: Any = None
        self._font_bold: Any = None
        self._font_strike: Any = None

        if not self.headless:
            self._init_tk_window()

    @property
    def is_visible(self) -> bool:
        return self.view_model.visible

    @property
    def is_click_through(self) -> bool:
        return self.view_model.click_through

    def _init_tk_window(self) -> None:
        import tkinter as tk
        import tkinter.font as tkfont

        root = tk.Tk()
        root.title(self.title)
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        root.configure(bg="#0f172a")
        root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")

        self._font_normal = tkfont.Font(family="Microsoft YaHei UI", size=10)
        self._font_bold = tkfont.Font(family="Microsoft YaHei UI", size=10, weight="bold")
        self._font_strike = tkfont.Font(family="Microsoft YaHei UI", size=10, overstrike=True)

        header = tk.Frame(root, bg="#0f172a", padx=12, pady=8)
        header.pack(fill="x")

        self._banner_label = tk.Label(
            header,
            text="待命中 · 等待对局开始",
            bg="#1e293b",
            fg="#94a3b8",
            font=self._font_bold,
            anchor="w",
            padx=10,
            pady=6,
            wraplength=self.width - 44,
            justify="left",
        )
        self._banner_label.pack(fill="x")

        self._meta_label = tk.Label(
            root,
            text="胜率：-- | 模型：未激活",
            bg="#0f172a",
            fg="#e2e8f0",
            font=self._font_normal,
            anchor="w",
            padx=14,
            pady=2,
        )
        self._meta_label.pack(fill="x")

        self._opp_label = tk.Label(
            root,
            text="对手流派：待检测",
            bg="#0f172a",
            fg="#cbd5e1",
            font=self._font_normal,
            anchor="w",
            padx=14,
            pady=2,
            wraplength=self.width - 28,
            justify="left",
        )
        self._opp_label.pack(fill="x")

        self._mission_label = tk.Label(
            root,
            text="",
            bg="#0f172a",
            fg="#93c5fd",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            padx=14,
            pady=1,
            wraplength=self.width - 28,
            justify="left",
        )
        self._mission_label.pack(fill="x")

        self._guard_label = tk.Label(
            root,
            text="",
            bg="#0f172a",
            fg="#fecaca",
            font=self._font_bold,
            anchor="w",
            padx=14,
            pady=2,
            wraplength=self.width - 28,
            justify="left",
        )
        self._guard_label.pack(fill="x")

        self._steps_frame = tk.Frame(root, bg="#0f172a", padx=14, pady=8)
        self._steps_frame.pack(fill="both", expand=True)

        self._footer_label = tk.Label(
            root,
            text="Alt+S 显隐 · Alt+T 穿透切换",
            bg="#111827",
            fg="#94a3b8",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            padx=12,
            pady=6,
        )
        self._footer_label.pack(fill="x", side="bottom")

        root.update_idletasks()
        self._root = root
        if sys.platform == "win32":
            self._hwnd = _resolve_win32_hwnd(root)
            _apply_win32_overlay_style(
                self._hwnd,
                click_through=self.view_model.click_through,
            )
            self._register_win32_hotkeys()

    def _register_win32_hotkeys(self) -> None:
        if sys.platform != "win32" or self._hotkeys_registered:
            return
        user32 = ctypes.windll.user32
        ok_s = bool(user32.RegisterHotKey(None, HOTKEY_TOGGLE_VISIBLE, MOD_ALT | MOD_NOREPEAT, ord("S")))
        ok_t = bool(user32.RegisterHotKey(None, HOTKEY_TOGGLE_CLICK_THROUGH, MOD_ALT | MOD_NOREPEAT, ord("T")))
        self._hotkeys_registered = ok_s or ok_t

    def poll_hotkeys(self) -> None:
        """轮询处理系统全局热键 Alt+S / Alt+T。"""
        if self.headless or sys.platform != "win32" or not self._hotkeys_registered:
            return
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        msg = wintypes.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
            if msg.wParam == HOTKEY_TOGGLE_VISIBLE:
                self.handle_hotkey("Alt+S")
            elif msg.wParam == HOTKEY_TOGGLE_CLICK_THROUGH:
                self.handle_hotkey("Alt+T")

    def handle_hotkey(self, combo: str) -> None:
        """响应热键切换并同步悬浮窗状态。"""
        normalized = combo.strip().lower()
        if normalized == "alt+s":
            visible = self.view_model.toggle_visibility()
            if self._root is not None:
                if visible:
                    self._root.deiconify()
                    if sys.platform == "win32" and self._hwnd:
                        _apply_win32_overlay_style(
                            self._hwnd,
                            click_through=self.view_model.click_through,
                        )
                else:
                    self._root.withdraw()
        elif normalized == "alt+t":
            click_through = self.view_model.toggle_click_through()
            if self._root is not None and sys.platform == "win32" and self._hwnd:
                _apply_win32_overlay_style(self._hwnd, click_through=click_through)

    def render(self, state: OverlayRenderState) -> None:
        """将渲染状态刷新到悬浮窗（无头模式下仅记录状态并计数）。"""
        self.last_state = state
        self.render_count += 1
        if self.headless or self._root is None or self._closed:
            return

        import tkinter as tk

        bg, fg = _BANNER_COLORS.get(state.banner_style, ("#1e293b", "#e2e8f0"))
        self._banner_label.configure(text=state.banner_text, bg=bg, fg=fg)
        self._meta_label.configure(text=f"{state.win_prob_text}  |  模型：{state.routed_model}")
        self._opp_label.configure(text=state.opp_archetype_text)

        mission_text, mission_bg, mission_fg = format_mission_overlay_line(state.mission_info)
        self._mission_label.configure(text=mission_text, bg=mission_bg, fg=mission_fg)
        if state.guard_alert:
            self._guard_label.configure(
                text=f"⚠️ {state.guard_alert}",
                bg="#7f1d1d",
                fg="#fecaca",
            )
        else:
            self._guard_label.configure(text="", bg="#0f172a", fg="#fecaca")

        for child in self._steps_frame.winfo_children():
            child.destroy()

        if not state.steps:
            tk.Label(
                self._steps_frame,
                text=state.status_text,
                bg="#0f172a",
                fg="#94a3b8",
                font=self._font_normal,
                anchor="w",
                wraplength=self.width - 32,
                justify="left",
            ).pack(fill="x", pady=4)
        else:
            for item in state.steps:
                if item.strikethrough:
                    row_bg, row_fg, font = "#0f172a", "#64748b", self._font_strike
                    prefix = f"✓ {item.step_number}."
                elif item.highlighted:
                    row_bg, row_fg, font = "#1e3a8a", "#f8fafc", self._font_bold
                    prefix = f"▶ {item.step_number}."
                else:
                    row_bg, row_fg, font = "#0f172a", "#cbd5e1", self._font_normal
                    prefix = f"• {item.step_number}."

                tk.Label(
                    self._steps_frame,
                    text=f"{prefix} {item.text_cn}",
                    bg=row_bg,
                    fg=row_fg,
                    font=font,
                    anchor="w",
                    padx=8,
                    pady=4,
                    wraplength=self.width - 44,
                    justify="left",
                ).pack(fill="x", pady=2)

        penetration_tag = "穿透:开" if self.view_model.click_through else "穿透:关"
        self._footer_label.configure(text=f"{state.status_text}  [{penetration_tag}]")

        self.poll_hotkeys()
        self._root.update_idletasks()
        self._root.update()

    def close(self) -> None:
        """释放热键与悬浮窗资源。"""
        if self._closed:
            return
        self._closed = True
        if sys.platform == "win32" and self._hotkeys_registered:
            user32 = ctypes.windll.user32
            user32.UnregisterHotKey(None, HOTKEY_TOGGLE_VISIBLE)
            user32.UnregisterHotKey(None, HOTKEY_TOGGLE_CLICK_THROUGH)
            self._hotkeys_registered = False
        if self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None
