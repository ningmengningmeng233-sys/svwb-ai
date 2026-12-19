"""SVWB 16:9 有效战斗区自适应坐标解算器（支持超宽/竖屏黑边扣除与动态槽位居中）。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from dataclasses import dataclass

_TARGET_ASPECT = 16.0 / 9.0


@dataclass(frozen=True, slots=True)
class BoardCoordMapper:
    """将游戏客户区矩形自动换算为 16:9 有效战斗区并给出各类动态交互坐标。"""

    client_left: int
    client_top: int
    client_width: int
    client_height: int
    origin_x: float
    origin_y: float
    active_w: float
    active_h: float

    @classmethod
    def from_client_rect(
        cls,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> BoardCoordMapper:
        """根据窗口客户区坐标与尺寸，自动扣除左右或上下黑边并锚定 16:9 战斗区。"""
        w = max(16, int(width))
        h = max(9, int(height))
        aspect = float(w) / float(h)
        if aspect > _TARGET_ASPECT:
            # 超宽屏（如 21:9）：高度撑满，左右扣除对称黑边
            active_h = float(h)
            active_w = active_h * _TARGET_ASPECT
            origin_x = float(left) + (float(w) - active_w) * 0.5
            origin_y = float(top)
        elif aspect < _TARGET_ASPECT:
            # 竖屏或窄窗：宽度撑满，上下扣除对称黑边
            active_w = float(w)
            active_h = active_w / _TARGET_ASPECT
            origin_x = float(left)
            origin_y = float(top) + (float(h) - active_h) * 0.5
        else:
            active_w = float(w)
            active_h = float(h)
            origin_x = float(left)
            origin_y = float(top)

        return cls(
            client_left=int(left),
            client_top=int(top),
            client_width=w,
            client_height=h,
            origin_x=origin_x,
            origin_y=origin_y,
            active_w=active_w,
            active_h=active_h,
        )

    @classmethod
    def from_hwnd(cls, hwnd: int) -> BoardCoordMapper:
        """通过 Win32 GetClientRect + ClientToScreen 获取真实窗口客户区坐标。"""
        user32 = ctypes.windll.user32
        rect = wt.RECT()
        if not user32.GetClientRect(wt.HWND(hwnd), ctypes.byref(rect)):
            raise OSError(f"GetClientRect 失败: hwnd={hwnd}")
        pt = wt.POINT(rect.left, rect.top)
        if not user32.ClientToScreen(wt.HWND(hwnd), ctypes.byref(pt)):
            raise OSError(f"ClientToScreen 失败: hwnd={hwnd}")
        width = max(16, int(rect.right - rect.left))
        height = max(9, int(rect.bottom - rect.top))
        return cls.from_client_rect(int(pt.x), int(pt.y), width, height)

    def rel_to_screen(self, rx: float, ry: float) -> tuple[int, int]:
        """将 16:9 归一化比例坐标 [0..1] x [0..1] 转换为屏幕绝对像素坐标。"""
        cx = min(1.0, max(0.0, float(rx)))
        cy = min(1.0, max(0.0, float(ry)))
        sx = int(round(self.origin_x + cx * self.active_w))
        sy = int(round(self.origin_y + cy * self.active_h))
        return sx, sy

    def hand_slot(self, index: int, total_hand: int) -> tuple[int, int]:
        """1～9 张扇形手牌动态居中坐标（严格单调递增）。"""
        n = max(1, min(9, int(total_hand)))
        idx = max(0, min(n - 1, int(index)))
        if n == 1:
            return self.rel_to_screen(0.50, 0.895)
        step = min(0.072, 0.48 / float(n - 1))
        offset = float(idx) - float(n - 1) * 0.5
        rx = 0.50 + offset * step
        ry = 0.892 + min(0.025, 0.0012 * (offset * offset))
        return self.rel_to_screen(rx, ry)

    def _board_slot(self, index: int, total_units: int, ry: float) -> tuple[int, int]:
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        step = 0.095
        offset = float(idx) - float(n - 1) * 0.5
        rx = 0.50 + offset * step
        return self.rel_to_screen(rx, ry)

    def ally_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """我方场上 1～5 格动态居中随从/护符槽位坐标。"""
        return self._board_slot(index, total_units, ry=0.575)

    def opp_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """敌方场上 1～5 格动态居中随从/护符槽位坐标。"""
        return self._board_slot(index, total_units, ry=0.365)

    def board_play_drop_zone(self) -> tuple[int, int]:
        """拖拽打出随从/法术/护符的战场中心释放区。"""
        return self.rel_to_screen(0.50, 0.560)

    def opp_leader(self) -> tuple[int, int]:
        """敌方主战者头像攻击/目标坐标。"""
        return self.rel_to_screen(0.50, 0.165)

    def ally_leader(self) -> tuple[int, int]:
        """我方主战者头像目标坐标。"""
        return self.rel_to_screen(0.50, 0.775)

    def fusion_button(self) -> tuple[int, int]:
        """卡牌详情面板左侧「融合」启动按钮坐标。"""
        return self.rel_to_screen(0.215, 0.615)

    def fusion_confirm_button(self) -> tuple[int, int]:
        """融合/选牌确认按钮坐标。"""
        return self.rel_to_screen(0.840, 0.720)

    def fusion_cancel_button(self) -> tuple[int, int]:
        """融合/模式弹窗取消按钮坐标。"""
        return self.rel_to_screen(0.160, 0.720)

    def fusion_step_buttons(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """融合三步核心按钮坐标：(发起融合, 选择素材中心区, 确认融合)。"""
        return (
            self.fusion_button(),
            self.rel_to_screen(0.500, 0.650),
            self.fusion_confirm_button(),
        )

    def mode_button(self, mode_slot: int = 0) -> tuple[int, int]:
        """激奏/结晶/增效/融合模式弹窗选项按钮（最多 3 档）。"""
        slot = max(0, min(2, int(mode_slot)))
        rx_positions = (0.38, 0.50, 0.62)
        return self.rel_to_screen(rx_positions[slot], 0.640)

    def evolve_orb(self) -> tuple[int, int]:
        """普通进化（EP）能量球坐标。"""
        return self.rel_to_screen(0.305, 0.725)

    def super_evolve_orb(self) -> tuple[int, int]:
        """超进化（SEP）能量球坐标。"""
        return self.rel_to_screen(0.250, 0.725)

    def extra_pp_orb(self) -> tuple[int, int]:
        """后手「+1 额外能量点」按钮坐标。"""
        return self.rel_to_screen(0.805, 0.785)

    def end_turn_button(self) -> tuple[int, int]:
        """右侧「回合结束」按钮坐标。"""
        return self.rel_to_screen(0.875, 0.485)

    def mulligan_slot(self, index: int, total_cards: int = 4) -> tuple[int, int]:
        """开局换牌阶段第 index 张手牌坐标。"""
        n = max(1, min(4, int(total_cards)))
        idx = max(0, min(n - 1, int(index)))
        offset = float(idx) - float(n - 1) * 0.5
        return self.rel_to_screen(0.50 + offset * 0.12, 0.460)

    def mulligan_confirm_button(self) -> tuple[int, int]:
        """开局换牌确认按钮坐标。"""
        return self.rel_to_screen(0.840, 0.740)

    def choice_slot(self, index: int, total_choices: int = 3) -> tuple[int, int]:
        """抉择/目标选择弹窗选项坐标。"""
        n = max(1, min(6, int(total_choices)))
        idx = max(0, min(n - 1, int(index)))
        step = min(0.14, 0.60 / max(1, n - 1)) if n > 1 else 0.0
        offset = float(idx) - float(n - 1) * 0.5
        return self.rel_to_screen(0.50 + offset * step, 0.485)

    def graveyard_prev_page(self) -> tuple[int, int]:
        return self.rel_to_screen(0.200, 0.500)

    def graveyard_next_page(self) -> tuple[int, int]:
        return self.rel_to_screen(0.800, 0.500)

    def graveyard_slot(self, index: int, total_slots: int = 8) -> tuple[int, int]:
        n = max(1, min(8, int(total_slots)))
        idx = max(0, min(n - 1, int(index)))
        row = idx // 4
        col = idx % 4
        rx = 0.32 + col * 0.12
        ry = 0.38 + row * 0.24
        return self.rel_to_screen(rx, ry)

    def rematch_button(self) -> tuple[int, int]:
        """标准结算界面「再来一局 / 继续」按钮坐标。"""
        return self.rel_to_screen(0.760, 0.855)

    def reward_skip_point(self) -> tuple[int, int]:
        """连排跳过常规奖励遮罩的安全点击区。"""
        return self.rel_to_screen(0.500, 0.865)
