"""SVWB 16:9 有效战斗区与大厅/任务/排位界面自适应坐标解算器（支持超宽/竖屏黑边扣除与 JSON 覆盖校准）。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

_TARGET_ASPECT = 16.0 / 9.0
_MAX_DEFAULT_MISSION_SLOTS = 6
_MAX_DEFAULT_DECK_SLOTS = 8
_MISSION_SLOT_RY_MIN = 0.300
_MISSION_SLOT_RY_MAX = 0.800
_OVERRIDE_META_KEYS = frozenset({"version", "description", "resolution"})

KNOWN_COORD_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        # 战斗全量可覆盖键（含单步、槽位与融合/进化/Steam 详情关窗）
        *(f"hand_slot_{i}" for i in range(9)),
        *(f"ally_board_slot_{i}" for i in range(5)),
        *(f"opp_board_slot_{i}" for i in range(5)),
        *(f"mulligan_slot_{i}" for i in range(4)),
        *(f"mode_button_{i}" for i in range(3)),
        *(f"choice_slot_{i}" for i in range(6)),
        *(f"graveyard_slot_{i}" for i in range(8)),
        "board_play_drop_zone",
        "opp_leader",
        "ally_leader",
        "fusion_button",
        "fusion_confirm_button",
        "fusion_cancel_button",
        "evolve_orb",
        "super_evolve_orb",
        "extra_pp_orb",
        "end_turn_button",
        "mulligan_confirm_button",
        "graveyard_prev_page",
        "graveyard_next_page",
        "steam_right_panel_close",
        # 结算 / 大厅 / 每日任务 / 日常福利 / 断线重连
        "rematch_button",
        "reward_skip_point",
        "reconnect_confirm_button",
        "daily_free_pack_button",
        "battle_pass_claim_button",
        "park_chest_button",
        "lobby_home_button",
        "lobby_missions_button",
        "lobby_battle_button",
        "mission_tab_daily",
        *(f"mission_slot_card_{i}" for i in range(6)),
        *(f"mission_reroll_button_{i}" for i in range(6)),
        "mission_reroll_confirm_button",
        "mission_claim_all_button",
        *(f"mission_claim_button_{i}" for i in range(6)),
        "mission_close_button",
        "mode_ranked_button",
        "mode_rotation_tab",
        "mode_unlimited_tab",
        "mode_solo_practice_button",
        "deck_select_open_button",
        *(f"deck_slot_{i}" for i in range(8)),
        "deck_confirm_button",
        "queue_start_match_button",
        "queue_cancel_match_button",
        "chest_reward_confirm_button",
    }
)

# 国服高清 / 国际服 Steam / MuMu 12 安卓双端差异预设（均为 16:9 归一化比例）
CLIENT_COORD_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "cn_mumu": {},
    "mumu_android": {},
    "steam_intl": {
        "steam_right_panel_close": (80.0 / 1920.0, 520.0 / 1080.0),
    },
}


# 1920x1080 实机校准的 1~9 张收起态（右下角）手牌槽位 X 坐标表（保证 N=1..9 点击展开 100% 命中卡牌）
_CALIBRATED_COMPACT_HAND_X_1080P: dict[int, tuple[int, ...]] = {
    1: (1446,),
    2: (1381, 1509),
    3: (1320, 1446, 1573),
    4: (1255, 1380, 1509, 1637),
    5: (1200, 1323, 1445, 1567, 1689),
    6: (1200, 1296, 1396, 1494, 1594, 1692),
    7: (1200, 1279, 1361, 1443, 1525, 1606, 1688),
    8: (1200, 1270, 1340, 1410, 1480, 1550, 1620, 1690),
    9: (1199, 1258, 1318, 1381, 1441, 1503, 1565, 1626, 1689),
}


def _validate_override_mapping(
    overrides: Mapping[str, Any] | None,
    *,
    ignore_meta_keys: bool = False,
    source: str | Path | None = None,
) -> dict[str, tuple[float, float]] | None:
    """单一坐标覆盖校验入口：兼容 [rx, ry] / (rx, ry) / {'rx': ..., 'ry': ...}，拒绝未知键与越界值。"""
    if overrides is None:
        return None
    if not isinstance(overrides, Mapping):
        raise ValueError("坐标覆盖映射必须为字典对象")
    src_hint = f"（配置文件: {source}）" if source is not None else ""
    validated: dict[str, tuple[float, float]] = {}
    for key, val in overrides.items():
        s_key = str(key)
        if ignore_meta_keys and s_key in _OVERRIDE_META_KEYS:
            continue
        if s_key not in KNOWN_COORD_OVERRIDE_KEYS:
            raise ValueError(f"未知坐标覆盖键 {s_key!r}{src_hint}")
        if isinstance(val, (list, tuple)) and len(val) == 2:
            raw_rx, raw_ry = val[0], val[1]
        elif isinstance(val, Mapping) and "rx" in val and "ry" in val:
            raw_rx, raw_ry = val["rx"], val["ry"]
        else:
            raise ValueError(
                f"坐标项 {s_key!r} 格式无效，应为 [rx, ry] 或 {{'rx': ..., 'ry': ...}}{src_hint}"
            )
        if (
            isinstance(raw_rx, (bool, str, bytes))
            or isinstance(raw_ry, (bool, str, bytes))
            or not isinstance(raw_rx, (int, float))
            or not isinstance(raw_ry, (int, float))
        ):
            raise ValueError(
                f"坐标项 {s_key!r} 必须为数值 (int/float)，禁止布尔或字符串: ({raw_rx!r}, {raw_ry!r}){src_hint}"
            )
        try:
            rx, ry = float(raw_rx), float(raw_ry)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"坐标项 {s_key!r} 无法转为浮点数: ({raw_rx!r}, {raw_ry!r}){src_hint}"
            ) from exc
        if not (math.isfinite(rx) and math.isfinite(ry)) or not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
            raise ValueError(f"坐标项 {s_key!r} 超出归一化范围 [0.0, 1.0]: ({rx}, {ry}){src_hint}")
        validated[s_key] = (rx, ry)
    return validated or None


def load_coord_overrides(path: str | Path) -> dict[str, tuple[float, float]]:
    """从 JSON 文件加载 16:9 归一化覆盖坐标配置，遇到未知键或越界值立即抛 ValueError。

    支持两种格式：
    1) ``{"lobby_missions_button": [0.065, 0.25]}``
    2) ``{"coords": {"lobby_missions_button": {"rx": 0.065, "ry": 0.25}}}``
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"坐标覆盖配置文件根节点必须为对象: {p}")
    mapping = raw.get("coords") if isinstance(raw.get("coords"), dict) else raw
    return _validate_override_mapping(mapping, ignore_meta_keys=True, source=p) or {}


@dataclass(frozen=True, slots=True)
class BoardCoordMapper:
    """将游戏客户区矩形自动换算为 16:9 有效战斗区与大厅区域，给出各类动态交互坐标。"""

    client_left: int
    client_top: int
    client_width: int
    client_height: int
    origin_x: float
    origin_y: float
    active_w: float
    active_h: float
    overrides: dict[str, tuple[float, float]] | None = field(
        default=None,
        repr=False,
        compare=False,
        hash=False,
    )
    client_profile: str = "cn_mumu"

    @classmethod
    def from_client_rect(
        cls,
        left: int,
        top: int,
        width: int,
        height: int,
        *,
        overrides: Mapping[str, Any] | None = None,
        client_profile: str = "cn_mumu",
    ) -> BoardCoordMapper:
        """根据窗口客户区坐标与尺寸，自动扣除左右或上下黑边并锚定 16:9 有效区。"""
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

        prof = str(client_profile or "cn_mumu").strip().lower()
        merged_ov: dict[str, tuple[float, float]] = dict(CLIENT_COORD_PROFILES.get(prof, {}))
        validated = _validate_override_mapping(overrides)
        if validated:
            merged_ov.update(validated)

        return cls(
            client_left=int(left),
            client_top=int(top),
            client_width=w,
            client_height=h,
            origin_x=origin_x,
            origin_y=origin_y,
            active_w=active_w,
            active_h=active_h,
            overrides=merged_ov or None,
            client_profile=prof,
        )

    @classmethod
    def from_hwnd(
        cls,
        hwnd: int,
        *,
        overrides: Mapping[str, Any] | None = None,
        client_profile: str = "cn_mumu",
    ) -> BoardCoordMapper:
        """通过 Win32 GetClientRect + ClientToScreen 获取真实窗口客户区坐标（自动拒绝最小化或过小辅窗）。"""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.IsIconic.argtypes = (wt.HWND,)
        user32.IsIconic.restype = wt.BOOL
        user32.GetClientRect.argtypes = (wt.HWND, ctypes.POINTER(wt.RECT))
        user32.GetClientRect.restype = wt.BOOL
        user32.ClientToScreen.argtypes = (wt.HWND, ctypes.POINTER(wt.POINT))
        user32.ClientToScreen.restype = wt.BOOL

        h = wt.HWND(int(hwnd))
        if user32.IsIconic(h):
            raise OSError(f"目标窗口已最小化，保留原坐标: hwnd={hwnd}")
        rect = wt.RECT()
        if not user32.GetClientRect(h, ctypes.byref(rect)):
            raise OSError(f"GetClientRect 失败: hwnd={hwnd}")
        raw_w = int(rect.right - rect.left)
        raw_h = int(rect.bottom - rect.top)
        if raw_w < 64 or raw_h < 36:
            raise OSError(f"目标窗口客户区过小 ({raw_w}x{raw_h})，拒绝覆盖坐标: hwnd={hwnd}")
        pt = wt.POINT(rect.left, rect.top)
        if not user32.ClientToScreen(h, ctypes.byref(pt)):
            raise OSError(f"ClientToScreen 失败: hwnd={hwnd}")
        return cls.from_client_rect(
            int(pt.x),
            int(pt.y),
            raw_w,
            raw_h,
            overrides=overrides,
            client_profile=client_profile,
        )

    def with_overrides(self, overrides: Mapping[str, Any] | None) -> BoardCoordMapper:
        """返回挂载了新坐标覆盖映射的副本（不修改原实例）。"""
        validated = _validate_override_mapping(overrides)
        merged: dict[str, tuple[float, float]] = dict(self.overrides or {})
        if validated:
            merged.update(validated)
        return replace(self, overrides=merged or None)

    def with_override_file(self, path: str | Path) -> BoardCoordMapper:
        """从 JSON 文件加载覆盖坐标并返回一个新实例。"""
        return self.with_overrides(load_coord_overrides(path))

    def _rel_override(self, key: str, default_rx: float, default_ry: float) -> tuple[int, int]:
        if self.overrides and key in self.overrides:
            rx, ry = self.overrides[key]
            return self.rel_to_screen(rx, ry)
        return self.rel_to_screen(default_rx, default_ry)

    def rel_to_screen(self, rx: float, ry: float) -> tuple[int, int]:
        """将 16:9 归一化比例坐标 [0..1] x [0..1] 转换为屏幕绝对像素坐标。"""
        cx = min(1.0, max(0.0, float(rx)))
        cy = min(1.0, max(0.0, float(ry)))
        sx = int(round(self.origin_x + cx * self.active_w))
        sy = int(round(self.origin_y + cy * self.active_h))
        return sx, sy

    def hand_collapse_safe_point(self) -> tuple[int, int]:
        """左侧水面无按钮安全空白区，点击可幂等收起已展开的手牌扇区。"""
        return self.rel_to_screen(0.100, 0.500)

    def hand_compact_slot(self, index: int, total_hand: int) -> tuple[int, int]:
        """1~9 张右下角收起态手牌的实测命中坐标（保证 N=1..9 点击展开 100% 命中目标牌）。"""
        n = max(1, min(9, int(total_hand)))
        idx = max(0, min(n - 1, int(index)))
        xs = _CALIBRATED_COMPACT_HAND_X_1080P[n]
        rx = float(xs[idx]) / 1920.0
        return self.rel_to_screen(rx, 0.925)

    def hand_expand_hover_point(self) -> tuple[int, int]:
        """SVWB 平时缩在右下角的手牌触发点（默认命中居中收起位 1446/1920）。"""
        return self.rel_to_screen(1446.0 / 1920.0, 0.925)

    def mode_drop_zone(self) -> tuple[int, int]:
        """打出带【模式】选择卡牌时的左侧安全落点，避免松手位置挡住中间竖排模式条。"""
        return self.rel_to_screen(0.220, 0.560)

    def live_evolve_orb(self) -> tuple[int, int]:
        """实测普通进化球拖拽起点（16:9 归一化 0.445, 0.720）。"""
        return self._rel_override("evolve_orb", 0.445, 0.720)

    def live_super_evolve_orb(self) -> tuple[int, int]:
        """实测超进化球拖拽起点（16:9 归一化 0.556, 0.720）。"""
        return self._rel_override("super_evolve_orb", 0.556, 0.720)

    def amulet_activate_button(self) -> tuple[int, int]:
        """护符启动（Act）点击场上护符后右侧浮层金色启动按钮坐标。"""
        return self.rel_to_screen(0.820, 0.480)

    def hand_slot_expanded(self, index: int, total_hand: int) -> tuple[int, int]:
        """手牌展开状态下的实测精确坐标（国服 1920x1009 5张/8张双标尺实测：中心 rx=0.545、间距 min(0.105, 0.515/(N-1))、ry=0.905）。"""
        n = max(1, min(9, int(total_hand)))
        idx = max(0, min(n - 1, int(index)))
        key = f"hand_slot_{idx}"
        if self.overrides and key in self.overrides:
            return self._rel_override(key, 0.545, 0.905)
        if n == 1:
            return self.rel_to_screen(0.545, 0.905)
        step = min(0.105, 0.515 / float(n - 1))
        offset = float(idx) - float(n - 1) * 0.5
        rx = 0.545 + offset * step
        ry = 0.905
        return self.rel_to_screen(rx, ry)

    def end_turn_confirm_button(self) -> tuple[int, int]:
        """有剩余可用手牌时「确定结束回合吗？」二次确认弹窗的「结束」按钮坐标（实测 1140, 815）。"""
        return self.rel_to_screen(0.600, 0.776)

    def hand_slot(self, index: int, total_hand: int) -> tuple[int, int]:
        """1～9 张扇形手牌动态居中坐标（严格单调递增，支持单槽覆盖）。"""
        n = max(1, min(9, int(total_hand)))
        idx = max(0, min(n - 1, int(index)))
        key = f"hand_slot_{idx}"
        if self.overrides and key in self.overrides:
            return self._rel_override(key, 0.50, 0.895)
        if n == 1:
            return self.rel_to_screen(981.0 / 1920.0, 0.895)
        step = min(0.072, 0.48 / float(n - 1))
        offset = float(idx) - float(n - 1) * 0.5
        rx = (981.0 / 1920.0) + offset * step
        ry = 0.892 + min(0.025, 0.0012 * (offset * offset))
        return self.rel_to_screen(rx, ry)

    def _board_slot(self, index: int, total_units: int, ry: float) -> tuple[int, int]:
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        # 实测 1920x1080 严格公式：x(N, i) = 959 + trunc(227 * (2*i + 1 - N) / 2)
        x_1080 = 959.0 + float(math.trunc(227.0 * float(2 * idx + 1 - n) / 2.0))
        rx = x_1080 / 1920.0
        return self.rel_to_screen(rx, ry)

    def live_ally_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """国服实机标尺校准后的我方随从中心坐标（实测 1920x1009 卡牌区间 Y=490..655，中心 Y=575 / ry=0.540）。"""
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        return self._board_slot(idx, n, ry=0.540)

    def live_opp_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """国服实机标尺校准后的敌方随从中心坐标（实测 1920x1009 卡牌区间 Y=265..435，中心 Y=355 / ry=0.320）。"""
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        return self._board_slot(idx, n, ry=0.320)

    def live_choice_slot(self, index: int, total_choices: int = 2) -> tuple[int, int]:
        """SVWB 实机竖排金边【模式】条中心坐标（实测 X=0.600，2/3/4 选 1 纵向等距排列）。"""
        n = max(2, min(4, int(total_choices or 2)))
        idx = max(0, min(n - 1, int(index)))
        presets: dict[int, tuple[float, ...]] = {
            2: (0.448, 0.589),
            3: (0.377, 0.518, 0.660),
            4: (0.305, 0.440, 0.575, 0.710),
        }
        ys = presets.get(n, presets[2])
        return self.rel_to_screen(0.600, ys[min(idx, len(ys) - 1)])

    def ally_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """我方场上 1～5 格动态居中随从/护符槽位坐标（1080p 实测 y=675，支持单槽覆盖）。"""
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        key = f"ally_board_slot_{idx}"
        if self.overrides and key in self.overrides:
            return self._rel_override(key, 959.0 / 1920.0, 675.0 / 1080.0)
        return self._board_slot(idx, n, ry=675.0 / 1080.0)

    def opp_board_slot(self, index: int, total_units: int = 5) -> tuple[int, int]:
        """敌方场上 1～5 格动态居中随从/护符槽位坐标（支持单槽覆盖）。"""
        n = max(1, min(5, int(total_units)))
        idx = max(0, min(n - 1, int(index)))
        key = f"opp_board_slot_{idx}"
        if self.overrides and key in self.overrides:
            return self._rel_override(key, 959.0 / 1920.0, 0.365)
        return self._board_slot(idx, n, ry=0.365)

    def board_play_drop_zone(self) -> tuple[int, int]:
        """拖拽打出随从/法术/护符的战场中心释放区。"""
        return self._rel_override("board_play_drop_zone", 0.50, 0.560)

    def opp_leader(self) -> tuple[int, int]:
        """敌方主战者头像攻击/目标坐标（1080p 实测 (969, 96)）。"""
        return self._rel_override("opp_leader", 969.0 / 1920.0, 96.0 / 1080.0)

    def ally_leader(self) -> tuple[int, int]:
        """我方主战者头像目标坐标。"""
        return self._rel_override("ally_leader", 0.50, 0.775)

    def fusion_button(self) -> tuple[int, int]:
        """卡牌详情面板左侧「融合」启动按钮坐标。"""
        return self._rel_override("fusion_button", 0.215, 0.615)

    def fusion_confirm_button(self) -> tuple[int, int]:
        """融合/选牌确认按钮坐标（1080p 实测 (1150, 838)）。"""
        return self._rel_override("fusion_confirm_button", 1150.0 / 1920.0, 838.0 / 1080.0)

    def fusion_cancel_button(self) -> tuple[int, int]:
        """融合/模式弹窗取消按钮坐标。"""
        return self._rel_override("fusion_cancel_button", 0.160, 0.720)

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
        return self._rel_override(f"mode_button_{slot}", rx_positions[slot], 0.640)

    def evolve_orb(self) -> tuple[int, int]:
        """普通进化（EP）能量球坐标（1080p 实测 (839, 775)）。"""
        return self._rel_override("evolve_orb", 839.0 / 1920.0, 775.0 / 1080.0)

    def super_evolve_orb(self) -> tuple[int, int]:
        """超进化（SEP）能量球坐标（1080p 实测 (1075, 775)）。"""
        return self._rel_override("super_evolve_orb", 1075.0 / 1920.0, 775.0 / 1080.0)

    def extra_pp_orb(self) -> tuple[int, int]:
        """后手「+1 额外能量点」按钮坐标。"""
        return self._rel_override("extra_pp_orb", 0.805, 0.785)

    def end_turn_button(self) -> tuple[int, int]:
        """右侧「回合结束」按钮坐标（1080p 实测 (1743, 509)）。"""
        return self._rel_override("end_turn_button", 1743.0 / 1920.0, 509.0 / 1080.0)

    def steam_right_panel_close(self) -> tuple[int, int]:
        """国际服 Steam 客户端关闭右侧卡牌详情浮层的安全空白边缘点（1080p 默认 (80, 520)，零重叠所有槽位）。"""
        return self._rel_override("steam_right_panel_close", 80.0 / 1920.0, 520.0 / 1080.0)

    def mulligan_slot(self, index: int, total_cards: int = 4) -> tuple[int, int]:
        """开局换牌阶段第 index 张手牌坐标。"""
        n = max(1, min(4, int(total_cards)))
        idx = max(0, min(n - 1, int(index)))
        offset = float(idx) - float(n - 1) * 0.5
        return self._rel_override(f"mulligan_slot_{idx}", 0.50 + offset * 0.12, 0.460)

    def mulligan_confirm_button(self) -> tuple[int, int]:
        """开局换牌确认按钮坐标。"""
        return self._rel_override("mulligan_confirm_button", 0.840, 0.740)

    def choice_slot(self, index: int, total_choices: int = 3) -> tuple[int, int]:
        """抉择/目标选择弹窗选项坐标。"""
        n = max(1, min(6, int(total_choices)))
        idx = max(0, min(n - 1, int(index)))
        step = min(0.14, 0.60 / max(1, n - 1)) if n > 1 else 0.0
        offset = float(idx) - float(n - 1) * 0.5
        return self._rel_override(f"choice_slot_{idx}", 0.50 + offset * step, 0.485)

    def graveyard_prev_page(self) -> tuple[int, int]:
        return self._rel_override("graveyard_prev_page", 0.200, 0.500)

    def graveyard_next_page(self) -> tuple[int, int]:
        return self._rel_override("graveyard_next_page", 0.800, 0.500)

    def graveyard_slot(self, index: int, total_slots: int = 8) -> tuple[int, int]:
        n = max(1, min(8, int(total_slots)))
        idx = max(0, min(n - 1, int(index)))
        row = idx // 4
        col = idx % 4
        rx = 0.32 + col * 0.12
        ry = 0.38 + row * 0.24
        return self._rel_override(f"graveyard_slot_{idx}", rx, ry)

    def rematch_button(self) -> tuple[int, int]:
        """标准结算界面「再来一局 / 继续」按钮坐标。"""
        return self._rel_override("rematch_button", 0.760, 0.855)

    def reward_skip_point(self) -> tuple[int, int]:
        """连排跳过常规奖励遮罩的安全点击区。"""
        return self._rel_override("reward_skip_point", 0.500, 0.865)

    # ------------------------------------------------------------------
    # 大厅 / 每日任务 / 卡组选择 / 无限天梯 / 宝箱结算 16:9 校准坐标
    # ------------------------------------------------------------------

    def lobby_home_button(self) -> tuple[int, int]:
        """大厅左上角返回主界面按钮坐标。"""
        return self._rel_override("lobby_home_button", 0.065, 0.120)

    def lobby_missions_button(self) -> tuple[int, int]:
        """大厅「任务」入口按钮坐标（1080p 实测 (1822, 408)）。"""
        return self._rel_override("lobby_missions_button", 1822.0 / 1920.0, 408.0 / 1080.0)

    def reconnect_confirm_button(self) -> tuple[int, int]:
        """断线重连弹窗右半区确认按钮坐标。"""
        return self._rel_override("reconnect_confirm_button", 0.650, 0.650)

    def daily_free_pack_button(self) -> tuple[int, int]:
        """每日免费卡包领取按钮坐标。"""
        return self._rel_override("daily_free_pack_button", 0.160, 0.840)

    def battle_pass_claim_button(self) -> tuple[int, int]:
        """通行证一键领奖按钮坐标。"""
        return self._rel_override("battle_pass_claim_button", 0.820, 0.840)

    def park_chest_button(self) -> tuple[int, int]:
        """广场/乐园每日宝箱交互按钮坐标。"""
        return self._rel_override("park_chest_button", 0.860, 0.220)

    def lobby_battle_button(self) -> tuple[int, int]:
        """大厅右下角「对战 / Arena」入口按钮坐标。"""
        return self._rel_override("lobby_battle_button", 0.760, 0.840)

    def mission_tab_daily(self) -> tuple[int, int]:
        """任务面板顶部「每日任务」标签页坐标。"""
        return self._rel_override("mission_tab_daily", 0.220, 0.165)

    def _mission_slot_ry(
        self,
        slot_index: int,
        total_slots: int = 3,
        *,
        override_key: str | None = None,
    ) -> float:
        """在 [0.30, 0.80] 纵向区间内按 total_slots 均匀分布任务槽位，严格拒绝越界或未校准超量槽位。"""
        if isinstance(total_slots, bool) or not isinstance(total_slots, int) or total_slots < 1:
            raise ValueError(f"任务槽位总数 total_slots 必须为正整数: {total_slots!r}")
        if isinstance(slot_index, bool) or not isinstance(slot_index, int):
            raise ValueError(f"任务槽位索引 slot_index 必须为整数: {slot_index!r}")
        if not (0 <= slot_index < total_slots):
            raise ValueError(
                f"任务槽位索引越界: slot_index={slot_index}, total_slots={total_slots}"
            )
        if override_key and self.overrides and override_key in self.overrides:
            return self.overrides[override_key][1]
        if total_slots > _MAX_DEFAULT_MISSION_SLOTS:
            raise ValueError(
                f"默认任务列表布局仅支持 1..{_MAX_DEFAULT_MISSION_SLOTS} 个槽位"
                f"（收到 total_slots={total_slots}），请通过坐标覆盖配置显式指定"
            )
        if total_slots == 1:
            return (_MISSION_SLOT_RY_MIN + _MISSION_SLOT_RY_MAX) * 0.5
        span = _MISSION_SLOT_RY_MAX - _MISSION_SLOT_RY_MIN
        return _MISSION_SLOT_RY_MIN + span * (float(slot_index) / float(total_slots - 1))

    def mission_slot_card(self, slot_index: int, total_slots: int = 3) -> tuple[int, int]:
        """任务列表中第 slot_index 个任务卡片中心坐标。"""
        key = f"mission_slot_card_{slot_index}"
        ry = self._mission_slot_ry(slot_index, total_slots, override_key=key)
        return self._rel_override(key, 0.500, ry)

    def mission_reroll_button(self, slot_index: int, total_slots: int = 3) -> tuple[int, int]:
        """每日任务卡片右侧「更换任务（_changeButton）」坐标。"""
        key = f"mission_reroll_button_{slot_index}"
        ry = self._mission_slot_ry(slot_index, total_slots, override_key=key)
        return self._rel_override(key, 0.720, ry)

    def mission_slot_reroll(self, slot_index: int, total_slots: int = 3) -> tuple[int, int]:
        """`mission_reroll_button` 的规范别名。"""
        return self.mission_reroll_button(slot_index, total_slots=total_slots)

    def mission_reroll_confirm_button(self) -> tuple[int, int]:
        """更换任务二次确认弹窗「确定」按钮坐标。"""
        return self._rel_override("mission_reroll_confirm_button", 0.585, 0.650)

    def mission_claim_button(
        self,
        slot_index: int | None = None,
        total_slots: int = 3,
    ) -> tuple[int, int]:
        """任务领奖按钮：传 slot_index 时点单条领奖，否则点「全部领取」。"""
        if slot_index is None:
            return self._rel_override("mission_claim_all_button", 0.785, 0.835)
        key = f"mission_claim_button_{slot_index}"
        ry = self._mission_slot_ry(slot_index, total_slots, override_key=key)
        return self._rel_override(key, 0.785, ry)

    def mission_slot_claim(
        self,
        slot_index: int | None = None,
        total_slots: int = 3,
    ) -> tuple[int, int]:
        """`mission_claim_button` 的规范别名。"""
        return self.mission_claim_button(slot_index, total_slots=total_slots)

    def mission_close_button(self) -> tuple[int, int]:
        """关闭任务弹窗右上角「×」按钮坐标。"""
        return self._rel_override("mission_close_button", 0.880, 0.125)

    def mode_ranked_button(self) -> tuple[int, int]:
        """对战模式选择界面「阶位对战（Ranked）」入口坐标。"""
        return self._rel_override("mode_ranked_button", 0.360, 0.480)

    def mode_rotation_tab(self) -> tuple[int, int]:
        """阶位对战界面「指定系列（Rotation）」切换标签坐标。"""
        return self._rel_override("mode_rotation_tab", 0.380, 0.240)

    def mode_unlimited_tab(self) -> tuple[int, int]:
        """阶位对战界面「无限模式（Unlimited）」切换标签坐标。"""
        return self._rel_override("mode_unlimited_tab", 0.620, 0.240)

    def mode_solo_practice_button(self) -> tuple[int, int]:
        """对战模式选择界面「单人练习（Solo）」入口坐标。"""
        return self._rel_override("mode_solo_practice_button", 0.660, 0.480)

    def deck_select_open_button(self) -> tuple[int, int]:
        """排位准备界面左下「选择卡组」按钮坐标。"""
        return self._rel_override("deck_select_open_button", 0.260, 0.720)

    def deck_slot(self, slot_index: int, total_slots: int = 8) -> tuple[int, int]:
        """卡组选择网格中第 slot_index 个卡组槽位坐标（2x4 网格），严格校验越界绝不静默钳位。"""
        if isinstance(total_slots, bool) or not isinstance(total_slots, int) or total_slots < 1:
            raise ValueError(f"卡组槽位总数 total_slots 必须为正整数: {total_slots!r}")
        if isinstance(slot_index, bool) or not isinstance(slot_index, int):
            raise ValueError(f"卡组槽位索引 slot_index 必须为整数: {slot_index!r}")
        if not (0 <= slot_index < total_slots):
            raise ValueError(
                f"卡组槽位索引越界: slot_index={slot_index}, total_slots={total_slots}"
            )
        key = f"deck_slot_{slot_index}"
        if self.overrides and key in self.overrides:
            return self._rel_override(key, 0.240, 0.360)
        if total_slots > _MAX_DEFAULT_DECK_SLOTS:
            raise ValueError(
                f"默认卡组选择布局仅支持 1..{_MAX_DEFAULT_DECK_SLOTS} 个槽位"
                f"（收到 total_slots={total_slots}），请通过坐标覆盖配置显式指定"
            )
        row = slot_index // 4
        col = slot_index % 4
        rx = 0.240 + col * 0.170
        ry = 0.360 + row * 0.280
        return self._rel_override(key, rx, ry)

    def deck_select_slot(self, index: int, total_slots: int = 8) -> tuple[int, int]:
        """`deck_slot` 的规范别名。"""
        return self.deck_slot(index, total_slots=total_slots)

    def deck_confirm_button(self) -> tuple[int, int]:
        """卡组选择面板「确定出战」按钮坐标。"""
        return self._rel_override("deck_confirm_button", 0.780, 0.820)

    def queue_start_match_button(self) -> tuple[int, int]:
        """排位/无限模式准备界面右下角「开始匹配」按钮坐标。"""
        return self._rel_override("queue_start_match_button", 0.780, 0.845)

    def queue_cancel_match_button(self) -> tuple[int, int]:
        """匹配等待界面「取消匹配」按钮坐标。"""
        return self._rel_override("queue_cancel_match_button", 0.500, 0.780)

    def chest_reward_confirm_button(self) -> tuple[int, int]:
        """排位胜利宝箱奖励弹窗确认按钮坐标。"""
        return self._rel_override("chest_reward_confirm_button", 0.500, 0.800)

    def post_match_continue_button(self) -> tuple[int, int]:
        """对局结算后返回大厅/继续按钮坐标（与 rematch_button 共用单一真源）。"""
        return self.rematch_button()
