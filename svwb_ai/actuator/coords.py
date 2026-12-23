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
        "rematch_button",
        "reward_skip_point",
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

    @classmethod
    def from_client_rect(
        cls,
        left: int,
        top: int,
        width: int,
        height: int,
        *,
        overrides: Mapping[str, Any] | None = None,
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

        return cls(
            client_left=int(left),
            client_top=int(top),
            client_width=w,
            client_height=h,
            origin_x=origin_x,
            origin_y=origin_y,
            active_w=active_w,
            active_h=active_h,
            overrides=_validate_override_mapping(overrides),
        )

    @classmethod
    def from_hwnd(
        cls,
        hwnd: int,
        *,
        overrides: Mapping[str, Any] | None = None,
    ) -> BoardCoordMapper:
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
        return cls.from_client_rect(int(pt.x), int(pt.y), width, height, overrides=overrides)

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
        """大厅左侧「任务」入口按钮坐标。"""
        return self._rel_override("lobby_missions_button", 0.065, 0.250)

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
