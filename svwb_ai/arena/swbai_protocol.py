"""`SZBAI/swbai-protocol` 标准双赛制 AI 擂台适配器（Stdio JSON-Lines + WebSocket 帧 + RiichiLab 时间银行）。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import sys
import time
from typing import Any, Callable, Mapping, TextIO

from svwb_ai import swb_core
from svwb_ai.brain.router import BrainDecision, BrainRouter
from svwb_ai.decks.registry import DeckRegistry

PROTOCOL_VERSION = "swbai-protocol/1.0"
SUPPORTED_FORMATS = frozenset({"rotation", "rotation_s11", "unlimited"})


@dataclass
class RiichiLabTimebank:
    """RiichiLab 风格思考时间银行：每步先消耗免费宽限期 grace_ms，超出部分才扣减总时间库 bank_ms。"""

    grace_ms: int = 2000
    bank_ms: int = 60_000
    min_budget_ms: int = 120
    max_budget_ms: int = 4500
    used_bank_ms: int = 0
    moves_completed: int = 0

    @property
    def remaining_bank_ms(self) -> int:
        return max(0, int(self.bank_ms) - int(self.used_bank_ms))

    def allocate_budget_ms(
        self,
        *,
        turn: int,
        legal_count: int,
        phase: str = "main",
    ) -> int:
        """按回合复杂度与剩余银行水位动态分配本步搜索预算（毫秒）。"""
        if legal_count <= 1:
            return self.min_budget_ms
        if str(phase).lower() == "mulligan":
            return min(self.grace_ms, max(self.min_budget_ms, 800))

        rem = self.remaining_bank_ms
        # 预估剩余复杂度步数（避免前半局挥霍光时间库）
        est_remaining_complex_moves = max(6, 26 - min(20, int(turn) * 2))
        bank_share = rem // est_remaining_complex_moves

        complexity_scale = 1.0
        if legal_count >= 12 or turn >= 6:
            complexity_scale = 1.35
        elif legal_count <= 3:
            complexity_scale = 0.45

        # 宽限期保底（留 200ms 通信/序列化安全余量） + 动态银行配额，并受剩余总时钟硬上限钳制
        safe_grace = max(self.min_budget_ms, int(self.grace_ms) - 200)
        hard_clock_cap = max(self.min_budget_ms, int(self.grace_ms) + rem - 200)
        raw = int(round((safe_grace * 0.75 + bank_share) * complexity_scale))
        if rem < 3000:
            raw = min(raw, safe_grace)
        return max(self.min_budget_ms, min(self.max_budget_ms, hard_clock_cap, raw))

    def consume(self, elapsed_ms: float) -> dict[str, int]:
        """按真实耗时结算本步：<= grace_ms 零扣银行，> grace_ms 仅扣超额部分。"""
        el = max(0, int(round(float(elapsed_ms))))
        over = max(0, el - int(self.grace_ms))
        self.used_bank_ms = min(int(self.bank_ms), int(self.used_bank_ms) + over)
        self.moves_completed += 1
        return {
            "elapsed_ms": el,
            "grace_ms": int(self.grace_ms),
            "bank_deducted_ms": over,
            "remaining_bank_ms": self.remaining_bank_ms,
        }

    def to_dict(self) -> dict[str, int]:
        return {
            "grace_ms": int(self.grace_ms),
            "bank_ms": int(self.bank_ms),
            "used_bank_ms": int(self.used_bank_ms),
            "remaining_bank_ms": self.remaining_bank_ms,
            "moves_completed": int(self.moves_completed),
        }


DeciderFn = Callable[[Mapping[str, Any], int], dict[str, Any]]


class SwbaiProtocolAdapter:
    """SZBAI/swbai-protocol 协议适配器，统一支持 Stdio 与 WebSocket 双传输通道。"""

    def __init__(
        self,
        *,
        router: BrainRouter | None = None,
        registry: DeckRegistry | None = None,
        decider: DeciderFn | None = None,
        agent_name: str = "svwb-ai",
        default_format: str = "rotation_s11",
        timebank: RiichiLabTimebank | None = None,
    ) -> None:
        self._router = router
        self._registry = registry
        self._decider = decider
        self.agent_name = str(agent_name or "svwb-ai")
        self.battle_format = str(default_format or "rotation_s11")
        self.timebank = timebank or RiichiLabTimebank()
        self._my_deck_cards: list[int] = []
        self._my_class: int = 0
        self._games_finished: int = 0
        self._running: bool = True

    def _ensure_router(self) -> BrainRouter:
        if self._router is None:
            self._router = BrainRouter()
        return self._router

    @staticmethod
    def _parse_legal_actions(raw: Any) -> list[int]:
        if raw is None:
            return []
        if not isinstance(raw, (list, tuple)):
            raise ValueError("legal_actions 必须为整数列表")
        out: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("legal_actions 元素必须为整数")
            out.append(int(item))
        return out

    def _default_decide(self, msg: Mapping[str, Any], budget_ms: int) -> dict[str, Any]:
        legal = self._parse_legal_actions(msg.get("legal_actions"))
        live_spec = msg.get("live_spec") or msg.get("state")
        if isinstance(live_spec, Mapping) and "me" in live_spec and "opp" in live_spec:
            try:
                game = swb_core.live_build(json.dumps(live_spec, ensure_ascii=False))
                me = live_spec.get("me") if isinstance(live_spec.get("me"), Mapping) else {}
                opp = live_spec.get("opp") if isinstance(live_spec.get("opp"), Mapping) else {}
                my_cls = int(me.get("class_id", self._my_class))
                opp_cls = int(opp.get("class_id", 0))
                deck_cards = list(self._my_deck_cards) or [
                    int(c) for c in (me.get("deck_list") or ()) if isinstance(c, int) and not isinstance(c, bool)
                ]
                opp_rev_list = opp.get("revealed") or ()
                opp_rev: dict[int, int] = {}
                for cid in opp_rev_list:
                    if isinstance(cid, int) and not isinstance(cid, bool):
                        opp_rev[int(cid)] = opp_rev.get(int(cid), 0) + 1
                router = self._ensure_router()
                decision: BrainDecision = router.decide(
                    game=game,
                    my_deck_cards=deck_cards,
                    my_class=my_cls,
                    opp_class=opp_cls,
                    opp_revealed=opp_rev,
                    time_budget_ms=budget_ms,
                )
                chosen = int(decision.recommended_action)
                if legal and chosen not in legal:
                    chosen = legal[0]
                return {
                    "action": chosen,
                    "win_prob": round(float(decision.win_prob), 4),
                    "routed_model": decision.routed_model,
                }
            except Exception:
                # 畸形 live_spec 或单帧引擎异常时安全兜底返回首个合法动作，绝不中断对局进程
                chosen = legal[0] if legal else 0
                return {"action": chosen, "win_prob": 0.5, "routed_model": "error_fallback"}
        # 轻量协议帧（仅给 legal_actions 时安全选择首个合法动作）
        chosen = legal[0] if legal else 0
        return {"action": chosen, "win_prob": 0.5, "routed_model": "protocol_fallback"}

    def handle_message(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        """处理单条 `swbai-protocol` JSON 消息并返回标准应答字典（永不因畸形帧崩溃进程）。"""
        try:
            return self._handle_message_inner(msg)
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            return {"type": "error", "error": f"协议字段无效: {exc}"}

    def _handle_message_inner(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(msg, Mapping):
            return {"type": "error", "error": "消息必须为 JSON 对象"}
        mtype = str(msg.get("type") or msg.get("op") or "").strip().lower()

        if mtype == "ping":
            return {"type": "pong", "ts_ms": int(time.time() * 1000)}

        if mtype in ("hello", "init", "start_game"):
            fmt = str(msg.get("format") or self.battle_format).strip().lower()
            if fmt not in SUPPORTED_FORMATS:
                return {"type": "error", "error": f"不支持的赛制: {fmt}（支持 rotation / rotation_s11 / unlimited）"}
            self.battle_format = fmt
            grace_raw = msg.get("grace_ms")
            if isinstance(grace_raw, int) and not isinstance(grace_raw, bool) and grace_raw >= 0:
                self.timebank.grace_ms = int(grace_raw)
            bank_raw = msg.get("bank_ms")
            if isinstance(bank_raw, int) and not isinstance(bank_raw, bool) and bank_raw >= 0:
                self.timebank.bank_ms = int(bank_raw)
            self.timebank.used_bank_ms = 0
            self.timebank.moves_completed = 0
            raw_deck = msg.get("deck_cards") or msg.get("deck")
            if isinstance(raw_deck, list):
                self._my_deck_cards = [int(c) for c in raw_deck if isinstance(c, int) and not isinstance(c, bool)]
            cls_raw = msg.get("class_id")
            if isinstance(cls_raw, int) and not isinstance(cls_raw, bool):
                self._my_class = int(cls_raw)
            return {
                "type": "hello_ack" if mtype == "hello" else "init_ack",
                "protocol": PROTOCOL_VERSION,
                "agent": self.agent_name,
                "format": self.battle_format,
                "supported_formats": sorted(SUPPORTED_FORMATS),
                "timebank": self.timebank.to_dict(),
            }

        if mtype in ("request_action", "state", "step"):
            t0 = time.perf_counter()
            seq = msg.get("seq", 0)
            legal = self._parse_legal_actions(msg.get("legal_actions"))
            live_spec = msg.get("live_spec")
            live_spec_map = live_spec if isinstance(live_spec, Mapping) else {}
            turn_raw = msg.get("turn") if msg.get("turn") is not None else live_spec_map.get("turn", 1)
            if isinstance(turn_raw, bool):
                raise ValueError("turn 不能为布尔值")
            turn = max(1, int(turn_raw or 1))
            phase = str(msg.get("phase") or live_spec_map.get("phase", "main") or "main")
            budget_ms = self.timebank.allocate_budget_ms(
                turn=turn,
                legal_count=len(legal),
                phase=phase,
            )
            dec = self._decider(msg, budget_ms) if self._decider is not None else self._default_decide(msg, budget_ms)
            action_id = int(dec.get("action", legal[0] if legal else 0))
            if legal and action_id not in legal:
                action_id = legal[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tb_info = self.timebank.consume(elapsed_ms)
            return {
                "type": "action",
                "seq": seq,
                "action": action_id,
                "legal_index": legal.index(action_id) if action_id in legal else 0,
                "win_prob": dec.get("win_prob", 0.5),
                "routed_model": dec.get("routed_model", "local"),
                "budget_ms": budget_ms,
                "elapsed_ms": round(elapsed_ms, 2),
                "timebank": tb_info,
            }

        if mtype in ("game_over", "end_game"):
            self._games_finished += 1
            return {
                "type": "game_over_ack",
                "games_finished": self._games_finished,
                "timebank": self.timebank.to_dict(),
            }

        if mtype in ("shutdown", "quit", "bye"):
            self._running = False
            return {"type": "shutdown_ack", "games_finished": self._games_finished}

        return {"type": "error", "error": f"未知协议消息类型: {mtype}"}

    def handle_ws_message(self, raw_text: str) -> str:
        """处理单帧 WebSocket 文本消息并返回 JSON 应答帧。"""
        try:
            obj = json.loads(str(raw_text or ""))
        except ValueError as exc:
            return json.dumps({"type": "error", "error": f"JSON 解析失败: {exc}"}, ensure_ascii=False)
        resp = self.handle_message(obj)
        return json.dumps(resp, ensure_ascii=False)

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> int:
        """运行 Stdio JSON-Lines 主循环（按行读入请求、即时写回并 flush，支持单元测试注入 StringIO）。"""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout
        processed = 0
        self._running = True
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            reply = self.handle_ws_message(line)
            writer.write(reply + "\n")
            writer.flush()
            processed += 1
            if not self._running:
                break
        return processed
