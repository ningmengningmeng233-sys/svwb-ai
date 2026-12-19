"""本地 127.0.0.1:8765 中文 SVWB 人机试炼台服务端。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

from svwb_ai import swb_core
from svwb_ai.actuator.executor import ActuatorController
from svwb_ai.brain.router import BrainDecision, BrainRouter, action_to_chinese
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks import DeckRegistry, DeckSpec, decode_any_deckcode
from svwb_ai.decks.registry import CLASS_NAMES_CN
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.rl import ensure_bundle_loaded

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class MatchSession:
    """单局试炼台会话状态。"""

    match_id: str
    game: swb_core.Game
    my_deck: list[int]
    my_class: int
    my_name: str
    opp_deck: list[int]
    opp_class: int
    opp_name: str
    seed: int
    logs: list[str] = field(default_factory=list)


class WorkbenchState:
    """试炼台共享状态与对局管理（线程安全）。"""

    def __init__(
        self,
        router: BrainRouter | None = None,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
        actuator: ActuatorController | None = None,
        ledger: MatchLedger | None = None,
    ) -> None:
        ensure_bundle_loaded()
        self._norm = normalizer or CardNormalizer.default()
        self._reg = registry or DeckRegistry.default()
        self._router = router or BrainRouter(registry=self._reg, normalizer=self._norm)
        self._lock = threading.Lock()
        self._matches: dict[str, MatchSession] = {}
        self._actuator = actuator or ActuatorController()
        self._ledger = ledger or MatchLedger(normalizer=self._norm)

    def attach_ledger(self, ledger: MatchLedger) -> None:
        with self._lock:
            self._ledger = ledger

    def get_actuator_status(self) -> dict[str, Any]:
        with self._lock:
            return self._actuator.status_dict(self._ledger)

    def configure_actuator(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._actuator.update_config(
                risk_acknowledged=payload.get("risk_acknowledged"),
                max_games=payload.get("max_games"),
                max_losses=payload.get("max_losses"),
                skip_reward_overlay=payload.get("skip_reward_overlay"),
            )
            if "enabled" in payload:
                want_enable = bool(payload["enabled"])
                if want_enable:
                    ok, msg = self._actuator.enable(
                        self._ledger,
                        risk_acknowledged=payload.get("risk_acknowledged"),
                    )
                    if not ok:
                        raise ValueError(msg)
                else:
                    self._actuator.disable("总控台手动关闭")
            return {
                "ok": True,
                "actuator": self._actuator.status_dict(self._ledger),
            }

    def _deck_lookup(self) -> dict[str, DeckSpec]:
        by_id: dict[str, DeckSpec] = {}
        for d in self._reg.ace_decks().values():
            by_id[d.id] = d
        for d in self._reg.meta_archetypes():
            by_id.setdefault(d.id, d)
        return by_id

    def _resolve_deck_input(
        self,
        deck_id: str | None,
        deck_code: str | None,
        default_id: str,
    ) -> tuple[int, list[int], str]:
        if deck_code and deck_code.strip():
            cls_id, cards = decode_any_deckcode(deck_code.strip(), normalizer=self._norm)
            errs = self._reg.validate_unlimited(cls_id, cards)
            if errs:
                raise ValueError("；".join(errs))
            matched, _sim = self._reg.match_ace_archetype(cls_id, cards)
            label = f"自定义{CLASS_NAMES_CN.get(cls_id, '')}" + (f"（命中 {matched}）" if matched else "")
            return cls_id, cards, label

        lookup = self._deck_lookup()
        target_id = (deck_id or default_id).strip()
        spec = lookup.get(target_id)
        if spec is None:
            raise ValueError(f"未找到指定卡组：{target_id}")
        return spec.class_id, list(spec.cards), spec.name

    def _enrich_view(self, game: swb_core.Game) -> dict[str, Any]:
        """将 live_view 与卡牌中文名、合法动作描述融合，严格遵守隐藏信息边界。"""
        view = json.loads(swb_core.live_view(game, 0))
        me = view.get("me") or {}
        opp = view.get("opp") or {}

        # 丰富我方手牌信息
        hand_ids = me.get("hand") or []
        hand_info = me.get("hand_info") or []
        hand_cards: list[dict[str, Any]] = []
        for idx, cid in enumerate(hand_ids):
            info = self._norm.card_info(int(cid)) or {}
            hi = hand_info[idx] if idx < len(hand_info) else {}
            hand_cards.append(
                {
                    "slot": idx,
                    "card_id": int(cid),
                    "name": self._norm.card_name_cn(int(cid)),
                    "cost": int(hi.get("cost", info.get("cost", 0))),
                    "base_cost": int(info.get("cost", 0)),
                    "card_type": str(info.get("card_type", "")),
                    "attack": info.get("attack"),
                    "life": info.get("life"),
                    "keywords": list(info.get("keywords") or []),
                    "spellboost": int(hi.get("spellboost", 0)),
                }
            )
        me["hand_cards"] = hand_cards
        me["class_name"] = CLASS_NAMES_CN.get(int(me.get("class_id", 0)), "未知")

        # 丰富双方场上单位信息
        for side in (me, opp):
            side["class_name"] = CLASS_NAMES_CN.get(int(side.get("class_id", 0)), "未知")
            rich_board = []
            for idx, item in enumerate(side.get("board") or []):
                cid = int(item.get("card", 0))
                info = self._norm.card_info(cid) or {}
                enriched = dict(item)
                enriched["slot"] = idx
                enriched["name"] = self._norm.card_name_cn(cid)
                enriched["cost"] = int(info.get("cost", 0))
                enriched["keywords"] = list(info.get("keywords") or [])
                rich_board.append(enriched)
            side["board_cards"] = rich_board

        legal = game.legal_actions() if not game.terminated else []
        legal_cn = [
            {"action_id": int(aid), "text_cn": action_to_chinese(game, int(aid), self._norm)}
            for aid in legal
        ]

        # 从公开可见区域提取对手已亮出卡牌计数
        opp_rev_counts = Counter(int(c) for c in (opp.get("revealed") or []))
        opp["revealed_summary"] = [
            {
                "card_id": cid,
                "name": self._norm.card_name_cn(cid),
                "count": cnt,
                "cost": int((self._norm.card_info(cid) or {}).get("cost", 0)),
            }
            for cid, cnt in opp_rev_counts.most_common()
        ]

        view["terminated"] = bool(game.terminated)
        view["winner"] = game.winner
        view["decision_player"] = int(game.decision_player)
        view["legal_actions"] = [int(a) for a in legal]
        view["legal_actions_cn"] = legal_cn
        return view

    def get_status(self) -> dict[str, Any]:
        aces = [
            {
                "id": d.id,
                "name": d.name,
                "class_id": d.class_id,
                "class_name": CLASS_NAMES_CN.get(d.class_id, ""),
                "archetype": d.archetype,
                "description": d.description,
            }
            for d in self._reg.ace_decks().values()
        ]
        metas = [
            {
                "id": d.id,
                "name": d.name,
                "class_id": d.class_id,
                "class_name": CLASS_NAMES_CN.get(d.class_id, ""),
                "archetype": d.archetype,
                "description": d.description,
            }
            for d in self._reg.meta_archetypes()
        ]
        with self._lock:
            active_matches = len(self._matches)
        return {
            "ok": True,
            "ace_decks": aces,
            "meta_decks": metas,
            "available_models": self._router.available_models(),
            "classes": {str(k): v for k, v in CLASS_NAMES_CN.items() if k >= 1},
            "active_matches": active_matches,
            "actuator": self.get_actuator_status(),
        }

    def import_deck(self, payload: dict[str, Any]) -> dict[str, Any]:
        code = str(payload.get("deck_code") or payload.get("code") or "").strip()
        if not code:
            raise ValueError("请输入卡组码、分享链接或卡牌 ID 列表")
        fb_cls = payload.get("fallback_class_id")
        cls_id, cards = decode_any_deckcode(
            code,
            normalizer=self._norm,
            fallback_class_id=int(fb_cls) if fb_cls is not None else None,
        )
        errors = self._reg.validate_unlimited(cls_id, cards)
        matched_ace, sim = self._reg.match_ace_archetype(cls_id, cards)

        counts = Counter(cards)
        card_details = []
        for cid, qty in sorted(
            counts.items(),
            key=lambda kv: (int((self._norm.card_info(kv[0]) or {}).get("cost", 99)), kv[0]),
        ):
            info = self._norm.card_info(cid) or {}
            card_details.append(
                {
                    "card_id": cid,
                    "name": self._norm.card_name_cn(cid),
                    "cost": int(info.get("cost", 0)),
                    "card_type": str(info.get("card_type", "")),
                    "qty": qty,
                }
            )

        return {
            "ok": True,
            "class_id": cls_id,
            "class_name": CLASS_NAMES_CN.get(cls_id, "中立"),
            "cards": cards,
            "card_details": card_details,
            "errors": errors,
            "valid": len(errors) == 0,
            "matched_ace": matched_ace,
            "similarity": round(float(sim), 4),
        }

    def new_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        my_cls, my_cards, my_name = self._resolve_deck_input(
            payload.get("my_deck_id"),
            payload.get("my_deck_code"),
            default_id="dragon_ramp",
        )
        opp_cls, opp_cards, opp_name = self._resolve_deck_input(
            payload.get("opp_deck_id"),
            payload.get("opp_deck_code"),
            default_id="sword_midrange",
        )
        seed = int(payload.get("seed", int(time.time()) & 0xFFFF_FFFF))
        first = int(payload.get("first", 0))
        if first not in (0, 1):
            first = 0

        game = swb_core.new_game(my_cards, my_cls, opp_cards, opp_cls, seed, first)
        match_id = uuid.uuid4().hex[:12]
        session = MatchSession(
            match_id=match_id,
            game=game,
            my_deck=my_cards,
            my_class=my_cls,
            my_name=my_name,
            opp_deck=opp_cards,
            opp_class=opp_cls,
            opp_name=opp_name,
            seed=seed,
            logs=[f"新对局已创建：{my_name} vs {opp_name}（{'我方先手' if first == 0 else '敌方先手'}）"],
        )

        # 若敌方先进入决策（如敌方先手换牌），可选立即自动帮敌方换牌
        opp_actions_cn: list[str] = []
        if bool(payload.get("auto_opp", True)):
            opp_actions_cn = self._advance_opponent_turns(session)

        with self._lock:
            self._matches[match_id] = session
            view = self._enrich_view(session.game)
            logs = list(session.logs[-30:])

        return {
            "ok": True,
            "match_id": match_id,
            "my_deck_name": my_name,
            "opp_deck_name": opp_name,
            "state": view,
            "legal_actions": view["legal_actions"],
            "legal_actions_cn": view["legal_actions_cn"],
            "opp_actions_cn": opp_actions_cn,
            "logs": logs,
        }

    def _get_session(self, match_id: str) -> MatchSession:
        with self._lock:
            sess = self._matches.get(match_id)
        if sess is None:
            raise KeyError(f"对局不存在或已过期：{match_id}")
        return sess

    def _opp_revealed_from_game(self, game: swb_core.Game) -> dict[int, int]:
        view = json.loads(swb_core.live_view(game, 0))
        opp = view.get("opp") or {}
        return dict(Counter(int(c) for c in (opp.get("revealed") or [])))

    def _advance_opponent_turns(self, session: MatchSession, max_steps: int = 40) -> list[str]:
        """当轮到 AI 对手（seat 1）行动时，用精算大脑自动代打直到轮回我方或终局。"""
        opp_actions_cn: list[str] = []
        g = session.game
        steps = 0
        while not g.terminated and g.decision_player == 1 and steps < max_steps:
            # 仅传入对我方公开可见的线索（我方亮出牌，避免泄密）
            view_opp = json.loads(swb_core.live_view(g, 1))
            my_rev = dict(Counter(int(c) for c in ((view_opp.get("opp") or {}).get("revealed") or [])))
            dec = self._router.decide(
                game=g,
                my_deck_cards=session.opp_deck,
                my_class=session.opp_class,
                opp_class=session.my_class,
                opp_revealed=my_rev,
                time_budget_ms=500,
            )
            act = dec.recommended_action
            legal = g.legal_actions()
            if not legal:
                break
            if act not in legal:
                act = legal[0]
            txt = action_to_chinese(g, act, self._norm)
            g.step(act)
            msg = f"【敌方 AI】{txt}"
            opp_actions_cn.append(msg)
            session.logs.append(msg)
            steps += 1
        return opp_actions_cn

    def ai_analyze(self, payload: dict[str, Any]) -> dict[str, Any]:
        match_id = str(payload.get("match_id") or "")
        budget = int(payload.get("time_budget_ms", 1200))
        with self._lock:
            sess = self._matches.get(match_id)
            if sess is None:
                raise KeyError(f"对局不存在或已过期：{match_id}")
            game_copy = sess.game.clone_game()
            my_deck = list(sess.my_deck)
            my_cls = sess.my_class
            opp_cls = sess.opp_class

        opp_rev = self._opp_revealed_from_game(game_copy)
        dec: BrainDecision = self._router.decide(
            game=game_copy,
            my_deck_cards=my_deck,
            my_class=my_cls,
            opp_class=opp_cls,
            opp_revealed=opp_rev,
            time_budget_ms=budget,
        )
        return {
            "ok": True,
            "recommended_action": int(dec.recommended_action),
            "win_prob": round(float(dec.win_prob), 4),
            "is_lethal": bool(dec.is_lethal),
            "steps_cn": [
                {
                    "action_id": int(s.action_id),
                    "text_cn": s.text_cn,
                    "q_value": round(float(s.q_value), 4),
                }
                for s in dec.steps_cn
            ],
            "routed_model": dec.routed_model,
            "opp_top_archetypes": [
                {"name": name, "prob": round(float(prob), 4)}
                for name, prob in dec.opp_top_archetypes
            ],
            "opp_warnings_cn": list(dec.opp_warnings_cn),
            "elapsed_ms": round(float(dec.elapsed_ms), 2),
        }

    def step_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        match_id = str(payload.get("match_id") or "")
        if "action_id" not in payload:
            raise ValueError("缺少 action_id 参数")
        action_id = int(payload["action_id"])
        auto_opp = bool(payload.get("auto_opp", True))

        with self._lock:
            sess = self._matches.get(match_id)
            if sess is None:
                raise KeyError(f"对局不存在或已过期：{match_id}")
            g = sess.game
            if g.terminated:
                raise ValueError("当前对局已结束，请开启新对局")
            legal = g.legal_actions()
            if action_id not in legal:
                raise ValueError(f"动作 {action_id} 在当前状态下不合法")

            actor = "我方" if g.decision_player == 0 else "敌方"
            txt = action_to_chinese(g, action_id, self._norm)
            g.step(action_id)
            sess.logs.append(f"【{actor}】{txt}")

            opp_actions_cn: list[str] = []
            if auto_opp and not g.terminated and g.decision_player == 1:
                opp_actions_cn = self._advance_opponent_turns(sess)

            if g.terminated:
                win_msg = "我方获胜！" if g.winner == 0 else "敌方获胜！"
                sess.logs.append(f"对局结束：{win_msg}")

            view = self._enrich_view(g)
            opp_rev = self._opp_revealed_from_game(g)
            logs = list(sess.logs[-30:])

        return {
            "ok": True,
            "state": view,
            "legal_actions": view["legal_actions"],
            "legal_actions_cn": view["legal_actions_cn"],
            "opp_actions_cn": opp_actions_cn,
            "opp_revealed": {str(k): v for k, v in opp_rev.items()},
            "logs": logs,
        }


def _make_handler(state: WorkbenchState) -> type[BaseHTTPRequestHandler]:
    class WorkbenchHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # 保持测试与控制台输出整洁
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "资源不存在"})
                return
            mime, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                mime = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                mime = "text/css; charset=utf-8"
            elif path.suffix == ".html":
                mime = "text/html; charset=utf-8"
            raw = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            if length > 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON 请求体必须为对象")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                self._send_file(_STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (_STATIC_DIR / rel).resolve()
                if _STATIC_DIR.resolve() not in target.parents:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "非法路径"})
                    return
                self._send_file(target)
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, state.get_status())
                return
            if path == "/api/actuator/status":
                self._send_json(HTTPStatus.OK, {"ok": True, **state.get_actuator_status()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_json_body()
                if path == "/api/decks/import":
                    res = state.import_deck(payload)
                elif path == "/api/match/new":
                    res = state.new_match(payload)
                elif path == "/api/match/ai_analyze":
                    res = state.ai_analyze(payload)
                elif path == "/api/match/step":
                    res = state.step_match(payload)
                elif path in ("/api/actuator/config", "/api/actuator/toggle"):
                    res = state.configure_actuator(payload)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})
                    return
                self._send_json(HTTPStatus.OK, res)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"服务端异常：{exc}"})

    return WorkbenchHandler


def create_workbench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    state: WorkbenchState | None = None,
) -> ThreadingHTTPServer:
    """创建本地中文 SVWB 人机对战与 AI 透视试炼台 HTTP 服务。"""
    wb_state = state or WorkbenchState()
    handler_cls = _make_handler(wb_state)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="SVWB 本地中文 AI 对战试炼台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    srv = create_workbench_server(host=args.host, port=args.port)
    actual_host, actual_port = srv.server_address
    print(f"SVWB 本地中文 AI 试炼台已启动：http://{actual_host}:{actual_port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
