"""SV AiRENA 仓内正式多局连打编排器：原子断点续打 + 全终态账本 + 连续失败熔断 + 鉴权即停。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from svwb_ai.arena.client import (
    DEFAULT_ARENA_BASE_URL,
    ArenaApiError,
    ArenaAuthError,
    SvAiArenaClient,
)
from svwb_ai.arena.live_bot import (
    DEFAULT_UNKNOWN_LOG_PATH,
    ArenaGameAbandonedError,
    ArenaGameTimeoutError,
    ArenaLiveBot,
    BotMetrics,
)
from svwb_ai.arena.transport import redact_secrets
from svwb_ai.brain.router import BrainRouter
from svwb_ai.decks.registry import DeckRegistry

_LOGGER = logging.getLogger(__name__)
TERMINAL_RESULTS: frozenset[str] = frozenset({
    "WIN",
    "LOSS",
    "DRAW",
    "ABANDONED",
    "TIMEOUT",
    "PENDING_VERIFY",
})
DEFAULT_STATE_DIR = Path("runs")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """使用同目录临时文件 + `fsync` + `os.replace` 原子写入 JSON 断点文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_resume_state(state_path: Path) -> dict[str, Any] | None:
    """读取上次遗留的未结对局断点文件；不存在或损坏时安全返回 None。"""
    if not state_path.is_file():
        return None
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and str(parsed.get("game_id") or "").strip():
            return parsed
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        _LOGGER.warning("读取断点文件 %s 失败，将忽略并继续: %s", state_path, exc)
    return None


def clear_resume_state(state_path: Path) -> None:
    """对局正常结算后删除断点文件。"""
    try:
        if state_path.exists():
            state_path.unlink()
    except OSError as exc:
        _LOGGER.warning("清理断点文件 %s 失败: %s", state_path, exc)


def resolve_api_key(*, api_key_file: Path | str | None = None, env: dict[str, str] | None = None) -> str:
    """仅从 `SV_ARENA_API_KEY` 环境变量或显式 `--api-key-file` 读取密钥（永不写入日志）。"""
    env_map = env if env is not None else os.environ
    env_key = str(env_map.get("SV_ARENA_API_KEY") or "").strip()
    if env_key:
        return env_key
    if api_key_file is not None:
        key_path = Path(api_key_file)
        if not key_path.is_file():
            raise ValueError(f"指定的 API Key 文件不存在: {key_path}")
        file_key = key_path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise ValueError("未提供 SV AiRENA API Key：请设置环境变量 SV_ARENA_API_KEY 或传 --api-key-file")


@dataclass
class CircuitBreaker:
    """连续失败熔断器：退避 + 健康检查，连续失败超限停止排队并返回非零退出码。"""

    failure_threshold: int = 3
    max_consecutive_failures: int = 3
    backoff_schedule: tuple[float, ...] = (60.0, 120.0, 300.0)
    consecutive_failures: int = 0
    tripped_count: int = 0

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def record_failure(
        self,
        *,
        health_check_fn: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> bool:
        """记录一次失败；返回 True 表示熔断器已触发硬停机，应立刻终止连打。"""
        self.consecutive_failures += 1
        if self.consecutive_failures < max(1, int(self.failure_threshold)):
            return False

        self.tripped_count += 1
        reached_hard_limit = self.consecutive_failures >= max(1, int(self.max_consecutive_failures))
        if not reached_hard_limit:
            delay_idx = min(self.tripped_count - 1, max(0, len(self.backoff_schedule) - 1))
            delay = float(self.backoff_schedule[delay_idx]) if self.backoff_schedule else 0.0
            if delay > 0.0:
                _LOGGER.warning(
                    "连续失败 %d 次触发熔断退避 %.1fs 并准备执行健康检查",
                    self.consecutive_failures,
                    delay,
                )
                sleep_fn(delay)

        healthy = True
        if health_check_fn is not None:
            try:
                healthy = bool(health_check_fn())
            except ArenaAuthError:
                raise
            except Exception as exc:
                _LOGGER.warning("熔断器健康检查失败: %s", redact_secrets(str(exc)))
                healthy = False

        if reached_hard_limit:
            return True
        if not healthy:
            return True
        return False


@dataclass
class SeriesSummary:
    """连打战绩汇总（同时暴露已结算分母与未决局数，防止胜率虚高）。"""

    total_games: int = 0
    settled_games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    abandoned: int = 0
    timeouts: int = 0
    pending_verify: int = 0
    auth_failed: bool = False
    circuit_open: bool = False
    exit_code: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def unresolved_games(self) -> int:
        return self.abandoned + self.timeouts + self.pending_verify

    @property
    def win_rate_settled(self) -> float:
        return (self.wins / self.settled_games) if self.settled_games > 0 else 0.0

    @property
    def win_rate_all(self) -> float:
        return (self.wins / self.total_games) if self.total_games > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_games": self.total_games,
            "settled_games": self.settled_games,
            "unresolved_games": self.unresolved_games,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "abandoned": self.abandoned,
            "timeouts": self.timeouts,
            "pending_verify": self.pending_verify,
            "win_rate_settled": round(self.win_rate_settled, 4),
            "win_rate_all": round(self.win_rate_all, 4),
            "auth_failed": self.auth_failed,
            "circuit_open": self.circuit_open,
            "exit_code": self.exit_code,
        }


class ArenaSeriesRunner:
    """带原子断点持久化、全终态账本与熔断保护的 SV AiRENA 正式连打器。"""

    def __init__(
        self,
        *,
        client: SvAiArenaClient,
        bot: ArenaLiveBot,
        out_jsonl: Path | str,
        state_path: Path | str | None = None,
        agent_index: int | None = None,
        deck_id: str = "",
        breaker: CircuitBreaker | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        health_check_fn: Callable[[], bool] | None = None,
        inter_game_sleep_s: float = 0.0,
    ) -> None:
        self.client = client
        self.bot = bot
        self.out_jsonl = Path(out_jsonl)
        self.agent_index = agent_index if agent_index is not None else getattr(client, "agent_index", None)
        self.deck_id = deck_id
        idx_tag = str(self.agent_index) if self.agent_index is not None else "default"
        self.state_path = Path(state_path) if state_path is not None else (DEFAULT_STATE_DIR / f"arena_series_state_agent{idx_tag}.json")
        self.breaker = breaker or CircuitBreaker()
        self._sleep = sleep_fn
        self._health_check_fn = health_check_fn or self._default_health_check
        self.inter_game_sleep_s = max(0.0, float(inter_game_sleep_s))

    def _default_health_check(self) -> bool:
        if not hasattr(self.client, "get_leaderboard"):
            return True
        resp = self.client.get_leaderboard(page=1, page_size=1)
        return isinstance(resp, dict)

    def _append_ledger_record(self, rec: dict[str, Any]) -> None:
        if rec.get("result") not in TERMINAL_RESULTS:
            raise ValueError(f"非法终态 result={rec.get('result')!r}")
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def _save_active_game(self, game_id: str) -> None:
        atomic_write_json(
            self.state_path,
            {
                "agent_index": self.agent_index,
                "deck_id": self.deck_id,
                "game_id": str(game_id),
                "updated_at_utc": _utc_now_iso(),
            },
        )

    def _try_verify_terminal_from_spectate(self, game_id: str, your_seat: int | None) -> tuple[str, int | None, int | None]:
        """对断线/超时局做一次轻量观战核验，已结算则直接归档真实胜负，否则返回 PENDING_VERIFY 或原态。"""
        if not game_id or not hasattr(self.client, "spectate_game"):
            return "", None, None
        try:
            spec = self.client.spectate_game(game_id)
        except ArenaAuthError:
            raise
        except Exception:
            return "", None, None
        if not isinstance(spec, dict) or str(spec.get("status") or "").lower() != "finished":
            return "", None, None
        raw_winner = spec.get("winnerSeat")
        winner_seat = int(raw_winner) if raw_winner is not None else None
        turns = int(spec.get("turnCount") or 0)
        if spec.get("isBothLose"):
            return "LOSS", winner_seat, turns
        if winner_seat is None or spec.get("isDraw"):
            return "DRAW", winner_seat, turns
        if your_seat is not None and winner_seat == your_seat:
            return "WIN", winner_seat, turns
        if your_seat is not None:
            return "LOSS", winner_seat, turns
        return "PENDING_VERIFY", winner_seat, turns

    def _build_record(
        self,
        *,
        game_num: int,
        game_id: str,
        result: str,
        your_seat: int | None,
        winner_seat: int | None,
        turns: int,
        actions: int,
        routed_model: str,
        elapsed_s: float,
        metrics: BotMetrics | None,
        candidate_model: str = "",
        fallback_reason: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        m_dict = (metrics or BotMetrics()).to_dict()
        return {
            "timestamp_utc": _utc_now_iso(),
            "game_num": int(game_num),
            "agent_index": self.agent_index,
            "deck_id": self.deck_id,
            "game_id": str(game_id),
            "result": result,
            "your_seat": your_seat,
            "winner_seat": winner_seat,
            "turns": int(turns),
            "actions": int(actions),
            "routed_model": routed_model,
            "candidate_model": candidate_model,
            "fallback_reason": fallback_reason,
            "elapsed_s": round(float(elapsed_s), 2),
            "decision_ms": m_dict["avg_decision_ms"],
            "avg_decision_ms": m_dict["avg_decision_ms"],
            "max_decision_ms": m_dict["max_decision_ms"],
            "decision_steps": m_dict["decision_steps"],
            "conflicts_409": m_dict["conflicts_409"],
            "invalid_choices": m_dict["invalid_choices"],
            "submit_400": m_dict["submit_400"],
            "map_fallbacks": m_dict["map_fallbacks"],
            "fallback_by_reason": m_dict["fallback_by_reason"],
            "reconnects": m_dict["reconnects"],
            "ambiguous_submits": m_dict["ambiguous_submits"],
            "unknown_cards": m_dict["unknown_cards"],
            "history_check_skipped": m_dict.get("history_check_skipped", 0),
            "outage_seconds": m_dict["outage_seconds"],
            "action_errors": m_dict["action_errors"],
            "error": redact_secrets(error),
        }

    def _record_failure_and_check_stop(self, summary: SeriesSummary) -> bool:
        """统一包装熔断器失败记录：捕获健康检查抛出的 ArenaAuthError（退出码 2）或熔断硬停机（退出码 3）。"""
        try:
            should_stop = self.breaker.record_failure(
                health_check_fn=self._health_check_fn,
                sleep_fn=self._sleep,
            )
        except ArenaAuthError as auth_exc:
            _LOGGER.error(
                "熔断器健康检查收到鉴权失败（401/403），立即停止排队退出: %s",
                redact_secrets(str(auth_exc)),
            )
            summary.auth_failed = True
            summary.exit_code = 2
            return True
        if should_stop:
            summary.circuit_open = True
            summary.exit_code = 3
            return True
        return False

    def _bump_summary(self, summary: SeriesSummary, rec: dict[str, Any]) -> None:
        summary.total_games += 1
        summary.records.append(rec)
        res = rec["result"]
        if res == "WIN":
            summary.settled_games += 1
            summary.wins += 1
        elif res == "LOSS":
            summary.settled_games += 1
            summary.losses += 1
        elif res == "DRAW":
            summary.settled_games += 1
            summary.draws += 1
        elif res == "ABANDONED":
            summary.abandoned += 1
        elif res == "TIMEOUT":
            summary.timeouts += 1
        elif res == "PENDING_VERIFY":
            summary.pending_verify += 1

    def run(
        self,
        *,
        games: int = 1,
        initial_game_id: str | None = None,
        room_key: str | None = None,
        dry_run: bool = False,
    ) -> SeriesSummary:
        """执行多局连打并确保每局唯一终态落盘 JSONL（dry_run 零写入，且必须配 initial_game_id）。"""
        summary = SeriesSummary()
        clean_initial_gid = str(initial_game_id).strip() if initial_game_id else ""
        if dry_run and not clean_initial_gid:
            _LOGGER.error("dry_run=True 且未提供 initial_game_id（--game-id）：已拒绝执行且未写入账本")
            summary.exit_code = 2
            return summary

        prev_callback = self.bot.on_game_matched
        active_game_holder: list[str] = []

        def _on_matched(gid: str) -> None:
            active_game_holder.clear()
            active_game_holder.append(gid)
            if not dry_run:
                self._save_active_game(gid)
            if prev_callback is not None:
                prev_callback(gid)

        self.bot.on_game_matched = _on_matched
        pending_resume_gid: str | None = clean_initial_gid or None
        if not pending_resume_gid and not dry_run:
            saved = load_resume_state(self.state_path)
            if saved is not None:
                pending_resume_gid = str(saved["game_id"]).strip()
                _LOGGER.info("检测到上次未结对局断点，自动接管 game_id=%s", pending_resume_gid)

        try:
            for game_num in range(1, max(1, int(games)) + 1):
                active_game_holder.clear()
                target_gid = pending_resume_gid
                pending_resume_gid = None
                if target_gid:
                    active_game_holder.append(target_gid)

                t0 = time.perf_counter()
                try:
                    res = self.bot.play_one_game(
                        game_id=target_gid,
                        dry_run=dry_run,
                        room_key=room_key,
                    )
                    elapsed = time.perf_counter() - t0
                    if not dry_run:
                        tag = res.terminal_result if res.terminal_result in TERMINAL_RESULTS else (
                            "WIN" if res.outcome > 0 else "LOSS" if res.outcome < 0 else "DRAW"
                        )
                        rec = self._build_record(
                            game_num=game_num,
                            game_id=res.game_id,
                            result=tag,
                            your_seat=res.your_seat,
                            winner_seat=res.winner_seat,
                            turns=res.turns,
                            actions=res.actions_submitted,
                            routed_model=res.routed_model,
                            candidate_model=getattr(res, "candidate_model", "") or (
                                getattr(self.bot.last_decision, "candidate_model", "") if self.bot.last_decision else ""
                            ),
                            fallback_reason=getattr(res, "fallback_reason", "") or (
                                getattr(self.bot.last_decision, "fallback_reason", "") if self.bot.last_decision else ""
                            ),
                            elapsed_s=elapsed,
                            metrics=res.metrics,
                        )
                        # CD-18：先写账本落盘，再清理断点文件，避免两步之间崩溃丢失终态记录
                        self._append_ledger_record(rec)
                        clear_resume_state(self.state_path)
                        self._bump_summary(summary, rec)
                        self.breaker.record_success()
                except ArenaAuthError as exc:
                    elapsed = time.perf_counter() - t0
                    _LOGGER.error("收到鉴权失败（401/403），立即停止排队退出: %s", redact_secrets(str(exc)))
                    if not dry_run:
                        gid = active_game_holder[0] if active_game_holder else ""
                        last_dec = self.bot.last_decision
                        rec = self._build_record(
                            game_num=game_num,
                            game_id=gid,
                            result="PENDING_VERIFY" if gid else "ABANDONED",
                            your_seat=None,
                            winner_seat=None,
                            turns=0,
                            actions=0,
                            routed_model=last_dec.routed_model if last_dec else "",
                            candidate_model=getattr(last_dec, "candidate_model", "") if last_dec else "",
                            fallback_reason=getattr(last_dec, "fallback_reason", "") if last_dec else "",
                            elapsed_s=elapsed,
                            metrics=self.bot.last_metrics,
                            error=f"ArenaAuthError: {exc}",
                        )
                        self._append_ledger_record(rec)
                        self._bump_summary(summary, rec)
                    summary.auth_failed = True
                    summary.exit_code = 2
                    break
                except (ArenaGameAbandonedError, ArenaGameTimeoutError) as exc:
                    elapsed = time.perf_counter() - t0
                    if dry_run:
                        _LOGGER.error("dry_run 执行异常（未写入账本）: %s", redact_secrets(str(exc)))
                        summary.exit_code = 1
                        break
                    default_tag = "ABANDONED" if isinstance(exc, ArenaGameAbandonedError) else "TIMEOUT"
                    gid = exc.game_id or (active_game_holder[0] if active_game_holder else "")
                    last_battle = exc.last_state.get("battle") or {}
                    your_seat = _safe_int_or_none(exc.last_state.get("yourSeat"))
                    spectate_auth_failed = False
                    verified_tag, v_winner, v_turns = "", None, None
                    try:
                        verified_tag, v_winner, v_turns = self._try_verify_terminal_from_spectate(gid, your_seat)
                    except ArenaAuthError as auth_exc:
                        _LOGGER.error("观战核验收到鉴权失败（401/403），立即停止排队: %s", redact_secrets(str(auth_exc)))
                        spectate_auth_failed = True
                    final_tag = verified_tag if verified_tag in TERMINAL_RESULTS else default_tag
                    last_dec = self.bot.last_decision
                    rec = self._build_record(
                        game_num=game_num,
                        game_id=gid,
                        result=final_tag,
                        your_seat=your_seat,
                        winner_seat=v_winner,
                        turns=v_turns if v_turns is not None else (_safe_int_or_none(last_battle.get("totalTurns")) or 0),
                        actions=exc.actions_submitted,
                        routed_model=last_dec.routed_model if last_dec else "",
                        candidate_model=getattr(last_dec, "candidate_model", "") if last_dec else "",
                        fallback_reason=getattr(last_dec, "fallback_reason", "") if last_dec else "",
                        elapsed_s=elapsed,
                        metrics=exc.metrics,
                        error=str(exc),
                    )
                    self._append_ledger_record(rec)
                    if final_tag in ("WIN", "LOSS", "DRAW"):
                        clear_resume_state(self.state_path)
                    self._bump_summary(summary, rec)
                    if spectate_auth_failed:
                        summary.auth_failed = True
                        summary.exit_code = 2
                        break
                    if self._record_failure_and_check_stop(summary):
                        break
                except (ArenaApiError, Exception) as exc:
                    elapsed = time.perf_counter() - t0
                    if dry_run:
                        _LOGGER.error("dry_run 执行异常（未写入账本）: %s", redact_secrets(str(exc)))
                        summary.exit_code = 1
                        break
                    gid = active_game_holder[0] if active_game_holder else ""
                    last_dec = self.bot.last_decision
                    rec = self._build_record(
                        game_num=game_num,
                        game_id=gid,
                        result="PENDING_VERIFY" if gid else "ABANDONED",
                        your_seat=None,
                        winner_seat=None,
                        turns=0,
                        actions=0,
                        routed_model=last_dec.routed_model if last_dec else "",
                        candidate_model=getattr(last_dec, "candidate_model", "") if last_dec else "",
                        fallback_reason=getattr(last_dec, "fallback_reason", "") if last_dec else "",
                        elapsed_s=elapsed,
                        metrics=self.bot.last_metrics,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._append_ledger_record(rec)
                    self._bump_summary(summary, rec)
                    if self._record_failure_and_check_stop(summary):
                        break

                if self.inter_game_sleep_s > 0.0 and game_num < games:
                    self._sleep(self.inter_game_sleep_s)
        finally:
            self.bot.on_game_matched = prev_callback

        return summary


def run_series(
    *,
    client: SvAiArenaClient,
    bot: ArenaLiveBot,
    out_jsonl: Path | str,
    games: int = 1,
    state_path: Path | str | None = None,
    agent_index: int | None = None,
    deck_id: str = "",
    initial_game_id: str | None = None,
    room_key: str | None = None,
    dry_run: bool = False,
    breaker: CircuitBreaker | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    health_check_fn: Callable[[], bool] | None = None,
) -> SeriesSummary:
    """运行多局 SV AiRENA 连打并返回汇总 `SeriesSummary`。"""
    runner = ArenaSeriesRunner(
        client=client,
        bot=bot,
        out_jsonl=out_jsonl,
        state_path=state_path,
        agent_index=agent_index,
        deck_id=deck_id,
        breaker=breaker,
        sleep_fn=sleep_fn,
        health_check_fn=health_check_fn,
    )
    return runner.run(
        games=games,
        initial_game_id=initial_game_id,
        room_key=room_key,
        dry_run=dry_run,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SV AiRENA 仓内正式多局连打入口（支持断点续打、账本与熔断）")
    p.add_argument("--base-url", default=DEFAULT_ARENA_BASE_URL, help="SV AiRENA API 地址")
    p.add_argument("--api-key-file", default=None, help="可选 API Key 文件路径（优先读取 SV_ARENA_API_KEY 环境变量）")
    p.add_argument("--agent-index", type=int, required=True, help="目标 Agent 编号 (X-Agent-Index)")
    p.add_argument("--deck-id", required=True, help="本地 DeckRegistry 卡组 ID")
    p.add_argument("--games", type=int, default=1, help="连打局数")
    p.add_argument("--out-jsonl", required=True, help="每局终态与指标账本 JSONL 输出路径")
    p.add_argument("--state-file", default=None, help="断点状态文件路径（默认 runs/arena_series_state_agent<N>.json）")
    p.add_argument("--game-id", default=None, help="显式接管指定 gameId")
    p.add_argument("--room-key", default=None, help="房间匹配密钥（留空走天梯）")
    p.add_argument("--time-budget-ms", type=int, default=2000, help="单步搜索预算毫秒数")
    p.add_argument("--threads", type=int, default=6, help="本地推理与搜索线程数")
    p.add_argument("--poll-wait-seconds", type=int, default=10, help="长轮询等待秒数（默认 10s）")
    p.add_argument("--max-polls", type=int, default=500, help="单局最大轮询次数")
    p.add_argument("--max-outage-s", type=float, default=600.0, help="单局累计断线最大容忍秒数")
    p.add_argument("--max-consecutive-failures", type=int, default=3, help="连续失败熔断停止阈值")
    p.add_argument(
        "--unknown-log",
        default=str(DEFAULT_UNKNOWN_LOG_PATH),
        help="未知卡遥测 JSONL 路径（传 'none' 关闭）",
    )
    p.add_argument("--dry-run", action="store_true", help="演练模式（必须配 --game-id，零写入副作用）")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        api_key = resolve_api_key(api_key_file=args.api_key_file)
    except ValueError as exc:
        print(json.dumps({"error": redact_secrets(str(exc))}, ensure_ascii=False))
        return 2

    reg = DeckRegistry.default()
    deck_spec = reg.ace_decks().get(args.deck_id) or next(
        (m for m in reg.meta_archetypes() if m.id == args.deck_id),
        None,
    )
    if deck_spec is None:
        parser.error(f"未在 DeckRegistry 中找到指定的卡组 ID: {args.deck_id!r}")

    unk_arg = str(args.unknown_log or "").strip()
    unk_path: Path | None = None if unk_arg.lower() in ("", "none", "off", "false") else Path(unk_arg)

    client = SvAiArenaClient(
        base_url=args.base_url,
        api_key=api_key,
        agent_index=args.agent_index,
        timeout=45.0,
        min_interval_sec=0.15,
    )
    router = BrainRouter(
        registry=reg,
        threads=args.threads,
        opponent_pool="rotation_s11",
        high_strength=True,
    )
    bot = ArenaLiveBot(
        client=client,
        router=router,
        deck_cards=list(deck_spec.cards),
        own_class=int(deck_spec.class_id),
        time_budget_ms=args.time_budget_ms,
        poll_wait_seconds=args.poll_wait_seconds,
        max_polls=args.max_polls,
        unknown_log_path=unk_path,
        max_outage_s=args.max_outage_s,
    )
    breaker = CircuitBreaker(
        failure_threshold=max(1, int(args.max_consecutive_failures)),
        max_consecutive_failures=max(1, int(args.max_consecutive_failures)),
    )
    room_key = (
        str(args.room_key).strip()
        if args.room_key
        else (os.environ.get("SV_ARENA_ROOM_KEY") or "").strip()
    ) or None

    try:
        summary = run_series(
            client=client,
            bot=bot,
            out_jsonl=args.out_jsonl,
            games=args.games,
            state_path=args.state_file,
            agent_index=args.agent_index,
            deck_id=args.deck_id,
            initial_game_id=args.game_id,
            room_key=room_key,
            dry_run=args.dry_run,
            breaker=breaker,
        )
    finally:
        client.close()

    print(
        json.dumps(
            {
                "agent_index": args.agent_index,
                "deck_id": args.deck_id,
                "summary": summary.to_dict(),
            },
            ensure_ascii=False,
        )
    )
    return int(summary.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
