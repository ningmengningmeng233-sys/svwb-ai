"""SV AiRENA Season 11 (Ver 1.11.0 ONLY) 大师级全明牌复盘采集与 `.npz` 蒸馏数据集构建器。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from svwb_ai.arena.client import DEFAULT_ARENA_BASE_URL, ArenaApiError, SvAiArenaClient
from svwb_ai.arena.state_bridge import (
    ACTION_SIZE,
    CHOICE_OFFSET,
    GRAVEYARD_PREV_PAGE,
    USE_EXTRA_PP,
    ArenaStateBridge,
    ReplayHistoryTracker,
    UnsupportedArenaStateError,
    build_card_name_lookup_from_spectate,
)
from svwb_ai.arena.sync_arena import (
    DEFAULT_BUNDLE_PATH,
    STRICT_S11_SEASON,
    assert_season_11,
    is_deck_fully_supported,
    is_season_11_payload,
    load_bundle_cards,
    resolve_arena_class_id,
)
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry

_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_NPZ_PATH = _REPO_ROOT / "data" / "decks" / "arena_s11_replays.npz"

OBS_V3_DIM = 1024
OBS_V3_OPP_KNOWN_HAND_SLICE = slice(995, 1013)
ORACLE_DIM = 256
STRICT_SEASON = STRICT_S11_SEASON
PER_CLASS_HARVEST_ORDER: tuple[int, ...] = (7, 1, 6, 5, 3, 4, 2)
_MAX_GZIP_BYTES = 32 * 1024 * 1024


class _GzipArenaClient:
    """内部公开只读 GET 传输包装：显式启用 Accept-Encoding: gzip（带解压上限、温和节流与瞬时 TLS 抖动重试）。"""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 20.0,
        user_agent: str = "svwb-ai/1.0",
        min_interval_sec: float = 0.06,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.user_agent = user_agent
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(1, int(max_retries))
        self._rate_lock = threading.Lock()
        self._last_req_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait = self.min_interval_sec - (now - self._last_req_ts)
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._last_req_ts = now

    def _get_dict(self, path: str, *, query: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path if path.startswith('/') else '/' + path}"
        if query:
            filtered = {
                k: ("true" if v is True else "false" if v is False else str(v))
                for k, v in query.items()
                if v is not None
            }
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "User-Agent": self.user_agent,
            },
            method="GET",
        )
        last_exc: ArenaApiError | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        raw = d.decompress(raw, _MAX_GZIP_BYTES + 1)
                        if len(raw) > _MAX_GZIP_BYTES or d.unconsumed_tail:
                            raise ArenaApiError(f"Arena API gzip 响应超出上限 ({path})", url=url)
                    parsed = json.loads(raw.decode("utf-8")) if raw else {}
                    if parsed is None:
                        return {}
                    if not isinstance(parsed, dict):
                        raise ArenaApiError(f"Arena API 响应类型异常 ({path}): 期望 dict", url=url)
                    return parsed
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    err_raw = exc.read()
                    if exc.headers and (exc.headers.get("Content-Encoding") or "").lower() == "gzip":
                        err_raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(err_raw, 65536)
                    body = err_raw.decode("utf-8", errors="replace")[:500]
                except Exception:
                    body = ""
                err = ArenaApiError(
                    f"Arena API HTTP {exc.code} (GET {path}): {body or exc.reason}",
                    status_code=int(exc.code),
                    url=url,
                    body=body,
                )
                # 仅对 429 / 5xx 瞬时错误退避重试，404/409 等直接返回
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    last_exc = err
                    time.sleep(0.4 * (1.8 ** attempt))
                    continue
                raise err from exc
            except (urllib.error.URLError, TimeoutError, OSError, EOFError, zlib.error, json.JSONDecodeError) as exc:
                last_exc = ArenaApiError(f"Arena API 请求失败 (GET {path}): {exc}", url=url)
                if attempt + 1 < self.max_retries:
                    time.sleep(0.4 * (1.8 ** attempt))
                    continue
                raise last_exc from exc
        raise last_exc or ArenaApiError(f"Arena API 请求失败 (GET {path})", url=url)

    def get_leaderboard(self, *, page: int = 1, page_size: int = 100, scope: str | None = None, season: int | None = None) -> dict[str, Any]:
        return self._get_dict(
            "/api/leaderboard",
            query={"page": int(page), "pageSize": int(page_size), "scope": scope, "season": season},
        )

    def list_agent_games(self, agent_id: str, *, page: int = 1, page_size: int = 50) -> dict[str, Any]:
        safe_id = urllib.parse.quote(str(agent_id), safe="")
        return self._get_dict(
            f"/api/agents/{safe_id}/games",
            query={"page": int(page), "pageSize": int(page_size)},
        )

    def spectate_game(self, game_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(str(game_id), safe="")
        return self._get_dict(f"/api/games/{safe_id}/spectate")


def _maybe_wrap_gzip_client(client: Any) -> Any:
    if (
        isinstance(client, SvAiArenaClient)
        and getattr(client, "_urlopen", None) is urllib.request.urlopen
        and not getattr(client, "_api_key", None)
    ):
        return _GzipArenaClient(
            client.base_url,
            timeout=client.timeout,
            user_agent=client.user_agent,
            min_interval_sec=getattr(client, "min_interval_sec", 0.06),
        )
    return client


@dataclass
class ReplayHarvestStats:
    """S11 复盘数据集采集统计结果。"""

    season: int
    games_harvested: int
    witch_games: int
    total_samples: int
    witch_samples: int
    avg_match_rate: float
    main_moves_total: int
    main_moves_matched: int
    output_path: Path
    npz_size_bytes: int
    synced_at_utc: str
    dropped_substeps: int = 0
    class_sample_counts: dict[str, int] = field(default_factory=dict)
    per_class_quota: int | None = None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _compute_seat_outcome(seat: int, winner_seat: Any, is_both_lose: bool = False) -> float:
    if is_both_lose:
        return -1.0
    if winner_seat is None:
        return 0.0
    w = _safe_int(winner_seat, -1)
    if w not in (0, 1):
        return 0.0
    return 1.0 if w == seat else -1.0


def _opening_hands_match_decks(
    opening_frame: dict[str, Any],
    first_deck: list[int],
    second_deck: list[int],
    first_class: int,
    second_class: int,
    bridge: ArenaStateBridge,
) -> bool:
    """校验第 0 帧双方起手手牌多重集是否严格为当前 40 张注册牌表的子集，防止 Agent 赛中改牌污染牌库推导。"""
    norm = bridge._meta.normalizer
    bundle_cards = bridge.bundle_cards

    for deck_ids, cls_id, hand_key in (
        (first_deck, first_class, "firstHand"),
        (second_deck, second_class, "secondHand"),
    ):
        deck_cnt: Counter[int] = Counter()
        for raw_cid in deck_ids:
            cid = _safe_int(raw_cid, 0)
            if cid not in bundle_cards:
                base_id, is_exact = norm.to_base_id(cid, fallback_class_id=cls_id)
                if not is_exact or base_id not in bundle_cards:
                    return False
                cid = int(base_id)
            deck_cnt[cid] += 1

        hand_cnt: Counter[int] = Counter()
        for hc in opening_frame.get(hand_key) or []:
            if not isinstance(hc, dict):
                continue
            raw_hcid = _safe_int(hc.get("cardId"), 0)
            if raw_hcid <= 0:
                continue
            hcid = raw_hcid
            if hcid not in bundle_cards:
                base_id, is_exact = norm.to_base_id(hcid, fallback_class_id=cls_id)
                if not is_exact or base_id not in bundle_cards:
                    return False
                hcid = int(base_id)
            hand_cnt[hcid] += 1

        if hand_cnt - deck_cnt:
            return False
    return True


def extract_samples_from_spectate(
    spectate_resp: dict[str, Any],
    *,
    first_deck: list[int],
    second_deck: list[int],
    first_class: int,
    second_class: int,
    first_rating: int,
    second_rating: int,
    bridge: ArenaStateBridge,
    include_mulligan: bool = True,
    dropped_substeps_out: list[int] | None = None,
) -> tuple[dict[str, np.ndarray], int, int]:
    """从单场已完成且全明牌的 S11 `SpectateResponse` 提取全部严格合法的 `(obs_v3, oracle, mask, action)` 样本。"""
    if not is_season_11_payload(spectate_resp):
        return _empty_arrays(), 0, 0
    if spectate_resp.get("status") != "finished" or spectate_resp.get("isAborted"):
        return _empty_arrays(), 0, 0
    if not spectate_resp.get("handsRevealed"):
        return _empty_arrays(), 0, 0

    frames = [f for f in (spectate_resp.get("replayFrames") or []) if isinstance(f, dict)]
    logs = [lg for lg in (spectate_resp.get("logs") or []) if isinstance(lg, dict)]
    if len(frames) < 2 or not logs:
        return _empty_arrays(), 0, 0

    frame_by_seq: dict[int, dict[str, Any]] = {}
    for fr in frames:
        if "seq" in fr:
            frame_by_seq[_safe_int(fr.get("seq"), -1)] = fr

    opening_frame = frame_by_seq.get(0, frames[0])
    if not _opening_hands_match_decks(
        opening_frame,
        first_deck,
        second_deck,
        first_class,
        second_class,
        bridge,
    ):
        _LOGGER.debug(
            "跳过历史改牌对局 %s：起手手牌不在当前排行榜 40 张牌表多重集内",
            spectate_resp.get("gameId"),
        )
        return _empty_arrays(), 0, 0

    # 注册本局所有日文卡名映射（含衍生 Token 与纹章源卡）
    local_lookup = build_card_name_lookup_from_spectate(
        spectate_resp,
        extra_lookup=bridge.card_name_lookup,
        bundle_path=bridge.bundle_path,
    )
    bridge.register_card_names(local_lookup)

    winner_seat = spectate_resp.get("winnerSeat")
    is_both_lose = bool(spectate_resp.get("isBothLose", False))

    obs_rows: list[np.ndarray] = []
    oracle_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    act_rows: list[int] = []
    out_rows: list[float] = []
    cls_rows: list[int] = []
    rat_rows: list[int] = []

    main_total = 0
    main_matched = 0
    dropped_substeps = 0
    tracker = ReplayHistoryTracker()
    if 0 in frame_by_seq:
        tracker.observe_frame(frame_by_seq[0], bundle_cards=bridge.bundle_cards)

    def _record_game_step(g: Any, act_id: int, seat_idx: int) -> bool:
        if g.decision_player != 0:
            raise AssertionError(f"live_build 视角期望 decision_player == 0，实际为 {g.decision_player}")
        raw_mask = np.frombuffer(g.mask(), dtype=np.uint8)
        if raw_mask.shape[0] != ACTION_SIZE:
            return False
        mask_bool = raw_mask.astype(np.bool_, copy=True)
        if not (0 <= act_id < ACTION_SIZE) or not bool(mask_bool[act_id]):
            return False
        obs_arr = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
        # swb-core 2.2.0 在 obs_v3[995:1013] 写入 opponent.public_known 手牌；
        # 观战帧含 reveal_opponent_hand=True（用于 oracle），必须抹零该段以严防暗牌泄漏进策略观测！
        obs_arr[OBS_V3_OPP_KNOWN_HAND_SLICE] = 0
        ora_arr = np.frombuffer(g.observation_oracle(0), dtype=np.uint8).copy()
        if obs_arr.shape[0] != OBS_V3_DIM or ora_arr.shape[0] != ORACLE_DIM:
            return False

        obs_rows.append(obs_arr)
        oracle_rows.append(ora_arr)
        mask_rows.append(mask_bool)
        act_rows.append(int(act_id))
        out_rows.append(_compute_seat_outcome(seat_idx, winner_seat, is_both_lose))
        cls_rows.append(int(first_class if seat_idx == 0 else second_class))
        rat_rows.append(int(first_rating if seat_idx == 0 else second_rating))
        return True

    sorted_logs = sorted(logs, key=lambda x: _safe_int(x.get("seq"), 0))
    for lg in sorted_logs:
        seq = _safe_int(lg.get("seq"), -1)
        fr_t = frame_by_seq.get(seq)
        fr_next = frame_by_seq.get(seq + 1)
        if fr_t is None or fr_next is None:
            continue

        atype = str(lg.get("actionType") or "").strip().lower()
        seat = _safe_int(lg.get("seat"), 0)
        if seat not in (0, 1) or atype == "resign":
            tracker.observe_frame(fr_next, prev_frame=fr_t, log_entry=lg, bundle_cards=bridge.bundle_cards)
            continue

        if atype == "mulligan" and not include_mulligan:
            tracker.observe_frame(fr_next, prev_frame=fr_t, log_entry=lg, bundle_cards=bridge.bundle_cards)
            continue

        is_main_move = atype in ("move", "end_turn") and not str(fr_t.get("phase") or "").startswith("mulligan")
        if is_main_move:
            main_total += 1

        try:
            game, _ = bridge.spectate_frame_to_game(
                fr_t,
                seat=seat,
                first_deck=first_deck,
                second_deck=second_deck,
                first_class=first_class,
                second_class=second_class,
                history=tracker,
                reveal_opponent_hand=True,
                strict_cards=True,
                seed=seq + 1,
            )
        except (UnsupportedArenaStateError, ValueError, RuntimeError) as exc:
            _LOGGER.debug("跳过无法构建的复盘帧 (seq=%d): %s", seq, exc)
            tracker.observe_frame(fr_next, prev_frame=fr_t, log_entry=lg, bundle_cards=bridge.bundle_cards)
            continue

        act = bridge.recover_action(game, fr_t, fr_next, lg)
        if act is not None and _record_game_step(game, act, seat):
            if is_main_move:
                main_matched += 1

            # 若本步是自动 ExtraPP (111)，步进 111 后继续提取紧随其后的真实出牌动作
            cur_game = game
            cur_act = act
            if cur_act == USE_EXTRA_PP:
                try:
                    sim_ex = cur_game.clone_game()
                    sim_ex.step(USE_EXTRA_PP)
                    if not sim_ex.terminated and sim_ex.decision_player == 0:
                        act_after_ex = bridge.recover_action(sim_ex, fr_t, fr_next, lg)
                        if act_after_ex is not None and _record_game_step(sim_ex, act_after_ex, seat):
                            cur_game = sim_ex
                            cur_act = act_after_ex
                except (RuntimeError, ValueError) as exc:
                    dropped_substeps += 1
                    _LOGGER.debug("ExtraPP 子步恢复跳过 (seq=%d): %s", seq, exc, exc_info=True)

            # 若步进出牌/进化/融合后进入无随机确定性目标/模式/融合选择且战报无歧义，一并提取子选择动作
            if cur_act != USE_EXTRA_PP and not (CHOICE_OFFSET <= cur_act < GRAVEYARD_PREV_PAGE):
                try:
                    sim_sub = cur_game.clone_game()
                    sim_sub.step(cur_act)
                    if not sim_sub.terminated and sim_sub.decision_player == 0:
                        sub_legal = sim_sub.legal_actions()
                        if sub_legal and all(CHOICE_OFFSET <= a < GRAVEYARD_PREV_PAGE for a in sub_legal):
                            sub_act = bridge.recover_action(sim_sub, fr_t, fr_next, lg)
                            if sub_act is not None:
                                _record_game_step(sim_sub, sub_act, seat)
                except (RuntimeError, ValueError) as exc:
                    dropped_substeps += 1
                    _LOGGER.debug("目标/融合子选择步进跳过 (seq=%d): %s", seq, exc, exc_info=True)

        tracker.observe_frame(fr_next, prev_frame=fr_t, log_entry=lg, bundle_cards=bridge.bundle_cards)

    if dropped_substeps_out is not None:
        if dropped_substeps_out:
            dropped_substeps_out[0] += dropped_substeps
        else:
            dropped_substeps_out.append(dropped_substeps)

    if not act_rows:
        return _empty_arrays(), main_total, main_matched

    arrays = {
        "obs_v3": np.stack(obs_rows, axis=0).astype(np.uint8, copy=False),
        "oracle": np.stack(oracle_rows, axis=0).astype(np.uint8, copy=False),
        "mask": np.stack(mask_rows, axis=0).astype(np.bool_, copy=False),
        "action": np.asarray(act_rows, dtype=np.int16),
        "outcome": np.asarray(out_rows, dtype=np.float32),
        "actor_class": np.asarray(cls_rows, dtype=np.uint8),
        "actor_rating": np.asarray(rat_rows, dtype=np.int16),
    }
    return arrays, main_total, main_matched


def _empty_arrays() -> dict[str, np.ndarray]:
    return {
        "obs_v3": np.zeros((0, OBS_V3_DIM), dtype=np.uint8),
        "oracle": np.zeros((0, ORACLE_DIM), dtype=np.uint8),
        "mask": np.zeros((0, ACTION_SIZE), dtype=np.bool_),
        "action": np.zeros((0,), dtype=np.int16),
        "outcome": np.zeros((0,), dtype=np.float32),
        "actor_class": np.zeros((0,), dtype=np.uint8),
        "actor_rating": np.zeros((0,), dtype=np.int16),
    }


def _fetch_all_s11_leaderboard_agents(
    client: SvAiArenaClient,
    bundle_cards: dict[int, dict[str, Any]],
    *,
    max_pages: int = 6,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], int]:
    """严格拉取 `season=11` 全量排行榜并仅按唯一 `agentId` 构建 100% 受支持 Agent 索引与日文卡名表。"""
    norm = CardNormalizer({"cards": {str(k): v for k, v in bundle_cards.items()}})
    reg = DeckRegistry(aces={}, metas=[], normalizer=norm)

    by_id: dict[str, dict[str, Any]] = {}
    jp_card_lookup: dict[str, int] = {}
    verified_season = STRICT_SEASON

    page = 1
    total_pages = max_pages
    while page <= min(max_pages, total_pages):
        resp = client.get_leaderboard(page=page, page_size=100, season=STRICT_SEASON)
        verified_season = assert_season_11(resp, context=f"GET /api/leaderboard page={page}")

        items = resp.get("items") or []
        if not items:
            break
        tp = _safe_int(resp.get("totalPages"), 0)
        if tp > 0:
            total_pages = tp

        for item in items:
            if not isinstance(item, dict) or not is_season_11_payload(item):
                continue
            for dc in item.get("deckCards") or []:
                if isinstance(dc, dict) and dc.get("name") and dc.get("cardId"):
                    jp_card_lookup[str(dc["name"]).strip()] = _safe_int(dc["cardId"])

            cls_id = resolve_arena_class_id(str(item.get("deckClass") or ""))
            raw_ids = item.get("deckCardIds")
            if cls_id is None or not isinstance(raw_ids, list) or len(raw_ids) != 40:
                continue
            try:
                cards = [int(c) for c in raw_ids if c is not None and not isinstance(c, bool)]
            except (TypeError, ValueError):
                continue
            if len(cards) != 40:
                continue
            aid = str(item.get("agentId") or "").strip()
            if not aid:
                continue
            supported = is_deck_fully_supported(cls_id, cards, bundle_cards, registry=reg)
            name = str(item.get("name") or "").strip()
            rating = _safe_int(item.get("rating"), 0)
            by_id[aid] = {
                "agent_id": aid,
                "name": name,
                "class_id": int(cls_id),
                "rating": rating,
                "deck_cards": cards if supported else [],
                "supported": supported,
            }
        page += 1

    return by_id, jp_card_lookup, verified_season


def _atomic_save_npz(path: Path, payload: dict[str, Any]) -> int:
    """使用独立临时文件 + `os.replace` 原子写入压缩 `.npz`。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".npz",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            np.savez_compressed(fh, **payload)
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
    return int(path.stat().st_size)


def validate_replay_npz_contract(npz_data: Any, *, allow_empty: bool = True) -> dict[str, Any]:
    """严格校验 `.npz` 数据集的全部键、形状、dtype 与 `mask[i, action[i]] == True` 100% 不变量。"""
    required_keys = (
        "obs_v3",
        "oracle",
        "mask",
        "action",
        "outcome",
        "actor_class",
        "actor_rating",
        "meta_json",
    )
    for k in required_keys:
        if k not in npz_data:
            raise AssertionError(f"replay .npz 缺少必需键: {k}")

    obs = npz_data["obs_v3"]
    ora = npz_data["oracle"]
    mask = npz_data["mask"]
    act = npz_data["action"]
    out = npz_data["outcome"]
    cls = npz_data["actor_class"]
    rat = npz_data["actor_rating"]

    if obs.dtype != np.uint8 or obs.ndim != 2 or obs.shape[1] != OBS_V3_DIM:
        raise AssertionError(f"obs_v3 形状或类型非法: {obs.shape} {obs.dtype}")
    n = obs.shape[0]
    if not allow_empty and n <= 0:
        raise AssertionError("replay .npz 样本数为 0（非 allow_empty 模式禁止空数据集）")
    if ora.dtype != np.uint8 or ora.shape != (n, ORACLE_DIM):
        raise AssertionError(f"oracle 形状或类型非法: {ora.shape} {ora.dtype}")
    if mask.dtype != np.bool_ or mask.shape != (n, ACTION_SIZE):
        raise AssertionError(f"mask 形状或类型非法: {mask.shape} {mask.dtype}")
    if act.dtype != np.int16 or act.shape != (n,):
        raise AssertionError(f"action 形状或类型非法: {act.shape} {act.dtype}")
    if out.dtype != np.float32 or out.shape != (n,):
        raise AssertionError(f"outcome 形状或类型非法: {out.shape} {out.dtype}")
    if cls.dtype != np.uint8 or cls.shape != (n,):
        raise AssertionError(f"actor_class 形状或类型非法: {cls.shape} {cls.dtype}")
    if rat.dtype != np.int16 or rat.shape != (n,):
        raise AssertionError(f"actor_rating 形状或类型非法: {rat.shape} {rat.dtype}")

    if n > 0:
        if int(np.count_nonzero(obs[:, OBS_V3_OPP_KNOWN_HAND_SLICE])) != 0:
            raise AssertionError("obs_v3[995:1013] 对手公开手牌段存在非零残留，涉嫌暗牌泄漏")
        if np.any((act < 0) | (act >= ACTION_SIZE)):
            raise AssertionError("action 存在越界值 (<0 或 >=112)")
        legal_taken = mask[np.arange(n), act.astype(np.intp)]
        if not bool(np.all(legal_taken)):
            bad_cnt = int(np.sum(~legal_taken))
            raise AssertionError(f"违反 mask[i, action[i]] == True 严格不变量: {bad_cnt}/{n} 条非法")
        if np.any((cls < 1) | (cls > 7)):
            raise AssertionError("actor_class 存在越界职业 ID (非 1..7)")

    raw_meta = npz_data["meta_json"]
    meta_str = str(raw_meta.item() if hasattr(raw_meta, "item") else raw_meta)
    meta = json.loads(meta_str)
    if meta.get("season") != STRICT_SEASON:
        raise AssertionError(f"meta_json season 必须严格为 11，实际: {meta.get('season')!r}")
    return meta


def harvest_s11_replay_dataset(
    *,
    client: SvAiArenaClient | None = None,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    out_path: Path = DEFAULT_REPLAY_NPZ_PATH,
    max_games: int = 140,
    min_rating: int = 1550,
    agent_pages: int = 2,
    agent_page_size: int = 50,
    include_mulligan: bool = True,
    allow_empty: bool = False,
    per_class_quota: int | None = None,
    fetch_workers: int = 1,
) -> ReplayHarvestStats:
    """扫描纯 S11 100% 支持的高分 Agent（严格按唯一 `agentId` + 逐局 `season=11` + 起手牌表子集校验）并落盘 `.npz`。"""
    if per_class_quota is not None and int(per_class_quota) <= 0:
        raise ValueError(f"per_class_quota 必须为正整数，实际收到: {per_class_quota!r}")
    quota_limit = int(per_class_quota) if per_class_quota is not None else None
    workers = max(1, int(fetch_workers))

    raw_client = client or SvAiArenaClient(min_interval_sec=0.06)
    arena_client = _maybe_wrap_gzip_client(raw_client)
    bundle_cards = load_bundle_cards(bundle_path)
    by_id, jp_lookup, verified_season = _fetch_all_s11_leaderboard_agents(arena_client, bundle_cards)
    bridge = ArenaStateBridge(bundle_path=bundle_path, card_name_lookup=jp_lookup)

    supported_agents = [info for info in by_id.values() if info.get("supported")]
    if quota_limit is not None:
        # 多职业均衡采集：聚焦 >= min_rating-80 的高分全职业（候选局必含至少一方 >= min_rating，省去大量低分无效扫描）
        supported_per_class = Counter(
            int(a["class_id"]) for a in supported_agents if int(a["rating"]) >= min_rating
        )
        scan_agents = [
            a for a in supported_agents
            if int(a["rating"]) >= min_rating - 80 or supported_per_class[int(a["class_id"])] == 0
        ]
        scan_agents.sort(
            key=lambda a: (1 if int(a["rating"]) >= min_rating else 0, int(a["rating"])),
            reverse=True,
        )
    else:
        # 默认兼容模式：优先扫描全部巫师支持 Agent + 高分支持 Agent
        supported_per_class = Counter()
        scan_agents = list(supported_agents)
        scan_agents.sort(
            key=lambda a: (1 if a["class_id"] == 3 else 0, int(a["rating"])),
            reverse=True,
        )

    def _scan_one_agent(ag: dict[str, Any]) -> list[dict[str, Any]]:
        aid = ag["agent_id"]
        if quota_limit is not None:
            if int(ag["rating"]) >= min_rating:
                pages_for_agent = max(agent_pages, 4) if supported_per_class[int(ag["class_id"])] <= 2 else agent_pages
            else:
                pages_for_agent = 1
        else:
            pages_for_agent = agent_pages if (ag["class_id"] == 3 or ag["rating"] >= 1600) else 1
        found: list[dict[str, Any]] = []
        for pg in range(1, pages_for_agent + 1):
            try:
                resp = arena_client.list_agent_games(aid, page=pg, page_size=agent_page_size)
            except ArenaApiError as exc:
                _LOGGER.warning("拉取 S11 Agent %s 对局历史失败: %s", aid, exc)
                break
            if not is_season_11_payload(resp):
                _LOGGER.warning("跳过非 S11 Agent 对局页 (agent=%s, season=%r)", aid, resp.get("season"))
                break
            games = resp.get("games") or []
            if not games:
                break
            for g in games:
                if isinstance(g, dict) and is_season_11_payload(g):
                    found.append(g)
            tp = _safe_int(resp.get("totalPages"), 1)
            if pg >= tp:
                break
        return found

    if workers > 1 and len(scan_agents) > 1:
        _LOGGER.info("并行扫描 %d 个 S11 支持 Agent 对局历史 (workers=%d)...", len(scan_agents), workers)
        with ThreadPoolExecutor(max_workers=workers) as scan_pool:
            agent_game_batches = list(scan_pool.map(_scan_one_agent, scan_agents))
    else:
        agent_game_batches = [_scan_one_agent(ag) for ag in scan_agents]

    candidate_games: dict[str, dict[str, Any]] = {}
    for games_batch in agent_game_batches:
        for g in games_batch:
            if g.get("status") != "finished" or g.get("isAborted"):
                continue
            gid = str(g.get("gameId") or "").strip()
            if not gid or gid in candidate_games:
                continue
            # 仅按唯一 agentId 精确匹配，杜绝重名 Agent 串牌表
            f_aid = str(g.get("firstAgentId") or "").strip()
            s_aid = str(g.get("secondAgentId") or "").strip()
            f_info = by_id.get(f_aid) if f_aid else None
            s_info = by_id.get(s_aid) if s_aid else None
            if not (f_info and s_info and f_info["supported"] and s_info["supported"]):
                continue
            r1 = _safe_int(g.get("firstAgentRating"), f_info["rating"])
            r2 = _safe_int(g.get("secondAgentRating"), s_info["rating"])
            if max(r1, r2) < min_rating:
                continue
            is_witch = bool(f_info["class_id"] == 3 or s_info["class_id"] == 3)
            candidate_games[gid] = {
                "game_id": gid,
                "first_info": f_info,
                "second_info": s_info,
                "first_rating": r1,
                "second_rating": r2,
                "is_witch": is_witch,
                "both_min": bool(r1 >= min_rating and r2 >= min_rating),
                "both_1600": bool(r1 >= 1600 and r2 >= 1600),
                "max_1600": bool(max(r1, r2) >= 1600),
                "avg_rating": (r1 + r2) // 2,
                "turn_count": _safe_int(g.get("turnCount"), 0),
            }

    batches: list[dict[str, np.ndarray]] = []
    games_harvested = 0
    witch_games = 0
    main_total_all = 0
    main_matched_all = 0
    dropped_substeps_box = [0]
    class_game_counts: Counter[int] = Counter()

    def _fetch_spec(gid: str) -> dict[str, Any] | None:
        try:
            return arena_client.spectate_game(gid)
        except ArenaApiError as exc:
            if exc.status_code == 409:
                _LOGGER.debug("跳过 409 对局 %s", gid)
            else:
                _LOGGER.warning("拉取观战 %s 失败 (status=%s): %s", gid, exc.status_code, exc)
            return None

    def _consume_spec(cand: dict[str, Any], spec: dict[str, Any] | None) -> bool:
        nonlocal games_harvested, witch_games, main_total_all, main_matched_all
        if spec is None:
            return False
        gid = cand["game_id"]

        if not is_season_11_payload(spec):
            _LOGGER.warning("跳过非 S11 观战复盘 %s (season=%r)", gid, spec.get("season"))
            return False
        if spec.get("status") != "finished" or spec.get("isAborted") or not spec.get("handsRevealed"):
            return False

        f_info = cand["first_info"]
        s_info = cand["second_info"]
        spec_f_aid = str(spec.get("firstAgentId") or "").strip()
        spec_s_aid = str(spec.get("secondAgentId") or "").strip()
        if (spec_f_aid and spec_f_aid != f_info["agent_id"]) or (spec_s_aid and spec_s_aid != s_info["agent_id"]):
            return False

        r1 = _safe_int(spec.get("firstAgentRating"), cand["first_rating"])
        r2 = _safe_int(spec.get("secondAgentRating"), cand["second_rating"])

        arrs, m_tot, m_hit = extract_samples_from_spectate(
            spec,
            first_deck=f_info["deck_cards"],
            second_deck=s_info["deck_cards"],
            first_class=f_info["class_id"],
            second_class=s_info["class_id"],
            first_rating=r1,
            second_rating=r2,
            bridge=bridge,
            include_mulligan=include_mulligan,
            dropped_substeps_out=dropped_substeps_box,
        )
        if arrs["action"].shape[0] == 0:
            return False

        batches.append(arrs)
        games_harvested += 1
        c1 = int(f_info["class_id"])
        c2 = int(s_info["class_id"])
        class_game_counts[c1] += 1
        if c2 != c1:
            class_game_counts[c2] += 1
        if cand["is_witch"]:
            witch_games += 1
        main_total_all += m_tot
        main_matched_all += m_hit

        if games_harvested % 10 == 0:
            cur_samples = sum(int(b["action"].shape[0]) for b in batches)
            cur_rate = (main_matched_all / main_total_all) if main_total_all else 0.0
            _LOGGER.info(
                "已采集 %d/%d 场 S11 对局（分职业局数=%s，累计样本=%d，主阶段匹配率=%.2f%%）",
                games_harvested,
                max_games,
                {k: class_game_counts[k] for k in sorted(class_game_counts)},
                cur_samples,
                cur_rate * 100.0,
            )
        return True

    def _try_harvest_cand(cand: dict[str, Any]) -> bool:
        return _consume_spec(cand, _fetch_spec(cand["game_id"]))

    def _process_wave(wave: list[dict[str, Any]], pool: ThreadPoolExecutor | None) -> int:
        if not wave:
            return 0
        if pool is not None and len(wave) > 1:
            specs = list(pool.map(lambda c: _fetch_spec(c["game_id"]), wave))
        else:
            specs = [_fetch_spec(c["game_id"]) for c in wave]
        hits = 0
        for cand, spec in zip(wave, specs):
            if games_harvested >= max_games:
                break
            if _consume_spec(cand, spec):
                hits += 1
        return hits

    if quota_limit is not None:
        # 按职业优先序 [7, 1, 6, 5, 3, 4, 2] 构建各自高分候选队列
        class_queues: dict[int, list[dict[str, Any]]] = {cls_id: [] for cls_id in PER_CLASS_HARVEST_ORDER}
        for cand in candidate_games.values():
            c1 = int(cand["first_info"]["class_id"])
            c2 = int(cand["second_info"]["class_id"])
            for cls_id in ({c1, c2}):
                if cls_id in class_queues:
                    class_queues[cls_id].append(cand)
        for cls_id, q in class_queues.items():
            q.sort(
                key=lambda c, cid=cls_id: (
                    int(c["both_min"]),
                    int(c["both_1600"]),
                    int(
                        max(
                            c["first_rating"] if int(c["first_info"]["class_id"]) == cid else 0,
                            c["second_rating"] if int(c["second_info"]["class_id"]) == cid else 0,
                        )
                    ),
                    int(c["avg_rating"]),
                    int(c["turn_count"]),
                ),
                reverse=True,
            )

        _LOGGER.info(
            "S11 多职业均衡扫描完成：100%%支持 Agent=%d，双方支持候选=%d（分职业队列=%s），per_class_quota=%d，目标采集=%d，workers=%d",
            len(supported_agents),
            len(candidate_games),
            {cls_id: len(class_queues[cls_id]) for cls_id in PER_CLASS_HARVEST_ORDER if class_queues[cls_id]},
            quota_limit,
            max_games,
            workers,
        )

        attempted_gids: set[str] = set()
        class_cursor: dict[int, int] = {cls_id: 0 for cls_id in PER_CLASS_HARVEST_ORDER}

        def _pop_next_for_class(cls_id: int) -> dict[str, Any] | None:
            q = class_queues[cls_id]
            idx = class_cursor[cls_id]
            while idx < len(q):
                cand = q[idx]
                idx += 1
                gid = cand["game_id"]
                if gid not in attempted_gids:
                    attempted_gids.add(gid)
                    class_cursor[cls_id] = idx
                    return cand
            class_cursor[cls_id] = idx
            return None

        pool_ctx = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            # Phase 1: 轮转配额阶段，优先保证每个职业达到 per_class_quota 局
            while games_harvested < max_games:
                if pool_ctx is None:
                    progressed = False
                    for cls_id in PER_CLASS_HARVEST_ORDER:
                        if games_harvested >= max_games:
                            break
                        if class_game_counts[cls_id] >= quota_limit:
                            continue
                        while True:
                            cand = _pop_next_for_class(cls_id)
                            if cand is None:
                                break
                            progressed = True
                            if _try_harvest_cand(cand):
                                break
                    if not progressed:
                        break
                else:
                    wave: list[dict[str, Any]] = []
                    for cls_id in PER_CLASS_HARVEST_ORDER:
                        if len(wave) >= max_games - games_harvested:
                            break
                        if class_game_counts[cls_id] >= quota_limit:
                            continue
                        cand = _pop_next_for_class(cls_id)
                        if cand is not None:
                            wave.append(cand)
                    if not wave:
                        break
                    _process_wave(wave, pool_ctx)

            # Phase 2: 若全部职业已达标或队列见底但仍未满 max_games，按已采最少职业继续轮转补齐
            while games_harvested < max_games:
                active_classes = sorted(
                    (cls_id for cls_id in PER_CLASS_HARVEST_ORDER if class_cursor[cls_id] < len(class_queues[cls_id])),
                    key=lambda cid: (class_game_counts[cid], PER_CLASS_HARVEST_ORDER.index(cid)),
                )
                if not active_classes:
                    break
                if pool_ctx is None:
                    picked_any = False
                    for cls_id in active_classes:
                        if games_harvested >= max_games:
                            break
                        while True:
                            cand = _pop_next_for_class(cls_id)
                            if cand is None:
                                break
                            picked_any = True
                            if _try_harvest_cand(cand):
                                break
                    if not picked_any:
                        break
                else:
                    wave = []
                    need = min(workers, max_games - games_harvested)
                    while len(wave) < need:
                        added_round = False
                        for cls_id in active_classes:
                            if len(wave) >= need:
                                break
                            cand = _pop_next_for_class(cls_id)
                            if cand is not None:
                                wave.append(cand)
                                added_round = True
                        if not added_round:
                            break
                    if not wave:
                        break
                    _process_wave(wave, pool_ctx)
        finally:
            if pool_ctx is not None:
                pool_ctx.shutdown(wait=True)
    else:
        # 排序：1) 双方达标巫师局 -> 2) 高分巫师局 -> 3) 双方>=1600大师局 -> 4) 双方>=min_rating -> 5) 均分降序
        ordered_cands = sorted(
            candidate_games.values(),
            key=lambda c: (
                int(c["is_witch"] and c["both_min"]),
                int(c["is_witch"]),
                int(c["both_1600"]),
                int(c["both_min"]),
                int(c["max_1600"]),
                int(c["avg_rating"]),
                int(c["turn_count"]),
            ),
            reverse=True,
        )

        _LOGGER.info(
            "S11 扫描完成：100%%支持 Agent=%d，发现双方100%%支持完赛候选对局=%d（巫师对局=%d），目标采集=%d，workers=%d",
            len(supported_agents),
            len(ordered_cands),
            sum(1 for c in ordered_cands if c["is_witch"]),
            max_games,
            workers,
        )

        if workers > 1:
            idx = 0
            with ThreadPoolExecutor(max_workers=workers) as pool_ctx:
                while games_harvested < max_games and idx < len(ordered_cands):
                    batch_n = min(workers, max_games - games_harvested, len(ordered_cands) - idx)
                    wave = ordered_cands[idx : idx + batch_n]
                    idx += batch_n
                    _process_wave(wave, pool_ctx)
        else:
            for cand in ordered_cands:
                if games_harvested >= max_games:
                    break
                _try_harvest_cand(cand)

    if batches:
        merged = {
            k: np.concatenate([b[k] for b in batches], axis=0)
            for k in ("obs_v3", "oracle", "mask", "action", "outcome", "actor_class", "actor_rating")
        }
    else:
        merged = _empty_arrays()

    total_samples = int(merged["action"].shape[0])
    if total_samples == 0 and not allow_empty:
        raise RuntimeError(
            f"采集到的合法 S11 复盘样本数为 0（候选对局={len(candidate_games)}），拒绝用空文件覆盖 {out_path}！"
            " 如需显式落盘空数据集请传入 allow_empty=True / --allow-empty。"
        )

    witch_samples = int(np.sum(merged["actor_class"] == 3)) if total_samples > 0 else 0
    class_sample_counts: dict[str, int] = {}
    if total_samples > 0:
        uniq_cls, uniq_cnt = np.unique(merged["actor_class"], return_counts=True)
        class_sample_counts = {str(int(k)): int(v) for k, v in zip(uniq_cls.tolist(), uniq_cnt.tolist())}
    avg_match_rate = round(main_matched_all / main_total_all, 4) if main_total_all > 0 else 0.0
    synced_at_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dropped_substeps_total = int(dropped_substeps_box[0])

    meta_dict = {
        "season": int(verified_season),
        "games_harvested": games_harvested,
        "witch_games": witch_games,
        "total_samples": total_samples,
        "witch_samples": witch_samples,
        "class_sample_counts": class_sample_counts,
        "per_class_quota": quota_limit,
        "avg_match_rate": avg_match_rate,
        "main_moves_total": main_total_all,
        "main_moves_matched": main_matched_all,
        "dropped_substeps": dropped_substeps_total,
        "min_rating": int(min_rating),
        "synced_at_utc": synced_at_utc,
    }
    payload = {
        **merged,
        "meta_json": np.asarray(json.dumps(meta_dict, ensure_ascii=False)),
    }

    # 落盘前执行 100% 严格契约自检
    validate_replay_npz_contract(payload, allow_empty=allow_empty)
    size_bytes = _atomic_save_npz(Path(out_path), payload)

    return ReplayHarvestStats(
        season=int(verified_season),
        games_harvested=games_harvested,
        witch_games=witch_games,
        total_samples=total_samples,
        witch_samples=witch_samples,
        avg_match_rate=avg_match_rate,
        main_moves_total=main_total_all,
        main_moves_matched=main_matched_all,
        output_path=Path(out_path),
        npz_size_bytes=size_bytes,
        synced_at_utc=synced_at_utc,
        dropped_substeps=dropped_substeps_total,
        class_sample_counts=class_sample_counts,
        per_class_quota=quota_limit,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="采集纯 SV AiRENA S11 (Ver 1.11.0) 大师级全明牌复盘 `.npz` 数据集")
    p.add_argument("--base-url", default=DEFAULT_ARENA_BASE_URL, help="SV AiRENA API 地址")
    p.add_argument("--max-games", type=int, default=140, help="最大采集完赛对局数")
    p.add_argument("--min-rating", type=int, default=1550, help="最低 Elo 分数门槛")
    p.add_argument("--agent-pages", type=int, default=2, help="高分/巫师 Agent 扫描历史页数")
    p.add_argument("--per-class-quota", type=int, default=None, help="按职业轮转均衡采集的目标局数配额（默认关闭以保持向后兼容）")
    p.add_argument("--workers", type=int, default=1, help="观战复盘并发预取线程数（默认 1，实盘推荐 6）")
    p.add_argument("--min-interval-sec", type=float, default=0.06, help="API 请求最小节流间隔秒数")
    p.add_argument("--no-mulligan", action="store_true", help="跳过开局换牌样本，仅保留主阶段动作")
    p.add_argument("--allow-empty", action="store_true", help="允许在 0 样本时写入空 .npz（默认拒绝以保护既有数据）")
    p.add_argument("--out", type=Path, default=DEFAULT_REPLAY_NPZ_PATH, help="输出压缩 .npz 路径")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    client = SvAiArenaClient(base_url=args.base_url, min_interval_sec=args.min_interval_sec)
    stats = harvest_s11_replay_dataset(
        client=client,
        out_path=args.out,
        max_games=args.max_games,
        min_rating=args.min_rating,
        agent_pages=args.agent_pages,
        include_mulligan=not args.no_mulligan,
        allow_empty=args.allow_empty,
        per_class_quota=args.per_class_quota,
        fetch_workers=args.workers,
    )
    print(
        json.dumps(
            {
                "season": stats.season,
                "games_harvested": stats.games_harvested,
                "witch_games": stats.witch_games,
                "total_samples": stats.total_samples,
                "witch_samples": stats.witch_samples,
                "class_sample_counts": stats.class_sample_counts,
                "per_class_quota": stats.per_class_quota,
                "avg_match_rate": stats.avg_match_rate,
                "main_moves_total": stats.main_moves_total,
                "main_moves_matched": stats.main_moves_matched,
                "dropped_substeps": stats.dropped_substeps,
                "npz_size_mb": round(stats.npz_size_bytes / (1024 * 1024), 3),
                "output_path": str(stats.output_path),
                "synced_at_utc": stats.synced_at_utc,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
