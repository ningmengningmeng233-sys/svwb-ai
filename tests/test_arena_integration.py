import io
import json
import urllib.error
from pathlib import Path

import pytest

from svwb_ai import swb_core
from svwb_ai.arena.client import ArenaApiError, SvAiArenaClient
from svwb_ai.arena.sync_arena import (
    filter_supported_leaderboard_decks,
    load_bundle_cards,
    sync_arena_s11,
)
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
SNAPSHOT_PATH = REPO_ROOT / "data" / "decks" / "arena_s11_snapshot.json"


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_arena_client_endpoints_auth_and_errors():
    calls = []

    def fake_urlopen(req, timeout=20.0):
        calls.append({
            "method": req.get_method(),
            "url": req.full_url,
            "headers": dict(req.header_items()),
            "body": json.loads(req.data.decode("utf-8")) if req.data else None,
        })
        if req.full_url.endswith("/api/games?status=finished") or req.full_url.endswith("/api/deck/user-key") and req.get_method() == "GET":
            return _FakeResponse([{"ok": True}])
        if req.full_url.endswith("/api/agent/user-key") and req.get_method() == "GET":
            return _FakeResponse([{"agentIndex": 1}])
        return _FakeResponse({"ok": True, "url": req.full_url})

    secret = "sva_user_super_secret_token_12345"
    client = SvAiArenaClient(
        api_key=secret,
        agent_index=2,
        min_interval_sec=0.0,
        urlopen_fn=fake_urlopen,
    )
    assert secret not in repr(client)

    client.get_leaderboard(page=1, page_size=50, season=11)
    client.list_games(status="finished")
    client.list_agent_games("agent-abc", page=2, page_size=10)
    client.spectate_game("game-xyz")
    client.list_decks()
    client.save_deck("纯增S11", [10031310] * 3)
    client.list_agents()
    client.create_agent("pure-sb-bot", "deck-uuid-1")
    client.join_game(new_game=True, wait_seconds=5)
    client.get_game_state("game-xyz", after_seq=3, wait_seconds=10)
    client.submit_action(
        "game-xyz",
        expected_seq=4,
        action_type="move",
        move_kind="Play",
        index=0,
        card_id=10031310,
        choices=[0],
    )
    client.resign_game("game-xyz")

    assert len(calls) == 12
    assert calls[0]["url"] == "https://api.sv-ai-arena.dev/api/leaderboard?page=1&pageSize=50&season=11"
    assert calls[5]["method"] == "POST"
    assert calls[5]["body"] == {"name": "纯增S11", "cardIds": [10031310, 10031310, 10031310]}
    assert calls[10]["body"]["expectedSeq"] == 4
    assert calls[10]["body"]["moveKind"] == "Play"
    assert calls[10]["headers"]["X-api-key"] == secret
    assert calls[10]["headers"]["X-agent-index"] == "2"

    anon = SvAiArenaClient(min_interval_sec=0.0, urlopen_fn=fake_urlopen)
    with pytest.raises(ArenaApiError, match="api_key"):
        anon.join_game()

    def failing_urlopen(req, timeout=20.0):
        raise urllib.error.HTTPError(
            req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b'{"error":"rate_limit"}')
        )

    err_client = SvAiArenaClient(min_interval_sec=0.0, urlopen_fn=failing_urlopen)
    with pytest.raises(ArenaApiError) as exc_info:
        err_client.get_leaderboard()
    assert exc_info.value.status_code == 429

    bad_type_client = SvAiArenaClient(
        min_interval_sec=0.0,
        urlopen_fn=lambda req, timeout=20.0: _FakeResponse(["not_a_dict"]),
    )
    with pytest.raises(ArenaApiError, match="响应类型异常"):
        bad_type_client.get_leaderboard()


def test_sync_arena_filtering_dedup_replays_and_offline_fallback(tmp_path):
    bundle_cards = load_bundle_cards(BUNDLE_PATH)
    reg = DeckRegistry.default()
    haven_cards = list(next(m for m in reg.meta_archetypes() if m.class_id == 6).cards)
    haven_near_dup = haven_cards[:38] + [10001120, 10001120]
    abyss_cards = list(next(m for m in reg.meta_archetypes() if m.class_id == 5).cards)
    unsupported_cards = haven_cards[:39] + [99999999]

    malformed_row = {
        "rank": 2,
        "agentId": "ag-malformed",
        "name": "BadRow",
        "deckClass": "ビショップ",
        "rating": "not_an_int",
        "deckCardIds": [None, "oops"],
    }
    items = [
        malformed_row,
        {
            "rank": 1,
            "agentId": "ag-unsupported",
            "name": "Unsupported-S11",
            "ownerName": "u1",
            "deckClass": "ビショップ",
            "rating": 1950,
            "wins": 50,
            "losses": 10,
            "draws": 0,
            "winRate": 83.3,
            "deckCardIds": unsupported_cards,
        },
        {
            "rank": 3,
            "agentId": "ag-haven-top",
            "name": "itigo-bishop",
            "ownerName": "itigo",
            "deckClass": "ビショップ",
            "rating": 1917,
            "wins": 60,
            "losses": 22,
            "draws": 0,
            "winRate": 73.2,
            "deckCardIds": haven_cards,
        },
        {
            "rank": 12,
            "agentId": "ag-haven-dup",
            "name": "rabbit-dup",
            "ownerName": "uni",
            "deckClass": "ビショップ",
            "rating": 1720,
            "wins": 28,
            "losses": 22,
            "draws": 0,
            "winRate": 56.0,
            "deckCardIds": haven_near_dup,
        },
        {
            "rank": 9,
            "agentId": "ag-abyss",
            "name": "sv-coach-nightmare-2",
            "ownerName": "dev",
            "deckClass": "ナイトメア",
            "rating": 1758,
            "wins": 41,
            "losses": 29,
            "draws": 0,
            "winRate": 58.6,
            "deckCardIds": abyss_cards,
        },
    ]

    kept = filter_supported_leaderboard_decks(items, bundle_cards, min_rating=1650, cosine_threshold=0.92)
    assert [d.agent_name for d in kept] == ["itigo-bishop", "sv-coach-nightmare-2"]
    # 稳定 ID 不包含实时排名 r3/r9
    re_ranked = [dict(row, rank=99) if isinstance(row, dict) else row for row in items]
    kept_reranked = filter_supported_leaderboard_decks(re_ranked, bundle_cards, min_rating=1650, cosine_threshold=0.92)
    assert [d.id for d in kept] == [d.id for d in kept_reranked]
    assert not any("_r3_" in d.id or "_r9_" in d.id for d in kept)

    class _MockArenaClient:
        base_url = "https://mock.sv-ai-arena.dev"

        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            if page == 1:
                return {"season": 11, "currentSeason": 11, "totalCount": 4, "items": items}
            return {"items": []}

        def list_agent_games(self, agent_id, page=1, page_size=20):
            if agent_id == "ag-haven-top":
                return {
                    "games": [
                        {
                            "gameId": "g-1",
                            "status": "finished",
                            "isAborted": False,
                            "firstAgentName": "itigo-bishop",
                            "firstAgentRating": 1917,
                            "secondAgentName": "sv-coach-nightmare-2",
                            "secondAgentRating": 1758,
                            "turnCount": 14,
                        }
                    ]
                }
            return {"games": []}

        def list_games(self, status=None):
            return []

        def spectate_game(self, game_id):
            return {
                "gameId": game_id,
                "status": "finished",
                "handsRevealed": True,
                "winnerSeat": 0,
                "turnCount": 14,
                "actionCount": 45,
                "firstAgentName": "itigo-bishop",
                "firstAgentRating": 1917,
                "secondAgentName": "sv-coach-nightmare-2",
                "secondAgentRating": 1758,
                "logs": [
                    {"seq": 1, "seat": 0, "actionType": "move", "description": "知恵の輝きをプレイ"},
                ],
                "replayFrames": [
                    {
                        "seq": 1,
                        "turnCount": 1,
                        "description": "試合開始",
                        "firstHand": [{"cardId": 10031310}],
                        "secondHand": [{"cardId": 10052110}],
                    },
                    {
                        "seq": 2,
                        "turnCount": 1,
                        "description": "知恵の輝きをプレイ",
                        "firstHand": [],
                        "secondHand": [{"cardId": 10052110}],
                    },
                ],
            }

    snap_path = tmp_path / "snap.json"
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps({"version": 1, "archetypes": []}), encoding="utf-8")

    snap = sync_arena_s11(
        client=_MockArenaClient(),
        bundle_path=BUNDLE_PATH,
        snapshot_path=snap_path,
        meta_path=meta_path,
        min_rating=1650,
        update_meta=True,
    )
    assert snap["offline_fallback"] is False
    assert snap["supported_deck_count"] == 2
    assert snap["replay_summary"]["total_replays_analyzed"] == 1
    assert snap["replay_summary"]["first_win_rate"] == 1.0
    assert snap_path.is_file()
    meta_written = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(meta_written["archetypes"]) == 2

    class _OfflineClient:
        base_url = "https://offline"

        def get_leaderboard(self, **kwargs):
            raise ArenaApiError("offline")

    cached_snap = sync_arena_s11(
        client=_OfflineClient(),
        bundle_path=BUNDLE_PATH,
        snapshot_path=snap_path,
        meta_path=meta_path,
        offline_ok=True,
    )
    assert cached_snap["offline_fallback"] is True
    assert cached_snap["supported_deck_count"] == 2

    from svwb_ai.arena import sync_arena as sync_mod

    orig_cls = sync_mod.SvAiArenaClient
    try:
        sync_mod.SvAiArenaClient = _OfflineClient  # type: ignore[assignment]
        assert sync_mod.main(["--require-fresh"]) == 1
    finally:
        sync_mod.SvAiArenaClient = orig_cls  # type: ignore[assignment]


def test_pure_spellboost_s11_and_live_arena_decks_valid_and_playable():
    CardNormalizer.default.cache_clear()
    DeckRegistry.default.cache_clear()
    reg = DeckRegistry.default()

    # 1. 验证 snapshot 真实落盘与纯 S11 统计指标（严禁含 S10 旧版本污染）
    assert SNAPSHOT_PATH.is_file()
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert snap.get("season") == 11
    assert "s10_leaderboard_scanned" not in snap
    assert "s10_champion_deck_count" not in snap
    assert snap["supported_deck_count"] >= 5
    assert all(str(d["id"]).startswith("arena_s11_") for d in snap["supported_decks"])
    assert not any(str(d["id"]).startswith("arena_s10_") for d in snap["supported_decks"])
    assert snap["replay_summary"]["total_replays_analyzed"] >= 15
    assert isinstance(snap.get("s11_replay_candidates"), list)
    for cand in snap["s11_replay_candidates"]:
        assert len(cand["first_deck_cards"]) == 40
        assert len(cand["second_deck_cards"]) == 40
        assert reg.validate_unlimited(cand["first_class_id"], cand["first_deck_cards"]) == []
        assert reg.validate_unlimited(cand["second_class_id"], cand["second_deck_cards"]) == []

    # 2. 验证用户 11 弹「纯增」与 S11 榜首 Sylva 卡组精确入库且在 ace_decks 中合法
    aces = reg.ace_decks()
    assert "u_rune_pure_spellboost_s11" in aces
    pure_sb = aces["u_rune_pure_spellboost_s11"]
    assert pure_sb.class_id == 3
    assert len(pure_sb.cards) == 40
    assert pure_sb.cards.count(11102310) == 3
    assert pure_sb.cards.count(11132120) == 3
    assert pure_sb.cards.count(11132310) == 3
    assert pure_sb.cards.count(11134120) == 3
    assert pure_sb.cards.count(10134310) == 3
    assert reg.validate_unlimited(3, pure_sb.cards) == []

    assert "u_rune_sylva_spell_s11" in aces
    sylva_sb = aces["u_rune_sylva_spell_s11"]
    assert sylva_sb.class_id == 3
    assert len(sylva_sb.cards) == 40
    assert reg.validate_unlimited(3, sylva_sb.cards) == []

    metas = reg.meta_archetypes()
    meta_by_id = {m.id: m for m in metas}
    assert "u_rune_pure_spellboost_s11" in meta_by_id
    assert not any(m.id.startswith("arena_s10_") for m in metas)

    # 3. 验证全部 Arena S11 构筑均通过无限制 40 张合法校验（0 未支持卡）
    arena_decks = [m for m in metas if m.id.startswith("arena_s11_")]
    assert len(arena_decks) >= 5
    for d in arena_decks:
        assert len(d.cards) == 40
        assert reg.validate_unlimited(d.class_id, d.cards) == [], f"{d.id} invalid"

    # 4. 加载最新 bundle.json 并在 swb_core.Game 中真实初始化步进纯增 + Arena 强敌
    cards_loaded, rules_loaded, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards_loaded >= 987 and rules_loaded > 0
    for idx, opp in enumerate(arena_decks):
        g = swb_core.Game(pure_sb.cards, 3, opp.cards, opp.class_id, 700 + idx)
        for _ in range(4):
            if g.terminated:
                break
            acts = g.legal_actions()
            assert len(acts) > 0
            g.step(acts[-1])


def test_sync_arena_s11_multipage_max_per_class_and_s10_purge(tmp_path):
    from svwb_ai.arena import sync_arena as sync_mod

    assert not hasattr(sync_mod, "sync_arena_multi_season")
    bundle_cards = load_bundle_cards(BUNDLE_PATH)
    reg = DeckRegistry.default()
    haven_metas = [m for m in reg.meta_archetypes() if m.class_id == 6]
    abyss_cards = list(next(m for m in reg.meta_archetypes() if m.class_id == 5).cards)
    haven_a = list(haven_metas[0].cards)
    haven_b = list(haven_metas[1].cards) if len(haven_metas) > 1 else haven_a[:28] + [10001120] * 3 + [10001110] * 3 + [10002110] * 3 + [10002120] * 3

    # 验证 max_per_class 限制
    dup_class_items = [
        {
            "rank": 1,
            "agentId": "ag-h1",
            "name": "haven-one",
            "deckClass": "ビショップ",
            "rating": 1900,
            "wins": 20,
            "losses": 5,
            "draws": 0,
            "winRate": 80.0,
            "deckCardIds": haven_a,
        },
        {
            "rank": 2,
            "agentId": "ag-h2",
            "name": "haven-two",
            "deckClass": "ビショップ",
            "rating": 1850,
            "wins": 18,
            "losses": 6,
            "draws": 0,
            "winRate": 75.0,
            "deckCardIds": haven_b,
        },
        {
            "rank": 3,
            "agentId": "ag-a1",
            "name": "abyss-one",
            "deckClass": "ナイトメア",
            "rating": 1800,
            "wins": 15,
            "losses": 8,
            "draws": 0,
            "winRate": 65.2,
            "deckCardIds": abyss_cards,
        },
    ]
    capped = filter_supported_leaderboard_decks(
        dup_class_items,
        bundle_cards,
        min_rating=1500,
        cosine_threshold=0.95,
        max_decks=10,
        max_per_class=1,
    )
    assert len([d for d in capped if d.class_id == 6]) == 1
    assert [d.agent_name for d in capped] == ["haven-one", "abyss-one"]

    # 验证多页自动跟随 totalPages + 强制 season=11 + 清理遗留 arena_s10_* 条目 + 复盘候选提取
    lb_calls = []

    class _MultiPageS11Client:
        base_url = "https://mock.sv-ai-arena.dev"

        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            lb_calls.append((page, season))
            if page == 1:
                return {"season": 11, "currentSeason": 11, "totalCount": 3, "totalPages": 2, "items": dup_class_items[:2]}
            if page == 2:
                return {"season": 11, "currentSeason": 11, "totalCount": 3, "totalPages": 2, "items": dup_class_items[2:]}
            return {"season": 11, "currentSeason": 11, "totalCount": 3, "totalPages": 2, "items": []}

        def list_agent_games(self, agent_id, page=1, page_size=20):
            if agent_id == "ag-h1":
                return {
                    "games": [
                        {
                            "gameId": "s11-g-supported",
                            "status": "finished",
                            "isAborted": False,
                            "firstAgentId": "ag-h1",
                            "firstAgentName": "haven-one",
                            "firstAgentRating": 1900,
                            "secondAgentId": "ag-a1",
                            "secondAgentName": "abyss-one",
                            "secondAgentRating": 1800,
                            "winnerSeat": 0,
                            "turnCount": 12,
                        }
                    ]
                }
            return {"games": []}

        def list_games(self, status=None):
            return []

        def spectate_game(self, game_id):
            return {
                "gameId": game_id,
                "status": "finished",
                "handsRevealed": True,
                "winnerSeat": 0,
                "turnCount": 12,
                "actionCount": 40,
                "firstAgentId": "ag-h1",
                "firstAgentName": "haven-one",
                "firstAgentRating": 1900,
                "secondAgentId": "ag-a1",
                "secondAgentName": "abyss-one",
                "secondAgentRating": 1800,
                "logs": [],
                "replayFrames": [],
            }

    snap_path = tmp_path / "s11_snap.json"
    meta_path = tmp_path / "s11_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "version": 1,
                "archetypes": [
                    {"id": "legacy_non_arena", "name": "Keep", "class_id": 1, "cards": []},
                    {"id": "arena_s10_stale_champ", "name": "Stale S10", "class_id": 6, "cards": []},
                ],
            }
        ),
        encoding="utf-8",
    )

    snap = sync_arena_s11(
        client=_MultiPageS11Client(),
        bundle_path=BUNDLE_PATH,
        snapshot_path=snap_path,
        meta_path=meta_path,
        pages=5,
        max_per_class=1,
        update_meta=True,
    )
    assert lb_calls == [(1, 11), (2, 11)]
    assert snap["season"] == 11
    assert snap["leaderboard_scanned"] == 3
    assert snap["s11_replay_candidate_count"] == 1
    assert snap["s11_replay_candidates"][0]["game_id"] == "s11-g-supported"
    assert len(snap["s11_replay_candidates"][0]["first_deck_cards"]) == 40
    assert len(snap["s11_replay_candidates"][0]["second_deck_cards"]) == 40

    meta_after = json.loads(meta_path.read_text(encoding="utf-8"))
    ids_after = [a["id"] for a in meta_after["archetypes"]]
    assert "legacy_non_arena" in ids_after
    assert not any(i.startswith("arena_s10_") for i in ids_after)
    assert len([i for i in ids_after if i.startswith("arena_s11_")]) == 2

    # 验证 totalPages 畸形或 season!=11 时触发 ArenaApiError 离线回退，且 meta 写入失败时不提前写脏 snapshot
    class _MalformedTotalPagesClient(_MultiPageS11Client):
        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            return {"season": 11, "totalPages": "not_an_int", "items": dup_class_items[:1]}

    fallback_snap = sync_arena_s11(
        client=_MalformedTotalPagesClient(),
        bundle_path=BUNDLE_PATH,
        snapshot_path=snap_path,
        meta_path=meta_path,
        offline_ok=True,
    )
    assert fallback_snap["offline_fallback"] is True

    bad_meta = tmp_path / "corrupt_meta.json"
    bad_meta.write_text("{not_valid_json", encoding="utf-8")
    unwritten_snap = tmp_path / "should_not_exist.json"
    with pytest.raises(json.JSONDecodeError):
        sync_arena_s11(
            client=_MultiPageS11Client(),
            bundle_path=BUNDLE_PATH,
            snapshot_path=unwritten_snap,
            meta_path=bad_meta,
            update_meta=True,
        )
    assert not unwritten_snap.exists()


def test_all_14_ace_decks_valid_and_pool_isolated():
    DeckRegistry.default.cache_clear()
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    expected_ids = {
        # 原有 7 套
        "dragon_ramp",
        "rune_experiment",
        "sword_midrange",
        "u_rune_pure_spellboost_s11",
        "u_rune_atao_spellboost_s11",
        "u_rune_water_dragon_sb_s11",
        "u_rune_sylva_spell_s11",
        # 新增 7 套（5 指定 + 2 无限快攻）
        "r_portal_orchis_s11",
        "r_elf_dd_s11",
        "r_haven_rabbit_s11",
        "r_witch_chimera_s11",
        "r_nightmare_cerb_s11",
        "u_forest_aggro_s11",
        "u_nightmare_aggro_s11",
        # 997卡解锁 SV AiRENA 排行榜 Top-2 完整构筑
        "r_witch_chimera2005_s11",
        "r_portal_af1950_s11",
    }
    assert set(aces.keys()) == expected_ids
    for did, spec in aces.items():
        assert len(spec.cards) == 40, f"{did} len != 40"
        assert reg.validate_unlimited(spec.class_id, spec.cards) == [], f"{did} invalid"

    # 核心新卡校验
    assert 11174110 in aces["r_portal_orchis_s11"].cards
    assert 11114120 in aces["r_elf_dd_s11"].cards
    assert 11154120 in aces["r_nightmare_cerb_s11"].cards
    assert aces["u_nightmare_aggro_s11"].cards.count(11154120) == 3
    assert aces["u_nightmare_aggro_s11"].cards.count(10852110) == 0
    assert aces["u_nightmare_aggro_s11"].cards.count(10051110) == 1

    rot_ids = {d.id for d in reg.filter_opponents("rotation_s11")}
    unl_ids = {d.id for d in reg.filter_opponents("unlimited")}
    for rid in ("r_portal_orchis_s11", "r_elf_dd_s11", "r_haven_rabbit_s11", "r_witch_chimera_s11", "r_nightmare_cerb_s11"):
        assert rid in rot_ids
        assert rid not in unl_ids
    for uid in ("u_forest_aggro_s11", "u_nightmare_aggro_s11"):
        assert uid in unl_ids
        assert uid not in rot_ids
