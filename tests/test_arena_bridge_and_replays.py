"""SV AiRENA S11 (Ver 1.11.0 ONLY) 状态动作桥接、复盘 `.npz` 契约与实战 Bot 离线/端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from svwb_ai import swb_core
from svwb_ai.arena import (
    ArenaLiveBot,
    ArenaStateBridge,
    SvAiArenaClient,
    game_state_to_live_spec,
    harvest_s11_replay_dataset,
    map_swb_action_to_arena_submit,
    recover_replay_action,
    spectate_frame_to_live_spec,
)
from svwb_ai.arena.client import ArenaApiError
from svwb_ai.arena.replay_dataset import (
    DEFAULT_REPLAY_NPZ_PATH,
    validate_replay_npz_contract,
)
from svwb_ai.brain.router import BrainDecision, TurnStepAdvice
from svwb_ai.decks.registry import DeckRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"


def _sample_decks() -> tuple[list[int], list[int]]:
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    witch_spec = (
        aces["u_rune_sylva_spell_s11"]
        if 10031310 in aces["u_rune_sylva_spell_s11"].cards
        else aces["u_rune_pure_spellboost_s11"]
    )
    witch_deck = list(witch_spec.cards)
    abyss_spec = next(
        (m for m in reg.meta_archetypes() if m.class_id == 5 and 11054120 in m.cards),
        next(m for m in reg.meta_archetypes() if m.class_id == 5),
    )
    abyss_deck = list(abyss_spec.cards)
    return witch_deck, abyss_deck


def test_spectate_frame_and_game_state_bridge_and_hidden_hand():
    swb_core.load_bundle(str(BUNDLE_PATH))
    witch_deck, abyss_deck = _sample_decks()

    frame = {
        "seq": 6,
        "turnCount": 4,
        "phase": "playing",
        "description": "凍空のマジックオウルをプレイ",
        "first": {
            "seatName": "先攻",
            "agentName": "Sylva-S11",
            "life": 19,
            "maxLife": 20,
            "pp": 3,
            "maxPp": 3,
            "canUseExtraPp": False,
            "ep": 2,
            "sep": 2,
            "turnCount": 3,
            "combo": 1,
            "rally": 2,
            "handCount": 2,
            "deckCount": 33,
            "graveyardCount": 2,
            "destroyedFollowerCardIds": [10831120],
            "board": [
                {
                    "index": 0,
                    "cardId": 11132120,
                    "name": "凍空のマジックオウル",
                    "type": "follower",
                    "attack": 2,
                    "defense": 2,
                    "maxDefense": 2,
                    "isEvolved": False,
                    "isSuperEvolved": False,
                    "playedThisTurn": False,
                    "attacksThisTurn": 0,
                    "cantAttack": False,
                    "keywords": "守護 突進",
                }
            ],
            "crests": [{"name": "マナリアスクリプター・ティコ", "countdown": None, "stage": 0, "faith": 0}],
        },
        "second": {
            "seatName": "後攻",
            "agentName": "Abyss-S11",
            "life": 18,
            "maxLife": 20,
            "pp": 0,
            "maxPp": 2,
            "canUseExtraPp": True,
            "ep": 2,
            "sep": 2,
            "turnCount": 2,
            "combo": 0,
            "rally": 1,
            "handCount": 3,
            "deckCount": 34,
            "graveyardCount": 1,
            "destroyedFollowerCardIds": [],
            "board": [
                {
                    "index": 0,
                    "cardId": 11054120,
                    "name": "ドゥームズチェンジ・グレモリー",
                    "type": "follower",
                    "attack": 1,
                    "defense": 3,
                    "maxDefense": 3,
                    "isEvolved": False,
                    "isSuperEvolved": False,
                    "playedThisTurn": False,
                    "attacksThisTurn": 1,
                    "cantAttack": False,
                    "keywords": "守護",
                },
                {
                    "index": 1,
                    "cardId": 10952110,
                    "name": "淵底の大佐",
                    "type": "amulet",
                    "countdown": 3,
                    "stackCount": None,
                    "actedThisTurn": False,
                },
            ],
            "crests": [],
        },
        "firstHand": [
            {"index": 0, "cardId": 10031310, "name": "知恵の輝き", "cost": 1, "boosts": 0, "fused": False, "fusedThisTurn": False},
            {"index": 1, "cardId": 10131320, "name": "ストームブラスト", "cost": 1, "boosts": 3, "fused": False, "fusedThisTurn": False},
        ],
        "secondHand": [
            {"index": 0, "cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー", "cost": 2, "boosts": 0, "fused": False, "fusedThisTurn": False},
            {"index": 1, "cardId": 10952110, "name": "淵底の大佐", "cost": 2, "boosts": 0, "fused": False, "fusedThisTurn": False},
            {"index": 2, "cardId": 10051120, "name": "魅惑のサキュバス・リリム", "cost": 1, "boosts": 0, "fused": False, "fusedThisTurn": False},
        ],
    }

    lookup = {"マナリアスクリプター・ティコ": 10833110}
    spec_rev = spectate_frame_to_live_spec(
        frame,
        seat=0,
        first_deck=witch_deck,
        second_deck=abyss_deck,
        first_class=3,
        second_class=5,
        card_name_lookup=lookup,
        reveal_opponent_hand=True,
    )
    spec_hid = spectate_frame_to_live_spec(
        frame,
        seat=0,
        first_deck=witch_deck,
        second_deck=abyss_deck,
        first_class=3,
        second_class=5,
        card_name_lookup=lookup,
        reveal_opponent_hand=False,
    )

    assert spec_rev["me"]["emblems"] == [{"id": "tico_mysterian_spellcrafter", "countdown": None}]
    assert len(spec_rev["me"]["deck"]) == 33
    g_rev = swb_core.live_build(json.dumps(spec_rev))
    g_hid = swb_core.live_build(json.dumps(spec_hid))
    # obs_v3[0:995] 与对手暗牌完全无关；g_hid 在 2.2.0 公开对手手牌段 [995:1013] 全零，oracle 精确编码对手真实手牌
    obs_rev = bytes(g_rev.observation_v3())
    obs_hid = bytes(g_hid.observation_v3())
    assert obs_rev[:995] == obs_hid[:995]
    assert obs_hid[995:1013] == b"\x00" * 18
    assert bytes(g_rev.observation_oracle()) != bytes(g_hid.observation_oracle())
    assert len(g_rev.observation_v3()) == 1024
    assert len(g_rev.observation_oracle()) == 256
    assert len(g_rev.mask()) == 112

    # 测试实时对战 GameStateResponse（对手暗牌仅传 handCount，绝不伪造明牌）
    state_resp = {
        "gameId": "live-g1",
        "status": "playing",
        "phase": "playing",
        "seq": 8,
        "yourSeat": 1,
        "isYourTurn": True,
        "battle": {
            "totalTurns": 2,
            "turnLimit": 80,
            "current": 1,
            "winner": None,
            "isDraw": False,
            "first": {
                "isSecond": False,
                "life": 20,
                "maxLife": 20,
                "pp": 0,
                "maxPp": 1,
                "turnCount": 1,
                "ep": 2,
                "sep": 2,
                "evolvedThisTurn": False,
                "combo": 0,
                "rally": 0,
                "handCount": 5,
                "deckCount": 35,
                "graveyardCount": 0,
                "publicSpent": [],
                "destroyedFollowers": [],
                "board": [],
                "crests": [],
                "publicHand": [],
            },
            "second": {
                "isSecond": True,
                "life": 20,
                "maxLife": 20,
                "pp": 1,
                "maxPp": 1,
                "turnCount": 1,
                "ep": 2,
                "sep": 2,
                "evolvedThisTurn": False,
                "extraPpEarlyUsed": False,
                "extraPpLateUsed": False,
                "extraPpUsedThisTurn": False,
                "combo": 0,
                "rally": 0,
                "handCount": 5,
                "deckCount": 35,
                "graveyardCount": 0,
                "hand": [
                    {"card": {"cardId": 11132120, "form": "base"}, "boosts": 0, "costModifier": 0, "tempCostDelta": 0, "atkMod": 0, "defMod": 0, "kwMod": 0, "fused": False, "fusedThisTurn": False, "lastWordLost": False},
                    {"card": {"cardId": 10031310, "form": "base"}, "boosts": 0, "costModifier": 0, "tempCostDelta": 0, "atkMod": 0, "defMod": 0, "kwMod": 0, "fused": False, "fusedThisTurn": False, "lastWordLost": False},
                ],
                "board": [],
                "crests": [],
            },
        },
        "legalActions": [
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 11132120},
            {"actionType": "move", "moveKind": "Play", "index": 1, "cardId": 10031310},
            {"actionType": "end_turn"},
        ],
    }
    live_spec = game_state_to_live_spec(state_resp, own_deck_cards=witch_deck, own_class=3, opp_class=5)
    assert live_spec["opp"]["hand"] == []
    assert live_spec["opp"]["hand_hidden"] == 5
    assert live_spec["me"]["extra_pp_available"] is True
    assert live_spec["me"]["extra_pp_uses"] == 0
    g_live = swb_core.live_build(json.dumps(live_spec))
    assert 111 in g_live.legal_actions()

    # 测试 swb_core 推荐 111 (USE_EXTRA_PP) + 1 (打出第 0 张 2 费卡) 时自动映射为 Arena 的 Play index=0
    submit = map_swb_action_to_arena_submit(
        g_live,
        111,
        state_resp["legalActions"],
        state_resp,
        follow_up_actions=[1],
    )
    assert submit == {
        "expectedSeq": 8,
        "actionType": "move",
        "moveKind": "Play",
        "index": 0,
        "cardId": 11132120,
    }


def test_recover_replay_action_all_categories():
    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH)
    witch_deck, abyss_deck = _sample_decks()
    bridge.register_card_names({
        "知恵の輝き": 10031310,
        "凍空のマジックオウル": 11132120,
        "ドゥームズチェンジ・グレモリー": 11054120,
        "淵底の大佐": 10952110,
    })

    # 1. 打出手牌 + 攻击敌方随从 + 进化 + 结束回合
    fr1 = {
        "seq": 10,
        "turnCount": 9,
        "phase": "playing",
        "first": {
            "life": 18,
            "maxLife": 20,
            "pp": 5,
            "maxPp": 5,
            "canUseExtraPp": False,
            "ep": 2,
            "sep": 0,
            "turnCount": 5,
            "combo": 0,
            "rally": 1,
            "handCount": 2,
            "deckCount": 30,
            "graveyardCount": 3,
            "destroyedFollowerCardIds": [],
            "board": [
                {
                    "index": 0,
                    "cardId": 11132120,
                    "name": "凍空のマジックオウル",
                    "type": "follower",
                    "attack": 2,
                    "defense": 2,
                    "maxDefense": 2,
                    "isEvolved": False,
                    "isSuperEvolved": False,
                    "playedThisTurn": False,
                    "attacksThisTurn": 0,
                    "cantAttack": False,
                    "keywords": "",
                }
            ],
            "crests": [],
        },
        "second": {
            "life": 17,
            "maxLife": 20,
            "pp": 0,
            "maxPp": 4,
            "canUseExtraPp": False,
            "ep": 2,
            "sep": 2,
            "turnCount": 4,
            "combo": 0,
            "rally": 1,
            "handCount": 3,
            "deckCount": 31,
            "graveyardCount": 2,
            "destroyedFollowerCardIds": [],
            "board": [
                {
                    "index": 0,
                    "cardId": 11054120,
                    "name": "ドゥームズチェンジ・グレモリー",
                    "type": "follower",
                    "attack": 1,
                    "defense": 3,
                    "maxDefense": 3,
                    "isEvolved": False,
                    "isSuperEvolved": False,
                    "playedThisTurn": False,
                    "attacksThisTurn": 0,
                    "cantAttack": False,
                    "keywords": "守護",
                }
            ],
            "crests": [],
        },
        "firstHand": [
            {"index": 0, "cardId": 11132120, "name": "凍空のマジックオウル", "cost": 2, "boosts": 0},
            {"index": 1, "cardId": 10031310, "name": "知恵の輝き", "cost": 1, "boosts": 0},
        ],
        "secondHand": [],
    }
    g, _ = bridge.spectate_frame_to_game(fr1, 0, witch_deck, abyss_deck, 3, 5)

    # Play slot 1 (`知恵の輝き`) -> 1 + 1 = 2
    fr_after_play = json.loads(json.dumps(fr1))
    fr_after_play["firstHand"] = [fr1["firstHand"][0]]
    act_play = recover_replay_action(
        g,
        fr1,
        fr_after_play,
        {"seq": 10, "seat": 0, "actionType": "move", "description": "知恵の輝きをプレイ"},
        bridge.card_name_lookup,
    )
    assert act_play == 2 and act_play in g.legal_actions()

    # Evolve board slot 0 -> 40
    fr_after_evo = json.loads(json.dumps(fr1))
    fr_after_evo["first"]["board"][0]["isEvolved"] = True
    fr_after_evo["first"]["ep"] = 1
    act_evo = recover_replay_action(
        g,
        fr1,
        fr_after_evo,
        {"seq": 10, "seat": 0, "actionType": "move", "description": "凍空のマジックオウルを進化"},
        bridge.card_name_lookup,
    )
    assert act_evo == 40 and act_evo in g.legal_actions()

    # Attack opp follower slot 0 (`ts=1`) with own slot 0 (`ai=0`) -> 10 + 0*6 + 1 = 11
    fr_after_atk = json.loads(json.dumps(fr1))
    fr_after_atk["first"]["board"][0]["attacksThisTurn"] = 1
    fr_after_atk["first"]["board"][0]["defense"] = 1
    fr_after_atk["second"]["board"][0]["defense"] = 1
    act_atk = recover_replay_action(
        g,
        fr1,
        fr_after_atk,
        {"seq": 10, "seat": 0, "actionType": "move", "description": "凍空のマジックオウルでドゥームズチェンジ・グレモリーを攻撃"},
        bridge.card_name_lookup,
    )
    assert act_atk == 11 and act_atk in g.legal_actions()

    # End turn -> 0
    act_end = recover_replay_action(
        g,
        fr1,
        fr1,
        {"seq": 10, "seat": 0, "actionType": "end_turn", "description": "先攻がターン終了"},
        bridge.card_name_lookup,
    )
    assert act_end == 0 and act_end in g.legal_actions()


def test_mock_harvest_s11_replay_dataset_and_season_guard(tmp_path):
    witch_deck, abyss_deck = _sample_decks()

    class _MockS11ReplayClient:
        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            assert season == 11
            return {
                "season": 11,
                "totalPages": 1,
                "items": [
                    {
                        "rank": 1,
                        "agentId": "ag-witch",
                        "name": "Sylva-S11",
                        "deckClass": "ウィッチ",
                        "rating": 1844,
                        "deckCardIds": witch_deck,
                        "deckCards": [{"cardId": 10031310, "name": "知恵の輝き"}, {"cardId": 11132120, "name": "凍空のマジックオウル"}],
                    },
                    {
                        "rank": 2,
                        "agentId": "ag-abyss",
                        "name": "Abyss-S11",
                        "deckClass": "ナイトメア",
                        "rating": 1758,
                        "deckCardIds": abyss_deck,
                        "deckCards": [{"cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー"}],
                    },
                ],
            }

        def list_agent_games(self, agent_id, page=1, page_size=50):
            return {
                "totalPages": 1,
                "games": [
                    {
                        "gameId": "g-s11-1",
                        "status": "finished",
                        "isAborted": False,
                        "firstAgentId": "ag-witch",
                        "firstAgentName": "Sylva-S11",
                        "firstAgentRating": 1844,
                        "secondAgentId": "ag-abyss",
                        "secondAgentName": "Abyss-S11",
                        "secondAgentRating": 1758,
                        "winnerSeat": 0,
                        "turnCount": 2,
                    }
                ],
            }

        def spectate_game(self, game_id):
            base_first = {
                "life": 20,
                "maxLife": 20,
                "pp": 1,
                "maxPp": 1,
                "canUseExtraPp": False,
                "ep": 2,
                "sep": 2,
                "turnCount": 1,
                "combo": 0,
                "rally": 0,
                "handCount": 1,
                "deckCount": 35,
                "graveyardCount": 0,
                "destroyedFollowerCardIds": [],
                "board": [],
                "crests": [],
            }
            base_second = {
                "life": 20,
                "maxLife": 20,
                "pp": 1,
                "maxPp": 1,
                "canUseExtraPp": True,
                "ep": 2,
                "sep": 2,
                "turnCount": 1,
                "combo": 0,
                "rally": 0,
                "handCount": 1,
                "deckCount": 35,
                "graveyardCount": 0,
                "destroyedFollowerCardIds": [],
                "board": [],
                "crests": [],
            }
            f0 = {
                "seq": 0,
                "turnCount": 1,
                "phase": "playing",
                "first": base_first,
                "second": dict(base_second, pp=0, maxPp=0, turnCount=0),
                "firstHand": [{"index": 0, "cardId": 10031310, "name": "知恵の輝き", "cost": 1, "boosts": 0}],
                "secondHand": [{"index": 0, "cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー", "cost": 2, "boosts": 0}],
            }
            f1 = {
                "seq": 1,
                "turnCount": 1,
                "phase": "playing",
                "first": dict(base_first, pp=0, combo=1, graveyardCount=1),
                "second": dict(base_second, pp=0, maxPp=0, turnCount=0),
                "firstHand": [],
                "secondHand": [{"index": 0, "cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー", "cost": 2, "boosts": 0}],
            }
            f2 = {
                "seq": 2,
                "turnCount": 2,
                "phase": "playing",
                "first": dict(base_first, pp=0, combo=1, graveyardCount=1),
                "second": base_second,
                "firstHand": [],
                "secondHand": [{"index": 0, "cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー", "cost": 2, "boosts": 0}],
            }
            f3 = {
                "seq": 3,
                "turnCount": 2,
                "phase": "playing",
                "first": dict(base_first, pp=0, combo=1, graveyardCount=1),
                "second": dict(
                    base_second,
                    pp=0,
                    canUseExtraPp=False,
                    combo=1,
                    rally=1,
                    board=[{"index": 0, "cardId": 11054120, "name": "ドゥームズチェンジ・グレモリー", "type": "follower", "attack": 1, "defense": 3, "maxDefense": 3, "playedThisTurn": True, "attacksThisTurn": 0, "keywords": "守護"}],
                ),
                "firstHand": [],
                "secondHand": [],
            }
            return {
                "gameId": game_id,
                "status": "finished",
                "isAborted": False,
                "handsRevealed": True,
                "winnerSeat": 0,
                "turnCount": 2,
                "firstAgentRating": 1844,
                "secondAgentRating": 1758,
                "replayFrames": [f0, f1, f2, f3],
                "logs": [
                    {"seq": 0, "seat": 0, "actionType": "move", "description": "知恵の輝きをプレイ"},
                    {"seq": 1, "seat": 0, "actionType": "end_turn", "description": "先攻がターン終了"},
                    {"seq": 2, "seat": 1, "actionType": "move", "description": "ドゥームズチェンジ・グレモリーをプレイ（エクストラPP使用）"},
                ],
            }

    out_npz = tmp_path / "mock_s11.npz"
    stats = harvest_s11_replay_dataset(
        client=_MockS11ReplayClient(),  # type: ignore[arg-type]
        bundle_path=BUNDLE_PATH,
        out_path=out_npz,
        max_games=5,
        min_rating=1550,
    )
    assert stats.season == 11
    assert stats.games_harvested == 1
    assert stats.witch_games == 1
    # 3 条 Arena 日志（含 1 条自动 ExtraPP 出牌 -> 展开为 111 + 1 两步）共 4 条合法样本
    assert stats.total_samples == 4
    assert stats.avg_match_rate == 1.0

    with np.load(out_npz, allow_pickle=False) as data:
        meta = validate_replay_npz_contract(data)
        assert meta["season"] == 11
        assert list(data["action"]) == [1, 0, 111, 1]
        assert list(data["outcome"]) == [1.0, 1.0, -1.0, -1.0]
        assert list(data["actor_class"]) == [3, 3, 5, 5]
        assert list(data["actor_rating"]) == [1844, 1844, 1758, 1758]


def test_arena_live_bot_e2e_with_409_retry():
    witch_deck, _ = _sample_decks()

    class _StubRouter:
        def decide(self, game, my_deck_cards, my_class, opp_class, opp_revealed=None, time_budget_ms=1100):
            acts = game.legal_actions()
            chosen = 1 if 1 in acts else acts[0]
            return BrainDecision(
                recommended_action=chosen,
                win_prob=0.72,
                is_lethal=False,
                steps_cn=[TurnStepAdvice(action_id=chosen, text_cn="打出第1张手牌", q_value=0.25)],
                routed_model="u_rune_sylva_spell_s11",
                opp_top_archetypes=[("arena_s11_mid_nightmare", 0.9)],
                opp_warnings_cn=[],
                elapsed_ms=5.0,
            )

    class _MockLiveServer:
        def __init__(self):
            self.state_calls = 0
            self.submitted: list[dict[str, Any]] = []

        def join_game(self, *, new_game=None, key=None, wait_seconds=None):
            return {"status": "matched", "gameId": "live-match-1", "seat": 0, "opponentName": "Opp", "opponentRating": 1700}

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.state_calls += 1
            if self.state_calls <= 2:
                seq = 2 if self.state_calls == 1 else 3
                return {
                    "gameId": game_id,
                    "status": "playing",
                    "phase": "playing",
                    "seq": seq,
                    "yourSeat": 0,
                    "isYourTurn": True,
                    "battle": {
                        "totalTurns": 1,
                        "turnLimit": 80,
                        "current": 0,
                        "winner": None,
                        "isDraw": False,
                        "first": {
                            "isSecond": False,
                            "life": 20,
                            "maxLife": 20,
                            "pp": 1,
                            "maxPp": 1,
                            "turnCount": 1,
                            "ep": 2,
                            "sep": 2,
                            "evolvedThisTurn": False,
                            "handCount": 1,
                            "deckCount": 35,
                            "hand": [{"card": {"cardId": 10031310, "form": "base"}, "boosts": 0, "costModifier": 0, "tempCostDelta": 0, "atkMod": 0, "defMod": 0, "kwMod": 0, "fused": False, "fusedThisTurn": False, "lastWordLost": False}],
                            "board": [],
                            "crests": [],
                        },
                        "second": {
                            "isSecond": True,
                            "life": 20,
                            "maxLife": 20,
                            "pp": 0,
                            "maxPp": 0,
                            "turnCount": 0,
                            "ep": 2,
                            "sep": 2,
                            "evolvedThisTurn": False,
                            "handCount": 4,
                            "deckCount": 36,
                            "board": [],
                            "crests": [],
                            "publicHand": [],
                        },
                    },
                    "legalActions": [
                        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
                        {"actionType": "end_turn"},
                    ],
                }
            return {
                "gameId": game_id,
                "status": "finished",
                "phase": "finished",
                "seq": 4,
                "yourSeat": 0,
                "isYourTurn": False,
                "battle": {"totalTurns": 9, "turnLimit": 80, "current": 0, "winner": 0, "isDraw": False, "first": {}, "second": {}},
                "legalActions": [],
            }

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            if expected_seq == 2:
                raise ArenaApiError("conflict", status_code=409)
            self.submitted.append({"expectedSeq": expected_seq, "actionType": action_type, **kwargs})
            return {"ok": True}

    srv = _MockLiveServer()
    bot = ArenaLiveBot(
        client=srv,  # type: ignore[arg-type]
        router=_StubRouter(),  # type: ignore[arg-type]
        deck_cards=witch_deck,
        own_class=3,
    )
    result = bot.play_one_game()
    assert result.game_id == "live-match-1"
    assert result.status == "finished"
    assert result.winner_seat == 0
    assert result.outcome == 1.0
    assert result.actions_submitted == 1
    assert srv.submitted[0]["expectedSeq"] == 3
    assert srv.submitted[0]["move_kind"] == "Play"
    assert srv.submitted[0]["card_id"] == 10031310
    assert result.submitted_history[-1]["moveKind"] == "Play"
    assert result.submitted_history[-1]["cardId"] == 10031310


def test_live_harvested_s11_replays_npz_invariants():
    if not DEFAULT_REPLAY_NPZ_PATH.is_file():
        pytest.skip("data/decks/arena_s11_replays.npz 尚未生成")

    size_bytes = DEFAULT_REPLAY_NPZ_PATH.stat().st_size
    assert size_bytes <= 10 * 1024 * 1024, f"npz 体积超过 10MB 上限: {size_bytes}"

    with np.load(DEFAULT_REPLAY_NPZ_PATH, allow_pickle=False) as data:
        meta = validate_replay_npz_contract(data, allow_empty=False)
        assert meta["season"] == 11
        assert meta["games_harvested"] >= 80
        assert meta["total_samples"] >= 2000
        assert meta["witch_samples"] >= 500
        assert meta["avg_match_rate"] >= 0.55
        assert "dropped_substeps" in meta
        assert "class_sample_counts" in meta
        assert sum(meta["class_sample_counts"].values()) == meta["total_samples"]
        assert int(data["obs_v3"].shape[0]) == meta["total_samples"]


def test_harvest_empty_protection_season_guards_and_deck_subset_check(tmp_path):
    from svwb_ai.arena import assert_season_11, is_season_11_payload
    from svwb_ai.arena.replay_dataset import extract_samples_from_spectate

    witch_deck, abyss_deck = _sample_decks()
    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH)

    # 1. assert_season_11 / is_season_11_payload 严格拒绝 S10 与畸形值
    assert assert_season_11({"season": 11}) == 11
    assert assert_season_11({}) == 11
    with pytest.raises(ArenaApiError, match="season=11"):
        assert_season_11({"season": 10})
    with pytest.raises(ArenaApiError):
        assert_season_11({"season": True})
    assert is_season_11_payload({"season": 11}) is True
    assert is_season_11_payload({"season": 10}) is False
    assert is_season_11_payload({"season": "bad"}) is False

    # 2. 起手手牌不属于 40 张注册牌表（Agent 历史改牌）或重名无 agentId 对局必须严格跳过
    non_witch_card = next(c for c in abyss_deck if c not in witch_deck)
    mismatched_spectate = {
        "gameId": "g-deck-changed",
        "season": 11,
        "status": "finished",
        "isAborted": False,
        "handsRevealed": True,
        "winnerSeat": 0,
        "replayFrames": [
            {
                "seq": 0,
                "turnCount": 1,
                "phase": "playing",
                "first": {"life": 20, "maxLife": 20, "pp": 1, "maxPp": 1, "ep": 2, "sep": 2, "turnCount": 1, "handCount": 1, "deckCount": 35, "board": [], "crests": []},
                "second": {"life": 20, "maxLife": 20, "pp": 0, "maxPp": 0, "ep": 2, "sep": 2, "turnCount": 0, "handCount": 1, "deckCount": 35, "board": [], "crests": []},
                "firstHand": [{"index": 0, "cardId": non_witch_card, "name": "改牌残留", "cost": 1, "boosts": 0}],
                "secondHand": [{"index": 0, "cardId": abyss_deck[0], "name": "合法卡", "cost": 2, "boosts": 0}],
            },
            {
                "seq": 1,
                "turnCount": 1,
                "phase": "playing",
                "first": {"life": 20, "maxLife": 20, "pp": 1, "maxPp": 1, "ep": 2, "sep": 2, "turnCount": 1, "handCount": 1, "deckCount": 35, "board": [], "crests": []},
                "second": {"life": 20, "maxLife": 20, "pp": 0, "maxPp": 0, "ep": 2, "sep": 2, "turnCount": 0, "handCount": 1, "deckCount": 35, "board": [], "crests": []},
                "firstHand": [{"index": 0, "cardId": non_witch_card, "name": "改牌残留", "cost": 1, "boosts": 0}],
                "secondHand": [{"index": 0, "cardId": abyss_deck[0], "name": "合法卡", "cost": 2, "boosts": 0}],
            },
        ],
        "logs": [{"seq": 0, "seat": 0, "actionType": "end_turn", "description": "先攻がターン終了"}],
    }
    arrs_bad, _, _ = extract_samples_from_spectate(
        mismatched_spectate,
        first_deck=witch_deck,
        second_deck=abyss_deck,
        first_class=3,
        second_class=5,
        first_rating=1800,
        second_rating=1750,
        bridge=bridge,
    )
    assert arrs_bad["action"].shape[0] == 0

    # 3. 0 样本防覆盖保护：已有 .npz 文件绝不被空采集覆盖，除非显式传 allow_empty=True
    class _ZeroSampleS11Client:
        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            return {
                "season": 11,
                "totalPages": 1,
                "items": [
                    {"rank": 1, "agentId": "ag-w", "name": "DupName", "deckClass": "ウィッチ", "rating": 1844, "deckCardIds": witch_deck},
                    {"rank": 2, "agentId": "ag-a", "name": "DupName", "deckClass": "ナイトメア", "rating": 1758, "deckCardIds": abyss_deck},
                ],
            }

        def list_agent_games(self, agent_id, page=1, page_size=50):
            return {
                "totalPages": 1,
                "games": [
                    # 仅重名、缺失/不匹配 agentId 的对局 + season=10 旧局均应被过滤为 0 候选
                    {"gameId": "g-no-id", "status": "finished", "isAborted": False, "firstAgentName": "DupName", "secondAgentName": "DupName", "firstAgentRating": 1844, "secondAgentRating": 1758},
                    {"gameId": "g-s10", "season": 10, "status": "finished", "isAborted": False, "firstAgentId": "ag-w", "secondAgentId": "ag-a", "firstAgentRating": 1844, "secondAgentRating": 1758},
                ],
            }

        def spectate_game(self, game_id):
            raise AssertionError("不应拉取已被过滤的对局")

    protected_npz = tmp_path / "existing.npz"
    sentinel_bytes = b"PROTECTED_EXISTING_NPZ_PAYLOAD"
    protected_npz.write_bytes(sentinel_bytes)

    with pytest.raises(RuntimeError, match="样本数为 0"):
        harvest_s11_replay_dataset(
            client=_ZeroSampleS11Client(),  # type: ignore[arg-type]
            bundle_path=BUNDLE_PATH,
            out_path=protected_npz,
            max_games=5,
            min_rating=1550,
            allow_empty=False,
        )
    assert protected_npz.read_bytes() == sentinel_bytes

    empty_ok_npz = tmp_path / "allowed_empty.npz"
    empty_stats = harvest_s11_replay_dataset(
        client=_ZeroSampleS11Client(),  # type: ignore[arg-type]
        bundle_path=BUNDLE_PATH,
        out_path=empty_ok_npz,
        max_games=5,
        min_rating=1550,
        allow_empty=True,
    )
    assert empty_stats.total_samples == 0
    assert empty_ok_npz.is_file()


def test_live_bot_resilience_timeout_pollpath_and_cli(capsys):
    from svwb_ai.arena import live_bot as bot_mod

    witch_deck, _ = _sample_decks()

    # 1. choose_action 异常时自动降级提交 end_turn，不断线判负
    class _ExplodingRouter:
        def decide(self, *args, **kwargs):
            raise RuntimeError("simulated router failure")

    class _FallbackServer:
        def __init__(self):
            self.calls = 0
            self.submitted = []

        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            self.calls += 1
            if self.calls == 1:
                return {
                    "gameId": game_id,
                    "status": "playing",
                    "phase": "playing",
                    "seq": 5,
                    "yourSeat": 0,
                    "isYourTurn": True,
                    "battle": {"totalTurns": 3, "first": {"hand": [], "board": []}, "second": {"handCount": 3, "deckCount": 30, "board": []}},
                    "legalActions": [
                        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10031310},
                        {"actionType": "end_turn"},
                    ],
                }
            return {
                "gameId": game_id,
                "status": "finished",
                "phase": "finished",
                "seq": 6,
                "yourSeat": 0,
                "isYourTurn": False,
                "battle": {"totalTurns": 4, "winner": 0, "isDraw": False},
                "legalActions": [],
            }

        def submit_action(self, game_id, expected_seq, action_type, **kwargs):
            self.submitted.append((expected_seq, action_type))
            return {"ok": True}

    fb_srv = _FallbackServer()
    fb_bot = ArenaLiveBot(client=fb_srv, router=_ExplodingRouter(), deck_cards=witch_deck, own_class=3)  # type: ignore[arg-type]
    fb_res = fb_bot.play_one_game(game_id="g-fallback")
    assert fb_res.status == "finished"
    assert fb_srv.submitted == [(5, "end_turn")]

    # 2. max_polls 耗尽且未结束时显式抛 ArenaApiError，绝不伪装成 0.0 平局
    class _NeverEndingServer:
        def get_game_state(self, game_id, *, after_seq=None, wait_seconds=None):
            return {"gameId": game_id, "status": "playing", "phase": "playing", "seq": 1, "yourSeat": 0, "isYourTurn": False, "battle": {}}

    timeout_bot = ArenaLiveBot(client=_NeverEndingServer(), router=_ExplodingRouter(), deck_cards=witch_deck, own_class=3, max_polls=3)  # type: ignore[arg-type]
    with pytest.raises(ArenaApiError, match="轮询超时"):
        timeout_bot.play_one_game(game_id="g-timeout")

    # 3. pollPath 路径穿越拦截
    class _EvilPollServer:
        def join_game(self, **kwargs):
            return {"status": "waiting", "gameId": None, "seat": None, "opponentName": None, "opponentRating": None, "pollPath": "/api/../admin/secret"}

    evil_bot = ArenaLiveBot(client=_EvilPollServer(), router=_ExplodingRouter(), deck_cards=witch_deck, own_class=3)  # type: ignore[arg-type]
    with pytest.raises(ArenaApiError, match="pollPath"):
        evil_bot.play_one_game()

    # 4. CLI 非法 --deck-id 报错退出 & ArenaApiError 返回码 1
    with pytest.raises(SystemExit) as exc_info:
        bot_mod.main(["--deck-id", "non_existent_deck_xyz"])
    assert exc_info.value.code == 2

    rc = bot_mod.main(["--deck-id", "u_rune_sylva_spell_s11"])
    captured = capsys.readouterr().out
    assert rc == 1
    assert "api_key" in captured


def test_winter_orchis_emblem_11174112_and_hand_granted_keywords_bridge():
    swb_core.load_bundle(str(BUNDLE_PATH))
    reg = DeckRegistry.default()
    portal_cards = list(reg.ace_decks()["r_portal_orchis_s11"].cards)
    witch_cards = list(reg.ace_decks()["u_rune_sylva_spell_s11"].cards)

    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH)
    assert bridge.card_name_lookup["ウィンターハート・オーキス＆ツヴァイ"] == 11174110
    assert bridge.card_name_lookup["キレイの女王・ピアシィ"] == 11114120
    assert bridge.card_name_lookup["聖夜の獄炎・ケルベロス"] == 11154120

    # 1. SpectateFrameDto：无需额外 lookup，日文纹章名与 11174112 均精准解析 + 手牌必杀傀儡透传
    frame = {
        "seq": 12,
        "turnCount": 19,
        "phase": "playing",
        "first": {
            "life": 18,
            "maxLife": 20,
            "pp": 5,
            "maxPp": 10,
            "canUseExtraPp": False,
            "ep": 1,
            "sep": 1,
            "turnCount": 10,
            "combo": 0,
            "rally": 4,
            "handCount": 2,
            "deckCount": 22,
            "graveyardCount": 6,
            "destroyedFollowerCardIds": [],
            "board": [],
            "crests": [{"name": "ウィンターハート・オーキス＆ツヴァイ", "countdown": None, "stage": 0, "faith": 0}],
        },
        "second": {
            "life": 20,
            "maxLife": 20,
            "pp": 0,
            "maxPp": 9,
            "canUseExtraPp": False,
            "ep": 1,
            "sep": 2,
            "turnCount": 9,
            "combo": 0,
            "rally": 2,
            "handCount": 2,
            "deckCount": 23,
            "graveyardCount": 5,
            "destroyedFollowerCardIds": [],
            "board": [],
            "crests": [{"name": "纹章：凛冬之心·奥契丝&枷薇", "countdown": None}],
        },
        "firstHand": [
            {"index": 0, "cardId": 90071110, "name": "操り人形", "cost": 0, "boosts": 0, "keywords": "突進 必殺"},
            {"index": 1, "cardId": 90071120, "name": "改良型・操り人形", "cost": 1, "boosts": 0, "keywords": "突進 必殺"},
        ],
        "secondHand": [],
    }
    spec = spectate_frame_to_live_spec(
        frame,
        seat=0,
        first_deck=portal_cards,
        second_deck=witch_cards,
        first_class=7,
        second_class=3,
    )
    assert spec["me"]["emblems"] == [{"id": "winterfest_11174112", "countdown": None}]
    assert spec["opp"]["emblems"] == [{"id": "winterfest_11174112", "countdown": None}]
    assert spec["me"]["hand_info"][0]["kw"] == ["必杀"]
    assert spec["me"]["hand_info"][1]["kw"] == ["必杀"]

    g = swb_core.live_build(json.dumps(spec))
    g.step(1)  # 打出 0 费带必杀的悬丝傀儡 -> 触发 11174112 纹章再获疾驰+守护
    view = json.loads(swb_core.live_view(g, 0))
    unit = view["me"]["board"][0]
    assert unit["card"] == 90071110
    assert {"必杀", "疾驰", "守护"}.issubset(set(unit["kw"]))

    # 2. BattleStateDto (`GameStateResponse`)：kwMod 位掩码 8 (必杀) + 显式 emblemId 透传
    state_resp = {
        "gameId": "live-orchis",
        "status": "playing",
        "phase": "playing",
        "seq": 20,
        "yourSeat": 0,
        "isYourTurn": True,
        "battle": {
            "totalTurns": 19,
            "turnLimit": 80,
            "current": 0,
            "first": {
                "isSecond": False,
                "life": 18,
                "maxLife": 20,
                "pp": 5,
                "maxPp": 10,
                "turnCount": 10,
                "ep": 1,
                "sep": 1,
                "evolvedThisTurn": False,
                "handCount": 1,
                "deckCount": 22,
                "hand": [
                    {"card": {"cardId": 90071110, "form": "base"}, "boosts": 0, "costModifier": 0, "tempCostDelta": 0, "kwMod": 8, "fused": False, "fusedThisTurn": False},
                ],
                "board": [],
                "crests": [{"definition": "11174112", "countdown": None}],
            },
            "second": {
                "isSecond": True,
                "life": 20,
                "maxLife": 20,
                "pp": 0,
                "maxPp": 9,
                "turnCount": 9,
                "ep": 1,
                "sep": 2,
                "handCount": 4,
                "deckCount": 23,
                "board": [],
                "crests": [],
                "publicHand": [],
            },
        },
        "legalActions": [],
    }
    live_spec = game_state_to_live_spec(state_resp, own_deck_cards=portal_cards, own_class=7, opp_class=3)
    assert live_spec["me"]["emblems"] == [{"id": "winterfest_11174112", "countdown": None}]
    assert live_spec["me"]["hand_info"][0]["kw"] == ["必杀"]
    g_live = swb_core.live_build(json.dumps(live_spec))
    v_live = json.loads(swb_core.live_view(g_live, 0))
    assert "必杀" in v_live["me"]["hand_info"][0].get("kw", [])


def test_harvest_per_class_quota_balanced_selection(tmp_path):
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    portal_deck = list(aces["r_portal_orchis_s11"].cards)
    elf_deck = list(aces["r_elf_dd_s11"].cards)
    witch_deck = list(aces["u_rune_sylva_spell_s11"].cards)

    class _BalancedMockClient:
        def get_leaderboard(self, page=1, page_size=100, scope=None, season=None):
            return {
                "season": 11,
                "totalPages": 1,
                "items": [
                    {"rank": 1, "agentId": "ag-witch", "name": "W", "deckClass": "ウィッチ", "rating": 1900, "deckCardIds": witch_deck},
                    {"rank": 2, "agentId": "ag-portal", "name": "P", "deckClass": "ネメシス", "rating": 1880, "deckCardIds": portal_deck},
                    {"rank": 3, "agentId": "ag-elf", "name": "E", "deckClass": "エルフ", "rating": 1860, "deckCardIds": elf_deck},
                ],
            }

        def list_agent_games(self, agent_id, page=1, page_size=50):
            # 巫师有 4 局更高分，超越者/精灵各有 3 局内战；默认无 quota 时会被巫师占满，开启 per_class_quota=2 应 3 职业各拿 2 局
            if agent_id == "ag-witch":
                return {
                    "totalPages": 1,
                    "games": [
                        {"gameId": f"gw-{i}", "status": "finished", "isAborted": False, "firstAgentId": "ag-witch", "firstAgentRating": 1900, "secondAgentId": "ag-witch", "secondAgentRating": 1900, "turnCount": 2}
                        for i in range(4)
                    ],
                }
            if agent_id == "ag-portal":
                return {
                    "totalPages": 1,
                    "games": [
                        {"gameId": f"gp-{i}", "status": "finished", "isAborted": False, "firstAgentId": "ag-portal", "firstAgentRating": 1880, "secondAgentId": "ag-portal", "secondAgentRating": 1880, "turnCount": 2}
                        for i in range(3)
                    ],
                }
            return {
                "totalPages": 1,
                "games": [
                    {"gameId": f"ge-{i}", "status": "finished", "isAborted": False, "firstAgentId": "ag-elf", "firstAgentRating": 1860, "secondAgentId": "ag-elf", "secondAgentRating": 1860, "turnCount": 2}
                    for i in range(3)
                ],
            }

        def spectate_game(self, game_id):
            if game_id.startswith("gw-"):
                aid, cid, deck = "ag-witch", 10031310, witch_deck
            elif game_id.startswith("gp-"):
                aid, cid, deck = "ag-portal", portal_deck[0], portal_deck
            else:
                aid, cid, deck = "ag-elf", elf_deck[0], elf_deck
            base = {"life": 20, "maxLife": 20, "pp": 1, "maxPp": 1, "canUseExtraPp": False, "ep": 2, "sep": 2, "turnCount": 1, "combo": 0, "rally": 0, "handCount": 1, "deckCount": 35, "graveyardCount": 0, "destroyedFollowerCardIds": [], "board": [], "crests": []}
            return {
                "gameId": game_id,
                "season": 11,
                "status": "finished",
                "isAborted": False,
                "handsRevealed": True,
                "winnerSeat": 0,
                "turnCount": 1,
                "firstAgentId": aid,
                "secondAgentId": aid,
                "firstAgentRating": 1880,
                "secondAgentRating": 1880,
                "replayFrames": [
                    {"seq": 0, "turnCount": 1, "phase": "playing", "first": base, "second": dict(base, pp=0, maxPp=0, turnCount=0), "firstHand": [{"index": 0, "cardId": cid, "cost": 1, "boosts": 0}], "secondHand": [{"index": 0, "cardId": deck[0], "cost": 1, "boosts": 0}]},
                    {"seq": 1, "turnCount": 1, "phase": "playing", "first": base, "second": dict(base, pp=0, maxPp=0, turnCount=0), "firstHand": [{"index": 0, "cardId": cid, "cost": 1, "boosts": 0}], "secondHand": [{"index": 0, "cardId": deck[0], "cost": 1, "boosts": 0}]},
                ],
                "logs": [{"seq": 0, "seat": 0, "actionType": "end_turn", "description": "先攻がターン終了"}],
            }

    out_bal = tmp_path / "balanced.npz"
    stats = harvest_s11_replay_dataset(
        client=_BalancedMockClient(),  # type: ignore[arg-type]
        bundle_path=BUNDLE_PATH,
        out_path=out_bal,
        max_games=6,
        min_rating=1550,
        per_class_quota=2,
    )
    assert stats.games_harvested == 6
    assert stats.per_class_quota == 2
    assert set(stats.class_sample_counts.keys()) == {"1", "3", "7"}
    assert stats.class_sample_counts == {"1": 2, "3": 2, "7": 2}

    with np.load(out_bal, allow_pickle=False) as data:
        meta = validate_replay_npz_contract(data, allow_empty=False)
        assert meta["per_class_quota"] == 2
        assert meta["class_sample_counts"] == {"1": 2, "3": 2, "7": 2}

    with pytest.raises(ValueError, match="per_class_quota"):
        harvest_s11_replay_dataset(
            client=_BalancedMockClient(),  # type: ignore[arg-type]
            bundle_path=BUNDLE_PATH,
            out_path=tmp_path / "bad.npz",
            per_class_quota=0,
        )


def test_unknown_card_three_layer_defense_and_telemetry(tmp_path):
    """验证未知随从/未知护符/我方未知手牌的零技能精准降级、opp_revealed 防污染与未知卡自动采集日志。"""
    reg = DeckRegistry.default()
    witch_deck = list(reg.ace_decks()["r_witch_chimera2005_s11"].cards)
    log_path = tmp_path / "unknown_seen.jsonl"
    bridge = ArenaStateBridge(bundle_path=BUNDLE_PATH, unknown_log_path=log_path)

    state_resp = {
        "gameId": "unk-test-1",
        "seq": 5,
        "status": "playing",
        "phase": "playing",
        "yourSeat": 0,
        "isYourTurn": True,
        "battle": {
            "totalTurns": 4,
            "first": {
                "life": 18,
                "maxLife": 20,
                "pp": 4,
                "maxPp": 4,
                "ep": 2,
                "sep": 2,
                "turnCount": 2,
                "deckCount": 32,
                "hand": [
                    {"cardId": 99991110, "name": "神秘新随从", "type": "follower", "cost": 3},
                    {"cardId": 99992210, "name": "神秘新护符", "type": "amulet", "cost": 2},
                ],
                "board": [],
                "destroyedFollowers": [],
                "publicSpent": [],
                "crests": [],
            },
            "second": {
                "life": 19,
                "maxLife": 20,
                "pp": 3,
                "maxPp": 3,
                "ep": 2,
                "sep": 2,
                "turnCount": 2,
                "handCount": 4,
                "deckCount": 32,
                "board": [
                    {
                        "cardId": 99993110,
                        "name": "敌方未知守护随从",
                        "type": "follower",
                        "attack": 4,
                        "defense": 5,
                        "maxDefense": 5,
                        "keywords": 1,
                    },
                    {
                        "cardId": 99994210,
                        "name": "敌方未知倒数护符",
                        "type": "amulet",
                        "countdown": 2,
                    },
                ],
                "destroyedFollowers": [],
                "publicSpent": [{"cardId": 99995310, "name": "敌方未知法术"}, {"cardId": 10031210}],
                "crests": [],
            },
        },
        "legalActions": [{"actionType": "end_turn"}],
    }

    game, spec = bridge.game_state_to_game(
        state_resp,
        own_deck_cards=witch_deck,
        own_class=3,
        opp_class=3,
        strict_cards=False,
    )
    assert game is not None
    assert spec["me"]["hand"] == [10002120, 10911210]
    assert spec["me"]["hand_info"][0]["cost"] == 3
    assert spec["me"]["hand_info"][1]["cost"] == 2
    assert spec["opp"]["board"][0]["kind"] == "unit"
    assert spec["opp"]["board"][0]["card"] == 10002120
    assert spec["opp"]["board"][0]["atk"] == 4 and spec["opp"]["board"][0]["hp"] == 5
    assert "守护" in spec["opp"]["board"][0]["kw"]
    assert spec["opp"]["board"][1]["kind"] == "amulet"
    assert spec["opp"]["board"][1]["card"] == 10911210
    assert spec["opp"]["board"][1]["countdown"] == 2
    assert spec["opp"]["revealed"] == [10031210]
    assert {99991110, 99992210, 99993110, 99994210, 99995310}.issubset(bridge.unknown_cards_seen.keys())
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {int(r["card_id"]) for r in lines} >= {99991110, 99992210, 99993110, 99994210, 99995310}


def test_fuse_action_sends_confirm_zero_instead_of_hand_slot_choices():
    """实盘回归：SV AiRENA Fuse 的 target 已指定主素材槽位，choices=[0,1,2,3] 必须发 [0] 确认单素材融合，绝不把 target 手牌槽位写入 choices 触发 400 invalid_choices。"""
    swb_core.load_bundle(str(BUNDLE_PATH))
    spec = {
        "turn": 7,
        "first": 0,
        "me": {
            "class_id": 7,
            "hp": 18,
            "pp": 5,
            "max_pp": 5,
            "turns_started": 4,
            "hand": [
                11074120,  # 0: ディメンションストレンジャー
                90001210,  # 1: 神域の物証 (target=1)
                90001210,  # 2: 神域の物証
                90001210,  # 3: 神域の物証
                10874120,  # 4: アナタの先輩・エース
                90071110,  # 5: 操り人形
                90071110,  # 6: 操り人形
                11074110,  # 7: 人滅の三悪・ランペイジ (index=7)
                90001210,  # 8: 神域の物証
            ],
            "deck": [10071110] * 20,
            "board": [],
        },
        "opp": {
            "class_id": 3,
            "hp": 18,
            "pp": 5,
            "max_pp": 5,
            "turns_started": 4,
            "hand_count": 4,
            "deck": [10031110] * 20,
            "board": [],
        },
    }
    game = swb_core.live_build(json.dumps(spec))
    fuse_aid = next(a for a in game.legal_actions() if 79 <= a < 106 and (a - 79) // 3 == 7)
    legal_actions = [
        {
            "actionType": "move",
            "moveKind": "Fuse",
            "index": 7,
            "cardId": 11074110,
            "target": 1,
            "targetCardId": 90001210,
            "choices": [0, 1, 2, 3],
            "label": "人滅の三悪・ランペイジに神域の物証を融合",
        },
        {
            "actionType": "move",
            "moveKind": "Fuse",
            "index": 7,
            "cardId": 11074110,
            "target": 2,
            "targetCardId": 90001210,
            "choices": [0, 1, 2, 3],
            "label": "人滅の三悪・ランペイジに神域の物証を融合",
        },
        {"actionType": "end_turn", "moveKind": None, "index": None, "cardId": None, "target": None, "targetCardId": None, "choices": None, "label": "ターン終了"},
    ]
    state_resp = {"seq": 57, "legalActions": legal_actions}

    # 1. 有 follow_up_actions 选择槽位 1（choice action 45）时：target=1 且 choices=[0]，零 fallback
    fb_1: list[str] = []
    req_1 = map_swb_action_to_arena_submit(
        game,
        fuse_aid,
        legal_actions,
        state_resp,
        follow_up_actions=[45],
        fallback_reason_out=fb_1,
    )
    assert req_1["moveKind"] == "Fuse"
    assert req_1["index"] == 7
    assert req_1["target"] == 1
    assert req_1["choices"] == [0]
    assert fb_1 == []

    # 2. 无 follow_up_actions 时（经 1-ply 择优）：同样必须发 choices=[0]，不得误发 [1]/[2]
    fb_2: list[str] = []
    req_2 = map_swb_action_to_arena_submit(
        game,
        fuse_aid,
        legal_actions,
        state_resp,
        follow_up_actions=None,
        fallback_reason_out=fb_2,
    )
    assert req_2["moveKind"] == "Fuse"
    assert req_2["choices"] == [0]
    assert fb_2 == []

    # 3. 当仅剩 1 张可融合素材、服务端 choices=None 时，提交请求不得携带冗余 choices 字段
    la_no_choices = [
        dict(legal_actions[0], choices=None),
        legal_actions[-1],
    ]
    fb_3: list[str] = []
    req_3 = map_swb_action_to_arena_submit(
        game,
        fuse_aid,
        la_no_choices,
        {"seq": 58, "legalActions": la_no_choices},
        follow_up_actions=[45],
        fallback_reason_out=fb_3,
    )
    assert req_3["moveKind"] == "Fuse"
    assert req_3["target"] == 1
    assert "choices" not in req_3
    assert fb_3 == []

