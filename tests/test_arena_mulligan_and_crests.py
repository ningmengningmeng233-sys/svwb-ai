"""回归测试：SV AiRENA 起手换牌位掩码映射、复盘换牌恢复与日文片假名纹章自动识别。"""

from __future__ import annotations

import pytest

from svwb_ai import swb_core
from svwb_ai.arena.state_bridge import (
    CHOICE_OFFSET,
    DEFAULT_BUNDLE_PATH,
    ArenaStateBridge,
    _parse_mulligan_option_id,
    map_swb_action_to_arena_submit,
    recover_replay_action,
)
from svwb_ai.decks.registry import DeckRegistry


@pytest.fixture(scope="module")
def _loaded_bundle() -> None:
    swb_core.load_bundle(str(DEFAULT_BUNDLE_PATH))


def test_parse_mulligan_option_id_bitmask_and_compat() -> None:
    assert _parse_mulligan_option_id("mulligan:0") == []
    assert _parse_mulligan_option_id("mulligan:1") == [0]
    assert _parse_mulligan_option_id("mulligan:2") == [1]
    assert _parse_mulligan_option_id("mulligan:3") == [0, 1]
    assert _parse_mulligan_option_id("mulligan:9") == [0, 3]
    assert _parse_mulligan_option_id("mulligan:15") == [0, 1, 2, 3]
    assert _parse_mulligan_option_id("mulligan:none") == []
    assert _parse_mulligan_option_id("mulligan:") == []
    assert _parse_mulligan_option_id("mulligan:0,2") == [0, 2]
    assert _parse_mulligan_option_id("mulligan:16") is None
    assert _parse_mulligan_option_id("other:1") is None


@pytest.mark.parametrize(
    "template_la",
    [
        {"actionType": "mulligan"},
        {"actionType": "mulligan", "choices": None},
        {"actionType": "mulligan", "choices": []},
        {"actionType": "mulligan", "choices": [0, 1, 2, 3]},
        {"actionType": "mulligan", "returnIndices": []},
    ],
)
def test_live_mulligan_all_16_bitmasks_no_fallback(_loaded_bundle: None, template_la: dict) -> None:
    reg = DeckRegistry.default()
    d = reg.ace_decks()["r_portal_af1950_s11"]
    game = swb_core.Game(list(d.cards), d.class_id, list(d.cards), d.class_id, 42)
    game.reset(42)

    state_resp = {"seq": 0, "phase": "mulligan", "yourSeat": 0}
    for mask in range(16):
        aid = CHOICE_OFFSET + mask
        expected_ret = [i for i in range(4) if (mask & (1 << i)) != 0]
        fallbacks: list[str] = []
        req = map_swb_action_to_arena_submit(
            game,
            aid,
            [dict(template_la)],
            state_resp,
            fallback_reason_out=fallbacks,
        )
        assert fallbacks == [], f"mask={mask} 不应触发回退，实际: {fallbacks}"
        assert req == {
            "expectedSeq": 0,
            "actionType": "mulligan",
            "returnIndices": expected_ret,
        }


def test_live_mulligan_explicit_16_legal_actions_return_indices(_loaded_bundle: None) -> None:
    reg = DeckRegistry.default()
    d = reg.ace_decks()["r_portal_af1950_s11"]
    game = swb_core.Game(list(d.cards), d.class_id, list(d.cards), d.class_id, 42)
    game.reset(42)

    all_16 = [
        {"actionType": "mulligan", "returnIndices": [i for i in range(4) if (m & (1 << i)) != 0]}
        for m in range(16)
    ]
    fallbacks: list[str] = []
    # action_id=54 -> mask=9 (0b1001) -> returnIndices=[0, 3]
    req = map_swb_action_to_arena_submit(
        game,
        CHOICE_OFFSET + 9,
        all_16,
        {"seq": 1, "phase": "mulligan", "yourSeat": 1},
        fallback_reason_out=fallbacks,
    )
    assert fallbacks == []
    assert req == {"expectedSeq": 1, "actionType": "mulligan", "returnIndices": [0, 3]}


def test_recover_replay_mulligan_bitmask(_loaded_bundle: None) -> None:
    reg = DeckRegistry.default()
    d = reg.ace_decks()["r_portal_af1950_s11"]
    game = swb_core.Game(list(d.cards), d.class_id, list(d.cards), d.class_id, 42)
    game.reset(42)

    frame_t = {
        "first": {},
        "second": {},
        "firstHand": [
            {"cardId": 10771310},
            {"cardId": 10772110},
            {"cardId": 10773110},
            {"cardId": 10774110},
        ],
    }
    # 0 枚全留 -> mask=0 -> CHOICE_OFFSET
    keep_aid = recover_replay_action(
        game,
        frame_t,
        frame_t,
        {"seat": 0, "actionType": "mulligan", "description": "先攻が全キープ"},
    )
    assert keep_aid == CHOICE_OFFSET

    # 换第 0 和第 3 张 -> mask = (1<<0) | (1<<3) = 9 -> CHOICE_OFFSET + 9
    frame_next = {
        "first": {},
        "second": {},
        "firstHand": [
            {"cardId": 11171110},
            {"cardId": 10772110},
            {"cardId": 10773110},
            {"cardId": 11174110},
        ],
    }
    swap_aid = recover_replay_action(
        game,
        frame_t,
        frame_next,
        {"seat": 0, "actionType": "mulligan", "description": "先攻がマリガンで 2 枚交換"},
    )
    assert swap_aid == CHOICE_OFFSET + 9


def test_live_katakana_crests_recognized_without_external_lookup(_loaded_bundle: None) -> None:
    bridge = ArenaStateBridge()
    reg = DeckRegistry.default()
    d = reg.ace_decks()["r_portal_af1950_s11"]

    state_resp = {
        "seq": 20,
        "phase": "playing",
        "yourSeat": 0,
        "turnCount": 9,
        "battle": {
            "first": {
                "className": "ネメシス",
                "hp": 18,
                "maxPp": 9,
                "pp": 9,
                "turnCount": 5,
                "hand": [{"cardId": 10771310, "cost": 1, "name": "ストリートラン"}],
                "board": [],
                "graveyard": [],
                "crests": [
                    {"name": "クレスト：ウィンターハート・オーキス＆ツヴァイ", "countdown": None},
                    {"name": "クレスト：ディメンションストレンジャー", "countdown": None},
                ],
                "deckCount": 25,
            },
            "second": {
                "className": "ビショップ",
                "hp": 16,
                "maxPp": 8,
                "pp": 0,
                "turnCount": 4,
                "handCount": 5,
                "board": [],
                "graveyard": [],
                "crests": [
                    {"name": "クレスト：不毛の証言", "countdown": 3},
                ],
                "deckCount": 26,
            },
        },
    }

    _, spec = bridge.game_state_to_game(
        state_resp,
        own_deck_cards=list(d.cards),
        own_class=d.class_id,
    )
    me_emblem_ids = [e["id"] for e in spec["me"]["emblems"]]
    opp_emblem_ids = [e["id"] for e in spec["opp"]["emblems"]]
    assert "winterfest_11174112" in me_emblem_ids, f"奥契丝永久纹章应被精准识别，实际: {me_emblem_ids}"
    assert "dimensional_wanderer" in me_emblem_ids, f"次元异客纹章应被精准识别，实际: {me_emblem_ids}"
    assert "fruitless_testimony" in opp_emblem_ids, f"不毛之证言纹章应被精准识别，实际: {opp_emblem_ids}"
    assert bridge.unknown_cards_seen == {}, f"已知日文纹章不应误报为未知卡: {bridge.unknown_cards_seen}"
