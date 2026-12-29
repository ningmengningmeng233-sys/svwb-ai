import json
from pathlib import Path

import numpy as np
import pytest

from svwb_ai import swb_core

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = str(REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json")


@pytest.fixture(scope="module", autouse=True)
def _init_bundle():
    cards, rules, _ = swb_core.load_bundle(BUNDLE)
    assert cards == 1064
    assert rules == 1382


def test_obs_offset_constants_match_obs_rs():
    assert swb_core.OBS_SIZE == 896
    assert swb_core.OBS_V3_SIZE == 1024
    assert swb_core.ORACLE_OBS_SIZE == 256
    assert swb_core.OBS_OFF_PHASE == 1
    assert swb_core.OBS_OFF_COOPERATION == 19
    assert swb_core.OBS_OFF_EARTH_SIGILS == 25
    assert swb_core.OBS_OFF_EVOLVED_MATCH == 820


def test_live_build_preserves_earth_sigil_cooperation_reanimate_and_mulligan():
    spec = {
        "turn": 5,
        "first": 0,
        "phase": "main",
        "me": {
            "class_id": 3,
            "hp": 18,
            "pp": 5,
            "max_pp": 5,
            "evo": 2,
            "super_evo": 2,
            "turns_started": 3,
            "followers_evolved_this_match": 1,
            "entered": [10021110, 10122110, 10121140],
            "destroyed_followers": [10123120],
            "destroyed_amulets": [90031210],
            "faiths": [{"id": 10634120, "value": 4}],
            "hand": [10122310],
            "deck": [10021110] * 20,
            "deck_list": [10021110] * 40,
            "board": [
                {
                    "kind": "amulet",
                    "card": 90031210,
                    "earth_sigil_count": 3,
                    "clue_count": 2,
                }
            ],
        },
        "opp": {
            "class_id": 2,
            "hp": 20,
            "pp": 0,
            "max_pp": 4,
            "turns_started": 2,
            "hand_hidden": 4,
            "deck_count": 30,
        },
    }
    g = swb_core.live_build(json.dumps(spec))
    obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8)
    assert int(obs[swb_core.OBS_OFF_PHASE]) == 1  # Phase::Main
    assert int(obs[swb_core.OBS_OFF_COOPERATION]) == 3  # me.cooperation == len(entered) == 3
    assert int(obs[swb_core.OBS_OFF_EARTH_SIGILS]) == 3  # me.earth_sigils() == 3
    assert int(obs[swb_core.OBS_OFF_EVOLVED_MATCH]) == 1  # V2G_EVOLVED_MATCH own == 1
    assert int(obs[290]) == 1  # me.faiths.len() == 1
    assert int(obs[292]) == 4  # sum(me.faiths.value) == 4
    assert int(obs[104 + 2]) == 2  # own board slot 0 amulet clue_count == 2
    assert int(obs[104 + 11]) == 3  # own board slot 0 amulet earth_sigil_count == 3

    # Verify live_view round-trips the upgraded LiveSpec fields
    viewed = json.loads(swb_core.live_view(g, 0))
    assert viewed.get("phase", "main") == "main"
    assert viewed["me"]["followers_evolved_this_match"] == 1
    assert any(d["card"] == 10123120 for d in viewed["me"].get("destroyed", []))
    assert any(d["card"] == 90031210 for d in viewed["me"].get("destroyed", []))
    assert len(viewed["me"]["faiths"]) == 1 and viewed["me"]["faiths"][0]["value"] == 4
    assert viewed["me"]["board"][0]["stack"] == 3
    assert viewed["me"]["board"][0]["clue_count"] == 2

    # Mulligan phase live_build + Teacher mulligan search
    mull_spec = dict(spec, turn=0, phase="mulligan")
    mull_spec["me"] = dict(
        spec["me"],
        hand=[10021110, 10122110, 10124110, 10123140],
        turns_started=0,
        board=[],
        faiths=[],
    )
    gm = swb_core.live_build(json.dumps(mull_spec))
    assert int(np.frombuffer(gm.observation_v3(0), dtype=np.uint8)[swb_core.OBS_OFF_PHASE]) == 0
    assert len(gm.legal_actions()) == 16
    assert json.loads(swb_core.live_view(gm, 0))["phase"] == "mulligan"

    t = swb_core.Teacher(worlds=2, beam=6, reply=False, mulligan_keep_cost=-1, threads=2, seed=11)
    an = t.analyze(gm)
    assert an["trivial"] is False
    assert len(an["q"]) == 16
    assert an["action"] in gm.legal_actions()


def test_arch_posterior_and_generate_v3_with_mulligan():
    from svwb_ai.decks.registry import DeckRegistry

    reg = DeckRegistry.default()
    sword = reg.ace_decks()["sword_midrange"]
    portal = next(m for m in reg.meta_archetypes() if m.class_id == 7)
    deck_a = list(sword.cards)
    deck_b = list(portal.cards)
    post = swb_core.PyArchPosterior(
        [([10021110] * 40, 0.0, [], []), ([10122110] * 40, 0.0, [], [])],
        0.05,
    )
    probs = post.posterior({10021110: 2})
    assert probs[0] > 0.95 and abs(sum(probs) - 1.0) < 1e-6
    rem = post.expected_remaining({10021110: 2})
    assert rem[10021110] > 35.0
    assert rem[10122110] < 1.0

    t = swb_core.Teacher(worlds=2, beam=6, reply=False, mulligan_keep_cost=-1, threads=2, seed=7)
    batch = t.generate_v3([(deck_a, sword.class_id, deck_b, portal.class_id)], [], threads=2, seed=7)
    n = batch["n"]
    assert n > 0
    assert batch["obs_v3"].dtype == np.uint8 and batch["obs_v3"].shape == (n, 1024)
    assert batch["oracle"].dtype == np.uint8 and batch["oracle"].shape == (n, 256)
    assert batch["mask"].dtype == np.uint8 and batch["mask"].shape == (n, 112)
    assert batch["q"].dtype == np.float32 and batch["q"].shape == (n, 112)
    assert batch["action"].dtype == np.uint8 and batch["action"].shape == (n,)
    assert batch["outcome"].dtype == np.int8 and batch["outcome"].shape == (n,)
    assert batch["value"].dtype == np.float32 and batch["value"].shape == (n,)
    assert (batch["obs_v3"][:, swb_core.OBS_OFF_PHASE] == 0).any()  # Mulligan samples present
    assert (batch["obs_v3"][:, swb_core.OBS_OFF_PHASE] == 1).any()  # Main phase samples present


def test_net_server_default_1024_and_896_compat():
    cap = 64
    obs_1024 = np.zeros(cap * 1024, dtype=np.uint8)
    val = np.zeros(cap, dtype=np.float32)
    logits = np.zeros(cap * 112, dtype=np.float32)
    seen_calls = []

    def eval_fn_1024(n: int):
        seen_calls.append(n)
        rows = obs_1024[: n * 1024].reshape(n, 1024)
        # Use own hp minus opp hp as a trivial deterministic signal
        val[:n] = np.clip((rows[:, 4].astype(np.float32) - rows[:, 5].astype(np.float32)) / 40.0, -0.5, 0.5)
        logits[: n * 112] = 0.0

    srv_default = swb_core.NetServer(eval_fn_1024, obs_1024, val, logits, min_rows=8, max_wait_us=1000)
    assert srv_default.obs_size == 1024

    from svwb_ai.decks.registry import DeckRegistry

    reg = DeckRegistry.default()
    sword = reg.ace_decks()["sword_midrange"]
    portal = next(m for m in reg.meta_archetypes() if m.class_id == 7)
    g = swb_core.Game(list(sword.cards), sword.class_id, list(portal.cards), portal.class_id, 42)
    g.reset(42)
    t = swb_core.Teacher(worlds=2, beam=6, reply=False, mulligan_keep_cost=-1, threads=1, seed=42)
    t.set_net(srv_default, alpha=1.0)
    an = t.analyze(g)
    assert an["trivial"] is False
    assert len(an["q"]) == 16
    assert srv_default.stats()["rows"] > 0 and len(seen_calls) > 0

    # Also verify 896 backward-compat mode
    obs_896 = np.zeros(cap * 896, dtype=np.uint8)

    def eval_fn_896(n: int):
        val[:n] = 0.0
        logits[: n * 112] = 0.0

    srv_896 = swb_core.NetServer(eval_fn_896, obs_896, val, logits, min_rows=8, max_wait_us=1000, obs_size=896)
    assert srv_896.obs_size == 896
    t.set_net(srv_896, alpha=1.0)
    an896 = t.analyze(g)
    assert len(an896["q"]) == 16
    assert srv_896.stats()["rows"] > 0

    # Verify PyEval (set_evaluator) supports both 1024 (v3) and 896 (v2)
    py_calls_1024 = []

    def py_eval_1024(n: int):
        py_calls_1024.append(n)
        rows = obs_1024[: n * 1024].reshape(n, 1024)
        val[:n] = np.clip((rows[:, 4].astype(np.float32) - rows[:, 5].astype(np.float32)) / 40.0, -0.5, 0.5)

    t.set_evaluator(py_eval_1024, obs_1024, val, alpha=1.0, obs_size=1024)
    assert len(t.analyze(g)["q"]) == 16 and len(py_calls_1024) > 0

    py_calls_896 = []

    def py_eval_896(n: int):
        py_calls_896.append(n)
        val[:n] = 0.0

    t.set_evaluator(py_eval_896, obs_896, val, alpha=1.0, obs_size=896)
    assert len(t.analyze(g)["q"]) == 16 and len(py_calls_896) > 0

    # Verify BatchEnv basic smoke
    benv = swb_core.BatchEnv([(list(sword.cards), sword.class_id, list(portal.cards), portal.class_id)], [7], threads=1)
    assert len(benv) == 1 and benv.obs_v3_size == 1024 and benv.oracle_obs_size == 256

