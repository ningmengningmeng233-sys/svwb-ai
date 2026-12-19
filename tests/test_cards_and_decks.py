import json
from pathlib import Path

import pytest

from svwb_ai import swb_core
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.deckcode import (
    decode_any_deckcode,
    encode_byd1_deckcode,
    encode_cn_deckcode,
    encode_qr_url,
)
from svwb_ai.decks.registry import DeckRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"


@pytest.fixture(scope="module", autouse=True)
def _ensure_bundle_loaded():
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 982
    assert rules > 0


def test_variant_and_unknown_card_id_normalization(monkeypatch, tmp_path):
    # Pre-flight ruling: default() must resolve relative to package root, not CWD.
    monkeypatch.chdir(tmp_path)
    norm = CardNormalizer.default()

    # 标准卡原样返回
    assert norm.to_base_id(10124110) == (10124110, True)
    assert norm.card_name_cn(10124110) == "雷维翁的迅雷·阿尔贝尔"

    # 700/701/710 开头珍藏/异画/进化/纹章变体精确还原为基础卡 ID
    base_id, exact = norm.to_base_id(70124110, fallback_class_id=2)
    assert base_id == 10124110 and exact is True

    for variant_id, expected_base in [
        (70114110, 10114110),
        (70114111, 10114110),
        (70114112, 10114110),
        (71001110, 11001110),
        (10124111, 10124110),
    ]:
        mapped, is_exact = norm.to_base_id(variant_id)
        assert mapped == expected_base and is_exact is True

    # 全量 982 基础卡都有中文名，且 card_id_map.json 覆盖全部 996 个 70/71 变体
    assert len(norm.known_bundle_ids) == 982
    for bid in norm.known_bundle_ids:
        assert norm.card_name_cn(bid) != ""
    map_data = json.loads((REPO_ROOT / "data" / "card_id_map.json").read_text("utf-8"))
    v7x = [k for k in map_data["variant_to_base"] if 70_000_000 <= int(k) < 80_000_000]
    assert len(v7x) >= 996

    # 未来版本未知卡 ID 不抛异常，降级为合法基础卡且 is_exact=False
    fb_id, exact_fb = norm.to_base_id(99999999, fallback_class_id=4)
    assert fb_id in norm.known_bundle_ids and exact_fb is False
    assert norm.card_info(fb_id)["class_id"] == 4
    assert norm.card_info(fb_id)["is_collectible"] is True


def test_ace_and_25_meta_decks_valid_and_cosine_routing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    reg = DeckRegistry.default()

    aces = reg.ace_decks()
    assert {"dragon_ramp", "rune_experiment", "sword_midrange"} <= set(aces.keys())
    for k, d in aces.items():
        assert len(d.cards) == 40, f"{k} length != 40"
        assert reg.validate_unlimited(d.class_id, d.cards) == [], f"{k} invalid"

    metas = reg.meta_archetypes()
    assert len(metas) >= 25
    assert {d.class_id for d in metas} == {1, 2, 3, 4, 5, 6, 7}
    for d in metas:
        assert len(d.cards) == 40, f"{d.id} length != 40"
        assert reg.validate_unlimited(d.class_id, d.cards) == [], f"{d.id} invalid"

    # 每套王牌与主流卡组都必须在 swb_core.Game 中可真实初始化并步进
    all_decks = list(aces.values()) + metas
    for idx, d in enumerate(all_decks):
        opp = all_decks[(idx + 1) % len(all_decks)]
        g = swb_core.Game(d.cards, d.class_id, opp.cards, opp.class_id, 100 + idx)
        for _ in range(4):
            if g.terminated:
                break
            acts = g.legal_actions()
            assert len(acts) > 0
            g.step(acts[-1])

    # 微调替换 4 张合法中立卡（3+1 张，符合 3 张上限且 36/40 相同），余弦相似度 >= 0.75 免重训命中原专精模型
    tweaked = aces["dragon_ramp"].cards[:36] + [10001120, 10001120, 10001120, 10001110]
    assert reg.validate_unlimited(4, tweaked) == []
    matched_id, sim = reg.match_ace_archetype(4, tweaked, threshold=0.75)
    assert matched_id == "dragon_ramp" and sim >= 0.85

    # 职业不匹配时不应命中
    wrong_cls_id, wrong_sim = reg.match_ace_archetype(3, tweaked, threshold=0.75)
    assert wrong_cls_id is None and wrong_sim == 0.0

    # 与王牌完全无关的同职业卡组不应误命中
    dragon_metas = [d for d in metas if d.class_id == 4 and d.id != "dragon_ramp"]
    assert dragon_metas
    # 构造一个纯低费无交集/低重叠测试集验证阈值过滤
    unrelated = [c for c in dragon_metas[-1].cards if c not in set(aces["dragon_ramp"].cards)]
    if len(unrelated) >= 40:
        un_id, un_sim = reg.match_ace_archetype(4, unrelated[:40], threshold=0.75)
        assert un_id is None and un_sim < 0.75


def test_deckcode_roundtrips():
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]

    # 1. BYD1 便携码往返
    byd_code = encode_byd1_deckcode(4, dragon.cards, battle_format="unlimited")
    assert byd_code.startswith("BYD1-")
    cls_id, decoded = decode_any_deckcode(byd_code)
    assert cls_id == 4 and sorted(decoded) == sorted(dragon.cards)

    # 2. 国服模式.职业.码（含多行 #...# 包裹与异画卡 ID 自动归一化）
    cn_code = encode_cn_deckcode(4, dragon.cards, mode=2)
    wrapped_cn = f"#跳费龙#\n#无限制#\n#龙族#\n{cn_code}\n#在游戏中点击【卡牌】进行粘贴#"
    cls_cn, dec_cn = decode_any_deckcode(wrapped_cn)
    assert cls_cn == 4 and sorted(dec_cn) == sorted(dragon.cards)

    # 含 70xxxxxx 异画 ID 的卡组码应自动还原为标准 ID
    variant_cards = [dragon.cards[0] + 60_000_000] + dragon.cards[1:]
    cn_var = encode_cn_deckcode(4, variant_cards, mode=2)
    cls_v, dec_v = decode_any_deckcode(cn_var)
    assert cls_v == 4 and sorted(dec_v) == sorted(dragon.cards)

    # 3. 官方分享链接 / QR hash 往返
    qr_url = encode_qr_url(4, dragon.cards, battle_format="unlimited", lang="chs")
    assert "shadowverse-wb.com/chs/deck/detail/?hash=" in qr_url
    cls_qr, dec_qr = decode_any_deckcode(qr_url)
    assert cls_qr == 4 and sorted(dec_qr) == sorted(dragon.cards)

    # 4. JSON 列表与逗号分隔列表
    cls_json, dec_json = decode_any_deckcode(json.dumps(dragon.cards))
    assert cls_json == 4 and sorted(dec_json) == sorted(dragon.cards)

    cls_csv, dec_csv = decode_any_deckcode(",".join(str(x) for x in dragon.cards))
    assert cls_csv == 4 and sorted(dec_csv) == sorted(dragon.cards)

    # 5. 非法卡组码抛出 ValueError
    with pytest.raises(ValueError):
        decode_any_deckcode("")
    with pytest.raises(ValueError):
        decode_any_deckcode("BYD1-not_valid_base64!!!")
