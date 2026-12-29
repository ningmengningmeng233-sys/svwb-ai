import base64
import json
import zlib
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
    assert cards == 1064
    assert rules == 1382


def test_variant_and_unknown_card_id_normalization(monkeypatch, tmp_path):
    # Pre-flight ruling: 清空 lru_cache 后切换工作目录，真实验证 default() 不依赖 CWD
    CardNormalizer.default.cache_clear()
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

    # 全量 1064 基础卡都有真实中文名，且 card_id_map.json 覆盖全部 70/71 变体
    assert len(norm.known_bundle_ids) == 1064
    for bid in norm.known_bundle_ids:
        cn_name = norm.card_name_cn(bid)
        assert cn_name != "" and not cn_name.startswith("未知卡牌")
    map_data = json.loads((REPO_ROOT / "data" / "card_id_map.json").read_text("utf-8"))
    v7x = [k for k in map_data["variant_to_base"] if 70_000_000 <= int(k) < 80_000_000]
    assert len(v7x) >= 996

    # 未来版本未知卡 ID 不抛异常，降级为合法基础卡且 is_exact=False
    fb_id, exact_fb = norm.to_base_id(99999999, fallback_class_id=4)
    assert fb_id in norm.known_bundle_ids and exact_fb is False
    assert norm.card_info(fb_id)["class_id"] == 4
    assert norm.card_info(fb_id)["is_collectible"] is True


def test_ace_and_25_meta_decks_valid_and_cosine_routing(monkeypatch, tmp_path):
    CardNormalizer.default.cache_clear()
    DeckRegistry.default.cache_clear()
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

    # 同职业不同体系（如海洋节奏龙 vs 跳费龙）余弦相似度应低于 0.75，不会误路由
    dragon_marine = next(d for d in metas if d.id == "dragon_marine_tempo")
    un_id, un_sim = reg.match_ace_archetype(4, dragon_marine.cards, threshold=0.75)
    assert un_id is None and un_sim < 0.75

    # 验证 posterior_candidates 可直接喂入 swb_core.PyArchPosterior 并产出合法后验分布
    post = swb_core.PyArchPosterior(reg.posterior_candidates(4))
    probs = post.posterior({10042310: 2})
    assert len(probs) == len(reg.posterior_candidates(4))
    assert abs(sum(probs) - 1.0) < 1e-6


def test_validate_unlimited_rejects_all_illegal_cases():
    reg = DeckRegistry.default()
    base = list(reg.ace_decks()["dragon_ramp"].cards)

    # 1. 职业号越界
    assert any("主职业" in e for e in reg.validate_unlimited(0, base))
    assert any("主职业" in e for e in reg.validate_unlimited(8, base))
    # 2. 张数 != 40
    assert any("40 张" in e for e in reg.validate_unlimited(4, base[:39]))
    assert any("40 张" in e for e in reg.validate_unlimited(4, base + [10001120]))
    # 3. 未知卡牌 ID
    assert any("未知卡牌" in e for e in reg.validate_unlimited(4, base[:39] + [99999999]))
    # 4. 衍生/不可收藏卡（90021110 骑士）
    assert any("衍生卡" in e for e in reg.validate_unlimited(4, base[:39] + [90021110]))
    # 5. 跨职业卡牌（皇家 10021110 编入龙族 4）
    assert any("不可编入" in e for e in reg.validate_unlimited(4, base[:39] + [10021110]))
    # 6. 同名超过 3 张上限
    assert any("超过同名 3 张上限" in e for e in reg.validate_unlimited(4, base[:36] + [10001120] * 4))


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

    # 5. 非法卡组码与边界安全限制（解压炸弹 / qty<=0 / qty 溢出 / 总张数 > 80）抛出 ValueError
    with pytest.raises(ValueError):
        decode_any_deckcode("")
    with pytest.raises(ValueError):
        decode_any_deckcode("BYD1-not_valid_base64!!!")

    # BYD1 qty=0 与超大 qty
    for bad_qty in (0, -3, 99):
        bad_payload = json.dumps({"v": 1, "c": 4, "f": 2, "d": [[10042310, bad_qty]]}).encode("utf-8")
        bad_byd1 = "BYD1-" + base64.urlsafe_b64encode(zlib.compress(bad_payload)).decode("ascii").rstrip("=")
        with pytest.raises(ValueError):
            decode_any_deckcode(bad_byd1)

    # BYD1 压缩炸弹（解压后超过 64KB）
    bomb_payload = b'{"v":1,"c":4,"f":2,"d":' + b"[" + b",".join([b"[10042310,1]"] * 6000) + b"]}"
    bomb_byd1 = "BYD1-" + base64.urlsafe_b64encode(zlib.compress(bomb_payload)).decode("ascii").rstrip("=")
    with pytest.raises(ValueError):
        decode_any_deckcode(bomb_byd1)

    # JSON d 项 qty<=0 与累计张数 > 80
    with pytest.raises(ValueError):
        decode_any_deckcode(json.dumps({"c": 4, "d": [[10042310, 0]]}))
    with pytest.raises(ValueError):
        decode_any_deckcode(json.dumps({"c": 4, "d": [[10042310, 40], [10041310, 40], [10001120, 1]]}))
    with pytest.raises(ValueError):
        decode_any_deckcode(json.dumps([10042310] * 81))
