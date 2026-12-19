"""双端兼容卡组码编解码器（国服模式.职业.码 / BYD1 便携码 / 官方分享 QR / JSON·逗号列表）。"""

from __future__ import annotations

import base64
import json
import re
import urllib.parse
import zlib
from collections import Counter
from typing import Any

from svwb_ai.cards.master_sync import CardNormalizer

_ALPHABET_64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
_CHAR_TO_VAL = {ch: idx for idx, ch in enumerate(_ALPHABET_64)}

FORMAT_TO_INT = {"rotation": 1, "unlimited": 2, "no_ban": 3, "basic": 4}
INT_TO_FORMAT = {1: "rotation", 2: "unlimited", 3: "no_ban", 4: "basic"}

_HEAD_RE = re.compile(r"^\s*(\d+)\.(\d+)\.")
_HASH_EXTRACT_RE = re.compile(
    r"(\d+\.[1-7](?:\.[0-9A-Za-z\-_]{4,5}){1,45})"
)
_LANG_SEG = {"chs": "chs", "en": "en", "ja": "ja", "cht": "cht"}

_MAX_DECOMPRESSED_BYTES = 65536
_MAX_SINGLE_CARD_QTY = 40
_MAX_TOTAL_DECK_CARDS = 80


def _canonical_sort(cards: list[int], norm: CardNormalizer) -> list[int]:
    """按官方「费用 -> 本职业优先 -> 卡牌 ID」顺序排列卡组列表。"""
    def _key(cid: int) -> tuple[int, int, int]:
        info = norm.card_info(cid)
        if info is None:
            return (99, 99, cid)
        return (int(info.get("cost", 99)), 0 if int(info.get("class_id", 0)) != 0 else 1, cid)

    return sorted((int(x) for x in cards), key=_key)


def _encode_seg_64(card_id: int, force_width: int | None = None) -> str:
    """将卡牌 ID 编码为 4 字符（24-bit）或 5 字符（30-bit）64 进制段。"""
    cid = int(card_id)
    if cid < 0 or cid >= (1 << 30):
        raise ValueError(f"卡牌 ID 超出 30-bit 编码范围：{card_id}")
    if force_width is not None:
        width = force_width
        if cid >= (1 << (6 * width)):
            raise ValueError(f"卡牌 ID {card_id} 超出 {width} 位编码上限")
    else:
        width = 4 if cid < (1 << 24) else 5
    return "".join(
        _ALPHABET_64[(cid >> shift) & 63]
        for shift in range((width - 1) * 6, -1, -6)
    )


def _decode_seg_64(seg: str) -> int:
    """将 4 或 5 字符 64 进制段还原为整型卡牌 ID。"""
    if len(seg) not in (4, 5):
        raise ValueError(f"卡组码段长度非法：{seg!r}")
    val = 0
    for ch in seg:
        digit = _CHAR_TO_VAL.get(ch)
        if digit is None:
            raise ValueError(f"卡组码段包含非法字符：{seg!r}")
        val = (val << 6) | digit
    return val


def encode_byd1_deckcode(
    class_id: int,
    cards: list[int],
    battle_format: str = "unlimited",
) -> str:
    """将职业与卡牌列表编码为紧凑自包含的 `BYD1-...` 便携卡组码。"""
    cls_id = int(class_id)
    if not (1 <= cls_id <= 7):
        raise ValueError(f"无效职业编号：{class_id}（需为 1..7）")
    norm = CardNormalizer.default()
    base_cards = [norm.to_base_id(int(c), fallback_class_id=cls_id)[0] for c in cards]
    counts = Counter(base_cards)
    ordered = sorted(counts.items(), key=lambda kv: kv[0])
    payload = {
        "v": 1,
        "c": cls_id,
        "f": FORMAT_TO_INT.get(battle_format, 2),
        "d": [[bid, qty] for bid, qty in ordered],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    comp = zlib.compress(raw, level=9)
    b64 = base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")
    return f"BYD1-{b64}"


def encode_cn_deckcode(
    class_id: int,
    cards: list[int],
    mode: int = 2,
) -> str:
    """编码为国服客户端粘贴格式 `<模式>.<职业>.<段1>.<段2>...`（默认 mode=2 无限制）。"""
    cls_id = int(class_id)
    if not (1 <= cls_id <= 7):
        raise ValueError(f"无效职业编号：{class_id}（需为 1..7）")
    segs = [_encode_seg_64(int(c)) for c in cards]
    return f"{int(mode)}.{cls_id}." + ".".join(segs) if segs else f"{int(mode)}.{cls_id}"


def encode_qr_url(
    class_id: int,
    cards: list[int],
    battle_format: str = "unlimited",
    lang: str = "chs",
) -> str:
    """编码为官方卡组分享链接 `https://shadowverse-wb.com/.../deck/detail/?hash=...`。"""
    cls_id = int(class_id)
    if not (1 <= cls_id <= 7):
        raise ValueError(f"无效职业编号：{class_id}（需为 1..7）")
    norm = CardNormalizer.default()
    base_cards = [norm.to_base_id(int(c), fallback_class_id=cls_id)[0] for c in cards]
    fmt_id = FORMAT_TO_INT.get(battle_format, 2)
    segs = [_encode_seg_64(bid, force_width=4) for bid in base_cards]
    h = f"{fmt_id}.{cls_id}." + ".".join(segs) if segs else f"{fmt_id}.{cls_id}"
    lang_seg = _LANG_SEG.get(lang, "chs")
    return f"https://shadowverse-wb.com/{lang_seg}/deck/detail/?hash={h}"


def _decode_byd1(cleaned: str, norm: CardNormalizer) -> tuple[int, list[int]]:
    b64 = cleaned[5:].strip()
    if not b64:
        raise ValueError("BYD1 卡组码内容为空")
    pad = "=" * ((4 - len(b64) % 4) % 4)
    try:
        comp = base64.urlsafe_b64decode((b64 + pad).encode("ascii"))
        decomp = zlib.decompressobj()
        raw_bytes = decomp.decompress(comp, _MAX_DECOMPRESSED_BYTES)
        if not decomp.eof or decomp.unconsumed_tail != b"":
            raise ValueError("BYD1 解压体积超出 64KB 安全上限")
        obj = json.loads(raw_bytes.decode("utf-8"))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法解析 BYD1 卡组码：{exc}") from exc

    if not isinstance(obj, dict) or obj.get("v") != 1:
        raise ValueError("不支持的 BYD1 卡组码版本")
    cls_id = int(obj.get("c", 0))
    if not (1 <= cls_id <= 7):
        raise ValueError(f"BYD1 卡组码包含无效职业编号：{cls_id}")

    cards: list[int] = []
    for item in obj.get("d") or []:
        if not (isinstance(item, list) and len(item) == 2):
            raise ValueError("BYD1 卡组码卡牌项结构损坏")
        raw_id, qty = int(item[0]), int(item[1])
        if not (1 <= qty <= _MAX_SINGLE_CARD_QTY):
            raise ValueError(f"BYD1 卡组码卡牌数量异常：{qty}")
        if len(cards) + qty > _MAX_TOTAL_DECK_CARDS:
            raise ValueError(f"BYD1 卡组码总张数超出上限（>{_MAX_TOTAL_DECK_CARDS}）")
        base_id, _ = norm.to_base_id(raw_id, fallback_class_id=cls_id)
        cards.extend([base_id] * qty)

    if not cards:
        raise ValueError("BYD1 卡组码不包含任何卡牌")
    return cls_id, _canonical_sort(cards, norm)


def _extract_dotted_hash(text: str) -> str | None:
    """从官方分享 URL、#...# 多行文本或裸串中提取 `<模式>.<职业>.<段...>`。"""
    if "hash=" in text:
        try:
            parsed = urllib.parse.urlsplit(text)
            for qpart in (parsed.query, parsed.fragment):
                if not qpart:
                    continue
                qs = urllib.parse.parse_qs(qpart)
                for val in qs.get("hash") or ():
                    m = _HASH_EXTRACT_RE.search(val.strip())
                    if m:
                        return m.group(1)
        except Exception:
            pass

    for line in text.splitlines():
        s = line.strip()
        if _HEAD_RE.match(s):
            m_line = _HASH_EXTRACT_RE.search(s)
            return m_line.group(1) if m_line else s

    m = _HASH_EXTRACT_RE.search(text)
    if m:
        return m.group(1)
    return None


def _decode_dotted_hash(hash_str: str, norm: CardNormalizer) -> tuple[int, list[int]]:
    m = _HEAD_RE.match(hash_str)
    if not m:
        raise ValueError("卡组码缺少「模式.职业.」头部")
    cls_id = int(m.group(2))
    if not (1 <= cls_id <= 7):
        raise ValueError(f"卡组码包含无效职业编号：{cls_id}")

    raw_segs = [s for s in hash_str[m.end():].split(".") if s]
    cards: list[int] = []
    for idx, seg in enumerate(raw_segs):
        # 国服复制偶尔截断末尾半段，若仅末尾长度 < 4 则宽容忽略；中间出现非法段则报错
        if len(seg) < 4 and idx == len(raw_segs) - 1:
            continue
        raw_id = _decode_seg_64(seg)
        base_id, _ = norm.to_base_id(raw_id, fallback_class_id=cls_id)
        cards.append(base_id)

    if not cards:
        raise ValueError("卡组码未包含有效卡牌段")
    return cls_id, _canonical_sort(cards, norm)


def _infer_class_id(cards: list[int], norm: CardNormalizer, fallback_class_id: int | None) -> int:
    if fallback_class_id is not None and 1 <= int(fallback_class_id) <= 7:
        return int(fallback_class_id)
    cls_counts: Counter[int] = Counter()
    for cid in cards:
        info = norm.card_info(cid)
        if info is not None:
            c = int(info.get("class_id", 0))
            if 1 <= c <= 7:
                cls_counts[c] += 1
    if cls_counts:
        return cls_counts.most_common(1)[0][0]
    return 0


def _decode_json_or_list(
    cleaned: str,
    norm: CardNormalizer,
    fallback_class_id: int | None,
) -> tuple[int, list[int]]:
    explicit_cls: int | None = fallback_class_id
    raw_ids: list[int] = []

    if cleaned.startswith("[") or cleaned.startswith("{"):
        try:
            obj: Any = json.loads(cleaned)
        except Exception as exc:
            raise ValueError(f"JSON 卡组列表解析失败：{exc}") from exc

        if isinstance(obj, list):
            raw_ids = [int(x) for x in obj]
        elif isinstance(obj, dict):
            for key in ("class_id", "c", "craft_id"):
                if key in obj and obj[key] is not None:
                    explicit_cls = int(obj[key])
                    break
            if isinstance(obj.get("cards"), list):
                raw_ids = [int(x) for x in obj["cards"]]
            elif isinstance(obj.get("card_ids"), list):
                raw_ids = [int(x) for x in obj["card_ids"]]
            elif isinstance(obj.get("d"), list):
                for item in obj["d"]:
                    if not (isinstance(item, list) and len(item) == 2):
                        raise ValueError("JSON 卡组 d 项结构损坏")
                    cid_item, qty = int(item[0]), int(item[1])
                    if not (1 <= qty <= _MAX_SINGLE_CARD_QTY):
                        raise ValueError(f"JSON 卡组卡牌数量异常：{qty}")
                    if len(raw_ids) + qty > _MAX_TOTAL_DECK_CARDS:
                        raise ValueError(f"JSON 卡组总张数超出上限（>{_MAX_TOTAL_DECK_CARDS}）")
                    raw_ids.extend([cid_item] * qty)
            else:
                raise ValueError("JSON 卡组对象缺少 cards / card_ids / d 字段")
        else:
            raise ValueError("不支持的 JSON 卡组结构")
    else:
        tokens = [tok for tok in re.split(r"[\s,;，；]+", cleaned) if tok]
        if not tokens or not all(re.fullmatch(r"\d{6,9}", tok) for tok in tokens):
            raise ValueError("无法识别的卡组码格式（支持 BYD1-、国服模式.职业.码、官方分享链接、JSON 或逗号列表）")
        raw_ids = [int(tok) for tok in tokens]

    if not raw_ids:
        raise ValueError("卡组列表为空")
    if len(raw_ids) > _MAX_TOTAL_DECK_CARDS:
        raise ValueError(f"卡组总张数超出上限（>{_MAX_TOTAL_DECK_CARDS}）")

    fb_cls = explicit_cls if (explicit_cls is not None and 0 <= explicit_cls <= 7) else 0
    normalized = [norm.to_base_id(rid, fallback_class_id=fb_cls)[0] for rid in raw_ids]
    final_cls = _infer_class_id(normalized, norm, explicit_cls)
    return final_cls, _canonical_sort(normalized, norm)


def decode_any_deckcode(
    code: str,
    normalizer: CardNormalizer | None = None,
    fallback_class_id: int | None = None,
) -> tuple[int, list[int]]:
    """统一解码国服卡组码、BYD1 便携码、官方分享 URL/QR 以及 JSON/逗号列表。

    返回 `(class_id, normalized_card_ids)`。
    """
    cleaned = (code or "").strip()
    if not cleaned:
        raise ValueError("卡组代码不能为空")

    norm = normalizer or CardNormalizer.default()

    if cleaned.upper().startswith("BYD1-"):
        return _decode_byd1(cleaned, norm)

    dotted = _extract_dotted_hash(cleaned)
    if dotted is not None:
        return _decode_dotted_hash(dotted, norm)

    return _decode_json_or_list(cleaned, norm, fallback_class_id)
