"""Svlabo + Beyond Dexel 天梯高段位（CR >= 1850）Meta 与 Tier 日更同步源。

特性：
- 仅请求明确白名单 HTTPS 公开站点（或单测注入的 fetcher），严禁访问本机/内网地址；
- 严格过滤 CR >= min_cr（默认 1850），自动归一日/英流派名至简体中文规范名称；
- 自动解码 BYD1 / 国服卡组码并校验 40 张合法构筑；
- 原子落盘缓存（`atomic_write_json`），网络失败或解析为空时完整保留上次成功缓存，绝不破坏本地已有 Meta。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import datetime as dt
import hashlib
import html
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.deckcode import decode_any_deckcode
from svwb_ai.decks.registry import CLASS_NAMES_CN, DeckSpec
from svwb_ai.utils.atomic_io import atomic_write_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_META_CACHE_PATH = _REPO_ROOT / "data" / "decks" / "svlabo_meta_cache.json"

DEFAULT_SVLABO_TIER_URL = "https://svlabo.com/tier"
DEFAULT_DEXEL_HIGH_CR_URL = "https://beyond-dexel.com/api/decks?min_cr=1850"

ALLOWED_META_HOSTS: frozenset[str] = frozenset(
    {
        "svlabo.com",
        "www.svlabo.com",
        "beyond-dexel.com",
        "www.beyond-dexel.com",
        "dexel.jp",
        "www.dexel.jp",
        "shadowverse-wb.com",
        "www.shadowverse-wb.com",
    }
)

_JP_CLASS_TO_ID: dict[str, int] = {
    "エルフ": 1,
    "forest": 1,
    "forestcraft": 1,
    "精灵": 1,
    "ロイヤル": 2,
    "sword": 2,
    "swordcraft": 2,
    "皇家": 2,
    "皇家护卫": 2,
    "ウィッチ": 3,
    "rune": 3,
    "runecraft": 3,
    "巫师": 3,
    "ドラゴン": 4,
    "dragon": 4,
    "dragoncraft": 4,
    "龙族": 4,
    "ナイトメア": 5,
    "abysscraft": 5,
    "abyss": 5,
    "nightmare": 5,
    "梦魇": 5,
    "ビショップ": 6,
    "haven": 6,
    "havencraft": 6,
    "主教": 6,
    "ネメシス": 7,
    "portal": 7,
    "portalcraft": 7,
    "超越者": 7,
}

_JP_ARCHETYPE_TO_CN: dict[str, str] = {
    "スペルウィッチ": "增幅巫师",
    "土ウィッチ": "土片巫师",
    "秘術ウィッチ": "秘术土片巫师",
    "キマイラウィッチ": "奇美拉增幅巫",
    "AFネメシス": "造物超越者",
    "アーティファクトネメシス": "造物超越者",
    "人形ネメシス": "人偶超越者",
    "オーキスネメシス": "奥琪丝人偶鱼",
    "破壊ネメシス": "破坏超越者",
    "ケルベロスナイトメア": "地狱犬梦魇",
    "ミッドレンジナイトメア": "中速梦魇",
    "アグロナイトメア": "快攻梦魇",
    "進化ナイトメア": "进化梦魇",
    "リノセウスエルフ": "破魔虫精灵",
    "フェアリーエルフ": "妖精精灵",
    "コンボエルフ": "连击精灵",
    "ミッドレンジロイヤル": "中速皇家",
    "連携ロイヤル": "连携皇家",
    "財宝ロイヤル": "财宝皇家",
    "ランプドラゴン": "跳费龙族",
    "疾走ドラゴン": "疾驰龙族",
    "フェイスドラゴン": "抢血龙族",
    "守護ビショップ": "守护主教",
    "アミュレットビショップ": "护符主教",
    "コントロールビショップ": "控制主教",
    "クレストビショップ": "纹章主教",
    "spellboost rune": "增幅巫师",
    "earth rite rune": "土片巫师",
    "artifact portal": "造物超越者",
    "puppet portal": "人偶超越者",
    "midrange abyss": "中速梦魇",
    "cerberus abyss": "地狱犬梦魇",
    "midrange sword": "中速皇家",
    "ramp dragon": "跳费龙族",
    "ward haven": "守护主教",
    "combo forest": "连击精灵",
}

_NEXT_DATA_RE = re.compile(
    r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_JSON_LD_RE = re.compile(
    r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_DECK_ROW_HTML_RE = re.compile(
    r'data-archetype="(?P<name>[^"]+)"[^>]*data-tier="(?P<tier>[^"]*)"'
    r'(?:[^>]*data-class="(?P<cls>[^"]*)")?'
    r'(?:[^>]*data-cr="(?P<cr>\d+)")?'
    r'(?:[^>]*data-share="(?P<share>[0-9.]+)")?'
    r'(?:[^>]*data-winrate="(?P<wr>[0-9.]+)")?'
    r'(?:[^>]*data-deckcode="(?P<code>[^"]*)")?',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MetaArchetypeRecord:
    """单条高段位天梯 Meta 流派/构筑记录（已归一中文名与合法卡表）。"""

    id: str
    name_cn: str
    raw_name: str
    class_id: int
    tier: str
    cr: int
    share_rate: float
    win_rate: float | None
    source: str
    deck_code: str = ""
    cards: list[int] = field(default_factory=list)
    key_cards: list[int] = field(default_factory=list)
    updated_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now_iso() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def validate_meta_source_url(url: str) -> str:
    """校验 Meta 抓取源 URL 仅指向白名单 HTTPS 公开域名，严防内网 SSRF。"""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("Meta 数据源 URL 不能为空")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme != "https":
        raise ValueError(f"Meta 数据源仅允许 https 协议: {cleaned}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Meta 数据源 URL 禁止包含内嵌凭据")
    if host not in ALLOWED_META_HOSTS:
        raise ValueError(f"Meta 数据源主机不在公开白名单中: {host}")
    if parsed.port not in (None, 443):
        raise ValueError(f"Meta 数据源仅允许标准 443 端口: {parsed.port}")
    return cleaned


def resolve_class_id(raw_cls: Any, raw_name: str = "") -> int:
    """将日/英/中职业名或数字解析为标准职业 ID (1..7)，未知返回 0。"""
    if isinstance(raw_cls, int) and not isinstance(raw_cls, bool):
        return raw_cls if 1 <= raw_cls <= 7 else 0
    s = str(raw_cls or "").strip().lower()
    if s.isdigit():
        v = int(s)
        return v if 1 <= v <= 7 else 0
    if s in _JP_CLASS_TO_ID:
        return _JP_CLASS_TO_ID[s]
    probe = f"{raw_cls or ''} {raw_name or ''}".lower()
    for token, cid in _JP_CLASS_TO_ID.items():
        if token.lower() in probe:
            return cid
    return 0


def normalize_archetype_name_cn(raw_name: str, class_id: int = 0) -> str:
    """将日/英文天梯流派名称归一为简洁简体中文名。"""
    cleaned = html.unescape(str(raw_name or "")).strip()
    if not cleaned:
        return f"{CLASS_NAMES_CN.get(class_id, '未知')}主流"
    if cleaned in _JP_ARCHETYPE_TO_CN:
        return _JP_ARCHETYPE_TO_CN[cleaned]
    low = cleaned.lower()
    for key, cn in _JP_ARCHETYPE_TO_CN.items():
        if key.lower() == low or key.lower() in low:
            return cn
    # 若已含中文字符直接保留，否则附加中文职业标签
    if any("\u4e00" <= ch <= "\u9fff" for ch in cleaned):
        return cleaned
    cls_cn = CLASS_NAMES_CN.get(class_id, "")
    return f"{cleaned}（{cls_cn}）" if cls_cn else cleaned


def _normalize_tier(raw_tier: Any) -> str:
    s = str(raw_tier or "").strip().upper()
    if s in ("0", "T0", "TIER0", "TIER 0", "S+"):
        return "T0"
    if s in ("1", "T1", "TIER1", "TIER 1", "S"):
        return "T1"
    if s in ("2", "T2", "TIER2", "TIER 2", "A"):
        return "T2"
    if s in ("3", "T3", "TIER3", "TIER 3", "B"):
        return "T3"
    return s[:8] if s else "T2"


def _safe_rate(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(str(val).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < 0.0:
        return None
    if v > 1.0:
        v = v / 100.0
    return min(1.0, max(0.0, v))


def _infer_key_cards(cards: Sequence[int], normalizer: CardNormalizer, limit: int = 5) -> list[int]:
    if not cards:
        return []
    cnt = Counter(int(c) for c in cards if int(c) > 0)
    scored: list[tuple[float, int]] = []
    for cid, copies in cnt.items():
        info = normalizer.card_info(cid)
        cost = int(info.get("cost", 0)) if info else 0
        rarity = str(info.get("rarity", "")).lower() if info else ""
        is_legend = any(r in rarity for r in ("legend", "虹", "4")) or ((int(cid) // 1000) % 10 == 4)
        bonus = 2.5 if is_legend else 0.0
        scored.append((copies * 1.2 + cost * 0.6 + bonus, cid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [cid for _sc, cid in scored[:limit]]


def _decode_cards_and_class(
    raw_cards: Any,
    deck_code: str,
    class_id: int,
    normalizer: CardNormalizer,
) -> tuple[int, list[int]]:
    cards: list[int] = []
    cls_out = int(class_id)
    if isinstance(raw_cards, Sequence) and not isinstance(raw_cards, (str, bytes)):
        for item in raw_cards:
            try:
                cid = int(item)
            except (TypeError, ValueError):
                continue
            if cid > 0:
                base_id, _ = normalizer.to_base_id(cid, fallback_class_id=cls_out)
                cards.append(int(base_id))
    elif deck_code:
        try:
            d_cls, d_cards = decode_any_deckcode(deck_code, normalizer=normalizer)
            if cls_out == 0 and 1 <= d_cls <= 7:
                cls_out = int(d_cls)
            cards = [int(c) for c in d_cards]
        except Exception:
            cards = []
    if cls_out == 0 and cards:
        for cid in cards:
            info = normalizer.card_info(cid)
            if info and 1 <= int(info.get("class_id", 0)) <= 7:
                cls_out = int(info["class_id"])
                break
    # 非空卡表必须严格满 40 张且单卡不超过 3 张，拒绝残缺脏卡表写入 Meta 缓存
    if cards:
        if len(cards) != 40 or any(cnt > 3 for cnt in Counter(cards).values()):
            cards = []
    return cls_out, cards


def _make_record_id(source: str, class_id: int, name_cn: str, cards: Sequence[int]) -> str:
    if cards:
        fp = hashlib.blake2b(
            ",".join(str(c) for c in sorted(cards)).encode("ascii"),
            digest_size=4,
        ).hexdigest()
    else:
        fp = hashlib.blake2b(name_cn.encode("utf-8"), digest_size=4).hexdigest()
    src_tag = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_") or "meta"
    return f"{src_tag}_c{class_id}_{fp}"


def parse_svlabo_payload(
    payload_text: str,
    *,
    min_cr: int = 1850,
    normalizer: CardNormalizer | None = None,
    source_name: str = "svlabo",
) -> list[MetaArchetypeRecord]:
    """解析 Svlabo Tier 页面（支持纯 JSON、`__NEXT_DATA__` 内嵌 JSON 及语义化 HTML data-* 行）。"""
    norm = normalizer or CardNormalizer.default()
    text = str(payload_text or "").strip()
    if not text:
        return []
    now_iso = _utc_now_iso()
    raw_items: list[Mapping[str, Any]] = []

    # 1. 直接 JSON 或 Next.js __NEXT_DATA__
    json_blobs: list[str] = []
    if text.startswith("{") or text.startswith("["):
        json_blobs.append(text)
    else:
        for m in _NEXT_DATA_RE.finditer(text):
            json_blobs.append(m.group(1))
        for m in _JSON_LD_RE.finditer(text):
            json_blobs.append(m.group(1))

    for blob in json_blobs:
        try:
            obj = json.loads(blob)
        except ValueError:
            continue
        raw_items.extend(_extract_candidate_dicts(obj))

    # 2. 轻量静态 HTML 属性回退（零外部 HTML 解析依赖）
    if not raw_items:
        for m in _DECK_ROW_HTML_RE.finditer(text):
            raw_items.append(
                {
                    "archetype": m.group("name"),
                    "tier": m.group("tier") or "T2",
                    "class": m.group("cls") or "",
                    "cr": int(m.group("cr")) if m.group("cr") else min_cr,
                    "share_rate": m.group("share"),
                    "win_rate": m.group("wr"),
                    "deck_code": m.group("code") or "",
                }
            )

    out: list[MetaArchetypeRecord] = []
    for item in raw_items:
        rec = _coerce_meta_record(
            item,
            min_cr=min_cr,
            normalizer=norm,
            source_name=source_name,
            updated_at_utc=now_iso,
        )
        if rec is not None:
            out.append(rec)
    return _deduplicate_and_sort(out)


def parse_beyond_dexel_payload(
    payload_text: str,
    *,
    min_cr: int = 1850,
    normalizer: CardNormalizer | None = None,
    source_name: str = "beyond_dexel",
) -> list[MetaArchetypeRecord]:
    """解析 Beyond Dexel 高段位（CR >= 1850）卡组列表 JSON / HTML 数据。"""
    return parse_svlabo_payload(
        payload_text,
        min_cr=min_cr,
        normalizer=normalizer,
        source_name=source_name,
    )


def _extract_candidate_dicts(obj: Any, *, depth: int = 0) -> list[Mapping[str, Any]]:
    if depth > 6:
        return []
    out: list[Mapping[str, Any]] = []
    if isinstance(obj, list):
        for elem in obj:
            if isinstance(elem, Mapping) and any(
                k in elem for k in ("archetype", "deck_name", "name", "deck_code", "deckCode", "cards")
            ):
                out.append(elem)
            else:
                out.extend(_extract_candidate_dicts(elem, depth=depth + 1))
    elif isinstance(obj, Mapping):
        for k in ("decks", "archetypes", "tiers", "items", "data", "records", "props", "pageProps"):
            sub = obj.get(k)
            if sub is not None:
                out.extend(_extract_candidate_dicts(sub, depth=depth + 1))
    return out


def _coerce_meta_record(
    item: Mapping[str, Any],
    *,
    min_cr: int,
    normalizer: CardNormalizer,
    source_name: str,
    updated_at_utc: str,
) -> MetaArchetypeRecord | None:
    raw_name = str(
        item.get("archetype")
        or item.get("deck_name")
        or item.get("name")
        or item.get("title")
        or ""
    ).strip()
    deck_code = str(item.get("deck_code") or item.get("deckCode") or item.get("code") or "").strip()
    raw_cards = item.get("cards") or item.get("card_ids") or item.get("cardIds")
    if not raw_name and not deck_code and not raw_cards:
        return None

    raw_cr = item.get("cr", item.get("rating", item.get("min_cr", min_cr)))
    try:
        cr_val = int(float(raw_cr)) if raw_cr is not None else int(min_cr)
    except (TypeError, ValueError):
        cr_val = 0
    if cr_val < int(min_cr):
        return None

    cls_raw = item.get("class_id", item.get("classId", item.get("class", item.get("craft", 0))))
    cls_id = resolve_class_id(cls_raw, raw_name)
    cls_id, cards = _decode_cards_and_class(raw_cards, deck_code, cls_id, normalizer)
    if not (1 <= cls_id <= 7):
        return None

    name_cn = normalize_archetype_name_cn(raw_name, cls_id)
    tier = _normalize_tier(item.get("tier") or item.get("rank") or "T2")
    share = _safe_rate(item.get("share_rate", item.get("share", item.get("usage", item.get("pick_rate")))))
    if share is None:
        share = {"T0": 0.16, "T1": 0.10, "T2": 0.05, "T3": 0.02}.get(tier, 0.04)
    win_rate = _safe_rate(item.get("win_rate", item.get("winRate", item.get("wr"))))
    key_cards = _infer_key_cards(cards, normalizer) if cards else []
    rec_id = str(item.get("id") or "").strip() or _make_record_id(source_name, cls_id, name_cn, cards)
    return MetaArchetypeRecord(
        id=rec_id,
        name_cn=name_cn,
        raw_name=raw_name or name_cn,
        class_id=cls_id,
        tier=tier,
        cr=cr_val,
        share_rate=round(float(share), 4),
        win_rate=round(float(win_rate), 4) if win_rate is not None else None,
        source=source_name,
        deck_code=deck_code,
        cards=cards,
        key_cards=key_cards,
        updated_at_utc=updated_at_utc,
    )


def _deduplicate_and_sort(records: Sequence[MetaArchetypeRecord]) -> list[MetaArchetypeRecord]:
    tier_rank = {"T0": 0, "T1": 1, "T2": 2, "T3": 3}
    dedup: dict[tuple[Any, ...], MetaArchetypeRecord] = {}
    for rec in records:
        if rec.cards:
            key: tuple[Any, ...] = ("cards", rec.class_id, tuple(sorted(rec.cards)))
        else:
            key = ("name", rec.class_id, rec.name_cn)
        prev = dedup.get(key)
        if prev is None or (rec.cr, len(rec.cards), rec.share_rate) > (
            prev.cr,
            len(prev.cards),
            prev.share_rate,
        ):
            dedup[key] = rec
    ordered = list(dedup.values())
    ordered.sort(
        key=lambda r: (
            tier_rank.get(r.tier, 9),
            -r.cr,
            -r.share_rate,
            r.class_id,
            r.name_cn,
        )
    )
    return ordered


def _default_https_fetch(url: str, timeout_sec: float = 10.0, *, max_bytes: int = 4 * 1024 * 1024) -> str:
    safe_url = validate_meta_source_url(url)
    import requests

    with requests.get(
        safe_url,
        headers={
            "User-Agent": "svwb-ai-meta-sync/1.0",
            "Accept": "application/json, text/html;q=0.9",
        },
        timeout=max(1.0, float(timeout_sec)),
        allow_redirects=False,
        stream=True,
    ) as resp:
        if not (200 <= resp.status_code < 300):
            raise RuntimeError(f"HTTP {resp.status_code} ({safe_url})")
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise RuntimeError(f"Meta 响应体积超过上限 {max_bytes} 字节: {safe_url}")
        enc = resp.encoding or "utf-8"
        return buf.decode(enc, errors="replace")


def load_cached_meta(cache_path: Path = DEFAULT_META_CACHE_PATH) -> dict[str, Any]:
    """读取本地已缓存的高段位 Meta 快照（文件不存在或损坏时安全返回空结构）。"""
    p = Path(cache_path)
    if not p.is_file():
        return {
            "ok": True,
            "has_cache": False,
            "updated_at_utc": "",
            "min_cr": 1850,
            "sources": [],
            "archetypes": [],
        }
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("meta cache root must be dict")
        rows = raw.get("archetypes")
        if not isinstance(rows, list):
            rows = []
        return {
            "ok": True,
            "has_cache": len(rows) > 0,
            "updated_at_utc": str(raw.get("updated_at_utc") or ""),
            "min_cr": int(raw.get("min_cr") or 1850),
            "sources": list(raw.get("sources") or []),
            "archetypes": rows,
        }
    except (OSError, ValueError, TypeError):
        return {
            "ok": True,
            "has_cache": False,
            "updated_at_utc": "",
            "min_cr": 1850,
            "sources": [],
            "archetypes": [],
        }


def sync_high_cr_meta(
    *,
    min_cr: int = 1850,
    cache_path: Path = DEFAULT_META_CACHE_PATH,
    svlabo_url: str = DEFAULT_SVLABO_TIER_URL,
    dexel_url: str = DEFAULT_DEXEL_HIGH_CR_URL,
    fetcher: Callable[[str], str] | None = None,
    normalizer: CardNormalizer | None = None,
) -> dict[str, Any]:
    """同步 Svlabo + Beyond Dexel 高段位 Meta，失败时严格保留旧缓存不破坏。"""
    norm = normalizer or CardNormalizer.default()
    fetch_fn = fetcher or _default_https_fetch
    merged: list[MetaArchetypeRecord] = []
    source_errors: dict[str, str] = {}
    used_sources: list[str] = []

    for src_key, url, parser in (
        ("svlabo", svlabo_url, parse_svlabo_payload),
        ("beyond_dexel", dexel_url, parse_beyond_dexel_payload),
    ):
        if not url:
            continue
        try:
            if fetcher is None:
                validate_meta_source_url(url)
            raw_text = fetch_fn(url)
            parsed = parser(raw_text, min_cr=min_cr, normalizer=norm, source_name=src_key)
            if parsed:
                merged.extend(parsed)
                used_sources.append(src_key)
            else:
                source_errors[src_key] = f"{src_key} 未解析到 CR >= {min_cr} 的有效构筑"
        except Exception as exc:  # noqa: BLE001
            source_errors[src_key] = f"{type(exc).__name__}: {exc}"

    deduped = _deduplicate_and_sort(merged)
    if not deduped:
        cached = load_cached_meta(cache_path)
        return {
            "ok": False,
            "degraded": True,
            "preserved_cache": bool(cached["has_cache"]),
            "updated_at_utc": cached["updated_at_utc"],
            "min_cr": int(min_cr),
            "sources": cached["sources"],
            "archetypes": cached["archetypes"],
            "errors": source_errors,
            "message_cn": "外部天梯源暂不可用或无符合 CR 条件的构筑，已完整保留本地旧缓存",
        }

    now_iso = _utc_now_iso()
    payload = {
        "schema_version": 1,
        "updated_at_utc": now_iso,
        "min_cr": int(min_cr),
        "sources": used_sources,
        "archetypes": [r.to_dict() for r in deduped],
        "errors": source_errors,
    }
    atomic_write_json(cache_path, payload)
    return {
        "ok": True,
        "degraded": bool(source_errors),
        "preserved_cache": False,
        "updated_at_utc": now_iso,
        "min_cr": int(min_cr),
        "sources": used_sources,
        "archetypes": payload["archetypes"],
        "errors": source_errors,
        "message_cn": f"已同步 {len(deduped)} 套 CR >= {min_cr} 高段位天梯构筑",
    }


def records_to_deck_specs(
    records: Sequence[MetaArchetypeRecord | Mapping[str, Any]],
) -> list[DeckSpec]:
    """将含完整 40 张卡表的 Meta 记录转为可直接注入 OpponentProfiler 的 DeckSpec 列表。"""
    specs: list[DeckSpec] = []
    for item in records:
        if isinstance(item, MetaArchetypeRecord):
            d = item.to_dict()
        else:
            d = dict(item)
        cards = [int(c) for c in (d.get("cards") or []) if int(c) > 0]
        cls_id = int(d.get("class_id") or 0)
        if len(cards) != 40 or not (1 <= cls_id <= 7):
            continue
        share = max(1e-4, float(d.get("share_rate") or 0.05))
        specs.append(
            DeckSpec(
                id=str(d.get("id") or f"meta_c{cls_id}"),
                name=str(d.get("name_cn") or d.get("raw_name") or "高段位构筑"),
                class_id=cls_id,
                cards=cards,
                archetype=str(d.get("tier") or "T2").lower(),
                log_prior=round(math.log(share), 4),
                key_cards=[int(c) for c in (d.get("key_cards") or [])],
                description=f"{d.get('source', 'meta')} · CR {d.get('cr', 1850)} · {d.get('tier', 'T2')}",
            )
        )
    return specs
