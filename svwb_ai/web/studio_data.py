"""SVWB Studio 只读磁盘数据聚合与签名缓存层（总览、模型门禁、中文战报、引擎卡池）。"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable, Literal, TypeVar

from svwb_ai.brain.router import _CROSS_VARIANT_FALLBACK_GROUPS
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import CLASS_NAMES_CN, DeckRegistry
from svwb_ai.observer.client_updater import (
    LogRedactor,
    discover_all_clients,
    export_redacted_diagnostic_bundle,
    inspect_log_budget,
    rotate_logs,
)
from svwb_ai.web.studio_types import (
    BundleCardItem,
    ChecklistItem,
    EngineCardsPayload,
    EngineOverviewPayload,
    ModelEntry,
    ModelsPayload,
    OverviewPayload,
    ReplayDeckSummary,
    ReplayDetailPayload,
    ReplayItem,
    ReplaysPayload,
    ReplayStep,
    StageItem,
    StrategyOption,
    UnknownCardItem,
)

_T = TypeVar("_T")

VOCAB_CAPACITY = 2048
_GAME_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,160}$")
_STEP_LINE_RE = re.compile(
    r"^\s*-\s*`\[seq=(\d+)\]`\s*\*\*([^*]+)\*\*(?:\s*\(([^)]+)\))?\s*[:：]\s*(.+)$"
)
_URL_GAME_RE = re.compile(r"https://sv-ai-arena\.dev/games/([A-Za-z0-9-]+)")
_PYPROJECT_VER_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)
_EXCLUDED_MODEL_DIRS = frozenset({"_archive_reports", ".pointers"})


def safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def file_mb(path: Path) -> float:
    try:
        if path.is_file():
            return round(path.stat().st_size / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None


def read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


class StudioDataStore:
    """线程安全的仓库磁盘扫描、签名缓存与只读聚合服务。"""

    def __init__(
        self,
        *,
        repo_root: Path,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
    ) -> None:
        self._repo_root = Path(repo_root).resolve()
        self._reg = registry
        self._norm = normalizer
        self._cache_lock = threading.Lock()
        self._cache: dict[str, tuple[Any, Any]] = {}
        self._git_cache: tuple[float, tuple[str, str]] | None = None

    @property
    def repo_root(self) -> Path:
        return self._repo_root

    def _file_sig(self, path: Path) -> tuple[bool, int, int]:
        try:
            st = path.stat()
            return (True, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return (False, 0, 0)

    def _dir_files_sig(self, paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
        sig: list[tuple[str, int, int]] = []
        for p in paths:
            try:
                st = p.stat()
                sig.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                continue
        return tuple(sig)

    def _cached(self, key: str, sig: Any, loader: Callable[[], _T]) -> _T:
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is not None and entry[0] == sig:
                return entry[1]
        data = loader()
        with self._cache_lock:
            self._cache[key] = (sig, data)
        return data

    def read_project_version(self) -> str:
        pyproject = self._repo_root / "pyproject.toml"
        sig = self._file_sig(pyproject)

        def _load() -> str:
            if not pyproject.is_file():
                return "0.1.0"
            try:
                txt = pyproject.read_text(encoding="utf-8", errors="replace")
                m = _PYPROJECT_VER_RE.search(txt)
                return m.group(1) if m else "0.1.0"
            except OSError:
                return "0.1.0"

        return self._cached("project_version", sig, _load)

    def get_git_info(self) -> tuple[str, str]:
        now = time.monotonic()
        with self._cache_lock:
            if self._git_cache is not None and (now - self._git_cache[0]) < 30.0:
                return self._git_cache[1]
        branch, head = "unknown", "unknown"
        try:
            b_res = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(self._repo_root),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if b_res.returncode == 0 and b_res.stdout.strip():
                branch = b_res.stdout.strip()
            h_res = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(self._repo_root),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if h_res.returncode == 0 and h_res.stdout.strip():
                head = h_res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        with self._cache_lock:
            self._git_cache = (now, (branch, head))
        return branch, head

    def is_data_isolated_from_git(self) -> bool:
        gi = self._repo_root / ".gitignore"
        sig = self._file_sig(gi)

        def _load() -> bool:
            if not gi.is_file():
                return False
            try:
                txt = gi.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return False
            lines = {
                line.strip()
                for line in txt.splitlines()
                if line.strip() and not line.strip().startswith("#")
            }
            return ("logs/" in lines or "logs" in lines) and (
                "runs/" in lines or "runs" in lines
            )

        return self._cached("data_isolated", sig, _load)

    def load_bundle_data(self) -> dict[str, Any]:
        bpath = self._repo_root / "vendor" / "swb-core" / "data" / "bundle.json"
        sig = self._file_sig(bpath)

        def _load() -> dict[str, Any]:
            raw = read_json_safe(bpath)
            if not isinstance(raw, dict):
                return {"cards": [], "rules_sha256": "", "format": ""}
            cards = raw.get("cards")
            if not isinstance(cards, list):
                cards = []
            return {
                "cards": [c for c in cards if isinstance(c, dict) and "card_id" in c],
                "rules_sha256": str(raw.get("rules_sha256") or ""),
                "format": str(raw.get("format") or ""),
            }

        return self._cached("bundle_data", sig, _load)

    def load_jp_names(self) -> tuple[dict[str, int], dict[str, str]]:
        jpath = self._repo_root / "data" / "arena_jp_card_names.json"
        sig = self._file_sig(jpath)

        def _load() -> tuple[dict[str, int], dict[str, str]]:
            raw = read_json_safe(jpath)
            if not isinstance(raw, dict):
                return {}, {}
            jp_to_id_raw = raw.get("jp_to_id")
            jp_to_id: dict[str, int] = {}
            id_to_jp: dict[str, str] = {}
            if isinstance(jp_to_id_raw, dict):
                for jp_name, cid in jp_to_id_raw.items():
                    cid_int = safe_int(cid, 0)
                    if cid_int > 0:
                        jp_to_id[str(jp_name)] = cid_int
                        id_to_jp.setdefault(str(cid_int), str(jp_name))
            id_to_jp_raw = raw.get("id_to_jp")
            if isinstance(id_to_jp_raw, dict):
                for k, v in id_to_jp_raw.items():
                    if str(v).strip():
                        id_to_jp[str(k)] = str(v).strip()
            return jp_to_id, id_to_jp

        return self._cached("jp_names", sig, _load)

    def load_deck_catalog(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        ace_path = self._repo_root / "data" / "decks" / "ace_decks.json"
        meta_path = self._repo_root / "data" / "decks" / "meta_archetypes.json"
        sig = (self._file_sig(ace_path), self._file_sig(meta_path))

        def _load() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
            ace_raw = read_json_safe(ace_path)
            meta_raw = read_json_safe(meta_path)
            aces = [
                d
                for d in (
                    ace_raw.get("decks") or [] if isinstance(ace_raw, dict) else []
                )
                if isinstance(d, dict) and d.get("id")
            ]
            metas = [
                d
                for d in (
                    meta_raw.get("archetypes") or []
                    if isinstance(meta_raw, dict)
                    else []
                )
                if isinstance(d, dict) and d.get("id")
            ]
            names: dict[str, str] = {}
            for d in (*metas, *aces):
                names[str(d["id"])] = str(d.get("name") or d["id"])
            return aces, metas, names

        return self._cached("deck_catalog", sig, _load)

    def resolve_strategy_deck(self, strategy: str) -> tuple[str, list[int], int]:
        target = str(strategy or "r_portal_af1950_s11").strip()
        reg = self._reg or DeckRegistry.default()
        spec = reg.ace_decks().get(target)
        if spec is None:
            spec = next((m for m in reg.meta_archetypes() if m.id == target), None)
        if spec is None:
            raise ValueError(f"未在卡组注册表中找到指定策略：{target}")
        return spec.id, list(spec.cards), int(spec.class_id)

    def build_strategy_options(self) -> list[StrategyOption]:
        aces, _, _ = self.load_deck_catalog()
        models_res = self.get_models()
        passed_set = {
            m["model_id"]
            for m in models_res["models"]
            if m["category"] == "passed" and m["has_onnx"]
        }

        sibling_map: dict[str, str] = {}
        for grp in _CROSS_VARIANT_FALLBACK_GROUPS:
            passed_in_grp = [mid for mid in grp if mid in passed_set]
            if passed_in_grp:
                for mid in grp:
                    if mid not in passed_set:
                        sibling_map[mid] = passed_in_grp[0]

        out: list[StrategyOption] = []
        for d in aces:
            did = str(d["id"])
            name = str(d.get("name") or did)
            if did in passed_set:
                routed_mode = "onnx_hybrid"
            elif did in sibling_map:
                routed_mode = f"sibling_onnx:{sibling_map[did]}"
            else:
                routed_mode = "pure_search"
            out.append(
                {
                    "id": did,
                    "label": f"{name} ({did})",
                    "routed_mode": routed_mode,
                }
            )

        out.sort(key=lambda x: (0 if x["id"].startswith("r_") else 1, x["id"]))
        return out

    def load_unknown_cards(self) -> list[UnknownCardItem]:
        logs_dir = self._repo_root / "logs"
        files: list[Path] = []
        if logs_dir.is_dir():
            seen_paths: set[Path] = set()
            for p in sorted(logs_dir.glob("unknown*.jsonl")):
                if p.is_file() and p not in seen_paths:
                    files.append(p)
                    seen_paths.add(p)
            arena_unk = logs_dir / "arena_unknown_cards.jsonl"
            if arena_unk.is_file() and arena_unk not in seen_paths:
                files.append(arena_unk)
                seen_paths.add(arena_unk)

        bundle = self.load_bundle_data()
        _, id_to_jp = self.load_jp_names()
        sig = (
            self._dir_files_sig(files),
            self._file_sig(
                self._repo_root / "vendor" / "swb-core" / "data" / "bundle.json"
            ),
            self._file_sig(self._repo_root / "data" / "arena_jp_card_names.json"),
        )

        def _load() -> list[UnknownCardItem]:
            bundle_names = {
                int(c["card_id"]): str(c.get("name") or "") for c in bundle["cards"]
            }
            agg: dict[tuple[int, str], dict[str, Any]] = {}
            for p in files:
                for row in read_jsonl_safe(p):
                    cid = safe_int(row.get("card_id"), 0)
                    raw_name = str(row.get("name") or "").strip()
                    key = (cid, raw_name) if cid == 0 else (cid, "")
                    entry = agg.get(key)
                    cnt = max(1, safe_int(row.get("count"), 1))
                    zone = str(row.get("zone") or "").strip()
                    cls_id = safe_int(row.get("class_id"), 0)
                    fb_id = safe_int(row.get("fallback_id"), 0)
                    if entry is None:
                        jp_name = raw_name or id_to_jp.get(str(cid), "")
                        cn_name = bundle_names.get(cid, "")
                        if not cn_name and self._norm is not None and cid > 0:
                            info = self._norm.card_info(cid)
                            if info and info.get("name"):
                                cn_name = str(info["name"])
                        entry = {
                            "card_id": cid,
                            "jp_name": jp_name,
                            "cn_name": cn_name,
                            "class_id": cls_id,
                            "class_name": CLASS_NAMES_CN.get(cls_id, "未知"),
                            "zones": {zone} if zone else set(),
                            "count": cnt,
                            "fallback_id": fb_id,
                            "fallback_name": bundle_names.get(fb_id, "")
                            if fb_id > 0
                            else "",
                        }
                        agg[key] = entry
                    else:
                        entry["count"] += cnt
                        if raw_name and not entry["jp_name"]:
                            entry["jp_name"] = raw_name
                        if zone:
                            entry["zones"].add(zone)
                        if cls_id and not entry["class_id"]:
                            entry["class_id"] = cls_id
                            entry["class_name"] = CLASS_NAMES_CN.get(cls_id, "未知")
                        if fb_id and not entry["fallback_id"]:
                            entry["fallback_id"] = fb_id
                            entry["fallback_name"] = bundle_names.get(fb_id, "")

            out: list[UnknownCardItem] = []
            for item in agg.values():
                zones = sorted(item["zones"])
                out.append(
                    {
                        "card_id": int(item["card_id"]),
                        "jp_name": str(item["jp_name"]),
                        "cn_name": str(item["cn_name"]),
                        "class_id": int(item["class_id"]),
                        "class_name": str(item["class_name"]),
                        "zone": ", ".join(zones) if zones else "unknown",
                        "count": int(item["count"]),
                        "fallback_id": int(item["fallback_id"]),
                        "fallback_name": str(item["fallback_name"]),
                    }
                )
            out.sort(key=lambda x: (-x["count"], x["card_id"], x["jp_name"]))
            return out

        return self._cached("unknown_cards", sig, _load)

    # ------------------------------------------------------------------
    # 模型扫描（GET /api/studio/models）
    # ------------------------------------------------------------------

    def _parse_model_entry(
        self,
        *,
        model_dir: Path,
        model_id: str,
        category: Literal["passed", "protected", "sparring", "rejected"],
        status_label: str,
        deck_names: dict[str, str],
        pointer_info: dict[str, Any] | None = None,
    ) -> ModelEntry:
        report_path = model_dir / "eval_report.json"
        manifest_path = model_dir / "manifest.json"
        onnx_path = model_dir / "model.onnx"
        pt_path = model_dir / "model.pt"

        rep = read_json_safe(report_path)
        if not isinstance(rep, dict):
            rep = {}
        det = rep.get("details") if isinstance(rep.get("details"), dict) else {}
        crn_stats = (
            det.get("crn_stats") if isinstance(det.get("crn_stats"), dict) else {}
        )
        cfg_fp = (
            det.get("config_fingerprint")
            if isinstance(det.get("config_fingerprint"), dict)
            else {}
        )
        manifest = read_json_safe(manifest_path)
        if not isinstance(manifest, dict):
            manifest = {}
        ptr = pointer_info if isinstance(pointer_info, dict) else {}

        passed = bool(rep.get("passed", False))
        selected_stage = str(det.get("selected_stage") or manifest.get("stage") or "")
        ci95_low = safe_float(
            det.get("ci95_low") if "ci95_low" in det else crn_stats.get("ci95_low")
        )
        ci95_high = safe_float(
            det.get("ci95_high") if "ci95_high" in det else crn_stats.get("ci95_high")
        )
        verdict = str(
            det.get("verdict")
            or crn_stats.get("verdict")
            or ("sparring" if category == "sparring" else ("pass" if passed else "fail"))
        )
        training_spec = (
            det.get("training_spec")
            if isinstance(det.get("training_spec"), dict)
            else {}
        )
        opponent_pool = str(
            det.get("opponent_pool")
            or cfg_fp.get("opponent_pool")
            or training_spec.get("opponent_pool")
            or ""
        )
        eval_mode = str(
            cfg_fp.get("eval_mode")
            or det.get("eval_mode")
            or det.get("ci_method")
            or ("sparring" if category == "sparring" else "standard")
        )
        run_id = str(
            det.get("run_id")
            or rep.get("run_id")
            or manifest.get("run_id")
            or ptr.get("current_run_id")
            or ""
        )
        rel_report = ""
        if report_path.is_file():
            try:
                rel_report = report_path.relative_to(self._repo_root).as_posix()
            except ValueError:
                rel_report = str(report_path)

        cand_wr = safe_float(rep.get("candidate_winrate"))
        base_wr = safe_float(rep.get("baseline_winrate"))
        wr_delta = safe_float(rep.get("winrate_delta"))
        raw_lethal = safe_float(det.get("raw_policy_lethal_rate"))
        tac_top1 = safe_float(rep.get("tactical_top1"))
        lat_p95 = safe_float(rep.get("latency_ms_p95"))

        return {
            "model_id": model_id,
            "category": category,
            "status_label": status_label,
            "passed": passed,
            "has_onnx": onnx_path.is_file(),
            "has_pt": pt_path.is_file(),
            "onnx_mb": file_mb(onnx_path),
            "pt_mb": file_mb(pt_path),
            "deck_name": deck_names.get(model_id, model_id),
            "selected_stage": selected_stage,
            "candidate_winrate": round(cand_wr, 4) if cand_wr is not None else None,
            "baseline_winrate": round(base_wr, 4) if base_wr is not None else None,
            "winrate_delta": round(wr_delta, 4) if wr_delta is not None else None,
            "crn_games": safe_int(rep.get("crn_games"), 0),
            "ci95_low": round(ci95_low, 4) if ci95_low is not None else None,
            "ci95_high": round(ci95_high, 4) if ci95_high is not None else None,
            "verdict": verdict,
            "lethal_solved": safe_int(rep.get("lethal_solved"), 0),
            "lethal_total": safe_int(rep.get("lethal_total"), 0),
            "raw_lethal_rate": round(raw_lethal, 4) if raw_lethal is not None else None,
            "legality_errors": safe_int(rep.get("legality_errors"), 0),
            "legality_games": safe_int(rep.get("legality_games"), 0),
            "tactical_top1": round(tac_top1, 4) if tac_top1 is not None else None,
            "tactical_total": safe_int(rep.get("tactical_total"), 0),
            "latency_ms_p95": round(lat_p95, 2) if lat_p95 is not None else None,
            "opponent_pool": opponent_pool,
            "eval_mode": eval_mode,
            "run_id": run_id,
            "report_path": rel_report,
        }

    def get_models(self) -> ModelsPayload:
        """扫描 models/ 与 runs/staging/rejected/ 返回完整模型资产与门禁指标。"""
        models_root = self._repo_root / "models"
        rejected_root = self._repo_root / "runs" / "staging" / "rejected"
        watch_files: list[Path] = []
        if models_root.is_dir():
            for p in sorted(models_root.glob("*/eval_report.json")):
                watch_files.append(p)
            for p in sorted(models_root.glob("sparring_net*/*")):
                if p.is_file():
                    watch_files.append(p)
            for p in sorted((models_root / ".pointers").glob("*.json")):
                watch_files.append(p)
        if rejected_root.is_dir():
            for p in sorted(rejected_root.glob("*/*/eval_report.json")):
                watch_files.append(p)
            for p in sorted(rejected_root.glob("*/*/manifest.json")):
                watch_files.append(p)

        _, _, deck_names = self.load_deck_catalog()
        sig = self._dir_files_sig(watch_files)

        def _load() -> ModelsPayload:
            pointers: dict[str, dict[str, Any]] = {}
            ptr_dir = models_root / ".pointers"
            if ptr_dir.is_dir():
                for pp in sorted(ptr_dir.glob("*.json")):
                    parsed = read_json_safe(pp)
                    if isinstance(parsed, dict):
                        pointers[pp.stem] = parsed

            items: list[ModelEntry] = []
            covered_ids: set[str] = set()

            if models_root.is_dir():
                for d in sorted(models_root.iterdir()):
                    if not d.is_dir():
                        continue
                    name = d.name
                    if name in _EXCLUDED_MODEL_DIRS or name.startswith("."):
                        continue
                    if name.startswith("sparring_net"):
                        covered_ids.add(name)
                        items.append(
                            self._parse_model_entry(
                                model_dir=d,
                                model_id=name,
                                category="sparring",
                                status_label="陪练网权重",
                                deck_names=deck_names,
                            )
                        )
                        continue
                    eval_path = d / "eval_report.json"
                    if not eval_path.is_file():
                        continue
                    covered_ids.add(name)
                    rep = read_json_safe(eval_path)
                    is_passed = bool(isinstance(rep, dict) and rep.get("passed"))
                    items.append(
                        self._parse_model_entry(
                            model_dir=d,
                            model_id=name,
                            category="passed" if is_passed else "protected",
                            status_label="已过门禁" if is_passed else "纯搜保护",
                            deck_names=deck_names,
                            pointer_info=pointers.get(name),
                        )
                    )

            if rejected_root.is_dir():
                rejected_candidates: dict[str, Path] = {}
                for run_dir in sorted(rejected_root.iterdir()):
                    if not run_dir.is_dir():
                        continue
                    for model_dir in sorted(run_dir.iterdir()):
                        if not model_dir.is_dir():
                            continue
                        mid = model_dir.name
                        if mid in covered_ids:
                            continue
                        if not (model_dir / "eval_report.json").is_file():
                            continue
                        prev = rejected_candidates.get(mid)
                        if prev is None or (
                            (model_dir / "eval_report.json").stat().st_mtime_ns
                            > (prev / "eval_report.json").stat().st_mtime_ns
                        ):
                            rejected_candidates[mid] = model_dir

                for mid, mdir in sorted(rejected_candidates.items()):
                    items.append(
                        self._parse_model_entry(
                            model_dir=mdir,
                            model_id=mid,
                            category="rejected",
                            status_label="归档未放行",
                            deck_names=deck_names,
                        )
                    )

            cat_rank = {"passed": 0, "protected": 1, "rejected": 2, "sparring": 3}
            items.sort(
                key=lambda m: (
                    cat_rank.get(m["category"], 9),
                    -(m["winrate_delta"] if m["winrate_delta"] is not None else -999.0),
                    m["model_id"],
                )
            )
            return {
                "ok": True,
                "summary": {
                    "passed": sum(1 for m in items if m["category"] == "passed"),
                    "protected": sum(1 for m in items if m["category"] == "protected"),
                    "sparring": sum(1 for m in items if m["category"] == "sparring"),
                    "rejected_archived": sum(
                        1 for m in items if m["category"] == "rejected"
                    ),
                },
                "models": items,
            }

        return self._cached("models_list", sig, _load)

    # ------------------------------------------------------------------
    # 实战日志与中文战报复盘（GET /api/studio/replays & /detail）
    # ------------------------------------------------------------------

    def _build_zh_replay_index(self) -> dict[str, list[Path]]:
        logs_dir = self._repo_root / "logs"
        md_files: list[Path] = []
        if logs_dir.is_dir():
            zh_files = sorted(logs_dir.glob("*_zh.md"))
            other_replays = sorted(
                p
                for p in logs_dir.glob("*_replays.md")
                if not p.name.endswith("_zh.md")
            )
            md_files = zh_files + other_replays
        sig = self._dir_files_sig(md_files)

        def _load() -> dict[str, list[Path]]:
            idx: dict[str, list[Path]] = {}
            for md_path in md_files:
                try:
                    txt = md_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                found_ids = set(_URL_GAME_RE.findall(txt))
                for m in re.finditer(r"Game ID\*\*:\s*`([A-Za-z0-9-]+)`", txt):
                    found_ids.add(m.group(1))
                for gid in found_ids:
                    idx.setdefault(gid, []).append(md_path)
            return idx

        return self._cached("zh_replay_index", sig, _load)

    def scan_live_games(self) -> dict[str, Any]:
        logs_dir = self._repo_root / "logs"
        live_files: list[Path] = []
        if logs_dir.is_dir():
            for p in sorted(logs_dir.glob("*live*.jsonl")):
                if p.is_file() and not p.name.lower().startswith("unknown"):
                    live_files.append(p)
        zh_index = self._build_zh_replay_index()
        sig = (self._dir_files_sig(live_files), len(zh_index))

        def _load() -> dict[str, Any]:
            sortable_games: list[tuple[str, float, int, ReplayItem]] = []
            by_batch: dict[tuple[str, str, int | None, str], list[ReplayItem]] = {}
            fallback_totals: Counter[str] = Counter()

            for p in live_files:
                try:
                    mtime = p.stat().st_mtime
                except OSError:
                    mtime = 0.0
                for row in read_jsonl_safe(p):
                    gid = str(row.get("game_id") or "").strip()
                    result = str(row.get("result") or "").strip().upper()
                    if not gid or not result:
                        continue
                    fb_map = row.get("fallback_by_reason")
                    if isinstance(fb_map, dict):
                        for fk, fv in fb_map.items():
                            fallback_totals[str(fk)] += safe_int(fv, 0)
                    else:
                        fb_map = {}

                    deck_id = str(row.get("deck_id") or "")
                    raw_agent = row.get("agent_index")
                    agent_idx: int | None = (
                        safe_int(raw_agent, 0)
                        if raw_agent is not None and not isinstance(raw_agent, bool)
                        else None
                    )
                    raw_seat = row.get("your_seat")
                    your_seat: int | None = (
                        safe_int(raw_seat, 0)
                        if raw_seat is not None and not isinstance(raw_seat, bool)
                        else None
                    )
                    routed_model = str(row.get("routed_model") or "")
                    avg_ms = safe_float(row.get("avg_decision_ms"))
                    if avg_ms is None:
                        avg_ms = safe_float(row.get("decision_ms")) or 0.0

                    game_num = safe_int(row.get("game_num"), 0)
                    ts_utc = str(row.get("timestamp_utc") or "")
                    item: ReplayItem = {
                        "game_num": game_num,
                        "game_id": gid,
                        "deck_id": deck_id,
                        "agent_index": agent_idx,
                        "result": result,
                        "your_seat": your_seat,
                        "turns": safe_int(row.get("turns"), 0),
                        "actions": safe_int(row.get("actions"), 0),
                        "routed_model": routed_model,
                        "avg_decision_ms": round(float(avg_ms), 1),
                        "unknown_cards": safe_int(row.get("unknown_cards"), 0),
                        "mull_fallbacks": safe_int(
                            fb_map.get("mulligan_default_first"), 0
                        ),
                        "conflicts_409": safe_int(row.get("conflicts_409"), 0),
                        "submit_400": safe_int(row.get("submit_400"), 0),
                        "timestamp_utc": ts_utc,
                        "source_file": p.name,
                        "has_zh_replay": gid in zh_index,
                        "arena_url": f"https://sv-ai-arena.dev/games/{gid}",
                    }
                    sortable_games.append((ts_utc, mtime, game_num, item))
                    bkey = (p.name, deck_id, agent_idx, routed_model)
                    by_batch.setdefault(bkey, []).append(item)

            sortable_games.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
            clean_games: list[ReplayItem] = [t[3] for t in sortable_games]

            deck_summaries: list[ReplayDeckSummary] = []
            for (src_file, deck_id, agent_idx, routed_model), rows in by_batch.items():
                n = len(rows)
                w = sum(1 for r in rows if r["result"] == "WIN")
                losses = sum(1 for r in rows if r["result"] == "LOSS")
                avg_d = (sum(r["avg_decision_ms"] for r in rows) / n) if n else 0.0
                deck_summaries.append(
                    {
                        "deck_id": deck_id,
                        "agent_index": agent_idx,
                        "routed_model": routed_model,
                        "games": n,
                        "wins": w,
                        "losses": losses,
                        "win_rate": round(w / n, 4) if n else 0.0,
                        "avg_decision_ms": round(avg_d, 1),
                        "source_file": src_file,
                    }
                )
            deck_summaries.sort(
                key=lambda s: (-s["games"], -s["win_rate"], s["source_file"])
            )

            return {
                "games": clean_games,
                "deck_summaries": deck_summaries,
                "fallback_totals": dict(fallback_totals),
            }

        return self._cached("live_games", sig, _load)

    def get_replays(
        self,
        *,
        deck_id: str = "",
        result: str = "",
        q: str = "",
    ) -> ReplaysPayload:
        """扫描 logs/*live*.jsonl 并按条件过滤历史战报。"""
        scanned = self.scan_live_games()
        games: list[ReplayItem] = scanned["games"]
        deck_filter = str(deck_id or "").strip()
        result_filter = str(result or "").strip().upper()
        q_filter = str(q or "").strip().lower()

        filtered: list[ReplayItem] = []
        for g in games:
            if deck_filter and g["deck_id"] != deck_filter:
                continue
            if result_filter and g["result"].upper() != result_filter:
                continue
            if q_filter:
                hay = f"{g['game_id']} {g['source_file']} {g['deck_id']} {g['routed_model']}".lower()
                if q_filter not in hay:
                    continue
            filtered.append(g)

        total = len(filtered)
        wins = sum(1 for g in filtered if g["result"] == "WIN")
        losses = sum(1 for g in filtered if g["result"] == "LOSS")
        return {
            "ok": True,
            "total": total,
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / total, 4) if total else 0.0,
            "deck_summaries": scanned["deck_summaries"],
            "games": filtered,
        }

    def _parse_markdown_section(
        self, md_text: str, game_id: str
    ) -> dict[str, Any] | None:
        lines = md_text.splitlines()
        sections: list[list[str]] = []
        cur: list[str] = []
        for line in lines:
            if line.startswith("## "):
                if cur:
                    sections.append(cur)
                cur = [line]
            elif cur:
                cur.append(line)
        if cur:
            sections.append(cur)

        matched: list[str] | None = None
        for sec in sections:
            if game_id in "\n".join(sec):
                matched = sec
                break
        if matched is None:
            return None

        def _clean_md_inline(raw: str) -> str:
            return raw.replace("**", "").replace("`", "").strip()

        header = (
            _clean_md_inline(matched[0][3:])
            if matched and matched[0].startswith("## ")
            else ""
        )
        meta_parts: list[str] = []
        steps: list[ReplayStep] = []
        arena_url = f"https://sv-ai-arena.dev/games/{game_id}"

        for line in matched[1:]:
            url_m = _URL_GAME_RE.search(line)
            if url_m:
                arena_url = url_m.group(0)
            step_m = _STEP_LINE_RE.match(line)
            if step_m:
                seq_num = int(step_m.group(1))
                actor = step_m.group(2).strip()
                action_tag = (step_m.group(3) or "").strip()
                text = _clean_md_inline(step_m.group(4))
                if action_tag:
                    text = f"[{action_tag}] {text}"
                steps.append({"seq": seq_num, "actor": actor, "text": text})
            elif not steps and line.strip().startswith("- "):
                cleaned_meta = _clean_md_inline(line.strip()[2:])
                for seg in cleaned_meta.split("|"):
                    part = seg.strip()
                    if not part or part.startswith("官网回放"):
                        continue
                    meta_parts.append(part)

        return {
            "header": header,
            "meta_line": " | ".join(meta_parts),
            "arena_url": arena_url,
            "steps": steps,
            "raw_markdown": "\n".join(matched).strip(),
        }

    def _build_card_name_lookup(self) -> dict[str, dict[str, Any]]:
        """构建中/日卡名 -> 基础属性（费用、类型、攻血）缓存映射，供桌面棋盘回放器还原真实身材。"""
        bundle = self.load_bundle_data()
        _, id_to_jp = self.load_jp_names()
        sig = (bundle["rules_sha256"], len(bundle["cards"]), len(id_to_jp))

        def _load() -> dict[str, dict[str, Any]]:
            lookup: dict[str, dict[str, Any]] = {}
            for card in bundle["cards"]:
                cid = str(safe_int(card.get("card_id"), 0))
                cname = str(card.get("name") or "").strip()
                jpname = str(id_to_jp.get(cid, "") or "").strip()
                ctype = str(card.get("card_type") or "").strip().lower()
                atk_raw = card.get("attack")
                life_raw = card.get("life")
                info = {
                    "cost": max(0, safe_int(card.get("cost"), 1)),
                    "card_type": ctype,
                    "atk": safe_int(atk_raw, 0)
                    if atk_raw is not None and not isinstance(atk_raw, bool)
                    else 0,
                    "hp": safe_int(life_raw, 0)
                    if life_raw is not None and not isinstance(life_raw, bool)
                    else 0,
                }
                if cname:
                    lookup[cname] = info
                if jpname:
                    lookup[jpname] = info
            return lookup

        return self._cached("card_name_lookup", sig, _load)

    def build_replay_board_frames(
        self,
        steps: list[ReplayStep],
        *,
        header: str = "",
    ) -> list[dict[str, Any]]:
        """将结构化中文战报步骤同步重构为可视化桌面棋盘帧序列（供 Studio 2.0 进度条播放器逐帧回放）。"""
        if not steps:
            return []

        card_lookup = self._build_card_name_lookup()
        turn_re = re.compile(r"(?:第\s*(\d+)\s*回合|T(\d+))", re.IGNORECASE)
        card_bracket_re = re.compile(r"【([^】]+)】")
        modifier_tags = {
            "额外PP",
            "增强",
            "爆能强化",
            "必杀",
            "守护",
            "疾驰",
            "突进",
            "进化",
            "超进化",
            "选择",
            "融合",
            "Act",
            "模式",
            "激奏",
            "结晶",
        }
        play_prefix_re = re.compile(
            r"^(?:\[[^\]]+\]\s*)?(.+?)(?:【[^】]+】)*(?:打出|召唤|咏唱)"
        )
        evo_prefix_re = re.compile(
            r"^(?:\[[^\]]+\]\s*)?(.+?)(?:【[^】]+】)*(?:超进化|进化)"
        )
        act_prefix_re = re.compile(
            r"^(?:\[[^\]]+\]\s*)?(.+?)(?:【[^】]+】)*启动"
        )
        fusion_re = re.compile(r"^(?:\[[^\]]+\]\s*)?(.+?)に(.+?)を融合")
        atk_unit_re = re.compile(
            r"用\s+(.+?)\s+攻击\s+(.+?)(?:\((\d+)/(\d+)\))?$"
        )
        atk_face_re = re.compile(r"^(?:\[[^\]]+\]\s*)?(.+?)\s+攻击主战者")
        dmg_re = re.compile(r"(\d+)\s*点伤害")
        heal_re = re.compile(r"回复\s*(\d+)\s*点")
        hp_pair_re = re.compile(r"HP\s*(\d+)\s*[:/]\s*(\d+)", re.IGNORECASE)
        pp_re = re.compile(r"PP\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)

        def _clean_card_name(raw: str) -> str:
            cleaned = re.sub(r"（[^）]*）", "", raw)
            cleaned = re.sub(r"\(\d+/\d+\)", "", cleaned)
            cleaned = re.sub(r"【[^】]*】", "", cleaned)
            return cleaned.strip(" 『』[]：:")

        def _extract_primary_card(text: str, *, regex: re.Pattern[str] | None = None) -> str:
            bracket_cards = [
                m.strip()
                for m in card_bracket_re.findall(text)
                if m.strip() and m.strip() not in modifier_tags
            ]
            if regex is not None:
                rm = regex.search(text)
                if rm:
                    cand = _clean_card_name(rm.group(1))
                    if cand and cand not in ("我方", "对手", "先手", "后手", "打出", "召唤", "咏唱"):
                        return cand
            if bracket_cards:
                return _clean_card_name(bracket_cards[0])
            return ""

        def _card_meta(name: str) -> dict[str, Any]:
            info = card_lookup.get(name)
            if info is not None:
                return info
            return {"cost": 1, "card_type": "follower", "atk": 2, "hp": 2}

        def _blank_side() -> dict[str, Any]:
            return {
                "hp": 20,
                "max_hp": 20,
                "pp": 1,
                "max_pp": 1,
                "evo": 2,
                "super_evo": 2,
                "crests": [],
                "hand": [],
                "board": [],
            }

        me = _blank_side()
        opp = _blank_side()
        me_is_first = "我方后手" not in header
        me_turn = 1 if me_is_first else 0
        opp_turn = 0 if me_is_first else 1
        cur_turn = 1
        frames: list[dict[str, Any]] = []

        for idx, st in enumerate(steps):
            seq = int(st.get("seq", idx + 1))
            actor_raw = str(st.get("actor") or "").strip()
            text = str(st.get("text") or "").strip()
            is_opp = any(k in actor_raw.lower() for k in ("对手", "敌方", "opp", "enemy"))
            side = opp if is_opp else me
            other = me if is_opp else opp

            tm = turn_re.search(f"{actor_raw} {text}")
            if tm:
                t_val = int(tm.group(1) or tm.group(2))
                if t_val != cur_turn:
                    cur_turn = max(1, t_val)
                    side["max_pp"] = min(10, cur_turn)
                    side["pp"] = side["max_pp"]

            ppm = pp_re.search(text)
            if ppm:
                side["pp"] = max(0, int(ppm.group(1)))
                side["max_pp"] = max(1, int(ppm.group(2)))

            hpm = hp_pair_re.search(text)
            if hpm:
                me["hp"] = max(0, int(hpm.group(1)))
                opp["hp"] = max(0, int(hpm.group(2)))

            used_extra_pp = "【额外PP】" in text
            fus_m = fusion_re.search(text)
            atk_u_m = atk_unit_re.search(text)
            atk_f_m = atk_face_re.search(text)

            if fus_m:
                host_card = _clean_card_name(fus_m.group(1))
                if host_card and host_card not in side["hand"]:
                    side["hand"] = (side["hand"] + [host_card])[-6:]
            elif atk_u_m:
                att_name = _clean_card_name(atk_u_m.group(1))
                def_name = _clean_card_name(atk_u_m.group(2))
                att_unit = next((u for u in side["board"] if u["name"] == att_name), None)
                def_unit = next((u for u in other["board"] if u["name"] == def_name), None)
                if def_unit is None and atk_u_m.group(3) and atk_u_m.group(4):
                    def_unit = {
                        "name": def_name,
                        "kind": "unit",
                        "atk": int(atk_u_m.group(3)),
                        "hp": int(atk_u_m.group(4)),
                        "evolved": False,
                        "super_evolved": False,
                    }
                    if len(other["board"]) < 5:
                        other["board"].append(def_unit)
                att_atk = att_unit["atk"] if att_unit else max(1, _card_meta(att_name)["atk"])
                def_atk = def_unit["atk"] if def_unit else max(1, _card_meta(def_name)["atk"])
                if def_unit is not None:
                    def_unit["hp"] = def_unit.get("hp", 2) - att_atk
                    if def_unit["hp"] <= 0:
                        other["board"] = [u for u in other["board"] if u is not def_unit]
                if att_unit is not None:
                    att_unit["hp"] = att_unit.get("hp", 2) - def_atk
                    if att_unit["hp"] <= 0:
                        side["board"] = [u for u in side["board"] if u is not att_unit]
            elif atk_f_m:
                att_name = _clean_card_name(atk_f_m.group(1))
                att_unit = next((u for u in side["board"] if u["name"] == att_name), None)
                att_atk = att_unit["atk"] if att_unit else max(1, _card_meta(att_name)["atk"])
                other["hp"] = max(0, other["hp"] - max(0, att_atk))
            elif "超进化" in text:
                primary_card = _extract_primary_card(text, regex=evo_prefix_re)
                side["super_evo"] = max(0, side["super_evo"] - 1)
                if primary_card:
                    for u in side["board"]:
                        if u["name"] == primary_card:
                            u["super_evolved"] = True
                            u["atk"] = u.get("atk", 2) + 3
                            u["hp"] = u.get("hp", 2) + 3
                            break
            elif "进化" in text:
                primary_card = _extract_primary_card(text, regex=evo_prefix_re)
                side["evo"] = max(0, side["evo"] - 1)
                if primary_card:
                    for u in side["board"]:
                        if u["name"] == primary_card:
                            u["evolved"] = True
                            u["atk"] = u.get("atk", 2) + 2
                            u["hp"] = u.get("hp", 2) + 2
                            break
            elif ("纹章" in text or "信仰" in text) and "打出" not in text:
                crest_name = _extract_primary_card(text) or "纹章效果"
                if crest_name not in side["crests"]:
                    side["crests"] = (side["crests"] + [crest_name])[-4:]
            elif "打出" in text or "召唤" in text or "咏唱" in text:
                primary_card = _extract_primary_card(text, regex=play_prefix_re)
                if primary_card:
                    meta = _card_meta(primary_card)
                    if primary_card not in side["hand"]:
                        side["hand"] = (side["hand"] + [primary_card])[-6:]
                    ctype = meta["card_type"]
                    is_spell = ("法术" in text) or (ctype in ("spell", "法术"))
                    is_amulet = ("护符" in text) or (ctype in ("amulet", "护符"))
                    if not is_spell and len(side["board"]) < 5:
                        kind = "amulet" if is_amulet else "unit"
                        side["board"].append(
                            {
                                "name": primary_card,
                                "kind": kind,
                                "atk": 0 if kind == "amulet" else max(0, int(meta["atk"])),
                                "hp": 0 if kind == "amulet" else max(1, int(meta["hp"])),
                                "evolved": False,
                                "super_evolved": False,
                            }
                        )
                    avail_pp = side["pp"] + (1 if used_extra_pp else 0)
                    cost_val = max(0, int(meta["cost"]))
                    side["pp"] = max(0, avail_pp - cost_val)
            elif "启动" in text:
                act_card = _extract_primary_card(text, regex=act_prefix_re)
                if act_card:
                    side["board"] = [u for u in side["board"] if u["name"] != act_card]
            elif "破坏" in text or "消灭" in text:
                primary_card = _extract_primary_card(text)
                if primary_card:
                    other["board"] = [u for u in other["board"] if u["name"] != primary_card]
            elif "结束回合" in text:
                if is_opp:
                    me_turn += 1
                    me["max_pp"] = min(10, max(1, me_turn))
                    me["pp"] = me["max_pp"]
                else:
                    opp_turn += 1
                    opp["max_pp"] = min(10, max(1, opp_turn))
                    opp["pp"] = opp["max_pp"]
                cur_turn = max(1, me_turn, opp_turn)

            dm = dmg_re.search(text)
            if dm and not atk_f_m and not hpm and ("主战者" in text or "脸" in text or "直伤" in text):
                other["hp"] = max(0, other["hp"] - int(dm.group(1)))
            hm = heal_re.search(text)
            if hm:
                side["hp"] = min(side["max_hp"], side["hp"] + int(hm.group(1)))

            frames.append(
                {
                    "index": idx,
                    "seq": seq,
                    "turn": cur_turn,
                    "actor": "opp" if is_opp else "me",
                    "actor_label": actor_raw or ("对手" if is_opp else "我方"),
                    "text": text,
                    "me": {
                        **me,
                        "crests": list(me["crests"]),
                        "hand": list(me["hand"]),
                        "board": [dict(u) for u in me["board"]],
                    },
                    "opp": {
                        **opp,
                        "crests": list(opp["crests"]),
                        "hand": list(opp["hand"]),
                        "board": [dict(u) for u in opp["board"]],
                    },
                }
            )
        return frames

    def get_unknown_todo_view(self) -> dict[str, Any]:
        """读取实时 `logs/unknown_cards_todo.md` 未知卡维修清单（全量脱敏，若未落盘则由遥测自动合成）。"""
        todo_path = self._repo_root / "logs" / "unknown_cards_todo.md"
        unknowns = self.load_unknown_cards()
        if todo_path.is_file() and not todo_path.is_symlink():
            try:
                raw_md = todo_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw_md = ""
            exists = True
        else:
            exists = False
            lines = ["# 实战未知卡自动维修清单（实时聚合）", ""]
            if not unknowns:
                lines.append("当前未捕获到未实装卡牌或纹章，引擎卡池 100% 覆盖。")
            else:
                for u in unknowns[:50]:
                    lines.append(
                        f"- `{u['card_id']}` **{u['jp_name'] or u['cn_name'] or '未知卡'}** "
                        f"({u['class_name']} / {u['zone']}) · 出现 {u['count']} 次"
                    )
            raw_md = "\n".join(lines)
        return {
            "ok": True,
            "path": "logs/unknown_cards_todo.md",
            "exists": exists,
            "markdown": LogRedactor.redact(raw_md),
            "unique_types": len(unknowns),
            "total_occurrences": sum(int(u["count"]) for u in unknowns),
        }

    def get_ops_diagnostics(self) -> dict[str, Any]:
        """聚合多端客户端体检（Steam/Epic/国服 .o）、GameAssembly SHA-256、日志水位、词表水位与众包开关状态。"""
        clients = discover_all_clients(repo_root=self._repo_root)
        log_budget = inspect_log_budget(self._repo_root / "logs")
        bundle = self.load_bundle_data()
        used = len(bundle["cards"])
        return {
            "ok": True,
            "clients": [c.to_dict(redact=True) for c in clients],
            "log_budget": log_budget,
            "vocab_gauge": {
                "used": used,
                "capacity": VOCAB_CAPACITY,
                "remaining": max(0, VOCAB_CAPACITY - used),
                "ratio": round(used / VOCAB_CAPACITY, 4) if VOCAB_CAPACITY else 0.0,
            },
            "telemetry": {
                "enabled": False,
                "default_policy": "默认关闭 · 零 PII 匿名众包模板（需显式开启）",
            },
            "swbai_protocol": {
                "version": "swbai-protocol/1.0",
                "transports": ["stdio", "websocket"],
                "formats": ["rotation_s11", "unlimited"],
            },
        }

    def export_ops_diagnostic_bundle(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """可选执行日志轮转后导出全量脱敏诊断压缩包。"""
        body = payload if isinstance(payload, dict) else {}
        rotate_raw = body.get("rotate_logs", False)
        if not isinstance(rotate_raw, bool):
            raise ValueError("rotate_logs 必须为布尔值")
        rotate_flag = rotate_raw
        rotation_res = None
        if rotate_flag:
            rotation_res = rotate_logs(self._repo_root / "logs")
        eng = self.get_engine_overview()
        res = export_redacted_diagnostic_bundle(
            self._repo_root,
            extra_summary={
                "engine_cards": eng["engine_cards"],
                "vocab_capacity": eng["vocab_capacity"],
                "unknown_unique_types": eng["unknown_summary"]["unique_types"],
                "log_rotation": rotation_res,
            },
        )
        res["log_rotation"] = rotation_res
        return res

    def get_replay_detail(
        self, *, game_id: str, source_file: str = ""
    ) -> ReplayDetailPayload:
        """按 game_id 与可选 source_file 安全提取中文逐回合战报（严防路径穿越）。"""
        gid = str(game_id or "").strip()
        if not gid or not _GAME_ID_RE.match(gid):
            raise ValueError("非法的 game_id 参数（仅允许字母、数字与连字符）")

        logs_dir = (self._repo_root / "logs").resolve()
        src = str(source_file or "").strip()
        preferred_md: list[Path] = []
        if src:
            if (
                "/" in src
                or "\\" in src
                or ".." in src
                or "\x00" in src
                or not _SAFE_FILENAME_RE.match(src)
            ):
                raise ValueError("非法的 source_file 参数（禁止路径穿越）")
            resolved_src = (logs_dir / src).resolve()
            if resolved_src.parent != logs_dir:
                raise ValueError("非法的 source_file 路径（仅限 logs/ 直接子文件）")
            stem = Path(src).stem
            for suffix in ("_zh.md", "_replays_zh.md", "_replays.md"):
                cand = (logs_dir / f"{stem}{suffix}").resolve()
                if cand.parent == logs_dir and cand.is_file():
                    preferred_md.append(cand)

        zh_index = self._build_zh_replay_index()
        candidates: list[Path] = []
        seen: set[Path] = set()
        for p in (*preferred_md, *zh_index.get(gid, [])):
            rp = p.resolve()
            if rp.parent == logs_dir and rp.is_file() and rp not in seen:
                candidates.append(rp)
                seen.add(rp)

        for md_path in candidates:
            try:
                text = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parsed = self._parse_markdown_section(text, gid)
            if parsed is not None:
                board_frames = self.build_replay_board_frames(
                    parsed["steps"], header=parsed["header"]
                )
                return {
                    "ok": True,
                    "game_id": gid,
                    "header": parsed["header"],
                    "meta_line": parsed["meta_line"],
                    "arena_url": parsed["arena_url"],
                    "steps": parsed["steps"],
                    "board_frames": board_frames,
                    "raw_markdown": parsed["raw_markdown"],
                    "found_zh": True,
                }

        return {
            "ok": True,
            "game_id": gid,
            "header": f"对局 {gid}",
            "meta_line": "暂无本地中文战报 Markdown，可通过官网链接查看回放",
            "arena_url": f"https://sv-ai-arena.dev/games/{gid}",
            "steps": [],
            "board_frames": [],
            "raw_markdown": "",
            "found_zh": False,
        }

    # ------------------------------------------------------------------
    # 卡牌与引擎（GET /api/studio/engine & /engine/cards）
    # ------------------------------------------------------------------

    def _serialize_bundle_card(
        self, card: dict[str, Any], id_to_jp: dict[str, str]
    ) -> BundleCardItem:
        cid = safe_int(card.get("card_id"), 0)
        cls_id = safe_int(card.get("class_id"), 0)
        atk_raw = card.get("attack")
        life_raw = card.get("life")
        atk = (
            safe_int(atk_raw, 0)
            if atk_raw is not None and not isinstance(atk_raw, bool)
            else None
        )
        life = (
            safe_int(life_raw, 0)
            if life_raw is not None and not isinstance(life_raw, bool)
            else None
        )
        return {
            "card_id": cid,
            "name": str(card.get("name") or ""),
            "jp_name": id_to_jp.get(str(cid), ""),
            "class_id": cls_id,
            "class_name": CLASS_NAMES_CN.get(
                cls_id, str(card.get("class_name") or "未知")
            ),
            "cost": safe_int(card.get("cost"), 0),
            "card_type": str(card.get("card_type") or ""),
            "attack": atk,
            "life": life,
            "card_set_id": safe_int(card.get("card_set_id"), 0),
            "keywords": [str(k) for k in (card.get("keywords") or [])],
        }

    def get_engine_overview(self) -> EngineOverviewPayload:
        """返回引擎卡池占用、职业分布、Set-10011 新卡列表与未知卡聚合榜。"""
        bundle = self.load_bundle_data()
        cards = bundle["cards"]
        jp_to_id, id_to_jp = self.load_jp_names()
        unknown_cards = self.load_unknown_cards()

        class_counts: Counter[int] = Counter()
        set_counts: Counter[int] = Counter()
        set11: list[BundleCardItem] = []
        for c in cards:
            class_counts[safe_int(c.get("class_id"), 0)] += 1
            sid = safe_int(c.get("card_set_id"), 0)
            set_counts[sid] += 1
            if sid == 10011:
                set11.append(self._serialize_bundle_card(c, id_to_jp))

        set11.sort(key=lambda x: (x["class_id"], x["cost"], x["card_id"]))
        engine_count = len(cards)
        return {
            "ok": True,
            "vocab_capacity": VOCAB_CAPACITY,
            "engine_cards": engine_count,
            "remaining_slots": max(0, VOCAB_CAPACITY - engine_count),
            "usage_ratio": round(engine_count / VOCAB_CAPACITY, 4)
            if VOCAB_CAPACITY
            else 0.0,
            "rules_sha256": bundle["rules_sha256"],
            "bundle_format": bundle["format"],
            "jp_card_names_count": len(jp_to_id),
            "class_distribution": [
                {
                    "class_id": cid,
                    "class_name": CLASS_NAMES_CN.get(cid, str(cid)),
                    "count": cnt,
                }
                for cid, cnt in sorted(class_counts.items())
            ],
            "set_distribution": [
                {"card_set_id": sid, "count": cnt}
                for sid, cnt in sorted(set_counts.items())
            ],
            "set_10011_cards": set11,
            "unknown_summary": {
                "unique_types": len(unknown_cards),
                "total_occurrences": sum(u["count"] for u in unknown_cards),
            },
            "unknown_cards": unknown_cards,
        }

    def search_engine_cards(
        self,
        *,
        q: str = "",
        class_id: str = "",
        set_id: str = "",
        limit: str | int = 80,
    ) -> EngineCardsPayload:
        """按关键词、职业、卡包筛选引擎卡池。"""
        q_norm = str(q or "").strip().lower()
        cls_filter: int | None = None
        if str(class_id or "").strip() != "":
            try:
                cls_filter = int(str(class_id).strip())
            except ValueError as exc:
                raise ValueError("class_id 必须为整数") from exc
        set_filter: int | None = None
        if str(set_id or "").strip() != "":
            try:
                set_filter = int(str(set_id).strip())
            except ValueError as exc:
                raise ValueError("set_id 必须为整数") from exc
        try:
            lim = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit 必须为整数") from exc
        lim = max(1, min(500, lim))

        bundle = self.load_bundle_data()
        _, id_to_jp = self.load_jp_names()

        matched: list[BundleCardItem] = []
        for c in bundle["cards"]:
            cid = safe_int(c.get("card_id"), 0)
            c_cls = safe_int(c.get("class_id"), 0)
            c_set = safe_int(c.get("card_set_id"), 0)
            if cls_filter is not None and c_cls != cls_filter:
                continue
            if set_filter is not None and c_set != set_filter:
                continue
            jp_name = id_to_jp.get(str(cid), "")
            if q_norm:
                name_cn = str(c.get("name") or "")
                kws = " ".join(str(k) for k in (c.get("keywords") or []))
                hay = f"{cid} {name_cn} {jp_name} {kws}".lower()
                if q_norm not in hay:
                    continue
            matched.append(self._serialize_bundle_card(c, id_to_jp))

        matched.sort(key=lambda x: (x["cost"], x["class_id"], x["card_id"]))
        return {
            "ok": True,
            "total_matched": len(matched),
            "cards": matched[:lim],
        }

    # ------------------------------------------------------------------
    # 总览与项目进度（GET /api/studio/overview）
    # ------------------------------------------------------------------

    def build_overview(
        self,
        *,
        allow_network: bool,
        allow_rated: bool,
        drill_runs: int,
    ) -> OverviewPayload:
        """聚合全仓真实磁盘数据，生成总览阶段条、KPI 与上线前检查清单。"""
        bundle = self.load_bundle_data()
        engine_cards = len(bundle["cards"])
        set11_count = sum(
            1 for c in bundle["cards"] if safe_int(c.get("card_set_id"), 0) == 10011
        )
        models_res = self.get_models()
        msum = models_res["summary"]
        passed_models = msum["passed"]
        total_model_dirs = msum["passed"] + msum["protected"]

        aces, metas, _ = self.load_deck_catalog()
        jp_to_id, _ = self.load_jp_names()
        unknown_cards = self.load_unknown_cards()
        unknown_types = len(unknown_cards)
        unknown_occ = sum(u["count"] for u in unknown_cards)

        live_scan = self.scan_live_games()
        live_games: list[ReplayItem] = live_scan["games"]
        live_total = len(live_games)
        live_wins = sum(1 for g in live_games if g["result"] == "WIN")
        live_winrate = round(live_wins / live_total, 4) if live_total else 0.0

        ps_games = [g for g in live_games if g["routed_model"] == "pure_search"]
        ps_wins = sum(1 for g in ps_games if g["result"] == "WIN")
        ps_winrate = round(ps_wins / len(ps_games), 4) if ps_games else 0.0

        fb_totals = live_scan["fallback_totals"]
        choice_defaulted = safe_int(fb_totals.get("choice_level_defaulted"), 0)
        mull_default_first = safe_int(fb_totals.get("mulligan_default_first"), 0)
        live20_mull = sum(
            g["mull_fallbacks"]
            for g in live_games
            if "live20" in g["source_file"]
        )

        git_branch, git_head = self.get_git_info()
        data_isolated = self.is_data_isolated_from_git()

        stage_bar: list[StageItem] = [
            {
                "code": "P0",
                "title": "底层引擎与卡池",
                "status": "done" if engine_cards >= 900 else "active",
                "status_label": "已完成" if engine_cards >= 900 else "补全中",
                "detail": f"Rust 引擎已装载 {engine_cards}/{VOCAB_CAPACITY} 张卡（含 Set-10011 新卡 {set11_count} 张，余 {VOCAB_CAPACITY - engine_cards} 槽）",
            },
            {
                "code": "P1",
                "title": "模型训练与门禁",
                "status": "done" if passed_models >= 1 else "active",
                "status_label": "已完成" if passed_models >= 1 else "训练中",
                "detail": f"已过门禁 {passed_models} 套 / 纯搜保护 {msum['protected']} 套 / 陪练网 {msum['sparring']} 套 / 归档 {msum['rejected_archived']} 套",
            },
            {
                "code": "P2",
                "title": "AiRENA 实盘验证",
                "status": "active" if live_total > 0 else "pending",
                "status_label": "进行中" if live_total > 0 else "待启动",
                "detail": f"累计实盘 {live_total} 局（{live_wins} 胜，总胜率 {live_winrate * 100:.1f}%，纯搜胜率 {ps_winrate * 100:.1f}%）",
            },
            {
                "code": "P3",
                "title": "持续优化与调优",
                "status": "pending",
                "status_label": "规划中",
                "detail": f"待收敛 choice_level_defaulted={choice_defaulted} 次与 {unknown_types} 种实战未知卡/纹章",
            },
        ]

        checklist: list[ChecklistItem] = [
            {
                "id": "engine_vocab",
                "title": "引擎卡池与词表槽位",
                "metric": f"{engine_cards} / {VOCAB_CAPACITY}",
                "status": "done" if engine_cards > 0 else "blocked",
                "status_label": "已就绪" if engine_cards > 0 else "缺失",
                "detail": f"Set-10011 已收录 {set11_count} 张，剩余可用槽位 {VOCAB_CAPACITY - engine_cards} 个，距离 {VOCAB_CAPACITY} 词表上限安全。",
            },
            {
                "id": "model_gate",
                "title": "门禁过审 ONNX 模型",
                "metric": f"{passed_models} / {total_model_dirs} 套",
                "status": (
                    "done"
                    if passed_models >= 8
                    else ("partial" if passed_models > 0 else "pending")
                ),
                "status_label": (
                    "已通关"
                    if passed_models >= 8
                    else ("部分过审" if passed_models > 0 else "待训练")
                ),
                "detail": f"过审 {passed_models} 套可直接挂载 NetServer；{msum['protected']} 套未过门禁目录及 {msum['rejected_archived']} 套归档自动退回纯搜索保护。",
            },
            {
                "id": "choice_level_defaulted",
                "title": "多层选择桥接（choice_level_defaulted）",
                "metric": f"{choice_defaulted} 次默认回退",
                "status": (
                    "blocked"
                    if choice_defaulted >= 10
                    else ("partial" if choice_defaulted > 0 else "done")
                ),
                "status_label": (
                    "重点待修"
                    if choice_defaulted >= 10
                    else ("少量回退" if choice_defaulted > 0 else "零回退")
                ),
                "detail": f"实盘日志累计触发 choice_level_defaulted {choice_defaulted} 次（主要集中在人偶鱼等含多层选目标的卡牌），需持续收紧映射。",
            },
            {
                "id": "mulligan_bitmask",
                "title": "开局换牌位掩码（mulligan_default_first）",
                "metric": f"历史 {mull_default_first} 次 / 近批 {live20_mull} 次",
                "status": "done" if live20_mull == 0 else "partial",
                "status_label": "已修复" if live20_mull == 0 else "需核查",
                "detail": f"全量日志中早期批次记录 {mull_default_first} 次换牌默认回退，最新 20 局批量实盘已降至 {live20_mull} 次。",
            },
            {
                "id": "unknown_cards",
                "title": "实战未知卡与纹章补全",
                "metric": f"{unknown_types} 种 / {unknown_occ} 次",
                "status": "partial" if unknown_types > 0 else "done",
                "status_label": "待增量补齐" if unknown_types > 0 else "全覆盖",
                "detail": f"日文名映射已覆盖 {len(jp_to_id)} 条；聚合遥测仍观测到 {unknown_types} 种未知卡/纹章，已通过安全占位继续对局。",
            },
            {
                "id": "airena_safety_locks",
                "title": "AiRENA 三级安全锁与演练门禁",
                "metric": f"演练 {drill_runs} 次 · {'联网已开' if allow_network else '离线安全'}",
                "status": "done" if drill_runs > 0 else "waiting",
                "status_label": "已演练" if drill_runs > 0 else "待演练",
                "detail": f"联网锁={'开' if allow_network else '关'}，排位锁={'开' if allow_rated else '关'}，API Key 仅驻内存不落盘，推荐先跑一次离线故障演练。",
            },
        ]

        return {
            "ok": True,
            "project": {
                "name": "SVWB Studio",
                "version": self.read_project_version(),
                "engine_cards": engine_cards,
                "vocab_capacity": VOCAB_CAPACITY,
                "git_branch": git_branch,
                "git_head": git_head,
                "data_isolated_from_git": data_isolated,
                "data_dir": str((self._repo_root / "runs").as_posix()),
            },
            "stage_bar": stage_bar,
            "hero": {
                "badge": f"Season 11 · {engine_cards}/{VOCAB_CAPACITY} 卡池 · {passed_models} 套过审模型",
                "headline": "SVWB Studio 本地指挥台与 AiRENA 演练中心",
                "summary": (
                    f"已完成 {live_total} 局实盘验证（总胜率 {live_winrate * 100:.1f}%，纯搜索基线 {ps_winrate * 100:.1f}%），"
                    f"覆盖 {len(aces)} 套王牌与 {len(metas)} 套主流构筑，内置三级安全锁与全链路故障注入演练。"
                ),
                "footnote": (
                    f"分支 {git_branch} @ {git_head} · 运行数据{'已' if data_isolated else '未'}与 Git 隔离 · "
                    f"未知卡 {unknown_types} 种 · 日文名映射 {len(jp_to_id)} 条"
                ),
            },
            "kpis": {
                "passed_models": passed_models,
                "total_model_dirs": total_model_dirs,
                "ace_decks": len(aces),
                "meta_decks": len(metas),
                "engine_cards": engine_cards,
                "vocab_capacity": VOCAB_CAPACITY,
                "live_total_games": live_total,
                "live_wins": live_wins,
                "live_winrate": live_winrate,
                "pure_search_winrate": ps_winrate,
                "unknown_card_types": unknown_types,
                "jp_card_names": len(jp_to_id),
            },
            "checklist": checklist,
        }
