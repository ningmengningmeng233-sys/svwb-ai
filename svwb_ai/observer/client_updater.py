"""多端客户端自动发现（Steam / Epic / 国服高清 .o 直启）、GameAssembly.dll SHA-256 体检、日志轮转与脱敏诊断包导出。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import zipfile

from svwb_ai.arena.transport import redact_secrets

DEFAULT_MAX_LOG_FILES = 10
DEFAULT_MAX_LOG_TOTAL_BYTES = 50 * 1024 * 1024  # 50 MB

_STEAM_VDF_PATH_RE = re.compile(r'"path"\s+"([^"]+)"', re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_USER_PATH_SLASH_RE = re.compile(r"([A-Za-z]:[\\/]+Users[\\/]+)([^\\/\r\n\"']+?)(?=[\\/])", re.IGNORECASE)
_WIN_USER_PATH_TAIL_RE = re.compile(r"([A-Za-z]:[\\/]+Users[\\/]+)([^\\/\s\"']+)", re.IGNORECASE)
_UNIX_USER_PATH_RE = re.compile(r"(/(?:home|Users)/)([^/\s\"']+)")
_PROXY_URL_RE = re.compile(
    r"(?i)(?:https?|socks4a?|socks5h?)://(?:[^\s/@\"']+?(?::[^\s/@\"']+?)?@)?"
    r"(?:\[::1\]|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|localhost|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"[a-z0-9-]+\.(?:local|lan))(?::\d+)?"
)
_AUTH_SCHEME_RE = re.compile(
    r'(?i)(["\']?\bauthorization\b["\']?\s*[:=]\s*["\']?(?:Bearer|Basic|Token)\s+)([^\s"\',;}\]]+)'
)
_STANDALONE_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._\-~+/]{8,}=*)")
_TOKEN_KV_RE = re.compile(
    r'(?i)(["\']?\b(?:api[_-]?key|room[_-]?key|authorization|x-brain-token|x-studio-csrf|token|password|secret)\b["\']?\s*[:=]\s*["\']?)(?!(?:Bearer|Basic|Token)\s+\*\*\*REDACTED\*\*\*)([^\s"\',;}\]]+)'
)


class LogRedactor:
    """面向公开诊断包导出与日志输出的统一敏感信息脱敏器。"""

    @staticmethod
    def redact(text: str, extra_secrets: Sequence[str] = ()) -> str:
        cleaned = redact_secrets(str(text or ""))
        for sec in extra_secrets:
            if sec and sec in cleaned:
                cleaned = cleaned.replace(sec, "***REDACTED***")
        cleaned = _EMAIL_RE.sub("<EMAIL_REDACTED>", cleaned)
        cleaned = _WIN_USER_PATH_SLASH_RE.sub(r"\1<USER>", cleaned)
        cleaned = _WIN_USER_PATH_TAIL_RE.sub(r"\1<USER>", cleaned)
        cleaned = _UNIX_USER_PATH_RE.sub(r"\1<USER>", cleaned)
        cleaned = _PROXY_URL_RE.sub("<LOCAL_PROXY_REDACTED>", cleaned)
        cleaned = _AUTH_SCHEME_RE.sub(r"\1***REDACTED***", cleaned)
        cleaned = _STANDALONE_BEARER_RE.sub(r"\1***REDACTED***", cleaned)
        cleaned = _TOKEN_KV_RE.sub(r"\1***REDACTED***", cleaned)
        return cleaned


@dataclass(frozen=True)
class DiscoveredClient:
    """单个被发现的游戏客户端安装目录与 GameAssembly.dll 体检结果。"""

    client_type: str  # "steam" | "epic" | "cn_direct" | "mumu"
    label_cn: str
    install_dir: str
    executable_path: str
    direct_launch_supported: bool
    game_assembly_path: str
    game_assembly_sha256: str
    profile_status: str  # "matched" | "updated_version_warning" | "unverified" | "missing_assembly"
    note_cn: str

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        d = asdict(self)
        if redact:
            for k in ("install_dir", "executable_path", "game_assembly_path", "note_cn"):
                d[k] = LogRedactor.redact(str(d[k]))
        return d


def compute_file_sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """流式计算大文件（如 GameAssembly.dll）SHA-256，低内存占用。"""
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def is_valid_pe_file(path: Path) -> bool:
    """校验文件是否具备合法 Windows PE（MZ）头，支持国服 `.o` 伪装 PE 直启检测。"""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as fh:
            return fh.read(2) == b"MZ"
    except OSError:
        return False


def parse_steam_library_folders(vdf_path: Path) -> list[Path]:
    """解析 Steam `libraryfolders.vdf` 返回全部库目录路径。"""
    p = Path(vdf_path)
    if not p.is_file():
        return []
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    libs: list[Path] = []
    seen: set[str] = set()
    for m in _STEAM_VDF_PATH_RE.finditer(txt):
        raw_p = m.group(1).replace("\\\\", "\\").strip()
        if raw_p:
            norm = str(Path(raw_p))
            if norm.lower() not in seen:
                seen.add(norm.lower())
                libs.append(Path(raw_p))
    return libs


def parse_epic_manifests(manifests_dir: Path) -> list[Path]:
    """解析 Epic Games Launcher `Manifests/*.item` JSON 定位影之诗安装路径。"""
    d = Path(manifests_dir)
    if not d.is_dir():
        return []
    found: list[Path] = []
    for item in sorted(d.glob("*.item")):
        try:
            obj = json.loads(item.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(obj, Mapping):
            continue
        name = str(obj.get("DisplayName") or obj.get("AppName") or "").lower()
        loc = str(obj.get("InstallLocation") or "").strip()
        if loc and ("shadowverse" in name or "worlds beyond" in name or "svwb" in name):
            found.append(Path(loc))
    return found


def _load_known_assembly_hashes(schema_path: Path) -> set[str]:
    if not schema_path.is_file():
        return set()
    try:
        raw = json.loads(schema_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return set()
    hashes: set[str] = set()
    if isinstance(raw, Mapping):
        for h in raw.get("known_game_assembly_sha256") or ():
            if str(h).strip():
                hashes.add(str(h).strip().lower())
        profiles = raw.get("profiles")
        if isinstance(profiles, Mapping):
            for prof in profiles.values():
                if isinstance(prof, Mapping):
                    h_single = str(prof.get("game_assembly_sha256") or "").strip().lower()
                    if h_single:
                        hashes.add(h_single)
                    for h in prof.get("known_game_assembly_sha256") or ():
                        if str(h).strip():
                            hashes.add(str(h).strip().lower())
    return hashes


def _inspect_install_dir(
    *,
    client_type: str,
    label_cn: str,
    install_dir: Path,
    exe_candidates: Sequence[str],
    known_hashes: set[str],
) -> DiscoveredClient | None:
    if not install_dir.is_dir() or install_dir.is_symlink():
        return None
    exe_path: Path | None = None
    for name in exe_candidates:
        cand = install_dir / name
        if cand.is_file() and not cand.is_symlink():
            exe_path = cand
            break
    if exe_path is None:
        return None

    direct_ok = is_valid_pe_file(exe_path)
    ga = install_dir / "GameAssembly.dll"
    if not (ga.is_file() and not ga.is_symlink()):
        ga_alt = install_dir / "Game" / "GameAssembly.dll"
        if ga_alt.is_file() and not ga_alt.is_symlink():
            ga = ga_alt

    ga_valid = ga.is_file() and not ga.is_symlink()
    sha = compute_file_sha256(ga) if ga_valid else ""
    if not sha:
        status = "missing_assembly"
        note = "已找到客户端入口，但未检测到 GameAssembly.dll（可能为启动器外壳或安卓模拟器渲染目录）"
    elif known_hashes:
        if sha.lower() in known_hashes:
            status = "matched"
            note = "GameAssembly.dll SHA-256 与当前反射配置完全一致"
        else:
            status = "updated_version_warning"
            note = "检测到新版本 GameAssembly.dll（动态 IL2CPP 反射可自动适配，建议复核偏移与卡池）"
    else:
        status = "unverified"
        note = "已计算 GameAssembly.dll SHA-256（动态自反射模式就绪）"

    return DiscoveredClient(
        client_type=client_type,
        label_cn=label_cn,
        install_dir=str(install_dir),
        executable_path=str(exe_path),
        direct_launch_supported=direct_ok,
        game_assembly_path=str(ga) if ga_valid else "",
        game_assembly_sha256=sha,
        profile_status=status,
        note_cn=note,
    )


def discover_all_clients(
    *,
    repo_root: Path | None = None,
    steam_vdf_paths: Sequence[Path] | None = None,
    epic_manifest_dirs: Sequence[Path] | None = None,
    cn_search_dirs: Sequence[Path] | None = None,
) -> list[DiscoveredClient]:
    """自动发现本机 Steam / Epic / 国服高清 `.o` 直启 / MuMu 客户端并体检 GameAssembly.dll。"""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    known_hashes = _load_known_assembly_hashes(root / "data" / "il2cpp_schema.json")

    found: list[DiscoveredClient] = []
    seen_dirs: set[str] = set()

    def _add(item: DiscoveredClient | None) -> None:
        if item is None:
            return
        k = item.install_dir.lower()
        if k not in seen_dirs:
            seen_dirs.add(k)
            found.append(item)

    # 1. Steam
    default_vdfs = list(steam_vdf_paths) if steam_vdf_paths is not None else [
        Path(r"C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf"),
        Path(r"C:\Program Files\Steam\steamapps\libraryfolders.vdf"),
        Path(r"D:\SteamLibrary\steamapps\libraryfolders.vdf"),
        Path(r"E:\SteamLibrary\steamapps\libraryfolders.vdf"),
    ]
    for vdf in default_vdfs:
        for lib in parse_steam_library_folders(vdf):
            for folder_name in ("Shadowverse Worlds Beyond", "ShadowverseWB"):
                _add(
                    _inspect_install_dir(
                        client_type="steam",
                        label_cn="Steam 国际服",
                        install_dir=lib / "steamapps" / "common" / folder_name,
                        exe_candidates=("ShadowverseWB.exe",),
                        known_hashes=known_hashes,
                    )
                )

    # 2. Epic Games
    default_epics = list(epic_manifest_dirs) if epic_manifest_dirs is not None else [
        Path(r"C:\ProgramData\Epic\EpicGamesLauncher\Data\Manifests"),
    ]
    for mdir in default_epics:
        for inst in parse_epic_manifests(mdir):
            _add(
                _inspect_install_dir(
                    client_type="epic",
                    label_cn="Epic Games 国际服",
                    install_dir=inst,
                    exe_candidates=("ShadowverseWB.exe",),
                    known_hashes=known_hashes,
                )
            )

    # 3. 国服高清直启（支持 `.o` 伪装 PE 主程序与 MuMu 高清版）
    default_cn = list(cn_search_dirs) if cn_search_dirs is not None else [
        Path(r"C:\Program Files\NetEase\ShadowverseWB"),
        Path(r"D:\Program Files\NetEase\ShadowverseWB"),
        Path(r"D:\Games\ShadowverseWB"),
        Path(r"C:\Program Files\Netease\MuMuPlayer-12.0\shell"),
    ]
    for cdir in default_cn:
        _add(
            _inspect_install_dir(
                client_type="cn_direct",
                label_cn="国服高清直启（支持 .o PE）",
                install_dir=cdir,
                exe_candidates=("ShadowverseWB.o", "ShadowverseWB.exe", "MuMu模拟器x影之诗高清版.exe"),
                known_hashes=known_hashes,
            )
        )

    return found


def inspect_log_budget(
    logs_dir: Path,
    *,
    max_files: int = DEFAULT_MAX_LOG_FILES,
    max_total_bytes: int = DEFAULT_MAX_LOG_TOTAL_BYTES,
) -> dict[str, Any]:
    """统计日志目录占用，不执行删除操作。"""
    d = Path(logs_dir)
    if not d.is_dir():
        return {
            "exists": False,
            "file_count": 0,
            "total_bytes": 0,
            "total_mb": 0.0,
            "max_files": int(max_files),
            "max_total_mb": round(max_total_bytes / (1024.0 * 1024.0), 1),
            "over_budget": False,
        }
    files = [
        p
        for p in d.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".log", ".jsonl", ".txt")
    ]
    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "exists": True,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "max_files": int(max_files),
        "max_total_mb": round(max_total_bytes / (1024.0 * 1024.0), 1),
        "over_budget": len(files) > int(max_files) or total_bytes > int(max_total_bytes),
    }


def rotate_logs(
    logs_dir: Path,
    *,
    max_files: int = DEFAULT_MAX_LOG_FILES,
    max_total_bytes: int = DEFAULT_MAX_LOG_TOTAL_BYTES,
    protected_names: Sequence[str] = ("studio_history.jsonl", "arena_unknown_cards.jsonl"),
) -> dict[str, Any]:
    """按数量（<=10）与总容量（<=50MB）上限自动轮转清理最旧日志（仅限 logs_dir 直接非符号链接文件）。"""
    d = Path(logs_dir).resolve()
    if not d.is_dir():
        return {"removed": [], "remaining_files": 0, "remaining_bytes": 0}
    prot = {n.lower() for n in protected_names}
    candidates: list[tuple[int, int, Path]] = []
    protected_files: list[tuple[int, Path]] = []

    for p in d.iterdir():
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() not in (".log", ".jsonl", ".txt"):
            continue
        st = p.stat()
        if p.name.lower() in prot:
            protected_files.append((st.st_size, p))
        else:
            candidates.append((st.st_mtime_ns, st.st_size, p))

    # 最旧在前，优先淘汰
    candidates.sort(key=lambda item: (item[0], item[2].name))
    total_files = len(candidates) + len(protected_files)
    total_bytes = sum(s for _, s, _ in candidates) + sum(s for s, _ in protected_files)
    removed: list[str] = []

    idx = 0
    while idx < len(candidates) and (total_files > max_files or total_bytes > max_total_bytes):
        _mt, sz, path_obj = candidates[idx]
        idx += 1
        try:
            path_obj.unlink()
            removed.append(path_obj.name)
            total_files -= 1
            total_bytes -= sz
        except OSError:
            continue

    return {
        "removed": removed,
        "remaining_files": total_files,
        "remaining_bytes": max(0, total_bytes),
    }


def export_redacted_diagnostic_bundle(
    repo_root: Path,
    *,
    out_dir: Path | None = None,
    clients: Sequence[DiscoveredClient] | None = None,
    extra_summary: Mapping[str, Any] | None = None,
    max_tail_bytes_per_log: int = 32 * 1024,
) -> dict[str, Any]:
    """生成全量脱敏诊断压缩包（不含任何 API Key / 邮箱 / 用户名路径 / 本机代理地址）。"""
    root = Path(repo_root).resolve()
    target_dir = Path(out_dir).resolve() if out_dir is not None else (root / "runs" / "diagnostics")
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    zip_name = f"svwb_diag_redacted_{stamp}.zip"
    zip_path = target_dir / zip_name

    client_list = list(clients) if clients is not None else discover_all_clients(repo_root=root)
    logs_dir = root / "logs"
    log_stats = inspect_log_budget(logs_dir)

    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "platform": os.name,
        "clients": [c.to_dict(redact=True) for c in client_list],
        "log_budget": log_stats,
        "extra": json.loads(LogRedactor.redact(json.dumps(dict(extra_summary or {}), ensure_ascii=False))),
    }

    included_files: list[str] = ["diagnostic_summary.json"]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostic_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

        todo_md = logs_dir / "unknown_cards_todo.md"
        if todo_md.is_file() and not todo_md.is_symlink():
            with todo_md.open("rb") as fh:
                raw_todo = fh.read(256 * 1024).decode("utf-8", errors="replace")
            zf.writestr("unknown_cards_todo.md", LogRedactor.redact(raw_todo))
            included_files.append("unknown_cards_todo.md")

        if logs_dir.is_dir():
            log_files = sorted(
                (p for p in logs_dir.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".log", ".jsonl")),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )[:6]
            tail_cap = max(1, int(max_tail_bytes_per_log))
            for lf in log_files:
                try:
                    with lf.open("rb") as fh:
                        fh.seek(0, os.SEEK_END)
                        file_size = fh.tell()
                        fh.seek(max(0, file_size - tail_cap))
                        tail_bytes = fh.read(tail_cap)
                    tail = tail_bytes.decode("utf-8", errors="replace")
                    zf.writestr(f"logs_tail/{lf.name}", LogRedactor.redact(tail))
                    included_files.append(f"logs_tail/{lf.name}")
                except OSError:
                    continue

    return {
        "ok": True,
        "filename": zip_name,
        "size_bytes": zip_path.stat().st_size,
        "included_files": included_files,
        "redacted": True,
        "message_cn": f"已生成全量脱敏诊断包 {zip_name}（含 {len(included_files)} 项检查记录）",
    }
