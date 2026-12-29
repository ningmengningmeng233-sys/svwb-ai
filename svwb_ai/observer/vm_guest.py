"""MuMu 12 安卓模拟器零驱动外部只读 Guest 内存读取器（x86_64 四级页表 + FNV-1a + Poisson 簇显著性）。

纯外部只读架构（零内核驱动、零 Root/ADB 注入、零修改模拟器文件）：
1. 枚举宿主机 `MuMuVMMHeadless.exe` / `MuMuNxDevice.exe` 大块内存（兼容 `MEM_PRIVATE | MEM_MAPPED`，`size >= 64 MB`），以最大主 RAM 块锚定 `GPA 0`；
2. 在 Guest 物理内存中扫描自洽 x86_64 PML4 页表根（校验保留位与非呈现非零项比例），按内核半区 FNV-1a 指纹聚类并执行 Bonferroni-Poisson 显著性检验；
3. 支持 4KB / 2MB 大页 / 1GB 巨页的四级页表翻译，配合线程安全 `RLock`、短帧 TTL（默认 50ms）64KB 块缓存与 999ms TLB 单条目直读金丝雀淘汰；
4. 实现标准 `MemoryBackend` 接口，无缝对接 `DynamicIl2CppReader` 与 `Il2CppInspector`。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Mapping, Sequence

from svwb_ai.observer.il2cpp_readonly import MemoryBackend

_PAGE_SIZE = 4096
_PAGE_MASK = ~0xFFF
_PTE_PRESENT = 1 << 0
_PTE_PS = 1 << 7  # 2MB / 1GB 大页标志位
_PHYS_ADDR_MASK = 0x000FFFFFFFFFF000
_RESERVED_HIGH_BITS_MASK = 0x000F000000000000  # x86_64 bits 48..51 must be 0
_MIN_PRIMARY_HVA_BYTES = 64 * 1024 * 1024  # 64 MB
_DEFAULT_CHUNK_CACHE_SIZE = 64 * 1024  # 64 KB
_DEFAULT_CHUNK_TTL_MS = 50.0  # 帧级短 TTL，防止实机读盘冻结首帧
_DEFAULT_TLB_TTL_MS = 999.0
_FNV1A_OFFSET_BASIS = 0xCBF29CE484222325
_FNV1A_PRIME = 0x100000001B3

MUMU_ANDROID_PROCESS_NAMES: tuple[str, ...] = (
    "MuMuVMMHeadless.exe",
    "MuMuNxDevice.exe",
    "MuMuPlayer.exe",
)

DEFAULT_VM_OFFSETS: dict[str, Any] = {
    "version": 1,
    "min_primary_hva_mb": 64,
    "life_min": 0,
    "life_max": 99,
    "deck_count_min": 0,
    "deck_count_max": 60,
    "ptr_size": 8,
    "il2cpp_class_name_offset": 0x10,
    "il2cpp_class_parent_offset": 0x58,
    "il2cpp_class_fields_offset": 0x80,
    "il2cpp_field_info_size": 0x20,
}


def load_vm_guest_offsets(path: str | Path | None = None) -> dict[str, Any]:
    """加载单源 VM 偏移配置 JSON（缺省或不存在时返回内置安全默认值）。"""
    merged = dict(DEFAULT_VM_OFFSETS)
    if path is None:
        return merged
    p = Path(path)
    if not p.is_file():
        return merged
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        merged.update(raw)
    return merged


def fnv1a_64(data: bytes) -> int:
    """计算 64 位 FNV-1a 哈希，用于内核页表半区指纹聚类。"""
    h = _FNV1A_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * _FNV1A_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def poisson_upper_tail_pvalue(observed_k: int, expected_lambda: float) -> float:
    """计算泊松分布上尾概率 P(X >= k | lambda)，用于簇命中显著性检验。"""
    k = int(observed_k)
    lam = float(expected_lambda)
    if k <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    if lam < 700.0:
        term = math.exp(-lam)
        cdf = term
        for i in range(1, k):
            term *= lam / float(i)
            cdf += term
        return max(0.0, min(1.0, 1.0 - cdf))
    z = (float(k) - 0.5 - lam) / math.sqrt(lam)
    return max(0.0, min(1.0, 0.5 * math.erfc(z / math.sqrt(2.0))))


def bonferroni_poisson_significant(
    observed_k: int,
    expected_lambda: float,
    num_hypotheses: int,
    *,
    alpha: float = 0.01,
) -> tuple[bool, float]:
    """执行 Bonferroni 校正的泊松显著性检验，返回 `(is_significant, adjusted_p)`。"""
    raw_p = poisson_upper_tail_pvalue(observed_k, expected_lambda)
    adj_p = min(1.0, raw_p * max(1, int(num_hypotheses)))
    return bool(adj_p < float(alpha)), adj_p


@dataclass(frozen=True, slots=True)
class GuestRamSegment:
    """Guest 物理地址段到宿主机 HVA 的映射条目。"""

    gpa_start: int
    hva_start: int
    size: int

    @property
    def gpa_end(self) -> int:
        return self.gpa_start + self.size


@dataclass(frozen=True, slots=True)
class Pml4Candidate:
    """扫描发现的候选 x86_64 PML4 页表根及其显著性评分。"""

    cr3_gpa: int
    kernel_cluster_hash: int
    user_entries: int
    kernel_entries: int
    cluster_size: int
    bonferroni_p: float
    significant: bool


@dataclass(slots=True)
class _TlbEntry:
    gva_page: int
    gpa_page: int
    page_size: int
    pte_gpa: int
    pte_canary: int
    expires_at_ms: float


def find_primary_guest_ram_segments(
    host_ranges: Sequence[tuple[int, int]],
    *,
    min_primary_bytes: int = _MIN_PRIMARY_HVA_BYTES,
) -> list[GuestRamSegment]:
    """筛选满足 `size >= min_primary_bytes`（默认 64 MB）的宿主机 Guest RAM 主块。

    始终以体积最大的主 RAM 块锚定 `GPA 0`（防止宿主机低地址显存/JIT 缓冲挤占 `GPA 0` 导致全盘物理偏移）。
    """
    large = [(int(base), int(sz)) for base, sz in host_ranges if int(sz) >= int(min_primary_bytes)]
    if not large:
        return []
    # 按体积降序排列：最大主内存块恒定落在 GPA 0，其余大块按高物理段顺序衔接
    large.sort(key=lambda item: (-item[1], item[0]))
    primary = large[:4]
    segments: list[GuestRamSegment] = []
    gpa_cursor = 0
    for hva, sz in primary:
        segments.append(GuestRamSegment(gpa_start=gpa_cursor, hva_start=hva, size=sz))
        gpa_cursor += sz
    return segments


class GuestPhysicalMemory:
    """线程安全、带短帧 TTL（默认 50ms）的 64KB 块 LRU 缓存 Guest 物理内存读取器。"""

    def __init__(
        self,
        host_backend: MemoryBackend,
        segments: Sequence[GuestRamSegment],
        *,
        chunk_size: int = _DEFAULT_CHUNK_CACHE_SIZE,
        max_cached_chunks: int = 512,
        cache_ttl_ms: float = _DEFAULT_CHUNK_TTL_MS,
        clock_ms_fn: Any = None,
    ) -> None:
        self.host_backend = host_backend
        self.segments = list(segments)
        self.chunk_size = max(_PAGE_SIZE, int(chunk_size))
        self.max_cached_chunks = max(16, int(max_cached_chunks))
        self.cache_ttl_ms = max(0.0, float(cache_ttl_ms))
        self._clock_ms = clock_ms_fn or (lambda: time.monotonic() * 1000.0)
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, tuple[bytes, float]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def gpa_to_hva(self, gpa: int) -> tuple[int, int] | None:
        """将 Guest 物理地址转为 `(hva, remaining_bytes_in_segment)`。"""
        for seg in self.segments:
            if seg.gpa_start <= gpa < seg.gpa_end:
                off = gpa - seg.gpa_start
                return seg.hva_start + off, seg.size - off
        return None

    def total_ram_bytes(self) -> int:
        return sum(seg.size for seg in self.segments)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _read_chunk(self, chunk_gpa: int, *, bypass_cache: bool = False) -> bytes | None:
        now_ms = float(self._clock_ms())
        if not bypass_cache and self.cache_ttl_ms > 0.0:
            with self._lock:
                hit = self._cache.get(chunk_gpa)
                if hit is not None:
                    raw_cached, exp_ms = hit
                    if now_ms < exp_ms:
                        self.cache_hits += 1
                        self._cache.move_to_end(chunk_gpa)
                        return raw_cached
                    self._cache.pop(chunk_gpa, None)

        mapped = self.gpa_to_hva(chunk_gpa)
        if mapped is None:
            return None
        hva, avail = mapped
        ln = min(self.chunk_size, avail)
        raw = self.host_backend.read_mem(hva, ln)
        if raw is None:
            return None

        with self._lock:
            self.cache_misses += 1
            if not bypass_cache and self.cache_ttl_ms > 0.0:
                self._cache[chunk_gpa] = (raw, now_ms + self.cache_ttl_ms)
                self._cache.move_to_end(chunk_gpa)
                while len(self._cache) > self.max_cached_chunks:
                    self._cache.popitem(last=False)
        return raw

    def read_gpa(self, gpa: int, size: int, *, bypass_cache: bool = False) -> bytes | None:
        if gpa < 0 or size < 0:
            return None
        if size == 0:
            return b""
        if bypass_cache:
            # 直读宿主机物理内存（用于 999ms TLB 金丝雀复核，绝对不读旧块缓存）
            out_direct = bytearray()
            cur = int(gpa)
            rem = int(size)
            while rem > 0:
                mapped = self.gpa_to_hva(cur)
                if mapped is None:
                    return None
                hva, avail = mapped
                take = min(rem, avail)
                raw = self.host_backend.read_mem(hva, take)
                if raw is None or len(raw) != take:
                    return None
                out_direct.extend(raw)
                cur += take
                rem -= take
            return bytes(out_direct)

        out = bytearray()
        cur = int(gpa)
        rem = int(size)
        while rem > 0:
            c_base = (cur // self.chunk_size) * self.chunk_size
            c_off = cur - c_base
            chunk = self._read_chunk(c_base, bypass_cache=False)
            if chunk is None or c_off >= len(chunk):
                return None
            take = min(rem, len(chunk) - c_off)
            out.extend(chunk[c_off : c_off + take])
            cur += take
            rem -= take
        return bytes(out)

    def read_u64_gpa(self, gpa: int, *, bypass_cache: bool = False) -> int | None:
        raw = self.read_gpa(gpa, 8, bypass_cache=bypass_cache)
        if raw is None or len(raw) != 8:
            return None
        return struct.unpack("<Q", raw)[0]


def discover_pml4_candidates(
    guest_ram: GuestPhysicalMemory,
    *,
    max_scan_bytes: int = 128 * 1024 * 1024,
    alpha: float = 0.01,
) -> list[Pml4Candidate]:
    """扫描 Guest 物理页，结合保留位/非呈现项校验、内核半区 FNV-1a 聚类与 Bonferroni-Poisson 识别合法 PML4 根。"""
    max_ram = guest_ram.total_ram_bytes()
    if max_ram < _PAGE_SIZE:
        return []
    scan_limit = min(max_ram, max(_PAGE_SIZE, int(max_scan_bytes)))
    raw_hits: list[tuple[int, int, int, int]] = []

    total_pages = scan_limit // _PAGE_SIZE
    for seg in guest_ram.segments:
        gpa = seg.gpa_start
        seg_end = min(seg.gpa_end, scan_limit)
        while gpa + _PAGE_SIZE <= seg_end:
            page = guest_ram.read_gpa(gpa, _PAGE_SIZE)
            gpa_cur = gpa
            gpa += _PAGE_SIZE
            if page is None or len(page) != _PAGE_SIZE:
                continue
            entries = struct.unpack("<512Q", page)
            user_cnt = 0
            kernel_cnt = 0
            non_present_nonzero = 0
            valid_table = True
            for idx, e in enumerate(entries):
                if e == 0:
                    continue
                if not (e & _PTE_PRESENT):
                    non_present_nonzero += 1
                    # 真正 PML4 中绝大多数无效槽为 0，普通数据结构含大量 8B 对齐偶指针会触发此阈值
                    if non_present_nonzero > 64:
                        valid_table = False
                        break
                    continue
                if (e & _PTE_PS) or (e & _RESERVED_HIGH_BITS_MASK):
                    valid_table = False
                    break
                target_pa = e & _PHYS_ADDR_MASK
                if target_pa >= max_ram or guest_ram.gpa_to_hva(target_pa) is None:
                    valid_table = False
                    break
                if idx < 256:
                    user_cnt += 1
                else:
                    kernel_cnt += 1
            if not valid_table or kernel_cnt == 0 or user_cnt == 0:
                continue
            k_hash = fnv1a_64(page[2048:4096])
            raw_hits.append((gpa_cur, k_hash, user_cnt, kernel_cnt))

    if not raw_hits:
        return []

    cluster_counts: dict[int, int] = {}
    for _, kh, _, _ in raw_hits:
        cluster_counts[kh] = cluster_counts.get(kh, 0) + 1

    num_clusters = len(cluster_counts)
    expected_lam = max(1e-6, float(len(raw_hits)) / float(max(total_pages, 1024)))
    candidates: list[Pml4Candidate] = []
    for gpa_cur, kh, u_cnt, k_cnt in raw_hits:
        c_size = cluster_counts[kh]
        sig, adj_p = bonferroni_poisson_significant(c_size, expected_lam, num_clusters, alpha=alpha)
        candidates.append(
            Pml4Candidate(
                cr3_gpa=gpa_cur,
                kernel_cluster_hash=kh,
                user_entries=u_cnt,
                kernel_entries=k_cnt,
                cluster_size=c_size,
                bonferroni_p=adj_p,
                significant=sig,
            )
        )
    candidates.sort(key=lambda c: (-int(c.significant), -c.cluster_size, -c.user_entries, c.cr3_gpa))
    return candidates


class MuMuVmGuestMemoryBackend(MemoryBackend):
    """线程安全的 MuMu 12 安卓 Guest x86_64 四级页表只读后端（支持大页按粒度缓存与直读金丝雀淘汰）。"""

    def __init__(
        self,
        host_backend: MemoryBackend,
        guest_ram: GuestPhysicalMemory,
        cr3_gpa: int,
        *,
        offsets: Mapping[str, Any] | None = None,
        tlb_ttl_ms: float = _DEFAULT_TLB_TTL_MS,
        max_tlb_entries: int = 4096,
        clock_ms_fn: Any = None,
    ) -> None:
        self.host_backend = host_backend
        self.guest_ram = guest_ram
        self.cr3_gpa = int(cr3_gpa) & _PAGE_MASK
        self.offsets = dict(DEFAULT_VM_OFFSETS)
        if offsets:
            self.offsets.update(offsets)
        self.tlb_ttl_ms = max(10.0, float(tlb_ttl_ms))
        self.max_tlb_entries = max(64, int(max_tlb_entries))
        self._clock_ms = clock_ms_fn or (lambda: time.monotonic() * 1000.0)
        self._tlb_lock = threading.RLock()
        self._tlb: OrderedDict[tuple[int, int], _TlbEntry] = OrderedDict()
        self.tlb_hits = 0
        self.tlb_misses = 0
        self.canary_evictions = 0

    def invalidate_tlb(self) -> None:
        with self._tlb_lock:
            self._tlb.clear()

    def _lookup_tlb_locked(self, vaddr: int) -> tuple[tuple[int, int], _TlbEntry] | None:
        # 优先按 4KB -> 2MB -> 1GB 粒度查 TLB，避免 2MB/1GB 大页写爆 512 条小页记录
        for psz in (_PAGE_SIZE, 1 << 21, 1 << 30):
            key = (vaddr & ~(psz - 1), psz)
            ent = self._tlb.get(key)
            if ent is not None:
                return key, ent
        return None

    def translate_gva(self, gva: int) -> tuple[int, int] | None:
        """将 64 位 Guest 虚拟地址翻译为 `(gpa, remaining_bytes_in_page)`，支持 1GB / 2MB / 4KB 页。"""
        vaddr = int(gva) & 0xFFFFFFFFFFFFFFFF
        now_ms = float(self._clock_ms())

        expired_entry: tuple[tuple[int, int], _TlbEntry] | None = None
        with self._tlb_lock:
            found = self._lookup_tlb_locked(vaddr)
            if found is not None:
                tkey, cached = found
                if now_ms < cached.expires_at_ms:
                    self.tlb_hits += 1
                    self._tlb.move_to_end(tkey)
                    off = vaddr & (cached.page_size - 1)
                    return cached.gpa_page + off, cached.page_size - off
                expired_entry = (tkey, cached)

        if expired_entry is not None:
            tkey, cached = expired_entry
            # 999ms 到期：绕过块缓存直读宿主机物理 PTE 执行单条目金丝雀校验
            fresh_pte = self.guest_ram.read_u64_gpa(cached.pte_gpa, bypass_cache=True)
            with self._tlb_lock:
                cur_ent = self._tlb.get(tkey)
                if cur_ent is cached and fresh_pte is not None and fresh_pte == cached.pte_canary:
                    cached.expires_at_ms = now_ms + self.tlb_ttl_ms
                    self.tlb_hits += 1
                    self._tlb.move_to_end(tkey)
                    off = vaddr & (cached.page_size - 1)
                    return cached.gpa_page + off, cached.page_size - off
                if cur_ent is cached:
                    self._tlb.pop(tkey, None)
                    self.canary_evictions += 1

        with self._tlb_lock:
            self.tlb_misses += 1

        pml4_i = (vaddr >> 39) & 0x1FF
        pdpt_i = (vaddr >> 30) & 0x1FF
        pd_i = (vaddr >> 21) & 0x1FF
        pt_i = (vaddr >> 12) & 0x1FF

        pml4e = self.guest_ram.read_u64_gpa(self.cr3_gpa + pml4_i * 8, bypass_cache=True)
        if pml4e is None or not (pml4e & _PTE_PRESENT):
            return None

        pdpt_base = pml4e & _PHYS_ADDR_MASK
        pdpte_gpa = pdpt_base + pdpt_i * 8
        pdpte = self.guest_ram.read_u64_gpa(pdpte_gpa, bypass_cache=True)
        if pdpte is None or not (pdpte & _PTE_PRESENT):
            return None
        if pdpte & _PTE_PS:
            page_sz = 1 << 30
            gpa_page = pdpte & 0x000FFFFFC0000000
            self._insert_tlb(vaddr & ~(page_sz - 1), gpa_page, page_sz, pdpte_gpa, pdpte, now_ms)
            off = vaddr & (page_sz - 1)
            return gpa_page + off, page_sz - off

        pd_base = pdpte & _PHYS_ADDR_MASK
        pde_gpa = pd_base + pd_i * 8
        pde = self.guest_ram.read_u64_gpa(pde_gpa, bypass_cache=True)
        if pde is None or not (pde & _PTE_PRESENT):
            return None
        if pde & _PTE_PS:
            page_sz = 1 << 21
            gpa_page = pde & 0x000FFFFFFFE00000
            self._insert_tlb(vaddr & ~(page_sz - 1), gpa_page, page_sz, pde_gpa, pde, now_ms)
            off = vaddr & (page_sz - 1)
            return gpa_page + off, page_sz - off

        pt_base = pde & _PHYS_ADDR_MASK
        pte_gpa = pt_base + pt_i * 8
        pte = self.guest_ram.read_u64_gpa(pte_gpa, bypass_cache=True)
        if pte is None or not (pte & _PTE_PRESENT):
            return None

        gpa_page = pte & _PHYS_ADDR_MASK
        self._insert_tlb(vaddr & _PAGE_MASK, gpa_page, _PAGE_SIZE, pte_gpa, pte, now_ms)
        off = vaddr & 0xFFF
        return gpa_page + off, _PAGE_SIZE - off

    def _insert_tlb(
        self,
        gva_aligned: int,
        gpa_page: int,
        page_size: int,
        pte_gpa: int,
        pte_canary: int,
        now_ms: float,
    ) -> None:
        tkey = (gva_aligned, page_size)
        with self._tlb_lock:
            self._tlb[tkey] = _TlbEntry(
                gva_page=gva_aligned,
                gpa_page=gpa_page,
                page_size=page_size,
                pte_gpa=pte_gpa,
                pte_canary=pte_canary,
                expires_at_ms=now_ms + self.tlb_ttl_ms,
            )
            self._tlb.move_to_end(tkey)
            while len(self._tlb) > self.max_tlb_entries:
                self._tlb.popitem(last=False)

    def read_mem(self, addr: int, size: int) -> bytes | None:
        if addr <= 0 or size < 0 or not self.is_alive():
            return None
        if size == 0:
            return b""
        out = bytearray()
        cur = int(addr)
        rem = int(size)
        while rem > 0:
            tr = self.translate_gva(cur)
            if tr is None:
                return None
            gpa, page_rem = tr
            take = min(rem, page_rem)
            chunk = self.guest_ram.read_gpa(gpa, take)
            if chunk is None or len(chunk) != take:
                return None
            out.extend(chunk)
            cur += take
            rem -= take
        return bytes(out)

    def readable_ranges(
        self,
        heap: bool = True,
        *,
        max_regions: int = 16384,
    ) -> list[tuple[int, int]]:
        """遍历当前 CR3 用户态页表，仅合入物理地址确实落在已映射 Guest RAM 内的页（过滤 MMIO 孔洞）。"""
        _ = heap
        ranges: list[tuple[int, int]] = []
        pml4_raw = self.guest_ram.read_gpa(self.cr3_gpa, 2048)
        if pml4_raw is None or len(pml4_raw) != 2048:
            return []
        pml4_entries = struct.unpack("<256Q", pml4_raw)

        cur_start: int | None = None
        cur_end: int = 0

        def _append_span(start: int, length: int) -> bool:
            nonlocal cur_start, cur_end
            if cur_start is None:
                cur_start = start
                cur_end = start + length
            elif start == cur_end:
                cur_end += length
            else:
                ranges.append((cur_start, cur_end - cur_start))
                if len(ranges) >= max_regions:
                    cur_start = None
                    return False
                cur_start = start
                cur_end = start + length
            return True

        for pml4_i, pml4e in enumerate(pml4_entries):
            if not (pml4e & _PTE_PRESENT):
                continue
            pdpt_raw = self.guest_ram.read_gpa(pml4e & _PHYS_ADDR_MASK, _PAGE_SIZE)
            if pdpt_raw is None:
                continue
            for pdpt_i, pdpte in enumerate(struct.unpack("<512Q", pdpt_raw)):
                if not (pdpte & _PTE_PRESENT):
                    continue
                if pdpte & _PTE_PS:
                    phys = pdpte & 0x000FFFFFC0000000
                    mapped = self.guest_ram.gpa_to_hva(phys)
                    if mapped is None or mapped[1] < (1 << 30):
                        continue
                    va = (pml4_i << 39) | (pdpt_i << 30)
                    if not _append_span(va, 1 << 30):
                        return ranges
                    continue
                pd_raw = self.guest_ram.read_gpa(pdpte & _PHYS_ADDR_MASK, _PAGE_SIZE)
                if pd_raw is None:
                    continue
                for pd_i, pde in enumerate(struct.unpack("<512Q", pd_raw)):
                    if not (pde & _PTE_PRESENT):
                        continue
                    if pde & _PTE_PS:
                        phys = pde & 0x000FFFFFFFE00000
                        mapped = self.guest_ram.gpa_to_hva(phys)
                        if mapped is None or mapped[1] < (1 << 21):
                            continue
                        va = (pml4_i << 39) | (pdpt_i << 30) | (pd_i << 21)
                        if not _append_span(va, 1 << 21):
                            return ranges
                        continue
                    pt_raw = self.guest_ram.read_gpa(pde & _PHYS_ADDR_MASK, _PAGE_SIZE)
                    if pt_raw is None:
                        continue
                    for pt_i, pte in enumerate(struct.unpack("<512Q", pt_raw)):
                        if not (pte & _PTE_PRESENT):
                            continue
                        phys = pte & _PHYS_ADDR_MASK
                        if self.guest_ram.gpa_to_hva(phys) is None:
                            continue
                        va = (pml4_i << 39) | (pdpt_i << 30) | (pd_i << 21) | (pt_i << 12)
                        if not _append_span(va, _PAGE_SIZE):
                            return ranges

        if cur_start is not None and len(ranges) < max_regions:
            ranges.append((cur_start, cur_end - cur_start))
        return ranges

    def is_alive(self) -> bool:
        return self.host_backend.is_alive()

    def process_identity(self) -> int:
        return self.host_backend.process_identity() ^ self.cr3_gpa

    def close(self) -> None:
        self.invalidate_tlb()
        self.guest_ram.clear_cache()


__all__ = [
    "DEFAULT_VM_OFFSETS",
    "GuestPhysicalMemory",
    "GuestRamSegment",
    "MUMU_ANDROID_PROCESS_NAMES",
    "MuMuVmGuestMemoryBackend",
    "Pml4Candidate",
    "bonferroni_poisson_significant",
    "discover_pml4_candidates",
    "find_primary_guest_ram_segments",
    "fnv1a_64",
    "load_vm_guest_offsets",
    "poisson_upper_tail_pvalue",
]
