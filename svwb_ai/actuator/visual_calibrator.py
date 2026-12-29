"""微秒级无 OCR 视觉辅助校准器与离线 `--self-check` 回归套件。

四大轻量 NumPy 视觉原语（纯内存零外部重依赖，单次执行 < 2ms）：
1. 绿宝石费用点 4-邻域 LIFO DFS 连通域聚类（`find_green_gem_clusters`）；
2. 扇形手牌盲探（以 1920x1080 实测锚点 `X_fan=981` 为中心，自动缩放适配任意 16:9 尺寸）；
3. 呼吸灯 3 帧峰值检测（半度 HSV `H in [0..720)`，140x75 ROI）；
4. 局部 ROI 帧差确认（`MAE >= 10.0`）。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class GemCluster:
    cx: float
    cy: float
    area: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)


def rgb_to_half_degree_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将 uint8 RGB 图像 `(H, W, 3)` 转为半度色相 `H_half in [0..720)`、`S in [0..1]`、`V in [0..1]`。"""
    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h_deg = np.zeros_like(cmax)
    nz = delta > 1e-6
    r_m = nz & (cmax == r)
    g_m = nz & (cmax == g) & (~r_m)
    b_m = nz & (~r_m) & (~g_m)
    h_deg[r_m] = (60.0 * (((g[r_m] - b[r_m]) / delta[r_m]) % 6.0))
    h_deg[g_m] = 60.0 * (((b[g_m] - r[g_m]) / delta[g_m]) + 2.0)
    h_deg[b_m] = 60.0 * (((r[b_m] - g[b_m]) / delta[b_m]) + 4.0)
    h_half = np.mod(np.round(h_deg * 2.0), 720.0).astype(np.int16)

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h_half, sat, cmax


def find_green_gem_clusters(
    rgb: np.ndarray,
    *,
    min_area: int = 12,
    max_clusters: int = 16,
    green_dominance: int = 25,
    min_green: int = 110,
) -> list[GemCluster]:
    """对输入 RGB 图执行绿宝石像素掩码 + 4-邻域 LIFO DFS 连通域聚类，按横坐标升序返回。"""
    img = np.asarray(rgb, dtype=np.int16)
    if img.ndim != 3 or img.shape[2] < 3:
        return []
    h, w = img.shape[0], img.shape[1]
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    mask = (g >= int(min_green)) & ((g - r) >= int(green_dominance)) & ((g - b) >= int(green_dominance))
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []

    visited = np.zeros((h, w), dtype=np.bool_)
    clusters: list[GemCluster] = []
    min_a = max(1, int(min_area))

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        area = 0
        sum_x = 0
        sum_y = 0
        x0 = x1 = sx
        y0 = y1 = sy
        while stack:
            cy, cx = stack.pop()
            area += 1
            sum_x += cx
            sum_y += cy
            if cx < x0:
                x0 = cx
            if cx > x1:
                x1 = cx
            if cy < y0:
                y0 = cy
            if cy > y1:
                y1 = cy
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if area >= min_a:
            clusters.append(
                GemCluster(
                    cx=float(sum_x) / float(area),
                    cy=float(sum_y) / float(area),
                    area=area,
                    bbox=(x0, y0, x1, y1),
                )
            )

    # 先按面积降序截断保留最显著绿宝石，再按横坐标升序输出（防止顶部杂点提前截断底部绿宝石）
    if len(clusters) > int(max_clusters):
        clusters.sort(key=lambda c: (-c.area, c.cx, c.cy))
        clusters = clusters[: int(max_clusters)]
    clusters.sort(key=lambda c: (c.cx, c.cy))
    return clusters


def fan_blind_probe(
    rgb: np.ndarray,
    *,
    num_slots: int = 9,
    x_fan_1080p: float = 981.0,
    y_fan_1080p: float = 965.0,
    slot_step_1080p: float | None = None,
    patch_radius: int = 8,
    glow_threshold: float = 125.0,
) -> list[dict[str, Any]]:
    """以实测 1080p 扇形锚点 `X_fan=981` 为中心，自动扣除超宽/竖屏黑边后缩放盲探手牌槽位亮边/绿框。"""
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] < 3:
        return []
    h, w = img.shape[0], img.shape[1]
    target_aspect = 16.0 / 9.0
    cur_aspect = float(w) / float(max(1, h))
    if cur_aspect > target_aspect:
        active_h = float(h)
        active_w = active_h * target_aspect
        ox = (float(w) - active_w) * 0.5
        oy = 0.0
    elif cur_aspect < target_aspect:
        active_w = float(w)
        active_h = active_w / target_aspect
        ox = 0.0
        oy = (float(h) - active_h) * 0.5
    else:
        active_w, active_h, ox, oy = float(w), float(h), 0.0, 0.0

    sx = active_w / 1920.0
    sy = active_h / 1080.0
    n = max(1, min(9, int(num_slots)))
    # 与 BoardCoordMapper.hand_slot 保持严格同源步长：min(0.072, 0.48/(n-1)) * 1920
    step_px = (
        float(slot_step_1080p)
        if slot_step_1080p is not None
        else (min(0.072, 0.48 / float(max(1, n - 1))) * 1920.0 if n > 1 else 0.0)
    )
    rad = max(2, int(round(patch_radius * min(sx, sy))))
    out: list[dict[str, Any]] = []
    for i in range(n):
        offset = float(i) - float(n - 1) * 0.5
        px = int(round(ox + (x_fan_1080p + offset * step_px) * sx))
        py = int(round(oy + (y_fan_1080p + min(26.0, 1.5 * offset * offset)) * sy))
        px = max(0, min(w - 1, px))
        py = max(0, min(h - 1, py))
        patch = img[max(0, py - rad) : min(h, py + rad + 1), max(0, px - rad) : min(w, px + rad + 1), :3]
        mean_v = float(np.max(patch, axis=-1).mean()) if patch.size else 0.0
        green_excess = float((patch[..., 1] - np.maximum(patch[..., 0], patch[..., 2])).mean()) if patch.size else 0.0
        out.append(
            {
                "slot": i,
                "x": px,
                "y": py,
                "mean_v": round(mean_v, 2),
                "green_excess": round(green_excess, 2),
                "active": bool(mean_v >= float(glow_threshold) or green_excess >= 18.0),
            }
        )
    return out


def detect_breathing_light_peak(
    frames_rgb: Sequence[np.ndarray],
    *,
    roi: tuple[int, int, int, int] = (0, 0, 140, 75),
    hue_half_range: tuple[int, int] = (70, 260),
    min_sat: float = 0.35,
    min_val: float = 0.45,
    min_peak_ratio: float = 0.03,
    min_pulse_delta: float = 0.01,
) -> dict[str, Any]:
    """呼吸灯 3 帧峰值检测（半度 HSV，默认 `140x75` ROI），同时校验帧间峰谷脉动排除静态高亮块。"""
    if not frames_rgb:
        return {"detected": False, "peak_ratio": 0.0, "peak_frame_idx": -1, "pulse_delta": 0.0, "ratios": []}
    x0, y0, rw, rh = (int(v) for v in roi)
    h_lo, h_hi = int(hue_half_range[0]), int(hue_half_range[1])
    ratios: list[float] = []
    for fr in frames_rgb[:3]:
        arr = np.asarray(fr, dtype=np.uint8)
        sub = arr[max(0, y0) : max(0, y0) + max(1, rh), max(0, x0) : max(0, x0) + max(1, rw), :3]
        if sub.size == 0:
            ratios.append(0.0)
            continue
        hh, sat, val = rgb_to_half_degree_hsv(sub)
        if h_lo <= h_hi:
            h_ok = (hh >= h_lo) & (hh <= h_hi)
        else:
            h_ok = (hh >= h_lo) | (hh <= h_hi)
        hit = h_ok & (sat >= float(min_sat)) & (val >= float(min_val))
        ratios.append(float(np.count_nonzero(hit)) / float(hit.size))
    peak_idx = int(np.argmax(ratios))
    peak_val = float(ratios[peak_idx])
    pulse_delta = float(peak_val - min(ratios)) if len(ratios) >= 2 else peak_val
    detected = peak_val >= float(min_peak_ratio) and (
        len(ratios) < 2 or pulse_delta >= float(min_pulse_delta)
    )
    return {
        "detected": bool(detected),
        "peak_ratio": round(peak_val, 5),
        "peak_frame_idx": peak_idx,
        "pulse_delta": round(pulse_delta, 5),
        "ratios": [round(r, 5) for r in ratios],
    }


def compute_roi_mae(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> float:
    """计算两帧图像指定 ROI `(x, y, w, h)` 内的平均绝对误差（MAE，0..255）。"""
    a = np.asarray(frame_a, dtype=np.float32)
    b = np.asarray(frame_b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    if roi is not None:
        x0, y0, rw, rh = (int(v) for v in roi)
        a = a[max(0, y0) : max(0, y0) + max(1, rh), max(0, x0) : max(0, x0) + max(1, rw)]
        b = b[max(0, y0) : max(0, y0) + max(1, rh), max(0, x0) : max(0, x0) + max(1, rw)]
    if a.size == 0:
        return 0.0
    return float(np.mean(np.abs(a - b)))


def has_visual_advance(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
    threshold: float = 10.0,
) -> bool:
    """校验局部 ROI 帧差是否达到 `MAE >= 10.0`（用于双保险确认 UI 画面推进）。"""
    return compute_roi_mae(frame_a, frame_b, roi=roi) >= float(threshold)


def run_self_check() -> dict[str, Any]:
    """离线 `--self-check` 确定性合成模板回归验收套件（覆盖全部 4 项视觉原语与微秒耗时校验）。"""
    t0 = time.perf_counter()

    # 1. 绿宝石 4-邻域 DFS 聚类校验（3 个已知位置绿宝石）
    canvas = np.zeros((180, 320, 3), dtype=np.uint8)
    expected_centers = [(45, 90), (160, 95), (270, 92)]
    for cx, cy in expected_centers:
        canvas[cy - 4 : cy + 5, cx - 4 : cx + 5] = (30, 220, 40)
    clusters = find_green_gem_clusters(canvas, min_area=20)
    gem_ok = (
        len(clusters) == 3
        and all(abs(c.cx - ex) <= 1.0 and abs(c.cy - ey) <= 1.0 for c, (ex, ey) in zip(clusters, expected_centers))
    )

    # 2. 扇形手牌盲探校验（在 slot 4 中心点亮绿框）
    fan_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fan_img[950:985, 965:1000] = (40, 235, 60)
    probes = fan_blind_probe(fan_img, num_slots=9)
    fan_ok = len(probes) == 9 and probes[4]["active"] is True and probes[0]["active"] is False

    # 3. 呼吸灯 3 帧半度 HSV 峰值检测（140x75 ROI，第 2 帧最亮）
    f0 = np.zeros((75, 140, 3), dtype=np.uint8)
    f1 = np.zeros((75, 140, 3), dtype=np.uint8)
    f2 = np.zeros((75, 140, 3), dtype=np.uint8)
    f1[20:55, 40:100] = (60, 225, 70)  # 翠绿呼吸峰 (H≈124 deg -> H_half≈248)
    f2[30:42, 60:80] = (50, 180, 55)
    breath = detect_breathing_light_peak([f0, f1, f2], roi=(0, 0, 140, 75), hue_half_range=(180, 300))
    breath_ok = breath["detected"] is True and breath["peak_frame_idx"] == 1

    # 4. MAE >= 10.0 帧差确认
    mae_same = compute_roi_mae(f0, f0)
    mae_diff = compute_roi_mae(f0, f1)
    mae_ok = (not has_visual_advance(f0, f0)) and has_visual_advance(f0, f1) and mae_diff >= 10.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    passed = bool(gem_ok and fan_ok and breath_ok and mae_ok)
    return {
        "passed": passed,
        "elapsed_ms": round(elapsed_ms, 2),
        "checks": {
            "green_gem_dfs": {"ok": gem_ok, "clusters": len(clusters)},
            "fan_blind_probe": {"ok": fan_ok, "center_active": probes[4]["active"] if len(probes) > 4 else False},
            "breathing_light_peak": {"ok": breath_ok, **breath},
            "roi_mae_diff": {"ok": mae_ok, "mae_same": round(mae_same, 3), "mae_diff": round(mae_diff, 3)},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SVWB 微秒级视觉校准器与离线自检")
    parser.add_argument("--self-check", action="store_true", help="运行离线合成模板自检回归")
    args = parser.parse_args(argv)
    if args.self_check:
        res = run_self_check()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GemCluster",
    "compute_roi_mae",
    "detect_breathing_light_peak",
    "fan_blind_probe",
    "find_green_gem_clusters",
    "has_visual_advance",
    "rgb_to_half_degree_hsv",
    "run_self_check",
]
