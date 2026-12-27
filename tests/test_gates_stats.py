"""工作包 A 门禁统计重构 TDD 测试：CRN 配对置信区间、0 增益拒绝、S11 不回退旧战术题、部署配置指纹与旧报告兼容。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from svwb_ai.rl import gates
from svwb_ai.rl.gates import (
    GateConfig,
    GateReport,
    compute_paired_crn_stats,
    evaluate_five_gates,
    resolve_crn_eval_params,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paired_crn_stats_zero_gain_rejected_and_strong_gain_passed() -> None:
    # 1. 全 0 增益（30 种子，每种子 diff=0）-> 必须拒绝，绝不能通过！
    zero_records = [
        {
            "seed": 100 + i,
            "cand_first": 1.0 if i % 2 == 0 else 0.0,
            "cand_second": 0.0 if i % 2 == 0 else 1.0,
            "base_first": 1.0 if i % 2 == 0 else 0.0,
            "base_second": 0.0 if i % 2 == 0 else 1.0,
        }
        for i in range(30)
    ]
    st_zero = compute_paired_crn_stats(zero_records, min_winrate_gain=0.0, min_seeds=10)
    assert st_zero["num_seeds"] == 30
    assert st_zero["games_per_arm"] == 60
    assert st_zero["mean_diff"] == 0.0
    assert st_zero["ci95_low"] == 0.0
    assert st_zero["ci95_high"] == 0.0
    assert st_zero["ci_method"] == "paired_t_ci95"
    assert st_zero["verdict"] == "reject"
    assert st_zero["passed"] is False

    # 2. 强正增益（均值 +0.25，n=30，带真实方差）-> 下界 > 0，通过！
    rng = np.random.default_rng(42)
    strong_diffs = (0.25 + rng.choice([-0.25, 0.0, 0.25], size=30, p=[0.2, 0.6, 0.2])).tolist()
    st_strong = compute_paired_crn_stats(strong_diffs, min_winrate_gain=0.0, min_seeds=10)
    assert st_strong["num_seeds"] == 30
    assert st_strong["games_per_arm"] == 60
    assert st_strong["mean_diff"] > 0.15
    assert st_strong["ci95_low"] > 0.0
    assert st_strong["verdict"] == "pass"
    assert st_strong["passed"] is True

    # 3. 精确 t 临界值检验：n=10 (df=9) 时 t 临界值必须约为 2.262157，而不是死写 1.96
    small_10 = [0.5 if i % 2 == 0 else 0.0 for i in range(10)]
    st_10 = compute_paired_crn_stats(small_10, min_winrate_gain=0.0, min_seeds=10)
    assert st_10["t_critical"] == pytest.approx(2.262157, abs=1e-4)
    assert st_10["t_critical"] > 2.2

    # 4. 样本不足（n=5 < min_seeds=10），即使全胜也输出 insufficient_evidence，绝不放行
    st_few = compute_paired_crn_stats([1.0] * 5, min_winrate_gain=0.0, min_seeds=10)
    assert st_few["verdict"] == "insufficient_evidence"
    assert st_few["passed"] is False

    # 5. 区间跨过阈值（均值微正 +0.05 但方差大，CI 跨 0）-> insufficient_evidence
    noisy_cross = [0.5] * 11 + [-0.5] * 9  # mean = +0.05, std ~ 0.51, se ~ 0.114
    st_cross = compute_paired_crn_stats(noisy_cross, min_winrate_gain=0.0, min_seeds=10)
    assert st_cross["mean_diff"] > 0.0
    assert st_cross["ci95_low"] < 0.0 < st_cross["ci95_high"]
    assert st_cross["verdict"] == "insufficient_evidence"
    assert st_cross["passed"] is False

    # 6. 明确负增益 -> reject
    st_neg = compute_paired_crn_stats([-0.3] * 20, min_winrate_gain=0.0, min_seeds=10)
    assert st_neg["verdict"] == "reject"
    assert st_neg["passed"] is False


def test_tactical_gate_does_not_fallback_to_legacy_120_for_s11_deck() -> None:
    tactical_path = REPO_ROOT / "data" / "benchmarks" / "tactical_120.json"
    assert tactical_path.is_file()

    # S11 卡组不在旧 120 题中，不应触发推理、不应回退旧 120 题，直接标记 insufficient_evidence
    class _FailIfCalledEngine:
        def predict_batch(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("S11 卡组无专属题时绝不应回退旧 120 题并调用 predict_batch")

    top1, regret, total, status = gates._evaluate_tactical_gate(
        _FailIfCalledEngine(),
        deck_id="u_rune_sylva_spell_s11",
        tactical_path=tactical_path,
        limit=None,
    )
    assert total == 0
    assert top1 == 0.0
    assert regret == 0.0
    assert status == "insufficient_evidence"


def test_crn_eval_modes_and_config_fingerprint_in_evaluate_five_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 验证 resolve_crn_eval_params 明确区分 standard 与 deployment 模式
    std_params = resolve_crn_eval_params(GateConfig(crn_eval_mode="standard"))
    dep_params = resolve_crn_eval_params(GateConfig(crn_eval_mode="deployment"))
    assert std_params["eval_mode"] == "standard"
    assert std_params["belief_mode"] == "oracle"
    assert std_params["leaf_top"] == 0
    assert std_params["reply_leaf_top"] == 0

    assert dep_params["eval_mode"] == "deployment"
    assert dep_params["belief_mode"] == "arch"
    assert dep_params["leaf_top"] == 4
    assert dep_params["reply_leaf_top"] == 2
    assert dep_params["mulligan_keep_cost"] == 3

    # 2. 用轻量桩端到端验证 evaluate_five_gates：
    #    - S11 卡组 Gate 3 标 insufficient_evidence（不阻断也不因 Gate 3 自动放行）
    #    - 0 增益时 Gate 4 verdict=reject -> 整体 passed=False
    #    - 强正增益时 Gate 4 verdict=pass -> 整体 passed=True
    #    - details 中完整落盘 paired_results, ci95_low/high, ci_method, verdict, config_fingerprint
    class _StubEngine:
        def close(self) -> None:
            pass

    from svwb_ai.rl import model as rl_model

    monkeypatch.setattr(gates, "ensure_bundle_loaded", lambda: None)
    monkeypatch.setattr(rl_model.LocalInferenceEngine, "load", staticmethod(lambda _p: _StubEngine()))
    monkeypatch.setattr(gates, "_run_batch_games", lambda *a, **kw: (0, 0.5))
    monkeypatch.setattr(gates, "_evaluate_lethal_gate", lambda *a, **kw: (1.0, 10, 10, 0.9))
    monkeypatch.setattr(gates, "_measure_latency_p95", lambda _e: 4.5)

    captured_crn_kwargs: list[dict[str, Any]] = []

    def _make_stub_crn(diffs: list[float]):
        def _stub_crn(*args: Any, **kwargs: Any):
            captured_crn_kwargs.append(dict(kwargs))
            paired = [
                {
                    "seed": 2026 + i,
                    "opponent_id": f"opp_{i % 3}",
                    "opponent_class": 1 + (i % 7),
                    "cand_first": 0.5 + 0.5 * d,
                    "cand_second": 0.5 + 0.5 * d,
                    "base_first": 0.5,
                    "base_second": 0.5,
                    "cand_score": 0.5 + 0.5 * d,
                    "base_score": 0.5,
                    "diff": d,
                }
                for i, d in enumerate(diffs)
            ]
            c_wr = float(np.mean([r["cand_score"] for r in paired]))
            b_wr = float(np.mean([r["base_score"] for r in paired]))
            return c_wr, b_wr, c_wr - b_wr, len(paired) * 2, "heuristic_teacher", paired

        return _stub_crn

    # 场景 A：S11 卡组 + deployment 模式 + 0 增益 -> Gate 3 insufficient_evidence，Gate 4 reject，整体必须 False
    monkeypatch.setattr(gates, "_evaluate_crn_gate", _make_stub_crn([0.0] * 15))
    rep_zero = evaluate_five_gates(
        deck_id="u_rune_sylva_spell_s11",
        candidate_ckpt=tmp_path / "dummy.pt",
        baseline_ckpt=None,
        cfg=GateConfig(
            crn_pairs=15,
            crn_min_seeds=10,
            crn_eval_mode="deployment",
            opponent_pool="rotation_s11",
        ),
    )
    assert rep_zero.tactical_total == 0
    assert rep_zero.details["tactical_status"] == "insufficient_evidence"
    assert rep_zero.details["verdict"] == "reject"
    assert rep_zero.passed is False
    fp = rep_zero.details["config_fingerprint"]
    assert fp["eval_mode"] == "deployment"
    assert fp["belief_mode"] == "arch"
    assert fp["leaf_top"] == 4
    assert fp["reply_leaf_top"] == 2
    assert fp["mulligan_keep_cost"] == 3
    assert len(rep_zero.details["paired_results"]) == 15
    assert captured_crn_kwargs[-1]["belief_mode"] == "arch"
    assert captured_crn_kwargs[-1]["leaf_top"] == 4

    # 场景 B：S11 卡组 + 强正增益 -> Gate 3 非阻断，Gate 4 pass -> 整体 True
    monkeypatch.setattr(gates, "_evaluate_crn_gate", _make_stub_crn([0.25 if i % 3 else 0.5 for i in range(15)]))
    rep_pass = evaluate_five_gates(
        deck_id="u_rune_sylva_spell_s11",
        candidate_ckpt=tmp_path / "dummy.pt",
        baseline_ckpt=None,
        cfg=GateConfig(
            crn_pairs=15,
            crn_min_seeds=10,
            crn_eval_mode="deployment",
            opponent_pool="rotation_s11",
        ),
    )
    assert rep_pass.details["tactical_status"] == "insufficient_evidence"
    assert rep_pass.details["verdict"] == "pass"
    assert rep_pass.details["ci95_low"] > 0.0
    assert rep_pass.passed is True


def test_legacy_eval_report_backward_compatibility() -> None:
    legacy_payload = {
        "deck_id": "dragon_ramp",
        "passed": True,
        "legality_errors": 0,
        "legality_games": 1000,
        "lethal_pass_rate": 1.0,
        "lethal_solved": 100,
        "lethal_total": 100,
        "tactical_top1": 0.72,
        "tactical_q_regret": 0.03,
        "tactical_total": 40,
        "candidate_winrate": 0.61,
        "baseline_winrate": 0.50,
        "winrate_delta": 0.11,
        "crn_games": 400,
        "latency_ms_p95": 4.2,
        "details": {"raw_policy_lethal_rate": 0.95},
    }
    rep = GateReport.from_dict(legacy_payload)
    assert rep.deck_id == "dragon_ramp"
    assert rep.passed is True
    assert rep.crn_games == 400

    # 同时验证仓内现存旧 eval_report.json 均可只读无错反序列化
    models_root = REPO_ROOT / "models"
    if models_root.is_dir():
        for report_file in models_root.glob("*/eval_report.json"):
            raw = json.loads(report_file.read_text(encoding="utf-8"))
            parsed = GateReport.from_dict(raw)
            assert parsed.deck_id == str(raw["deck_id"])
            assert parsed.passed is bool(raw["passed"])


def test_a05_random_legal_crn_diff_scale_matches_winrate_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[A-05] random_legal 分支基准固定为 0.5，diff 与 winrate_delta 量纲一致，+0.06 绝不在 0.10 门槛下被翻倍误放行。"""
    from svwb_ai.decks import DeckRegistry

    reg = DeckRegistry.default()
    target_spec = reg.ace_decks()["dragon_ramp"]
    metas = reg.filter_opponents("all")[:4]

    # 25 个种子共 50 局：28 胜 22 负 -> cand_wr = 0.56，净增益 winrate_delta = +0.06
    cand_scores = [1.0] * 28 + [0.0] * 22
    cand_wr_expected = sum(cand_scores) / len(cand_scores)
    assert cand_wr_expected == pytest.approx(0.56)

    monkeypatch.setattr(
        gates,
        "_run_batch_games_detailed",
        lambda *args, **kwargs: (0, cand_wr_expected, list(cand_scores)),
    )

    c_wr, b_wr, wr_delta, total, eval_opp, paired = gates._evaluate_crn_gate(
        candidate=object(),
        baseline=None,
        target_spec=target_spec,
        metas=metas,
        crn_pairs=25,
        threads=1,
        seed=2026,
        vs_teacher=False,
    )
    assert eval_opp == "random_legal"
    assert total == 50
    assert c_wr == pytest.approx(0.56)
    assert b_wr == pytest.approx(0.5)
    assert wr_delta == pytest.approx(0.06)
    assert all(r["base_score"] == pytest.approx(0.5) for r in paired)

    stats = compute_paired_crn_stats(paired, min_winrate_gain=0.10, min_seeds=10)
    assert stats["mean_diff"] == pytest.approx(wr_delta)
    assert stats["passed"] is False
    assert stats["verdict"] != "pass"
