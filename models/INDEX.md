# SVWB-AI 模型权重与评测报告总表

> 更新时间：2026-12-29（波次 1C `swb-core 2.2.0` 2048 词表云端重训收官） | 引擎卡池：**`1,064 / 2,048`**（含 78 张 Set-10011，剩余 984 槽） | `.pt`/`.onnx` 已由 `.gitignore` 排除，仅追踪 `eval_report.json` 与本索引。
>
> 路由规则（见 `svwb_ai/brain/router.py`）：仅 `eval_report.json` 中 `passed=true` 的模型会挂载 ONNX 进入 `NetServer`；未通过门禁的模型自动保护胜率，降级为纯 Rust `Teacher` 搜索（`net_server=None`）。

## 1. 活跃通过门禁模型（10 套：`model.onnx` + `model.pt` + `eval_report.json`）

| 模型 ID | 归属 | 赛制/体系 | 晋级阶段 | CRN 胜率（候选 vs 纯搜） | 胜率差 | 战术 Top-1 | 斩杀（总/纯网） | 合法错误 | P95 延迟 | GPU / 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `r_portal_orchis_s11` | Ace | 指定 S11 人偶鱼 | `stage_b` | `47.5% vs 35.0%` (n=200) | **`+12.5%`** | 专属题待建（非阻断） | `100/100` | `0/1000` | `4.96ms` | **L4 · `swb-core 2.2.0` 2048 词表全通关**（Student-t 95% CI `[+5.12%, +19.88%]`，5000 次 Bootstrap CI `[+6.50%, +18.50%]`） |
| `r_witch_chimera2005_s11` | Ace | 指定 S11 #1 奇美拉土法 | `stage_b` | `46.0% vs 36.5%` (n=200) | **`+9.5%`** | 专属题待建（非阻断） | `100/100` (`70%`) | `0/1000` | `4.89ms` | L4，997 卡 V5+Arena，**部署模式 100 对 95% CI `[+2.35%, +16.65%]` 硬核通关** |
| `u_rune_spellboost_std` | Meta | 无限 标准增幅法 | `stage_a` | `27.5% vs 15.0%` (n=40) | **`+12.5%`** | `63.3%` (120) | `100/100` (`40%`) | `0/1000` | `4.70ms` | L4，V4（非 Ace，靠余弦命中） |
| `rune_experiment` | Ace | 无限 实验体土法 | — | `60.0% vs 40.0%` (n=40) | **`+10.0%`* | `62.5%` (40) | `100/100` (`68%`) | `0/1000` | `4.57ms` | T4，V2（对称纯搜基准 `50.0%`） |
| `dragon_ramp` | Ace | 无限 跳费疾驰龙 | — | `30.0% vs 22.5%` (n=40) | **`+7.5%`** | `62.5%` (40) | `100/100` (`90%`) | `0/1000` | `4.74ms` | T4，V3 |
| `sword_midrange` | Ace | 无限 协作中速皇 | `stage_b` | `55.0% vs 50.0%` (n=40) | **`+5.0%`** | `57.5%` (40) | `100/100` (`4%`) | `0/1000` | `4.90ms` | T4，V4 |
| `u_rune_sylva_spell_s11` | Ace | 无限 S11 1844分增幅 | `stage_a` | `52.0% vs 50.0%` (n=50) | **`+2.0%`** | `56.7%` (120) | `100/100` (`64%`) | `0/1000` | `5.76ms` | T4，V5+Arena |
| `u_rune_atao_spellboost_s11` | Ace | 无限 S11 阿桃增幅 | `stage_b` | `28.0% vs 26.0%` (n=50) | **`+2.0%`** | `64.2%` (120) | `100/100` (`46%`) | `0/1000` | `5.64ms` | T4，V5，兼作兄弟兜底（见 §4） |
| `u_forest_aggro_s11` | Ace | 无限 T1 妖精快攻 | `stage_b` | `44.0% vs 44.0%` (n=50) | `0.0%` | `55.0%` (120) | `100/100` (`80%`) | `0/1000` | `4.79ms` | T4，V5，`unlimited` |
| `u_nightmare_aggro_s11` | Ace | 无限 T1 圣夜蝙蝠梦魇 | `stage_a` | `44.0% vs 44.0%` (n=50) | `0.0%` | `65.0%` (120) | `100/100` (`60%`) | `0/1000` | `5.64ms` | T4，V5，`unlimited` |

> `*` `rune_experiment` 原始报告 `symmetric_pure_teacher_same_deck_wr=0.5`、`symmetric_true_net_delta=0.1`；`dragon_ramp`/`rune_experiment`/`sword_midrange` 战术考卷为 40 题，其余 S11 模型因 `tactical_120.json` 无专属题目而回退跑全量 120 题（详见 `AUDIT_MAP.md` §2-C）。

## 2. 纯搜索保护模型（5 套 Ace + 1 套 Meta = 磁盘 6 个 `passed=false` 目录）

> 磁盘保留权重与 `eval_report.json` 仅作复盘/续训参考；`BrainRouter._resolve_model` 检测到 `passed != true` 时不会挂网，实盘自动退回纯 Rust `Teacher` 搜索。

| 模型 ID | 归属 | 选中阶段 | CRN 胜率（候选 vs 纯搜） | 胜率差 | 战术 Top-1 | 纯网斩杀 | P95 延迟 | 未过门禁主因 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `r_elf_dd_s11` | Ace | `stage_b` | `44.0% vs 34.0%` (n=50) | **`+10.0%`** | `45.8%` (120) | `48%` | `5.14ms` | **仅卡 Gate 3**（实测跨套题 `tac_top1 < 55%`） |
| `r_witch_chimera_s11` | Ace | `stage_a` | `38.0% vs 32.0%` (n=50) | **`+6.0%`** | `43.3%` (120) | `29%` | `11.79ms` | **仅卡 Gate 3**（同上） |
| `r_haven_rabbit_s11` | Ace | `stage_b` | `52.0% vs 58.0%` (n=50) | `-6.0%` | `54.2%` (120) | `90%` | `5.04ms` | Gate 3 差 1 题（65/120）且 Gate 4 `-6.0%` |
| `r_nightmare_cerb_s11` | Ace | `stage_b` | `60.0% vs 70.0%` (n=50) | `-10.0%` | `47.5%` (120) | `56%` | `5.39ms` | Gate 3 + Gate 4（纯搜基线极强 70%） |
| `u_rune_pure_spellboost_s11` | Ace | `stage_b` | `30.0% vs 34.0%` (n=50) | `-4.0%` | `57.5%` (120) | `90%` | `5.10ms` | Gate 4 差 2 局（`-4.0%`） |
| `u_rune_sword_spellboost` | Meta | — | `50.0% vs 50.0%` (n=40) | `-7.5%`* | `53.3%` (120) | `60%` | `4.43ms` | Gate 3 + 对称纯搜基准 `57.5%`（`-7.5%`） |

## 3. 未通过新门禁的榜首王牌（1 套 Ace，归档于 `runs/staging/rejected/`，实盘纯搜索保护）

| 王牌 ID | 体系与 SV AiRENA 排名 | 当前实盘路由行为（已核实） |
| :--- | :--- | :--- |
| `r_portal_af1950_s11` | 超越者 · `#2 Elo 1950` 满编 4 新卡人偶造物鱼（40/40 支持） | 新模型 PPO 达 `83.4%` 但部署模式与强纯搜打平 `70.0% vs 70.0%`（`+0.0%`），按 0 增益不放行拦截；实盘安全运行纯搜索（`routed_model=pure_search`） |

## 4. 兄弟兜底王牌（1 套 Ace，无独立模型目录）

| 王牌 ID | 当前路由目标 | 说明 |
| :--- | :--- | :--- |
| `u_rune_water_dragon_sb_s11` | `u_rune_atao_spellboost_s11` | 命中 `router.py:_CROSS_VARIANT_FALLBACK_GROUPS`（已过门禁兄弟模型） |

> 16 套 Ace 校验：`9`（有通过模型）+ `5`（`passed=false` 纯搜保护）+ `1`（归档待超越强纯搜）+ `1`（兄弟兜底）= **16 套**。

## 5. 陪练网权重（2 套，仅 `model.pt`）

| 目录 | 架构配置 | 训练样本 | `best_val_loss` | 覆盖状态 |
| :--- | :--- | :--- | :--- | :--- |
| `models/sparring_net/model.pt` | `256×4, h=8, V5 discrete` | `26,758` Teacher + `10,343` Arena (`25plus_meta`) | `1.5567` | **不含** 2026-12-27 新增 7 张 Set-10011 卡 |
| `models/sparring_net_rotation_s11/model.pt` | `256×4, h=8, vocab=2048, dropout=0.15` | `20,282` Teacher + `29,032` 纯 2.2.0 Arena (`rotation_s11`) | `best_epoch=2` | **已于 2026-12-29 全量重建为 1,064 卡 / 2,048 词表纯 S11 版本**（SHA-256 `09e90577...`） |

## 6. 已归档历史评测报告（`models/_archive_reports/`）

> 已确认全仓源码与测试均零引用，使用 `git mv` 归档至此保留完整审计链：

- `models/_archive_reports/r_elf_dd_s11/eval_report_hd_4x12.json`（W5 4x12 重跑，`34% vs 34%`, `tac_top1=48.3%`）
- `models/_archive_reports/sword_midrange/eval_report_v3_rejected.json`（V3 淘汰报告，`32.5% vs 50.0%`）
- `models/_archive_reports/u_rune_pure_spellboost_s11/eval_report_s11_arena_v5.json`（L4 Arena 混训，`26% vs 34%`）
- `models/_archive_reports/u_rune_pure_spellboost_s11/eval_report_s11_full4x12_v5.json`（W4 4x12，`28% vs 28%`）
- `models/_archive_reports/u_rune_pure_spellboost_s11/eval_report_s11_w6_hd.json`（W6 多变体，`22% vs 28%`）
- `models/_archive_reports/u_rune_sword_spellboost/eval_report_v4_hold.json`（V4 保留报告，`57.5% vs 65.0%`）
- `models/_archive_reports/r_witch_chimera2005_s11/eval_report_wave1c_v22_2048.json`（波次 1C 2048 词表 L4，`40.0% vs 35.0%` = `+5.0%`，CI `[-1.69%, +11.69%]` `insufficient_evidence`，保留既有 `+9.5%` 过审模型）
- `models/_archive_reports/r_portal_af1950_s11/eval_report_wave1c_v22_2048.json`（波次 1C 2048 词表 L4，`67.5% vs 73.0%` = `-5.5%`，`stage_b_vs_a=83.0%`，门禁保护强纯搜索）
- `models/_archive_reports/r_nightmare_cerb_s11/eval_report_wave1c_v22_2048.json`（波次 1C 2048 词表 T4 60轮 PPO，`66.7% vs 70.0%` = `-3.3%`，`stage_b_vs_a=86.0%`，门禁保护强纯搜索）
- `models/_archive_reports/r_elf_dd_s11/eval_report_wave1c_v22_2048.json`（波次 1C 2048 词表 T4 50轮 PPO，`31.7% vs 33.3%` = `-1.7%`，`stage_b_vs_a=54.0%`，门禁保护纯搜索）
