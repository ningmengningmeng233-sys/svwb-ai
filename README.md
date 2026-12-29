# svwb-ai

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](pyproject.toml)
[![Rust Engine](https://img.shields.io/badge/Rust-swb--core-black.svg)](vendor/swb-core/Cargo.toml)

影之诗：超凡世界（Shadowverse: Worlds Beyond / SVWB）**AI 搜索与强化学习训练框架**，覆盖 Rust 高性能模拟器引擎、非对称实体注意力网络（V5）、Colab 断点续训流水线、SV AiRENA 实盘对战桥接、统计门禁评估及本地只读参谋工具。

> **开源非商用声明（Noncommercial License）**
> 本项目原创代码采用 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 协议开源：**允许个人学习、学术研究、非营利技术交流、修改与非商业分发；严禁任何形式的商业用途、付费售卖、商业代打服务或闭源商用集成。**
>
> **免责声明**：本项目仅用于游戏 AI 算法（搜索、强化学习、不完全信息博弈）研究与 SV AiRENA 开放对战平台实验，与 Cygames 及游戏官方无任何关联。请遵守各平台服务条款，因不当使用引发的一切后果由使用者自行承担。

---

## 快速导航

- **模块地图与工程审查索引**：[AUDIT_MAP.md](AUDIT_MAP.md)
- **模型评测报告总表**：[models/INDEX.md](models/INDEX.md)（10 套过审模型配置与统计报告，二进制权重 `.pt`/`.onnx` 体积较大未入库，可通过本项目流水线复现训练）

## 核心能力

- **Rust 规则与搜索内核（`vendor/swb-core 2.2.0` → `svwb_ai/swb_core`）**：
  - 覆盖 **1,064 张卡牌 / 1,382 条规则**（含 **78 张 Set-10011** 全量新包卡与 2,048 词表槽位，剩余 984 槽），提供 `obs_v3`（1024B）、`oracle`（256B）、`action-112-v2` 动作空间、多线程 `BatchEnv` / `Teacher` / `NetServer`，内置精确**守护墙交换斩杀 DP（`ward_combat`）**、**残差价值 TD MLP（`residual_value`）**与统计学习起手换牌权重（`mulligan_weights.json`）。
- **16 套王牌构筑与高段位 Meta 联动（`data/decks/`, `svwb_ai/decks/svlabo_sync.py`）**：
  - `ace_decks.json` 注册 16 套王牌，`meta_archetypes.json` 收录 64 套天梯原型，支持 `rotation_s11` / `unlimited` 赛制严格隔离与 `svlabo` CR>=1850 高段位 Meta 定时同步合入对手画像。
- **SV AiRENA S11 实盘对战、`swbai-protocol` 与复盘采集（`svwb_ai/arena/`）**：
  - 连接池幂等分级重试、断点续打连战编排（`svwb_ai.arena.series`）、4-bit 换牌位掩码映射、日文片假名纹章自动识别（含 233 张 S11 日文卡名表 `data/arena_jp_card_names.json`）、三层未知卡防御 + 自动维修清单（`unknown_reporter`）、全明牌纯 2.2.0 复盘采集（`arena_s11_replays.npz`，320 局 29,032 条高分样本，97.87% 匹配率）以及 **`SZBAI/swbai-protocol`（Stdio JSON-Lines / WebSocket + RiichiLab 时间银行）**双赛制擂台适配器。
- **V5 强化学习训练与严苛统计门禁（`svwb_ai/rl/`, `svwb_ai/colab_pipeline/`）**：
  - `EntityActionNet`（2048 词表 + `15% card_id_dropout` + 离散手牌嵌入）、Teacher + Arena 混合蒸馏、PPO / Hard-PFSP 联赛、阶段级 SHA-256 原子断点续训（`--resume`）、Cost Guard、**5,000 次 Bootstrap 置信区间 + 双基线门禁 + 16-世界 CRN 可避免死亡率 + ONNX 等价性校验与差分审计（`diff_audit`）**。
- **三端外部只读感知、安全拟人操作器与多浮窗战术情报（`svwb_ai/{observer,overlay,actuator,missions}/`）**：
  - 纯外部只读支持 **Steam 国际服 + 国服高清 `.o` + MuMu 12（x86_64 PML4/FNV-1a 客机页表）**，4–8 线程 16MB 并行扫描与 25s 卡顿/牌库跳变重扫、5 次重试原子落盘；
  - 闭环拟人执行器支持 5 大出牌原语、默认关闭的后台安全模式（黑屏自动回退 + Win64 看门狗）、有界大厅自环/双确认/断线重连/防污染选卡与可视化校准器；
  - 分级零暗牌泄漏对手记牌器（`opponent_hand`）、40 张牌精确换牌与抽牌概率 DP（`key_probability`）+ `bundle.json` 1,382 规则直伤解析、只读 `BattleRootMpo` 回合时间轴（`replay_timeline`）与三块可拖动置顶穿透悬浮窗（`multi_windows`，`Alt+1/2/3` 快捷键）。
- **SVWB Studio 2.0 本地 7 页 Web 控制台与可选匿名众包模板（`svwb_ai/web/`, `cloudflare/telemetry_worker/`）**：
  - 零构建依赖的 **SVWB Studio 2.0** 七大工作台新增：**可视化桌面棋盘回放播放器**（5 槽双战场/真实攻血身材/进化高亮/进度条与中文动作流双向同步）、**`1064 / 2048` 词表水位**、**`unknown_cards_todo.md` 实况维修清单**、**Steam/Epic/国服 `.o` 自动发现与 `GameAssembly.dll` SHA-256 体检**、**日志预算（`<=10 文件 / <=50 MB`）自动轮转与一键全量脱敏诊断包导出**；保留四重防跨站门禁（Host / Origin / JSON Content-Type / `X-Studio-CSRF`）并提供**默认关闭、零 PII、严防 SSRF** 的 Cloudflare Worker + R2 匿名遥测模板。

## 实盘与评测参考（2026-12-29）

- **全仓自动化测试**：Rust 引擎测试 `17/17` + Python 回归测试 **275 项**全通过，覆盖 Waves 1–4 引擎/训练/门禁/三端观测/战术情报/多浮窗与 Studio 2.0 控制台。
- **SV AiRENA S11 实盘 80 局压测（4 套王牌 × 20 局，0 崩溃 / 0 换牌回退 / 0 409-400 报错）**：
  - 凯尔贝洛斯梦魇（`r_nightmare_cerb_s11`，纯搜索）：`12 胜 8 负`（`60.0%`，先手 `6-0`，均步耗 `799 ms`）
  - 人偶造物鱼（`r_portal_af1950_s11`，纯搜索）：`11 胜 9 负`（`55.0%`，0 未知卡局 `62.5%`，均步耗 `965 ms`）
  - 奇美拉土法（`r_witch_chimera2005_s11`，部署模式 200 局门禁 `+9.5%` / 95% CI `[+2.35%, +16.65%]` 通关）：天梯 `7 胜 13 负`（`35.0%`）
  - 奥契丝人灭鱼（`r_portal_orchis_s11`）：天梯 `6 胜 14 负`（`30.0%`，日志定位到人灭融合二级选项待完善）

## 目录结构

```text
svwb-ai/
├─ LICENSE                      # PolyForm Noncommercial License 1.0.0（开源非商用）
├─ README.md                    # 项目总览与快速开始
├─ AUDIT_MAP.md                 # 全仓模块地图与工程审查索引
├─ pyproject.toml               # Python 3.12 包配置与 pytest 设置
├─ svwb_ai/
│  ├─ arena/                    # SV AiRENA OpenAPI 客户端、实盘连打编排、状态双向桥与复盘采集
│  ├─ brain/                    # BrainRouter 路由、贝叶斯对手画像与远程大脑客户端
│  ├─ cards/                    # 异画 ID 归一化与中文卡名映射
│  ├─ colab_pipeline/           # Colab 源码打包、原子 outbox 断点续训与远端工作器
│  ├─ decks/                    # 双端卡组码编解码与牌组注册表
│  ├─ rl/                       # EntityActionNet、混合蒸馏、PPO/PFSP 联赛与统计门禁
│  ├─ observer/                 # 双端只读感知器与对局事件记账状态机
│  ├─ overlay/                  # Windows 置顶穿透参谋悬浮窗
│  ├─ actuator/                 # 16:9 坐标映射与闭环执行器
│  ├─ missions/                 # 每日任务调度与大厅驱动
│  ├─ web/                      # 本地 Web 控制台与静态前端
│  ├─ utils/                    # 原子 I/O 与安全权重加载工具
│  ├─ run_advisor.py            # 参谋 / Web 控制台总入口 CLI
│  └─ train_deck.py             # 卡组注册与训练任务清单生成 CLI
├─ cloudflare/telemetry_worker/ # 可选零 PII 匿名众包遥测 Cloudflare Worker + R2 模板（默认关闭）
├─ tools/colab_guard.py         # 本地非阻塞 Colab 巡检与增量备份守护工具
├─ vendor/swb-core/             # Rust 底层模拟器与搜索引擎（MIT License，2.2.0 / 1,064 卡 / 1,382 规则）
├─ data/                        # 卡牌映射、S11 日文卡名表、题库与高分复盘数据
├─ models/                      # 模型评测报告与总表索引（.pt/.onnx 权重不入库）
└─ tests/                       # 完整自动化回归测试套件
```

## 快速开始

### 1. 环境准备
- Python `>= 3.12`（推荐安装 `pip install -e .` 及 `torch`、`onnx`、`onnxruntime`、`pytest`）
- Rust 工具链（`cargo`，用于编译 `vendor/swb-core` Python 扩展）

### 2. 编译 Rust 底层引擎
**Windows (PowerShell)**：
```powershell
$env:PYO3_PYTHON = (Get-Command python).Source
cargo build --manifest-path vendor/swb-core/Cargo.toml --release --features python-numpy
Copy-Item vendor/swb-core/target/release/swb_core.dll svwb_ai/swb_core.pyd -Force
```

**Linux / Colab**：
```bash
cargo build --manifest-path vendor/swb-core/Cargo.toml --release --features python-numpy
cp vendor/swb-core/target/release/libswb_core.so svwb_ai/swb_core.so
```

### 3. 运行测试
```bash
# Python 回归测试
python -m pytest -q

# Rust 核心与 PyO3 测试
cargo test --manifest-path vendor/swb-core/Cargo.toml --locked
cargo test --manifest-path vendor/swb-core/Cargo.toml --locked --features python-numpy
```

### 4. 启动 SVWB Studio 本地控制台
```bash
# 启动本地 7 工作台 Web 控制台（默认 http://127.0.0.1:8765，若 8765 被占用可改 --port 8766）
python -m svwb_ai.web.server --host 127.0.0.1 --port 8765
```

### 5. SV AiRENA 实战与训练
```bash
# 演练单帧（零写入）
python -m svwb_ai.arena.live_bot --deck-id r_portal_af1950_s11 --dry-run

# 正式多局天梯连打（通过环境变量 SV_ARENA_API_KEY 或 --api-key-file 提供密钥）
python -m svwb_ai.arena.series \
  --agent-index 6 \
  --deck-id r_portal_af1950_s11 \
  --games 5 \
  --threads 4 \
  --out-jsonl logs/run.jsonl

# 生成训练任务清单
python -m svwb_ai.train_deck --help
```

## 致谢与第三方许可

- 本项目 `vendor/swb-core/` 目录下的 Rust 对局模拟器与搜索基础衍生自开源项目 **SWB-RL / swb-core**，保留其原始 **MIT License**（详见 [vendor/swb-core/LICENSE](vendor/swb-core/LICENSE)）。
- 其余原创训练流水线、神经网络架构、统计门禁、SV AiRENA 桥接与本地工具代码均依据根目录 **[LICENSE](LICENSE)**（PolyForm Noncommercial License 1.0.0）发布，严禁商用。
