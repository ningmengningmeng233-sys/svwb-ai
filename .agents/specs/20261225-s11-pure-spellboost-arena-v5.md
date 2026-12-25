# 需求验收契约：Ver 1.11.0 11弹「纯增」模拟器补全 + SV AiRENA 集成 + V5 离散增幅架构 + Colab GPU 实训

## 1. 目标范围
1. **模拟器 11 弹补全（`vendor/swb-core` + `svwb_ai/observer/`）**：
   - 在 `vendor/swb-core/data/bundle.json` **末尾**追加 5 张实测 `Ver 1.11.0`（Set `10011`）核心牌（保持 `0..981` 旧索引完全不变，零破坏既有 4 套 ONNX 模型）：
     - `11102310` 丘比特的一击（1费中立法术：选敌方1随从或主战者打1）
     - `11132120` 寒空的魔法猫头鹰（2费 1/1 巫师随从：入场曲抽1+手牌全体增幅1；进化时同入场曲）
     - `11132310` 海上漫步（3费巫师法术：魔力增幅费用-1；选我方1随从使其获得「无视【守护】进行攻击」）
     - `11134120` 极夜的轨迹·桃乐丝（12费 6/6 巫师随从：魔力增幅费用-1；入场曲所有手牌回牌组、抽6、手牌全体增幅6）
     - `11131310` 幻影强袭（7费巫师法术：魔力增幅费用-1；选敌方1随从破坏）
   - Rust 引擎 `Unit` 增加 `granted_ignores_ward: bool` 与 `OpKind::GrantIgnoresWard`（`"grant_ignores_ward"`），并重编本地 `svwb_ai/swb_core.pyd`。
   - 更新国服 `Ver 1.11.0` 默认路径自动探测（优先 `F:\pc11110` / 最新 `F:\pc11*` 与 Steam）。
2. **SV AiRENA (`https://sv-ai-arena.dev/`) 调研落地与训练赋能（`svwb_ai/arena/` + `data/decks/`）**：
   - 注册用户「纯增」40 张精确卡组 `u_rune_pure_spellboost_s11` 到 `data/decks/ace_decks.json` 与 `meta_archetypes.json`；
   - 实现 `svwb_ai/arena/sync_arena.py` 拉取 `https://api.sv-ai-arena.dev/api/leaderboard` 真实 1700–1917 Elo 高分构筑（筛选 100% 模拟器已支持卡组）注入 `meta_archetypes.json` 陪练池，并拉取高分 `spectate` 全明牌复盘统计落盘至 `data/decks/arena_s11_snapshot.json`；
   - 实现 `svwb_ai/arena/client.py` 预留 OpenAPI 自动对战客户端（支持用户以后填 API Key 直接打 Arena 排行榜）。
3. **V5 神经网络离散费用与增幅嵌入升级（`svwb_ai/rl/`）**：
   - `EntityActionNet` 增加可选 `use_discrete_hand_emb: bool = False`（旧权重默认 `False` 100% 向后兼容；V5 开启 `True`）：复用既有 `obs_v3` 手牌字节增加离散费用嵌入 `0..24`、离散魔力增幅嵌入 `0..31` 与当回合可用费用判定 `cost <= me_mana`，不改 ONNX 输入输出接口。
   - 打通 `distill.py` / `ppo_league.py` / `remote_worker.py` / `train_deck.py`。
4. **Colab GPU 实训与 5 道门禁交付**：
   - 上传更新后的 `swb-core` + V5 + Arena S11 陪练池至 Colab **A100 / L4 GPU**，实训 **`u_rune_pure_spellboost_s11`（「纯增」）** 并通过 5 道门禁，下载、SHA-256 校验、导出 `model.onnx`、本地挂载测速，**停机确认 `Rate: 0.00/hr`**，全量 pytest 通过后提交入库。
