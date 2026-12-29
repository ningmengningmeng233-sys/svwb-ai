(() => {
  const VALID_TABS = [
    "overview",
    "models",
    "airena",
    "replays",
    "engine",
    "sandbox",
    "missions",
  ];

  const studioState = {
    activeTab: "overview",
    loaded: {
      overview: false,
      models: false,
      airena: false,
      replays: false,
      engine: false,
    },
    modelsData: [],
    modelsFilter: "all",
    modelsSearch: "",
    selectedModelId: null,
    airenaState: null,
    airenaMode: "drill",
    airenaPollTimer: null,
    replaysData: [],
    replayDeckSummaries: [],
    replaySelectedDeck: "",
    replaySelectedResult: "",
    replaySearch: "",
    selectedReplayId: null,
    replayBoardFrames: [],
    replayBoardIndex: 0,
    replayPlayTimer: null,
    replayDetailReqSeq: 0,
    engineUnknowns: [],
    engineCardsDebounce: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeExternalUrl(raw) {
    if (!raw || typeof raw !== "string") return null;
    try {
      const parsed = new URL(raw, window.location.origin);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") {
        return parsed.href;
      }
    } catch (_err) {
      return null;
    }
    return null;
  }

  function setConnStatus(online, label) {
    const pill = $("studioConnPill");
    const text = $("studioConnText");
    if (!pill || !text) return;
    pill.classList.toggle("conn-online", Boolean(online));
    pill.classList.toggle("conn-offline", !online);
    text.textContent = label || (online ? "127.0.0.1 在线" : "服务离线");
  }

  function getStudioCsrfToken() {
    const meta = document.querySelector('meta[name="svwb-studio-csrf"]');
    return meta ? (meta.getAttribute("content") || "").trim() : "";
  }

  async function studioApi(url, method = "GET", payload = null) {
    const opts = { method, headers: {} };
    if (method !== "GET" && method !== "HEAD") {
      opts.headers["Content-Type"] = "application/json";
      const csrf = getStudioCsrfToken();
      if (csrf) {
        opts.headers["X-Studio-CSRF"] = csrf;
      }
      opts.body = JSON.stringify(payload !== null ? payload : {});
    }
    let resp;
    try {
      resp = await fetch(url, opts);
    } catch (err) {
      setConnStatus(false, "连接中断");
      throw new Error(`无法连接本地服务：${err.message}`);
    }
    let data = {};
    try {
      data = await resp.json();
    } catch (_err) {
      data = { ok: false, error: `响应非合法 JSON（HTTP ${resp.status}）` };
    }
    setConnStatus(true, "127.0.0.1 在线");
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || data.detail || `接口返回错误（HTTP ${resp.status}）`);
    }
    return data;
  }

  function formatPct(val, digits = 1) {
    if (val === null || val === undefined || val === "") return "--";
    const num = Number(val);
    if (!Number.isFinite(num)) return String(val);
    const scaled = Math.abs(num) <= 1 ? num * 100 : num;
    return `${scaled.toFixed(digits)}%`;
  }

  function formatDelta(val) {
    if (val === null || val === undefined || val === "") {
      return { text: "--", cls: "delta-flat" };
    }
    if (typeof val === "string" && (val.includes("%") || val.includes("pp"))) {
      const trimmed = val.trim();
      const cls = trimmed.startsWith("+")
        ? "delta-pos"
        : (trimmed.startsWith("-") ? "delta-neg" : "delta-flat");
      return { text: trimmed, cls };
    }
    const num = Number(val);
    if (!Number.isFinite(num)) return { text: String(val), cls: "delta-flat" };
    const scaled = Math.abs(num) <= 1 ? num * 100 : num;
    if (scaled > 0.05) {
      return { text: `+${scaled.toFixed(1)} pp`, cls: "delta-pos" };
    }
    if (scaled < -0.05) {
      return { text: `${scaled.toFixed(1)} pp`, cls: "delta-neg" };
    }
    return { text: `${scaled.toFixed(1)} pp`, cls: "delta-flat" };
  }

  function formatCi95(m) {
    if (m.ci95_low !== null && m.ci95_low !== undefined && m.ci95_high !== null && m.ci95_high !== undefined) {
      const lo = Number(m.ci95_low);
      const hi = Number(m.ci95_high);
      if (Number.isFinite(lo) && Number.isFinite(hi)) {
        const loPct = Math.abs(lo) <= 1 ? lo * 100 : lo;
        const hiPct = Math.abs(hi) <= 1 ? hi * 100 : hi;
        const fmt = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`;
        return `[${fmt(loPct)}, ${fmt(hiPct)}]`;
      }
    }
    return "--";
  }

  function formatMs(val) {
    if (val === null || val === undefined || val === "") return "--";
    const num = Number(val);
    if (!Number.isFinite(num)) return String(val);
    return `${Math.round(num)} ms`;
  }

  function formatTimestamp(ts) {
    if (!ts) return "--";
    const s = String(ts);
    return s.replace("T", " ").replace(/\.\d+Z$/, "Z").replace(/\+00:00$/, "Z");
  }

  function resolvePillClass(tone, statusText = "") {
    const t = String(tone || "").toLowerCase();
    if (t === "green" || t === "success" || t === "ok" || t === "pass" || t === "passed" || t === "done" || t === "completed") {
      return "pill-green";
    }
    if (t === "amber" || t === "warn" || t === "warning" || t === "active" || t === "in_progress" || t === "partial" || t === "waiting" || t === "running" || t === "stopping") {
      return "pill-amber";
    }
    if (t === "red" || t === "danger" || t === "error" || t === "fail" || t === "failed" || t === "blocked" || t === "rejected") {
      return "pill-red";
    }
    if (t === "accent" || t === "teal") {
      return "pill-accent";
    }
    if (t === "protected" || t === "sparring" || t === "pending" || t === "stopped") {
      return "pill-neutral";
    }
    const s = String(statusText || "").toLowerCase();
    if (/已签收|已上线|已过审|已过门禁|已就绪|已修复|已演练|已通关|通过|完成|胜|pass|ok|done|win|ready/.test(s)) return "pill-green";
    if (/进行中|验证|待联验|待演练|部分|少量|补齐|局部|warn|running|progress|partial/.test(s)) return "pill-amber";
    if (/受阻|未达标|失败|高危|重点待修|缺失|负|error|fail|loss|blocked/.test(s)) return "pill-red";
    return "pill-neutral";
  }

  /* ============================================================
     全局 7-Tab 切换协调
  ============================================================ */
  function switchTab(rawTab, opts = {}) {
    const tab = VALID_TABS.includes(rawTab)
      ? rawTab
      : (rawTab === "arena" ? "sandbox" : "overview");

    studioState.activeTab = tab;

    document.querySelectorAll(".studio-nav-tab[data-tab]").forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    document.querySelectorAll(".tab-panel[data-tab-panel]").forEach((panel) => {
      const visible = panel.dataset.tabPanel === tab;
      panel.classList.toggle("hidden", !visible);
    });

    if (!opts.skipHash && window.location.hash !== `#${tab}`) {
      try {
        history.replaceState(null, "", `#${tab}`);
      } catch (_err) {
        // 忽略受限上下文
      }
    }

    if (tab !== "airena") {
      stopAirenaPolling();
    }
    if (tab !== "replays") {
      stopReplayPlayback();
    }

    if (tab === "overview" && (!studioState.loaded.overview || opts.force)) {
      loadOverview();
    } else if (tab === "models" && (!studioState.loaded.models || opts.force)) {
      loadModels();
    } else if (tab === "airena") {
      if (!studioState.loaded.airena || opts.force) {
        loadAirenaState();
      } else {
        maybeStartAirenaPolling();
      }
    } else if (tab === "replays" && (!studioState.loaded.replays || opts.force)) {
      loadReplays();
    } else if (tab === "engine" && (!studioState.loaded.engine || opts.force)) {
      loadEngine();
    } else if (tab === "missions") {
      if (window.SVWBWorkbench && typeof window.SVWBWorkbench.loadMissionsPanel === "function") {
        window.SVWBWorkbench.loadMissionsPanel();
      }
    } else if (tab === "sandbox" && opts.force) {
      if (window.SVWBWorkbench && typeof window.SVWBWorkbench.initStatus === "function") {
        window.SVWBWorkbench.initStatus().catch(() => {});
      }
    }
  }

  /* ============================================================
     1. 总览与进度（GET /api/studio/overview）
  ============================================================ */
  function buildOverviewKpis(k) {
    const poolUsed = Number(k.engine_cards);
    const poolTotal = Math.max(1, Number(k.vocab_capacity));
    const poolPct = Math.round((poolUsed / poolTotal) * 100);

    return [
      {
        label: "过审 ONNX 模型",
        value: `${k.passed_models} / ${k.total_model_dirs}`,
        sub: `覆盖 ${k.ace_decks} 套王牌与 ${k.meta_decks} 套主流构筑`,
        badge: k.passed_models > 0 ? "已过门禁" : "待训练",
        tone: k.passed_models > 0 ? "green" : "neutral",
      },
      {
        label: "引擎卡池占用",
        value: `${poolUsed} / ${poolTotal}`,
        sub: `剩余 ${Math.max(0, poolTotal - poolUsed)} 槽位 · 日文卡名映射 ${k.jp_card_names} 条`,
        progress: poolPct,
        badge: `${poolPct}%`,
        tone: "accent",
      },
      {
        label: "AiRENA 实盘纯搜胜率",
        value: formatPct(k.pure_search_winrate),
        sub: `实盘共 ${k.live_total_games} 局（${k.live_wins} 胜 · 总胜率 ${formatPct(k.live_winrate)}）`,
      },
      {
        label: "未知卡遥测种类",
        value: String(k.unknown_card_types),
        sub: "实战日志捕获的待增量补齐卡牌与纹章",
        badge: k.unknown_card_types > 0 ? "增量补齐" : "全覆盖",
        tone: k.unknown_card_types > 0 ? "amber" : "green",
      },
    ];
  }

  function renderOverview(data) {
    const hero = data.hero;
    $("overviewHeroBadge").textContent = hero.badge;
    $("overviewHeroHeadline").textContent = hero.headline;
    $("overviewHeroSummary").textContent = hero.summary;
    $("overviewHeroFootnote").textContent = hero.footnote;

    const stages = data.stage_bar;
    const stageBar = $("overviewStageBar");
    stageBar.innerHTML = "";
    stages.forEach((st) => {
      const item = document.createElement("div");
      item.className = "stage-item";
      if (st.status === "active") item.classList.add("stage-active");
      else if (st.status === "done") item.classList.add("stage-done");

      item.innerHTML = `
        <div class="stage-item-head">
          <span class="stage-code">${escapeHtml(st.code)}</span>
          <span class="stage-status-tag">${escapeHtml(st.status_label)}</span>
        </div>
        <div class="stage-title">${escapeHtml(st.title)}</div>
        <div class="stage-desc" title="${escapeHtml(st.detail)}">${escapeHtml(st.detail)}</div>
      `;
      stageBar.appendChild(item);
    });

    const kpis = buildOverviewKpis(data.kpis);
    const kpiGrid = $("overviewKpiGrid");
    kpiGrid.innerHTML = "";
    kpis.forEach((kpi) => {
      const card = document.createElement("div");
      card.className = "kpi-card";

      const progressHtml = typeof kpi.progress === "number"
        ? `
          <div class="progress-track">
            <div class="progress-fill" style="width:${Math.max(0, Math.min(100, kpi.progress)).toFixed(1)}%"></div>
          </div>
        `
        : "";
      const tagHtml = kpi.badge
        ? `<span class="pill ${resolvePillClass(kpi.tone, kpi.badge)}">${escapeHtml(kpi.badge)}</span>`
        : "";

      card.innerHTML = `
        <div class="kpi-label">
          <span>${escapeHtml(kpi.label)}</span>
          ${tagHtml}
        </div>
        <div class="kpi-value">${escapeHtml(kpi.value)}</div>
        ${progressHtml}
        <div class="kpi-sub">${escapeHtml(kpi.sub)}</div>
      `;
      kpiGrid.appendChild(card);
    });

    const checklist = data.checklist;
    const doneCount = checklist.filter((item) => item.status === "done").length;
    $("overviewChecklistBadge").textContent = `${doneCount} / ${checklist.length} 已就绪`;

    const listBox = $("overviewChecklist");
    const emptyBox = $("overviewChecklistEmpty");
    listBox.innerHTML = "";
    if (!checklist.length) {
      emptyBox.classList.remove("hidden");
      return;
    }
    emptyBox.classList.add("hidden");

    checklist.forEach((item) => {
      const wrap = document.createElement("div");
      wrap.className = "checklist-item";

      const pillCls = resolvePillClass(item.status, item.status_label);
      const trigger = document.createElement("button");
      trigger.type = "button";
      trigger.className = "checklist-trigger";
      trigger.setAttribute("aria-expanded", "false");
      trigger.innerHTML = `
        <div class="checklist-left">
          <svg class="checklist-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="m9 18 6-6-6-6" />
          </svg>
          <span class="checklist-title">${escapeHtml(item.title)}</span>
        </div>
        <div class="checklist-right">
          ${item.metric ? `<span class="checklist-metric">${escapeHtml(item.metric)}</span>` : ""}
          <span class="pill ${pillCls}">${escapeHtml(item.status_label)}</span>
        </div>
      `;

      const detail = document.createElement("div");
      detail.className = "checklist-detail hidden";
      const p1 = document.createElement("p");
      p1.textContent = item.detail;
      detail.appendChild(p1);

      trigger.addEventListener("click", () => {
        const isOpen = wrap.classList.toggle("open");
        detail.classList.toggle("hidden", !isOpen);
        trigger.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });

      wrap.appendChild(trigger);
      wrap.appendChild(detail);
      listBox.appendChild(wrap);
    });
  }

  async function loadOverview() {
    $("overviewLoading").classList.remove("hidden");
    $("overviewError").classList.add("hidden");
    $("overviewContent").classList.add("hidden");
    try {
      const data = await studioApi("/api/studio/overview");
      renderOverview(data);
      studioState.loaded.overview = true;
      $("overviewLoading").classList.add("hidden");
      $("overviewContent").classList.remove("hidden");
    } catch (err) {
      $("overviewLoading").classList.add("hidden");
      $("overviewErrorMsg").textContent = err.message;
      $("overviewError").classList.remove("hidden");
    }
  }

  /* ============================================================
     2. 模型与策略（GET /api/studio/models）
  ============================================================ */
  function classifyModelBucket(m) {
    if (m.category === "passed") return "onnx";
    if (m.category === "protected") return "search_only";
    return "archived";
  }

  function formatModelLethalLegality(m) {
    const lethalPart = m.lethal_total > 0 ? `${m.lethal_solved}/${m.lethal_total}` : "--";
    const legPart = m.legality_games > 0 ? `${m.legality_errors} 错/${m.legality_games} 局` : "--";
    if (lethalPart === "--" && legPart === "--") return "--";
    return `${lethalPart} · ${legPart}`;
  }

  function renderModelsSummary(models, serverSummary) {
    const box = $("modelsSummaryPills");
    box.innerHTML = "";
    const onnxCount = serverSummary.passed;
    const searchCount = serverSummary.protected;
    const archivedCount = serverSummary.sparring + serverSummary.rejected_archived;
    const totalCount = models.length;

    const pills = [
      { label: `全部 ${totalCount}`, cls: "pill-neutral" },
      { label: `已过审 ONNX ${onnxCount}`, cls: "pill-green" },
      { label: `纯搜索保护 ${searchCount}`, cls: "pill-amber" },
      { label: `归档与陪练网 ${archivedCount}`, cls: "pill-neutral" },
    ];
    pills.forEach((p) => {
      const span = document.createElement("span");
      span.className = `pill ${p.cls} tabular-nums`;
      span.textContent = p.label;
      box.appendChild(span);
    });
  }

  function renderModelDetail(model) {
    const drawer = $("modelDetailDrawer");
    if (!model) {
      drawer.classList.add("hidden");
      return;
    }
    drawer.classList.remove("hidden");
    $("modelDetailTitle").textContent = `${model.model_id} · ${model.deck_name}`;
    const subParts = [
      model.selected_stage ? `阶段 ${model.selected_stage}` : "",
      model.eval_mode ? `评测模式 ${model.eval_mode}` : "",
      model.opponent_pool ? `对手池 ${model.opponent_pool}` : "",
    ].filter(Boolean);
    $("modelDetailSubtitle").textContent = subParts.join(" · ") || "门禁评测报告与配置指纹明细";

    const entries = [
      ["模型标识", model.model_id],
      ["状态", model.status_label],
      ["CRN 候选胜率", formatPct(model.candidate_winrate)],
      ["纯搜基线胜率", formatPct(model.baseline_winrate)],
      ["胜率差", formatDelta(model.winrate_delta).text],
      ["95% 置信区间", formatCi95(model)],
      ["CRN 评测场次", model.crn_games > 0 ? String(model.crn_games) : "--"],
      ["P95 延迟", formatMs(model.latency_ms_p95)],
      ["斩杀 / 合法性", formatModelLethalLegality(model)],
      ["权重体积", `${model.has_onnx ? `ONNX ${model.onnx_mb} MB` : "无 ONNX"} · ${model.has_pt ? `PT ${model.pt_mb} MB` : "无 PT"}`],
      ["运行标识 / 指纹", model.run_id || "--"],
      ["报告路径", model.report_path || "--"],
    ];

    const body = $("modelDetailBody");
    body.innerHTML = "";
    entries.forEach(([label, val]) => {
      const cell = document.createElement("div");
      cell.className = "detail-kv";
      cell.innerHTML = `
        <span class="detail-kv-label">${escapeHtml(label)}</span>
        <div class="detail-kv-val tabular-nums">${escapeHtml(val)}</div>
      `;
      body.appendChild(cell);
    });
  }

  function renderModelsTable() {
    const filter = studioState.modelsFilter;
    const kw = studioState.modelsSearch.trim().toLowerCase();

    const filtered = studioState.modelsData.filter((m) => {
      if (filter !== "all" && classifyModelBucket(m) !== filter) return false;
      if (kw) {
        const hay = `${m.model_id} ${m.deck_name} ${m.status_label} ${m.verdict}`.toLowerCase();
        if (!hay.includes(kw)) return false;
      }
      return true;
    });

    const wrap = $("modelsTableWrap");
    const empty = $("modelsEmpty");
    const tbody = $("modelsTableBody");
    tbody.innerHTML = "";

    if (!filtered.length) {
      wrap.classList.add("hidden");
      empty.classList.remove("hidden");
      renderModelDetail(null);
      return;
    }

    empty.classList.add("hidden");
    wrap.classList.remove("hidden");

    filtered.forEach((m) => {
      const pillCls = resolvePillClass(m.category, m.status_label);
      const deltaInfo = formatDelta(m.winrate_delta);
      const lethalStr = formatModelLethalLegality(m);

      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      if (studioState.selectedModelId === m.model_id) {
        tr.classList.add("selected-row");
      }
      tr.innerHTML = `
        <td class="mono-text">${escapeHtml(m.model_id)}</td>
        <td>${escapeHtml(m.deck_name)}</td>
        <td><span class="pill ${pillCls}">${escapeHtml(m.status_label)}</span></td>
        <td class="num-col">${escapeHtml(formatPct(m.candidate_winrate))}</td>
        <td class="num-col">${escapeHtml(formatPct(m.baseline_winrate))}</td>
        <td class="num-col ${deltaInfo.cls}">${escapeHtml(deltaInfo.text)}</td>
        <td class="num-col mono-text">${escapeHtml(formatCi95(m))}</td>
        <td class="num-col">${escapeHtml(lethalStr)}</td>
        <td class="num-col">${escapeHtml(formatMs(m.latency_ms_p95))}</td>
      `;
      tr.addEventListener("click", () => {
        if (studioState.selectedModelId === m.model_id) {
          studioState.selectedModelId = null;
          renderModelDetail(null);
        } else {
          studioState.selectedModelId = m.model_id;
          renderModelDetail(m);
        }
        renderModelsTable();
      });
      tbody.appendChild(tr);
    });
  }

  async function loadModels() {
    $("modelsLoading").classList.remove("hidden");
    $("modelsError").classList.add("hidden");
    $("modelsEmpty").classList.add("hidden");
    $("modelsTableWrap").classList.add("hidden");
    $("modelDetailDrawer").classList.add("hidden");
    try {
      const data = await studioApi("/api/studio/models");
      studioState.modelsData = data.models;
      studioState.loaded.models = true;
      renderModelsSummary(studioState.modelsData, data.summary);
      $("modelsLoading").classList.add("hidden");
      renderModelsTable();
    } catch (err) {
      $("modelsLoading").classList.add("hidden");
      $("modelsErrorMsg").textContent = err.message;
      $("modelsError").classList.remove("hidden");
    }
  }

  /* ============================================================
     3. AiRENA 演练与实战（/api/studio/airena/*）
  ============================================================ */
  function readAirenaLocks(st) {
    return {
      allowNetwork: Boolean(st?.locks?.allow_network),
      allowRated: Boolean(st?.locks?.allow_rated),
    };
  }

  function stopAirenaPolling() {
    if (studioState.airenaPollTimer) {
      clearInterval(studioState.airenaPollTimer);
      studioState.airenaPollTimer = null;
    }
  }

  function maybeStartAirenaPolling() {
    const job = studioState.airenaState?.active_job;
    const running = Boolean(job && (job.status === "running" || job.status === "stopping"));
    if (running && studioState.activeTab === "airena") {
      if (!studioState.airenaPollTimer) {
        studioState.airenaPollTimer = setInterval(() => {
          if (document.hidden || studioState.activeTab !== "airena") return;
          loadAirenaState(true);
        }, 2500);
      }
    } else {
      stopAirenaPolling();
    }
  }

  function updateAirenaModeUI() {
    const mode = studioState.airenaMode;
    document.querySelectorAll("[data-airena-mode-card]").forEach((card) => {
      const active = card.dataset.airenaModeCard === mode;
      card.classList.toggle("active", active);
      const radio = card.querySelector('input[type="radio"]');
      if (radio) radio.checked = active;
    });

    $("airenaDrillPane").classList.toggle("hidden", mode !== "drill");
    $("airenaRoomPane").classList.toggle("hidden", mode !== "room");
    $("airenaRatedPane").classList.toggle("hidden", mode !== "rated");
    updateAirenaButtonsState();
  }

  function updateAirenaButtonsState() {
    const st = studioState.airenaState;
    const { allowNetwork: allowNet, allowRated } = readAirenaLocks(st);
    const keySet = Boolean(st?.api_key_set);
    const job = st?.active_job;
    const running = Boolean(job && (job.status === "running" || job.status === "stopping"));

    const roomMissing = [];
    if (!allowNet) roomMissing.push("需先开启右侧「允许联网」安全锁");
    if (!keySet) roomMissing.push("需先写入内存临时 API Key");
    const roomCode = ($("roomCodeInput")?.value || "").trim();
    if (!roomCode) roomMissing.push("需填写房间口令");

    const roomNotice = $("roomGuardNotice");
    if (roomMissing.length && !running) {
      roomNotice.textContent = `当前未满足启动条件：${roomMissing.join("；")}`;
      roomNotice.classList.remove("hidden");
    } else {
      roomNotice.classList.add("hidden");
    }
    $("btnStartRoom").disabled = running || !allowNet || !keySet || !roomCode;
    $("btnStopRoom").classList.toggle("hidden", !running);

    const ratedMissing = [];
    if (!allowNet) ratedMissing.push("需开启「允许联网」");
    if (!allowRated) ratedMissing.push("需开启「允许排位」");
    if (!keySet) ratedMissing.push("需写入内存临时 API Key");
    const confirmVal = ($("ratedConfirmInput")?.value || "").trim();
    if (confirmVal !== "RATED") ratedMissing.push("需手动输入大写 RATED");

    const ratedNotice = $("ratedGuardNotice");
    if (ratedMissing.length && !running) {
      ratedNotice.textContent = `安全锁拦截中：${ratedMissing.join("；")}`;
      ratedNotice.classList.remove("hidden");
    } else {
      ratedNotice.classList.add("hidden");
    }
    $("btnStartRated").disabled = running || !allowNet || !allowRated || !keySet || confirmVal !== "RATED";
    $("btnStopRated").classList.toggle("hidden", !running);

    $("btnRunDrill").disabled = running;
    $("btnStopJobGlobal").classList.toggle("hidden", !running);
  }

  function renderDrillReport(report) {
    const box = $("drillReportBox");
    const list = $("drillReportList");
    const summaryPill = $("drillReportSummaryPill");
    if (!report) {
      box.classList.add("hidden");
      return;
    }
    const checks = Array.isArray(report.checks) ? report.checks : [];
    if (!checks.length && !report.summary) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    const allOk = report.passed === true && checks.every((c) => c.passed === true);
    summaryPill.className = `pill ${allOk ? "pill-green" : "pill-red"}`;
    summaryPill.textContent = allOk ? "全部通过" : "存在异常项";

    list.innerHTML = "";
    checks.forEach((chk) => {
      const ok = chk.passed === true;
      const skipped = chk.injected === false;
      const row = document.createElement("div");
      row.className = "drill-check-row";
      const pillCls = skipped ? "pill-neutral" : (ok ? "pill-green" : "pill-red");
      const pillText = skipped ? "跳过" : (ok ? "通过" : "失败");
      row.innerHTML = `
        <div>
          <div class="drill-check-name mono-text">${escapeHtml(chk.name)}</div>
          <div class="drill-check-detail">${escapeHtml(chk.detail)}</div>
        </div>
        <span class="pill ${pillCls}">${pillText}</span>
      `;
      list.appendChild(row);
    });
  }

  function renderAirenaState(data) {
    studioState.airenaState = data;
    const nowStr = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    $("airenaSyncTime").textContent = `最近同步 ${nowStr}`;

    const { allowNetwork: allowNet, allowRated } = readAirenaLocks(data);
    const dataIsolated = Boolean(data.data_isolated);

    $("pfGitValue").textContent = data.data_dir ? `${data.data_dir.split("/").slice(-1)[0]} 与 Git 隔离` : "运行数据已隔离";
    $("pfGitPill").className = `pill ${dataIsolated ? "pill-green" : "pill-amber"}`;
    $("pfGitPill").textContent = dataIsolated ? "已隔离" : "待确认";

    $("pfNetValue").textContent = allowNet ? "已放行外网请求" : "本地离线保护";
    $("pfNetPill").className = `pill ${allowNet ? "pill-amber" : "pill-neutral"}`;
    $("pfNetPill").textContent = allowNet ? "已开启" : "已锁定";

    $("pfRatedValue").textContent = allowRated ? "允许天梯计分" : "排位已禁止";
    $("pfRatedPill").className = `pill ${allowRated ? "pill-red" : "pill-neutral"}`;
    $("pfRatedPill").textContent = allowRated ? "高危开启" : "已锁定";

    const keySet = Boolean(data.api_key_set);
    const keyMasked = data.api_key_masked;
    $("pfKeyValue").textContent = keyMasked;
    $("pfKeyPill").className = `pill ${keySet ? "pill-green" : "pill-amber"}`;
    $("pfKeyPill").textContent = keySet ? "已写入内存" : "未设置";

    const preflight = data.preflight;
    if (preflight) {
      const pfOk = preflight.reachable === true && !preflight.error;
      const ver = preflight.rules_version || (pfOk ? "连通正常" : "不可达");
      $("pfRulesValue").textContent = ver;
      $("pfRulesPill").className = `pill ${pfOk ? "pill-green" : "pill-red"}`;
      $("pfRulesPill").textContent = pfOk ? "已连通" : "预检失败";

      const box = $("preflightResultBox");
      if (!pfOk) {
        box.textContent = `预检未通过：${preflight.error || `HTTP ${preflight.status_code ?? "--"}`}`;
      } else {
        box.textContent = `预检通过：规则版本 ${ver} · 延迟 ${formatMs(preflight.elapsed_ms)}（${formatTimestamp(preflight.checked_at_utc)}）`;
      }
    } else {
      $("pfRulesValue").textContent = "未执行";
      $("pfRulesPill").className = "pill pill-neutral";
      $("pfRulesPill").textContent = "待预检";
    }

    const job = data.active_job;
    const jobStatus = job ? job.status : "";
    const running = jobStatus === "running" || jobStatus === "stopping";
    const statusMap = {
      running: "运行中",
      stopping: "正在中止",
      completed: "已完成",
      stopped: "已中止",
      failed: "异常结束",
    };
    const jobStatusText = statusMap[jobStatus] || "待机";
    $("pfJobValue").textContent = job ? `${job.mode} · ${job.strategy}` : "空闲待机";
    $("pfJobPill").className = `pill ${running ? "pill-amber" : resolvePillClass(jobStatus, jobStatusText)}`;
    $("pfJobPill").textContent = jobStatusText;
    $("airenaJobBadge").className = $("pfJobPill").className;
    $("airenaJobBadge").textContent = jobStatusText;

    $("lockAllowNetwork").checked = allowNet;
    $("lockAllowRated").checked = allowRated;
    $("lockAllowRated").disabled = !allowNet;
    $("airenaApiBase").textContent = data.api_base;
    $("airenaKeyStatus").textContent = keySet ? `${keyMasked}（仅内存）` : keyMasked;

    const stratSel = $("airenaStrategySelect");
    const strategies = data.strategies;
    const prevVal = stratSel.value;
    if (strategies.length) {
      stratSel.innerHTML = "";
      strategies.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.label} [${s.routed_mode}]`;
        stratSel.appendChild(opt);
      });
      if (prevVal && Array.from(stratSel.options).some((o) => o.value === prevVal)) {
        stratSel.value = prevVal;
      }
    }

    const history = data.history;
    const latestDrill = history.find((h) => h.mode === "offline_drill");
    if (latestDrill) {
      renderDrillReport(latestDrill);
    }

    const livePanel = $("airenaLivePanel");
    const logs = job ? job.tail_logs : [];
    if (running || logs.length) {
      livePanel.classList.remove("hidden");
      $("airenaLiveTitle").textContent = running ? `任务运行中：${job.mode}` : `最近任务状态：${jobStatusText}`;
      $("airenaLiveSub").textContent = job ? job.out_jsonl : "";
      $("airenaLiveLogs").textContent = logs.length ? logs.join("\n") : "等待日志输出…";
    } else {
      livePanel.classList.add("hidden");
    }

    $("airenaHistoryCount").textContent = `${history.length} 条记录`;
    const histEmpty = $("airenaHistoryEmpty");
    const histWrap = $("airenaHistoryTableWrap");
    const histBody = $("airenaHistoryBody");
    histBody.innerHTML = "";

    if (!history.length) {
      histEmpty.classList.remove("hidden");
      histWrap.classList.add("hidden");
    } else {
      histEmpty.classList.add("hidden");
      histWrap.classList.remove("hidden");
      const modeNameMap = {
        offline_drill: "离线容错演练",
        room: "房间对战",
        rated: "排位匹配",
      };
      history.forEach((h) => {
        const tr = document.createElement("tr");
        const ts = formatTimestamp(h.timestamp_utc);
        const modeLabel = modeNameMap[h.mode] || h.mode;
        const isPass = h.passed === true;
        const stText = isPass ? "通过" : "异常";
        const pillCls = isPass ? "pill-green" : "pill-red";

        tr.innerHTML = `
          <td class="mono-text">${escapeHtml(ts)}</td>
          <td>${escapeHtml(modeLabel)}</td>
          <td class="mono-text">${escapeHtml(h.strategy)}</td>
          <td><span class="pill ${pillCls}">${escapeHtml(stText)}</span></td>
          <td>${escapeHtml(h.summary)}</td>
          <td class="num-col">${escapeHtml(formatMs(h.elapsed_ms))}</td>
        `;
        histBody.appendChild(tr);
      });
    }

    updateAirenaButtonsState();
    maybeStartAirenaPolling();
  }

  async function loadAirenaState(silent = false) {
    if (!silent) {
      $("airenaError").classList.add("hidden");
    }
    try {
      const data = await studioApi("/api/studio/airena/state");
      studioState.loaded.airena = true;
      renderAirenaState(data);
    } catch (err) {
      if (!silent) {
        $("airenaErrorMsg").textContent = err.message;
        $("airenaError").classList.remove("hidden");
      }
    }
  }

  async function updateAirenaLocks(payload, msgEl) {
    try {
      const res = await studioApi("/api/studio/airena/locks", "POST", payload);
      if (msgEl) msgEl.textContent = res.message || "安全锁与密钥状态已更新";
      renderAirenaState(res.state || res);
    } catch (err) {
      if (msgEl) msgEl.textContent = `更新失败：${err.message}`;
      await loadAirenaState(true);
    }
  }

  async function runAirenaDrill() {
    const btn = $("btnRunDrill");
    const msg = $("drillStatusMsg");
    const inject400 = $("drillInject400").checked;
    const inject409 = $("drillInject409").checked;
    const injectTimeout = $("drillInjectTimeout").checked;
    const seed = Number($("drillSeedInput").value || 2026);
    const strategy = $("airenaStrategySelect").value;

    btn.disabled = true;
    msg.textContent = "正在执行离线容错演练与协议故障注入校验…";
    try {
      const res = await studioApi("/api/studio/airena/drill", "POST", {
        strategy,
        seed,
        inject_400: inject400,
        inject_409: inject409,
        inject_timeout: injectTimeout,
      });
      const report = res.record;
      renderDrillReport(report);
      msg.textContent = report.summary;
      await loadAirenaState(true);
    } catch (err) {
      msg.textContent = `演练失败：${err.message}`;
    } finally {
      updateAirenaButtonsState();
    }
  }

  async function startAirenaJob(mode) {
    const strategy = $("airenaStrategySelect").value;
    let payload = { mode, strategy };
    if (mode === "room") {
      payload = {
        ...payload,
        room_key: ($("roomCodeInput").value || "").trim(),
        games: Number($("roomGamesInput").value || 5),
        threads: Number($("roomThreadsInput").value || 6),
        agent_index: 6,
      };
    } else if (mode === "rated") {
      const confirmText = ($("ratedConfirmInput").value || "").trim();
      if (confirmText !== "RATED") return;
      payload = {
        ...payload,
        agent_index: Number($("ratedAgentInput").value || 6),
        games: Number($("ratedGamesInput").value || 10),
        threads: Number($("ratedThreadsInput").value || 6),
        confirm_text: confirmText,
      };
    }

    $("airenaError").classList.add("hidden");
    try {
      const res = await studioApi("/api/studio/airena/start", "POST", payload);
      if (mode === "rated") {
        $("ratedConfirmInput").value = "";
      }
      if (res.state) {
        renderAirenaState(res.state);
      } else {
        await loadAirenaState(true);
      }
    } catch (err) {
      $("airenaErrorMsg").textContent = err.message;
      $("airenaError").classList.remove("hidden");
    }
  }

  async function stopAirenaJob() {
    try {
      const res = await studioApi("/api/studio/airena/stop", "POST", {});
      if (res.state) {
        renderAirenaState(res.state);
      } else {
        await loadAirenaState(true);
      }
    } catch (err) {
      $("airenaErrorMsg").textContent = `中止任务失败：${err.message}`;
      $("airenaError").classList.remove("hidden");
    }
  }

  async function runAirenaPreflight() {
    const btn = $("btnRunPreflight");
    const box = $("preflightResultBox");
    btn.disabled = true;
    box.textContent = "正在请求远端 /rules-version 规则版本…";
    try {
      const res = await studioApi("/api/studio/airena/preflight", "POST", {});
      const pf = res.preflight;
      if (!pf.reachable || pf.error) {
        box.textContent = `预检未通过：${pf.error || `HTTP ${pf.status_code ?? "--"}`}`;
      } else {
        box.textContent = `预检通过：规则版本 ${pf.rules_version} · 延迟 ${formatMs(pf.elapsed_ms)}`;
      }
      await loadAirenaState(true);
    } catch (err) {
      box.textContent = `预检失败：${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  /* ============================================================
     4. 中文战报复盘（GET /api/studio/replays & /detail）
  ============================================================ */
  function normalizeReplayResult(raw) {
    const s = String(raw || "").toLowerCase();
    if (s === "win" || s === "w" || s === "1" || s === "胜" || s === "胜利") {
      return { key: "win", label: "胜", cls: "pill-green" };
    }
    if (s === "loss" || s === "lose" || s === "l" || s === "0" || s === "负" || s === "失败") {
      return { key: "loss", label: "负", cls: "pill-red" };
    }
    return { key: "other", label: raw ? String(raw) : "未知", cls: "pill-neutral" };
  }

  function renderReplayDeckSummaries() {
    const strip = $("replayDeckSummaries");
    const select = $("replayDeckFilter");
    strip.innerHTML = "";

    const prevSelect = studioState.replaySelectedDeck;
    select.innerHTML = '<option value="">全部卡组</option>';

    const seenDecks = new Set();
    studioState.replayDeckSummaries.forEach((d) => {
      const deckId = d.deck_id;
      const subModel = d.routed_model ? ` · ${d.routed_model}` : "";

      if (!seenDecks.has(deckId)) {
        seenDecks.add(deckId);
        const opt = document.createElement("option");
        opt.value = deckId;
        opt.textContent = deckId;
        select.appendChild(opt);
      }

      const card = document.createElement("button");
      card.type = "button";
      card.className = "deck-summary-card";
      if (studioState.replaySelectedDeck === deckId) {
        card.classList.add("active");
      }
      card.innerHTML = `
        <span class="deck-summary-name" title="${escapeHtml(deckId)}">${escapeHtml(deckId)}</span>
        <span class="deck-summary-wr">${escapeHtml(formatPct(d.win_rate))}</span>
        <span class="deck-summary-meta">${escapeHtml(d.games)} 局 (${escapeHtml(d.wins)}胜) · 均步 ${escapeHtml(formatMs(d.avg_decision_ms))}${escapeHtml(subModel)}</span>
      `;
      card.addEventListener("click", () => {
        studioState.replaySelectedDeck = studioState.replaySelectedDeck === deckId ? "" : deckId;
        $("replayDeckFilter").value = studioState.replaySelectedDeck;
        renderReplayDeckSummaries();
        renderReplaysTable();
      });
      strip.appendChild(card);
    });

    select.value = prevSelect;
  }

  function renderReplaysTable() {
    const deckFilter = studioState.replaySelectedDeck;
    const resFilter = studioState.replaySelectedResult;
    const kw = studioState.replaySearch.trim().toLowerCase();

    const filtered = studioState.replaysData.filter((r) => {
      if (deckFilter && r.deck_id !== deckFilter) return false;
      const resInfo = normalizeReplayResult(r.result);
      if (resFilter && resInfo.key !== resFilter) return false;
      if (kw) {
        if (!r.game_id.toLowerCase().includes(kw) && !r.deck_id.toLowerCase().includes(kw)) return false;
      }
      return true;
    });

    $("replayFilteredCount").textContent = `${filtered.length} / ${studioState.replaysData.length}`;
    const wrap = $("replaysTableWrap");
    const empty = $("replaysEmpty");
    const tbody = $("replaysTableBody");
    tbody.innerHTML = "";

    if (!filtered.length) {
      wrap.classList.add("hidden");
      empty.classList.remove("hidden");
      return;
    }

    empty.classList.add("hidden");
    wrap.classList.remove("hidden");

    filtered.forEach((r) => {
      const gid = r.game_id;
      const resInfo = normalizeReplayResult(r.result);
      const firstLabel = r.your_seat === 0 ? "先手" : (r.your_seat === 1 ? "后手" : "--");

      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      if (studioState.selectedReplayId === gid) {
        tr.classList.add("selected-row");
      }
      tr.innerHTML = `
        <td class="mono-text" title="${escapeHtml(gid)}">${escapeHtml(gid.length > 14 ? `${gid.slice(0, 12)}…` : gid)}</td>
        <td title="${escapeHtml(r.deck_id)}">${escapeHtml(r.deck_id)}</td>
        <td><span class="pill ${resInfo.cls}">${escapeHtml(resInfo.label)}</span></td>
        <td>${escapeHtml(firstLabel)}</td>
        <td class="num-col">${escapeHtml(r.turns)}</td>
        <td class="num-col">${escapeHtml(formatMs(r.avg_decision_ms))}</td>
        <td class="num-col">${escapeHtml(r.unknown_cards)}</td>
        <td><span class="pill ${Number(r.mull_fallbacks) > 0 ? "pill-amber" : "pill-neutral"} tabular-nums">${Number(r.mull_fallbacks) > 0 ? `回退 ${escapeHtml(Number(r.mull_fallbacks))}` : "正常"}</span></td>
      `;
      tr.addEventListener("click", () => {
        studioState.selectedReplayId = gid;
        renderReplaysTable();
        loadReplayDetail(r);
      });
      tbody.appendChild(tr);
    });
  }

  function stopReplayPlayback() {
    if (studioState.replayPlayTimer) {
      clearInterval(studioState.replayPlayTimer);
      studioState.replayPlayTimer = null;
    }
    const btn = $("btnBoardPlayPause");
    if (btn) btn.textContent = "播放";
  }

  function renderBoardLane(containerId, cards) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = "";
    const list = Array.isArray(cards) ? cards.slice(0, 5) : [];
    for (let i = 0; i < 5; i++) {
      const slot = document.createElement("div");
      const unit = list[i];
      if (!unit) {
        slot.className = "board-slot-card slot-empty";
        slot.textContent = "空槽";
      } else {
        let cls = "board-slot-card";
        if (unit.super_evolved) cls += " slot-super";
        else if (unit.evolved) cls += " slot-evolved";
        slot.className = cls;
        const badge = unit.super_evolved
          ? "超进化"
          : (unit.evolved ? "进化" : (unit.kind === "amulet" ? "护符" : "随从"));
        const stat = unit.kind === "amulet" ? "护符" : `${unit.atk ?? 0}/${unit.hp ?? 0}`;
        slot.innerHTML = `
          <div class="slot-card-name" title="${escapeHtml(unit.name)}">${escapeHtml(unit.name)}</div>
          <div class="slot-card-foot tabular-nums">
            <span>${escapeHtml(badge)}</span>
            <strong>${escapeHtml(stat)}</strong>
          </div>
        `;
      }
      el.appendChild(slot);
    }
  }

  function renderHandStrip(containerId, cards, labelPrefix) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = "";
    const list = Array.isArray(cards) ? cards : [];
    if (!list.length) {
      el.innerHTML = `<span class="meta-text">${escapeHtml(labelPrefix)}：暂无已记录手牌</span>`;
      return;
    }
    const labelEl = document.createElement("span");
    labelEl.className = "meta-text";
    labelEl.textContent = `${labelPrefix}：`;
    el.appendChild(labelEl);
    list.forEach((name) => {
      const chip = document.createElement("span");
      chip.className = "board-hand-chip";
      chip.title = String(name);
      chip.textContent = String(name);
      el.appendChild(chip);
    });
  }

  function renderCrestsStrip(containerId, crests) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = "";
    (Array.isArray(crests) ? crests : []).forEach((c) => {
      const span = document.createElement("span");
      span.className = "pill pill-neutral";
      span.textContent = String(c);
      el.appendChild(span);
    });
  }

  function seekReplayFrame(rawIndex) {
    const frames = studioState.replayBoardFrames;
    const player = $("replayBoardPlayer");
    if (!player || !frames.length) {
      player?.classList.add("hidden");
      return;
    }
    player.classList.remove("hidden");
    const idx = Math.max(0, Math.min(frames.length - 1, Number(rawIndex) || 0));
    studioState.replayBoardIndex = idx;
    const fr = frames[idx];

    $("bpOppHp").textContent = `HP ${fr.opp.hp}`;
    $("bpOppPp").textContent = `PP ${fr.opp.pp}/${fr.opp.max_pp}`;
    $("bpOppEvo").textContent = `EP ${fr.opp.evo} · SEP ${fr.opp.super_evo}`;
    $("bpMeHp").textContent = `HP ${fr.me.hp}`;
    $("bpMePp").textContent = `PP ${fr.me.pp}/${fr.me.max_pp}`;
    $("bpMeEvo").textContent = `EP ${fr.me.evo} · SEP ${fr.me.super_evo}`;
    $("bpTurnBadge").textContent = `T${fr.turn}`;
    $("bpStepCaption").textContent = `#${fr.seq} [${fr.actor_label}] ${fr.text}`;
    $("bpFrameCounter").textContent = `${idx + 1} / ${frames.length}`;

    const scrubber = $("replayBoardScrubber");
    if (scrubber) {
      scrubber.max = String(Math.max(0, frames.length - 1));
      scrubber.value = String(idx);
    }

    renderCrestsStrip("bpOppCrests", fr.opp.crests);
    renderCrestsStrip("bpMeCrests", fr.me.crests);
    renderHandStrip("bpOppHand", fr.opp.hand, "对手公开牌");
    renderHandStrip("bpMeHand", fr.me.hand, "我方记录牌");
    renderBoardLane("bpOppBoard", fr.opp.board);
    renderBoardLane("bpMeBoard", fr.me.board);

    // 双向高亮同步中文动作流中的当前步骤（仅在步骤容器内平滑定位，不扯动外层视口）
    const streamBox = $("readerBody");
    const stepNodes = document.querySelectorAll("#readerBody .replay-turn-lines li[data-step-idx]");
    stepNodes.forEach((li) => {
      const active = Number(li.dataset.stepIdx) === idx;
      li.classList.toggle("step-active", active);
      if (active && streamBox) {
        const boxRect = streamBox.getBoundingClientRect();
        const itemRect = li.getBoundingClientRect();
        const offsetTop = itemRect.top - boxRect.top + streamBox.scrollTop;
        const targetScroll = Math.max(0, offsetTop - Math.max(40, streamBox.clientHeight * 0.35));
        streamBox.scrollTop = targetScroll;
      }
    });
  }

  function toggleReplayPlayback() {
    if (studioState.replayPlayTimer) {
      stopReplayPlayback();
      return;
    }
    const frames = studioState.replayBoardFrames;
    if (!frames.length) return;
    if (studioState.replayBoardIndex >= frames.length - 1) {
      seekReplayFrame(0);
    }
    const btn = $("btnBoardPlayPause");
    if (btn) btn.textContent = "暂停";
    const intervalMs = Math.max(250, Number($("bpSpeedSelect")?.value || 1200));
    studioState.replayPlayTimer = setInterval(() => {
      if (studioState.replayBoardIndex >= studioState.replayBoardFrames.length - 1) {
        stopReplayPlayback();
        return;
      }
      seekReplayFrame(studioState.replayBoardIndex + 1);
    }, intervalMs);
  }

  function renderReplayBodyStream(detail) {
    stopReplayPlayback();
    const box = $("readerBody");
    box.innerHTML = "";
    studioState.replayBoardFrames = Array.isArray(detail.board_frames) ? detail.board_frames : [];
    studioState.replayBoardIndex = 0;

    // 后端直接返回结构化 steps: [{ seq, actor, text }]
    if (Array.isArray(detail.steps) && detail.steps.length) {
      const block = document.createElement("div");
      block.className = "replay-turn-block";
      const titleEl = document.createElement("div");
      titleEl.className = "replay-turn-title";
      titleEl.textContent = detail.header || `全中文逐回合动作流（共 ${detail.steps.length} 步）`;
      block.appendChild(titleEl);

      const ol = document.createElement("ol");
      ol.className = "replay-turn-lines";
      detail.steps.forEach((step, idx) => {
        const li = document.createElement("li");
        li.dataset.stepIdx = String(idx);
        const seqStr = step.seq !== undefined ? `#${step.seq} ` : "";
        const actorStr = step.actor ? `[${step.actor}] ` : "";
        li.textContent = `${seqStr}${actorStr}${step.text || ""}`;
        li.addEventListener("click", () => {
          stopReplayPlayback();
          seekReplayFrame(idx);
        });
        ol.appendChild(li);
      });
      block.appendChild(ol);
      box.appendChild(block);
      seekReplayFrame(0);
      return;
    }

    $("replayBoardPlayer")?.classList.add("hidden");

    const md = detail.raw_markdown || "";
    if (!md.trim()) {
      const empty = document.createElement("div");
      empty.className = "empty-inline";
      empty.textContent = detail.meta_line || "该对局暂无本地中文逐回合复盘，可点击右上角官网动画回放查看。";
      box.appendChild(empty);
      return;
    }

    const lines = md.split(/\r?\n/);
    let currentBlock = null;
    let currentList = null;

    const flushBlock = () => {
      if (currentBlock) {
        box.appendChild(currentBlock);
        currentBlock = null;
        currentList = null;
      }
    };

    lines.forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) return;
      if (/^#{1,4}\s+/.test(line)) {
        flushBlock();
        currentBlock = document.createElement("div");
        currentBlock.className = "replay-turn-block";
        const head = document.createElement("div");
        head.className = "replay-turn-title";
        head.textContent = line.replace(/^#{1,4}\s+/, "");
        currentBlock.appendChild(head);
        currentList = document.createElement("ol");
        currentList.className = "replay-turn-lines";
        currentBlock.appendChild(currentList);
      } else if (currentList) {
        const li = document.createElement("li");
        li.textContent = line.replace(/^[-*]\s+/, "").replace(/^\d+\.\s+/, "");
        currentList.appendChild(li);
      } else {
        const p = document.createElement("p");
        p.className = "replay-md-paragraph";
        p.textContent = line;
        box.appendChild(p);
      }
    });
    flushBlock();
  }

  async function loadReplayDetail(row) {
    stopReplayPlayback();
    const gid = String(row.game_id || row.id || "");
    if (!gid) return;
    const reqSeq = ++studioState.replayDetailReqSeq;
    $("replayReaderEmpty").classList.add("hidden");
    $("replayReaderError").classList.add("hidden");
    $("replayReaderContent").classList.add("hidden");
    $("replayReaderLoading").classList.remove("hidden");

    const params = new URLSearchParams({ game_id: gid });
    if (row.source_file) params.set("source_file", row.source_file);

    try {
      const detail = await studioApi(`/api/studio/replays/detail?${params.toString()}`);
      if (reqSeq !== studioState.replayDetailReqSeq) return;
      $("replayReaderLoading").classList.add("hidden");
      $("replayReaderContent").classList.remove("hidden");

      const resInfo = normalizeReplayResult(row.result);
      $("readerGameId").textContent = detail.game_id;
      $("readerResultPill").className = `pill ${resInfo.cls}`;
      $("readerResultPill").textContent = resInfo.label;

      const metaParts = [
        detail.meta_line,
        row.deck_id,
        row.turns ? `${row.turns} 回合` : "",
        `均步 ${formatMs(row.avg_decision_ms)}`,
      ].filter(Boolean);
      $("readerMetaLine").textContent = metaParts.join(" · ");

      const extLink = $("readerExternalLink");
      const safeUrl = safeExternalUrl(detail.arena_url || row.arena_url);
      if (safeUrl) {
        extLink.href = safeUrl;
        extLink.classList.remove("hidden");
      } else {
        extLink.classList.add("hidden");
      }

      renderReplayBodyStream(detail);
    } catch (err) {
      if (reqSeq !== studioState.replayDetailReqSeq) return;
      stopReplayPlayback();
      $("replayReaderLoading").classList.add("hidden");
      $("replayReaderErrorMsg").textContent = err.message;
      $("replayReaderError").classList.remove("hidden");
    }
  }

  async function loadReplays() {
    stopReplayPlayback();
    $("replaysError").classList.add("hidden");
    $("replaysLoading").classList.remove("hidden");
    $("replaysEmpty").classList.add("hidden");
    $("replaysTableWrap").classList.add("hidden");

    try {
      const data = await studioApi("/api/studio/replays");
      studioState.replaysData = data.games;
      studioState.replayDeckSummaries = data.deck_summaries;
      studioState.loaded.replays = true;

      $("replaysTotalBadge").textContent = `${studioState.replaysData.length} 局记录`;
      $("replaysLoading").classList.add("hidden");
      renderReplayDeckSummaries();
      renderReplaysTable();
    } catch (err) {
      $("replaysLoading").classList.add("hidden");
      $("replaysErrorMsg").textContent = err.message;
      $("replaysError").classList.remove("hidden");
    }
  }

  /* ============================================================
     5. 卡牌与引擎（GET /api/studio/engine & /engine/cards）
  ============================================================ */
  function renderUnknownCardsTable() {
    const kw = ($("unknownSearchInput")?.value || "").trim().toLowerCase();
    const list = studioState.engineUnknowns.filter((u) => {
      if (!kw) return true;
      const hay = `${u.card_id} ${u.jp_name} ${u.cn_name} ${u.class_name} ${u.fallback_name}`.toLowerCase();
      return hay.includes(kw);
    });

    const empty = $("engineUnknownEmpty");
    const wrap = $("engineUnknownTableWrap");
    const tbody = $("engineUnknownBody");
    tbody.innerHTML = "";

    if (!list.length) {
      empty.classList.remove("hidden");
      wrap.classList.add("hidden");
      return;
    }

    empty.classList.add("hidden");
    wrap.classList.remove("hidden");

    list.forEach((u) => {
      const tr = document.createElement("tr");
      const nameStr = u.jp_name || u.cn_name || "--";
      const fb = u.fallback_name || (u.fallback_id ? `#${u.fallback_id}` : "--");
      tr.innerHTML = `
        <td class="mono-text nowrap-col">${escapeHtml(u.card_id)}</td>
        <td>${escapeHtml(nameStr)}</td>
        <td class="nowrap-col">${escapeHtml(u.class_name)}</td>
        <td class="mono-text">${escapeHtml(u.zone)}</td>
        <td class="num-col nowrap-col">${escapeHtml(u.count)}</td>
        <td class="muted">${escapeHtml(fb)}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderEngineOverview(data) {
    const used = data.engine_cards;
    const maxCap = Math.max(1, data.vocab_capacity);
    const pct = Math.min(100, (used / maxCap) * 100);

    $("engineUsedSlots").textContent = String(used);
    $("engineMaxSlots").textContent = String(data.vocab_capacity);
    $("engineRemainSlots").textContent = String(data.remaining_slots);
    $("engineSlotPct").textContent = `${pct.toFixed(1)}%`;
    $("engineSlotBar").style.width = `${pct.toFixed(1)}%`;
    $("engineJpNames").textContent = `${data.jp_card_names_count} 张`;

    const distBox = $("engineClassDist");
    distBox.innerHTML = "";
    data.class_distribution.forEach((d) => {
      const pill = document.createElement("span");
      pill.className = "pill pill-neutral tabular-nums";
      pill.textContent = `${d.class_name} ${d.count}`;
      distBox.appendChild(pill);
    });

    const setCards = data.set_10011_cards;
    $("engineSet10011Count").textContent = `${setCards.length} 张`;
    const cloud = $("engineSet10011List");
    cloud.innerHTML = "";
    if (!setCards.length) {
      cloud.innerHTML = '<span class="muted">暂无 Set-10011 新卡数据</span>';
    } else {
      setCards.forEach((c) => {
        const chip = document.createElement("span");
        chip.className = "card-tag-chip";
        chip.innerHTML = `
          <span class="card-tag-id">${escapeHtml(c.card_id)}</span>
          <span>${escapeHtml(c.name || c.jp_name || String(c.card_id))}</span>
        `;
        cloud.appendChild(chip);
      });
    }

    studioState.engineUnknowns = data.unknown_cards;
    $("engineUnknownCount").textContent = `${data.unknown_summary.unique_types} 种 · ${data.unknown_summary.total_occurrences} 次`;
    renderUnknownCardsTable();
  }

  async function searchEngineCards() {
    const q = ($("engineCardSearchInput")?.value || "").trim();
    const classId = $("engineCardClassSelect")?.value || "";

    $("engineCardsError").classList.add("hidden");
    $("engineCardsEmpty").classList.add("hidden");
    $("engineCardsTableWrap").classList.add("hidden");
    $("engineCardsLoading").classList.remove("hidden");

    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (classId !== "") params.set("class_id", classId);
    params.set("limit", "100");

    try {
      const data = await studioApi(`/api/studio/engine/cards?${params.toString()}`);
      const cards = data.cards;
      $("engineCardsResultCount").textContent = `${cards.length} / ${data.total_matched} 张`;
      $("engineCardsLoading").classList.add("hidden");

      const tbody = $("engineCardsBody");
      tbody.innerHTML = "";
      if (!cards.length) {
        $("engineCardsEmpty").classList.remove("hidden");
        return;
      }

      $("engineCardsTableWrap").classList.remove("hidden");
      cards.forEach((c) => {
        const tr = document.createElement("tr");
        const statText = c.attack !== null && c.life !== null
          ? `${c.attack} / ${c.life}`
          : (c.card_type || "--");
        const kws = c.keywords.length ? c.keywords.join("·") : "--";

        tr.innerHTML = `
          <td class="mono-text nowrap-col">${escapeHtml(c.card_id)}</td>
          <td>${escapeHtml(c.name || c.jp_name || "--")}</td>
          <td class="nowrap-col">${escapeHtml(c.class_name)}</td>
          <td class="num-col nowrap-col">${escapeHtml(c.cost)}</td>
          <td class="num-col nowrap-col">${escapeHtml(statText)}</td>
          <td class="muted">${escapeHtml(kws)}</td>
        `;
        tbody.appendChild(tr);
      });
    } catch (err) {
      $("engineCardsLoading").classList.add("hidden");
      $("engineCardsErrorMsg").textContent = err.message;
      $("engineCardsError").classList.remove("hidden");
    }
  }

  async function loadEngineOpsAndTodo() {
    const [diagRes, todoRes] = await Promise.allSettled([
      studioApi("/api/studio/ops/diagnostics"),
      studioApi("/api/studio/engine/unknown_todo"),
    ]);

    const metaBox = $("opsDiagMeta");
    const cliBox = $("opsClientsList");
    if (diagRes.status === "fulfilled") {
      const diag = diagRes.value;
      if (metaBox) {
        const lb = diag.log_budget || {};
        const vg = diag.vocab_gauge || {};
        const tel = diag.telemetry || {};
        metaBox.innerHTML = `
          <span class="pill pill-accent">词表水位 ${escapeHtml(vg.used ?? 0)} / ${escapeHtml(vg.capacity ?? 2048)}</span>
          <span class="pill ${lb.over_budget ? "pill-amber" : "pill-green"}">日志占用 ${escapeHtml(lb.file_count ?? 0)} 文件 · ${escapeHtml(lb.total_mb ?? 0)} MB / 50 MB</span>
          <span class="pill pill-neutral">众包遥测：${tel.enabled ? "已开启" : "默认关闭"}</span>
          <span class="pill pill-neutral">swbai-protocol Stdio/WS 就绪</span>
        `;
      }
      if (cliBox) {
        cliBox.innerHTML = "";
        const clients = Array.isArray(diag.clients) ? diag.clients : [];
        if (!clients.length) {
          cliBox.innerHTML = '<div class="empty-inline">本机未自动扫描到 Steam / Epic / 国服高清客户端目录（可在运行游戏时自动附着）。</div>';
        } else {
          clients.forEach((c) => {
            const row = document.createElement("div");
            row.className = "ops-client-row";
            const pillCls = c.profile_status === "matched"
              ? "pill-green"
              : (c.profile_status === "updated_version_warning" ? "pill-amber" : "pill-neutral");
            const shaShort = c.game_assembly_sha256 ? `${c.game_assembly_sha256.slice(0, 12)}…` : "未检出";
            row.innerHTML = `
              <div>
                <div class="ops-client-title">${escapeHtml(c.label_cn)}</div>
                <div class="ops-client-sub mono-text">GameAssembly SHA-256: ${escapeHtml(shaShort)} · ${escapeHtml(c.note_cn)}</div>
              </div>
              <span class="pill ${pillCls}">${escapeHtml(c.profile_status)}</span>
            `;
            cliBox.appendChild(row);
          });
        }
      }
    } else {
      if (metaBox) {
        metaBox.innerHTML = '<span class="pill pill-red">多端体检加载失败</span>';
      }
      if (cliBox) {
        cliBox.innerHTML = `<div class="inline-notice notice-red">多端体检读取失败：${escapeHtml(diagRes.reason?.message || "服务异常")}</div>`;
      }
    }

    const todoBadge = $("engineTodoBadge");
    const todoPre = $("engineTodoPre");
    if (todoRes.status === "fulfilled") {
      const todo = todoRes.value;
      if (todoBadge) {
        todoBadge.textContent = `${todo.unique_types ?? 0} 种 · ${todo.total_occurrences ?? 0} 次`;
        todoBadge.className = `pill ${(todo.unique_types ?? 0) > 0 ? "pill-amber" : "pill-green"} tabular-nums`;
      }
      if (todoPre) {
        todoPre.textContent = todo.markdown || "暂无未知卡待修清单。";
      }
    } else {
      if (todoBadge) {
        todoBadge.textContent = "加载失败";
        todoBadge.className = "pill pill-red";
      }
      if (todoPre) {
        todoPre.textContent = `加载 unknown_cards_todo.md 失败：${todoRes.reason?.message || "请点击顶栏刷新重试"}`;
      }
    }
  }

  async function exportDiagnosticBundle() {
    const btn = $("btnExportDiagBundle");
    const msg = $("opsExportMsg");
    if (btn) btn.disabled = true;
    if (msg) msg.textContent = "正在执行日志水位检查并生成脱敏诊断包…";
    try {
      const res = await studioApi("/api/studio/ops/export_bundle", "POST", { rotate_logs: true });
      if (msg) {
        msg.textContent = `${res.message_cn || "脱敏诊断包已导出"}（${Math.round((res.size_bytes || 0) / 1024)} KB）`;
      }
      await loadEngineOpsAndTodo();
    } catch (err) {
      if (msg) msg.textContent = `导出失败：${err.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function loadEngine() {
    $("engineError").classList.add("hidden");
    $("engineSummaryLoading").classList.remove("hidden");
    $("engineSummarySection").classList.add("hidden");

    try {
      const data = await studioApi("/api/studio/engine");
      studioState.loaded.engine = true;
      renderEngineOverview(data);
      $("engineSummaryLoading").classList.add("hidden");
      $("engineSummarySection").classList.remove("hidden");
      await Promise.all([searchEngineCards(), loadEngineOpsAndTodo()]);
    } catch (err) {
      $("engineSummaryLoading").classList.add("hidden");
      $("engineErrorMsg").textContent = err.message;
      $("engineError").classList.remove("hidden");
    }
  }

  /* ============================================================
     事件绑定与初始化
  ============================================================ */
  function bindEvents() {
    document.querySelectorAll(".studio-nav-tab[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchTab(btn.dataset.tab);
      });
    });

    $("btnStudioRefresh")?.addEventListener("click", () => {
      switchTab(studioState.activeTab, { force: true, skipHash: true });
    });

    $("btnRetryOverview")?.addEventListener("click", loadOverview);

    $("modelsFilterGroup")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-model-filter]");
      if (!btn) return;
      studioState.modelsFilter = btn.dataset.modelFilter;
      document.querySelectorAll("[data-model-filter]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderModelsTable();
    });
    $("modelsSearchInput")?.addEventListener("input", (ev) => {
      studioState.modelsSearch = ev.target.value || "";
      renderModelsTable();
    });
    $("btnClearModelsFilter")?.addEventListener("click", () => {
      studioState.modelsFilter = "all";
      studioState.modelsSearch = "";
      $("modelsSearchInput").value = "";
      document.querySelectorAll("[data-model-filter]").forEach((b) => {
        b.classList.toggle("active", b.dataset.modelFilter === "all");
      });
      renderModelsTable();
    });
    $("btnCloseModelDetail")?.addEventListener("click", () => {
      studioState.selectedModelId = null;
      renderModelDetail(null);
      renderModelsTable();
    });
    $("btnRetryModels")?.addEventListener("click", loadModels);

    document.querySelectorAll('input[name="airenaRunMode"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          studioState.airenaMode = radio.value;
          updateAirenaModeUI();
        }
      });
    });

    $("lockAllowNetwork")?.addEventListener("change", () => {
      const allowNet = $("lockAllowNetwork").checked;
      const allowRated = allowNet ? $("lockAllowRated").checked : false;
      if (!allowNet) {
        $("lockAllowRated").checked = false;
      }
      updateAirenaLocks(
        { allow_network: allowNet, allow_rated: allowRated },
        $("locksStatusMsg")
      );
    });

    $("lockAllowRated")?.addEventListener("change", () => {
      const allowNet = $("lockAllowNetwork").checked;
      const allowRated = allowNet && $("lockAllowRated").checked;
      updateAirenaLocks(
        { allow_network: allowNet, allow_rated: allowRated },
        $("locksStatusMsg")
      );
    });

    $("btnSaveMemoryKey")?.addEventListener("click", async () => {
      const input = $("airenaApiKeyInput");
      const val = (input.value || "").trim();
      if (!val) {
        $("keyActionMsg").textContent = "请先输入临时 API Key";
        return;
      }
      input.value = "";
      await updateAirenaLocks({ api_key: val }, $("keyActionMsg"));
    });

    $("btnClearMemoryKey")?.addEventListener("click", async () => {
      $("airenaApiKeyInput").value = "";
      await updateAirenaLocks({ clear_key: true }, $("keyActionMsg"));
    });

    $("btnRunPreflight")?.addEventListener("click", runAirenaPreflight);
    $("btnRunDrill")?.addEventListener("click", runAirenaDrill);
    $("btnStartRoom")?.addEventListener("click", () => startAirenaJob("room"));
    $("btnStartRated")?.addEventListener("click", () => startAirenaJob("rated"));
    $("btnStopRoom")?.addEventListener("click", stopAirenaJob);
    $("btnStopRated")?.addEventListener("click", stopAirenaJob);
    $("btnStopJobGlobal")?.addEventListener("click", stopAirenaJob);
    $("roomCodeInput")?.addEventListener("input", updateAirenaButtonsState);
    $("ratedConfirmInput")?.addEventListener("input", updateAirenaButtonsState);
    $("btnRetryAirena")?.addEventListener("click", () => loadAirenaState(false));

    $("replayDeckFilter")?.addEventListener("change", (ev) => {
      studioState.replaySelectedDeck = ev.target.value || "";
      renderReplayDeckSummaries();
      renderReplaysTable();
    });
    $("replayResultFilter")?.addEventListener("change", (ev) => {
      studioState.replaySelectedResult = ev.target.value || "";
      renderReplaysTable();
    });
    $("replaySearchInput")?.addEventListener("input", (ev) => {
      studioState.replaySearch = ev.target.value || "";
      renderReplaysTable();
    });
    $("btnResetReplayFilters")?.addEventListener("click", () => {
      studioState.replaySelectedDeck = "";
      studioState.replaySelectedResult = "";
      studioState.replaySearch = "";
      $("replayDeckFilter").value = "";
      $("replayResultFilter").value = "";
      $("replaySearchInput").value = "";
      renderReplayDeckSummaries();
      renderReplaysTable();
    });
    $("btnRetryReplays")?.addEventListener("click", loadReplays);
    $("btnRetryReplayDetail")?.addEventListener("click", () => {
      const found = studioState.replaysData.find(
        (r) => r.game_id === studioState.selectedReplayId
      );
      if (found) loadReplayDetail(found);
    });

    $("btnBoardFirst")?.addEventListener("click", () => {
      stopReplayPlayback();
      seekReplayFrame(0);
    });
    $("btnBoardPrev")?.addEventListener("click", () => {
      stopReplayPlayback();
      seekReplayFrame(studioState.replayBoardIndex - 1);
    });
    $("btnBoardPlayPause")?.addEventListener("click", toggleReplayPlayback);
    $("btnBoardNext")?.addEventListener("click", () => {
      stopReplayPlayback();
      seekReplayFrame(studioState.replayBoardIndex + 1);
    });
    $("btnBoardLast")?.addEventListener("click", () => {
      stopReplayPlayback();
      seekReplayFrame(Math.max(0, studioState.replayBoardFrames.length - 1));
    });
    $("replayBoardScrubber")?.addEventListener("input", (ev) => {
      stopReplayPlayback();
      seekReplayFrame(Number(ev.target.value || 0));
    });
    $("bpSpeedSelect")?.addEventListener("change", () => {
      if (studioState.replayPlayTimer) {
        stopReplayPlayback();
        toggleReplayPlayback();
      }
    });
    $("btnExportDiagBundle")?.addEventListener("click", exportDiagnosticBundle);

    $("unknownSearchInput")?.addEventListener("input", renderUnknownCardsTable);
    $("engineCardSearchInput")?.addEventListener("input", () => {
      clearTimeout(studioState.engineCardsDebounce);
      studioState.engineCardsDebounce = setTimeout(searchEngineCards, 220);
    });
    $("engineCardClassSelect")?.addEventListener("change", searchEngineCards);
    $("btnRetryEngine")?.addEventListener("click", loadEngine);
    $("btnRetryEngineCards")?.addEventListener("click", searchEngineCards);

    window.addEventListener("hashchange", () => {
      const h = window.location.hash.replace(/^#/, "");
      if (VALID_TABS.includes(h) && h !== studioState.activeTab) {
        switchTab(h, { skipHash: true });
      }
    });
  }

  window.SVWBStudio = {
    switchTab,
    getActiveTab: () => studioState.activeTab,
    refreshActiveTab: () => switchTab(studioState.activeTab, { force: true, skipHash: true }),
  };

  bindEvents();
  updateAirenaModeUI();

  const initialHash = window.location.hash.replace(/^#/, "");
  const initialTab = VALID_TABS.includes(initialHash) ? initialHash : "overview";
  switchTab(initialTab, { skipHash: true });
})();
