(() => {
  const state = {
    matchId: null,
    customMyDeckCode: null,
    lastAdvice: null,
    lastLegal: [],
    busy: false,
    actuatorEnabled: false,
  };

  const el = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function api(url, method = "GET", payload = null) {
    const opts = { method, headers: {} };
    if (payload !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(payload);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  function renderBoard(container, cards, isOpp) {
    if (!container) return;
    container.innerHTML = "";
    for (let i = 0; i < 5; i++) {
      const card = cards[i];
      if (!card) {
        const empty = document.createElement("div");
        empty.className = "slot-empty";
        empty.textContent = `空位 ${i + 1}`;
        container.appendChild(empty);
        continue;
      }
      const box = document.createElement("div");
      box.className = "unit-card";
      if (card.super_evolved) box.classList.add("super-evolved");
      else if (card.evolved) box.classList.add("evolved");

      const statsText = card.kind === "amulet"
        ? `护符 CD:${card.countdown ?? "-"}`
        : `${card.atk ?? 0} / ${card.hp ?? 0}`;

      const kws = (card.keywords || []).slice(0, 3).join("·") || (isOpp ? "敌方单位" : "我方单位");
      const safeName = escapeHtml(card.name);
      const safeKws = escapeHtml(kws);
      const safeCost = escapeHtml(card.cost);
      const safeStats = escapeHtml(statsText);

      box.innerHTML = `
        <div class="card-title" title="${safeName}">${safeName}</div>
        <div class="kw-line" title="${safeKws}">${safeKws}</div>
        <div class="card-stats">
          <span class="cost-chip">${safeCost}费</span>
          <span class="atk-hp">${safeStats}</span>
        </div>
      `;
      container.appendChild(box);
    }
  }

  function renderHand(cards) {
    const box = el("myHand");
    if (!box) return;
    box.innerHTML = "";
    if (!cards.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "当前无手牌";
      box.appendChild(empty);
      return;
    }
    cards.forEach((c, idx) => {
      const item = document.createElement("div");
      item.className = "hand-card";
      const statStr = c.card_type === "随从" ? `${c.attack ?? 0}/${c.life ?? 0}` : c.card_type;
      const safeName = escapeHtml(c.name);
      const safeKws = escapeHtml((c.keywords || []).slice(0, 2).join("·") || c.card_type);
      const safeCost = escapeHtml(c.cost);
      const safeStat = escapeHtml(statStr);

      item.innerHTML = `
        <div class="card-title" title="${safeName}">#${idx + 1} ${safeName}</div>
        <div class="kw-line" title="${safeKws}">${safeKws}</div>
        <div class="card-stats">
          <span class="cost-chip">${safeCost}费</span>
          <span class="atk-hp">${safeStat}</span>
        </div>
      `;
      box.appendChild(item);
    });
  }

  function renderLegalActions(actionsCn, recommendedAction) {
    const box = el("legalActions");
    if (!box) return;
    box.innerHTML = "";
    if (!actionsCn.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "当前无可执行动作";
      box.appendChild(empty);
      if (el("btnEndTurn")) el("btnEndTurn").disabled = true;
      return;
    }
    const hasEndTurn = actionsCn.some((a) => a.action_id === 0);
    if (el("btnEndTurn")) el("btnEndTurn").disabled = !hasEndTurn || state.busy;

    actionsCn.forEach((act) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "action-btn";
      if (recommendedAction === act.action_id) {
        btn.classList.add("recommended");
      }
      btn.textContent = act.text_cn;
      btn.disabled = state.busy;
      btn.addEventListener("click", () => stepAction(act.action_id));
      box.appendChild(btn);
    });
  }

  function renderLogs(logs) {
    const box = el("matchLogs");
    if (!box) return;
    box.innerHTML = "";
    (logs || []).slice().reverse().forEach((line) => {
      const row = document.createElement("div");
      row.textContent = line;
      box.appendChild(row);
    });
  }

  function renderAdvisor(advice) {
    state.lastAdvice = advice;
    if (!advice) return;
    el("routedModelBadge").textContent = advice.routed_model;
    const pct = Math.round((advice.win_prob || 0) * 100);
    el("winProbText").textContent = `${pct}%`;
    el("winProbBar").style.width = `${pct}%`;
    el("elapsedMs").textContent = String(advice.elapsed_ms ?? "--");
    el("lethalAlert").classList.toggle("hidden", !advice.is_lethal);
    el("btnExecAiStep").disabled = state.busy || advice.recommended_action === undefined;

    const stepsBox = el("aiStepsList");
    stepsBox.innerHTML = "";
    if (!advice.steps_cn || !advice.steps_cn.length) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "暂无推荐动作";
      stepsBox.appendChild(li);
    } else {
      advice.steps_cn.forEach((s) => {
        const li = document.createElement("li");
        li.textContent = `${s.text_cn}（估值 ${Number(s.q_value).toFixed(2)}）`;
        stepsBox.appendChild(li);
      });
    }

    const archBox = el("oppArchList");
    archBox.innerHTML = "";
    if (!advice.opp_top_archetypes || !advice.opp_top_archetypes.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "尚无同职业构筑参照";
      archBox.appendChild(empty);
    } else {
      advice.opp_top_archetypes.forEach((a) => {
        const p = Math.max(0, Math.min(100, Math.round((a.prob || 0) * 100)));
        const row = document.createElement("div");
        row.className = "arch-row";
        row.innerHTML = `
          <div class="arch-meta"><span>${escapeHtml(a.name)}</span><b>${p}%</b></div>
          <div class="arch-bar-track"><div class="arch-bar-fill" style="width:${p}%"></div></div>
        `;
        archBox.appendChild(row);
      });
    }

    const warnBox = el("oppWarningsList");
    warnBox.innerHTML = "";
    if (!advice.opp_warnings_cn || !advice.opp_warnings_cn.length) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "暂无高费威胁预警";
      warnBox.appendChild(li);
    } else {
      advice.opp_warnings_cn.forEach((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        warnBox.appendChild(li);
      });
    }
  }

  function renderMatchState(res) {
    const st = res.state;
    const me = st.me || {};
    const opp = st.opp || {};

    el("myClassBadge").textContent = me.class_name || "我方";
    el("oppClassBadge").textContent = opp.class_name || "敌方";
    if (res.my_deck_name) el("myDeckTitle").textContent = res.my_deck_name;
    if (res.opp_deck_name) el("oppDeckTitle").textContent = res.opp_deck_name;

    el("myHp").textContent = `${me.hp ?? "--"}/${me.max_hp ?? 20}`;
    el("myPp").textContent = `${me.pp ?? "--"}/${me.max_pp ?? "--"}`;
    el("myEvo").textContent = me.evo ?? "--";
    el("mySevo").textContent = me.super_evo ?? "--";
    el("myShadows").textContent = me.shadows ?? "--";

    el("oppHp").textContent = `${opp.hp ?? "--"}/${opp.max_hp ?? 20}`;
    el("oppPp").textContent = `${opp.pp ?? "--"}/${opp.max_pp ?? "--"}`;
    el("oppHandCount").textContent = opp.hand_hidden ?? "--";
    el("oppDeckCount").textContent = opp.deck_count ?? "--";
    el("oppEvo").textContent = opp.evo ?? "--";
    el("oppSevo").textContent = opp.super_evo ?? "--";

    if (st.terminated) {
      const winText = st.winner === 0 ? "对局胜利" : "对局失败";
      el("turnBadge").textContent = "已结束";
      el("phaseBanner").textContent = winText;
    } else {
      const phaseCn = st.phase === "mulligan" ? "开局换牌" : (st.phase === "main" ? "主阶段" : "抉择阶段");
      el("turnBadge").textContent = `第 ${st.turn} 回合 · ${phaseCn}`;
      el("phaseBanner").textContent = st.decision_player === 0 ? "轮到我方行动（AI 参谋就绪）" : "敌方回合推进中…";
    }

    renderBoard(el("oppBoard"), opp.board_cards || [], true);
    renderBoard(el("myBoard"), me.board_cards || [], false);
    renderHand(me.hand_cards || []);
    renderLegalActions(res.legal_actions_cn || [], state.lastAdvice?.recommended_action);
    renderLogs(res.logs || []);
    el("btnAiAnalyze").disabled = !state.matchId || st.terminated || state.busy;
  }

  async function runAiAnalyze() {
    if (!state.matchId) return;
    try {
      const advice = await api("/api/match/ai_analyze", "POST", {
        match_id: state.matchId,
        time_budget_ms: 1200,
      });
      renderAdvisor(advice);
      if (state.lastLegal) {
        renderLegalActions(state.lastLegal, advice.recommended_action);
      }
    } catch (err) {
      el("phaseBanner").textContent = `AI 推演失败：${err.message}`;
    }
  }

  async function startNewMatch() {
    state.busy = true;
    state.lastAdvice = null;
    try {
      const payload = {
        my_deck_id: el("myDeckSelect").value,
        opp_deck_id: el("oppDeckSelect").value,
        first: Number(el("firstSelect").value),
      };
      if (state.customMyDeckCode) {
        payload.my_deck_code = state.customMyDeckCode;
      }
      const res = await api("/api/match/new", "POST", payload);
      state.matchId = res.match_id;
      state.lastLegal = res.legal_actions_cn || [];
      renderMatchState(res);
      if (!res.state.terminated) {
        await runAiAnalyze();
      }
    } catch (err) {
      el("phaseBanner").textContent = `开局失败：${err.message}`;
    } finally {
      state.busy = false;
      if (state.lastLegal && state.lastLegal.length) {
        renderLegalActions(state.lastLegal, state.lastAdvice?.recommended_action);
      }
    }
  }

  async function stepAction(actionId) {
    if (!state.matchId || state.busy) return;
    state.busy = true;
    try {
      const res = await api("/api/match/step", "POST", {
        match_id: state.matchId,
        action_id: actionId,
        auto_opp: true,
      });
      state.lastLegal = res.legal_actions_cn || [];
      state.lastAdvice = null;
      renderMatchState(res);
      if (!res.state.terminated) {
        await runAiAnalyze();
      }
    } catch (err) {
      el("phaseBanner").textContent = `执行动作失败：${err.message}`;
    } finally {
      state.busy = false;
      if (state.lastLegal && state.lastLegal.length) {
        renderLegalActions(state.lastLegal, state.lastAdvice?.recommended_action);
      }
    }
  }

  function renderActuator(act) {
    if (!act) return;
    state.actuatorEnabled = Boolean(act.is_enabled);
    el("actuatorRiskAck").checked = Boolean(act.risk_acknowledged);
    el("actuatorMaxGames").value = String(act.max_games ?? 20);
    el("actuatorMaxLosses").value = String(act.max_losses ?? 3);
    el("actuatorSkipReward").checked = Boolean(act.skip_reward_overlay);

    const badge = el("actuatorStatusBadge");
    const toggleBtn = el("btnToggleActuator");
    if (act.mid_match_degraded) {
      badge.textContent = "中途接入锁定";
      toggleBtn.textContent = "中途接入已锁定";
      toggleBtn.disabled = true;
    } else if (act.is_enabled) {
      badge.textContent = act.is_paused ? "已暂停 (F11)" : "自动代打中";
      toggleBtn.textContent = "关闭自动代打";
      toggleBtn.disabled = false;
    } else {
      badge.textContent = "只读参谋";
      toggleBtn.textContent = "开启自动代打";
      toggleBtn.disabled = !el("actuatorRiskAck").checked;
    }
    el("actuatorLockMsg").textContent = act.lock_reason || `已对局 ${act.games_played ?? 0} 局 · 连败 ${act.losses_streak ?? 0} 局`;
  }

  async function saveActuatorConfig(wantEnabled = null) {
    const payload = {
      risk_acknowledged: el("actuatorRiskAck").checked,
      max_games: Number(el("actuatorMaxGames").value || 20),
      max_losses: Number(el("actuatorMaxLosses").value || 3),
      skip_reward_overlay: el("actuatorSkipReward").checked,
    };
    if (wantEnabled !== null) {
      payload.enabled = Boolean(wantEnabled);
    }
    try {
      const res = await api("/api/actuator/config", "POST", payload);
      renderActuator(res.actuator);
    } catch (err) {
      el("actuatorLockMsg").textContent = err.message;
      const st = await api("/api/actuator/status").catch(() => null);
      if (st) renderActuator(st);
    }
  }

  async function initStatus() {
    const status = await api("/api/status");
    const mySel = el("myDeckSelect");
    const oppSel = el("oppDeckSelect");
    if (!mySel || !oppSel) return;
    mySel.innerHTML = "";
    oppSel.innerHTML = "";

    const fillSelect = (sel, defaultId) => {
      const grpAce = document.createElement("optgroup");
      grpAce.label = "三大王牌专精";
      (status.ace_decks || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = `[专精] ${d.name}`;
        grpAce.appendChild(opt);
      });
      sel.appendChild(grpAce);

      const grpMeta = document.createElement("optgroup");
      grpMeta.label = "全职业主流构筑";
      (status.meta_decks || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = d.name;
        grpMeta.appendChild(opt);
      });
      sel.appendChild(grpMeta);
      sel.value = defaultId;
    };

    fillSelect(mySel, "dragon_ramp");
    fillSelect(oppSel, "sword_midrange");
    renderActuator(status.actuator);
  }

  function setMissionsUiState(uiState, message) {
    const strip = el("missionsStateStrip");
    const badge = el("missionsStateBadge");
    const text = el("missionsStateText");
    if (!strip || !badge || !text) return;
    strip.className = `state-strip state-${uiState}`;
    const badgeLabels = {
      loading: "加载中",
      empty: "空状态",
      error: "异常告警",
      normal: "已同步",
    };
    badge.textContent = badgeLabels[uiState] || "待同步";
    text.textContent = message || "";

    el("missionsLoadingCard")?.classList.toggle("hidden", uiState !== "loading");
    el("missionsErrorCard")?.classList.toggle("hidden", uiState !== "error");
    el("missionsEmptyCard")?.classList.toggle("hidden", uiState !== "empty");
    el("missionsTableWrap")?.classList.toggle("hidden", uiState !== "normal");
    if (uiState === "error" && el("missionsErrorMsg")) {
      el("missionsErrorMsg").textContent = message || "未知异常";
    }
  }

  function renderMissionsTable(statusData) {
    const plan = statusData.plan || {};
    const items = (plan.items && plan.items.length) ? plan.items : (statusData.missions || []);
    el("missionsCountBadge").textContent = `${items.length} 项任务`;

    const tbody = el("missionsTableBody");
    tbody.innerHTML = "";
    items.forEach((item) => {
      const tr = document.createElement("tr");
      const title = item.title || item.name || `任务 #${item.mission_id ?? "-"}`;
      const progress = Number(item.progress ?? 0);
      const require = Math.max(1, Number(item.require ?? 1));
      const pct = Math.min(100, Math.round((progress / require) * 100));
      const statusStr = String(item.status || "ACTIVE").toUpperCase();
      const rerollRec = Boolean(
        item.reroll_recommended ||
        (plan.reroll_candidate && plan.reroll_candidate.mission_id === item.mission_id)
      );
      const deckName =
        (item.selected_deck && item.selected_deck.name) ||
        item.matched_deck_name ||
        item.deck_name ||
        (statusStr === "NEEDS_MANUAL" ? "需手动" : "--");

      const statusBadgeClass =
        statusStr === "NEEDS_MANUAL"
          ? "status-badge manual"
          : (statusStr === "CLAIMABLE" || statusStr === "CLEARED"
              ? "status-badge cleared"
              : "status-badge active");

      const tdTitle = document.createElement("td");
      const titleDiv = document.createElement("div");
      titleDiv.className = "mission-title";
      titleDiv.textContent = title;
      const catDiv = document.createElement("div");
      catDiv.className = "muted";
      catDiv.textContent = item.category || "无限天梯";
      tdTitle.appendChild(titleDiv);
      tdTitle.appendChild(catDiv);

      const tdProg = document.createElement("td");
      const progDiv = document.createElement("div");
      progDiv.className = "mission-progress-text tabular-nums";
      progDiv.textContent = `${progress} / ${require}`;
      const trackDiv = document.createElement("div");
      trackDiv.className = "progress-track";
      const fillDiv = document.createElement("div");
      fillDiv.className = "progress-fill";
      fillDiv.style.width = `${pct}%`;
      trackDiv.appendChild(fillDiv);
      tdProg.appendChild(progDiv);
      tdProg.appendChild(trackDiv);

      const tdReroll = document.createElement("td");
      const rerollSpan = document.createElement("span");
      if (rerollRec) {
        rerollSpan.className = "reroll-tag";
        rerollSpan.textContent = "推荐免费替换";
      } else {
        rerollSpan.className = "muted";
        rerollSpan.textContent = item.can_reroll === false ? "不可换" : "保留";
      }
      tdReroll.appendChild(rerollSpan);

      const tdDeck = document.createElement("td");
      tdDeck.textContent = deckName;

      const tdStatus = document.createElement("td");
      const stSpan = document.createElement("span");
      stSpan.className = statusBadgeClass;
      stSpan.textContent = statusStr;
      tdStatus.appendChild(stSpan);

      tr.appendChild(tdTitle);
      tr.appendChild(tdProg);
      tr.appendChild(tdReroll);
      tr.appendChild(tdDeck);
      tr.appendChild(tdStatus);
      tbody.appendChild(tr);
    });
  }

  function renderMissionsStatus(data) {
    if (!data) return;
    const cfg = data.config || {};
    el("missionsEnabled").checked = Boolean(cfg.enabled);
    const modeVal = cfg.automation_mode || "stop_when_missions_done";
    document.querySelectorAll('input[name="missionsMode"]').forEach((radio) => {
      radio.checked = radio.value === modeVal;
    });
    el("missionsModeBadge").textContent =
      modeVal === "continue_chest_farm" ? "清完续打刷宝箱" : "清完即停";
    el("missionsChestLimit").value = String(cfg.chest_daily_limit ?? 5);
    el("missionsMaxGames").value = String(cfg.max_games ?? 20);
    el("missionsMaxLosses").value = String(cfg.max_consecutive_losses ?? 6);
    el("remoteBrainUrl").value = cfg.remote_brain_url || "";
    el("remoteBrainBadge").textContent = cfg.remote_brain_url ? "远程 HTTP" : "本地直连";

    const guard = data.guard || {};
    const guardBanner = el("missionsGuardBanner");
    if (guard.paused) {
      guardBanner.classList.remove("hidden");
      el("missionsGuardText").textContent = guard.pause_reason || "触发安全熔断已暂停";
    } else {
      guardBanner.classList.add("hidden");
    }

    const chest = data.chest_state || {};
    const opened = Number(chest.chests_opened_today ?? 0);
    const limit = Math.max(1, Number(chest.chest_daily_limit ?? cfg.chest_daily_limit ?? 5));
    const chestPct = Math.min(100, Math.round((opened / limit) * 100));
    el("chestProgressText").textContent = `${opened} / ${chest.chest_daily_limit ?? cfg.chest_daily_limit ?? 5}`;
    el("chestProgressBar").style.width = `${chestPct}%`;

    const decision = data.decision || {};
    const decReason = decision.reason_cn || decision.reason || "";
    el("missionsDecisionText").textContent = decReason
      ? `当前调度：${decReason}`
      : "当前调度动作：待计算";

    const mm = data.master_memory || {};
    el("masterMemoryStatus").textContent = mm.available
      ? `已加载主数据：${mm.path || mm.source}`
      : "未定位到本地 mastermemory.bytes，当前使用内置中文字典兜底";

    setMissionsUiState(data.ui_state || "empty", data.status_message || "");
    if (data.ui_state === "normal") {
      renderMissionsTable(data);
    } else {
      el("missionsCountBadge").textContent = "0 项任务";
    }
  }

  function renderLiveDecks(data) {
    if (!data) return;
    const decks = data.decks || [];
    el("liveDecksBadge").textContent = decks.length ? `${decks.length} 套已缓存` : "未同步";
    el("liveDecksStateText").textContent = data.status_message || "";
    const box = el("liveDecksList");
    box.innerHTML = "";
    if (!decks.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "暂无大厅卡组缓存";
      box.appendChild(empty);
      return;
    }
    const activeId = data.active_deck ? data.active_deck.deck_id : null;
    decks.forEach((d) => {
      const card = document.createElement("div");
      card.className = "live-deck-item";
      if (activeId && d.deck_id === activeId) {
        card.classList.add("active");
      }
      const tag = d.is_own === false ? "预设" : "自组";
      const clsName = d.class_name || `职业#${d.class_id ?? 0}`;
      const cardCount = (d.order || d.cards || []).length;

      const leftDiv = document.createElement("div");
      const strongName = document.createElement("strong");
      strongName.textContent = d.name || "未命名卡组";
      const metaDiv = document.createElement("div");
      metaDiv.className = "muted";
      metaDiv.textContent = `${clsName} · ${tag} · ${cardCount} 张`;
      leftDiv.appendChild(strongName);
      leftDiv.appendChild(metaDiv);

      const badgeSpan = document.createElement("span");
      badgeSpan.className = `badge ${activeId === d.deck_id ? "badge-me" : "pill-neutral"}`;
      badgeSpan.textContent = activeId === d.deck_id ? "当前识别" : tag;

      card.appendChild(leftDiv);
      card.appendChild(badgeSpan);
      box.appendChild(card);
    });
  }

  async function loadMissionsPanel() {
    setMissionsUiState("loading", "正在同步每日任务与缓存卡组…");
    try {
      const [mStatus, decksRes] = await Promise.all([
        api("/api/missions/status"),
        api("/api/decks/live"),
      ]);
      renderMissionsStatus(mStatus);
      renderLiveDecks(decksRes);
    } catch (err) {
      setMissionsUiState("error", `同步失败：${err.message}`);
    }
  }

  async function planMissions() {
    setMissionsUiState("loading", "正在计算任务换牌与卡组调度计划…");
    try {
      const res = await api("/api/missions/plan", "POST", {});
      renderMissionsStatus(res);
    } catch (err) {
      setMissionsUiState("error", `调度试算失败：${err.message}`);
    }
  }

  async function saveMissionsConfig(extra = {}) {
    const selectedMode =
      document.querySelector('input[name="missionsMode"]:checked')?.value ||
      "stop_when_missions_done";
    const payload = {
      enabled: el("missionsEnabled").checked,
      automation_mode: selectedMode,
      chest_daily_limit: Number(el("missionsChestLimit").value || 5),
      max_games: Number(el("missionsMaxGames").value || 20),
      max_consecutive_losses: Number(el("missionsMaxLosses").value || 6),
      remote_brain_url: el("remoteBrainUrl").value.trim(),
      ...extra,
    };
    try {
      const res = await api("/api/missions/config", "POST", payload);
      el("missionsCfgMsg").textContent = "配置已保存并生效";
      if (res.status) {
        renderMissionsStatus(res.status);
      }
    } catch (err) {
      el("missionsCfgMsg").textContent = `保存失败：${err.message}`;
    }
  }

  async function probeRemoteBrain() {
    el("remoteBrainStatus").textContent = "正在探测大脑连通性…";
    try {
      const urlVal = el("remoteBrainUrl").value.trim();
      if (urlVal) {
        await saveMissionsConfig();
      }
      const res = await api("/api/brain/health?probe=1");
      if (res.remote_health) {
        if (res.remote_health.ok) {
          el("remoteBrainStatus").textContent = `远程大脑连通正常（可用模型：${(res.remote_health.available_models || []).length}）`;
        } else {
          el("remoteBrainStatus").textContent = `远程大脑不可达（将自动回退本地）：${res.remote_health.error || "连接失败"}`;
        }
      } else {
        el("remoteBrainStatus").textContent = `本机大脑就绪（可用模型：${(res.available_models || []).length}）`;
      }
    } catch (err) {
      el("remoteBrainStatus").textContent = `探测失败：${err.message}`;
    }
  }

  el("btnToggleImport")?.addEventListener("click", () => {
    el("importDrawer")?.classList.toggle("hidden");
  });
  el("btnCloseImport")?.addEventListener("click", () => {
    el("importDrawer")?.classList.add("hidden");
  });

  el("btnParseDeck")?.addEventListener("click", async () => {
    const code = el("deckCodeInput").value.trim();
    const summary = el("importSummary");
    try {
      const res = await api("/api/decks/import", "POST", { deck_code: code });
      if (res.valid) {
        summary.textContent = `解析成功：${res.class_name}（${res.cards.length} 张）` +
          (res.matched_ace ? ` · 命中专精模型【${res.matched_ace}】（相似度 ${(res.similarity * 100).toFixed(1)}%）` : " · 将使用启发式搜索");
        el("btnApplyMyDeck").disabled = false;
      } else {
        summary.textContent = `构筑校验未通过：${(res.errors || []).join("；")}`;
        el("btnApplyMyDeck").disabled = true;
      }
    } catch (err) {
      summary.textContent = `解析失败：${err.message}`;
      el("btnApplyMyDeck").disabled = true;
    }
  });

  el("btnApplyMyDeck")?.addEventListener("click", () => {
    state.customMyDeckCode = el("deckCodeInput").value.trim();
    el("importDrawer")?.classList.add("hidden");
    startNewMatch();
  });

  el("myDeckSelect")?.addEventListener("change", () => {
    state.customMyDeckCode = null;
  });

  el("btnNewMatch")?.addEventListener("click", startNewMatch);
  el("btnAiAnalyze")?.addEventListener("click", runAiAnalyze);
  el("btnEndTurn")?.addEventListener("click", () => stepAction(0));
  el("btnExecAiStep")?.addEventListener("click", () => {
    if (state.lastAdvice && state.lastAdvice.recommended_action !== undefined) {
      stepAction(state.lastAdvice.recommended_action);
    }
  });
  el("actuatorRiskAck")?.addEventListener("change", () => {
    if (!state.actuatorEnabled) {
      el("btnToggleActuator").disabled = !el("actuatorRiskAck").checked;
    }
  });
  el("btnSaveActuatorCfg")?.addEventListener("click", () => saveActuatorConfig(null));
  el("btnToggleActuator")?.addEventListener("click", () => saveActuatorConfig(!state.actuatorEnabled));

  el("btnRefreshMissions")?.addEventListener("click", loadMissionsPanel);
  el("btnPlanMissions")?.addEventListener("click", planMissions);
  el("btnSaveMissionsCfg")?.addEventListener("click", () => saveMissionsConfig());
  el("btnResetGuard")?.addEventListener("click", () => saveMissionsConfig({ reset_guard: true }));
  el("btnTestRemoteBrain")?.addEventListener("click", probeRemoteBrain);

  window.SVWBWorkbench = {
    loadMissionsPanel,
    initStatus,
  };

  initStatus().catch((err) => {
    if (el("phaseBanner")) {
      el("phaseBanner").textContent = `初始化失败：${err.message}`;
    }
  });
})();
