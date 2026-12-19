(() => {
  const state = {
    matchId: null,
    customMyDeckCode: null,
    lastAdvice: null,
    busy: false,
    actuatorEnabled: false,
  };

  const el = (id) => document.getElementById(id);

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
      box.innerHTML = `
        <div class="card-title" title="${card.name}">${card.name}</div>
        <div class="kw-line">${kws}</div>
        <div class="card-stats">
          <span class="cost-chip">${card.cost}费</span>
          <span class="atk-hp">${statsText}</span>
        </div>
      `;
      container.appendChild(box);
    }
  }

  function renderHand(cards) {
    const box = el("myHand");
    box.innerHTML = "";
    if (!cards.length) {
      box.innerHTML = '<div class="muted">当前无手牌</div>';
      return;
    }
    cards.forEach((c, idx) => {
      const item = document.createElement("div");
      item.className = "hand-card";
      const statStr = c.card_type === "随从" ? `${c.attack ?? 0}/${c.life ?? 0}` : c.card_type;
      item.innerHTML = `
        <div class="card-title" title="${c.name}">#${idx + 1} ${c.name}</div>
        <div class="kw-line">${(c.keywords || []).slice(0, 2).join("·") || c.card_type}</div>
        <div class="card-stats">
          <span class="cost-chip">${c.cost}费</span>
          <span class="atk-hp">${statStr}</span>
        </div>
      `;
      box.appendChild(item);
    });
  }

  function renderLegalActions(actionsCn, recommendedAction) {
    const box = el("legalActions");
    box.innerHTML = "";
    if (!actionsCn.length) {
      box.innerHTML = '<div class="muted">当前无可执行动作</div>';
      el("btnEndTurn").disabled = true;
      return;
    }
    const hasEndTurn = actionsCn.some((a) => a.action_id === 0);
    el("btnEndTurn").disabled = !hasEndTurn || state.busy;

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
      stepsBox.innerHTML = '<li class="muted">暂无推荐动作</li>';
    } else {
      advice.steps_cn.forEach((s) => {
        const li = document.createElement("li");
        li.textContent = `${s.text_cn} (估值 ${Number(s.q_value).toFixed(2)})`;
        stepsBox.appendChild(li);
      });
    }

    const archBox = el("oppArchList");
    archBox.innerHTML = "";
    if (!advice.opp_top_archetypes || !advice.opp_top_archetypes.length) {
      archBox.innerHTML = '<div class="muted">尚无同职业构筑参照</div>';
    } else {
      advice.opp_top_archetypes.forEach((a) => {
        const p = Math.round((a.prob || 0) * 100);
        const row = document.createElement("div");
        row.className = "arch-row";
        row.innerHTML = `
          <div class="arch-meta"><span>${a.name}</span><b>${p}%</b></div>
          <div class="arch-bar-track"><div class="arch-bar-fill" style="width:${p}%"></div></div>
        `;
        archBox.appendChild(row);
      });
    }

    const warnBox = el("oppWarningsList");
    warnBox.innerHTML = "";
    if (!advice.opp_warnings_cn || !advice.opp_warnings_cn.length) {
      warnBox.innerHTML = '<li class="muted">暂无高费威胁预警</li>';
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
      const winText = st.winner === 0 ? "🎉 对局胜利！" : "💀 对局失败";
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
      // 刷新高亮推荐动作
      const buttons = el("legalActions").querySelectorAll(".action-btn");
      buttons.forEach((btn) => btn.classList.remove("recommended"));
      // 重新拉取当前合法按钮文本匹配高亮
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
    mySel.innerHTML = "";
    oppSel.innerHTML = "";

    const fillSelect = (sel, defaultId) => {
      const grpAce = document.createElement("optgroup");
      grpAce.label = "三大王牌专精";
      (status.ace_decks || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = `★ ${d.name}`;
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

  el("btnToggleImport").addEventListener("click", () => {
    el("importDrawer").classList.toggle("hidden");
  });
  el("btnCloseImport").addEventListener("click", () => {
    el("importDrawer").classList.add("hidden");
  });

  el("btnParseDeck").addEventListener("click", async () => {
    const code = el("deckCodeInput").value.trim();
    const summary = el("importSummary");
    try {
      const res = await api("/api/decks/import", "POST", { deck_code: code });
      if (res.valid) {
        summary.textContent = `解析成功：${res.class_name}（${res.cards.length} 张）` +
          (res.matched_ace ? ` · 命中专精模型【${res.matched_ace}】(相似度 ${(res.similarity * 100).toFixed(1)}%)` : " · 将使用启发式搜索");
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

  el("btnApplyMyDeck").addEventListener("click", () => {
    state.customMyDeckCode = el("deckCodeInput").value.trim();
    el("importDrawer").classList.add("hidden");
    startNewMatch();
  });

  el("myDeckSelect").addEventListener("change", () => {
    state.customMyDeckCode = null;
  });

  el("btnNewMatch").addEventListener("click", startNewMatch);
  el("btnAiAnalyze").addEventListener("click", runAiAnalyze);
  el("btnEndTurn").addEventListener("click", () => stepAction(0));
  el("btnExecAiStep").addEventListener("click", () => {
    if (state.lastAdvice && state.lastAdvice.recommended_action !== undefined) {
      stepAction(state.lastAdvice.recommended_action);
    }
  });
  el("actuatorRiskAck").addEventListener("change", () => {
    if (!state.actuatorEnabled) {
      el("btnToggleActuator").disabled = !el("actuatorRiskAck").checked;
    }
  });
  el("btnSaveActuatorCfg").addEventListener("click", () => saveActuatorConfig(null));
  el("btnToggleActuator").addEventListener("click", () => saveActuatorConfig(!state.actuatorEnabled));

  initStatus().catch((err) => {
    el("phaseBanner").textContent = `初始化失败：${err.message}`;
  });
})();
