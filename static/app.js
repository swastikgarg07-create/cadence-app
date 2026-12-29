(() => {
  'use strict';

  const sessionId = 'session-' + Math.random().toString(36).slice(2, 10);
  let activeMode = 'simulator';
  let queuedShots = [];

  const el = {
    piiBadge: document.getElementById('piiBadge'),
    turnCountBadge: document.getElementById('turnCountBadge'),
    wipeBtn: document.getElementById('wipeBtn'),
    srcTabs: document.querySelectorAll('[data-src-tab]'),
    srcPanes: document.querySelectorAll('.src-pane'),
    panelTabs: document.querySelectorAll('[data-panel-tab]'),
    panels: document.querySelectorAll('[data-panel]'),
    presetBtns: document.querySelectorAll('[data-preset]'),
    rawTextInput: document.getElementById('rawTextInput'),
    ingestTextBtn: document.getElementById('ingestTextBtn'),
    dropzone: document.getElementById('dropzone'),
    shotInput: document.getElementById('shotInput'),
    thumbList: document.getElementById('thumbList'),
    extractShotsBtn: document.getElementById('extractShotsBtn'),
    igFileInput: document.getElementById('igFileInput'),
    targetInput: document.getElementById('targetInput'),
    maskInput: document.getElementById('maskInput'),
    apiKeyInput: document.getElementById('apiKeyInput'),
    detectModelsBtn: document.getElementById('detectModelsBtn'),
    modelSelect: document.getElementById('modelSelect'),
    keyHint: document.getElementById('keyHint'),
    consentBox: document.getElementById('consentBox'),
    personaHeading: document.getElementById('personaHeading'),
    engineLabel: document.getElementById('engineLabel'),
    modeBtns: document.querySelectorAll('[data-mode]'),
    chatStream: document.getElementById('chatStream'),
    simForm: document.getElementById('simForm'),
    msgInput: document.getElementById('msgInput'),
    sendBtn: document.getElementById('sendBtn'),
    evalBtn: document.getElementById('evalBtn'),
    mWords: document.getElementById('mWords'),
    mLower: document.getElementById('mLower'),
    mLoss: document.getElementById('mLoss'),
    mClf: document.getElementById('mClf'),
    bBase: document.getElementById('bBase'),
    bRag: document.getElementById('bRag'),
    bGain: document.getElementById('bGain'),
    bLat: document.getElementById('bLat'),
    ragList: document.getElementById('ragList'),
    corpusList: document.getElementById('corpusList')
  };

  function esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function addRow(kind, role, text, foot = '') {
    const row = document.createElement('div');
    row.className = `flat-row ${kind}`;
    row.innerHTML = `
      <div class="flat-role"><span>${esc(role)}</span><span>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span></div>
      <div class="flat-text">${esc(text)}</div>
      ${foot ? `<div class="flat-foot">${esc(foot)}</div>` : ''}
    `;
    el.chatStream.appendChild(row);
    el.chatStream.scrollTop = el.chatStream.scrollHeight;
  }

  function applyIngestState(data) {
    el.piiBadge.textContent = `${data.pii_redactions} PII Scrubbed`;
    el.turnCountBadge.textContent = `${data.turn_count} turns`;
    el.targetInput.value = data.target_speaker;
    el.personaHeading.textContent = data.target_speaker;
    el.msgInput.placeholder = `Message ${data.target_speaker}...`;

    el.mWords.textContent = data.dna.avg_words;
    el.mLower.textContent = `${data.dna.lowercase_pct}%`;
    el.mLoss.textContent = Number(data.torch_loss).toFixed(3);
    el.mClf.textContent = `${Math.round(data.clf_acc * 100)}%`;

    el.corpusList.innerHTML = (data.corpus || [])
      .map((t) => {
        const clean = esc(t.text).replace(/\[(EMAIL|PHONE|URL|HANDLE|ID_NUM|PERSON)\]/g, '<span class="pii-mark">[$1]</span>');
        return `<div class="list-row"><strong>${esc(t.speaker)}:</strong> ${clean}</div>`;
      })
      .join('');
  }

  async function apiJson(url, payload) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  async function loadPreset(presetId) {
    el.presetBtns.forEach((b) => b.classList.toggle('active', b.dataset.preset === presetId));
    const data = await apiJson('/api/ingest/text', {
      session_id: sessionId,
      kind: 'preset',
      preset_id: presetId,
      mask_names: el.maskInput.value
    });
    applyIngestState(data);
    await runBenchmark();
    addRow('sim', 'System', `Loaded ${data.label} (${data.turn_count} turns, PyTorch loss ${data.torch_loss}).`);
  }

  async function runBenchmark() {
    try {
      const b = await apiJson('/api/benchmark', { session_id: sessionId });
      if (b.error) return;
      el.bBase.textContent = `${b.baseline_pct}%`;
      el.bRag.textContent = `${b.ml_rag_pct}%`;
      el.bGain.textContent = `${b.gain_pct >= 0 ? '+' : ''}${b.gain_pct}%`;
      el.bLat.textContent = `${b.latency_ms} ms`;
    } catch {
      // ignore if empty
    }
  }

  async function detectModels() {
    const key = el.apiKeyInput.value.trim();
    if (key.length < 15) {
      el.keyHint.textContent = 'Offline PyTorch + Sklearn active.';
      el.engineLabel.textContent = 'PyTorch + Scikit-learn';
      return;
    }
    el.keyHint.textContent = 'Detecting active Gemini models...';
    try {
      const res = await apiJson('/api/models', { api_key: key });
      if (res.models.length > 0) {
        el.modelSelect.innerHTML = res.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
        el.keyHint.textContent = `Key valid — ${res.models.length} models ready.`;
        el.engineLabel.textContent = `Gemini (${el.modelSelect.value}) + PyTorch`;
      }
    } catch (err) {
      el.keyHint.textContent = err.message;
    }
  }

  el.srcTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.srcTab;
      el.srcTabs.forEach((b) => b.classList.toggle('active', b === btn));
      document.getElementById('tab-text').hidden = target !== 'text';
      document.getElementById('tab-shots').hidden = target !== 'shots';
      document.getElementById('tab-ig').hidden = target !== 'ig';
    });
  });

  el.panelTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.panelTab;
      el.panelTabs.forEach((b) => b.classList.toggle('active', b === btn));
      el.panels.forEach((p) => p.classList.toggle('is-mobile-active', p.dataset.panel === target));
    });
  });

  el.modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      activeMode = btn.dataset.mode;
      el.modeBtns.forEach((b) => b.classList.toggle('active', b === btn));
      el.sendBtn.textContent = activeMode === 'coach' ? 'Coach' : 'Simulate';
    });
  });

  el.presetBtns.forEach((btn) => {
    btn.addEventListener('click', () => loadPreset(btn.dataset.preset));
  });

  el.ingestTextBtn.addEventListener('click', async () => {
    try {
      const data = await apiJson('/api/ingest/text', {
        session_id: sessionId,
        kind: 'text',
        content: el.rawTextInput.value,
        target_speaker: el.targetInput.value,
        mask_names: el.maskInput.value
      });
      applyIngestState(data);
      await runBenchmark();
      addRow('sim', 'System', `Parsed ${data.turn_count} turns and trained PyTorch encoder (loss ${data.torch_loss}).`);
    } catch (err) {
      addRow('error', 'Ingest Error', err.message);
    }
  });

  el.igFileInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    try {
      const data = await apiJson('/api/ingest/text', {
        session_id: sessionId,
        kind: 'instagram',
        content: text,
        target_speaker: el.targetInput.value,
        mask_names: el.maskInput.value
      });
      applyIngestState(data);
      await runBenchmark();
      addRow('sim', 'System', `Loaded Instagram export (${data.turn_count} turns).`);
    } catch (err) {
      addRow('error', 'Instagram Error', err.message);
    }
  });

  function stageFiles(files) {
    queuedShots = Array.from(files).filter((f) => f.type.startsWith('image/')).slice(0, 15);
    el.thumbList.innerHTML = queuedShots.map((f) => `<img src="${URL.createObjectURL(f)}" alt="${esc(f.name)}" />`).join('');
  }

  el.dropzone.addEventListener('click', () => el.shotInput.click());
  el.dropzone.addEventListener('dragover', (e) => e.preventDefault());
  el.dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    stageFiles(e.dataTransfer.files);
  });
  el.shotInput.addEventListener('change', (e) => stageFiles(e.target.files));

  el.extractShotsBtn.addEventListener('click', async () => {
    if (!queuedShots.length) return addRow('error', 'Screenshots', 'Select or drop screenshots first.');
    const key = el.apiKeyInput.value.trim();
    if (key.length < 15) return addRow('error', 'Gemini Key Required', 'Enter your Gemini API key to parse images.');

    const fd = new FormData();
    fd.append('session_id', sessionId);
    fd.append('api_key', key);
    fd.append('model', el.modelSelect.value);
    fd.append('target_speaker', el.targetInput.value);
    fd.append('mask_names', el.maskInput.value);
    queuedShots.forEach((f) => fd.append('files', f));

    el.extractShotsBtn.disabled = true;
    el.extractShotsBtn.textContent = 'Extracting...';
    try {
      const res = await fetch('/api/ingest/screenshots', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      queuedShots = [];
      el.thumbList.innerHTML = '';
      applyIngestState(data);
      await runBenchmark();
      addRow('sim', 'System', `Extracted ${data.turn_count} turns via ${data.model_used} and purged raw images.`);
    } catch (err) {
      addRow('error', 'Extraction Error', err.message);
    } finally {
      el.extractShotsBtn.disabled = false;
      el.extractShotsBtn.textContent = 'Extract & Purge Images';
    }
  });

  el.detectModelsBtn.addEventListener('click', detectModels);
  el.apiKeyInput.addEventListener('change', detectModels);
  el.modelSelect.addEventListener('change', () => {
    if (el.apiKeyInput.value.trim().length >= 15) {
      el.engineLabel.textContent = `Gemini (${el.modelSelect.value}) + PyTorch`;
    }
  });

  el.evalBtn.addEventListener('click', runBenchmark);

  el.wipeBtn.addEventListener('click', async () => {
    await apiJson('/api/wipe', { session_id: sessionId });
    queuedShots = [];
    el.thumbList.innerHTML = '';
    el.apiKeyInput.value = '';
    el.rawTextInput.value = '';
    el.piiBadge.textContent = '0 PII Scrubbed';
    el.turnCountBadge.textContent = '0 turns';
    el.corpusList.innerHTML = '';
    el.ragList.innerHTML = '<div class="list-row muted">Session wiped.</div>';
    el.chatStream.innerHTML = '';
    ['mWords', 'mLower', 'mLoss', 'mClf', 'bBase', 'bRag', 'bGain', 'bLat'].forEach((id) => (el[id].textContent = '—'));
    addRow('sim', 'System', 'Session RAM wiped cleanly.');
  });

  el.simForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const msg = el.msgInput.value.trim();
    if (!msg) return;
    el.msgInput.value = '';
    addRow('user', 'You', msg);

    el.sendBtn.disabled = true;
    try {
      const data = await apiJson('/api/simulate', {
        session_id: sessionId,
        message: msg,
        mode: activeMode,
        consent: el.consentBox.checked,
        api_key: el.apiKeyInput.value.trim(),
        model: el.modelSelect.value,
        target_speaker: el.targetInput.value
      });

      el.ragList.innerHTML = (data.rag_matches || [])
        .map(
          (m) => `
          <div class="list-row">
            <div class="meta"><span>${esc(m.speaker)}</span><span>sim ${m.score}</span></div>
            <div>${esc(m.text)}</div>
          </div>
        `
        )
        .join('');

      addRow(
        'sim',
        `${data.persona} · ${activeMode === 'coach' ? 'Coach' : 'AI Sim'}`,
        data.reply,
        `${data.coach_note} | PyTorch sim ${data.torch_sim} | Sklearn prob ${data.sklearn_prob}`
      );
    } catch (err) {
      addRow('error', 'Error', err.message);
    } finally {
      el.sendBtn.disabled = false;
    }
  });

  loadPreset('hinglish');
})();
