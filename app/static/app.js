/* 低显存 AI 工作台 — 前端（零构建，原生 JS） */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = {
    config: null,
    templates: [],
    styleId: "realistic",
    status: null,
    imgJobId: null,
    vidJobId: null,
    lastLogTs: 0,
    logName: "comfyui",
    replicate: null,
    downloadsTimer: null,
    compareSel: [],
    doctor: null,
    // ---- v2.0 ----
    loraItems: [],
    loraStack: [],
    sbProjectId: null,
    sbScenes: [],
    sbDraft: false,
    sbPoll: null,
    revStatus: null,
    // ---- v3.0 ----
    mode: "novice",
    audioBackends: null,
    audioProject: "",
    lastVoice: null,
    lastBgm: null,
    gridRunId: null,
    postOps: [],
    postCatalog: null,
    wizard: null,
    // ---- v4.0 ----
    galleryPage: 1,
    galleryPages: 1,
    projects: [],
    activeProjectId: "",
    paletteItems: [],
    paletteSel: 0,
    wildcardLibs: [],
    // ---- v4.2 ----
    ocCameraPresets: [],
    ocComicPresets: [],
    ocCameraSel: "",
    ocComicSel: "",
    ocLastProjectId: "",
    // ---- v4.3 ----
    pcCards: [],
    pcSummary: null,
    pcCat: "",
    pcQuery: "",
    pcLoaded: false,
  };

  const MEDIA = (p) => "/api/v2/media/file?path=" + encodeURIComponent(p || "");

  function toast(msg, ok) {
    const t = $("#toast");
    if (!t) return;
    t.textContent = msg;
    t.className = "toast show" + (ok === false ? " err" : "");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { t.className = "toast"; }, 3200);
  }

  // 全局兵底：任何没 catch 的 Promise 拒绝都不再静默，统一弹 toast（v4.0 审计）
  window.addEventListener("unhandledrejection", (ev) => {
    const r = ev && ev.reason;
    const msg = (r && (r.message || r.detail)) || String(r || "异步请求失败");
    toast(msg, false);
    if (ev && ev.preventDefault) ev.preventDefault();
  });

  async function api(path, opts) {
    const o = Object.assign({ headers: { "Content-Type": "application/json" } }, opts || {});
    if (o.body && typeof o.body !== "string") o.body = JSON.stringify(o.body);
    const res = await fetch(path, o);
    let data = null;
    try { data = await res.json(); } catch (e) { data = { detail: await res.text().catch(() => "") }; }
    if (!res.ok) {
      const err = new Error((data && (data.detail || data.message)) || ("请求失败 " + res.status));
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = reject;
      r.readAsDataURL(file);
    });
  }

  // ---------------- 页签 ----------------
  $$("#tabs button").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#tabs button").forEach((x) => x.classList.remove("active"));
      $$(".tab").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      const tab = $("#tab-" + b.dataset.tab);
      if (tab) tab.classList.add("active");
      if (b.dataset.tab === "gallery") loadGallery();
      if (b.dataset.tab === "queue") loadQueue();
      if (b.dataset.tab === "tools") { loadLibrary(); loadCharacters(); loadPromptCards(); loadWildcardLibs(); }
      if (b.dataset.tab === "launcher") refreshLogs();
      if (b.dataset.tab === "models") { loadCatalog(); loadDownloads(); }
      if (b.dataset.tab === "settings") { renderSettings(); loadBridgeConfig(); loadExperimental(); loadBackups(); }
      if (b.dataset.tab === "replicate") loadReverseBackends();
      if (b.dataset.tab === "loras") scanLoras();
      if (b.dataset.tab === "storyboard") { loadSbList(); loadSbChars(); }
      if (b.dataset.tab === "oneclick") loadOneclick();
      if (b.dataset.tab === "audio") loadAudioTab();
      if (b.dataset.tab === "grid") loadGridTab();
      if (b.dataset.tab === "post") loadPostTab();
      if (b.dataset.tab === "projects") loadProjects();
    });
  });
  function switchTab(tab) {
    const btn = $('#tabs button[data-tab="' + tab + '"]');
    if (btn) btn.click();
  }

  // ---------------- 状态轮询 ----------------
  async function pollStatus() {
    try {
      const s = await api("/api/status");
      state.status = s;
      const c = s.services.comfyui, w = s.services.wangp;
      setPill("#pillComfy", "ComfyUI：" + c.state_label, c.state === "ready" ? "ok" : c.state === "error" ? "err" : c.state === "starting" ? "warn" : "");
      setPill("#pillWangp", "WanGP：" + w.state_label, w.state === "ready" ? "ok" : w.state === "error" ? "err" : "");
      const g = s.gpu;
      if (g.available) {
        const pct = g.total_mb ? Math.round(g.used_mb / g.total_mb * 100) : 0;
        setPill("#pillVram", "显存：" + (g.used_mb / 1024).toFixed(1) + " / " + (g.total_mb / 1024).toFixed(1) + " GB（" + pct + "%）", pct > 92 ? "err" : pct > 75 ? "warn" : "ok");
      } else {
        setPill("#pillVram", "显存：不可用（无 GPU 信息）", "warn");
      }
      setPill("#pillLan", "手机遥控：" + (s.lan.enabled ? "开" : "关"), s.lan.enabled ? "warn" : "");
      renderLauncher(s);
    } catch (e) { /* 静默 */ }
  }
  function setPill(sel, text, cls) {
    const el = $(sel);
    if (!el) return;
    el.innerHTML = "<b>" + esc(text) + "</b>";
    el.className = "pill " + (cls || "");
  }

  function renderLauncher(s) {
    const c = s.services.comfyui, w = s.services.wangp;
    $("#stateComfy").textContent = c.state_label + (c.pid ? "（PID " + c.pid + "）" : "") + (c.last_error ? " · " + c.last_error : "");
    $("#dotComfy").className = "dot " + c.state;
    $("#stateWangp").textContent = w.state_label + (w.last_error ? " · " + w.last_error : "");
    $("#dotWangp").className = "dot " + w.state;
    $("#linkComfyNative").href = s.comfy_url || "http://127.0.0.1:8188";
    $("#mutexHistory").innerHTML = (s.mutex.history || []).map((h) => "<li>" + esc(h) + "</li>").join("");
    const g = s.gpu;
    let html = "";
    if (g.available) {
      g.gpus.forEach((x) => {
        const pct = x.total_mb ? Math.round(x.used_mb / x.total_mb * 100) : 0;
        html += '<div><b>GPU' + x.index + " " + esc(x.name) + "</b>：已用 " + (x.used_mb / 1024).toFixed(1) + "GB / 共 " + (x.total_mb / 1024).toFixed(1) + "GB（空闲 " + (x.free_mb / 1024).toFixed(1) + "GB）</div>";
        html += '<div class="vram-bar"><div style="width:' + pct + '%"></div></div>';
      });
      html += '<div class="small-text">数据来源：' + esc(g.backend) + "</div>";
    } else {
      html = '<div class="hint">' + esc(g.note || "没有检测到 NVIDIA 显卡") + "</div>";
    }
    $("#vramBox").innerHTML = html;
    $("#vidGpuInfo").innerHTML = html;
  }

  // ---------------- 模板（生图） ----------------
  async function loadTemplates() {
    const data = await api("/api/templates");
    state.templates = data.templates;
    $("#styleCards").innerHTML = state.templates.map((t) =>
      '<div class="style-card' + (t.id === state.styleId ? " active" : "") + '" data-id="' + t.id + '">' +
      '<div class="ico">' + t.icon + '</div><div class="nm">' + esc(t.name) + '</div><div class="tag">' + esc(t.tagline) + "</div></div>"
    ).join("");
    $$("#styleCards .style-card").forEach((el) => el.addEventListener("click", () => selectStyle(el.dataset.id)));
    selectStyle(state.styleId);
  }

  function currentTemplate() { return state.templates.find((t) => t.id === state.styleId); }

  function selectStyle(id) {
    state.styleId = id;
    $$("#styleCards .style-card").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
    const t = currentTemplate();
    if (!t) return;
    const p = t.effective_default || {};
    $("#styleInfo").innerHTML = esc(t.desc) + "<br>底模：" + esc(t.model_key) + "（" + esc((t.required_models[0] || {}).license || "") + "）· " + esc((t.required_models[0] || {}).vram_8gb || "") +
      (t.preferred ? '<br><b style="color:var(--ok)">已记住你的偏好参数</b>（' + esc(t.preferred.source) + "）" : "");
    $("#prefHint").textContent = t.preferred ? "当前默认已应用你选过的偏好参数" : "尚无偏好记忆（A/B 点选后自动记住）";
    $("#imgAspect").innerHTML = Object.keys(t.aspects).map((k) => '<option value="' + k + '">' + k + "（" + t.aspects[k][0] + "×" + t.aspects[k][1] + "）</option>").join("");
    $("#imgAspect").value = p.aspect || t.default_aspect;
    $("#imgWidth").value = p.width || "";
    $("#imgHeight").value = p.height || "";
    $("#imgSteps").value = p.steps || "";
    $("#imgCfg").value = p.cfg || "";
    $("#imgSampler").value = p.sampler || "";
    $("#imgScheduler").value = p.scheduler || "";
    $("#imgLora").value = p.lora || "";
    $("#imgDenoise").value = p.denoise || "";
    $("#imgUpscale").checked = !!(p.auto_upscale || t.recommend_upscale && false);
    const st = t.stats || {};
    $("#imgStats").textContent = st.available ? ("本机历史 " + st.count + " 次 · 中位耗时 " + st.median_seconds + " 秒（" + st.note + "）") : st.note || "";
    if (t.id === "anime" || t.id === "guofeng") $("#imgMode").value = "txt2img";
    updateImgUploadRow();
  }

  $("#imgAspect").addEventListener("change", () => {
    const t = currentTemplate();
    if (!t) return;
    const wh = t.aspects[$("#imgAspect").value];
    if (wh) { $("#imgWidth").value = wh[0]; $("#imgHeight").value = wh[1]; }
  });

  // ---------------- 遮罩画布 ----------------
  const maskState = { img: null, strokes: [] };
  function updateImgUploadRow() {
    const mode = $("#imgMode").value;
    $("#imgUploadRow").style.display = mode === "txt2img" ? "none" : "flex";
    const cv = $("#maskCanvas");
    if (mode === "inpaint") {
      cv.classList.remove("canvas-hidden");
      $("#maskHint").textContent = "在图上涂抹要重绘的区域（红色笔迹）；白色区域才会被重绘。";
    } else {
      cv.classList.add("canvas-hidden");
      $("#maskHint").textContent = mode === "img2img" ? "上传底图 + 提示词，重绘幅度越大改动越多（默认 0.6）。" : "";
    }
    drawCanvas();
  }
  $("#imgMode").addEventListener("change", updateImgUploadRow);

  $("#imgFile").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const url = await fileToDataUrl(f);
    const im = new Image();
    im.onload = () => { maskState.img = im; maskState.strokes = []; drawCanvas(); };
    im.src = url;
  });

  function drawCanvas() {
    const cv = $("#maskCanvas");
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = "#0b0e1c";
    ctx.fillRect(0, 0, cv.width, cv.height);
    if (maskState.img) {
      const im = maskState.img;
      const scale = Math.min(cv.width / im.width, cv.height / im.height);
      const w = im.width * scale, h = im.height * scale;
      const ox = (cv.width - w) / 2, oy = (cv.height - h) / 2;
      ctx.drawImage(im, ox, oy, w, h);
      maskState._layout = { w, h, ox, oy };
    } else {
      maskState._layout = null;
    }
    ctx.lineWidth = 18;
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(255,80,80,0.65)";
    maskState.strokes.forEach((st) => {
      if (st.length < 2) return;
      ctx.beginPath();
      st.forEach((p, i) => {
        const x = p[0] * cv.width, y = p[1] * cv.height;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }

  let drawing = false;
  $("#maskCanvas").addEventListener("mousedown", (e) => {
    if (!maskState.img) return;
    drawing = true;
    const r = e.target.getBoundingClientRect();
    maskState.strokes.push([[(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]]);
  });
  $("#maskCanvas").addEventListener("mousemove", (e) => {
    if (!drawing || !maskState.strokes.length) return;
    const r = e.target.getBoundingClientRect();
    maskState.strokes[maskState.strokes.length - 1].push([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
    drawCanvas();
  });
  window.addEventListener("mouseup", () => { drawing = false; });

  function exportMaskDataUrl() {
    if (!maskState.img) return "";
    const im = maskState.img;
    const c = document.createElement("canvas");
    c.width = im.width; c.height = im.height;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.lineWidth = Math.max(24, im.width * 0.05);
    ctx.lineCap = "round";
    ctx.strokeStyle = "#fff";
    maskState.strokes.forEach((st) => {
      if (st.length < 1) return;
      ctx.beginPath();
      st.forEach((p, i) => {
        const x = p[0] * c.width, y = p[1] * c.height;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
    return c.toDataURL("image/png");
  }

  // ---------------- 提示词翻译 ----------------
  $("#btnTranslate").addEventListener("click", async () => {
    const text = $("#imgPrompt").value.trim();
    if (!text) return toast("先写提示词");
    try {
      const r = await api("/api/prompts/translate", { method: "POST", body: { text } });
      $("#imgPrompt").value = r.text;
      if (r.unresolved && r.unresolved.length) toast("有些中文没翻出：" + r.unresolved.join("、"), false);
      else toast("已转为英文（本地词典）");
    } catch (e) { toast(e.message, false); }
  });

  $("#btnApplyPref").addEventListener("click", async () => {
    await api("/api/preferences/" + state.styleId + "/clear", { method: "POST" });
    await loadTemplates();
    toast("已清除该风格偏好");
  });

  // ---------------- 通配符预览（v4.0） ----------------
  $("#btnWildcardPreview") && $("#btnWildcardPreview").addEventListener("click", async () => {
    const text = $("#imgPrompt").value.trim();
    if (!text) return toast("先写提示词", false);
    const mode = ($("#imgWildcardMode") && $("#imgWildcardMode").value) || "random";
    const seedRaw = $("#imgWildcardSeed") ? $("#imgWildcardSeed").value : "";
    try {
      const r = await api("/api/v2/wildcards/preview", { method: "POST", body: { text, mode, seed: seedRaw === "" ? null : Number(seedRaw) } });
      const pre = $("#wildcardPreview");
      pre.style.display = "block";
      pre.textContent = r.results.map((x, i) => "#" + (i + 1) + " " + x).join("\n") + "\n\n" + r.note + (r.unresolved && r.unresolved.length ? "\n未解析标记（原样保留）：" + r.unresolved.join(" ") : "");
      toast("已展开 " + r.count + " 条（mode=" + r.mode + "，seed=" + r.seed + "）");
    } catch (e) { toast(e.message, false); }
  });

  // ---------------- 生图任务 ----------------
  $("#btnGenerateImage").addEventListener("click", async () => {
    const mode = $("#imgMode").value;
    const prompt = $("#imgPrompt").value.trim();
    if (!prompt) return toast("请写提示词", false);
    const payload = {
      template_id: state.styleId,
      mode: mode,
      prompt: prompt,
      aspect: $("#imgAspect").value,
      seed: $("#imgSeed").value === "" ? null : Number($("#imgSeed").value),
      width: $("#imgWidth").value ? Number($("#imgWidth").value) : null,
      height: $("#imgHeight").value ? Number($("#imgHeight").value) : null,
      steps: $("#imgSteps").value ? Number($("#imgSteps").value) : null,
      cfg: $("#imgCfg").value ? Number($("#imgCfg").value) : null,
      sampler: $("#imgSampler").value || null,
      scheduler: $("#imgScheduler").value || null,
      lora: $("#imgLora").value.trim() || null,
      denoise: $("#imgDenoise").value ? Number($("#imgDenoise").value) : null,
      auto_upscale: $("#imgUpscale").checked,
      ab_test: $("#imgAB").checked,
      engine_override: ($("#imgEngine") && $("#imgEngine").value) || "",
    };
    if (state.loraStack.length) payload.loras = state.loraStack.map((x) => ({ name: x.name, strength: Number(x.strength) }));
    else if ($("#imgLora").value.trim()) payload.lora = $("#imgLora").value.trim();
    const iwcMode = ($("#imgWildcardMode") && $("#imgWildcardMode").value) || "off";
    if (iwcMode !== "off") {
      const sRaw = $("#imgWildcardSeed") ? $("#imgWildcardSeed").value : "";
      payload.wildcards = { mode: iwcMode, seed: sRaw === "" ? null : Number(sRaw) };
    }
    if (mode !== "txt2img") {
      if (!maskState.img) return toast("请先上传底图", false);
      payload.image_b64 = maskState.img.src;
      if (mode === "inpaint") {
        payload.mask_b64 = exportMaskDataUrl();
        if (!maskState.strokes.length) return toast("请在图上涂抹要重绘的区域", false);
      }
    }
    try {
      const job = await api("/api/image/generate", { method: "POST", body: payload });
      state.imgJobId = job.id;
      $("#imgJobCard").style.display = "block";
      $("#btnCancelImage").disabled = false;
      $("#btnGenerateImage").disabled = true;
      pollImageJob();
    } catch (e) { toast(e.message, false); }
  });

  $("#btnCancelImage").addEventListener("click", async () => {
    if (state.imgJobId) await api("/api/jobs/" + state.imgJobId + "/cancel", { method: "POST" });
  });

  async function pollImageJob() {
    if (!state.imgJobId) return;
    try {
      const job = await api("/api/jobs/" + state.imgJobId);
      $("#imgJobBar").style.width = Math.max(0, Math.min(100, job.progress)) + "%";
      $("#imgJobStage").textContent = job.stage + (job.status === "failed" ? " ❌" : job.status === "done" ? " ✅" : "");
      $("#imgJobMsg").textContent = job.message || "";
      $("#imgJobChanges").innerHTML = (job.changes || []).map((c) => "<li>" + esc(c) + "</li>").join("");
      if (job.status === "done" || job.status === "failed" || job.status === "cancelled") {
        $("#btnCancelImage").disabled = true;
        $("#btnGenerateImage").disabled = false;
        renderImageResult(job);
        if (job.status === "done") { toast("出图完成"); loadTemplates(); }
        return;
      }
      setTimeout(pollImageJob, 1000);
    } catch (e) {
      $("#btnCancelImage").disabled = true;
      $("#btnGenerateImage").disabled = false;
    }
  }

  function mediaUrl(path) { return "/api/gallery/file?path=" + encodeURIComponent(path); }

  // 前后对比滑块（Before/After Split Slider，零外链纯 CSS/JS；拖动或键盘 ←→）
  function makeCompareSlider(aUrl, bUrl, labelA, labelB) {
    const wrap = document.createElement("div");
    wrap.className = "compare-slider";
    wrap.style.setProperty("--pos", "50%");
    wrap.innerHTML = '<div class="cs-stage">' +
      '<img class="cs-img cs-before" src="' + esc(aUrl) + '" alt="' + esc(labelA) + '" />' +
      '<img class="cs-img cs-after" src="' + esc(bUrl) + '" alt="' + esc(labelB) + '" />' +
      '<span class="cs-tag cs-tag-a">' + esc(labelA) + '</span><span class="cs-tag cs-tag-b">' + esc(labelB) + '</span>' +
      '<div class="cs-handle"></div>' +
      '<input class="cs-range" type="range" min="0" max="100" value="50" step="1" aria-label="前后对比分割线位置（拖动或左右键）" />' +
      '</div><div class="cs-caption"><span>' + esc(labelA) + '</span><span>← 拖动滑块 / 键盘 ←→ 对比 →</span><span>' + esc(labelB) + '</span></div>';
    const range = wrap.querySelector(".cs-range");
    range.addEventListener("input", () => { wrap.style.setProperty("--pos", range.value + "%"); });
    return wrap;
  }

  function renderImageResult(job) {
    const box = $("#imgJobResult");
    if (job.status !== "done" || !job.result) {
      if (job.error_zh) {
        box.innerHTML = '<div class="hint">❌ ' + esc(job.error_zh.title) + "：" + esc(job.error_zh.reason) + "<br>👉 " + esc(job.error_zh.suggestion) + "</div>";
      } else if (job.error) {
        box.innerHTML = '<div class="hint">❌ ' + esc(job.error) + "</div>";
      } else box.innerHTML = "";
      return;
    }
    const cands = job.result.candidates || [{ label: "A", params: job.params.params, items: job.result.items }];
    let html = "";
    cands.forEach((c, ci) => {
      (c.items || []).forEach((it) => {
        html += '<div class="result-card"><img src="' + mediaUrl(it.path) + '" alt="生成结果" />' +
          '<div class="body"><div class="meta">' + esc(it.filename) + "</div>" +
          '<div class="meta">' + (ci === 0 ? "A 组" : c.label + " 组") + " · 步数 " + esc(c.params && c.params.steps) + " · CFG " + esc(c.params && c.params.cfg) + " · " + esc((c.params && c.params.width) + "×" + (c.params && c.params.height)) + "</div>" +
          '<div class="row"><button class="btn small" data-reroll="' + esc(job.params.template) + '" data-prompt="' + esc(job.params.prompt || "") + '" data-mode="' + esc(job.params.mode) + '">再抽一张（换种子）</button>' +
          (ci > 0 || cands.length > 1 ? '<button class="btn small primary" data-ab="' + ci + '">选这组更好看</button>' : "") +
          "</div></div></div>";
      });
    });
    const st = job.result.stats || {};
    if (st.available) html += '<div class="hint">本机历史 ' + st.count + " 次 · 中位耗时 " + st.median_seconds + " 秒（" + esc(st.note) + "）</div>";
    const abA = cands[0] && cands[0].items && cands[0].items[0] && cands[0].items[0].path;
    const abB = cands[1] && cands[1].items && cands[1].items[0] && cands[1].items[0].path;
    if (cands.length > 1 && abA && abB) html += '<div class="hint">A/B 前后对比滑块（左边 A 组、右边 B 组）：</div><div id="abCompareBox" class="compare-wrap"></div>';
    box.innerHTML = html;
    if (cands.length > 1 && abA && abB) {
      const abBox = $("#abCompareBox", box);
      if (abBox) abBox.appendChild(makeCompareSlider(mediaUrl(abA), mediaUrl(abB), "A 组（原参数）", "B 组（对比参数）"));
    }
    $$("[data-reroll]", box).forEach((b) => b.addEventListener("click", () => reroll(b.dataset.reroll, b.dataset.prompt, "image", b.dataset.mode)));
    $$("[data-ab]", box).forEach((b) => b.addEventListener("click", async () => {
      const idx = Number(b.dataset.ab);
      const candsPayload = cands.map((c) => ({ params: c.params }));
      try {
        await api("/api/ab/choose", { method: "POST", body: { style_id: job.params.template, candidates: candsPayload, winner_index: idx } });
        toast("已记住这组参数，下次该风格默认使用");
        loadTemplates();
      } catch (e) { toast(e.message, false); }
    }));
  }

  // 再抽一张：同风格/同提示词，换随机种子（可选沿用上次参数）
  window.reroll = async function (styleId, prompt, kind, mode) {
    try {
      if (kind === "video") {
        const job = await api("/api/video/generate", { method: "POST", body: { prompt: prompt, mode: mode || "t2v", resolution: $("#vidResolution").value, frames: Number($("#vidFrames").value), steps: Number($("#vidSteps").value) } });
        state.vidJobId = job.id;
        $("#vidJobCard").style.display = "block";
        $("#btnCancelVideo").disabled = false;
        pollVideoJob();
        return;
      }
      const t = state.templates.find((x) => x.id === styleId);
      const wh = t && t.aspects ? t.aspects[t.effective_default ? t.effective_default.aspect : t.default_aspect] : null;
      const payload = { template_id: styleId || state.styleId, mode: mode || "txt2img", prompt: prompt, aspect: (t && t.effective_default && t.effective_default.aspect) || "1:1" };
      if (wh) { payload.width = wh[0]; payload.height = wh[1]; }
      const job = await api("/api/image/generate", { method: "POST", body: payload });
      state.imgJobId = job.id;
      $$("#tabs button").forEach((x) => x.classList.remove("active"));
      $$(".tab").forEach((x) => x.classList.remove("active"));
      const tabBtn = $('#tabs button[data-tab="image"]');
      if (tabBtn) tabBtn.classList.add("active");
      $("#tab-image").classList.add("active");
      $("#imgJobCard").style.display = "block";
      $("#btnCancelImage").disabled = false;
      toast("已再抽一张（换新种子）");
      pollImageJob();
    } catch (e) { toast(e.message, false); }
  };

  // ---------------- 生视频 ----------------
  $("#vidMode").addEventListener("change", () => { $("#vidUploadRow").style.display = $("#vidMode").value === "i2v" ? "flex" : "none"; });

  // v4.3.0：FastH3-Omni pruned 固定 8 步蒸馏（真机 16 步实测无效）→ 成片页选中该模型时锁定步数 8
  const FASTH3_OMNI_MODEL_JS = "minimax_h3_fasth3_omni";
  function syncSbStepsLock() {
    const sel = $("#sbVideoModel");
    const inp = $("#sbSteps");
    const hint = $("#sbStepsHint");
    if (!sel || !inp) return;
    const locked = sel.value === FASTH3_OMNI_MODEL_JS;
    if (locked) {
      inp.value = 8;
      inp.disabled = true;
      if (hint) hint.textContent = "锁定 8 步（FastH3-Omni pruned 固定 8 步蒸馏：真机 16 步实测 denoising 仍 8/8、中间帧逐字节相同，步数无效）";
    } else {
      inp.disabled = false;
      if (hint) hint.textContent = "";
    }
  }
  if ($("#sbVideoModel")) {
    $("#sbVideoModel").addEventListener("change", syncSbStepsLock);
    syncSbStepsLock();
  }

  // v4.3.0：主「生视频」页若当前配置的视频模型是 FastH3-Omni pruned，同样锁定步数 8
  function syncVidStepsLock() {
    const inp = $("#vidSteps");
    const hint = $("#vidStepsHint");
    if (!inp) return;
    const model = ((state.config || {}).video || {}).model_type || "";
    const locked = /fasth3|omni/i.test(model);
    if (locked) {
      inp.value = 8;
      inp.disabled = true;
      if (hint) hint.textContent = "当前视频模型 " + model + " 是固定 8 步蒸馏（真机 16 步实测无效）→ 步数已锁定 8";
    } else {
      inp.disabled = false;
      if (hint) hint.textContent = "FastH3-Omni pruned 固定 8 步蒸馏（真机实测 16 步无效、写死 8）；其他 H3 模型默认 8 步可改";
    }
  }
  syncVidStepsLock();

  $("#btnGenerateVideo").addEventListener("click", async () => {
    const prompt = $("#vidPrompt").value.trim();
    if (!prompt) return toast("请写视频提示词", false);
    const payload = {
      mode: $("#vidMode").value, prompt: prompt, resolution: $("#vidResolution").value,
      frames: Number($("#vidFrames").value), steps: $("#vidSteps").disabled ? 8 : (Number($("#vidSteps").value) || 8),
      seed: $("#vidSeed").value === "" ? null : Number($("#vidSeed").value),
      profile: $("#vidProfile") ? $("#vidProfile").value : "4",
      smart_inputs_chunker: $("#vidChunker") ? $("#vidChunker").value : "auto",
      draft_preview: $("#vidDraft") ? $("#vidDraft").checked : false,
      refine_2x: $("#vidRefine") ? $("#vidRefine").checked : false,
      veda_sparse: $("#vidVeda") ? $("#vidVeda").checked : false,
    };
    const vae = $("#vidVae") ? $("#vidVae").value : "default";
    if (vae === "lightvae_int8") payload.lightvae_int8 = true;
    if (vae === "livevae_int8") payload.livevae_int8 = true;
    const vwcMode = ($("#vidWildcardMode") && $("#vidWildcardMode").value) || "off";
    if (vwcMode !== "off") payload.wildcards = { mode: vwcMode, seed: payload.seed };
    if (payload.mode === "i2v") {
      const f = $("#vidFile").files[0];
      if (!f) return toast("图生视频请先上传首帧图", false);
      payload.image_b64 = await fileToDataUrl(f);
    }
    const rf = $("#vidRefFile") && $("#vidRefFile").files[0];
    if (rf) payload.ref_images_b64 = [await fileToDataUrl(rf)];
    try {
      const job = await api("/api/video/generate", { method: "POST", body: payload });
      state.vidJobId = job.id;
      $("#vidJobCard").style.display = "block";
      $("#btnCancelVideo").disabled = false;
      $("#btnGenerateVideo").disabled = true;
      pollVideoJob();
    } catch (e) { toast(e.message, false); }
  });

  $("#btnCancelVideo").addEventListener("click", async () => {
    if (state.vidJobId) await api("/api/jobs/" + state.vidJobId + "/cancel", { method: "POST" });
  });

  async function pollVideoJob() {
    if (!state.vidJobId) return;
    try {
      const job = await api("/api/jobs/" + state.vidJobId);
      $("#vidJobBar").style.width = Math.max(0, Math.min(100, job.progress)) + "%";
      $("#vidJobStage").textContent = job.stage;
      $("#vidJobMsg").textContent = job.message || "";
      $("#vidJobChanges").innerHTML = (job.changes || []).map((c) => "<li>" + esc(c) + "</li>").join("");
      if (job.status === "done" || job.status === "failed" || job.status === "cancelled") {
        $("#btnCancelVideo").disabled = true;
        $("#btnGenerateVideo").disabled = false;
        const box = $("#vidJobResult");
        if (job.status === "done" && job.result) {
          box.innerHTML = (job.result.items || []).map((it) =>
            '<div class="result-card"><video src="' + mediaUrl(it.path) + '" controls></video><div class="body"><div class="meta">' + esc(it.filename) + '</div>' +
            '<button class="btn small" data-vreroll="' + esc((job.params && job.params.prompt) || "") + '">再抽一条</button></div></div>'
          ).join("");
          $$("[data-vreroll]", box).forEach((b) => b.addEventListener("click", () => reroll("", b.dataset.vreroll, "video", "t2v")));
          toast("视频生成完成");
        } else if (job.error_zh) {
          box.innerHTML = '<div class="hint">❌ ' + esc(job.error_zh.title) + "：" + esc(job.error_zh.reason) + "<br>👉 " + esc(job.error_zh.suggestion) + "</div>";
        } else {
          box.innerHTML = job.error ? '<div class="hint">❌ ' + esc(job.error) + "</div>" : "";
        }
        return;
      }
      setTimeout(pollVideoJob, 1500);
    } catch (e) {
      $("#btnCancelVideo").disabled = true;
      $("#btnGenerateVideo").disabled = false;
    }
  }

  // ---------------- 启动器操作 ----------------
  $$("[data-svc]").forEach((b) => b.addEventListener("click", async () => {
    try {
      const r = await api("/api/services/" + b.dataset.svc + "/" + b.dataset.act, { method: "POST" });
      toast(b.dataset.svc === "comfyui" ? (b.dataset.act === "start" ? "已请求启动 ComfyUI" : "已请求停止") : "已处理");
      pollStatus();
    } catch (e) { toast(e.message, false); }
  }));
  $("#btnComfyFree").addEventListener("click", async () => {
    try { const r = await api("/api/comfy/free", { method: "POST" }); toast(r.message || "已释放显存"); }
    catch (e) { toast(e.message, false); }
  });
  $("#logSelect").addEventListener("change", () => { state.logName = $("#logSelect").value; state.lastLogTs = 0; $("#logBox").innerHTML = ""; refreshLogs(); });
  $("#btnLogRefresh").addEventListener("click", refreshLogs);

  async function refreshLogs() {
    try {
      const r = await api("/api/logs/" + state.logName + "?since=" + state.lastLogTs);
      const box = $("#logBox");
      let added = false;
      (r.entries || []).forEach((e) => {
        state.lastLogTs = Math.max(state.lastLogTs, e.ts);
        added = true;
        const isErr = !!e.translation;
        let html = '<div class="log-line' + (isErr ? " err" : "") + '">[' + e.stream + "] " + esc(e.text) + "</div>";
        if (e.translation) {
          html += '<span class="log-trans">💡 ' + esc(e.translation.title) + "：" + esc(e.translation.reason) + " → " + esc(e.translation.suggestion) + "</span>";
        }
        box.insertAdjacentHTML("beforeend", html);
      });
      if (added) box.scrollTop = box.scrollHeight;
    } catch (e) { /* ignore */ }
  }
  setInterval(() => { if ($("#logAuto").checked && $("#tab-launcher").classList.contains("active")) refreshLogs(); }, 2500);

  // ---------------- 模型中心 ----------------
  async function loadCatalog() {
    try {
      const r = await api("/api/catalog");
      const rows = r.items.map((it) => {
        const rt = it.vram_8gb || {};
        return "<tr><td><b>" + esc(it.name) + "</b><br><span class='small-text'>" + esc(it.purpose) + "</span></td><td>" + esc(it.size) + "</td><td>" + esc(it.license) + "</td><td><span class='rating " + esc(rt.level || "caution") + "'>" + esc(rt.label || "") + "</span><br><span class='small-text'>" + esc(rt.reason || "") + "</span></td>" +
          "<td>" + (it.mirror_url ? "<button class='btn small' data-cat-dl='" + esc(it.key) + "'>下载</button>" : "<span class='small-text'>由 WanGP 自行下载</span>") +
          "<br><a class='small-text' href='" + esc(it.source) + "' target='_blank' rel='noopener'>来源</a></td></tr>";
      }).join("");
      $("#catalogTable").innerHTML = "<tr><th>模型 / 用途</th><th>大小</th><th>许可证</th><th>8GB 适配</th><th>操作</th></tr>" + rows;
      state.catalog = r.items;
      $$("[data-cat-dl]").forEach((b) => b.addEventListener("click", () => {
        const it = state.catalog.find((x) => x.key === b.dataset.catDl);
        if (it) startDownload({ url: it.mirror_url, filename: it.filename, model_type: it.target_folder, size_bytes: it.size_bytes, allow_risky: false }, it.name);
      }));
      const cfg = state.config || await api("/api/config");
      state.config = cfg;
      syncVidStepsLock();
      $("#hfEndpointShow").textContent = cfg.network.hf_mirror + (cfg.network.use_hf_mirror ? "（当前使用镜像）" : "（当前用官方源）");
    } catch (e) { toast(e.message, false); }
  }

  $("#btnModelSearch").addEventListener("click", searchModels);
  async function searchModels() {
    const source = $("#modelSource").value, q = $("#modelQuery").value.trim();
    if (!q) return toast("请输入关键词");
    $("#modelResults").innerHTML = '<div class="hint">搜索中…</div>';
    try {
      const r = await api("/api/models/search?source=" + source + "&q=" + encodeURIComponent(q));
      if (!r.items.length) { $("#modelResults").innerHTML = '<div class="hint">没搜到结果</div>'; return; }
      $("#modelResults").innerHTML = r.items.map((it, i) => {
        if (source === "hf") {
          return '<div class="result-card"><div class="body"><b>' + esc(it.name) + "</b><div class='meta'>" + esc(it.author) + " · ⬇" + esc(it.downloads) + "</div><div class='meta'>" + esc((it.tags || []).slice(0, 6).join(", ")) + "</div>" +
            '<div class="row"><button class="btn small" data-hf-files="' + esc(it.id) + '">查看文件/下载</button><a class="btn small ghost" href="' + esc(it.url) + '" target="_blank" rel="noopener">来源</a></div></div></div>';
        }
        const f = (it.files || [])[0] || {};
        const rt = it.rating || {};
        return '<div class="result-card"><div class="body"><b>' + esc(it.name) + "</b><div class='meta'>" + esc(it.type) + " · " + esc(it.base_model) + " · ⬇" + esc(it.downloads) + "</div>" +
          "<div class='meta'><span class='rating " + esc(rt.level || "caution") + "'>" + esc(rt.label || "") + "</span> " + esc(it.license) + "</div>" +
          '<div class="row"><button class="btn small" data-civ-dl="' + i + '">下载首个文件</button><a class="btn small ghost" href="' + esc(it.url) + '" target="_blank" rel="noopener">来源</a></div></div></div>';
      }).join("");
      state.modelResults = r.items;
      $$("[data-hf-files]").forEach((b) => b.addEventListener("click", () => showHfFiles(b.dataset.hfFiles)));
      $$("[data-civ-dl]").forEach((b) => b.addEventListener("click", () => {
        const it = state.modelResults[Number(b.dataset.civDl)];
        const f = (it.files || [])[0];
        if (!f || !f.download_url) return toast("这个模型没有可下载文件", false);
        startDownload({ url: f.download_url, filename: f.name, model_type: it.type === "LORA" ? "lora" : it.type === "Upscaler" ? "upscale" : "checkpoint", expected_sha256: f.sha256 || "", size_bytes: f.size_bytes || 0 }, it.name);
      }));
    } catch (e) {
      $("#modelResults").innerHTML = '<div class="hint">❌ ' + esc(e.message) + "</div>";
    }
  }

  async function showHfFiles(repo) {
    try {
      const r = await api("/api/models/hf-files?repo=" + encodeURIComponent(repo));
      $("#modelResults").innerHTML = '<div class="result-card" style="grid-column:1/-1"><div class="body"><b>' + esc(repo) + " 文件</b>" +
        r.files.filter((f) => /\.(safetensors|gguf|pth|pt|ckpt|bin)$/i.test(f.name)).map((f) => {
          const rt = f.rating || {};
          return '<div class="list-item"><span>' + esc(f.name) + " · " + (f.size_bytes / 1e9).toFixed(2) + "GB <span class='rating " + esc(rt.level) + "'>" + esc(rt.label) + "</span></span>" +
            '<button class="btn small" data-hff-dl="' + esc(f.name) + '">下载</button></div>';
        }).join("") + '<div class="row"><button class="btn small ghost" id="btnBackSearch">返回搜索结果</button></div></div></div>';
      $("#btnBackSearch").addEventListener("click", searchModels);
      $$("[data-hff-dl]").forEach((b) => b.addEventListener("click", () => {
        const f = r.files.find((x) => x.name === b.dataset.hffDl);
        const type = /lora/i.test(f.name) ? "lora" : /upscale|esrgan/i.test(f.name) ? "upscale" : /vae/i.test(f.name) ? "vae" : /text_encoder|clip|qwen/i.test(f.name) ? "clip" : /diffusion|unet/i.test(f.name) ? "unet" : "checkpoint";
        startDownload({ url: f.download_url, filename: f.name.split("/").pop(), model_type: type, expected_sha256: f.sha256 || "", size_bytes: f.size_bytes }, f.name);
      }));
    } catch (e) { toast(e.message, false); }
  }

  $("#btnDownload").addEventListener("click", () => {
    const url = $("#dlUrl").value.trim(), filename = $("#dlFilename").value.trim();
    if (!url || !filename) return toast("请填下载地址和文件名", false);
    startDownload({ url, filename, model_type: $("#dlType").value, expected_sha256: $("#dlSha").value.trim(), size_bytes: Number($("#dlSize").value) || 0 }, filename);
  });

  async function startDownload(payload, label) {
    try {
      const r = await api("/api/models/download", { method: "POST", body: Object.assign({ allow_risky: false }, payload) });
      if (r && r.id) { toast("已开始下载：" + label); loadDownloads(); }
    } catch (e) {
      if (e.status === 409 && e.data && e.data.requires_confirmation) {
        const ok = window.confirm(e.message + "\n\n确定要以「我了解风险，仍要下载」放行吗？");
        if (ok) {
          try {
            await api("/api/models/download", { method: "POST", body: Object.assign({ allow_risky: true }, payload) });
            toast("已二次确认，开始下载：" + label);
            loadDownloads();
          } catch (e2) { toast(e2.message, false); }
        }
      } else toast(e.message, false);
    }
  }

  async function loadDownloads() {
    try {
      const r = await api("/api/models/downloads");
      const box = $("#downloadsList");
      box.innerHTML = (r.items || []).map((d) =>
        "<li>" + esc(d.filename) + " · " + esc(d.status) + " · " + d.percent + "%（" + (d.downloaded / 1e6).toFixed(1) + "/" + (d.total / 1e6).toFixed(1) + "MB）" + (d.error ? " ❌ " + esc(d.error) : "") +
        (d.status === "downloading" ? ' <a href="#" data-dlcancel="' + d.id + '">取消</a>' : "") + "</li>"
      ).join("") || "<li>暂无下载任务</li>";
      $$("[data-dlcancel]", box).forEach((a) => a.addEventListener("click", async (ev) => {
        ev.preventDefault();
        await api("/api/models/downloads/" + a.dataset.dlcancel + "/cancel", { method: "POST" });
      }));
    } catch (e) { /* ignore */ }
  }
  setInterval(() => { if ($("#tab-models").classList.contains("active")) loadDownloads(); }, 2500);

  // ---------------- 拖图复刻 ----------------
  $("#replicateFile").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const dataUrl = await fileToDataUrl(f);
    try {
      const r = await api("/api/metadata/inspect", { method: "POST", body: { image_b64: dataUrl } });
      state.replicate = r;
      state.replicateDataUrl = dataUrl;
      $("#btnUseParams").disabled = !(r.prompt || r.model);
      $("#replicateInfo").innerHTML = "格式：" + esc(r.format) + " · 模型：" + esc(r.model || r.unet || "未知") + " · 步数：" + esc(r.steps == null ? "?" : r.steps) + " · CFG：" + esc(r.cfg == null ? "?" : r.cfg) + " · 种子：" + esc(r.seed == null ? "?" : r.seed) +
        "<br>缺失模型清单：" + (r.required_models || []).map((m) => esc(m.name) + "（" + esc(m.type) + "）").join("、") + (r.required_models && r.required_models.length ? " —— 请到「模型中心」搜索并经你确认后下载" : "（无）");
      const pre = $("#replicateJson");
      pre.style.display = "block";
      pre.textContent = JSON.stringify({ prompt: r.prompt, negative: r.negative, steps: r.steps, cfg: r.cfg, sampler: r.sampler, scheduler: r.scheduler, seed: r.seed, width: r.width, height: r.height, loras: r.loras, required_models: r.required_models }, null, 2);
    } catch (err) { toast(err.message, false); }
  });

  $("#btnUseParams").addEventListener("click", () => {
    const r = state.replicate;
    if (!r) return;
    $$("#tabs button").forEach((x) => x.classList.remove("active"));
    $$(".tab").forEach((x) => x.classList.remove("active"));
    const tb = $('#tabs button[data-tab="image"]');
    if (tb) tb.classList.add("active");
    $("#tab-image").classList.add("active");
    if (r.prompt) $("#imgPrompt").value = r.prompt;
    if (r.width) $("#imgWidth").value = r.width;
    if (r.height) $("#imgHeight").value = r.height;
    if (r.steps) $("#imgSteps").value = r.steps;
    if (r.cfg) $("#imgCfg").value = r.cfg;
    if (r.sampler) $("#imgSampler").value = r.sampler;
    if (r.scheduler) $("#imgScheduler").value = r.scheduler;
    if (r.seed != null) $("#imgSeed").value = r.seed;
    if (r.loras && r.loras.length) $("#imgLora").value = typeof r.loras[0] === "string" ? r.loras[0] : (r.loras[0].name || "");
    toast("参数已回填到生图页（模型需已安装）");
  });

  $("#btnReverse").addEventListener("click", async () => {
    if (!state.replicateDataUrl) return toast("请先选择图片", false);
    try {
      const body = {
        image_b64: state.replicateDataUrl,
        backend: $("#revBackend") ? $("#revBackend").value : "auto",
        threshold: $("#revThreshold") ? Number($("#revThreshold").value) || 0.35 : 0.35,
        include_character: $("#revChars") ? $("#revChars").checked : false,
      };
      const r = await api("/api/v2/reverse", { method: "POST", body });
      if (r.ok && r.prompt) {
        $("#imgPrompt").value = r.prompt;
        toast((r.note || "近似反推") + "：已填入提示词" + (r.backend ? "（" + r.backend + "）" : ""));
      } else if (r.degraded) {
        toast((r.message || "已降级") + (r.prompt ? "：已用图片元数据里的提示词" : ""), false);
        if (r.prompt) $("#imgPrompt").value = r.prompt;
        $("#replicateInfo").innerHTML = esc(r.message || "") + "<br>" + esc(r.reason || "") + (r.prompt ? "<br>已从元数据读取到提示词，已填入生图页。" : "<br>这张图没有可读取的元数据提示词。");
      } else {
        toast((r.message || r.reason || "反推失败"), false);
      }
    } catch (e) { toast(e.message, false); }
  });

  $("#btnPolish") && $("#btnPolish").addEventListener("click", async () => {
    const text = $("#imgPrompt").value.trim();
    if (!text) return toast("先在生图页写提示词，再来润色", false);
    try {
      const r = await api("/api/v2/reverse/polish", { method: "POST", body: { text, style: state.styleId } });
      $("#imgPrompt").value = r.prompt || text;
      toast(r.changed ? ("已润色：" + (r.changes || []).join("；")) : "提示词已经很干净，未改动");
    } catch (e) { toast(e.message, false); }
  });

  // ---------------- 创作工具 ----------------
  async function loadLibrary() {
    try {
      const r = await api("/api/library/prompts");
      $("#libList").innerHTML = (r.items || []).map((p) =>
        '<div class="list-item"><span>' + (p.favorite ? "⭐ " : "") + "<b>" + esc(p.title) + "</b> · " + esc(p.text.slice(0, 80)) + "</span>" +
        '<span><button class="btn small" data-lib-use="' + p.id + '">用</button> <button class="btn small ghost" data-lib-fav="' + p.id + '">收藏</button></span></div>'
      ).join("") || '<div class="hint">还没有手动保存的提示词（上方 32 张内置卡片已就绪，可直接搜、筛选、收藏、填入）</div>';
      state.libItems = r.items || [];
      $$("[data-lib-use]").forEach((b) => b.addEventListener("click", () => {
        const it = state.libItems.find((x) => x.id === b.dataset.libUse);
        if (it) { $("#imgPrompt").value = it.text; toast("已填入生图提示词"); }
      }));
      $$("[data-lib-fav]").forEach((b) => b.addEventListener("click", async () => { await api("/api/library/prompts/" + b.dataset.libFav + "/favorite", { method: "POST" }); loadLibrary(); }));
    } catch (e) { /* ignore */ }
  }
  $("#btnLibAdd").addEventListener("click", async () => {
    const text = $("#libText").value.trim();
    if (!text) return toast("请输入提示词", false);
    await api("/api/library/prompts", { method: "POST", body: { text, title: $("#libTitle").value.trim(), favorite: $("#libFav").checked, style: state.styleId } });
    $("#libText").value = ""; $("#libTitle").value = "";
    loadLibrary(); toast("已保存到提示词库");
  });

  async function loadCharacters() {
    try {
      const r = await api("/api/library/characters");
      $("#charList").innerHTML = (r.items || []).map((c) =>
        '<div class="list-item"><span><b>' + esc(c.name) + "</b> · " + esc(c.appearance) + " · " + esc(c.outfit) + "</span>" +
        '<button class="btn small" data-char-use="' + c.id + '">拼提示词</button></div>'
      ).join("") || '<div class="hint">还没有角色卡</div>';
      state.charItems = r.items || [];
      $$("[data-char-use]").forEach((b) => b.addEventListener("click", () => {
        const c = state.charItems.find((x) => x.id === b.dataset.charUse);
        if (c) { $("#imgPrompt").value = [c.prompt_en, c.appearance, c.outfit].filter(Boolean).join(", "); toast("角色提示词已填入"); }
      }));
    } catch (e) { /* ignore */ }
  }
  $("#btnCharAdd").addEventListener("click", async () => {
    const name = $("#charName").value.trim();
    if (!name) return toast("请输入角色名", false);
    await api("/api/library/characters", { method: "POST", body: { name, appearance: $("#charAppearance").value.trim(), outfit: $("#charOutfit").value.trim(), prompt_en: $("#charPrompt").value.trim() } });
    $("#charName").value = ""; $("#charAppearance").value = ""; $("#charOutfit").value = ""; $("#charPrompt").value = "";
    loadCharacters(); toast("已添加角色卡");
  });

  // ---------------- 画廊（v4.0：多维检索 + 分页 + 标签/星级/备注 + 前后对比滑块） ----------------
  function starsHtml(n) {
    let h = "";
    for (let i = 1; i <= 5; i++) h += '<span class="' + (i <= n ? "" : "off") + '">★</span>';
    return '<span class="stars" title="' + (n || 0) + ' 星">' + h + "</span>";
  }
  async function setGalleryMeta(itemId, patch) {
    try {
      await api("/api/gallery/" + encodeURIComponent(itemId) + "/meta", { method: "POST", body: patch });
      toast("已保存标注");
      loadGallery();
    } catch (e) { toast(e.message, false); }
  }
  async function loadGallery(page) {
    if (page != null) state.galleryPage = page;
    try {
      const qs = new URLSearchParams();
      qs.set("kind", $("#galKind").value);
      qs.set("favorite", $("#galFav").checked ? "true" : "false");
      qs.set("q", $("#galQuery").value.trim());
      if ($("#galTag") && $("#galTag").value) qs.set("tag", $("#galTag").value);
      qs.set("rating_min", ($("#galRatingMin") && $("#galRatingMin").value) || "0");
      if ($("#galModel") && $("#galModel").value.trim()) qs.set("model", $("#galModel").value.trim());
      if ($("#galTemplate") && $("#galTemplate").value.trim()) qs.set("template", $("#galTemplate").value.trim());
      if ($("#galDateFrom") && $("#galDateFrom").value) qs.set("date_from", $("#galDateFrom").value);
      if ($("#galDateTo") && $("#galDateTo").value) qs.set("date_to", $("#galDateTo").value);
      qs.set("sort", ($("#galSort") && $("#galSort").value) || "newest");
      qs.set("per_page", ($("#galPerPage") && $("#galPerPage").value) || "48");
      qs.set("page", String(state.galleryPage));
      const r = await api("/api/gallery?" + qs.toString());
      $("#galDir").textContent = "成品目录：" + r.output_dir;
      state.galleryPage = r.page;
      state.galleryPages = r.pages || 1;
      if ($("#galPageInfo")) $("#galPageInfo").textContent = "第 " + r.page + " / " + (r.pages || 1) + " 页 · 共 " + r.total + " 项";
      if ($("#galProjectBadge")) $("#galProjectBadge").textContent = r.project_id ? ("当前项目：" + (r.project_name || r.project_id) + "（标签/备注按项目隔离）") : "未选项目（使用全局标签/备注）";
      const tagSel = $("#galTag");
      if (tagSel) {
        const cur = tagSel.value;
        tagSel.innerHTML = '<option value="">全部标签</option>' + (r.all_tags || []).map((t) => '<option value="' + esc(t) + '">' + esc(t) + "</option>").join("");
        tagSel.value = cur && (r.all_tags || []).includes(cur) ? cur : "";
      }
      state.galleryItems = r.items || [];
      if (!r.items.length) {
        $("#galleryGrid").innerHTML = '<div class="hint">' + (r.total === 0 && !$("#galQuery").value ? "还没有成品，去「生图」页生成第一张吧。" : "没有符合筛选条件的成品。") + "</div>";
        state.compareSel = [];
        temperatureCompare();
        return;
      }
      $("#galleryGrid").innerHTML = r.items.map((it) => {
        const media = it.kind === "video" ? '<video src="' + mediaUrl(it.path) + '" controls preload="metadata"></video>' : '<img src="' + mediaUrl(it.path) + '" loading="lazy" />';
        const tags = (it.tags || []).map((t) => '<span class="tag-chip" data-gtag="' + esc(t) + '">' + esc(t) + "</span>").join(" ");
        return '<div class="result-card">' + media + '<div class="body">' +
          '<div class="meta">' + esc(it.style_id || "") + " · seed " + esc(it.seed) + " · " + esc(it.duration_s || "") + "s · " + esc(it.created_str || "") + "</div>" +
          '<div class="meta">' + esc((it.prompt || "").slice(0, 90)) + "</div>" +
          '<div class="meta">' + starsHtml(it.rating || 0) + " " + (tags || '<span class="small-text">无标签</span>') + '</div>' +
          (it.note ? '<div class="meta">📝 ' + esc(it.note) + "</div>" : "") +
          '<div class="gal-edit">' +
            '<input data-gnote="' + esc(it.id) + '" value="' + esc(it.note || "") + '" placeholder="备注…" style="flex:1;min-width:80px" />' +
            '<select data-grate="' + esc(it.id) + '" title="星级">' + [0, 1, 2, 3, 4, 5].map((n) => '<option value="' + n + '" ' + ((it.rating || 0) === n ? "selected" : "") + ">" + (n ? "★".repeat(n) : "未评分") + "</option>").join("") + "</select>" +
            '<input data-gtagadd="' + esc(it.id) + '" placeholder="+标签 回车" style="width:84px" />' +
          "</div>" +
          '<div class="row wrap"><label class="check"><input type="checkbox" data-cmp="' + esc(it.id) + '" /> 对比</label>' +
          '<button class="btn small ghost" data-gfav="' + esc(it.id) + '">' + (it.favorite ? "⭐ 已收藏" : "☆ 收藏") + "</button>" +
          (it.source_file ? '<button class="btn small ghost" data-gslider="' + esc(it.id) + '" title="原图 vs 放大/后处理图">↔ 对比原图</button>' : "") +
          '<button class="btn small" data-greroll="' + esc(it.id) + '">再抽一张</button></div></div></div>';
      }).join("");
      const box = $("#galleryGrid");
      const byId = (id) => state.galleryItems.find((x) => x.id === id);
      $$("[data-gfav]", box).forEach((b) => b.addEventListener("click", async () => { await api("/api/gallery/" + encodeURIComponent(b.dataset.gfav) + "/favorite", { method: "POST" }); loadGallery(); }));
      $$("[data-greroll]", box).forEach((b) => b.addEventListener("click", () => {
        const it = byId(b.dataset.greroll);
        if (it) reroll(it.style_id, it.prompt, it.kind, "txt2img");
      }));
      $$("[data-grate]", box).forEach((el) => el.addEventListener("change", () => setGalleryMeta(el.dataset.grate, { rating: Number(el.value) })));
      $$("[data-gnote]", box).forEach((el) => el.addEventListener("change", () => setGalleryMeta(el.dataset.gnote, { note: el.value })));
      $$("[data-gtagadd]", box).forEach((el) => el.addEventListener("keydown", (ev) => {
        if (ev.key !== "Enter") return;
        const t = el.value.trim();
        if (!t) return;
        const it = byId(el.dataset.gtagadd);
        if (it) setGalleryMeta(it.id, { tags: (it.tags || []).concat([t]) });
      }));
      $$("[data-gtag]", box).forEach((el) => el.addEventListener("click", () => {
        if ($("#galTag")) { $("#galTag").value = el.dataset.gtag; loadGallery(1); }
      }));
      $$("[data-gslider]", box).forEach((b) => b.addEventListener("click", () => {
        const it = byId(b.dataset.gslider);
        if (!it || !it.source_file) return;
        const cb = $("#compareBox");
        cb.style.display = "block";
        cb.innerHTML = '<h2>原图 ↔ 放大/后处理图</h2><div id="galSliderBox" class="compare-wrap"></div>';
        $("#galSliderBox").appendChild(makeCompareSlider(mediaUrl(it.source_file), mediaUrl(it.path), "原图", "结果图"));
      }));
      $$("[data-cmp]", box).forEach((cb) => cb.addEventListener("change", () => {
        state.compareSel = $$("[data-cmp]:checked").map((x) => x.dataset.cmp).slice(-2);
        temperatureCompare();
      }));
      state.compareSel = [];
      temperatureCompare();
    } catch (e) { toast(e.message, false); }
  }
  async function temperatureCompare() {
    const box = $("#compareBox");
    if (state.compareSel.length < 2) { box.style.display = "none"; box.innerHTML = ""; return; }
    try {
      const r = await api("/api/gallery/compare?a=" + encodeURIComponent(state.compareSel[0]) + "&b=" + encodeURIComponent(state.compareSel[1]));
      box.style.display = "block";
      box.innerHTML = "<h2>参数对比（A ↔ B）</h2><div id=\"galSliderBox\" class=\"compare-wrap\"></div>" + (r.diff.length ? "<ul class='changes'>" + r.diff.map((d) => "<li>" + esc(d.key) + "：A = " + esc(JSON.stringify(d.a)) + " ↔ B = " + esc(JSON.stringify(d.b)) + "</li>").join("") + "</ul>" : '<div class="hint">两张参数完全相同（可能只是种子不同）</div>');
      const sb = $("#galSliderBox");
      if (sb && r.a && r.b) {
        if (r.a.kind === "image" && r.b.kind === "image") sb.appendChild(makeCompareSlider(mediaUrl(r.a.path), mediaUrl(r.b.path), "A：" + r.a.filename, "B：" + r.b.filename));
        else sb.innerHTML = '<div class="hint">视频不支持图片滑块对比（下方是参数差异）。</div>';
      }
    } catch (e) { toast(e.message, false); }
  }
  $("#btnGalRefresh").addEventListener("click", () => loadGallery(1));
  ["galKind", "galFav", "galTag", "galRatingMin", "galSort", "galPerPage", "galDateFrom", "galDateTo"].forEach((id) => {
    const el = $("#" + id);
    if (el) el.addEventListener("change", () => loadGallery(1));
  });
  ["galQuery", "galModel", "galTemplate"].forEach((id) => {
    const el = $("#" + id);
    if (el) el.addEventListener("keydown", (e) => { if (e.key === "Enter") loadGallery(1); });
  });
  $("#btnGalPrev") && $("#btnGalPrev").addEventListener("click", () => loadGallery(Math.max(1, state.galleryPage - 1)));
  $("#btnGalNext") && $("#btnGalNext").addEventListener("click", () => loadGallery(Math.min(state.galleryPages, state.galleryPage + 1)));

  // ---------------- 夜间队列 ----------------
  function fillQueueStyles() {
    $("#qStyle").innerHTML = state.templates.map((t) => '<option value="' + t.id + '">' + esc(t.name) + "</option>").join("");
  }
  async function loadQueue() {
    try {
      const r = await api("/api/queue");
      $("#qShutdown").checked = !!r.shutdown_when_done;
      $("#queueList").innerHTML = (r.items || []).map((it) =>
        '<div class="list-item"><span><b>' + esc(it.kind) + "</b> · " + esc(it.status) + " · " + esc(((it.payload || {}).prompt || "").slice(0, 50)) + " " + (it.error ? "❌ " + esc(it.error) : "") + "</span><span>" + esc(it.note || "") + "</span></div>"
      ).join("") || '<div class="hint">队列为空</div>';
      if (r.last_report) {
        $("#queueReport").style.display = "block";
        $("#queueReport").textContent = r.last_report.text + (r.last_report.shutdown_triggered ? "\n（已触发关机）" : "");
      }
    } catch (e) { /* ignore */ }
  }
  $("#btnQueueAdd").addEventListener("click", async () => {
    const prompt = $("#qPrompt").value.trim();
    if (!prompt) return toast("请输入提示词", false);
    const kind = $("#qKind").value;
    const payload = kind === "video" ? { kind: "video", prompt: prompt, mode: "t2v" } : { kind: "image", template_id: $("#qStyle").value, prompt: prompt, mode: "txt2img" };
    await api("/api/queue/add", { method: "POST", body: payload });
    $("#qPrompt").value = "";
    loadQueue(); toast("已加入夜间队列");
  });
  $("#btnQueueStart").addEventListener("click", async () => {
    try { await api("/api/queue/start", { method: "POST" }); toast("队列开始运行"); } catch (e) { toast(e.message, false); }
  });
  $("#btnQueueStop").addEventListener("click", async () => { await api("/api/queue/stop", { method: "POST" }); toast("已请求停止（当前任务保留断点）"); });
  $("#qShutdown").addEventListener("change", async () => {
    await api("/api/config", { method: "POST", body: { patch: { night_queue: { shutdown_when_done: $("#qShutdown").checked } } } });
    toast($("#qShutdown").checked ? "已开启：跑完自动关机" : "已关闭自动关机");
  });
  setInterval(() => { if ($("#tab-queue").classList.contains("active")) loadQueue(); }, 3000);

  // ---------------- 环境医生 ----------------
  const ST_ICON = { ok: "✅", warn: "⚠️", fail: "❌" };
  $("#btnDoctorRun").addEventListener("click", runDoctor);
  async function runDoctor() {
    try {
      const r = await api("/api/doctor");
      state.doctor = r;
      $("#doctorChecks").innerHTML = r.checks.map((c) =>
        '<div class="check-item"><span class="st">' + (ST_ICON[c.status] || "•") + '</span><div><div class="nm">' + esc(c.name) + '</div><div class="dt">' + esc(c.detail) + "</div>" + (c.suggestion ? '<div class="sg">→ ' + esc(c.suggestion) + "</div>" : "") + "</div></div>"
      ).join("");
      $("#doctorFixes").innerHTML = r.fixes.map((f) =>
        '<div class="list-item"><label class="check"><input type="checkbox" data-fix="' + f.id + '" /> <span><b>' + esc(f.title) + "</b><br><span class='small-text'>" + esc(f.description) + "<br>改动：" + esc((f.changes || []).join("；")) + "</span></span></label></div>"
      ).join("") + '<div class="row"><button class="btn small primary" id="btnDoctorFix">应用所选（自动备份）</button><span class="hint">只增不删；应用前会先列出并备份</span></div>';
      $$("[data-fix]").forEach((cb) => { if (!cb.closest(".list-item").querySelector("input").disabled) cb.disabled = false; });
      const fixBtn = $("#btnDoctorFix");
      if (fixBtn) fixBtn.addEventListener("click", async () => {
        const ids = $$("[data-fix]:checked").map((x) => x.dataset.fix);
        if (!ids.length) return toast("先勾选要修复的项", false);
        if (!window.confirm("将执行以下修复，并先自动备份配置：\n" + ids.join("\n") + "\n\n确认应用吗？")) return;
        const res = await api("/api/doctor/fix", { method: "POST", body: { ids, apply: true } });
        toast("已应用并备份：" + (res.manifest && res.manifest.backup_id));
        runDoctor();
      });
      $("#doctorBackups").innerHTML = (r.backups || []).map((b) =>
        '<div class="list-item"><span><b>' + esc(b.backup_id) + "</b> · " + esc((b.changes || []).join("；").slice(0, 100)) + '</span><button class="btn small ghost" data-rollback="' + esc(b.backup_id) + '">回滚</button></div>'
      ).join("") || '<div class="hint">暂无备份</div>';
      $$("[data-rollback]").forEach((b) => b.addEventListener("click", async () => {
        if (!window.confirm("恢复备份 " + b.dataset.rollback + " 时的配置？")) return;
        await api("/api/doctor/rollback", { method: "POST", body: { backup_id: b.dataset.rollback } });
        toast("已回滚"); runDoctor();
      }));
    } catch (e) { toast(e.message, false); }
  }
  $$("[data-update]").forEach((b) => b.addEventListener("click", async () => {
    try {
      const r = await api("/api/doctor/update-plan?component=" + b.dataset.update);
      const pre = $("#updatePlan");
      pre.style.display = "block";
      pre.textContent = "回滚点（当前 git commit）：" + r.rollback_point + "\n\n" + r.steps.join("\n") + "\n\n" + r.note;
    } catch (e) { toast(e.message, false); }
  }));

  // ---------------- 设置 ----------------
  const SETTING_FIELDS = [
    { group: "paths", key: "output_dir", label: "成品输出目录" },
    { group: "paths", key: "models_root", label: "模型根目录（下载落点）" },
    { group: "paths", key: "comfy_models_dir", label: "ComfyUI models 目录（留空自动）" },
    { group: "paths", key: "loras_dir", label: "LoRA 目录（只读扫描）" },
    { group: "paths", key: "ffmpeg", label: "ffmpeg 可执行文件（留空自动找 PATH）" },
    { group: "paths", key: "ffprobe", label: "ffprobe 可执行文件（留空自动找 PATH）" },
    { group: "audio", key: "music_library", label: "本地 BGM 目录（现成音频混音）" },
    { group: "audio", sub: "qwen", key: "python", label: "Qwen3-TTS 的 python.exe（另建环境）" },
    { group: "audio", sub: "qwen", key: "model", label: "Qwen3-TTS 模型（HF id 或本地目录）" },
    { group: "audio", sub: "qwen", key: "speaker", label: "Qwen3-TTS 预置音色（Vivian/Serena/Uncle_Fu…）" },
    { group: "audio", sub: "kokoro", key: "python", label: "Kokoro 的 python.exe（CPU，零显存）" },
    { group: "audio", sub: "kokoro", key: "venv", label: "Kokoro 独立环境目录（留空自动探测，如 E:\\muse\\kokoro-venv）" },
    { group: "audio", sub: "kokoro", key: "model_dir", label: "Kokoro 模型目录（如 E:\\muse\\kokoro-model）" },
    { group: "audio", sub: "kokoro", key: "voice", label: "Kokoro 音色（zf_xiaoxiao 等）" },
    { group: "audio", key: "custom_tts_cmd", label: "外部命令 TTS（占位符 {text_file} {out} {voice} {lang}）" },
    { group: "audio", sub: "ace_step", key: "python", label: "ACE-Step 1.5 的 python.exe" },
    { group: "audio", sub: "ace_step", key: "root", label: "ACE-Step 1.5 仓库目录" },
    { group: "matting", key: "rembg_python", label: "rembg 的 python.exe（CPU 抠图）" },
    { group: "matting", key: "rembg_model", label: "rembg 模型（u2net / isnet-general-use，勿用 bria-rmbg）" },
    { group: "grid", key: "max_cells", label: "参数矩阵安全上限（格）", type: "number" },
    { group: "reverse", key: "wd14_dir", label: "WD14 权重目录（留空=数据目录/models/wd14_vit_v3）" },
    { group: "reverse", key: "florence_dir", label: "Florence-2 ONNX 目录（留空=数据目录/models/florence2）" },
    { group: "comfyui", key: "path", label: "ComfyUI 文件夹（含 main.py）" },
    { group: "comfyui", key: "python", label: "ComfyUI Python（留空自动探测）" },
    { group: "comfyui", key: "url", label: "ComfyUI URL" },
    { group: "comfyui", key: "port", label: "ComfyUI 端口" },
    { group: "wangp", key: "path", label: "WanGP 文件夹（含 wgp.py）" },
    { group: "wangp", key: "python", label: "WanGP Python（留空自动探测）" },
    { group: "comfyui", sub: "model_files", key: "sdxl_checkpoint", label: "SDXL checkpoint 文件名（旧版兼容，非默认推荐；留空即可）" },
    { group: "comfyui", sub: "model_files", key: "flux_klein_unet", label: "FLUX.2 klein unet 文件名" },
    { group: "comfyui", sub: "model_files", key: "flux_klein_clip", label: "FLUX.2 klein 文本编码器文件名" },
    { group: "comfyui", sub: "model_files", key: "upscale_model", label: "放大模型文件名" },
  ];
  const NETWORK_FIELDS = [
    { group: "network", key: "use_hf_mirror", label: "使用 hf-mirror.com 镜像（关闭=官方源）", type: "checkbox" },
    { group: "network", key: "hf_mirror", label: "HF 镜像地址" },
    { group: "network", key: "hf_official", label: "HF 官方地址" },
    { group: "network", key: "hf_token", label: "Hugging Face Token（镜像域名不会发送）", secret: true },
    { group: "network", key: "pypi_index", label: "pip 国内源" },
    { group: "network", key: "civitai_base", label: "Civitai 地址" },
    { group: "network", key: "civitai_proxy", label: "Civitai 代理（可选，如 http://127.0.0.1:7890）" },
    { group: "network", key: "civitai_api_key", label: "Civitai API Key（只存本机）", secret: true },
  ];
  const VIDEO_FIELDS = [
    { group: "video", key: "model_type", label: "WanGP 模型 model_type" },
    { group: "video", key: "resolution", label: "默认分辨率" },
    { group: "video", key: "frames", label: "默认帧数（124≈5 秒）", type: "number" },
    { group: "video", key: "steps", label: "默认步数", type: "number" },
  ];

  function fieldHtml(f, cfg) {
    let val = cfg;
    if (f.sub) val = (((cfg || {})[f.group] || {})[f.sub] || {})[f.key];
    else val = ((cfg || {})[f.group] || {})[f.key];
    if (f.type === "checkbox") return '<label class="check"><input type="checkbox" data-set="' + f.group + "." + f.key + '" ' + (val ? "checked" : "") + " /> " + esc(f.label) + "</label>";
    const v = val == null ? "" : val;
    return "<label>" + esc(f.label) + '<input data-set="' + f.group + "." + (f.sub ? f.sub + "." : "") + f.key + '" value="' + esc(v) + '" ' + (f.secret ? 'type="text" placeholder="已隐藏（留空不改）"' : 'type="' + (f.type || "text") + '"') + " /></label>";
  }

  function renderSettings() {
    const cfg = state.config;
    if (!cfg) return;
    $("#settingsPaths").innerHTML = SETTING_FIELDS.map((f) => fieldHtml(f, cfg)).join("");
    $("#settingsVideo").innerHTML = VIDEO_FIELDS.map((f) => fieldHtml(f, cfg)).join("");
    $("#settingsNetwork").innerHTML = NETWORK_FIELDS.map((f) => fieldHtml(f, cfg)).join("");
    $("#onlineTranslate").checked = !!(cfg.generation && cfg.generation.online_translate);
    $("#lanBox").innerHTML = "当前状态：" + (cfg.lan && cfg.lan.enabled ? "已开启" : "已关闭") + "（" + esc((cfg.lan && cfg.lan.port) || 8765) + " 端口）";
    api("/api/about").then((a) => { $("#aboutBox").innerHTML = esc(a.app) + " v" + esc(a.version) + "<br>许可：" + esc(a.license) + "<br>" + esc(a.wangp_disclosure) + "<br>" + esc(a.not_bundled); });
  }

  $("#btnSaveConfig").addEventListener("click", async () => {
    const patch = {};
    $$("[data-set]").forEach((el) => {
      const parts = el.dataset.set.split(".");
      let obj = patch;
      for (let i = 0; i < parts.length - 1; i++) { obj[parts[i]] = obj[parts[i]] || {}; obj = obj[parts[i]]; }
      let v = el.type === "checkbox" ? el.checked : el.value;
      if (el.type === "number") v = Number(v);
      // 空密钥不覆盖
      if ((parts[parts.length - 1] === "hf_token" || parts[parts.length - 1] === "civitai_api_key") && !v) return;
      obj[parts[parts.length - 1]] = v;
    });
    patch.generation = { online_translate: $("#onlineTranslate").checked };
    try {
      state.config = await api("/api/config", { method: "POST", body: { patch } });
      $("#saveHint").textContent = "已保存到本机 config.local.json";
      toast("设置已保存");
      renderSettings();
    } catch (e) { toast(e.message, false); }
  });

  $("#btnLanEnable").addEventListener("click", async () => {
    try {
      const r = await api("/api/lan/enable", { method: "POST", body: { password: $("#lanPassword").value.trim() || null } });
      let html = "<b>手机遥控已开启</b><br>地址：<code>" + esc(r.url) + "</code><br>一次性密码：<b>" + esc(r.password) + "</b><br>" + esc(r.password_note) + "<br>" + esc(r.note);
      if (r.qr_svg) html += '<div style="background:#fff;padding:8px;border-radius:8px;width:200px;margin-top:8px">' + r.qr_svg + "</div>";
      $("#lanBox").innerHTML = html;
      $("#lanPassword").value = "";
      pollStatus();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnLanDisable").addEventListener("click", async () => {
    await api("/api/lan/disable", { method: "POST" });
    $("#lanBox").textContent = "手机遥控已关闭";
    pollStatus();
  });

  // ================= v2.0：离线反推后端 =================
  async function loadReverseBackends() {
    try {
      const r = await api("/api/v2/reverse/backends");
      state.revStatus = r;
      const sel = $("#revBackend");
      const keep = sel.value;
      sel.innerHTML = '<option value="auto">自动（已装的优先）</option>' + r.backends.map((b) =>
        '<option value="' + esc(b.id) + '">' + esc(b.name) + (b.installed ? " ✅" : " · " + esc(b.status_label)) + "</option>"
      ).join("");
      sel.value = keep || "auto";
      $("#revStatus").innerHTML = r.any_installed
        ? ("已安装反推后端：" + r.installed.map(esc).join("、") + "（强制 CPU，不抢 8GB 显存；结果仅作为近似反推，非原始提示词）")
        : '<b style="color:var(--warn)">未安装本地反推模型，已降级到图片元数据读取 / 近似反推。</b> 不会自动下载权重：如需 WD14/Florence-2，请看下面清单，手动放到指定目录或到「模型中心」下载。';
      $("#revBackends").innerHTML = r.backends.map((b) => {
        const man = (b.download_manifest || []).map((f) =>
          "<div class='list-item'><span>" + esc(f.name) + " · " + esc(f.size_mb) + "MB" + (f.sha256 ? " · SHA256 " + esc(f.sha256.slice(0, 12)) + "…" : "") + "</span><span class='small-text'>" + esc(f.url) + "</span></div>"
        ).join("");
        return "<div class='card inner'><b>" + esc(b.name) + "</b> <span class='rating " + (b.installed ? "recommended" : "caution") + "'>" + esc(b.status_label) + "</span>" +
          "<div class='hint'>许可证：" + esc(b.license) + " · 体积：约 " + esc(b.total_size_mb) + "MB" + (b.source ? " · <a href='" + esc(b.source) + "' target='_blank' rel='noopener'>来源</a>" : "") + "<br>" + esc(b.note || "") + "<br>模型目录：<code>" + esc(b.model_dir) + "</code>" + (b.missing_files && b.missing_files.length ? "<br>缺文件：" + esc(b.missing_files.join("、")) : "") + "</div>" +
          (man ? "<div class='list-box'>" + man + "</div>" : "") +
          (b.download_manifest && b.download_manifest.length ? "<div class='hint'>" + esc(b.download_note) + "</div>" : "") + "</div>";
      }).join("");
    } catch (e) { $("#revStatus").textContent = "读取反推后端失败：" + e.message; }
  }
  $("#btnRevRefresh") && $("#btnRevRefresh").addEventListener("click", loadReverseBackends);

  // ================= v2.0：LoRA 视觉卡片库 =================
  const ARCH_CLASS = { sdxl: "caution", flux2_klein: "recommended", flux1: "caution", zimage: "caution", sd15: "caution", unknown: "caution" };
  async function scanLoras(force) {
    try {
      const r = force
        ? await api("/api/v2/loras/rescan", { method: "POST" })
        : await api("/api/v2/loras");
      state.loraItems = r.items || [];
      $("#loraDir").textContent = "LoRA 目录：" + r.loras_dir + (r.exists === false ? "（不存在）" : "（" + state.loraItems.length + " 个）");
      renderLoraGrid();
    } catch (e) { toast(e.message, false); }
  }
  $("#btnLoraScan").addEventListener("click", () => scanLoras(true));
  $("#loraQuery").addEventListener("input", renderLoraGrid);
  $("#loraArch").addEventListener("change", renderLoraGrid);
  $("#loraFav").addEventListener("change", renderLoraGrid);

  function renderLoraGrid() {
    const q = $("#loraQuery").value.trim().toLowerCase();
    const arch = $("#loraArch").value;
    const favOnly = $("#loraFav").checked;
    const items = state.loraItems.filter((c) => {
      if (arch && c.architecture !== arch) return false;
      if (favOnly && !c.favorite) return false;
      if (q && !(c.name + " " + (c.triggers || []).join(" ") + " " + (c.category || "") + " " + (c.notes || "") + " " + (c.civitai_description || "")).toLowerCase().includes(q)) return false;
      return true;
    });
    if (!items.length) { $("#loraGrid").innerHTML = '<div class="hint">没有匹配的 LoRA。' + (state.loraItems.length ? "" : "点「只读扫描 LoRA 目录」看看 E:\\models\\loras（或设置里的 paths.loras_dir）。") + '</div>'; return; }
    $("#loraGrid").innerHTML = items.map((c) => {
      const pv = c.preview_url ? '<img src="' + esc(c.preview_url) + '" loading="lazy" onerror="this.style.display=\'none\'" />' : '<div style="display:flex;align-items:center;justify-content:center;aspect-ratio:1/1;background:#0b0e1c;color:#9aa3c7">无缩略图</div>';
      const trig = (c.triggers || []).map((t) => '<button class="btn small ghost" data-trig="' + esc(t) + '">' + esc(t) + '</button>').join(" ") || '<span class="small-text">未发现触发词（可在 Civitai 页面核对）</span>';
      return '<div class="result-card" data-lid="' + esc(c.id) + '">' + pv + '<div class="body">' +
        '<div><b>' + esc(c.name) + '</b> <span class="rating ' + (ARCH_CLASS[c.architecture] || "caution") + '">' + esc(c.architecture_label) + '</span></div>' +
        '<div class="meta">' + esc(c.rel_path) + ' · ' + esc(c.size_mb) + 'MB' + (c.header_ok ? "" : " · ❌ " + esc(c.header_error)) + (c.architecture_warning ? " · ⚠ " + esc(c.architecture_warning) : "") + '</div>' +
        '<div class="meta">触发词来源：' + esc(c.trigger_source || "无") + '</div>' +
        '<div class="row wrap">' + trig + '</div>' +
        '<div class="row wrap"><label>推荐权重 <input type="range" min="0" max="1.5" step="0.05" value="' + esc(c.recommended_weight) + '" data-w=' + esc(c.id) + ' style="width:110px" /> <span class="small-text" data-wv="' + esc(c.id) + '">' + esc(c.recommended_weight) + '</span></label>' +
        '<label>分类 <input data-cat="' + esc(c.id) + '" value="' + esc(c.category || "") + '" placeholder="如 人物/画风" style="width:110px" /></label></div>' +
        '<div class="row wrap"><button class="btn small" data-fav="' + esc(c.id) + '">' + (c.favorite ? "⭐ 已收藏" : "☆ 收藏") + '</button>' +
        '<button class="btn small primary" data-stack="' + esc(c.id) + '">加入叠加</button>' +
        '<button class="btn small ghost" data-useimg="' + esc(c.id) + '">用触发词去生图</button></div>' +
        (c.civitai && c.civitai.url ? '<a class="small-text" href="' + esc(c.civitai.url) + '" target="_blank" rel="noopener">Civitai：' + esc(c.civitai.model_name || "") + ' ' + esc(c.civitai.version_name || "") + '</a>' : "") +
        '</div></div>';
    }).join("");
    const box = $("#loraGrid");
    $$("[data-trig]", box).forEach((b) => b.addEventListener("click", async () => { try { await navigator.clipboard.writeText(b.dataset.trig); toast("已复制触发词：" + b.dataset.trig); } catch (e) { toast(b.dataset.trig); } }));
    $$("[data-fav]", box).forEach((b) => b.addEventListener("click", async () => { await api("/api/v2/loras/" + b.dataset.fav + "/prefs", { method: "POST", body: { favorite: !b.textContent.includes("已收藏") } }); scanLoras(); }));
    $$("[data-w]", box).forEach((el) => {
      el.addEventListener("input", () => { const lab = $('[data-wv="' + el.dataset.w + '"]'); if (lab) lab.textContent = el.value; });
      el.addEventListener("change", async () => { await api("/api/v2/loras/" + el.dataset.w + "/prefs", { method: "POST", body: { weight: Number(el.value) } }); const it = state.loraItems.find((x) => x.id === el.dataset.w); if (it) it.recommended_weight = Number(el.value); toast("已记住推荐权重 " + el.value); });
    });
    $$("[data-cat]", box).forEach((el) => el.addEventListener("change", async () => { await api("/api/v2/loras/" + el.dataset.cat + "/prefs", { method: "POST", body: { category: el.value.trim() } }); const it = state.loraItems.find((x) => x.id === el.dataset.cat); if (it) it.category = el.value.trim(); toast("已保存分类"); }));
    $$("[data-stack]", box).forEach((b) => b.addEventListener("click", () => addToStack(b.dataset.stack)));
    $$("[data-useimg]", box).forEach((b) => b.addEventListener("click", () => {
      const c = state.loraItems.find((x) => x.id === b.dataset.useimg);
      if (!c) return;
      $("#imgPrompt").value = ((c.triggers || []).join(", ") + (c.triggers && c.triggers.length ? ", " : "") + $("#imgPrompt").value).trim();
      toast("已把触发词拼到生图提示词开头");
    }));
  }
  function addToStack(lid) {
    const c = state.loraItems.find((x) => x.id === lid);
    if (!c) return;
    if (state.loraStack.some((x) => x.name === c.filename || x.name === c.rel_path)) return toast("这张 LoRA 已在叠加里", false);
    state.loraStack.push({ name: c.rel_path, strength: Number(c.recommended_weight || 0.8), label: c.name, arch: c.architecture, archLabel: c.architecture_label });
    renderLoraStack();
    toast("已加入叠加：" + c.name + "（强度 " + (c.recommended_weight || 0.8) + "）");
  }
  function renderLoraStack() {
    const box = $("#loraStackList");
    if (!box) return;
    if (!state.loraStack.length) {
      box.innerHTML = "还没有选择 LoRA。在下方卡片点「加入叠加」。";
    } else {
      box.innerHTML = state.loraStack.map((x, i) =>
        '<div class="list-item"><span><b>' + esc(x.label) + '</b> <span class="small-text">' + esc(x.name) + ' · ' + esc(x.archLabel || "") + '</span></span>' +
        '<span><label class="check">强度 <input type="number" step="0.05" min="0" max="2" maxlength="4" value="' + esc(x.strength) + '" data-stw="' + i + '" style="width:70px" /></label> <button class="btn small ghost" data-stdel="' + i + '">移除</button></span></div>'
      ).join("");
      $$("[data-stw]", box).forEach((el) => el.addEventListener("change", () => { state.loraStack[Number(el.dataset.stw)].strength = Number(el.value) || 0.8; renderImgLoraHint(); }));
      $$("[data-stdel]", box).forEach((b) => b.addEventListener("click", () => { state.loraStack.splice(Number(b.dataset.stdel), 1); renderLoraStack(); }));
    }
    renderImgLoraHint();
  }
  function renderImgLoraHint() {
    const hint = $("#imgLoraStack");
    if (!hint) return;
    if (!state.loraStack.length) { hint.textContent = "Multi-LoRA 叠加：未选择（到「🧩 LoRA 库」点「加入叠加」可多选，架构不匹配会标红拦住）"; return; }
    hint.innerHTML = "已选 LoRA 叠加：" + state.loraStack.map((x) => esc(x.label) + "(" + esc(x.strength) + ")").join(" + ") + "（生图时会自动按底模架构校验并拦不匹配项）";
  }
  $("#btnLoraStackClear") && $("#btnLoraStackClear").addEventListener("click", () => { state.loraStack = []; renderLoraStack(); });
  $("#btnLoraValidate") && $("#btnLoraValidate").addEventListener("click", async () => {
    if (!state.loraStack.length) return toast("先加入至少一张 LoRA", false);
    try {
      const r = await api("/api/v2/loras/validate-stack", { method: "POST", body: { loras: state.loraStack.map((x) => ({ name: x.name, strength: Number(x.strength) })), template_id: state.styleId } });
      let html = r.ok ? '<b style="color:var(--ok)">校验通过</b>' : '<b style="color:var(--err)">不兼容，会被拦住</b>';
      (r.errors || []).forEach((e) => { html += '<div style="color:var(--err)">❌ ' + esc(e) + '</div>'; });
      (r.warnings || []).forEach((w) => { html += '<div style="color:var(--warn)">⚠ ' + esc(w) + '</div>'; });
      (r.items || []).forEach((it) => { html += '<div>' + (it.ok ? "✅" : "❌") + ' ' + esc(it.name) + " · " + esc(it.architecture_label) + " · " + esc(it.reason) + '</div>'; });
      html += '<div class="small-text">总强度 ' + esc(r.total_strength) + '（社区建议 1.0–1.5 内）</div>';
      $("#loraStackResult").innerHTML = html;
    } catch (e) { toast(e.message, false); }
  });

  // ================= v2.0：成片（Storyboard） =================
  function fillSbStyles() {
    const sel = $("#sbStyle");
    if (!sel || !state.templates.length) return;
    sel.innerHTML = state.templates.map((t) => '<option value="' + esc(t.id) + '">' + esc(t.name) + '</option>').join("");
  }
  async function loadSbList() {
    try {
      const r = await api("/api/v2/storyboard/projects");
      const sel = $("#sbProjects");
      sel.innerHTML = '<option value="">— 选工程 —</option>' + (r.items || []).map((p) => '<option value="' + esc(p.id) + '">' + esc(p.title) + " · " + esc(p.done_count) + "/" + esc(p.scene_count) + " · " + esc(p.status) + "</option>").join("");
    } catch (e) { /* ignore */ }
  }
  async function loadSbChars() {
    try {
      const r = await api("/api/library/characters");
      const sel = $("#sbChar");
      sel.innerHTML = '<option value="">不绑定角色</option>' + (r.items || []).map((c) => '<option value="' + esc(c.id) + '">' + esc(c.name) + '</option>').join("");
      state.sbChars = r.items || [];
    } catch (e) { /* ignore */ }
  }
  $("#sbProjects").addEventListener("change", async () => {
    const pid = $("#sbProjects").value;
    if (!pid) return;
    try {
      const p = await api("/api/v2/storyboard/projects/" + pid);
      state.sbProjectId = p.id;
      state.sbScenes = p.scenes || [];
      state.sbDraft = false;
      $("#sbTitle").value = p.title || "";
      $("#sbScript").value = p.script || "";
      $("#sbStyle").value = p.style_id || "cinematic";
      $("#sbAspect").value = p.aspect || "16:9";
      $("#sbVideoModel").value = (p.video && p.video.model_type) || "minimax_h3_fl2va_pruned";
      $("#sbResolution").value = (p.video && p.video.resolution) || "832x480";
      $("#sbSteps").value = (p.video && p.video.steps) || 8;
      syncSbStepsLock();
      $("#sbDraft").checked = !!(p.video && p.video.draft_preview);
      if ($("#sbWildcardMode")) $("#sbWildcardMode").value = p.wildcard_mode || "off";
      const oc = p.output || {};
      $("#sbTransition").value = oc.transition || "fade";
      $("#sbTransDur").value = oc.transition_duration == null ? 0.5 : oc.transition_duration;
      $("#sbBgm").value = oc.bgm_path || "";
      $("#sbBgmVol").value = oc.bgm_volume == null ? 0.25 : oc.bgm_volume;
      $("#sbBurnSub").checked = oc.burn_subtitles !== false;
      $("#linkSbExport").href = "/api/v2/storyboard/projects/" + p.id + "/export";
      renderSbScenes();
      renderSbAssemble(p);
      if (p.status === "running") pollSb();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnSbReload") && $("#btnSbReload").addEventListener("click", loadSbList);
  $("#btnSbSplit").addEventListener("click", async () => {
    const script = $("#sbScript").value.trim();
    if (!script) return toast("请先写一句创意或脚本", false);
    try {
      const r = await api("/api/v2/storyboard/split", { method: "POST", body: { script, max_shots: Number($("#sbMaxShots").value) || 6 } });
      state.sbScenes = r.scenes || [];
      state.sbDraft = true;
      renderSbScenes();
      toast("已拆出 " + state.sbScenes.length + " 个镜头，可逐个修改后点「保存为新工程」或直接开始");
    } catch (e) { toast(e.message, false); }
  });
  function sbCollectProject() {
    const cid = $("#sbChar").value;
    const ch = (state.sbChars || []).find((c) => c.id === cid) || {};
    return {
      title: $("#sbTitle").value.trim() || "未命名短片",
      script: $("#sbScript").value.trim(),
      style_id: $("#sbStyle").value || "cinematic",
      aspect: $("#sbAspect").value || "16:9",
      max_shots: Number($("#sbMaxShots").value) || 6,
      character: { name: ch.name || "", prompt_en: $("#sbCharPrompt").value.trim() || ch.prompt_en || "", appearance: ch.appearance || "" },
      loras: state.loraStack.map((x) => ({ name: x.name, strength: Number(x.strength) })),
      wildcard_mode: ($("#sbWildcardMode") && $("#sbWildcardMode").value) || "off",
      video: {
        model_type: $("#sbVideoModel").value,
        resolution: $("#sbResolution").value,
        steps: $("#sbVideoModel").value === FASTH3_OMNI_MODEL_JS ? 8 : (Number($("#sbSteps").value) || 8),
        draft_preview: $("#sbDraft").checked,
        profile: "4",
        smart_inputs_chunker: "auto",
      },
      output: {
        transition: $("#sbTransition").value,
        transition_duration: Number($("#sbTransDur").value) || 0.5,
        bgm_path: $("#sbBgm").value.trim(),
        bgm_volume: Number($("#sbBgmVol").value) || 0.25,
        burn_subtitles: $("#sbBurnSub").checked,
      },
    };
  }
  async function sbEnsureProject() {
    if (!state.sbScenes.length) throw new Error("还没有分镜：先点「拆分为分镜」或打开已有工程");
    const data = sbCollectProject();
    if (!data.script) data.script = state.sbScenes.map((s) => s.zh || s.prompt || "").join("\n");
    let p;
    if (state.sbProjectId && !state.sbDraft) {
      p = await api("/api/v2/storyboard/projects/" + state.sbProjectId, { method: "PUT", body: data });
    } else {
      p = await api("/api/v2/storyboard/projects", { method: "POST", body: data });
      // 拆镜结果可能已被用户编辑：把本地镜头覆盖回服务端工程（保留 id/seed）
      for (const s of state.sbScenes) {
        const sid = s.id;
        try { await api("/api/v2/storyboard/projects/" + p.id + "/scenes/" + sid, { method: "PUT", body: { prompt: s.prompt, subtitle: s.subtitle, shot_type: s.shot_type, camera: s.camera, frames: s.frames } }); } catch (e) { /* 新 id 不同就跳过 */ }
      }
      p = await api("/api/v2/storyboard/projects/" + p.id);
      state.sbProjectId = p.id;
      state.sbScenes = p.scenes || state.sbScenes;
      state.sbDraft = false;
      $("#linkSbExport").href = "/api/v2/storyboard/projects/" + p.id + "/export";
      loadSbList();
    }
    return p;
  }
  $("#btnSbSave").addEventListener("click", async () => {
    try {
      // 注意：不能把 sbDraft 强设为 true（那会让已有工程每次保存都新建重复工程）
      const p = await sbEnsureProject();
      toast("已保存工程：" + p.id + "（" + (p.scenes || []).length + " 镜）");
      renderSbScenes();
    } catch (e) { toast(e.message, false); }
  });
  function sbStatusLabel(st) { return { pending: "待生成", image_running: "出图中", image_done: "图已出·待出视频", video_running: "出视频中", done: "✅ 完成", failed: "❌ 失败" }[st] || st; }
  function sbMediaUrl(path) { return "/api/v2/storyboard/file?path=" + encodeURIComponent(path); }
  function renderSbScenes() {
    const box = $("#sbScenes");
    if (!state.sbScenes.length) { $("#sbEditor").style.display = "none"; return; }
    $("#sbEditor").style.display = "block";
    box.innerHTML = state.sbScenes.map((s, i) => {
      const media = s.video_path
        ? '<video src="' + sbMediaUrl(s.video_path) + '" controls preload="metadata" style="max-width:220px;border-radius:8px"></video>'
        : (s.image_path ? '<img src="' + sbMediaUrl(s.image_path) + '" style="max-width:220px;border-radius:8px" />' : '<div class="small-text" style="padding:16px;border:1px dashed var(--line);border-radius:8px">尚未生成</div>');
      return '<div class="card inner" data-sid="' + esc(s.id) + '" style="display:grid;grid-template-columns:240px 1fr;gap:12px">' +
        '<div>' + media + '<div class="small-text">' + esc(sbStatusLabel(s.status)) + (s.error ? ' · ❌ ' + esc(s.error) : '') + '</div></div>' +
        '<div>' +
        '<div class="row wrap"><b>镜头 ' + (i + 1) + '</b>' +
        '<label>景别 <select data-sf="shot_type">' + ["远景", "全景", "中景", "近景", "特写"].map((x) => '<option ' + (s.shot_type === x ? "selected" : "") + '>' + x + '</option>').join("") + '</select></label>' +
        '<label>运镜 <input data-sf="camera" value="' + esc(s.camera || "") + '" style="width:120px" /></label>' +
        '<label>时长档 <select data-sf="frames"><option value="81" ' + (Number(s.frames) === 81 ? "selected" : "") + '>≈3.4s</option><option value="124" ' + (Number(s.frames) === 124 ? "selected" : "") + '>≈5s</option><option value="241" ' + (Number(s.frames) === 241 ? "selected" : "") + '>≈10s</option></select></label>' +
        '<span class="small-text">seed ' + esc(s.image_seed) + ' / ' + esc(s.video_seed) + (s.rerolls ? " · 重抽 " + s.rerolls + " 次" : "") + '</span></div>' +
        '<label>镜头提示词（中文或英文） <textarea data-sf="prompt" rows="2">' + esc(s.prompt || s.zh || "") + '</textarea></label>' +
        '<label>字幕 / 台词（可留空） <input data-sf="subtitle" value="' + esc(s.subtitle || "") + '" /></label>' +
        '<div class="row wrap"><button class="btn small ghost" data-sbup="' + i + '" ' + (i === 0 ? "disabled" : "") + '>↑ 上移</button>' +
        '<button class="btn small ghost" data-sbdn="' + i + '" ' + (i === state.sbScenes.length - 1 ? "disabled" : "") + '>↓ 下移</button>' +
        '<button class="btn small" data-sbapply="' + esc(s.id) + '">保存这镜修改</button>' +
        '<button class="btn small primary" data-sbreroll="' + esc(s.id) + '">🎲 重抽这镜</button></div>' +
        '</div></div>';
    }).join("");
    $$("[data-sf]", box).forEach((el) => el.addEventListener("change", () => {
      const card = el.closest("[data-sid]");
      const s = state.sbScenes.find((x) => x.id === card.dataset.sid);
      if (!s) return;
      const f = el.dataset.sf;
      if (f === "frames") { s.frames = Number(el.value); s.duration_s = Math.round(s.frames / 24 * 10) / 10; } else { s[f] = el.value; }
    }));
    $$("[data-sbup]", box).forEach((b) => b.addEventListener("click", () => sbMove(Number(b.dataset.sbup), -1)));
    $$("[data-sbdn]", box).forEach((b) => b.addEventListener("click", () => sbMove(Number(b.dataset.sbdn), 1)));
    $$("[data-sbapply]", box).forEach((b) => b.addEventListener("click", () => sbApplyScene(b.dataset.sbapply)));
    $$("[data-sbreroll]", box).forEach((b) => b.addEventListener("click", async () => {
      try {
        await sbEnsureProject();
        await api("/api/v2/storyboard/projects/" + state.sbProjectId + "/reroll", { method: "POST", body: { scene_id: b.dataset.sbreroll } });
        toast("已开始重抽这镜（换新种子）");
        pollSb();
      } catch (e) { toast(e.message, false); }
    }));
  }
  async function sbApplyScene(sid) {
    try {
      if (!state.sbProjectId) return toast("先保存工程", false);
      const s = state.sbScenes.find((x) => x.id === sid);
      if (!s) return;
      await api("/api/v2/storyboard/projects/" + state.sbProjectId + "/scenes/" + sid, { method: "PUT", body: { prompt: s.prompt, subtitle: s.subtitle, shot_type: s.shot_type, camera: s.camera, frames: s.frames } });
      toast("已保存镜头 " + (s.index + 1) + " 的修改");
    } catch (e) { toast(e.message, false); }
  }
  async function sbMove(i, dir) {
    const j = i + dir;
    if (j < 0 || j >= state.sbScenes.length) return;
    const arr = state.sbScenes.slice();
    const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    state.sbScenes = arr;
    renderSbScenes();
    if (state.sbProjectId) {
      try {
        const p = await api("/api/v2/storyboard/projects/" + state.sbProjectId + "/reorder", { method: "POST", body: { order: state.sbScenes.map((x) => x.id) } });
        state.sbScenes = p.scenes || state.sbScenes;
        renderSbScenes();
        toast("已调整镜头顺序");
      } catch (e) { toast(e.message, false); }
    }
  }
  $("#btnSbRun").addEventListener("click", async () => {
    try {
      const p = await sbEnsureProject();
      await api("/api/v2/storyboard/projects/" + p.id + "/run", { method: "POST", body: {} });
      toast("已开始逐镜生成：ComfyUI 出首帧 → WanGP 图生视频（断点续跑）");
      pollSb();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnSbStop").addEventListener("click", async () => {
    if (!state.sbProjectId) return;
    try { await api("/api/v2/storyboard/projects/" + state.sbProjectId + "/stop", { method: "POST" }); toast("已请求停止（保留断点）"); } catch (e) { toast(e.message, false); }
  });
  function clearSbPoll() { if (state.sbPoll) { clearTimeout(state.sbPoll); state.sbPoll = null; } }
  async function pollSb() {
    clearSbPoll();
    if (!state.sbProjectId) return;
    try {
      const p = await api("/api/v2/storyboard/projects/" + state.sbProjectId);
      state.sbScenes = p.scenes || [];
      renderSbScenes();
      renderSbAssemble(p);
      if (p.status === "running") state.sbPoll = setTimeout(pollSb, 2000);
      else if (p.status === "done") toast("全部分镜已完成，可以点「合成成片」");
    } catch (e) { /* ignore */ }
  }
  $("#btnSbAssemble").addEventListener("click", async () => {
    if (!state.sbProjectId) return toast("先保存/打开一个工程", false);
    try {
      toast("正在合成（ffmpeg）…");
      const r = await api("/api/v2/storyboard/projects/" + state.sbProjectId + "/assemble", { method: "POST" });
      const p = await api("/api/v2/storyboard/projects/" + state.sbProjectId);
      renderSbAssemble(p);
      if (r.ok) toast("成片合成完成"); else if (r.degraded) toast("系统没有 ffmpeg：已降级输出命令+播放列表+字幕", false); else toast("合成失败：" + ((r.assemble || {}).error || ""), false);
    } catch (e) { toast(e.message, false); }
  });
  function renderSbAssemble(p) {
    const a = (p && p.assemble) || {};
    if (a.status === "none" || !a.status) { $("#sbResult").style.display = "none"; return; }
    $("#sbResult").style.display = "block";
    let html = "";
    if (a.status === "done" && a.output_path) {
      html += '<video src="' + sbMediaUrl(a.output_path) + '" controls style="max-width:640px;border-radius:10px;background:#000"></video>';
      html += '<div class="row wrap"><a class="btn small" href="' + sbMediaUrl(a.output_path) + '" download>下载 .mp4</a><a class="btn small ghost" href="' + sbMediaUrl(a.srt_path) + '" target="_blank">查看 .srt 字幕</a>' + (a.playlist_path ? '<a class="btn small ghost" href="' + sbMediaUrl(a.playlist_path) + '" target="_blank">打开播放列表 .m3u</a>' : "") + '</div>';
    } else {
      html += '<div class="hint">' + esc(a.note || a.error || "") + '</div>';
      if (a.srt_path) html += '<a class="btn small ghost" href="' + sbMediaUrl(a.srt_path) + '" target="_blank">查看 .srt 字幕</a> ';
      if (a.playlist_path) html += '<a class="btn small ghost" href="' + sbMediaUrl(a.playlist_path) + '" target="_blank">查看播放列表 .m3u</a>';
    }
    if (a.commands && a.commands.length) {
      html += '<div class="row"><button class="btn small" id="btnSbCopyCmd">📋 复制合成命令</button></div><pre class="code-box">' + esc(a.commands.join("\n\n")) + '</pre>';
    }
    $("#sbAssembleBox").innerHTML = html;
    const cp = $("#btnSbCopyCmd");
    if (cp) cp.addEventListener("click", async () => { try { await navigator.clipboard.writeText((a.commands || []).join("\n\n")); toast("已复制合成命令"); } catch (e) { toast("复制失败，请手动选中复制", false); } });
  }

  // ================= v4.2.0：一键模板（首帧抄运镜 / 漫剧分镜） =================
  function ocIntensityZh(v) { return ({ subtle: "轻柔", medium: "适中", strong: "强烈" })[v] || v || ""; }
  function ocCurrentCamera() { return (state.ocCameraPresets || []).find((p) => p.id === state.ocCameraSel) || (state.ocCameraPresets || [])[0] || null; }
  function renderOcCameraCards() {
    const box = $("#ocCameraCards");
    if (!box) return;
    box.innerHTML = (state.ocCameraPresets || []).map((p) =>
      '<div class="style-card' + (p.id === state.ocCameraSel ? " active" : "") + '" data-id="' + esc(p.id) + '">' +
      '<div class="ico">' + esc(p.icon || "🎥") + '</div><div class="nm">' + esc(p.name) + '</div>' +
      '<div class="tag">' + esc(p.description) + '</div>' +
      '<div class="tag">推荐：' + esc(p.recommended_duration_s) + " 秒 · " + esc(p.recommended_steps) + " 步 · " + esc(p.recommended_resolution) + " · 默认强度 " + esc(ocIntensityZh(p.default_intensity)) + '</div></div>'
    ).join("");
    $$("#ocCameraCards .style-card").forEach((el) => el.addEventListener("click", () => { state.ocCameraSel = el.dataset.id; renderOcCameraCards(); }));
  }
  function renderOcComicCards() {
    const box = $("#ocComicCards");
    if (!box) return;
    box.innerHTML = (state.ocComicPresets || []).map((p) =>
      '<div class="style-card' + (p.id === state.ocComicSel ? " active" : "") + '" data-id="' + esc(p.id) + '">' +
      '<div class="ico">' + esc(p.icon || "🎞️") + '</div><div class="nm">' + esc(p.name) + '</div>' +
      '<div class="tag">' + esc(p.tagline) + '</div>' +
      '<div class="tag">' + esc(p.description) + '</div>' +
      '<div class="tag">BGM：' + esc((p.bgm_mood || {}).name_zh || "—") + ' · 字幕：' + esc((p.subtitle_style || {}).name_zh || "—") + '</div></div>'
    ).join("");
    $$("#ocComicCards .style-card").forEach((el) => el.addEventListener("click", () => { state.ocComicSel = el.dataset.id; renderOcComicCards(); }));
  }
  async function loadOneclick() {
    try {
      if (!state.ocCameraPresets.length) {
        const r = await api("/api/v2/oneclick/camera-presets");
        state.ocCameraPresets = r.items || [];
      }
      if (!state.ocCameraSel && state.ocCameraPresets.length) state.ocCameraSel = state.ocCameraPresets[0].id;
      renderOcCameraCards();
      if (!state.ocComicPresets.length) {
        const r2 = await api("/api/v2/oneclick/comic-presets");
        state.ocComicPresets = r2.items || [];
      }
      if (!state.ocComicSel && state.ocComicPresets.length) state.ocComicSel = state.ocComicPresets[0].id;
      renderOcComicCards();
    } catch (e) { toast("读取一键模板失败：" + e.message, false); }
  }
  async function ocCameraBuildOrLaunch(launch) {
    if (!state.ocCameraSel) await loadOneclick();
    if (!state.ocCameraSel) return toast("还没有读取到运镜模板", false);
    const payload = {
      preset_id: state.ocCameraSel,
      subject: ($("#ocSubject") && $("#ocSubject").value.trim()) || "",
      intensity: ($("#ocIntensity") && $("#ocIntensity").value) || null,
      duration_s: ($("#ocDuration") && $("#ocDuration").value) || null,
      resolution: ($("#ocResolution") && $("#ocResolution").value) || null,
      // 步数：FastH3-Omni pruned 固定 8 步蒸馏，不传假步数（后端写死 8）
      seed: ($("#ocSeed") && $("#ocSeed").value !== "") ? Number($("#ocSeed").value) : null,
    };
    const f = $("#ocFirstFrame") && $("#ocFirstFrame").files[0];
    const fp = ($("#ocFirstFramePath") && $("#ocFirstFramePath").value.trim()) || "";
    try {
      if (f) payload.image_b64 = await fileToDataUrl(f);
      else if (fp) payload.image_path = fp;
      else return toast("请上传首帧图，或填成品/数据/临时目录里的首帧图路径", false);
      const path = launch ? "/api/v2/oneclick/camera-move/launch" : "/api/v2/oneclick/camera-move/build";
      const r = await api(path, { method: "POST", body: payload });
      const p = r.payload || {};
      const oc = p.oneclick || {};
      const sp = p.settings_preview || {};
      $("#ocCameraOut").innerHTML =
        "运镜：<b>" + esc((r.preset && r.preset.name) || oc.preset_name || "") + "</b> · 强度 " + esc(oc.intensity_label || oc.intensity || "") +
        " · " + esc(p.resolution) + " · " + esc(p.frames) + " 帧 · " + esc(p.steps) + " 步（🔒 固定）· profile " + esc(p.profile) +
        " · 模型 " + esc(p.model_type) + " · video_prompt_type=" + esc(p.video_prompt_type) +
        " · settings_preview.image_refs " + esc((sp.image_refs || []).length) + " 张" +
        '<pre class="code-box">' + esc(p.prompt || "") + '</pre>' +
        '<div class="hint">' + esc(r.honest_note || oc.honest_note || "") + '</div>';
      if (launch && r.job) {
        state.vidJobId = r.job.id;
        switchTab("video");
        $("#vidJobCard").style.display = "block";
        $("#btnCancelVideo").disabled = false;
        pollVideoJob();
        toast("已提交一键运镜任务：" + ((r.preset && r.preset.name) || ""));
      } else if (!launch) {
        toast("已生成参数与提示词预览（未提交任务）");
      }
    } catch (e) { toast(e.message, false); }
  }
  async function ocComicBuild(start) {
    if (!state.ocComicSel) await loadOneclick();
    if (!state.ocComicSel) return toast("还没有读取到漫剧模板", false);
    const payload = {
      preset_id: state.ocComicSel,
      premise: ($("#ocPremise") && $("#ocPremise").value.trim()) || "",
      character: ($("#ocCharacter") && $("#ocCharacter").value.trim()) || "",
      shot_count: ($("#ocShotCount") && $("#ocShotCount").value) ? Number($("#ocShotCount").value) : null,
      title: ($("#ocComicTitle") && $("#ocComicTitle").value.trim()) || "",
      start: !!start,
    };
    try {
      const path = start ? "/api/v2/oneclick/comic-storyboard/launch" : "/api/v2/oneclick/comic-storyboard/build";
      const r = await api(path, { method: "POST", body: payload });
      const p = r.project || {};
      state.ocLastProjectId = p.id || "";
      const c = p.comic || {};
      const scenes = p.scenes || [];
      $("#ocComicOut").innerHTML =
        "已生成工程 <b>" + esc(p.id) + "</b>（" + esc(p.title) + "）· " + esc(scenes.length) + " 镜 · " + esc(p.aspect) +
        " · 模型 " + esc((p.video || {}).model_type) + " / profile " + esc((p.video || {}).profile) +
        (r.started ? " · <b>已开始逐镜生成</b>" : " · 尚未开跑") +
        "<br>运镜配对：" + scenes.map((s, i) => "镜" + (i + 1) + " " + esc(s.camera || "") + "（" + esc(s.camera_preset || "") + "）").join(" · ");
      $("#ocComicExtra").innerHTML =
        "BGM 情绪建议：" + esc((c.bgm_mood || {}).name_zh || "—") + "（" + esc((c.bgm_mood || {}).prompt_en || "") + "）<br>" +
        "字幕样式建议：" + esc((c.subtitle_style || {}).name_zh || "—") + " — " + esc((c.subtitle_style || {}).description_zh || "") + "<br>" +
        "每镜已自动带角色 / 风格一致性锁前缀，台词已写入各镜字幕。<br>" +
        esc(r.honest_note || r.note || "");
      toast(r.started ? "已开始逐镜生成（成片页可看进度）" : "已生成漫剧分镜工程，可在「成片」里查看与开始");
      if (start && r.started) openOcComicProject(true);
    } catch (e) { toast(e.message, false); }
  }
  function openOcComicProject(started) {
    const pid = state.ocLastProjectId;
    if (!pid) return toast("还没有生成过漫剧工程", false);
    switchTab("storyboard");
    setTimeout(async () => {
      try {
        await loadSbList();
        const sel = $("#sbProjects");
        if (sel) { sel.value = pid; sel.dispatchEvent(new Event("change")); }
        if (started) { pollSb(); setTimeout(pollSb, 1500); }
      } catch (e) { /* ignore */ }
    }, 120);
  }
  $("#btnOcCameraPreview") && $("#btnOcCameraPreview").addEventListener("click", () => ocCameraBuildOrLaunch(false));
  $("#btnOcCameraLaunch") && $("#btnOcCameraLaunch").addEventListener("click", () => ocCameraBuildOrLaunch(true));
  $("#btnOcComicBuild") && $("#btnOcComicBuild").addEventListener("click", () => ocComicBuild(!!($("#ocComicStart") && $("#ocComicStart").checked)));
  $("#btnOcComicOpen") && $("#btnOcComicOpen").addEventListener("click", () => openOcComicProject(false));

  // ================= v4.3.0：32 张全链路提示词卡片（内置 + 收藏 + 一键填入） =================
  const PC_FAV_CAT = "__fav__";
  function renderPcCatTabs() {
    const box = $("#pcCatTabs");
    if (!box) return;
    const cats = (state.pcSummary && state.pcSummary.categories) || [];
    const favCount = (state.pcCards || []).filter((c) => c.favorite).length;
    const all = [{ id: "", label: "全部", count: (state.pcCards || []).length }]
      .concat(cats)
      .concat([{ id: PC_FAV_CAT, label: "⭐ 收藏", count: favCount }]);
    if (!all.some((c) => c.id === state.pcCat)) state.pcCat = "";
    box.innerHTML = all.map((c) =>
      '<button class="btn small ' + (state.pcCat === c.id ? "primary" : "ghost") + '" data-pc-cat="' + esc(c.id) + '">' + esc(c.label) + " " + esc(c.count) + '</button>'
    ).join("");
    $$("[data-pc-cat]", box).forEach((b) => b.addEventListener("click", () => { state.pcCat = b.dataset.pcCat; renderPromptCards(); }));
  }
  function pcFilteredCards() {
    const q = (state.pcQuery || "").trim().toLowerCase();
    return (state.pcCards || []).filter((c) => {
      if (state.pcCat === PC_FAV_CAT) { if (!c.favorite) return false; }
      else if (state.pcCat && c.cat !== state.pcCat) return false;
      if (!q) return true;
      return (c.id + " " + c.title + " " + c.param + " " + c.prompt + " " + (c.note || "")).toLowerCase().includes(q);
    });
  }
  function renderPromptCards() {
    const grid = $("#pcGrid");
    if (!grid) return;
    renderPcCatTabs();
    const items = pcFilteredCards();
    const favCount = (state.pcCards || []).filter((c) => c.favorite).length;
    const count = $("#pcCount");
    if (count) count.textContent = "内置卡片共 " + (state.pcCards || []).length + " 张 · 已收藏 " + favCount + " 张 · 当前显示 " + items.length + " 张（内置卡只读，收藏记录可持久保存）";
    grid.innerHTML = items.map((c) =>
      '<div class="style-card" data-pc-id="' + esc(c.id) + '">' +
      '<div class="nm">' + esc(c.title) + ' <span class="small-text">[' + esc(c.cat_label) + ']</span></div>' +
      '<div class="tag">' + esc(c.param) + '</div>' +
      '<div class="tag" style="white-space:pre-wrap">' + esc(c.prompt) + '</div>' +
      '<div class="tag">' + esc(c.note || "") + '</div>' +
      '<div class="row wrap"><button class="btn small primary" data-pc-fill="' + esc(c.id) + '">➡️ ' + esc(c.fill_target_label || "填入提示词框") + '</button>' +
      '<button class="btn small ghost" data-pc-copy="' + esc(c.id) + '">📋 复制</button>' +
      '<button class="btn small ghost" data-pc-fav="' + esc(c.id) + '">' + (c.favorite ? "⭐ 已收藏" : "☆ 收藏") + '</button></div>' +
      '</div>'
    ).join("") || '<div class="hint">' + (state.pcCat === PC_FAV_CAT ? "还没有收藏的卡片，点卡片上的「☆ 收藏」即可" : "没有匹配的卡片") + '</div>';
    $$("[data-pc-fill]", grid).forEach((b) => b.addEventListener("click", () => fillPromptCard(b.dataset.pcFill)));
    $$("[data-pc-copy]", grid).forEach((b) => b.addEventListener("click", async () => {
      const c = (state.pcCards || []).find((x) => x.id === b.dataset.pcCopy);
      if (!c) return;
      try { await navigator.clipboard.writeText(c.prompt); toast("已复制提示词：" + c.title); } catch (e) { toast("复制失败，请手动选中复制", false); }
    }));
    $$("[data-pc-fav]", grid).forEach((b) => b.addEventListener("click", () => togglePcFavorite(b.dataset.pcFav)));
  }
  async function togglePcFavorite(cardId) {
    try {
      const r = await api("/api/library/cards/" + encodeURIComponent(cardId) + "/favorite", { method: "POST" });
      const c = (state.pcCards || []).find((x) => x.id === cardId);
      if (c) c.favorite = !!(r && r.favorite !== undefined ? r.favorite : !c.favorite);
      renderPromptCards();
      toast(c && c.favorite ? "已收藏：" + c.title : "已取消收藏");
    } catch (e) { toast("收藏失败：" + e.message, false); }
  }
  async function loadPromptCards() {
    try {
      let r;
      try { r = await api("/api/library/cards"); }
      catch (err) { r = await api("/api/v2/prompt-cards"); }
      state.pcCards = r.items || [];
      state.pcSummary = r.summary || (r.categories ? { categories: r.categories, total: r.total } : null);
      state.pcLoaded = true;
      renderPromptCards();
    } catch (e) { toast("读取提示词卡片失败：" + e.message, false); }
  }
  $("#btnOpenPromptLib") && $("#btnOpenPromptLib").addEventListener("click", () => switchTab("tools"));
  function fillPromptCard(cardId) {
    const c = (state.pcCards || []).find((x) => x.id === cardId);
    if (!c) return;
    const el = $("#" + c.fill_target);
    if (!el) return toast("找不到目标提示词框：" + c.fill_target, false);
    if (c.fill_tab) switchTab(c.fill_tab);
    el.value = c.prompt;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    toast("已填入：" + (c.fill_target_label || c.fill_target));
  }
  $("#pcQuery") && $("#pcQuery").addEventListener("input", () => { state.pcQuery = $("#pcQuery").value; renderPromptCards(); });

  // ================= v2.0：AgentDeck 桥接设置 =================
  async function loadBridgeConfig() {
    try {
      const c = await api("/api/v2/bridge/config");
      $("#bridgeEnabled").checked = !!c.enabled;
      $("#bridgeRate").value = c.rate_limit_per_min;
      $("#bridgeQueue").value = c.max_queue;
      $("#bridgeStatus").innerHTML = "当前：" + (c.enabled ? '<b style="color:var(--ok)">已开启</b>' : "已关闭") + " · 仅 127.0.0.1 · Token：" + (c.token_set ? esc(c.token_masked) : "未生成") + " · 限流 " + esc(c.rate_limit_per_min) + " 次/分钟 · 队列 " + esc(c.max_queue) + " · 端口 " + esc(c.port) + "<br>" + esc(c.note || "");
    } catch (e) { $("#bridgeStatus").textContent = "读取桥接配置失败：" + e.message; }
  }
  $("#btnBridgeSave") && $("#btnBridgeSave").addEventListener("click", async () => {
    try {
      const c = await api("/api/v2/bridge/config", { method: "POST", body: { enabled: $("#bridgeEnabled").checked, rate_limit_per_min: Number($("#bridgeRate").value) || 20, max_queue: Number($("#bridgeQueue").value) || 8 } });
      $("#bridgeEnabled").checked = !!c.enabled;
      toast(c.enabled ? "桥接已开启（仅 127.0.0.1，已自动生成/保留 Token）" : "桥接已关闭");
      loadBridgeConfig();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnBridgeShowToken") && $("#btnBridgeShowToken").addEventListener("click", async () => {
    try {
      const r = await api("/api/v2/bridge/token", { method: "POST", body: { rotate: false } });
      try { await navigator.clipboard.writeText(r.token); } catch (e) { /* 剪贴板不可用就用 prompt 显示 */ }
      window.prompt("Bridge Token（只在本机显示，已尝试复制到剪贴板）：", r.token);
    } catch (e) { toast(e.message, false); }
  });
  $("#btnBridgeRotate") && $("#btnBridgeRotate").addEventListener("click", async () => {
    if (!window.confirm("轮换后旧 Token 立即失效，AgentDeck 里要填新 Token。确定轮换吗？")) return;
    try {
      const r = await api("/api/v2/bridge/token", { method: "POST", body: { rotate: true } });
      try { await navigator.clipboard.writeText(r.token); } catch (e) { /* ignore */ }
      window.prompt("新的 Bridge Token（旧 Token 已失效）：", r.token);
      loadBridgeConfig();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnBridgeCard") && $("#btnBridgeCard").addEventListener("click", async () => {
    try {
      const c = await api("/api/v2/bridge/setup-card?with_token=true");
      const pre = $("#bridgeCard");
      pre.style.display = "block";
      pre.textContent = c.markdown;
      try { await navigator.clipboard.writeText(c.markdown); toast("接入说明卡已生成并复制（含 Token，勿外传）"); } catch (e) { toast("接入说明卡已生成（请手动复制，含 Token 勿外传）"); }
    } catch (e) { toast(e.message, false); }
  });

  // ================= v2.0：实验性开关 =================
  async function loadExperimental() {
    try {
      const r = await api("/api/v2/experimental");
      $("#experimentalBox").innerHTML = (r.items || []).map((it) =>
        '<div class="list-item"><label class="check"><input type="checkbox" data-exp="' + esc(it.id) + '" ' + (it.enabled ? "checked" : "") + ' /> <span><b>' + esc(it.name) + '</b> <span class="rating too_big">风险：' + esc(it.risk) + '</span><br><span class="small-text">需要：' + esc(it.needs) + '<br>' + esc(it.note) + (it.doc ? ' <a href="' + esc(it.doc) + '" target="_blank" rel="noopener">文档</a>' : '') + '</span></span></label></div>'
      ).join("") + '<div class="hint">' + esc(r.note || "") + '</div>';
      $$("[data-exp]").forEach((cb) => cb.addEventListener("change", async () => {
        try { await api("/api/v2/experimental", { method: "POST", body: { id: cb.dataset.exp, enabled: cb.checked } }); toast((cb.checked ? "已记录开启（仍不会自动安装/启用）" : "已关闭") + "：" + cb.dataset.exp); } catch (e) { toast(e.message, false); cb.checked = !cb.checked; }
      }));
    } catch (e) { $("#experimentalBox").textContent = "读取实验性开关失败：" + e.message; }
  }


  // ================= v3.0：新手 / 进阶模式 =================
  async function applyMode(mode) {
    state.mode = mode === "advanced" ? "advanced" : "novice";
    document.body.classList.toggle("novice", state.mode === "novice");
    const btn = $("#btnModeToggle");
    if (btn) btn.textContent = "模式：" + (state.mode === "advanced" ? "进阶" : "新手");
    $$(".adv").forEach((d) => { if (state.mode === "novice") d.removeAttribute("open"); });
  }
  async function loadMode() {
    try {
      const r = await api("/api/v2/ui/mode");
      await applyMode(r.mode);
      if (r.wizard_done === false) openWizard();
    } catch (e) { await applyMode("novice"); }
  }
  $("#btnModeToggle") && $("#btnModeToggle").addEventListener("click", async () => {
    const next = state.mode === "advanced" ? "novice" : "advanced";
    try {
      await api("/api/v2/ui/mode", { method: "POST", body: { mode: next } });
      await applyMode(next);
      toast(next === "advanced" ? "已切到进阶模式：显示采样器 / CFG / 引擎等全部参数" : "已切到新手模式：只留模板 + 一句话 + 一键出图");
    } catch (e) { toast(e.message, false); }
  });

  // ================= v3.0：首次启动向导 =================
  function renderWizard(r) {
    state.wizard = r;
    const c = (r && r.config) || {};
    const box = $("#wizardSteps");
    if (!box) return;
    const stIcon = { ok: "✅", warn: "⚠️", fail: "❌" };
    const steps = (r.steps || []).map((s) =>
      '<div class="wizard-step"><div class="st">' + esc(stIcon[s.status] || "•") + '</div><div><div class="nm">' + esc(s.title) + '</div><div class="dt">' + esc(s.detail) + '</div>' +
      (s.hint ? '<div class="sg">' + esc(s.hint) + '</div>' : "") + '</div></div>'
    ).join("");
    box.innerHTML =
      '<div class="row wrap">' +
      '<label>ComfyUI 路径 <input id="wzComfy" value="' + esc(c.comfyui || "") + '" placeholder="E:\\\\ComfyUI_windows_portable\\\\ComfyUI" /></label>' +
      '<label>WanGP 路径 <input id="wzWangp" value="' + esc(c.wangp || "") + '" placeholder="E:\\\\WanGP" /></label>' +
      '</div><div class="row wrap">' +
      '<label>成品目录 <input id="wzOut" value="' + esc(c.output_dir || "") + '" /></label>' +
      '<label>模型目录 <input id="wzModels" value="' + esc(c.models_root || "") + '" /></label>' +
      '</div><div class="row wrap">' +
      '<label>ffmpeg <input id="wzFfmpeg" value="' + esc(c.ffmpeg || "") + '" /></label>' +
      '<label>ffprobe <input id="wzFfprobe" value="' + esc(c.ffprobe || "") + '" /></label>' +
      '<label class="check"><input type="checkbox" id="wzBridge" ' + (c.bridge ? "checked" : "") + ' /> 开启 AgentDeck 桥接</label>' +
      '</div>' + steps +
      '<div class="hint">体检结果：✅ ' + (r.counts.ok || 0) + ' · ⚠️ ' + (r.counts.warn || 0) + ' · ❌ ' + (r.counts.fail || 0) + '；' + esc(r.note || "") + '</div>';
  }
  async function openWizard() {
    const m = $("#wizard");
    if (!m) return;
    m.classList.add("on");
    $("#wizardSteps").innerHTML = '<div class="hint">体检中…</div>';
    try { renderWizard(await api("/api/v2/setup/check")); } catch (e) { $("#wizardSteps").textContent = "体检失败：" + e.message; }
  }
  $("#btnWizard") && $("#btnWizard").addEventListener("click", openWizard);
  $("#btnWizardClose") && $("#btnWizardClose").addEventListener("click", () => $("#wizard").classList.remove("on"));
  $("#btnWizardRecheck") && $("#btnWizardRecheck").addEventListener("click", openWizard);
  $("#btnWizardApply") && $("#btnWizardApply").addEventListener("click", async () => {
    const body = {
      comfyui_path: ($("#wzComfy") || {}).value || "",
      wangp_path: ($("#wzWangp") || {}).value || "",
      output_dir: ($("#wzOut") || {}).value || "",
      models_root: ($("#wzModels") || {}).value || "",
      ffmpeg: ($("#wzFfmpeg") || {}).value || "",
      ffprobe: ($("#wzFfprobe") || {}).value || "",
      bridge_enabled: !!($("#wzBridge") && $("#wzBridge").checked),
      mode: state.mode,
      mark_done: true,
    };
    try {
      const r = await api("/api/v2/setup/apply", { method: "POST", body });
      toast("配置已保存" + (r.backup_path ? "（旧配置已备份）" : ""));
      $("#wizard").classList.remove("on");
      state.config = await api("/api/config");
      syncVidStepsLock();
    } catch (e) { toast(e.message, false); }
  });

  // ================= v3.0：本机性能统计 =================
  async function loadStats() {
    const box = $("#statsLocal");
    if (!box) return;
    try {
      const r = await api("/api/v2/stats/local");
      $("#statsNote").textContent = r.note || "";
      if (!r.items || !r.items.length) { box.innerHTML = '<div class="hint">暂无实测记录，不估算。</div>'; return; }
      const kindName = { image: "生图", video: "生视频", audio: "音频" };
      box.innerHTML = '<table class="table"><tr><th>类型</th><th>次数 / 成功 / 失败 / OOM</th><th>耗时中位数</th><th>P90</th><th>显存峰值</th></tr>' +
        r.items.map((it) => '<tr><td>' + esc(kindName[it.kind] || it.kind) + '</td><td>' + it.runs + " / " + it.success + " / " + it.failed + " / " + it.oom + '</td><td>' + (it.median_seconds != null ? it.median_seconds + " s" : "—") + '</td><td>' + (it.p90_seconds != null ? it.p90_seconds + " s" : "—") + '</td><td>' + (it.max_vram_mb != null ? Math.round(it.max_vram_mb) + " MB" : "—") + '</td></tr>').join("") + '</table>';
    } catch (e) { box.innerHTML = '<div class="hint">读取失败：' + esc(e.message) + '</div>'; }
  }
  $("#btnStatsRefresh") && $("#btnStatsRefresh").addEventListener("click", loadStats);

  // ================= v3.0：配音配乐 =================
  async function loadAudioTab() {
    try {
      const r = await api("/api/v2/audio/backends");
      state.audioBackends = r;
      const sel = $("#auBackend");
      sel.innerHTML = '<option value="auto">自动（已装的优先）</option>' + (r.tts.items || []).map((b) =>
        '<option value="' + esc(b.id) + '"' + (b.available ? "" : " disabled") + ">" + esc(b.name) + (b.available ? "" : "（未安装）") + "</option>"
      ).join("");
      renderVoices(sel.value || "auto");
      const st = $("#auBackends");
      st.innerHTML = (r.tts.items || []).map((b) => '<div class="list-item"><span><b>' + esc(b.name) + '</b> <span class="small-text">' + esc(b.license) + ' · ' + esc(b.vram) + '</span>' + (b.available ? '' : '<br><span class="small-text">' + esc(b.reason) + '</span>') + '</span><span class="rating ' + (b.available ? "recommended" : "caution") + '">' + (b.available ? "可用" : "未安装") + '</span></div>').join("") +
        (r.music.items || []).map((b) => '<div class="list-item"><span><b>' + esc(b.name) + '</b> <span class="small-text">' + esc(b.license) + ' · ' + esc(b.vram) + '</span>' + (b.available ? '' : '<br><span class="small-text">' + esc(b.reason) + '</span>') + '</span><span class="rating ' + (b.available ? "recommended" : "caution") + '">' + (b.available ? "可用" : "未安装") + '</span></div>').join("") +
        '<div class="small-text">' + esc(r.note || "") + '</div>';
      const proj = $("#auProject");
      const pl = await api("/api/v2/storyboard/projects");
      proj.innerHTML = '<option value="">— 选工程 —</option>' + (pl.items || []).map((p) => '<option value="' + esc(p.id) + '">' + esc(p.title || p.id) + "（" + (p.scene_count || 0) + " 镜）</option>").join("");
      if (state.audioProject) proj.value = state.audioProject;
    } catch (e) { toast("读取配音后端失败：" + e.message, false); }
  }
  function renderVoices(backend) {
    const r = state.audioBackends || {};
    const voices = (r.voices || {})[backend] || (r.voices || {})["qwen3_tts"] || [];
    const sel = $("#auVoice");
    if (!sel) return;
    sel.innerHTML = voices.length ? voices.map((v) => '<option value="' + esc(v.id) + '">' + esc(v.label || v.id) + "</option>").join("") : '<option value="">（该后端无预置音色）</option>';
  }
  $("#auBackend") && $("#auBackend").addEventListener("change", () => renderVoices($("#auBackend").value));
  $("#auProject") && $("#auProject").addEventListener("change", () => { state.audioProject = $("#auProject").value; });
  $("#btnAuReload") && $("#btnAuReload").addEventListener("click", loadAudioTab);
  $("#btnSbVoice") && $("#btnSbVoice").addEventListener("click", () => { state.audioProject = state.sbProjectId || state.audioProject; $$("#tabs button").forEach((x) => x.classList.remove("active")); $$(".tab").forEach((x) => x.classList.remove("active")); const b = $('#tabs button[data-tab="audio"]'); if (b) b.classList.add("active"); const t = $("#tab-audio"); if (t) t.classList.add("active"); loadAudioTab(); });
  $("#btnSbAudioInfo") && $("#btnSbAudioInfo").addEventListener("click", async () => {
    if (!state.sbProjectId) return toast("先打开一个工程", false);
    try {
      const p = await api("/api/v2/storyboard/projects/" + state.sbProjectId);
      const a = p.audio || {};
      $("#sbNote").textContent = a.ok ? ("配音已完成：" + a.backend + "；整轨 " + a.total_s + "s；字幕 " + (a.srt_path || "") + (a.warnings && a.warnings.length ? "；提示：" + a.warnings.join("；") : "")) : ("还没有可用的配音：" + (a.reason || "未生成"));
    } catch (e) { toast(e.message, false); }
  });
  async function doVoiceover(produce) {
    const pid = $("#auProject").value || state.audioProject;
    if (!pid) return toast("先选一个成片工程", false);
    const body = {
      project_id: pid,
      backend: $("#auBackend").value || "auto",
      voice: $("#auVoice").value || "",
      language: $("#auLang").value || "Chinese",
      instruct: $("#auInstruct").value || "",
      ref_audio: $("#auRef").value || "",
      ref_text: $("#auRefText").value || "",
      overflow: $("#auOverflow").value || "pad",
      loudnorm: !!($("#auMixLoudnorm") && $("#auMixLoudnorm").checked),
    };
    $("#auStatus").textContent = produce ? "配音 + 合成中（先配音、再合成，可能几分钟）…" : "配音中：逐镜调用本地 TTS 并用 ffprobe 实测时长…";
    try {
      const r = produce
        ? await api("/api/v2/audio/produce", { method: "POST", body: Object.assign({ bgm_prompt: $("#auBgmPrompt").value || "", bgm_source: $("#auBgmSource").value || "auto" }, body) })
        : await api("/api/v2/audio/voiceover", { method: "POST", body });
      if (produce) {
        const mix = r.mix || {};
        $("#auStatus").textContent = r.ok ? ("合成完成：" + mix.output_path + "（" + mix.duration_s + "s）") : ("合成没成功：" + (r.reason || mix.error || ""));
        if (r.ok) renderAudioCard(mix.output_path, "有声成片", [["时长", mix.duration_s + "s"], ["响度标准化", mix.loudnorm ? "是" : "否"]]);
        return;
      }
      state.lastVoice = r;
      if (!r.ok) {
        $("#auStatus").textContent = r.reason || "配音失败";
        $("#auResult").innerHTML = "";
        if (r.hints) $("#auStatus").textContent += " ｜ " + r.hints.join(" ｜ ");
        return;
      }
      $("#auStatus").textContent = "配音完成：后端 " + r.backend + "，整轨 " + r.total_s + "s" + (r.warnings && r.warnings.length ? "；提示：" + r.warnings.join("；") : "");
      const rows = [["后端", r.backend], ["整轨时长", r.total_s + "s"], ["字幕", r.srt_path]];
      renderAudioCard(r.voice_path, "配音整轨", rows);
      if (r.srt_path) {
        $("#auResult").innerHTML += '<div class="result-card"><div class="body"><b>.srt 字幕时间轴</b><a class="btn small ghost" href="' + MEDIA(r.srt_path) + '" target="_blank">打开字幕</a><pre class="code-box" style="max-height:180px">' + esc((r.scenes || []).map((s) => "镜头 " + (s.index + 1) + "：" + (s.audio_duration_s || 0) + "s / 镜头 " + (s.shot_duration_s || 0) + "s").join("\n")) + "</pre></div></div>";
      }
    } catch (e) { $("#auStatus").textContent = "失败：" + e.message; }
  }
  function renderAudioCard(path, title, rows) {
    if (!path) return;
    $("#auResult").innerHTML = '<div class="result-card"><div class="body"><b>' + esc(title) + '</b><audio controls src="' + MEDIA(path) + '" style="width:100%"></audio>' +
      '<div class="meta">' + (rows || []).map((r) => esc(r[0]) + "：" + esc(r[1])).join("<br>") + '</div>' +
      '<a class="btn small ghost" href="' + MEDIA(path) + '" download>下载</a></div></div>';
  }
  $("#btnAuVoice") && $("#btnAuVoice").addEventListener("click", () => doVoiceover(false));
  $("#btnAuProduce") && $("#btnAuProduce").addEventListener("click", () => doVoiceover(true));
  $("#btnAuBgm") && $("#btnAuBgm").addEventListener("click", async () => {
    $("#auBgmResult").textContent = "生成 / 选择中…";
    try {
      const r = await api("/api/v2/audio/bgm", { method: "POST", body: {
        prompt: $("#auBgmPrompt").value || "", duration_s: Number($("#auBgmDur").value) || 30,
        source: $("#auBgmSource").value || "auto", keyword: $("#auBgmKeyword").value || "", project_id: state.audioProject,
      } });
      if (!r.ok) { $("#auBgmResult").textContent = "没成：" + (r.error || "") + (r.hints ? " ｜ " + r.hints.join(" ｜ ") : ""); return; }
      state.lastBgm = r.path;
      $("#auBgmResult").innerHTML = "来源：" + esc(r.source) + (r.generated ? "（生成）" : "（现成文件）") + "，时长 " + esc(r.duration_s) + "s<br><audio controls src=\"" + MEDIA(r.path) + "\" style=\"width:100%\"></audio>" + (r.note ? '<div class="small-text">' + esc(r.note) + "</div>" : "");
    } catch (e) { $("#auBgmResult").textContent = "失败：" + e.message; }
  });
  $("#btnAuMix") && $("#btnAuMix").addEventListener("click", async () => {
    const voice = state.lastVoice && state.lastVoice.voice_path ? state.lastVoice.voice_path : "";
    if (!voice) return toast("先点「开始配音」生成配音整轨", false);
    $("#auMixResult").textContent = "合成中…";
    try {
      const r = await api("/api/v2/audio/mix", { method: "POST", body: {
        video_path: $("#auMixVideo").value || "", voice_path: voice, bgm_path: state.lastBgm || "",
        bgm_volume: Number($("#auMixBgmVol").value) || 0.25, loudnorm: $("#auMixLoudnorm").checked,
        keep_original: $("#auMixKeep").checked,
        srt_path: (state.lastVoice || {}).srt_path || "",
      } });
      $("#auMixResult").innerHTML = r.ok ? ("合成完成：" + esc(r.output_path) + "（" + esc(r.duration_s) + "s，含音轨：" + (r.has_audio ? "是" : "否") + '）<br><video controls src="' + MEDIA(r.output_path) + '" style="max-width:520px;border-radius:10px"></video>') : ("合成失败：" + esc(r.error || ""));
    } catch (e) { $("#auMixResult").textContent = "失败：" + e.message; }
  });

  // ================= v3.0：参数矩阵 =================
  function gridAxes() {
    const split = (v) => String(v || "").split(/[,，\n]/).map((x) => x.trim()).filter(Boolean);
    const nums = (v) => split(v).map((x) => Number(x)).filter((x) => !isNaN(x));
    const axes = {};
    const models = split($("#gridModels").value);
    const loras = split($("#gridLoras").value);
    if (models.length) axes.model = models;
    if (loras.length) axes.lora = loras.map((n) => ({ name: n, strength: 0.8 }));
    if (nums($("#gridSteps").value).length) axes.steps = nums($("#gridSteps").value);
    if (nums($("#gridCfg").value).length) axes.cfg = nums($("#gridCfg").value);
    if (nums($("#gridSeeds").value).length) axes.seed = nums($("#gridSeeds").value);
    return axes;
  }
  async function loadGridTab() {
    try {
      const r = await api("/api/v2/grid/runs");
      const box = $("#gridList");
      box.innerHTML = (r.items || []).length ? "" : '<div class="hint">还没有矩阵：左边勾几个维度，点「创建并开始跑」。</div>';
      (r.items || []).forEach((it) => {
        const div = document.createElement("div");
        div.className = "list-item";
        div.innerHTML = '<span><b>' + esc(it.title || it.id) + '</b> <span class="small-text">' + it.count + " 格 · 完成 " + it.done + " · 失败 " + it.failed + " · " + esc(it.status || "") + '</span></span>';
        const row = document.createElement("span");
        const open = document.createElement("button");
        open.className = "btn small ghost"; open.textContent = "查看";
        open.addEventListener("click", () => showGridRun(it.id));
        const run = document.createElement("button");
        run.className = "btn small"; run.textContent = "续跑";
        run.addEventListener("click", () => runGrid(it.id));
        const html = document.createElement("button");
        html.className = "btn small"; html.textContent = "对比页";
        html.addEventListener("click", () => makeGridHtml(it.id));
        row.appendChild(open); row.appendChild(run); row.appendChild(html);
        div.appendChild(row);
        box.appendChild(div);
      });
      $("#gridPlanInfo").textContent = "上限：" + (r.max_cells || 60) + " 格";
    } catch (e) { toast(e.message, false); }
  }
  $("#btnGridReload") && $("#btnGridReload").addEventListener("click", loadGridTab);
  $("#btnGridPlan") && $("#btnGridPlan").addEventListener("click", async () => {
    try {
      const r = await api("/api/v2/grid/plan", { method: "POST", body: { axes: gridAxes() } });
      $("#gridPlanInfo").textContent = "这次是 " + r.count + " 格（上限 " + r.max_cells + "）";
    } catch (e) { $("#gridPlanInfo").textContent = e.message; }
  });
  $("#btnGridCreate") && $("#btnGridCreate").addEventListener("click", async () => {
    try {
      const run = await api("/api/v2/grid/runs", { method: "POST", body: {
        axes: gridAxes(), title: $("#gridTitle").value || "参数矩阵对比", prompt: $("#gridPrompt").value || "",
        aspect: $("#gridAspect").value || "1:1",
        wildcard: {
          mode: ($("#gridWildcardMode") && $("#gridWildcardMode").value) || "off",
          seed: ($("#gridWildcardSeed") && $("#gridWildcardSeed").value !== "") ? Number($("#gridWildcardSeed").value) : 0,
        },
      } });
      state.gridRunId = run.id;
      toast("矩阵已创建：" + run.count + " 格，开始跑");
      await runGrid(run.id);
      loadGridTab();
    } catch (e) { toast(e.message, false); }
  });
  async function runGrid(id) {
    try {
      const r = await api("/api/v2/grid/runs/" + id + "/run", { method: "POST", body: { skip_failed: true } });
      if (r.started) { $("#gridProgress").textContent = "后台跑矩阵中：每格都是真实生图任务，刷新列表看进度。"; pollGrid(id); }
      else { $("#gridProgress").textContent = "完成：" + (r.done || 0) + " 格，失败 " + (r.failed || 0) + "，跳过 " + (r.skipped || 0); }
    } catch (e) { toast(e.message, false); }
  }
  function pollGrid(id) {
    let n = 0;
    const tick = async () => {
      n++;
      try {
        const run = await api("/api/v2/grid/runs/" + id);
        const done = (run.cells || []).filter((c) => c.status === "done").length;
        const failed = (run.cells || []).filter((c) => c.status === "failed").length;
        $("#gridProgress").textContent = "进度 " + done + "/" + (run.count || 0) + "，失败 " + failed + "（" + (run.status || "") + "）";
        if (run.status === "running" && n < 900) setTimeout(tick, 2500);
        else loadGridTab();
      } catch (e) { /* 忽略 */ }
    };
    setTimeout(tick, 1500);
  }
  async function showGridRun(id) {
    try {
      const run = await api("/api/v2/grid/runs/" + id);
      state.gridRunId = id;
      const box = $("#gridPreview");
      box.innerHTML = (run.cells || []).filter((c) => c.status === "done").map((c) =>
        '<div class="result-card"><img src="' + MEDIA(c.image_path) + '" alt="' + esc(c.label) + '" /><div class="body"><span class="small-text">#' + (c.index + 1) + " " + esc(c.label) + "</span><span class=\"meta\">" + (c.duration_s || 0) + "s</span></div></div>"
      ).join("") || '<div class="hint">还没有完成的格子。</div>';
      const html = $("#linkGridHtml");
      if (run.html_path) { html.style.display = "inline-block"; html.href = "/api/v2/grid/runs/" + id + "/html"; } else { html.style.display = "none"; }
    } catch (e) { toast(e.message, false); }
  }
  async function makeGridHtml(id) {
    try {
      const r = await api("/api/v2/grid/runs/" + (id || state.gridRunId) + "/html", { method: "POST" });
      $("#gridHtmlHint").textContent = "对比页：" + r.html_path + "（内嵌 " + r.embedded + " 张图，" + Math.round((r.bytes || 0) / 1024) + " KB）" + (r.warnings && r.warnings.length ? "；" + r.warnings.join("；") : "");
      const link = $("#linkGridHtml");
      link.style.display = "inline-block";
      link.href = "/api/v2/grid/runs/" + (id || state.gridRunId) + "/html";
      toast("对比页已生成，可直接双击打开");
    } catch (e) { toast(e.message, false); }
  }

  // ================= v3.0：视频后处理 =================
  const POST_HINTS = {
    trim: "参数1=开始秒数，参数2=时长秒数（例：1.5 / 3）",
    scale: "参数1=分辨率（1080x1920 或 1920x1080），参数2=模式 pad/crop/stretch",
    fps: "参数1=目标帧率（例：30）",
    interpolate: "参数1=目标帧率或倍数（留空用倍率），参数2=倍率（2/3/4），参数3=engine（留空 minterpolate）",
    loudnorm: "参数1=目标 LUFS（默认 -16），参数2=TP（默认 -1.5），参数3=LRA（默认 11）",
    watermark_text: "参数1=文字，参数2=位置 top-left/top-right/bottom-left/bottom-right/center，参数3=字号",
    watermark_image: "参数1=水印图片路径，参数2=位置，参数3=宽度比例（0.18）",
    extract_frame: "参数1=first/last，参数2=指定秒数（可选）",
    gif: "参数1=开始秒数，参数2=时长秒数，参数3=帧率（默认 12）",
  };
  function postOpFromForm() {
    const op = $("#postOp").value;
    const p1 = $("#postP1").value.trim(), p2 = $("#postP2").value.trim(), p3 = $("#postP3").value.trim();
    const o = { op };
    if (op === "trim") { o.start = Number(p1) || 0; o.duration = Number(p2) || 0; }
    else if (op === "scale") { o.resolution = p1; o.mode = p2 || "pad"; }
    else if (op === "fps") { o.fps = Number(p1) || 0; }
    else if (op === "interpolate") { o.fps = Number(p1) || 0; o.multiplier = Number(p2) || 0; if (p3) o.engine = p3; }
    else if (op === "loudnorm") { if (p1) o.target_i = Number(p1); if (p2) o.target_tp = Number(p2); if (p3) o.target_lra = Number(p3); }
    else if (op === "watermark_text") { o.text = p1; o.position = p2 || "bottom-right"; if (p3) o.fontsize = Number(p3); }
    else if (op === "watermark_image") { o.image = p1; o.position = p2 || "bottom-right"; if (p3) o.scale = p3; }
    else if (op === "extract_frame") { o.which = p1 || "first"; if (p2) o.at = Number(p2); }
    else if (op === "gif") { o.start = Number(p1) || 0; o.duration = Number(p2) || 0; if (p3) o.fps = Number(p3); }
    return o;
  }
  function renderPostSteps() {
    const box = $("#postSteps");
    box.innerHTML = state.postOps.length ? "" : '<div class="hint">还没有步骤。上面选操作、填参数，点「加入步骤」。</div>';
    state.postOps.forEach((o, i) => {
      const div = document.createElement("div");
      div.className = "list-item";
      div.innerHTML = '<span><span class="step-chip">' + (i + 1) + "</span><b>" + esc(o.op) + "</b> <span class=\"small-text\">" + esc(JSON.stringify(o)) + "</span></span>";
      const del = document.createElement("button");
      del.className = "btn small ghost"; del.textContent = "删";
      del.addEventListener("click", () => { state.postOps.splice(i, 1); renderPostSteps(); });
      div.appendChild(del);
      box.appendChild(div);
    });
  }
  function renderPostCatalog() {
    const r = state.postCatalog || { items: [] };
    $("#postCatalog").innerHTML = '<table class="table"><tr><th>操作</th><th>说明</th><th>参数</th></tr>' + (r.items || []).map((it) =>
      '<tr><td><code>' + esc(it.id) + "</code></td><td>" + esc(it.label) + "</td><td>" + esc((it.params || []).join(" / ")) + "</td></tr>"
    ).join("") + "</table>" + '<div class="hint">' + esc(r.note || "") + "</div>";
  }
  async function loadPostTab() {
    try {
      if (!state.postCatalog) {
        state.postCatalog = await api("/api/v2/post/catalog");
        $("#postOp").innerHTML = (state.postCatalog.items || []).map((it) => '<option value="' + esc(it.id) + '">' + esc(it.label) + "</option>").join("");
      }
      renderPostCatalog();
      renderPostSteps();
      $("#postOpHint").textContent = POST_HINTS[$("#postOp").value] || "";
      await loadPostQueue();
    } catch (e) { toast(e.message, false); }
  }
  async function loadPostQueue() {
    try {
      const r = await api("/api/v2/post/queue");
      const box = $("#postQueue");
      box.innerHTML = (r.items || []).length ? "" : '<div class="hint">队列是空的。</div>';
      (r.items || []).forEach((it) => {
        const div = document.createElement("div");
        div.className = "list-item";
        div.innerHTML = '<span><b>' + esc((it.source || "").split(/[\\/]/).pop()) + "</b> <span class=\"small-text\">" + esc((it.ops || []).map((o) => o.op).join(" → ") || "") + " · " + esc(it.status) + (it.error ? " · " + esc(it.error.slice(0, 80)) : "") + "</span></span>";
        box.appendChild(div);
      });
      const c = r.counts || {};
      $("#postQueueInfo").textContent = Object.keys(c).map((k) => k + "：" + c[k]).join("　") || "空";
    } catch (e) { /* 忽略 */ }
  }
  $("#postOp") && $("#postOp").addEventListener("change", () => { $("#postOpHint").textContent = POST_HINTS[$("#postOp").value] || ""; });
  $("#btnPostAdd") && $("#btnPostAdd").addEventListener("click", () => {
    try { state.postOps.push(postOpFromForm()); renderPostSteps(); toast("已加入第 " + state.postOps.length + " 步"); }
    catch (e) { toast(e.message, false); }
  });
  $("#btnPostClearSteps") && $("#btnPostClearSteps").addEventListener("click", () => { state.postOps = []; renderPostSteps(); });
  $("#btnPostApply") && $("#btnPostApply").addEventListener("click", async () => {
    const src = $("#postSource").value.trim();
    if (!src) return toast("先填源视频路径", false);
    if (!state.postOps.length) return toast("先加至少一个操作", false);
    $("#postResult").textContent = "处理中（ffmpeg 真跑）…";
    try {
      const r = await api("/api/v2/post/apply", { method: "POST", body: { source: src, output: $("#postOutput").value.trim(), ops: state.postOps } });
      if (!r.ok) { $("#postResult").textContent = "失败：" + (r.error || ""); return; }
      $("#postResult").innerHTML = "完成：" + esc(r.output_path) + "（" + esc((r.info || {}).duration_s) + "s，" + esc((r.info || {}).width) + "×" + esc((r.info || {}).height) + "）" + (r.notes && r.notes.length ? "；" + esc(r.notes.join("；")) : "") + '<br><video controls src="' + MEDIA(r.output_path) + '" style="max-width:520px;border-radius:10px"></video>';
    } catch (e) { $("#postResult").textContent = "失败：" + e.message; }
  });
  $("#btnPostQueueAdd") && $("#btnPostQueueAdd").addEventListener("click", async () => {
    const src = $("#postSource").value.trim();
    if (!src) return toast("先填源视频路径", false);
    if (!state.postOps.length) return toast("先加至少一个操作", false);
    try {
      await api("/api/v2/post/queue", { method: "POST", body: { source: src, ops: state.postOps, output: $("#postOutput").value.trim() } });
      toast("已加入后处理队列");
      await loadPostQueue();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnPostStart") && $("#btnPostStart").addEventListener("click", async () => {
    try { const r = await api("/api/v2/post/queue/start", { method: "POST", body: { skip_failed: true } }); toast(r.started ? "开始处理队列" : "队列返回：" + JSON.stringify(r.report || {})); setTimeout(loadPostQueue, 2000); }
    catch (e) { toast(e.message, false); }
  });
  $("#btnPostStop") && $("#btnPostStop").addEventListener("click", async () => { await api("/api/v2/post/queue/stop", { method: "POST" }); toast("已请求停止"); });
  $("#btnPostClear") && $("#btnPostClear").addEventListener("click", async () => { const r = await api("/api/v2/post/queue/clear", { method: "POST" }); toast("清掉 " + r.removed + " 条"); loadPostQueue(); });
  $("#btnPostReload") && $("#btnPostReload").addEventListener("click", loadPostQueue);

  // ================= v3.0：抠图 / 蒙版 =================
  let maskImageB64 = "";
  function maskPayload() {
    const ops = [];
    const dilate = Number($("#maskDilate").value) || 0;
    const erode = Number($("#maskErode").value) || 0;
    if (dilate > 0) ops.push({ op: "dilate", radius: dilate });
    if (erode > 0) ops.push({ op: "erode", radius: erode });
    return { image_b64: maskImageB64, ops, feather: Number($("#maskFeather").value) || 0, invert: $("#maskInvert").checked, mode: "cutout" };
  }
  $("#maskFile") && $("#maskFile").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    maskImageB64 = await fileToDataUrl(f);
    $("#maskPreview").innerHTML = '<img src="' + maskImageB64 + '" style="max-width:260px;border-radius:10px" />';
    $("#maskNote").textContent = "已选图片：" + f.name + "；点「应用」做羽化 / 扩张 / 腐蚀 / 反相。";
  });
  $("#btnMaskApply") && $("#btnMaskApply").addEventListener("click", async () => {
    if (!maskImageB64) return toast("先选一张图片", false);
    try {
      const r = await api("/api/v2/mask/apply", { method: "POST", body: maskPayload() });
      $("#maskPreview").innerHTML = '<img src="data:image/png;base64,' + r.png_b64 + '" style="max-width:320px;border-radius:10px;background:#222" /><div class="hint">覆盖率 ' + (r.stats.coverage * 100).toFixed(1) + "% · 包围盒 " + JSON.stringify(r.stats.bbox) + " · " + r.logs.join(" / ") + '</div><a class="btn small ghost" download="cutout.png" href="data:image/png;base64,' + r.png_b64 + '">下载透明 PNG</a>';
      const log = $("#maskLog"); log.style.display = "block"; log.textContent = r.note || "";
    } catch (e) { toast(e.message, false); }
  });
  $("#btnMaskRembg") && $("#btnMaskRembg").addEventListener("click", async () => {
    if (!maskImageB64) return toast("先选一张图片", false);
    $("#maskNote").textContent = "rembg 抠图中…";
    try {
      const r = await api("/api/v2/mask/rembg", { method: "POST", body: { image_b64: maskImageB64, model: $("#maskRembgModel").value } });
      $("#maskPreview").innerHTML = '<img src="data:image/png;base64,' + r.png_b64 + '" style="max-width:320px;border-radius:10px;background:#222" /><div class="hint">' + esc(r.note || "") + '</div>';
      $("#maskNote").textContent = "rembg + " + r.model + " 完成（未在本沙盒跑过真实权重）。";
    } catch (e) { $("#maskNote").textContent = "AI 抠图不可用：" + e.message; }
  });
  $("#btnMaskSam3") && $("#btnMaskSam3").addEventListener("click", async () => {
    try {
      const r = await api("/api/v2/mask/sam3");
      $("#maskNote").textContent = (r.available ? "检测到 SAM 3 原生节点：" : "SAM 3 不可用：") + (r.error || "") + " ｜ " + (r.how_to || []).join(" ｜ ");
    } catch (e) { toast(e.message, false); }
  });
  async function loadMaskBackends() {
    try {
      const r = await api("/api/v2/mask/backends");
      $("#maskRembgModel").innerHTML = (r.rembg.models || []).map((m) => '<option value="' + esc(m.id) + '">' + esc(m.label) + "</option>").join("");
      $("#maskNote").textContent = "画布蒙版永远可用；rembg：" + (r.rembg.available ? "已装" : "未装（" + r.rembg.note + "）") + "；SAM 3：" + (r.sam3_comfy.available ? "已检测到节点" : "未检测到");
    } catch (e) { /* 忽略 */ }
  }

  // ================= v4.0：多项目工作区 =================
  async function loadProjects() {
    try {
      const r = await api("/api/v2/projects");
      state.projects = r.items || [];
      state.activeProjectId = r.active_id || "";
      const sel = $("#projectSelect");
      if (sel) {
        sel.innerHTML = '<option value="">（无项目）</option>' + state.projects.map((p) => '<option value="' + esc(p.id) + '">' + esc(p.name) + (p.archived ? "（已归档）" : "") + "</option>").join("");
        sel.value = state.activeProjectId;
      }
      renderProjectsList();
      await renderProjectDetail();
    } catch (e) { /* 顶部下拉/项目页可以稍后重试 */ }
  }
  async function switchProject(pid) {
    try {
      await api("/api/v2/projects/" + encodeURIComponent(pid) + "/activate", { method: "POST" });
      toast("已切换到项目 " + ((state.projects.find((p) => p.id === pid) || {}).name || pid));
      await loadProjects();
      if ($("#tab-gallery").classList.contains("active")) loadGallery(1);
    } catch (e) { toast(e.message, false); }
  }
  function renderProjectsList() {
    const box = $("#projList");
    if (!box) return;
    if (!state.projects.length) { box.innerHTML = '<div class="hint">还没有项目。上面填个名字新建第一个。</div>'; return; }
    box.innerHTML = state.projects.map((p) => '<div class="list-item"><span><b>' + esc(p.name) + "</b>" + (p.active ? ' <span class="rating recommended">当前</span>' : "") + (p.archived ? ' <span class="rating caution">已归档</span>' : "") +
      '<br><span class="small-text">' + esc(p.description || "") + " · 参考图 " + p.counts.refs + " · 角色 " + p.counts.characters + " · 模板 " + p.counts.prompt_templates + " · 成片 " + p.counts.storyboards + " · 画廊标注 " + p.counts.gallery_items + "</span></span>" +
      '<span>' + (p.active ? "" : '<button class="btn small primary" data-pact="' + esc(p.id) + '">切换</button> ') +
      '<button class="btn small ghost" data-parch="' + esc(p.id) + '" data-arch="' + (p.archived ? "0" : "1") + '">' + (p.archived ? "取消归档" : "归档") + "</button> " +
      '<a class="btn small ghost" target="_blank" rel="noopener" href="/api/v2/projects/' + encodeURIComponent(p.id) + '/export">导出摘要</a> ' +
      '<button class="btn small ghost" data-pdel="' + esc(p.id) + '">删元数据</button></span></div>').join("");
    $$("[data-pact]", box).forEach((b) => b.addEventListener("click", () => switchProject(b.dataset.pact)));
    $$("[data-parch]", box).forEach((b) => b.addEventListener("click", async () => {
      try { await api("/api/v2/projects/" + encodeURIComponent(b.dataset.parch) + "/archive", { method: "POST", body: { archived: b.dataset.arch === "1" } }); loadProjects(); }
      catch (e) { toast(e.message, false); }
    }));
    $$("[data-pdel]", box).forEach((b) => b.addEventListener("click", async () => {
      if (!window.confirm("只删除这个项目的索引元数据，不会删除成品/工程/角色卡文件。确定吗？")) return;
      try { await api("/api/v2/projects/" + encodeURIComponent(b.dataset.pdel), { method: "DELETE" }); toast("已删除项目元数据"); loadProjects(); }
      catch (e) { toast(e.message, false); }
    }));
  }
  async function renderProjectDetail() {
    const det = $("#projDetail");
    const ed = $("#projEditor");
    if (!det || !ed) return;
    const pid = state.activeProjectId;
    if (!pid) { det.textContent = "还没有项目：左边新建一个，或在顶部下拉框切换。"; ed.style.display = "none"; return; }
    try {
      const p = await api("/api/v2/projects/" + encodeURIComponent(pid));
      det.innerHTML = "<b>" + esc(p.name) + "</b> · id " + esc(p.id) + (p.archived ? "（已归档）" : "") + "<br>" + esc(p.description || "") +
        "<br><span class='small-text'>已绑定角色：" + esc((p.character_ids || []).join("、") || "无") + " ｜ 成片工程：" + esc((p.storyboard_ids || []).join("、") || "无") + "</span>";
      ed.style.display = "block";
      $("#projEditName").value = p.name || "";
      $("#projEditDesc").value = p.description || "";
      const refs = $("#projRefs");
      refs.innerHTML = (p.refs || []).map((r) => '<div class="list-item"><span>' + esc(r.path) + " " + (r.note ? "· " + esc(r.note) : "") + '</span><button class="btn small ghost" data-projrefdel="' + esc(r.path) + '">移除</button></div>').join("") || '<div class="hint">还没有参考图。</div>';
      $$("[data-projrefdel]", refs).forEach((b) => b.addEventListener("click", async () => { await api("/api/v2/projects/" + encodeURIComponent(pid) + "/refs/remove", { method: "POST", body: { path: b.dataset.projrefdel } }); loadProjects(); }));
      const tpls = $("#projTpls");
      tpls.innerHTML = (p.prompt_templates || []).map((t) => '<div class="list-item"><span><b>' + esc(t.title) + "</b> · " + esc(t.text.slice(0, 80)) + '</span><span><button class="btn small ghost" data-projtpluse="' + esc(t.id) + '">填入生图</button> <button class="btn small ghost" data-projtpldel="' + esc(t.id) + '">删</button></span></div>').join("") || '<div class="hint">还没有项目模板。</div>';
      const tplById = (id) => (p.prompt_templates || []).find((t) => t.id === id);
      $$("[data-projtpluse]", tpls).forEach((b) => b.addEventListener("click", () => { const t = tplById(b.dataset.projtpluse); if (t) { $("#imgPrompt").value = t.text; switchTab("image"); toast("已填入项目模板：" + t.title); } }));
      $$("[data-projtpldel]", tpls).forEach((b) => b.addEventListener("click", async () => { await api("/api/v2/projects/" + encodeURIComponent(pid) + "/prompt-templates/remove", { method: "POST", body: { template_id: b.dataset.projtpldel } }); loadProjects(); }));
      const wcs = $("#projWcs");
      const wcKeys = Object.keys(p.wildcards || {});
      wcs.innerHTML = wcKeys.length ? "项目通配符：" + wcKeys.map((k) => '<span class="tag-chip" title="' + esc((p.wildcards[k] || []).join(" / ")) + '">{' + esc(k) + "}（" + (p.wildcards[k] || []).length + "）</span>").join(" ") : "项目通配符：还没有（也可以到 🧰 创作工具 管理全局词库）";
      const cs = $("#projCharSel");
      if (cs) {
        try { const cr = await api("/api/library/characters"); cs.innerHTML = (cr.items || []).map((c) => '<option value="' + esc(c.id) + '">' + esc(c.name) + "</option>").join("") || '<option value="">（先到创作工具建角色卡）</option>'; } catch (e) { /* ignore */ }
      }
      const ss = $("#projSbSel");
      if (ss) {
        try { const sr = await api("/api/v2/storyboard/projects"); ss.innerHTML = (sr.items || []).map((s) => '<option value="' + esc(s.id) + '">' + esc(s.title) + "（" + s.scene_count + " 镜）</option>").join("") || '<option value="">（还没有成片工程）</option>'; } catch (e) { /* ignore */ }
      }
    } catch (e) { det.textContent = "读取失败：" + e.message; ed.style.display = "none"; }
  }
  $("#projectSelect") && $("#projectSelect").addEventListener("change", () => {
    const pid = $("#projectSelect").value;
    if (pid) switchProject(pid); else loadProjects();
  });
  $("#btnProjCreate") && $("#btnProjCreate").addEventListener("click", async () => {
    const name = $("#projName").value.trim();
    if (!name) return toast("先填项目名", false);
    try {
      await api("/api/v2/projects", { method: "POST", body: { name, description: $("#projDesc").value.trim() } });
      $("#projName").value = ""; $("#projDesc").value = "";
      toast("已新建项目：" + name);
      loadProjects();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnProjSave") && $("#btnProjSave").addEventListener("click", async () => {
    if (!state.activeProjectId) return;
    try {
      await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId), { method: "PUT", body: { name: $("#projEditName").value.trim(), description: $("#projEditDesc").value.trim() } });
      toast("已保存项目信息"); loadProjects();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnProjRefAdd") && $("#btnProjRefAdd").addEventListener("click", async () => {
    if (!state.activeProjectId) return toast("先新建/选择一个项目", false);
    const path = $("#projRefPath").value.trim();
    if (!path) return toast("先填参考图路径", false);
    try {
      await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId) + "/refs", { method: "POST", body: { path, note: $("#projRefNote").value.trim() } });
      $("#projRefPath").value = ""; $("#projRefNote").value = "";
      loadProjects();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnProjCharBind") && $("#btnProjCharBind").addEventListener("click", async () => {
    if (!state.activeProjectId) return toast("先新建/选择一个项目", false);
    const cid = $("#projCharSel").value;
    if (!cid) return toast("没有可绑定的角色卡", false);
    try { await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId) + "/characters", { method: "POST", body: { character_id: cid } }); toast("已绑定角色卡"); loadProjects(); } catch (e) { toast(e.message, false); }
  });
  $("#btnProjSbBind") && $("#btnProjSbBind").addEventListener("click", async () => {
    if (!state.activeProjectId) return toast("先新建/选择一个项目", false);
    const sid = $("#projSbSel").value;
    if (!sid) return toast("没有可绑定的成片工程", false);
    try { await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId) + "/storyboards", { method: "POST", body: { storyboard_id: sid } }); toast("已绑定成片工程"); loadProjects(); } catch (e) { toast(e.message, false); }
  });
  $("#btnProjTplAdd") && $("#btnProjTplAdd").addEventListener("click", async () => {
    if (!state.activeProjectId) return toast("先新建/选择一个项目", false);
    const text = $("#projTplText").value.trim();
    if (!text) return toast("先填模板内容", false);
    try {
      await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId) + "/prompt-templates", { method: "POST", body: { title: $("#projTplTitle").value.trim(), text } });
      $("#projTplTitle").value = ""; $("#projTplText").value = "";
      toast("已添加项目模板"); loadProjects();
    } catch (e) { toast(e.message, false); }
  });
  $("#btnProjWcSave") && $("#btnProjWcSave").addEventListener("click", async () => {
    if (!state.activeProjectId) return toast("先新建/选择一个项目", false);
    const wcName = $("#projWcName").value.trim();
    if (!wcName) return toast("先填词库/变量名", false);
    const lines = $("#projWcLines").value.split(/\n/).map((x) => x.trim()).filter(Boolean);
    if (!lines.length) return toast("至少填一个候选项", false);
    try {
      const cur = await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId));
      const wc = Object.assign({}, cur.wildcards || {});
      wc[wcName] = lines;
      await api("/api/v2/projects/" + encodeURIComponent(state.activeProjectId), { method: "PUT", body: { wildcards: wc } });
      $("#projWcName").value = ""; $("#projWcLines").value = "";
      toast("已保存项目通配符 {" + wcName + "}"); loadProjects();
    } catch (e) { toast(e.message, false); }
  });

  // ================= v4.0：提示词通配符词库管理 =================
  async function loadWildcardLibs() {
    try {
      const r = await api("/api/v2/wildcards");
      state.wildcardLibs = r.items || [];
      if ($("#wildcardDir")) $("#wildcardDir").textContent = r.dir + (r.custom_dir ? "（+ 自定义目录 " + r.custom_dir + "）" : "");
      const box = $("#wcLibList");
      if (!box) return;
      box.innerHTML = state.wildcardLibs.map((l) => '<div class="list-item"><span><b>{' + esc(l.name) + "}</b> <span class=\"small-text\">" + l.count + " 条 · 例：" + esc((l.preview || []).join(" / ")) + "</span></span>" +
        '<span><button class="btn small ghost" data-wcedit="' + esc(l.name) + '">载入编辑</button> <button class="btn small ghost" data-wcdel="' + esc(l.name) + '">删除</button></span></div>').join("") || '<div class="hint">还没有词库：上面填名字和候选词（每行一个）点保存。</div>';
      $$("[data-wcedit]", box).forEach((b) => b.addEventListener("click", async () => {
        try {
          const r2 = await api("/api/v2/wildcards/" + encodeURIComponent(b.dataset.wcedit));
          $("#wcLibName").value = r2.name; $("#wcLibText").value = (r2.lines || []).join("\n");
        } catch (e) { toast(e.message, false); }
      }));
      $$("[data-wcdel]", box).forEach((b) => b.addEventListener("click", async () => {
        if (!window.confirm("删除词库 {" + b.dataset.wcdel + "}？（只删工作台数据目录里的 .txt）")) return;
        try { await api("/api/v2/wildcards/" + encodeURIComponent(b.dataset.wcdel), { method: "DELETE" }); toast("已删除词库"); loadWildcardLibs(); } catch (e) { toast(e.message, false); }
      }));
    } catch (e) { /* ignore */ }
  }
  $("#btnWcSave") && $("#btnWcSave").addEventListener("click", async () => {
    const name = $("#wcLibName").value.trim();
    const content = $("#wcLibText").value;
    if (!name) return toast("先填词库名", false);
    if (!content.trim()) return toast("候选词不能为空", false);
    try {
      const r = await api("/api/v2/wildcards", { method: "POST", body: { name, content } });
      toast("已保存词库 {" + r.item.name + "}（" + r.item.count + " 条）");
      $("#wcLibName").value = ""; $("#wcLibText").value = "";
      loadWildcardLibs();
    } catch (e) { toast(e.message, false); }
  });

  // ================= v4.0：配置与工程备份 / 恢复中心 =================
  async function loadBackups() {
    const box = $("#backupList");
    if (!box) return;
    try {
      const r = await api("/api/v2/backup/list");
      box.innerHTML = (r.items || []).map((b) => '<div class="list-item"><span><b>' + esc(b.name) + "</b> " + (b.secrets_included ? '<span class="rating too_big">含明文密钥·勿外发</span>' : '<span class="rating recommended">已脱敏</span>') + (b.valid ? "" : ' <span class="rating too_big">无效</span>') +
        '<br><span class="small-text">' + esc(b.created_str || "") + " · " + (b.files_count || 0) + " 个文件 · " + Math.round((b.size_bytes || 0) / 1024) + " KB" + (b.kind === "rollback" ? " · 回滚点" : "") + (b.note ? " · " + esc(b.note) : "") + (b.error ? " · ❌ " + esc(b.error) : "") + "</span></span>" +
        '<span><button class="btn small ghost" data-bver="' + esc(b.name) + '">校验</button> <button class="btn small" data-bres="' + esc(b.name) + '">恢复</button> <a class="btn small ghost" href="/api/v2/backup/download/' + encodeURIComponent(b.name) + '">下载</a></span></div>').join("") || '<div class="hint">暂无备份。点上面「创建脱敏备份」生成第一份。</div>';
      $$("[data-bver]", box).forEach((b) => b.addEventListener("click", () => verifyBackup(b.dataset.bver)));
      $$("[data-bres]", box).forEach((b) => b.addEventListener("click", () => restoreBackup(b.dataset.bres)));
    } catch (e) { box.innerHTML = '<div class="hint">读取备份列表失败：' + esc(e.message) + "</div>"; }
  }
  function showBackupResult(text) {
    const pre = $("#backupResult");
    if (!pre) return;
    pre.style.display = "block";
    pre.textContent = text;
  }
  async function createBackup(includeSecrets) {
    try {
      const body = { include_secrets: !!includeSecrets, note: ($("#backupNote") && $("#backupNote").value.trim()) || "" };
      if (includeSecrets) body.confirm_secrets = true;
      const r = await api("/api/v2/backup/create", { method: "POST", body });
      showBackupResult("✅ 已创建备份：" + r.name + "\n文件数：" + r.files + "　大小：" + Math.round(r.bytes / 1024) + " KB\nSHA-256：" + r.sha256 + "\n" + r.warning + (r.redacted_keys.length ? "\n已脱敏字段：" + r.redacted_keys.join("、") : ""));
      toast("备份已创建：" + r.name);
      loadBackups();
    } catch (e) { toast(e.message, false); }
  }
  async function verifyBackup(name) {
    try {
      const r = await api("/api/v2/backup/verify?name=" + encodeURIComponent(name));
      showBackupResult((r.ok ? "✅ 校验通过" : "❌ 校验失败") + "：" + name + "\n逐文件 SHA-256 复核：" + r.files_checked + " 个\n" + (r.errors || []).map((x) => "✗ " + x).join("\n") + ((r.warnings || []).length ? "\n" + r.warnings.map((x) => "⚠ " + x).join("\n") : ""));
      toast(r.ok ? "完整校验通过" : "校验失败", r.ok);
    } catch (e) { toast(e.message, false); }
  }
  async function restoreBackup(name) {
    try {
      const v = await api("/api/v2/backup/verify?name=" + encodeURIComponent(name));
      if (!v.ok) { showBackupResult("❌ 校验未通过，已拒绝恢复：\n" + (v.errors || []).join("\n")); return toast("完整性校验失败，未恢复", false); }
      if (!window.confirm("恢复 " + name + " 会覆盖当前的配置与数据文件（恢复前自动创建回滚点，可反悔）。确定恢复吗？")) return;
      const r = await api("/api/v2/backup/restore", { method: "POST", body: { name, confirm: true } });
      showBackupResult("✅ 已恢复 " + r.restored_count + " 个文件\n回滚点：" + r.rollback_point + "\n" + r.note + ((r.warnings || []).length ? "\n" + r.warnings.join("\n") : ""));
      toast("恢复完成（已自动创建回滚点）");
      state.config = await api("/api/config");
      syncVidStepsLock();
      loadBackups();
    } catch (e) { toast(e.message, false); }
  }
  $("#btnBackupCreate") && $("#btnBackupCreate").addEventListener("click", () => createBackup(false));
  $("#btnBackupCreateSecrets") && $("#btnBackupCreateSecrets").addEventListener("click", () => {
    if (!window.confirm("含明文密钥（HF Token / Civitai Key / 桥接 Token / 局域网密码哈希）的备份只适合本机保存，不要外发。确定继续吗？")) return;
    createBackup(true);
  });
  $("#btnBackupReload") && $("#btnBackupReload").addEventListener("click", loadBackups);

  // ================= v4.0：Ctrl+K 命令面板 & 快捷键 =================
  function runFreeVram() {
    api("/api/comfy/free", { method: "POST" }).then(() => toast("已调用 ComfyUI /free 释放显存")).catch(() => toast("当前没有连接到 ComfyUI，释放失败", false));
  }
  function openComfyNative() {
    const link = $("#linkComfyNative");
    const url = (link && link.href) || (state.status && state.status.comfy_url) || "";
    if (url) { window.open(url, "_blank", "noopener"); toast("已打开原版 ComfyUI 界面"); } else toast("还没配置 ComfyUI 地址", false);
  }
  function allPaletteCommands() {
    const cmds = [];
    $$("#tabs button").forEach((b) => {
      const label = (b.textContent || "").trim();
      cmds.push({ title: "跳转到：" + label, key: "页签", run: () => b.click() });
    });
    cmds.push({ title: state.mode === "advanced" ? "切换到新手模式" : "切换到进阶模式", key: "模式", run: () => { const b = $("#btnModeToggle"); if (b) b.click(); } });
    cmds.push({ title: "查看显存（/vram）", key: "命令", run: () => { switchTab("launcher"); pollStatus().then(() => toast("显存状态已刷新")); } });
    cmds.push({ title: "释放显存 /free（/free）", key: "命令", run: runFreeVram });
    cmds.push({ title: "打开原版 ComfyUI 界面", key: "命令", run: openComfyNative });
    cmds.push({ title: "运行环境医生", key: "命令", run: () => { switchTab("doctor"); runDoctor(); } });
    cmds.push({ title: "创建脱敏备份", key: "备份", run: () => { switchTab("settings"); createBackup(false); } });
    (state.projects || []).forEach((p) => cmds.push({ title: "切换项目：" + p.name + (p.archived ? "（已归档）" : ""), key: "项目", run: () => switchProject(p.id) }));
    (state.templates || []).forEach((t) => cmds.push({ title: "用模板生图：" + t.name, key: "模板", run: () => { switchTab("image"); selectStyle(t.id); } }));
    return cmds;
  }
  function buildPaletteItems(query) {
    const q = (query || "").trim();
    const base = allPaletteCommands();
    if (!q) return base;
    if (q.startsWith("/")) {
      const sp = q.slice(1).split(/\s+/);
      const cmd = (sp[0] || "").toLowerCase();
      const arg = sp.slice(1).join(" ").trim();
      if (cmd === "project" || cmd === "p") {
        return (state.projects || []).filter((p) => !arg || p.name.toLowerCase().includes(arg.toLowerCase())).map((p) => ({ title: "切换项目：" + p.name, key: "项目", run: () => switchProject(p.id) }));
      }
      const slash = [
        { k: "free", label: "释放显存 /free", run: runFreeVram },
        { k: "vram", label: "查看显存", run: () => { switchTab("launcher"); pollStatus().then(() => toast("显存状态已刷新")); } },
        { k: "comfy", label: "打开原版 ComfyUI 界面", run: openComfyNative },
        { k: "mode", label: "切换新手/进阶模式", run: () => { const b = $("#btnModeToggle"); if (b) b.click(); } },
        { k: "gallery", label: "在画廊搜索：「" + arg + "」", run: () => { switchTab("gallery"); setTimeout(() => { if ($("#galQuery")) { $("#galQuery").value = arg; loadGallery(1); } }, 40); } },
        { k: "lora", label: "在 LoRA 库搜索：「" + arg + "」", run: () => { switchTab("loras"); setTimeout(async () => { try { await scanLoras(); } catch (e) { /* ignore */ } if ($("#loraQuery")) { $("#loraQuery").value = arg; renderLoraGrid(); } }, 40); } },
        { k: "template", label: "用模板生图：「" + arg + "」", run: () => { const t = (state.templates || []).find((x) => x.id === arg || (x.name || "").includes(arg)); if (!t) return toast("没有匹配的模板", false); switchTab("image"); selectStyle(t.id); } },
      ];
      return slash.filter((s) => !cmd || s.k.startsWith(cmd)).map((s) => ({ title: s.label, key: "/" + s.k, run: s.run }));
    }
    const ql = q.toLowerCase();
    const hits = base.filter((c) => (c.title + " " + c.key).toLowerCase().includes(ql));
    hits.push({ title: "在画廊搜索「" + q + "」", key: "搜索", run: () => { switchTab("gallery"); setTimeout(() => { if ($("#galQuery")) { $("#galQuery").value = q; loadGallery(1); } }, 40); } });
    hits.push({ title: "在 LoRA 库搜索「" + q + "」", key: "搜索", run: () => { switchTab("loras"); setTimeout(async () => { try { await scanLoras(); } catch (e) { /* ignore */ } if ($("#loraQuery")) { $("#loraQuery").value = q; renderLoraGrid(); } }, 40); } });
    return hits;
  }
  function paintPalette() {
    const box = $("#paletteList");
    if (!box) return;
    box.innerHTML = state.paletteItems.length ? state.paletteItems.map((it, i) => '<button class="palette-item' + (i === state.paletteSel ? " sel" : "") + '" data-pi="' + i + '"><span>' + esc(it.title) + '</span><span class="pk">' + esc(it.key || "") + "</span></button>").join("") : '<div class="hint" style="padding:8px">没有匹配的命令。可以输入页签名、项目名、模板名，或 /free /vram /comfy /mode /gallery 关键词 /lora 关键词。</div>';
    $$(".palette-item", box).forEach((b) => {
      b.addEventListener("mouseenter", () => { state.paletteSel = Number(b.dataset.pi); paintPalette(); });
      b.addEventListener("click", () => runPalette(Number(b.dataset.pi)));
    });
  }
  function renderPalette(query) {
    state.paletteItems = buildPaletteItems(query).slice(0, 40);
    state.paletteSel = 0;
    paintPalette();
  }
  function openPalette() {
    const m = $("#palette");
    if (!m) return;
    m.classList.add("on");
    const inp = $("#paletteInput");
    if (inp) inp.value = "";
    renderPalette("");
    setTimeout(() => { if (inp) inp.focus(); }, 10);
  }
  function closePalette() { const m = $("#palette"); if (m) m.classList.remove("on"); }
  function runPalette(i) {
    const it = state.paletteItems[i];
    closePalette();
    if (it && typeof it.run === "function") { try { it.run(); } catch (e) { toast(e.message, false); } }
  }
  $("#paletteInput") && $("#paletteInput").addEventListener("input", () => renderPalette($("#paletteInput").value));
  $("#paletteInput") && $("#paletteInput").addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); state.paletteSel = Math.min(state.paletteItems.length - 1, state.paletteSel + 1); paintPalette(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); state.paletteSel = Math.max(0, state.paletteSel - 1); paintPalette(); }
    else if (e.key === "Enter") { e.preventDefault(); runPalette(state.paletteSel); }
    else if (e.key === "Escape") { e.preventDefault(); closePalette(); }
  });
  $("#palette") && $("#palette").addEventListener("click", (e) => { if (e.target && e.target.id === "palette") closePalette(); });
  $("#btnPalette") && $("#btnPalette").addEventListener("click", openPalette);
  function isTypingContext(el) { const t = el && el.tagName; return t === "INPUT" || t === "TEXTAREA" || t === "SELECT" || (el && el.isContentEditable); }
  document.addEventListener("keydown", (e) => {
    // Ctrl+K / ⌘K：任何时候都能开关命令面板（preventDefault 所以不会往文本框里打出字符）
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === "k" || e.key === "K")) {
      e.preventDefault();
      const m = $("#palette");
      if (m && m.classList.contains("on")) closePalette(); else openPalette();
      return;
    }
    // Esc：关闭命令面板 / 弹窗；在文本框里不抢 Esc（不干扰输入）
    if (e.key === "Escape") {
      const m = $("#palette");
      if (m && m.classList.contains("on")) { closePalette(); return; }
      const wiz = $("#wizard");
      if (wiz && wiz.classList.contains("on") && !isTypingContext(e.target)) wiz.classList.remove("on");
    }
  });

  // ---------------- 启动 ----------------
  (async function init() {
    try {
      state.config = await api("/api/config");
      syncVidStepsLock();
      await loadTemplates();
      fillQueueStyles();
      fillSbStyles();
      renderLoraStack();
      await pollStatus();
      await refreshLogs();
      await loadMode();
      await loadStats();
      await loadMaskBackends();
      await loadProjects();
    } catch (e) {
      toast("连接后端失败：" + e.message, false);
    }
    setInterval(pollStatus, 3000);
  })();
})();
