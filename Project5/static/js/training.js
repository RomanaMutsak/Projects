/* Вкладка «Навчання»: дані → алгоритм і гіперпараметри → навчання → метрики → журнал експериментів.
   Працює через REST API: /train/options, /data/upload, /data/preview, /train, /models, /models/activate. */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const css = (...names) => {
    const st = getComputedStyle(document.documentElement);
    for (const n of names) { const v = st.getPropertyValue(n).trim(); if (v) return v; }
    return "";
  };
  const nf = (d) => new Intl.NumberFormat("uk-UA", { minimumFractionDigits: d, maximumFractionDigits: d });
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const S = {
    opt: null, dataset: "builtin", algo: null, preview: null, result: null, runs: null,
    compareMetric: null, charts: {}, inited: false, busy: false, pendingAppend: null,
  };

  // ------------------------------------------------------------------ утиліти
  function colors() {
    return {
      ink: css("--ink"), muted: css("--muted", "--ink-3", "--ink-2"), grid: css("--grid", "--line"),
      accent: css("--accent", "--s1"), s2: css("--s2"), s3: css("--s3"), neg: css("--neg", "--bad"),
      neutral: css("--neutral-bar"), surface: css("--surface"),
    };
  }
  function toast(msg) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("is-on", "show");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => el.classList.remove("is-on", "show"), 2600);
  }
  async function api(path, opts) {
    const r = await fetch(path, opts);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { details: j.details || [] });
    return j;
  }
  const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  function metricInfo(key) { return (S.opt.metrics || []).find((m) => m.key === key) || { key, label: key }; }
  function fmt(key, v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const info = metricInfo(key);
    if (info.money) return `${nf(0).format(v)}${S.opt.currency ? " " + S.opt.currency : ""}`;
    if (/%/.test(key)) return `${nf(2).format(v)}%`;
    if (Math.abs(v) >= 1000) return nf(0).format(v);
    if (Number.isInteger(v)) return nf(0).format(v);
    return nf(Math.abs(v) < 10 ? 3 : 2).format(v);
  }
  function shortMoney(v) {
    if (!S.opt.currency) return nf(Math.abs(v) >= 100 ? 0 : 1).format(v);
    return `${nf(1).format(v / 1e6)} млн`;
  }
  function errBox(el, err) {
    el.hidden = false;
    el.innerHTML = `<b>${esc(err.message)}</b>${(err.details || []).length ? `<ul>${err.details.map((d) => `<li>${esc(d)}</li>`).join("")}</ul>` : ""}`;
  }

  function chart(id, config) {
    if (S.charts[id]) S.charts[id].destroy();
    const c = colors();
    config.options = config.options || {};
    config.options.maintainAspectRatio = false;
    config.options.animation = { duration: 600, easing: "easeOutQuart" };
    config.options.plugins = Object.assign({
      legend: { labels: { color: c.muted, usePointStyle: true, boxWidth: 8, boxHeight: 8 } },
      tooltip: { backgroundColor: c.ink, titleColor: c.surface, bodyColor: c.surface, padding: 10, cornerRadius: 8 },
    }, config.options.plugins || {});
    S.charts[id] = new Chart(document.getElementById(id), config);
    return S.charts[id];
  }
  const ax = (title, extra = {}) => ({
    grid: { color: colors().grid }, border: { display: false }, ticks: { color: colors().muted },
    title: title ? { display: true, text: title, color: colors().muted } : undefined, ...extra,
  });

  // ------------------------------------------------------------------ 1. дані
  function renderDatasetSelect() {
    const sel = $("#trDataset");
    if (!sel) return;
    sel.innerHTML = S.opt.datasets.map((d) => `<option value="${esc(d.id)}">${esc(d.name)}</option>`).join("");
    sel.value = S.dataset;
  }

  async function loadPreview(id) {
    const box = $("#trDataErr"); box.hidden = true;
    try {
      S.preview = await api(`/data/preview?dataset_id=${encodeURIComponent(id)}`);
      S.dataset = id;
      renderPreview();
    } catch (e) { errBox(box, e); }
  }

  function renderPreview() {
    const p = S.preview;
    if (!p) return;
    $("#trPreview").hidden = false;
    const t = p.target;
    const missing = p.columns.reduce((a, c) => a + c.missing, 0);
    const k = (label, value, sub = "") => `<div class="tr-kpi"><span>${label}</span><b>${value}</b>${sub ? `<small>${sub}</small>` : ""}</div>`;
    const tsum = t.kind === "numeric"
      ? k(`${esc(t.label)}: медіана`, shortMoney(t.summary["50%"]), `від ${shortMoney(t.summary.min)} до ${shortMoney(t.summary.max)}`)
      : k(`${esc(t.label)}: частка «1»`, `${nf(1).format(t.summary.positive_rate * 100)}%`, `${nf(0).format(t.summary.positive)} з ${nf(0).format(p.n_rows)}`);
    $("#trPrevKpis").innerHTML = [
      k("Рядків", nf(0).format(p.n_rows), esc(p.name)),
      k("Колонок", nf(0).format(p.n_cols), p.columns.map((c) => c.name).slice(0, 4).join(", ") + "…"),
      k("Пропусків", nf(0).format(missing), missing ? "будуть оброблені" : "немає"),
      tsum,
    ].join("");
    $("#trPrevWarn").innerHTML = (p.warnings || []).map((w) => `<div class="tr-warn">⚠ ${esc(w)}</div>`).join("");
    $("#trPrevTable").innerHTML = `<thead><tr>${p.head_columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
      <tbody>${p.head.map((r) => `<tr>${r.map((v) => `<td>${esc(v === null ? "—" : typeof v === "number" ? nf(Number.isInteger(v) ? 0 : 2).format(v) : v)}</td>`).join("")}</tr>`).join("")}</tbody>`;
    const c = colors();
    if (t.hist) {
      chart("trTargetChart", {
        type: "bar",
        data: { labels: t.hist.edges.slice(0, -1).map((e) => shortMoney(e)), datasets: [{ data: t.hist.counts, backgroundColor: c.accent, borderRadius: 3 }] },
        options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (i) => `від ${i[0].label}`, label: (i) => ` ${i.raw}` } } },
          scales: { x: ax("", { grid: { display: false }, ticks: { color: c.muted, maxRotation: 0, autoSkip: true, maxTicksLimit: 6 } }), y: ax("кількість") } },
      });
    } else if (t.counts) {
      chart("trTargetChart", {
        type: "bar",
        data: { labels: t.counts.labels, datasets: [{ data: t.counts.values, backgroundColor: [c.s3 || c.accent, c.neg], borderRadius: 4 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: ax("", { grid: { display: false } }), y: ax("кількість") } },
      });
    }
    $("#trTargetTitle").textContent = t.chart_title || `Розподіл цілі: ${t.label}`;
    const appendBtn = $("#trAppendBtn");
    if (appendBtn) appendBtn.hidden = !S.pendingAppend;
  }

  async function upload(file) {
    const box = $("#trDataErr"); box.hidden = true;
    if (!file) return;
    const fd = new FormData(); fd.append("file", file);
    $("#trDrop").classList.add("is-busy");
    try {
      const p = await api("/data/upload", { method: "POST", body: fd });
      S.preview = p;
      if (S.opt.upload.mode === "append") {
        S.pendingAppend = p.upload_id;
      } else {
        S.dataset = p.dataset_id;
        S.opt = await api("/train/options");
        renderDatasetSelect();
      }
      renderPreview();
      toast(`Файл перевірено: ${nf(0).format(p.n_rows)} рядків`);
    } catch (e) { errBox(box, e); }
    finally { $("#trDrop").classList.remove("is-busy"); $("#trFile").value = ""; }
  }

  async function appendUploaded() {
    const box = $("#trDataErr"); box.hidden = true;
    try {
      const r = await post("/data/append", { upload_id: S.pendingAppend });
      S.pendingAppend = null;
      toast(`Додано ${nf(0).format(r.added_rows)} рядків; прогноз тепер з ${r.forecast_start}`);
      document.dispatchEvent(new CustomEvent("data-appended"));
      await loadPreview("builtin");
    } catch (e) { errBox(box, e); }
  }

  // ------------------------------------------------------------------ 2. алгоритм
  function renderAlgos() {
    $("#trAlgos").innerHTML = S.opt.algorithms.map((a) =>
      `<button type="button" data-algo="${a.key}" class="${a.key === S.algo ? "is-active" : ""}">${esc(a.label)}</button>`).join("");
    $$("#trAlgos button").forEach((b) => b.addEventListener("click", () => { S.algo = b.dataset.algo; renderAlgos(); renderParams(); }));
  }
  function renderParams() {
    const a = S.opt.algorithms.find((x) => x.key === S.algo);
    $("#trAlgoNote").textContent = a.note || "";
    $("#trParams").innerHTML = a.params.map((p) => `
      <label class="tr-param">
        <span>${esc(p.label)}</span>
        <input type="number" data-key="${p.key}" value="${p.default}" min="${p.min}" max="${p.max}" step="${p.step}" inputmode="decimal">
        <small>${p.min} – ${p.max}${p.type === "int" ? ", ціле" : ""}</small>
      </label>`).join("");
    const es = $("#trEarly");
    es.closest("label").hidden = !a.early_stopping;
    if (S.opt.early_stopping_label) $("#trEarlyText").textContent = S.opt.early_stopping_label;
    if (!a.early_stopping) es.checked = false;
  }

  function collectParams() {
    const out = {};
    $$("#trParams input").forEach((i) => { out[i.dataset.key] = i.value === "" ? null : Number(i.value); });
    return out;
  }

  async function train() {
    if (S.busy) return;
    const box = $("#trTrainErr"); box.hidden = true;
    const btn = $("#trTrainBtn"), status = $("#trStatus");
    S.busy = true; btn.disabled = true; btn.classList.add("is-busy");
    const t0 = performance.now();
    const tick = setInterval(() => { status.textContent = `Навчання… ${nf(0).format((performance.now() - t0) / 1000)} с`; }, 250);
    try {
      let r = await post("/train", { dataset_id: S.dataset, algorithm: S.algo, params: collectParams(), early_stopping: $("#trEarly").checked });
      if (r.job_id) r = await poll(r.job_id, status, t0);
      S.result = r;
      renderResult();
      await loadRuns();
      status.textContent = `Готово за ${nf(1).format(r.duration_s)} с`;
      toast(`Модель навчено: ${r.algorithm_label}`);
      $("#trResult").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { errBox(box, e); status.textContent = ""; }
    finally { clearInterval(tick); S.busy = false; btn.disabled = false; btn.classList.remove("is-busy"); }
  }

  async function poll(jobId, status, t0) {
    for (;;) {
      await new Promise((res) => setTimeout(res, 1500));
      const j = await api(`/train/jobs/${jobId}`);
      if (j.status === "done") return j.result;
      if (j.status === "error") throw Object.assign(new Error(j.error || "Помилка навчання"), { details: j.details || [] });
      status.textContent = `${j.stage || "Навчання"}… ${nf(0).format((performance.now() - t0) / 1000)} с`;
    }
  }

  // ------------------------------------------------------------------ 3. результат
  function metricsTable(m) {
    const keys = S.opt.metrics.map((x) => x.key).filter((k) => [m.train, m.cv, m.test].some((s) => s && s[k] !== undefined));
    const cols = [["train", "Train"], ["cv", S.opt.cv_label || "Крос-валідація"], ["test", "Тест"]].filter(([k]) => m[k]);
    return `<thead><tr><th>Метрика</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join("")}</tr></thead>
      <tbody>${keys.map((k) => `<tr><td>${esc(metricInfo(k).label)}${metricInfo(k).better ? ` <small class="tr-muted">${{ low: "↓ краще", high: "↑ краще", zero: "ближче до 0" }[metricInfo(k).better]}</small>` : ""}</td>
        ${cols.map(([c]) => `<td class="num">${fmt(k, m[c] && m[c][k])}${c === "cv" && m.cv && m.cv[k + " std"] !== undefined ? ` <small class="tr-muted">± ${fmt(k, m.cv[k + " std"])}</small>` : ""}</td>`).join("")}</tr>`).join("")}</tbody>`;
  }

  function renderResult() {
    const r = S.result;
    if (!r) return;
    $("#trResult").hidden = false;
    $("#trResTitle").textContent = `${r.algorithm_label} · ${r.run_id}`;
    const ps = Object.entries(r.params || {}).map(([k, v]) => `${k}=${v}`).join(", ");
    $("#trResSub").textContent = `Дані: ${r.dataset.name} · train ${r.split.train} / тест ${r.split.test} · ${r.split.cv}` +
      (r.best_iteration ? ` · рання зупинка: ${r.best_iteration} дерев` : "") + (ps ? ` · ${ps}` : "");
    const keyMetrics = S.opt.metrics.filter((x) => x.kpi !== false).slice(0, 4);
    $("#trResKpis").innerHTML = keyMetrics.map((x) =>
      `<div class="tr-kpi"><span>${esc(x.label)} (тест)</span><b>${fmt(x.key, r.metrics.test[x.key])}</b><small>${r.metrics.cv ? `CV: ${fmt(x.key, r.metrics.cv[x.key])} · ` : ""}train: ${fmt(x.key, r.metrics.train ? r.metrics.train[x.key] : null)}</small></div>`).join("");
    $("#trResTable").innerHTML = metricsTable(r.metrics);
    $("#trOverfit").textContent = r.overfit_note || "";
    $("#trExtra").innerHTML = (r.extra || []).map((e) => `<div class="tr-kv"><span>${esc(e.label)}</span><b>${esc(e.value)}</b></div>`).join("");
    const holder = $("#trResCharts");
    Object.keys(S.charts).filter((k) => k.startsWith("trRc")).forEach((k) => { S.charts[k].destroy(); delete S.charts[k]; });
    holder.innerHTML = (r.charts || []).map((c, i) => `
      <div class="card tr-card tr-chart"><div class="tr-head"><div><h3>${esc(c.title)}</h3><p>${esc(c.subtitle || "")}</p></div></div>
      ${c.type === "confusion" ? `<div class="tr-cm" id="trRc${i}"></div>` : `<div class="chart-box"><canvas id="trRc${i}"></canvas></div>`}</div>`).join("");
    (r.charts || []).forEach((c, i) => drawSpec(`trRc${i}`, c));
    const act = $("#trActivate");
    act.disabled = r.activatable === false || S.runs?.active === r.run_id;
    act.textContent = S.runs?.active === r.run_id ? "Ця модель активна" : "Зробити активною в сервісі";
    act.title = r.activatable === false ? (r.activatable_note || "") : "";
    $("#trActNote").textContent = r.activatable === false ? r.activatable_note || "" : "Після активації калькулятор / прогноз використовуватиме цю версію моделі.";
  }

  function drawSpec(id, c) {
    const col = colors();
    if (c.type === "confusion") {
      const m = c.matrix;
      $(`#${id}`).innerHTML = `
        <div class="tr-cm__grid">
          <div></div><div class="tr-cm__h">Прогноз: 0</div><div class="tr-cm__h">Прогноз: 1</div>
          <div class="tr-cm__h">Факт: 0</div><div class="tr-cm__c ok"><b>${m.tn}</b><small>TN</small></div><div class="tr-cm__c bad"><b>${m.fp}</b><small>FP</small></div>
          <div class="tr-cm__h">Факт: 1</div><div class="tr-cm__c bad"><b>${m.fn}</b><small>FN</small></div><div class="tr-cm__c ok"><b>${m.tp}</b><small>TP</small></div>
        </div>`;
      return;
    }
    if (c.type === "scatter") {
      const ds = c.series.map((s, i) => ({
        label: s.name, data: s.points.map(([x, y]) => ({ x, y })), pointRadius: s.faint ? 2 : 3.5,
        backgroundColor: s.faint ? col.neutral : col.accent, order: s.faint ? 2 : 1,
      }));
      if (c.diagonal) ds.push({ type: "line", label: "ідеал", data: [{ x: c.diagonal[0], y: c.diagonal[0] }, { x: c.diagonal[1], y: c.diagonal[1] }], borderColor: col.muted, borderDash: [5, 4], pointRadius: 0, borderWidth: 1.2 });
      const tick = c.money ? { callback: (v) => shortMoney(v), color: col.muted } : { color: col.muted };
      chart(id, { type: "scatter", data: { datasets: ds }, options: { scales: { x: ax(c.x_label, { ticks: tick }), y: ax(c.y_label, { ticks: tick }) } } });
      return;
    }
    if (c.type === "xy") {
      const pal = [col.accent, col.muted, col.s2];
      chart(id, { type: "scatter", data: { datasets: c.series.map((s, i) => ({
          label: s.name, data: s.points.map(([x, y]) => ({ x, y })), showLine: true, pointRadius: 0, borderWidth: s.dashed ? 1.2 : 2.2,
          borderColor: pal[i % pal.length], backgroundColor: pal[i % pal.length], borderDash: s.dashed ? [5, 4] : [] })) },
        options: { scales: { x: ax(c.x_label, { min: 0, max: 1 }), y: ax(c.y_label, { min: 0, max: 1 }) } } });
      return;
    }
    if (c.type === "bar" && c.stacked) {
      const pal = [col.accent, col.neg, col.s2];
      chart(id, { type: "bar", data: { labels: c.labels, datasets: c.stacked.map((s, i) => ({ label: s.name, data: s.values, backgroundColor: pal[i % pal.length], borderRadius: 3 })) },
        options: { scales: { x: ax(c.x_label, { stacked: true, grid: { display: false }, ticks: { color: col.muted, maxRotation: 0, autoSkip: true } }), y: ax(c.y_label, { stacked: true }) } } });
      return;
    }
    if (c.type === "bar") {
      chart(id, { type: "bar", data: { labels: c.labels, datasets: [{ data: c.values, backgroundColor: c.colors || col.accent, borderRadius: 3 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: ax(c.x_label, { grid: { display: false }, ticks: { color: col.muted, maxRotation: 0, autoSkip: true } }), y: ax(c.y_label) } } });
      return;
    }
    if (c.type === "line") {
      const palette = [col.muted, col.accent, col.s2, col.s3];
      chart(id, {
        type: "line",
        data: { labels: c.labels, datasets: c.series.map((s, i) => ({ label: s.name, data: s.values, borderColor: palette[i % palette.length], backgroundColor: palette[i % palette.length], borderWidth: i === 1 ? 2.2 : 1.5, pointRadius: 0, borderDash: s.dashed ? [5, 4] : [], tension: 0.15 })) },
        options: { interaction: { mode: "index", intersect: false }, scales: { x: ax(c.x_label, { grid: { display: false }, ticks: { color: col.muted, maxTicksLimit: 8, maxRotation: 0 } }), y: ax(c.y_label) } },
      });
    }
  }

  // ------------------------------------------------------------------ 4. журнал експериментів
  async function loadRuns() {
    S.runs = await api("/models");
    renderRuns();
  }

  function renderRuns() {
    const R = S.runs;
    const key = S.compareMetric || S.opt.primary_metric;
    $("#trCmpSel").innerHTML = S.opt.metrics.filter((m) => m.compare !== false).map((m) => `<button type="button" data-key="${esc(m.key)}" class="${m.key === key ? "is-active" : ""}">${esc(m.label)}</button>`).join("");
    $$("#trCmpSel button").forEach((b) => b.addEventListener("click", () => { S.compareMetric = b.dataset.key; renderRuns(); }));
    const rows = [{ ...R.default, algorithm_label: R.default.name, created_at: R.default.trained_at, metrics: { test: R.default.metrics_test, cv: R.default.metrics_cv || {} }, dataset: { name: R.default.dataset || "вбудований датасет" }, isDefault: true }, ...R.runs];
    $("#trRunsEmpty").hidden = R.runs.length > 0;
    const col = colors();
    const last = rows.slice(0, 1).concat(R.runs.slice(0, 11).reverse());
    chart("trCmpChart", {
      type: "bar",
      data: {
        labels: last.map((r) => (r.isDefault ? "ноутбук" : `${r.run_id.slice(9, 15)} ${r.algorithm_label.split(" ")[0]}`)),
        datasets: [{ data: last.map((r) => r.metrics.test[key] ?? null), borderRadius: 4,
          backgroundColor: last.map((r) => ((r.isDefault ? "default" : r.run_id) === R.active ? col.accent : r.isDefault ? col.neutral : col.s3 || col.accent)) }],
      },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (i) => last[i[0].dataIndex].algorithm_label, label: (i) => ` ${metricInfo(key).label} (тест): ${fmt(key, i.raw)}` } } },
        scales: { x: ax("", { grid: { display: false }, ticks: { color: col.muted, maxRotation: 0, autoSkip: true } }), y: ax(`${metricInfo(key).label}, тест`, { beginAtZero: true }) } },
    });
    const show = S.opt.metrics.filter((m) => m.table !== false).slice(0, 4);
    $("#trRuns").innerHTML = `<thead><tr><th>Версія</th><th>Алгоритм і параметри</th><th>Дані</th>${show.map((m) => `<th class="num">${esc(m.label)}<br><small>CV / тест</small></th>`).join("")}<th class="num">Час</th><th></th></tr></thead>
      <tbody>${rows.map((r) => {
        const id = r.isDefault ? "default" : r.run_id;
        const isAct = id === R.active;
        const params = r.isDefault ? "навчена в ноутбуці" : Object.entries(r.params || {}).map(([k, v]) => `${k}=${v}`).join(", ") + (r.best_iteration ? `, рання зупинка → ${r.best_iteration}` : "");
        return `<tr class="${isAct ? "is-active" : ""}">
          <td><b>${r.isDefault ? "ноутбук" : esc(r.run_id)}</b><br><small class="tr-muted">${esc((r.created_at || "").replace("T", " "))}</small></td>
          <td>${esc(r.algorithm_label)}<br><small class="tr-muted">${esc(params)}</small></td>
          <td><small>${esc(r.dataset?.name || "—")}</small></td>
          ${show.map((m) => `<td class="num">${fmt(m.key, r.metrics.cv?.[m.key])} / <b>${fmt(m.key, r.metrics.test?.[m.key])}</b></td>`).join("")}
          <td class="num">${r.duration_s !== undefined ? nf(1).format(r.duration_s) + " с" : "—"}</td>
          <td>${isAct ? `<span class="tr-badge">активна</span>` : r.activatable === false ? `<small class="tr-muted">лише для порівняння</small>` : `<button type="button" class="tr-btn tr-btn--ghost tr-act" data-id="${esc(id)}">Активувати</button>`}
              ${r.isDefault ? "" : `<button type="button" class="tr-btn tr-btn--ghost tr-open" data-id="${esc(id)}">Деталі</button>`}</td>
        </tr>`;
      }).join("")}</tbody>`;
    $$(".tr-act").forEach((b) => b.addEventListener("click", () => activate(b.dataset.id)));
    $$(".tr-open").forEach((b) => b.addEventListener("click", async () => {
      S.result = await api(`/models/${b.dataset.id}`);
      renderResult();
      $("#trResult").scrollIntoView({ behavior: "smooth", block: "start" });
    }));
    const chip = $("#trActiveChip");
    const act = rows.find((r) => (r.isDefault ? "default" : r.run_id) === R.active);
    if (chip && act) chip.textContent = `Активна модель: ${act.isDefault ? R.default.name : act.algorithm_label + " · " + act.run_id}`;
  }

  async function activate(id) {
    try {
      await post("/models/activate", { run_id: id });
      await loadRuns();
      if (S.result) renderResult();
      toast(id === "default" ? "Повернуто модель з ноутбука" : `Активовано версію ${id}`);
      document.dispatchEvent(new CustomEvent("model-activated", { detail: { run_id: id } }));
      try { const h = await api("/health"); const chip = $("#model-chip"); if (chip) chip.textContent = h.model; } catch (e) { /* не критично */ }
    } catch (e) { toast(`Помилка: ${e.message}`); }
  }

  // ------------------------------------------------------------------ старт
  async function init() {
    if (S.inited || !$("#tab-train")) return;
    S.inited = true;
    try {
      S.opt = await api("/train/options");
    } catch (e) { errBox($("#trDataErr"), e); return; }
    S.algo = S.opt.default_algorithm || S.opt.algorithms[0].key;
    $("#trValidation").textContent = S.opt.validation;
    $("#trUploadHint").innerHTML = S.opt.upload.hint || `CSV з колонками: <code>${S.opt.upload.required_columns.map(esc).join(", ")}</code> · до ${S.opt.upload.max_mb} МБ`;
    const dsRow = $("#trDatasetRow");
    if (dsRow) dsRow.hidden = S.opt.upload.mode === "append";
    renderDatasetSelect();
    renderAlgos(); renderParams();
    $("#trDataset")?.addEventListener("change", (e) => loadPreview(e.target.value));
    $("#trFile").addEventListener("change", (e) => upload(e.target.files[0]));
    const drop = $("#trDrop");
    ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("is-over")));
    drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); });
    $("#trAppendBtn")?.addEventListener("click", appendUploaded);
    $("#trTrainBtn").addEventListener("click", train);
    $("#trActivate").addEventListener("click", () => S.result && activate(S.result.run_id));
    $("#trDefaultBtn").addEventListener("click", () => activate("default"));
    await loadPreview("builtin");
    await loadRuns();
  }

  function rerender() {
    if (!S.inited) return;
    Object.values(S.charts).forEach((c) => c.destroy());
    S.charts = {};
    renderPreview();
    if (S.result) renderResult();
    if (S.runs) renderRuns();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const tabBtn = document.querySelector('[data-tab="train"]');
    tabBtn?.addEventListener("click", init);
    const panel = $("#tab-train");
    const visible = () => panel && (panel.classList.contains("is-active") || panel.classList.contains("active")) && !panel.hidden;
    if (visible()) init();
    else if (panel) new MutationObserver(() => { if (visible()) init(); }).observe(panel, { attributes: true, attributeFilter: ["class", "hidden"] });
    new MutationObserver(rerender).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender);
  });
})();
