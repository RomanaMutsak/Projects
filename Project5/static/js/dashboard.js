/* Дашборд оцінки ризику серцевих захворювань. */
(() => {
  "use strict";

  // ---------------------------------------------------------------- довідники
  const LABELS = {
    Age: "Вік", Sex: "Стать", ChestPainType: "Тип болю в грудях", RestingBP: "Тиск у спокої",
    Cholesterol: "Холестерин", FastingBS: "Цукор натще > 120", RestingECG: "ЕКГ у спокої", MaxHR: "Макс. ЧСС",
    ExerciseAngina: "Стенокардія при навантаженні", Oldpeak: "Депресія ST (Oldpeak)", ST_Slope: "Нахил ST",
    risk_score: "Комбінований індекс ризику", chol_missing: "Холестерин не виміряно", Sex_M: "Стать: чоловіча",
    ExerciseAngina_Y: "Стенокардія при навантаженні", bp_category: "Категорія тиску", chol_category: "Категорія холестерину",
    hr_pct_max: "% від вікової макс. ЧСС",
    ChestPainType_ASY: "Біль: безсимптомний", ChestPainType_NAP: "Біль: неангінальний",
    ChestPainType_ATA: "Біль: атипова стенокардія", ChestPainType_TA: "Біль: типова стенокардія",
    RestingECG_Normal: "ЕКГ: норма", RestingECG_ST: "ЕКГ: зміни ST-T", RestingECG_LVH: "ЕКГ: гіпертрофія ЛШ",
    ST_Slope_Up: "Нахил ST: висхідний", ST_Slope_Flat: "Нахил ST: плаский", ST_Slope_Down: "Нахил ST: спадний",
  };
  const VALUES = {
    Sex: { M: "Чоловіча", F: "Жіноча" },
    ChestPainType: { ASY: "Безсимптомний", NAP: "Неангінальний", ATA: "Атипова стенокардія", TA: "Типова стенокардія" },
    RestingECG: { Normal: "Норма", ST: "Зміни ST-T", LVH: "Гіпертрофія ЛШ" },
    ExerciseAngina: { Y: "Так", N: "Ні" },
    ST_Slope: { Up: "Висхідний", Flat: "Плаский", Down: "Спадний" },
    FastingBS: { 1: "Так", 0: "Ні" },
  };
  const UNITS = { Age: "років", RestingBP: "мм рт. ст.", Cholesterol: "мг/дл", MaxHR: "уд/хв", Oldpeak: "мм" };
  const PRESETS = {
    low: { Age: 38, Sex: "F", ChestPainType: "ATA", RestingBP: 118, Cholesterol: 190, FastingBS: 0,
      RestingECG: "Normal", MaxHR: 172, ExerciseAngina: "N", Oldpeak: 0, ST_Slope: "Up" },
    mid: { Age: 54, Sex: "M", ChestPainType: "NAP", RestingBP: 135, Cholesterol: 240, FastingBS: 0,
      RestingECG: "Normal", MaxHR: 145, ExerciseAngina: "N", Oldpeak: 1, ST_Slope: "Flat" },
    high: { Age: 63, Sex: "M", ChestPainType: "ASY", RestingBP: 150, Cholesterol: 280, FastingBS: 1,
      RestingECG: "ST", MaxHR: 112, ExerciseAngina: "Y", Oldpeak: 2.5, ST_Slope: "Flat" },
  };
  const NUM_FIELDS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"];
  const CAT_FIELDS = ["Sex", "ChestPainType", "ST_Slope", "RestingECG"];

  const state = {
    p: { ...PRESETS.mid }, cholUnknown: false, risk: null, whatif: null, dash: null,
    num: "Age", cat: "ChestPainType", metric: "cv:CV ROC-AUC", shapView: "grouped", hist: "Age", rate: "ChestPainType",
    scenarios: [], charts: {}, built: new Set(), shown: 0, seq: 0,
  };

  // ---------------------------------------------------------------- утиліти
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const nf = (d) => new Intl.NumberFormat("uk-UA", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v, d = 0) => `${nf(d).format(v * 100)}%`;
  const pp = (v) => `${v >= 0 ? "+" : "−"}${nf(1).format(Math.abs(v * 100))} п.п.`;
  const label = (k) => LABELS[k] || k;
  const vlabel = (field, v) => (VALUES[field] && VALUES[field][v] !== undefined ? VALUES[field][v] : String(v));
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

  function toast(msg) {
    const el = $("#toast"); el.textContent = msg; el.classList.add("is-on");
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove("is-on"), 1800);
  }
  async function api(path, body) {
    const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
    const r = await fetch(path, opts);
    const json = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(json.error || `HTTP ${r.status}`), { details: json.details });
    return json;
  }
  const payload = () => ({ ...state.p, Cholesterol: state.cholUnknown ? null : state.p.Cholesterol });

  // ---------------------------------------------------------------- Chart.js
  function theme() {
    return {
      ink: css("--ink"), ink2: css("--ink-2"), muted: css("--muted"), grid: css("--grid"), axis: css("--axis"),
      surface: css("--surface"), accent: css("--accent"), band: css("--accent-band"),
      s1: css("--s1"), s2: css("--s2"), neg: css("--neg"), neutral: css("--neutral-bar"),
      high: css("--risk-high"), low: css("--risk-low"),
    };
  }
  function applyDefaults() {
    const t = theme();
    Chart.defaults.font.family = css("--font");
    Chart.defaults.font.size = 12;
    Chart.defaults.color = t.muted;
    Chart.defaults.borderColor = t.grid;
    Chart.defaults.animation.duration = 600;
    Chart.defaults.animation.easing = "easeOutQuart";
    Chart.defaults.maintainAspectRatio = false;
    Object.assign(Chart.defaults.plugins.legend.labels, { usePointStyle: true, boxWidth: 8, boxHeight: 8, color: t.ink2 });
    Object.assign(Chart.defaults.plugins.tooltip, {
      backgroundColor: t.ink, titleColor: t.surface, bodyColor: t.surface, padding: 10, cornerRadius: 8, boxPadding: 4,
    });
  }
  const axisX = (e = {}) => ({ grid: { display: false }, border: { color: theme().axis }, ticks: { color: theme().muted }, ...e });
  const axisY = (e = {}) => ({ grid: { color: theme().grid }, border: { display: false }, ticks: { color: theme().muted }, ...e });
  function makeChart(id, config) {
    if (state.charts[id]) state.charts[id].destroy();
    state.charts[id] = new Chart(document.getElementById(id), config);
    return state.charts[id];
  }
  function segmented(sel, cb) {
    $$(`${sel} button`).forEach((b) => b.addEventListener("click", () => {
      $$(`${sel} button`).forEach((x) => x.classList.toggle("is-active", x === b));
      cb(b.dataset.value);
    }));
  }
  function kpi(lbl, value, sub = "") {
    return `<div class="kpi"><div class="kpi__label">${lbl}</div><div class="kpi__value">${value}</div>${sub ? `<div class="kpi__sub">${sub}</div>` : ""}</div>`;
  }

  // ======================================================================
  //  ФОРМА
  // ======================================================================
  function syncForm() {
    const p = state.p;
    $$("[data-num]").forEach((f) => {
      const k = f.dataset.num, r = $("input[type=range]", f);
      r.min = f.dataset.min; r.max = f.dataset.max; r.step = f.dataset.step; r.value = p[k];
      const fill = ((p[k] - r.min) / (r.max - r.min)) * 100;
      r.style.setProperty("--fill", `${fill}%`);
      $(".num-out", f).textContent = k === "Oldpeak" ? nf(1).format(p[k]) : p[k];
    });
    const chol = $("#cholField");
    chol.classList.toggle("is-disabled", state.cholUnknown);
    $("input[type=range]", chol).disabled = state.cholUnknown;
    $("#cholUnknown").checked = state.cholUnknown;
    if (state.cholUnknown) $(".num-out", chol).textContent = "—";
    const bp = p.RestingBP;
    $("#bpHint").textContent = bp < 120 ? "норма" : bp < 140 ? "підвищений" : bp < 180 ? "гіпертензія" : "гіпертонічна криза";
    $("#cholHint").textContent = state.cholUnknown ? "буде враховано як пропуск" : p.Cholesterol < 200 ? "бажаний рівень" : p.Cholesterol < 240 ? "пограничний" : "високий";
    $("#hrHint").textContent = `${nf(0).format((p.MaxHR / (220 - p.Age)) * 100)}% від вікового максимуму (220 − вік)`;
    $$("[data-cat]").forEach((g) => $$("button", g).forEach((b) => b.classList.toggle("is-active", b.dataset.value === p[g.dataset.cat])));
    $('input[name="ExerciseAngina"]').checked = p.ExerciseAngina === "Y";
    $('input[name="FastingBS"]').checked = p.FastingBS === 1;
    if (!$("#apiBody").dataset.touched) $("#apiBody").value = JSON.stringify(payload(), null, 2);
  }
  function setP(patch) {
    Object.assign(state.p, patch);
    syncForm();
    $(".live").classList.add("is-busy");
    refreshDebounced();
  }
  function bindForm() {
    $$("[data-num]").forEach((f) => $("input[type=range]", f).addEventListener("input", (e) => setP({ [f.dataset.num]: +e.target.value })));
    $("#cholUnknown").addEventListener("change", (e) => { state.cholUnknown = e.target.checked; setP({}); });
    $$("[data-cat]").forEach((g) => $$("button", g).forEach((b) => b.addEventListener("click", () => setP({ [g.dataset.cat]: b.dataset.value }))));
    $('input[name="ExerciseAngina"]').addEventListener("change", (e) => setP({ ExerciseAngina: e.target.checked ? "Y" : "N" }));
    $('input[name="FastingBS"]').addEventListener("change", (e) => setP({ FastingBS: e.target.checked ? 1 : 0 }));
    $$(".preset").forEach((b) => b.addEventListener("click", () => {
      state.cholUnknown = false; setP({ ...PRESETS[b.dataset.preset] }); toast(`Приклад: ${b.textContent.toLowerCase()} ризик`);
    }));
    $("#saveScenario").addEventListener("click", saveScenario);
    $("#clearScenarios").addEventListener("click", () => { state.scenarios = []; renderScenarios(); });
    segmented("#numSel", (v) => { state.num = v; renderNum(); });
    segmented("#catSel", (v) => { state.cat = v; renderCat(); });
  }

  async function refresh() {
    const seq = ++state.seq;
    try {
      const [risk, whatif] = await Promise.all([api("/predict/risk", payload()), api("/predict/whatif", payload())]);
      if (seq !== state.seq) return;
      state.risk = risk; state.whatif = whatif;
      $("#formError").hidden = true;
      renderHero(); renderShap(); renderNum(); renderCat(); renderPop();
    } catch (err) {
      if (seq !== state.seq) return;
      const box = $("#formError"); box.hidden = false;
      box.textContent = err.details ? err.details.join("; ") : `Помилка: ${err.message}. Перевірте, чи запущено Flask-сервер.`;
    } finally {
      if (seq === state.seq) $(".live").classList.remove("is-busy");
    }
  }
  const refreshDebounced = debounce(refresh, 160);

  // ---- головна картка
  const ICONS = {
    low: '<svg viewBox="0 0 24 24"><path d="m5 12 5 5 9-10" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    elevated: '<svg viewBox="0 0 24 24"><path d="M12 4v10m0 4v.5" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/></svg>',
    high: '<svg viewBox="0 0 24 24"><path d="M12 3 2 20h20L12 3Zm0 6v5m0 3v.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  };
  function animate(el, from, to, fmt, ms = 600) {
    const t0 = performance.now(); cancelAnimationFrame(el._raf);
    const step = (now) => {
      const k = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - k, 4);
      el.textContent = fmt(from + (to - from) * e);
      if (k < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  }
  function renderHero() {
    const r = state.risk, p = r.probability, thr = r.threshold;
    animate($("#heroProb"), state.shown, p, (v) => pct(v, 1));
    state.shown = p;
    $("#heroBadge").innerHTML = `<span class="risk-badge ${r.risk_level.code}">${ICONS[r.risk_level.code]}${r.risk_level.label}</span>`;
    $("#heroBase").textContent = pct(r.explanation.base_value, 0);
    $("#heroThr").textContent = pct(thr, 0);
    $("#zLow").style.width = `${thr * 100}%`;
    $("#zMid").style.width = `${(0.7 - thr) * 100}%`;
    $("#zHigh").style.width = "30%";
    $("#gThr").style.left = `${thr * 100}%`;
    $("#gThrLabel").style.left = `${thr * 100}%`;
    $("#gThrLabel").textContent = `поріг ${pct(thr)}`;
    $("#gMarker").style.left = `${Math.min(99.6, Math.max(0.4, p * 100))}%`;
    $("#decision").innerHTML = r.screening_positive
      ? `<b>Скринінг позитивний:</b> ризик ≥ порогу ${pct(thr)}. Модель рекомендувала б додаткове кардіологічне обстеження.`
      : `<b>Скринінг негативний:</b> ризик нижчий за поріг ${pct(thr)}. Це не виключає хворобу — за наявності скарг потрібна консультація лікаря.`;
  }

  // ---- SHAP пояснення
  function shapLabel(f) {
    const p = state.p;
    if (f === "risk_score") return label(f);
    if (f === "Cholesterol" && state.cholUnknown) return `${label(f)}: не виміряно`;
    if (VALUES[f]) return `${label(f)}: ${vlabel(f, p[f])}`;
    if (UNITS[f]) return `${label(f)}: ${f === "Oldpeak" ? nf(1).format(p[f]) : p[f]} ${UNITS[f]}`;
    return label(f);
  }
  function renderShap() {
    const t = theme();
    const items = state.risk.explanation.contributions.slice().sort((a, b) => b.value - a.value);
    const labels = items.map((d) => shapLabel(d.feature));
    const data = items.map((d) => d.value);
    const colors = data.map((v) => (v >= 0 ? t.high : t.s1));
    const ch = state.charts.chShap;
    if (ch) {
      Object.assign(ch.data, { labels }); ch.data.datasets[0].data = data; ch.data.datasets[0].backgroundColor = colors; ch.update(); return;
    }
    makeChart("chShap", {
      type: "bar",
      data: { labels, datasets: [{ label: "Внесок", data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: {
          x: axisY({ ticks: { color: t.muted, callback: (v) => `${v > 0 ? "+" : ""}${nf(0).format(v * 100)} п.п.` } }),
          y: axisX({ ticks: { color: t.ink2, autoSkip: false } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: {
            label: (i) => `${pp(i.parsed.x)} до ризику`,
            afterLabel: () => `базовий ризик ${pct(state.risk.explanation.base_value, 1)} → прогноз ${pct(state.risk.probability, 1)}`,
          } },
        },
      },
    });
  }

  // ---- що, якщо: числові
  function renderNum() {
    if (!state.whatif) return;
    const t = theme(), k = state.num, pts = state.whatif.numeric[k], thr = state.whatif.threshold;
    const cur = k === "Cholesterol" && state.cholUnknown ? [] : [{ x: state.p[k], y: state.risk.probability }];
    const xs = pts.map((d) => d.x), lo = Math.min(...xs), hi = Math.max(...xs);
    const ch = state.charts.chNum;
    const fmtX = (v) => (k === "Oldpeak" ? nf(1).format(v) : nf(0).format(v));
    if (ch) {
      ch.data.datasets[0].data = pts; ch.data.datasets[1].data = [{ x: lo, y: thr }, { x: hi, y: thr }];
      ch.data.datasets[2].data = cur;
      ch.options.scales.x.min = lo; ch.options.scales.x.max = hi;
      ch.options.scales.x.title.text = `${label(k)}, ${UNITS[k]}`;
      ch.update(); return;
    }
    makeChart("chNum", {
      type: "line",
      data: { datasets: [
        { label: "Ризик", data: pts, borderColor: t.accent, backgroundColor: t.band, fill: "origin", borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, stepped: false, tension: 0.15 },
        { label: "Поріг", data: [{ x: lo, y: thr }, { x: hi, y: thr }], borderColor: t.muted, borderDash: [5, 4], borderWidth: 1.25, pointRadius: 0, fill: false },
        { label: "Пацієнт", data: cur, type: "scatter", pointRadius: 7, pointHoverRadius: 9, backgroundColor: t.accent, borderColor: t.surface, borderWidth: 2 },
      ] },
      options: {
        parsing: false,
        interaction: { mode: "nearest", axis: "x", intersect: false },
        scales: {
          x: axisX({ type: "linear", min: lo, max: hi, title: { display: true, text: `${label(k)}, ${UNITS[k]}`, color: t.muted }, ticks: { color: t.muted, callback: fmtX } }),
          y: axisY({ min: 0, max: 1, ticks: { color: t.muted, callback: (v) => pct(v) } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { filter: (i) => i.datasetIndex !== 1, callbacks: {
            title: (it) => `${label(state.num)}: ${state.num === "Oldpeak" ? nf(1).format(it[0].parsed.x) : it[0].parsed.x} ${UNITS[state.num]}`,
            label: (i) => `${i.dataset.label}: ${pct(i.parsed.y, 1)}`,
          } },
        },
      },
    });
  }

  // ---- що, якщо: категоріальні
  function renderCat() {
    if (!state.whatif) return;
    const t = theme(), k = state.cat, pts = state.whatif.categories[k], thr = state.whatif.threshold;
    const labels = pts.map((d) => vlabel(k, d.x).split(" "));
    const data = pts.map((d) => d.y);
    const colors = pts.map((d) => (String(d.x) === String(state.p[k]) ? t.accent : t.neutral));
    const ch = state.charts.chCat;
    if (ch) {
      ch.data.labels = labels; ch.data.datasets[0].data = data; ch.data.datasets[0].backgroundColor = colors;
      ch.data.datasets[1].data = labels.map(() => thr); ch.options.scales.x.title.text = label(k); ch.update(); return;
    }
    makeChart("chCat", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Ризик", data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.6, maxBarThickness: 70 },
        { label: "Поріг", data: labels.map(() => thr), type: "line", borderColor: t.muted, borderDash: [5, 4], borderWidth: 1.25, pointRadius: 0 },
      ] },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: label(k), color: t.muted }, ticks: { color: t.ink2, maxRotation: 0, autoSkip: false } }),
          y: axisY({ min: 0, max: 1, ticks: { color: t.muted, callback: (v) => pct(v) } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { filter: (i) => i.datasetIndex === 0, callbacks: {
            title: (it) => [].concat(it[0].label).join(" "),
            label: (i) => `Ризик: ${pct(i.parsed.y, 1)}`,
            afterLabel: (i) => {
              const d = i.parsed.y - state.risk.probability;
              return Math.abs(d) < 0.0005 ? "поточне значення" : `${pp(d)} до поточного`;
            },
          } },
        },
      },
    });
  }

  // ---- серед тестової вибірки
  function renderPop() {
    if (!state.dash || !state.risk) return;
    const t = theme(), tp = state.dash.best.test_proba, p = state.risk.probability;
    const bins = Array.from({ length: 20 }, (_, i) => i / 20);
    const count = (arr) => bins.map((b) => arr.filter((v) => v >= b && (v < b + 0.05 || (b === 0.95 && v <= 1))).length);
    const labels = bins.map((b) => `${nf(0).format(b * 100)}–${nf(0).format((b + 0.05) * 100)}%`);
    const idx = Math.min(19, Math.floor(p * 20));
    const ch = state.charts.chPop;
    const line = labels.map((_, i) => (i === idx ? Math.max(...count(tp.healthy), ...count(tp.disease)) : null));
    if (ch) { ch.data.datasets[2].data = line; ch.update(); return; }
    makeChart("chPop", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Без хвороби", data: count(tp.healthy), backgroundColor: t.s1, borderRadius: 3, borderSkipped: false, barPercentage: 0.9, categoryPercentage: 0.85 },
        { label: "З хворобою", data: count(tp.disease), backgroundColor: t.s2, borderRadius: 3, borderSkipped: false, barPercentage: 0.9, categoryPercentage: 0.85 },
        { label: "Поточний пацієнт", data: line, backgroundColor: "transparent", borderColor: t.ink, borderWidth: { left: 2.5, right: 0, top: 0, bottom: 0 }, barPercentage: 1, categoryPercentage: 1, grouped: false, borderSkipped: false },
      ] },
      options: {
        scales: {
          x: axisX({ stacked: false, title: { display: true, text: "Прогнозована ймовірність хвороби", color: t.muted }, ticks: { color: t.muted, maxRotation: 0, autoSkipPadding: 8, callback: (v, i) => (i % 4 === 0 ? `${i * 5}%` : "") } }),
          y: axisY({ title: { display: true, text: "Пацієнтів", color: t.muted } }),
        },
        plugins: {
          legend: { position: "top", align: "end", labels: { filter: (l) => l.datasetIndex < 2 } },
          tooltip: { filter: (i) => i.datasetIndex < 2, callbacks: { label: (i) => `${i.dataset.label}: ${i.parsed.y}` } },
        },
      },
    });
  }

  // ---- сценарії
  async function saveScenario() {
    try {
      const res = await api("/predict/risk", payload());
      state.scenarios.push({ p: { ...state.p }, unk: state.cholUnknown, res });
      renderScenarios(); toast(`Сценарій #${state.scenarios.length} збережено`);
    } catch (err) { toast(`Не вдалося зберегти: ${err.message}`); }
  }
  function renderScenarios() {
    const has = state.scenarios.length > 0;
    $("#scenarioEmpty").hidden = has; $("#scenarioChartBox").hidden = !has; $("#scenarioTableWrap").hidden = !has;
    const tbody = $("#scenarioTable tbody"); tbody.innerHTML = "";
    state.scenarios.forEach((s, i) => {
      const p = s.p, r = s.res, tr = document.createElement("tr");
      tr.innerHTML = `<td>${i + 1}</td><td>${p.Age} / ${p.Sex === "M" ? "ч" : "ж"}</td><td>${vlabel("ChestPainType", p.ChestPainType)}</td>
        <td>${p.RestingBP} / ${s.unk ? "—" : p.Cholesterol}</td><td>${p.MaxHR} / ${nf(1).format(p.Oldpeak)}</td><td>${vlabel("ST_Slope", p.ST_Slope)}</td>
        <td class="num"><b>${pct(r.probability, 1)}</b></td><td><span class="risk-badge ${r.risk_level.code}" style="font-size:12px;padding:2px 8px">${r.risk_level.label}</span></td>
        <td><button class="row-del" type="button" aria-label="Видалити" data-i="${i}">×</button></td>`;
      tbody.appendChild(tr);
    });
    $$(".row-del", tbody).forEach((b) => b.addEventListener("click", () => { state.scenarios.splice(+b.dataset.i, 1); renderScenarios(); }));
    if (!has) { state.charts.chScenarios?.destroy(); delete state.charts.chScenarios; return; }
    const t = theme(), labels = state.scenarios.map((_, i) => `#${i + 1}`);
    const data = state.scenarios.map((s) => s.res.probability);
    const thr = state.scenarios[0].res.threshold;
    const colors = data.map((v) => (v >= thr ? t.high : t.s1));
    const ch = state.charts.chScenarios;
    if (ch) { ch.data.labels = labels; ch.data.datasets[0].data = data; ch.data.datasets[0].backgroundColor = colors; ch.data.datasets[1].data = labels.map(() => thr); ch.update(); return; }
    makeChart("chScenarios", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Ризик", data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.5, maxBarThickness: 80 },
        { label: "Поріг скринінгу", data: labels.map(() => thr), type: "line", borderColor: t.muted, borderDash: [5, 4], borderWidth: 1.25, pointRadius: 0 },
      ] },
      options: {
        scales: { x: axisX({ ticks: { color: t.ink2 } }), y: axisY({ min: 0, max: 1, ticks: { color: t.muted, callback: (v) => pct(v) } }) },
        plugins: { legend: { position: "top", align: "end" }, tooltip: { callbacks: { label: (i) => `${i.dataset.label}: ${pct(i.parsed.y, 1)}` } } },
      },
    });
  }

  // ======================================================================
  //  АНАЛІЗ ДАНИХ
  // ======================================================================
  function buildDataTab() {
    const d = state.dash.dataset;
    $("#dataKpis").innerHTML = [
      kpi("Пацієнтів", nf(0).format(d.n_rows), "5 клінічних наборів"),
      kpi("З хворобою серця", pct(d.disease_rate, 1), `${d.n_disease} пацієнтів`),
      kpi("Медіанний вік", `${nf(0).format(d.median_age)} років`, "діапазон 28–77"),
      kpi("Холестерин не виміряно", nf(0).format(d.chol_missing), `${pct(d.chol_missing / d.n_rows, 0)} записів (0 у датасеті)`),
    ].join("");
    const hs = $("#histSel");
    hs.innerHTML = Object.keys(d.hist).map((k) => `<option value="${k}" ${k === state.hist ? "selected" : ""}>${label(k)}</option>`).join("");
    hs.onchange = () => { state.hist = hs.value; renderHist(); };
    const rs = $("#rateSel");
    rs.innerHTML = Object.keys(d.rates).map((k) => `<option value="${k}" ${k === state.rate ? "selected" : ""}>${label(k)}</option>`).join("");
    rs.onchange = () => { state.rate = rs.value; renderRate(); };
    renderHist(); renderRate();

    const t = theme(), corr = [...d.corr].sort((a, b) => b.corr - a.corr);
    makeChart("chCorr", {
      type: "bar",
      data: { labels: corr.map((c) => label(c.feature)), datasets: [{ label: "r", data: corr.map((c) => c.corr), backgroundColor: corr.map((c) => (c.corr >= 0 ? t.s1 : t.neg)), borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: { x: axisY({ min: -0.6, max: 0.6 }), y: axisX({ ticks: { color: t.ink2, autoSkip: false } }) },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => `r = ${nf(2).format(i.parsed.x)}` } } },
      },
    });
  }
  function renderHist() {
    const t = theme(), h = state.dash.dataset.hist[state.hist], k = state.hist;
    const labels = h.healthy.map((_, i) => nf(k === "Oldpeak" ? 1 : 0).format((h.edges[i] + h.edges[i + 1]) / 2));
    const ch = state.charts.chHist;
    if (ch) {
      ch.data.labels = labels; ch.data.datasets[0].data = h.healthy; ch.data.datasets[1].data = h.disease;
      ch.options.scales.x.title.text = `${label(k)}, ${UNITS[k]}`; ch.update(); return;
    }
    makeChart("chHist", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Без хвороби", data: h.healthy, backgroundColor: t.s1, borderRadius: 3, borderSkipped: false, barPercentage: 0.95, categoryPercentage: 0.85 },
        { label: "З хворобою", data: h.disease, backgroundColor: t.s2, borderRadius: 3, borderSkipped: false, barPercentage: 0.95, categoryPercentage: 0.85 },
      ] },
      options: {
        scales: { x: axisX({ title: { display: true, text: `${label(k)}, ${UNITS[k]}`, color: t.muted }, ticks: { color: t.muted, maxRotation: 0, autoSkipPadding: 8 } }), y: axisY({ title: { display: true, text: "Пацієнтів", color: t.muted } }) },
        plugins: {
          legend: { position: "top", align: "end" },
          tooltip: { callbacks: { title: (it) => { const hh = state.dash.dataset.hist[state.hist], i = it[0].dataIndex; return `${label(state.hist)}: ${nf(1).format(hh.edges[i])}–${nf(1).format(hh.edges[i + 1])}`; }, label: (i) => `${i.dataset.label}: ${i.parsed.y}` } },
        },
      },
    });
  }
  function renderRate() {
    const t = theme(), k = state.rate, rows = state.dash.dataset.rates[k].slice().sort((a, b) => a.rate - b.rate);
    const labels = rows.map((r) => [vlabel(k, r.value), `n=${r.count}`]);
    const data = rows.map((r) => r.rate);
    const ch = state.charts.chRate;
    if (ch) { ch.data.labels = labels; ch.data.datasets[0].data = data; ch.data.datasets[0].counts = rows.map((r) => r.count); ch.options.scales.x.title.text = label(k); ch.update(); return; }
    makeChart("chRate", {
      type: "bar",
      data: { labels, datasets: [{ label: "Частка хворих", data, counts: rows.map((r) => r.count), backgroundColor: t.s1, borderRadius: 4, borderSkipped: false, barPercentage: 0.6, maxBarThickness: 80 }] },
      options: {
        scales: { x: axisX({ title: { display: true, text: label(k), color: t.muted }, ticks: { color: t.ink2 } }), y: axisY({ min: 0, max: 1, ticks: { color: t.muted, callback: (v) => pct(v) } }) },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => `Хворіють: ${pct(i.parsed.y, 1)}`, afterLabel: (i) => `пацієнтів: ${i.dataset.counts[i.dataIndex]}` } } },
      },
    });
  }

  // ======================================================================
  //  ЯКІСТЬ МОДЕЛІ
  // ======================================================================
  function buildModelTab() {
    const dash = state.dash, b = dash.best, m = b.metrics_test, best = dash.models.best_name, t = theme();
    $("#modelIntro").innerHTML = `Обрана модель — <b>${best}</b> (найкраща деревна модель за ROC-AUC на 5-кратній крос-валідації). ` +
      `Поріг скринінгу <b>${nf(2).format(b.threshold)}</b> підібрано на навчальних даних так, щоб чутливість була ≥ ${pct(b.sens_target)}. ` +
      `Метрики — на відкладеній тестовій вибірці (${m.TP + m.FP + m.TN + m.FN} пацієнтів).`;
    $("#modelKpis").innerHTML = [
      kpi("ROC-AUC", nf(3).format(m["ROC-AUC"]), "якість ранжування ризику"),
      kpi("Чутливість", pct(m["Чутливість"], 1), `виявлено ${m.TP} з ${m.TP + m.FN} хворих`),
      kpi("Специфічність", pct(m["Специфічність"], 1), `${m.TN} з ${m.TN + m.FP} здорових`),
      kpi("PPV", pct(m.PPV, 1), "хворі серед позитивних"),
      kpi("NPV", pct(m.NPV, 1), "здорові серед негативних"),
      kpi("Brier score", nf(3).format(m.Brier), "якість ймовірностей (менше — краще)"),
    ].join("");

    // ROC
    const names = Object.keys(b.roc);
    makeChart("chRoc", {
      type: "line",
      data: { datasets: [
        ...names.filter((n) => n !== best).map((n) => ({ label: `${n} (${nf(3).format(b.roc[n].auc)})`, data: b.roc[n].fpr.map((x, i) => ({ x, y: b.roc[n].tpr.at(i) })), borderColor: t.neutral, borderWidth: 1.25, pointRadius: 0, stepped: true })),
        { label: `${best} (${nf(3).format(b.roc[best].auc)})`, data: b.roc[best].fpr.map((x, i) => ({ x, y: b.roc[best].tpr.at(i) })), borderColor: t.accent, borderWidth: 2.5, pointRadius: 0, stepped: true },
        { label: "Випадкове вгадування", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: t.muted, borderDash: [5, 4], borderWidth: 1, pointRadius: 0 },
      ] },
      options: {
        parsing: false,
        scales: {
          x: axisX({ type: "linear", min: 0, max: 1, title: { display: true, text: "1 − специфічність", color: t.muted }, ticks: { color: t.muted, callback: (v) => pct(v) } }),
          y: axisY({ min: 0, max: 1, title: { display: true, text: "Чутливість", color: t.muted }, ticks: { color: t.muted, callback: (v) => pct(v) } }),
        },
        plugins: {
          legend: { position: "bottom", labels: { filter: (l) => l.text.startsWith(best) || l.text.startsWith("Випадкове") || l.datasetIndex === 0, generateLabels: (c) => {
            const items = Chart.defaults.plugins.legend.labels.generateLabels(c);
            return items.map((it) => (it.datasetIndex === 0 && !it.text.startsWith(best) ? { ...it, text: "Інші моделі" } : it));
          } } },
          tooltip: { callbacks: { label: (i) => `${i.dataset.label.split(" (")[0]}: чутливість ${pct(i.parsed.y)}, 1−спец. ${pct(i.parsed.x)}` } },
        },
      },
    });

    // поріг
    const tc = b.threshold_curve;
    $("#thrNote").textContent = `Out-of-fold прогнози на train. Обрано ${nf(2).format(b.threshold)}: найвища специфічність серед порогів із чутливістю ≥ ${pct(b.sens_target)}.`;
    makeChart("chThr", {
      type: "line",
      data: { datasets: [
        { label: "Чутливість", data: tc.t.map((x, i) => ({ x, y: tc.sens.at(i) })), borderColor: t.s2, borderWidth: 2, pointRadius: 0 },
        { label: "Специфічність", data: tc.t.map((x, i) => ({ x, y: tc.spec.at(i) })), borderColor: t.s1, borderWidth: 2, pointRadius: 0 },
        { label: `Обраний поріг ${nf(2).format(b.threshold)}`, data: [{ x: b.threshold, y: 0 }, { x: b.threshold, y: 1 }], borderColor: t.ink2, borderDash: [5, 4], borderWidth: 1.25, pointRadius: 0 },
        { label: `Ціль чутливості ${pct(b.sens_target)}`, data: [{ x: 0.05, y: b.sens_target }, { x: 0.95, y: b.sens_target }], borderColor: t.s2, borderDash: [2, 3], borderWidth: 1, pointRadius: 0 },
      ] },
      options: {
        parsing: false, interaction: { mode: "nearest", axis: "x", intersect: false },
        scales: {
          x: axisX({ type: "linear", min: 0.05, max: 0.95, title: { display: true, text: "Поріг імовірності", color: t.muted }, ticks: { color: t.muted, callback: (v) => nf(1).format(v) } }),
          y: axisY({ min: 0, max: 1, ticks: { color: t.muted, callback: (v) => pct(v) } }),
        },
        plugins: { legend: { position: "bottom" }, tooltip: { filter: (i) => i.datasetIndex < 2, callbacks: { title: (it) => `Поріг ${nf(2).format(it[0].parsed.x)}`, label: (i) => `${i.dataset.label}: ${pct(i.parsed.y, 1)}` } } },
      },
    });

    // матриця помилок
    $("#cmNote").textContent = `Поріг ${nf(2).format(b.threshold)}; синім — правильні рішення.`;
    $("#cm").innerHTML = `<div></div><div class="cm__h">Прогноз: здоровий</div><div class="cm__h">Прогноз: хвороба</div>
      <div class="cm__r">Факт: здоровий</div><div class="cm__c ok"><b>${m.TN}</b><span>правильно негативні</span></div><div class="cm__c bad"><b>${m.FP}</b><span>хибна тривога</span></div>
      <div class="cm__r">Факт: хвороба</div><div class="cm__c bad"><b>${m.FN}</b><span>пропущені хворі</span></div><div class="cm__c ok"><b>${m.TP}</b><span>виявлені хворі</span></div>`;
    $("#cmText").textContent = `Модель пропустила ${m.FN} з ${m.TP + m.FN} хворих і дала ${m.FP} хибних тривог на ${m.TN + m.FP} здорових. Для скринінгу пропуски критичніші, тому поріг зміщено на користь чутливості.`;

    // калібрування
    const cal = b.calibration;
    makeChart("chCal", {
      type: "scatter",
      data: { datasets: [
        { label: "Ідеальне калібрування", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], type: "line", borderColor: t.muted, borderDash: [5, 4], borderWidth: 1, pointRadius: 0 },
        { label: best, data: cal.pred.map((x, i) => ({ x, y: cal.frac.at(i) })), type: "line", borderColor: t.accent, backgroundColor: t.accent, borderWidth: 2, pointRadius: 5, pointBorderColor: t.surface, pointBorderWidth: 1.5 },
      ] },
      options: {
        parsing: false,
        scales: {
          x: axisX({ type: "linear", min: 0, max: 1, title: { display: true, text: "Прогнозований ризик", color: t.muted }, ticks: { color: t.muted, callback: (v) => pct(v) } }),
          y: axisY({ min: 0, max: 1, title: { display: true, text: "Фактична частка хворих", color: t.muted }, ticks: { color: t.muted, callback: (v) => pct(v) } }),
        },
        plugins: { legend: { position: "bottom" }, tooltip: { filter: (i) => i.datasetIndex === 1, callbacks: { label: (i) => `прогноз ${pct(i.parsed.x)} → факт ${pct(i.parsed.y)}` } } },
      },
    });

    renderModels(); renderShapG();

    // таблиця
    const cvMap = Object.fromEntries(dash.models.cv.map((r) => [r.name, r]));
    const rows = dash.models.test.slice().sort((a, b2) => b2["ROC-AUC"] - a["ROC-AUC"]).map((r) => `<tr class="${r.name === best ? "is-best" : ""}">
      <td>${r.name}${r.name === best ? " ★" : ""}</td><td class="num">${cvMap[r.name] ? nf(3).format(cvMap[r.name]["CV ROC-AUC"]) : "—"}</td>
      <td class="num">${nf(3).format(r["ROC-AUC"])}</td><td class="num">${pct(r["Чутливість"], 1)}</td><td class="num">${pct(r["Специфічність"], 1)}</td>
      <td class="num">${pct(r.PPV, 1)}</td><td class="num">${Number.isFinite(r.NPV) ? pct(r.NPV, 1) : "—"}</td><td class="num">${nf(3).format(r.Brier)}</td></tr>`).join("");
    $("#metricsTable").innerHTML = `<thead><tr><th>Модель</th><th class="num">CV ROC-AUC</th><th class="num">ROC-AUC</th><th class="num">Чутливість</th><th class="num">Специфічність</th><th class="num">PPV</th><th class="num">NPV</th><th class="num">Brier</th></tr></thead><tbody>${rows}</tbody>`;

    $("#ethicsNote").innerHTML = `<b>Обмеження та етика.</b> Дані — 918 пацієнтів з історичних клінічних наборів (переважно чоловіки, 79%); ` +
      `модель може гірше працювати для жінок та інших популяцій. Відсутній холестерин (19% записів) пов'язаний з конкретними лікарнями, а не з біологією. ` +
      `Сервіс — навчальний прототип скринінгу: він не ставить діагноз, а рішення про обстеження ухвалює лікар.`;
  }
  function renderModels() {
    const t = theme(), dash = state.dash, best = dash.models.best_name;
    const [src, key] = state.metric.split(":");
    const lowerBetter = key === "Brier";
    const rows = dash.models[src].filter((r) => Number.isFinite(r[key])).sort((a, b) => (lowerBetter ? a[key] - b[key] : b[key] - a[key]));
    const labels = rows.map((r) => r.name), data = rows.map((r) => r[key]);
    const colors = rows.map((r) => (r.name === best ? t.accent : r.name.startsWith("Baseline") ? t.axis : t.neutral));
    const ch = state.charts.chModels;
    if (ch) { ch.data.labels = labels; ch.data.datasets[0].data = data; ch.data.datasets[0].backgroundColor = colors; ch.update(); return; }
    makeChart("chModels", {
      type: "bar",
      data: { labels, datasets: [{ label: key, data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: { x: axisY({ min: 0, ticks: { color: t.muted, callback: (v) => nf(2).format(v) } }), y: axisX({ ticks: { color: t.ink2, autoSkip: false } }) },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => nf(3).format(i.parsed.x), afterLabel: (i) => (labels[i.dataIndex] === best ? "обрана модель" : "") } } },
      },
    });
  }
  function renderShapG() {
    const t = theme(), rows = state.dash.shap[state.shapView].slice().sort((a, b) => b.value - a.value);
    const labels = rows.map((r) => label(r.feature)), data = rows.map((r) => r.value);
    const ch = state.charts.chShapG;
    if (ch) { ch.data.labels = labels; ch.data.datasets[0].data = data; ch.update(); return; }
    makeChart("chShapG", {
      type: "bar",
      data: { labels, datasets: [{ label: "Середній |SHAP|", data, backgroundColor: t.s1, borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: { x: axisY({ ticks: { color: t.muted, callback: (v) => `${nf(0).format(v * 100)} п.п.` } }), y: axisX({ ticks: { color: t.ink2, autoSkip: false } }) },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => `у середньому ±${nf(1).format(i.parsed.x * 100)} п.п. ризику` } } },
      },
    });
  }

  // ======================================================================
  //  API, вкладки, тема
  // ======================================================================
  function bindApi() {
    let endpoint = "/predict/risk";
    $("#apiBody").addEventListener("input", (e) => { e.target.dataset.touched = "1"; });
    segmented("#apiSel", (v) => { endpoint = v; $("#apiBody").disabled = v !== "/predict/risk"; $("#apiBody").style.opacity = v === "/predict/risk" ? 1 : 0.5; });
    $("#apiSend").addEventListener("click", async () => {
      const st = $("#apiStatus"), out = $("#apiOut"); st.className = "status"; st.textContent = "…";
      try {
        const opts = endpoint === "/predict/risk" ? { method: "POST", headers: { "Content-Type": "application/json" }, body: $("#apiBody").value } : {};
        const t0 = performance.now(), r = await fetch(endpoint, opts), ms = Math.round(performance.now() - t0), text = await r.text();
        let pretty = text; try { pretty = JSON.stringify(JSON.parse(text), null, 2); } catch (e) { /* не JSON */ }
        st.textContent = `${r.status} ${r.statusText || ""} · ${ms} мс`; st.classList.add(r.ok ? "ok" : "err"); out.textContent = pretty;
      } catch (err) { st.textContent = "мережева помилка"; st.classList.add("err"); out.textContent = String(err); }
    });
  }
  function showTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.tab === name));
    $$(".panel").forEach((p) => p.classList.toggle("is-active", p.id === `tab-${name}`));
    try { localStorage.setItem("tab5", name); } catch (e) { /* немає сховища */ }
    if (!state.dash) return;
    if (name === "data" && !state.built.has("data")) { buildDataTab(); state.built.add("data"); }
    if (name === "model" && !state.built.has("model")) { buildModelTab(); state.built.add("model"); }
  }
  function rebuildAll() {
    applyDefaults();
    Object.values(state.charts).forEach((c) => c.destroy()); state.charts = {};
    if (state.risk) { renderShap(); renderNum(); renderCat(); renderPop(); }
    renderScenarios();
    if (state.built.has("data")) buildDataTab();
    if (state.built.has("model")) buildModelTab();
  }
  function bindTheme() {
    $("#themeToggle").addEventListener("click", () => {
      const root = document.documentElement;
      const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* немає сховища */ }
      rebuildAll();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!document.documentElement.dataset.theme) rebuildAll(); });
  }

  async function init() {
    applyDefaults(); bindForm(); bindApi(); bindTheme();
    segmented("#metricSel", (v) => { state.metric = v; if (state.dash) renderModels(); });
    segmented("#shapSel", (v) => { state.shapView = v; if (state.dash) renderShapG(); });
    $$(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
    document.addEventListener("model-activated", () => refresh());   // нова версія моделі -> перерахувати ризик
    syncForm(); renderScenarios();
    try { state.dash = await api("/api/dashboard"); } catch (err) {
      ["#tab-data", "#tab-model"].forEach((id) => $(id).insertAdjacentHTML("afterbegin", `<div class="note">Дані для графіків недоступні: ${err.message}</div>`));
    }
    await refresh();
    let tab = "calc"; try { tab = localStorage.getItem("tab5") || "calc"; } catch (e) { /* немає сховища */ }
    showTab(tab);
  }
  document.addEventListener("DOMContentLoaded", init);
})();
