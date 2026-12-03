/* Дашборд оцінки нерухомості: калькулятор з живим оновленням, EDA, якість моделі, API. */
(() => {
  "use strict";

  // ---------------------------------------------------------------- довідники
  const LABELS = {
    area: "Площа", bedrooms: "Спальні", bathrooms: "Санвузли", stories: "Поверхи", parking: "Паркомісця",
    mainroad: "Головна дорога", guestroom: "Гостьова кімната", basement: "Підвал",
    hotwaterheating: "Водяне опалення", airconditioning: "Кондиціонер", prefarea: "Престижний район",
    furnishingstatus: "Меблювання",
    "furnishing_furnished": "Мебльовано", "furnishing_semi-furnished": "Частково мебльовано",
    "furnishing_unfurnished": "Без меблів", total_rooms: "Усього кімнат", area_per_bedroom: "Площа на спальню",
    log_area: "log(площа)", amenities_count: "Кількість зручностей",
  };
  const VALUE_LABELS = {
    yes: "Так", no: "Ні", furnished: "Мебльовано", "semi-furnished": "Частково", unfurnished: "Без меблів",
  };
  const BINARY = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"];
  const PRESETS = {
    econom: { area: 3000, bedrooms: 2, bathrooms: 1, stories: 1, parking: 0, mainroad: "yes", guestroom: "no",
      basement: "no", hotwaterheating: "no", airconditioning: "no", prefarea: "no", furnishingstatus: "unfurnished" },
    middle: { area: 5000, bedrooms: 3, bathrooms: 1, stories: 2, parking: 1, mainroad: "yes", guestroom: "no",
      basement: "yes", hotwaterheating: "no", airconditioning: "no", prefarea: "no", furnishingstatus: "semi-furnished" },
    premium: { area: 8500, bedrooms: 4, bathrooms: 3, stories: 3, parking: 2, mainroad: "yes", guestroom: "yes",
      basement: "yes", hotwaterheating: "no", airconditioning: "yes", prefarea: "yes", furnishingstatus: "furnished" },
  };
  const SQFT_TO_M2 = 0.092903;

  // ---------------------------------------------------------------- стан
  const state = {
    house: { ...PRESETS.middle },
    sens: null,
    dash: null,
    whatIf: "bedrooms",
    metric: "test:MAPE, %",
    imp: "permutation",
    cat: "prefarea",
    scenarios: [],
    charts: {},
    built: new Set(),
    shownPrice: 0,
    reqSeq: 0,
  };

  // ---------------------------------------------------------------- утиліти
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const nf = (d) => new Intl.NumberFormat("uk-UA", { minimumFractionDigits: d, maximumFractionDigits: d });
  const fmtM = (v, d = 2) => `${nf(d).format(v / 1e6)} млн ₹`;
  const fmtFull = (v) => `${nf(0).format(Math.round(v))} ₹`;
  const fmtAxisM = (v) => `${nf(v % 1e6 === 0 ? 0 : 1).format(v / 1e6)} млн`;
  const pct = (v, d = 1) => `${nf(d).format(v)}%`;
  const label = (k) => LABELS[k] || k;
  const vlabel = (v) => VALUE_LABELS[v] || v;
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.add("is-on");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("is-on"), 1800);
  }

  async function api(path, body) {
    const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
    const r = await fetch(path, opts);
    const json = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(json.error || `HTTP ${r.status}`), { details: json.details, status: r.status });
    return json;
  }

  // ---------------------------------------------------------------- Chart.js: спільні налаштування
  function theme() {
    return {
      ink: css("--ink"), ink2: css("--ink-2"), muted: css("--muted"), grid: css("--grid"), axis: css("--axis"),
      surface: css("--surface"), accent: css("--accent"), band: css("--accent-band"),
      s1: css("--s1"), s2: css("--s2"), s3: css("--s3"), neg: css("--neg"), neutral: css("--neutral-bar"),
    };
  }

  function applyDefaults() {
    const t = theme();
    Chart.defaults.font.family = css("--font");
    Chart.defaults.font.size = 12;
    Chart.defaults.color = t.muted;
    Chart.defaults.borderColor = t.grid;
    Chart.defaults.animation.duration = 650;
    Chart.defaults.animation.easing = "easeOutQuart";
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
    Chart.defaults.plugins.legend.labels.boxHeight = 8;
    Chart.defaults.plugins.legend.labels.color = t.ink2;
    Object.assign(Chart.defaults.plugins.tooltip, {
      backgroundColor: t.ink, titleColor: t.surface, bodyColor: t.surface, padding: 10, cornerRadius: 8,
      displayColors: true, boxPadding: 4, titleFont: { weight: "600" },
    });
  }

  const axisX = (extra = {}) => ({ grid: { display: false }, border: { color: theme().axis }, ticks: { color: theme().muted }, ...extra });
  const axisY = (extra = {}) => ({ grid: { color: theme().grid }, border: { display: false }, ticks: { color: theme().muted }, ...extra });

  function makeChart(id, config) {
    if (state.charts[id]) state.charts[id].destroy();
    state.charts[id] = new Chart(document.getElementById(id), config);
    return state.charts[id];
  }

  // ======================================================================
  //  КАЛЬКУЛЯТОР
  // ======================================================================
  function syncForm() {
    const h = state.house;
    const area = $("#area");
    area.value = h.area;
    $("#areaNum").value = h.area;
    const fill = ((h.area - area.min) / (area.max - area.min)) * 100;
    area.style.setProperty("--fill", `${fill}%`);
    $("#areaHint").textContent = `≈ ${nf(0).format(h.area * SQFT_TO_M2)} м²`;

    $$(".stepper").forEach((st) => {
      const f = st.dataset.field, v = h[f];
      $("output", st).textContent = v;
      const [dec, inc] = $$("button", st);
      dec.disabled = v <= +st.dataset.min;
      inc.disabled = v >= +st.dataset.max;
    });
    BINARY.forEach((b) => { $(`input[name="${b}"]`).checked = h[b] === "yes"; });
    $$("#furnishing button").forEach((b) => b.classList.toggle("is-active", b.dataset.value === h.furnishingstatus));
    if (!$("#apiBody").dataset.touched) $("#apiBody").value = JSON.stringify(h, null, 2);
  }

  function setHouse(patch) {
    Object.assign(state.house, patch);
    syncForm();
    $(".live").classList.add("is-busy");
    refreshDebounced();
  }

  function bindForm() {
    $("#area").addEventListener("input", (e) => setHouse({ area: +e.target.value }));
    $("#areaNum").addEventListener("change", (e) => {
      const v = Math.min(16200, Math.max(1650, Math.round(+e.target.value || 0)));
      setHouse({ area: v });
    });
    $$(".stepper").forEach((st) => {
      $$("button", st).forEach((btn) => btn.addEventListener("click", () => {
        const f = st.dataset.field;
        const v = Math.min(+st.dataset.max, Math.max(+st.dataset.min, state.house[f] + +btn.dataset.d));
        setHouse({ [f]: v });
      }));
    });
    BINARY.forEach((b) => $(`input[name="${b}"]`).addEventListener("change", (e) => setHouse({ [b]: e.target.checked ? "yes" : "no" })));
    $$("#furnishing button").forEach((btn) => btn.addEventListener("click", () => setHouse({ furnishingstatus: btn.dataset.value })));
    $$(".preset").forEach((btn) => btn.addEventListener("click", () => {
      setHouse({ ...PRESETS[btn.dataset.preset] });
      toast(`Застосовано приклад «${btn.textContent}»`);
    }));
    $("#saveScenario").addEventListener("click", saveScenario);
    $("#clearScenarios").addEventListener("click", () => { state.scenarios = []; renderScenarios(); });
    segmented("#whatIfSel", (v) => { state.whatIf = v; renderWhatIf(); });
  }

  function segmented(sel, onChange) {
    $$(`${sel} button`).forEach((btn) => btn.addEventListener("click", () => {
      $$(`${sel} button`).forEach((b) => b.classList.toggle("is-active", b === btn));
      onChange(btn.dataset.value);
    }));
  }

  async function refresh() {
    const seq = ++state.reqSeq;
    try {
      const sens = await api("/predict/sensitivity", state.house);
      if (seq !== state.reqSeq) return; // прийшла застаріла відповідь
      state.sens = sens;
      $("#formError").hidden = true;
      renderHero();
      renderAreaChart();
      renderToggles();
      renderWhatIf();
      renderMarket();
    } catch (err) {
      if (seq !== state.reqSeq) return;
      const box = $("#formError");
      box.hidden = false;
      box.textContent = err.details ? err.details.join("; ") : `Помилка: ${err.message}. Перевірте, чи запущено Flask-сервер.`;
    } finally {
      if (seq === state.reqSeq) $(".live").classList.remove("is-busy");
    }
  }
  const refreshDebounced = debounce(refresh, 160);

  // ---- головна картка
  function animateNumber(el, from, to, fmt, ms = 600) {
    const t0 = performance.now();
    cancelAnimationFrame(el._raf);
    const step = (now) => {
      const p = Math.min(1, (now - t0) / ms);
      const e = 1 - Math.pow(1 - p, 4);
      el.textContent = fmt(from + (to - from) * e);
      if (p < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  }

  function percentileOf(price) {
    const arr = state.dash?.dataset?.prices_sorted;
    if (!arr) return null;
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < price) lo = m + 1; else hi = m; }
    return (lo / arr.length) * 100;
  }

  function renderHero() {
    const { base_price: p, interval: iv } = state.sens;
    const min = p * iv.low_ratio, max = p * iv.high_ratio;
    animateNumber($("#heroPrice"), state.shownPrice || p * 0.9, p, (v) => fmtM(v));
    state.shownPrice = p;
    $("#heroFull").textContent = fmtFull(p);
    $("#heroPerSqft").textContent = `${nf(0).format(p / state.house.area)} ₹`;
    const pc = percentileOf(p);
    $("#heroPct").textContent = pc == null ? "—" : `${nf(0).format(pc)}% будинків`;
    $("#ivLevel").textContent = Math.round(iv.level * 100);
    $("#ivMin").textContent = fmtM(min);
    $("#ivMax").textContent = fmtM(max);

    // шкала ринку: від найдешевшого до найдорожчого будинку у датасеті
    const ds = state.dash?.dataset?.price;
    const lo = ds ? ds.min : min * 0.8, hi = ds ? ds.max : max * 1.2;
    const pos = (v) => Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));
    $("#rangeBand").style.left = `${pos(min)}%`;
    $("#rangeBand").style.width = `${pos(max) - pos(min)}%`;
    $("#rangePoint").style.left = `${pos(p)}%`;
    $("#rangeMin").textContent = `Найдешевший у вибірці: ${fmtM(lo)}`;
    $("#rangeMax").textContent = `Найдорожчий: ${fmtM(hi)}`;
  }

  // ---- ціна vs площа
  function renderAreaChart() {
    const t = theme();
    const { area_curve: curve, interval: iv, base_price: p } = state.sens;
    const upper = curve.map((d) => ({ x: d.x, y: d.y * iv.high_ratio }));
    const lower = curve.map((d) => ({ x: d.x, y: d.y * iv.low_ratio }));
    const current = [{ x: state.house.area, y: p }];
    const ch = state.charts.chArea;
    if (ch) {
      ch.data.datasets[0].data = upper;
      ch.data.datasets[1].data = lower;
      ch.data.datasets[2].data = curve;
      ch.data.datasets[3].data = current;
      ch.update();
      return;
    }
    makeChart("chArea", {
      type: "line",
      data: {
        datasets: [
          { label: "Верхня межа", data: upper, borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: t.band, tension: 0.25 },
          { label: "Нижня межа", data: lower, borderWidth: 0, pointRadius: 0, fill: false, tension: 0.25 },
          { label: "Прогноз", data: curve, borderColor: t.accent, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, tension: 0.25 },
          { label: "Ваш будинок", data: current, type: "scatter", pointRadius: 7, pointHoverRadius: 9,
            backgroundColor: t.accent, borderColor: t.surface, borderWidth: 2 },
        ],
      },
      options: {
        parsing: false,
        interaction: { mode: "nearest", axis: "x", intersect: false },
        scales: {
          x: axisX({ type: "linear", min: 1650, max: 16200, title: { display: true, text: "Площа, кв. футів", color: t.muted },
            ticks: { color: t.muted, callback: (v) => nf(0).format(v) } }),
          y: axisY({ ticks: { color: t.muted, callback: fmtAxisM } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            filter: (item) => item.datasetIndex >= 2,
            callbacks: {
              title: (items) => `${nf(0).format(items[0].parsed.x)} кв. футів`,
              label: (item) => `${item.dataset.label}: ${fmtM(item.parsed.y)}`,
            },
          },
        },
      },
    });
  }

  // ---- вплив опцій
  function renderToggles() {
    const t = theme();
    const items = [...state.sens.toggles].sort((a, b) => b.effect - a.effect);
    const labels = items.map((d) => `${label(d.feature)}${d.current === "yes" ? " ✓" : ""}`);
    const data = items.map((d) => d.effect);
    const colors = data.map((v) => (v >= 0 ? t.s1 : t.neg));
    const ch = state.charts.chToggles;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = data;
      ch.data.datasets[0].backgroundColor = colors;
      ch.update();
      return;
    }
    makeChart("chToggles", {
      type: "bar",
      data: { labels, datasets: [{ label: "Ефект", data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.7 }] },
      options: {
        indexAxis: "y",
        scales: {
          x: axisY({ ticks: { color: t.muted, maxRotation: 0, maxTicksLimit: 5, callback: (v) => `${v > 0 ? "+" : ""}${fmtAxisM(v)}` } }),
          y: axisX({ grid: { display: false }, ticks: { color: t.ink2 } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (i) => `${i.parsed.x >= 0 ? "+" : "−"}${fmtM(Math.abs(i.parsed.x))}`,
              afterLabel: (i) => (items[i.dataIndex].current === "yes" ? "опція вже є у вашому будинку" : "опції зараз немає"),
            },
          },
        },
      },
    });
  }

  // ---- що, якщо
  function renderWhatIf() {
    if (!state.sens) return;
    const t = theme();
    const key = state.whatIf;
    let points, current, fmtX;
    if (key === "furnishing") {
      points = state.sens.furnishing;
      current = state.house.furnishingstatus;
      fmtX = vlabel;
    } else {
      points = state.sens.discrete[key];
      current = state.house[key];
      fmtX = (v) => String(v);
    }
    const labels = points.map((d) => fmtX(d.x));
    const data = points.map((d) => d.y);
    const colors = points.map((d) => (d.x === current ? t.accent : t.neutral));
    const ch = state.charts.chWhatIf;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = data;
      ch.data.datasets[0].backgroundColor = colors;
      ch.options.scales.x.title.text = key === "furnishing" ? "Меблювання" : label(key);
      ch.update();
      return;
    }
    makeChart("chWhatIf", {
      type: "bar",
      data: { labels, datasets: [{ label: "Прогноз", data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.6, maxBarThickness: 70 }] },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: label(key), color: t.muted }, ticks: { color: t.ink2 } }),
          y: axisY({ ticks: { color: t.muted, callback: fmtAxisM } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (i) => fmtM(i.parsed.y),
              afterLabel: (i) => {
                const diff = i.parsed.y - state.sens.base_price;
                if (Math.abs(diff) < 1) return "поточне значення";
                return `${diff > 0 ? "+" : "−"}${fmtM(Math.abs(diff))} до поточного`;
              },
            },
          },
        },
      },
    });
  }

  // ---- будинок на ринку
  function renderMarket() {
    if (!state.dash || !state.sens) return;
    const t = theme();
    const { counts, edges } = state.dash.dataset.price_hist;
    const p = state.sens.base_price;
    let idx = edges.findIndex((e, i) => i < edges.length - 1 && p >= e && p < edges[i + 1]);
    if (idx < 0) idx = p < edges[0] ? 0 : counts.length - 1;
    const colors = counts.map((_, i) => (i === idx ? t.accent : t.neutral));
    const ch = state.charts.chMarket;
    if (ch) {
      ch.data.datasets[0].backgroundColor = colors;
      ch.update();
      return;
    }
    const labels = counts.map((_, i) => nf(1).format((edges[i] + edges[i + 1]) / 2e6));
    makeChart("chMarket", {
      type: "bar",
      data: { labels, datasets: [{ label: "Будинків", data: counts, backgroundColor: colors, borderRadius: 3, borderSkipped: false, barPercentage: 1, categoryPercentage: 0.9 }] },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: "Ціна, млн ₹", color: t.muted }, ticks: { color: t.muted, maxRotation: 0, autoSkipPadding: 8 } }),
          y: axisY({ title: { display: true, text: "Кількість будинків", color: t.muted } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (items) => { const i = items[0].dataIndex; return `${fmtM(edges[i])} – ${fmtM(edges[i + 1])}`; },
              label: (i) => `${i.parsed.y} будинків${i.dataIndex === idxRef() ? " · ваш сегмент" : ""}`,
            },
          },
        },
      },
    });
    function idxRef() {
      const pp = state.sens.base_price;
      let k = edges.findIndex((e, i) => i < edges.length - 1 && pp >= e && pp < edges[i + 1]);
      if (k < 0) k = pp < edges[0] ? 0 : counts.length - 1;
      return k;
    }
  }

  // ---- сценарії
  async function saveScenario() {
    try {
      const res = await api("/predict/price", state.house);
      state.scenarios.push({ house: { ...state.house }, res });
      renderScenarios();
      toast(`Сценарій #${state.scenarios.length} збережено`);
    } catch (err) {
      toast(`Не вдалося зберегти: ${err.message}`);
    }
  }

  function scenarioOptions(h) {
    const on = BINARY.filter((b) => h[b] === "yes").map((b) => label(b).toLowerCase());
    return [vlabel(h.furnishingstatus), ...on].join(", ");
  }

  function renderScenarios() {
    const has = state.scenarios.length > 0;
    $("#scenarioEmpty").hidden = has;
    $("#scenarioChartBox").hidden = !has;
    $("#scenarioTableWrap").hidden = !has;
    const tbody = $("#scenarioTable tbody");
    tbody.innerHTML = "";
    state.scenarios.forEach((s, i) => {
      const h = s.house, r = s.res;
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${i + 1}</td><td>${nf(0).format(h.area)}</td>
        <td>${h.bedrooms} / ${h.bathrooms} / ${h.stories} / ${h.parking}</td>
        <td style="white-space:normal;min-width:180px">${scenarioOptions(h)}</td>
        <td class="num"><b>${fmtM(r.predicted_price)}</b></td>
        <td class="num">${fmtM(r.price_range.min)} – ${fmtM(r.price_range.max)}</td>
        <td><button class="row-del" type="button" aria-label="Видалити" data-i="${i}">×</button></td>`;
      tbody.appendChild(tr);
    });
    $$(".row-del", tbody).forEach((b) => b.addEventListener("click", () => {
      state.scenarios.splice(+b.dataset.i, 1);
      renderScenarios();
    }));
    if (!has) { state.charts.chScenarios?.destroy(); delete state.charts.chScenarios; return; }

    const t = theme();
    const labels = state.scenarios.map((_, i) => `#${i + 1}`);
    const ranges = state.scenarios.map((s) => [s.res.price_range.min, s.res.price_range.max]);
    const preds = state.scenarios.map((s) => s.res.predicted_price);
    const ch = state.charts.chScenarios;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = ranges;
      ch.data.datasets[1].data = preds;
      ch.update();
      return;
    }
    makeChart("chScenarios", {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "80% інтервал", data: ranges, backgroundColor: t.band, borderColor: t.accent, borderWidth: 1, borderRadius: 4, borderSkipped: false, barPercentage: 0.5, maxBarThickness: 120 },
          { label: "Прогноз", data: preds, type: "line", showLine: false, pointRadius: 7, pointHoverRadius: 9, pointStyle: "rectRot",
            backgroundColor: t.accent, borderColor: t.surface, borderWidth: 2 },
        ],
      },
      options: {
        indexAxis: "x",
        scales: { x: axisX({ ticks: { color: t.ink2 } }), y: axisY({ ticks: { color: t.muted, callback: fmtAxisM } }) },
        plugins: {
          legend: { position: "top", align: "end" },
          tooltip: {
            callbacks: {
              label: (i) => (i.datasetIndex === 0
                ? `Інтервал: ${fmtM(i.raw[0])} – ${fmtM(i.raw[1])}`
                : `Прогноз: ${fmtM(i.raw)}`),
            },
          },
        },
      },
    });
  }

  // ======================================================================
  //  АНАЛІЗ ДАНИХ
  // ======================================================================
  function kpi(label, value, sub = "") {
    return `<div class="kpi"><div class="kpi__label">${label}</div><div class="kpi__value">${value}</div>${sub ? `<div class="kpi__sub">${sub}</div>` : ""}</div>`;
  }

  function buildDataTab() {
    const d = state.dash.dataset, t = theme();
    $("#dataKpis").innerHTML = [
      kpi("Будинків у датасеті", nf(0).format(d.n_rows), `${Object.keys(d.categories).length + 1} вхідних ознак`),
      kpi("Медіанна ціна", fmtM(d.price["50%"]), `середня ${fmtM(d.price.mean)}`),
      kpi("Медіанна площа", `${nf(0).format(d.area["50%"])} фт²`, `≈ ${nf(0).format(d.area["50%"] * SQFT_TO_M2)} м²`),
      kpi("Діапазон цін", `${nf(1).format(d.price.min / 1e6)}–${nf(1).format(d.price.max / 1e6)} млн`, "₹, мін – макс"),
    ].join("");

    // гістограма
    const { counts, edges } = d.price_hist;
    makeChart("chHist", {
      type: "bar",
      data: {
        labels: counts.map((_, i) => nf(1).format((edges[i] + edges[i + 1]) / 2e6)),
        datasets: [{ label: "Будинків", data: counts, backgroundColor: t.s1, borderRadius: 3, borderSkipped: false, barPercentage: 1, categoryPercentage: 0.9 }],
      },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: "Ціна, млн ₹", color: t.muted }, ticks: { color: t.muted, maxRotation: 0, autoSkipPadding: 8 } }),
          y: axisY({ title: { display: true, text: "Кількість", color: t.muted } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { title: (it) => { const i = it[0].dataIndex; return `${fmtM(edges[i])} – ${fmtM(edges[i + 1])}`; }, label: (i) => `${i.parsed.y} будинків` } },
        },
      },
    });

    // scatter
    const groups = [["furnished", t.s1], ["semi-furnished", t.s2], ["unfurnished", t.s3]];
    makeChart("chScatter", {
      type: "scatter",
      data: {
        datasets: groups.map(([g, c]) => ({
          label: vlabel(g),
          data: d.scatter.filter((p) => p.furnishing === g).map((p) => ({ x: p.area, y: p.price, pref: p.prefarea })),
          backgroundColor: c, borderColor: t.surface, borderWidth: 1, pointRadius: 4, pointHoverRadius: 7,
        })),
      },
      options: {
        scales: {
          x: axisX({ type: "linear", title: { display: true, text: "Площа, кв. футів", color: t.muted }, ticks: { color: t.muted, callback: (v) => nf(0).format(v) } }),
          y: axisY({ ticks: { color: t.muted, callback: fmtAxisM } }),
        },
        plugins: {
          legend: { position: "top", align: "end" },
          tooltip: { callbacks: { label: (i) => `${i.dataset.label}: ${nf(0).format(i.raw.x)} фт², ${fmtM(i.raw.y)}${i.raw.pref === "yes" ? " · престижний район" : ""}` } },
        },
      },
    });

    // категорії
    const sel = $("#catSel");
    sel.innerHTML = Object.keys(d.categories).map((k) => `<option value="${k}" ${k === state.cat ? "selected" : ""}>${label(k)}</option>`).join("");
    sel.onchange = () => { state.cat = sel.value; renderCat(); };
    renderCat();

    // кореляція
    const corr = [...d.corr].sort((a, b) => b.corr - a.corr);
    makeChart("chCorr", {
      type: "bar",
      data: {
        labels: corr.map((c) => label(c.feature)),
        datasets: [{ label: "Кореляція", data: corr.map((c) => c.corr), backgroundColor: corr.map((c) => (c.corr >= 0 ? t.s1 : t.neg)), borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }],
      },
      options: {
        indexAxis: "y",
        scales: { x: axisY({ min: -0.4, max: 0.6 }), y: axisX({ ticks: { color: t.ink2, autoSkip: false } }) },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => `r = ${nf(2).format(i.parsed.x)}` } } },
      },
    });
  }

  function renderCat() {
    const t = theme();
    const rows = state.dash.dataset.categories[state.cat];
    const order = { no: 0, yes: 1, unfurnished: 0, "semi-furnished": 1, furnished: 2 };
    const sorted = [...rows].sort((a, b) => (order[a.value] ?? +a.value) - (order[b.value] ?? +b.value));
    const labels = sorted.map((r) => [vlabel(r.value), `n=${r.count}`]);
    const data = sorted.map((r) => r.median);
    const ch = state.charts.chCat;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = data;
      ch.data.datasets[0].counts = sorted.map((r) => r.count);
      ch.options.scales.x.title.text = label(state.cat);
      ch.update();
      return;
    }
    makeChart("chCat", {
      type: "bar",
      data: { labels, datasets: [{ label: "Медіанна ціна", data, counts: sorted.map((r) => r.count), backgroundColor: t.s1, borderRadius: 4, borderSkipped: false, barPercentage: 0.6, maxBarThickness: 90 }] },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: label(state.cat), color: t.muted }, ticks: { color: t.ink2 } }),
          y: axisY({ beginAtZero: true, ticks: { color: t.muted, callback: fmtAxisM } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (i) => `Медіана: ${fmtM(i.parsed.y)}`, afterLabel: (i) => `будинків: ${i.dataset.counts[i.dataIndex]}` } },
        },
      },
    });
  }

  // ======================================================================
  //  ЯКІСТЬ МОДЕЛІ
  // ======================================================================
  function buildModelTab() {
    const dash = state.dash, m = dash.best.metrics_test, best = dash.models.best_name, t = theme();
    const target = 7;
    $("#modelIntro").innerHTML = `Обрана модель — <b>${best}</b> (найкраща деревна модель за крос-валідацією на train). ` +
      `Метрики нижче пораховано на відкладеній тестовій вибірці (${dash.best.actual.length} будинків), яку модель не бачила під час навчання.`;
    $("#modelKpis").innerHTML = [
      kpi("R² (тест)", nf(2).format(m.R2), "частка поясненої дисперсії"),
      kpi("MAPE (тест)", pct(m["MAPE, %"]), m["MAPE, %"] <= target ? `<span class="ok">✓ ціль ≤ ${target}% досягнута</span>` : `<span class="warn">▲ ціль курсу ≤ ${target}%</span>`),
      kpi("RMSE (тест)", fmtM(m.RMSE), `MAE ${fmtM(m.MAE)}`),
      kpi("Прогнозів у межах ±10%", pct(m["у межах ±10%, %"], 0), "тестова вибірка"),
      kpi("Покриття 80% інтервалу", pct(dash.interval.test_coverage * 100, 0), `множники ×${nf(2).format(dash.interval.low_ratio)} … ×${nf(2).format(dash.interval.high_ratio)}`),
    ].join("");

    renderModels();

    // факт vs прогноз
    const a = dash.best.actual, p = dash.best.predicted;
    const lo = Math.min(...a, ...p) * 0.95, hi = Math.max(...a, ...p) * 1.03;
    const line = (k) => [{ x: lo, y: lo * k }, { x: hi, y: hi * k }];
    makeChart("chAvP", {
      type: "scatter",
      data: {
        datasets: [
          { label: "+10%", data: line(1.1), type: "line", borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: t.band },
          { label: "−10%", data: line(0.9), type: "line", borderWidth: 0, pointRadius: 0, fill: false },
          { label: "Ідеал", data: line(1), type: "line", borderColor: t.muted, borderWidth: 1.5, borderDash: [5, 4], pointRadius: 0 },
          { label: "Будинки з тесту", data: a.map((v, i) => ({ x: v, y: p[i] })), backgroundColor: t.s1, borderColor: t.surface, borderWidth: 1, pointRadius: 4.5, pointHoverRadius: 7 },
        ],
      },
      options: {
        scales: {
          x: axisX({ type: "linear", min: lo, max: hi, title: { display: true, text: "Фактична ціна", color: t.muted }, ticks: { color: t.muted, callback: fmtAxisM } }),
          y: axisY({ min: lo, max: hi, title: { display: true, text: "Прогноз", color: t.muted }, ticks: { color: t.muted, callback: fmtAxisM } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            filter: (i) => i.datasetIndex === 3,
            callbacks: {
              label: (i) => `Факт ${fmtM(i.raw.x)} → прогноз ${fmtM(i.raw.y)}`,
              afterLabel: (i) => `похибка ${i.raw.y >= i.raw.x ? "+" : ""}${nf(1).format(((i.raw.y - i.raw.x) / i.raw.x) * 100)}%`,
            },
          },
        },
      },
    });

    // важливість
    renderImp();

    // похибки
    const errs = dash.best.rel_error;
    const step = 5, from = -60, to = 60;
    const bins = [];
    for (let x = from; x < to; x += step) bins.push({ lo: x, hi: x + step, n: 0 });
    errs.forEach((e) => {
      const c = Math.max(from, Math.min(to - 0.001, e));
      bins[Math.floor((c - from) / step)].n += 1;
    });
    makeChart("chErr", {
      type: "bar",
      data: {
        labels: bins.map((b) => `${b.lo}…${b.hi}`),
        datasets: [{ label: "Будинків", data: bins.map((b) => b.n), backgroundColor: bins.map((b) => (b.lo >= -10 && b.hi <= 10 ? t.accent : t.neutral)), borderRadius: 3, borderSkipped: false, barPercentage: 1, categoryPercentage: 0.9 }],
      },
      options: {
        scales: {
          x: axisX({ title: { display: true, text: "Відносна похибка, % (синім — у межах ±10%)", color: t.muted }, ticks: { color: t.muted, maxRotation: 0, autoSkipPadding: 6, callback: (v, i) => (bins[i].lo % 20 === 0 ? `${bins[i].lo}%` : "") } }),
          y: axisY({ title: { display: true, text: "Кількість", color: t.muted } }),
        },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { title: (it) => { const b = bins[it[0].dataIndex]; return `від ${b.lo}% до ${b.hi}%`; }, label: (i) => `${i.parsed.y} будинків` } },
        },
      },
    });

    // таблиця
    const cvMap = Object.fromEntries(dash.models.cv.map((r) => [r.name, r]));
    const rows = dash.models.test.map((r) => `<tr class="${r.name === best ? "is-best" : ""}">
      <td>${r.name}${r.name === best ? " ★" : ""}</td>
      <td class="num">${cvMap[r.name] ? fmtM(cvMap[r.name]["CV RMSE"]) : "—"}</td>
      <td class="num">${fmtM(r.RMSE)}</td><td class="num">${fmtM(r.MAE)}</td>
      <td class="num">${nf(3).format(r.R2)}</td><td class="num">${pct(r["MAPE, %"])}</td>
      <td class="num">${pct(r["у межах ±10%, %"], 0)}</td></tr>`).join("");
    $("#metricsTable").innerHTML = `<thead><tr><th>Модель</th><th class="num">CV RMSE (train)</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">R²</th><th class="num">MAPE</th><th class="num">±10%</th></tr></thead><tbody>${rows}</tbody>`;

    $("#honestNote").innerHTML = `<b>Чому MAPE ≈ ${nf(0).format(m["MAPE, %"])}%, а не 5–7% з програми курсу?</b> ` +
      `Датасет містить лише ${state.dash.dataset.n_rows} будинків і 12 ознак, у ньому немає точної локації, року побудови та стану житла — ` +
      `а саме ці фактори найсильніше визначають ринкову ціну. Цю нестачу інформації не компенсує жодна модель; ` +
      `тому сервіс чесно показує 80% інтервал прогнозу замість «вигаданої» точності.`;
  }

  function renderModels() {
    const t = theme(), dash = state.dash, best = dash.models.best_name;
    const [src, key] = state.metric.split(":");
    const lowerBetter = key !== "R2";
    const rows = [...dash.models[src]].sort((a, b) => (lowerBetter ? a[key] - b[key] : b[key] - a[key]));
    const fmt = key.includes("MAPE") ? (v) => pct(v) : key === "R2" ? (v) => nf(3).format(v) : (v) => fmtM(v);
    const labels = rows.map((r) => r.name);
    const data = rows.map((r) => r[key]);
    const colors = rows.map((r) => (r.name === best ? t.accent : r.name.startsWith("Baseline") ? t.axis : t.neutral));
    const ch = state.charts.chModels;
    const xTicks = key === "R2" ? (v) => nf(1).format(v) : key.includes("MAPE") ? (v) => `${v}%` : fmtAxisM;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = data;
      ch.data.datasets[0].backgroundColor = colors;
      ch.options.scales.x.ticks.callback = xTicks;
      ch.options.plugins.tooltip.callbacks.label = (i) => fmt(i.parsed.x);
      ch.update();
      return;
    }
    makeChart("chModels", {
      type: "bar",
      data: { labels, datasets: [{ label: key, data, backgroundColor: colors, borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: { x: axisY({ ticks: { color: t.muted, callback: xTicks } }), y: axisX({ ticks: { color: t.ink2, autoSkip: false } }) },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (i) => fmt(i.parsed.x), afterLabel: (i) => (labels[i.dataIndex] === best ? "обрана модель" : "") } },
        },
      },
    });
  }

  function renderImp() {
    const t = theme();
    const raw = state.dash.importance[state.imp];
    $("#impNote").textContent = state.imp === "permutation"
      ? "На скільки зростає RMSE на тесті, якщо випадково перемішати ознаку."
      : "Частка розбиттів/виграшу в деревах (нормовано до 1). Зміщена на користь числових ознак.";
    const rows = [...raw].sort((a, b) => b.value - a.value);
    const labels = rows.map((r) => label(r.feature));
    const data = rows.map((r) => r.value);
    const fmt = state.imp === "permutation" ? (v) => `+${fmtM(v)} до RMSE` : (v) => pct(v * 100);
    const ticks = state.imp === "permutation" ? (v) => nf(2).format(v / 1e6) : (v) => `${nf(0).format(v * 100)}%`;
    const ch = state.charts.chImp;
    if (ch) {
      ch.data.labels = labels;
      ch.data.datasets[0].data = data;
      ch.options.scales.x.ticks.callback = ticks;
      ch.options.scales.x.title.text = state.imp === "permutation" ? "Зростання RMSE, млн ₹" : "Частка важливості";
      ch.options.plugins.tooltip.callbacks.label = (i) => fmt(i.parsed.x);
      ch.update();
      return;
    }
    makeChart("chImp", {
      type: "bar",
      data: { labels, datasets: [{ label: "Важливість", data, backgroundColor: t.s1, borderRadius: 4, borderSkipped: false, barPercentage: 0.75 }] },
      options: {
        indexAxis: "y",
        scales: {
          x: axisY({ title: { display: true, text: "Зростання RMSE, млн ₹", color: t.muted }, ticks: { color: t.muted, callback: ticks } }),
          y: axisX({ ticks: { color: t.ink2, autoSkip: false } }),
        },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => fmt(i.parsed.x) } } },
      },
    });
  }

  // ======================================================================
  //  API
  // ======================================================================
  function bindApi() {
    let endpoint = "/predict/price";
    $("#apiBody").addEventListener("input", (e) => { e.target.dataset.touched = "1"; });
    segmented("#apiSel", (v) => {
      endpoint = v;
      $("#apiBody").disabled = v !== "/predict/price";
      $("#apiBody").style.opacity = v === "/predict/price" ? 1 : 0.5;
    });
    $("#apiSend").addEventListener("click", async () => {
      const status = $("#apiStatus"), out = $("#apiOut");
      status.className = "status"; status.textContent = "…";
      try {
        const opts = endpoint === "/predict/price"
          ? { method: "POST", headers: { "Content-Type": "application/json" }, body: $("#apiBody").value }
          : {};
        const t0 = performance.now();
        const r = await fetch(endpoint, opts);
        const ms = Math.round(performance.now() - t0);
        const text = await r.text();
        let pretty = text;
        try { pretty = JSON.stringify(JSON.parse(text), null, 2); } catch (e) { /* не JSON */ }
        status.textContent = `${r.status} ${r.statusText || ""} · ${ms} мс`;
        status.classList.add(r.ok ? "ok" : "err");
        out.textContent = pretty;
      } catch (err) {
        status.textContent = "мережева помилка"; status.classList.add("err");
        out.textContent = String(err);
      }
    });
  }

  // ======================================================================
  //  ВКЛАДКИ, ТЕМА, СТАРТ
  // ======================================================================
  function showTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.tab === name));
    $$(".panel").forEach((p) => p.classList.toggle("is-active", p.id === `tab-${name}`));
    try { localStorage.setItem("tab", name); } catch (e) { /* немає сховища */ }
    if (!state.dash) return;
    if (name === "data" && !state.built.has("data")) { buildDataTab(); state.built.add("data"); }
    if (name === "model" && !state.built.has("model")) { buildModelTab(); state.built.add("model"); }
  }

  function rebuildAll() {
    applyDefaults();
    Object.values(state.charts).forEach((c) => c.destroy());
    state.charts = {};
    if (state.sens) { renderAreaChart(); renderToggles(); renderWhatIf(); renderMarket(); }
    renderScenarios();
    if (state.built.has("data")) buildDataTab();
    if (state.built.has("model")) buildModelTab();
  }

  function bindTheme() {
    $("#themeToggle").addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.dataset.theme
        ? root.dataset.theme === "dark"
        : matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = isDark ? "light" : "dark";
      try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* немає сховища */ }
      rebuildAll();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (!document.documentElement.dataset.theme) rebuildAll();
    });
  }

  async function init() {
    applyDefaults();
    bindForm();
    bindApi();
    bindTheme();
    segmented("#metricSel", (v) => { state.metric = v; if (state.dash) renderModels(); });
    segmented("#impSel", (v) => { state.imp = v; if (state.dash) renderImp(); });
    $$(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
    document.addEventListener("model-activated", () => refresh());   // нова версія моделі -> перерахувати калькулятор
    syncForm();
    renderScenarios();

    try {
      state.dash = await api("/api/dashboard");
    } catch (err) {
      ["#tab-data", "#tab-model"].forEach((id) => {
        $(id).insertAdjacentHTML("afterbegin", `<div class="note">Дані для графіків недоступні: ${err.message}</div>`);
      });
    }
    await refresh();
    let tab = "calc";
    try { tab = localStorage.getItem("tab") || "calc"; } catch (e) { /* немає сховища */ }
    showTab(tab);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
