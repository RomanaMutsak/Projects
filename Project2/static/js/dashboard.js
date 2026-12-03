/* Дашборд прогнозування попиту: Chart.js 4 + REST API (Flask). */
(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const charts = {};
  let DASH = null, INFO = null, FC = null;

  // ---------------------------------------------------------------- утиліти
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* приватний режим */ } },
  };
  const fmt = (v, d = 0) => v == null ? "–" : Number(v).toLocaleString("uk-UA", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v, d = 2) => v == null ? "–" : `${fmt(v, d)}%`;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const alpha = (hex, a) => {
    const h = hex.replace("#", ""); const n = parseInt(h.length === 3 ? h.replace(/./g, "$&$&") : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  };
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const DOW = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"];
  const MON = ["Січ", "Лют", "Бер", "Кві", "Тра", "Чер", "Лип", "Сер", "Вер", "Жов", "Лис", "Гру"];
  const shortDate = (s) => { const [y, m, d] = s.split("-"); return `${+d} ${MON[+m - 1].toLowerCase()} ${y.slice(2)}`; };

  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 2800);
  }

  async function api(path, body) {
    const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(path, opt);
    const data = await r.json();
    if (!r.ok) throw Object.assign(new Error(data.error || r.statusText), { data, status: r.status });
    return data;
  }

  // ---------------------------------------------------------------- тема і Chart.js
  function palette() {
    return { ink: css("--ink"), ink2: css("--ink-2"), ink3: css("--ink-3"), line: css("--line"), s1: css("--s1"), s2: css("--s2"),
      s3: css("--s3"), s4: css("--s4"), neg: css("--neg"), bar: css("--neutral-bar"), hist: css("--hist"), surface: css("--surface") };
  }
  function applyChartDefaults() {
    const p = palette();
    Chart.defaults.color = p.ink2;
    Chart.defaults.borderColor = p.line;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.font.size = 12;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.plugins.legend.labels.boxWidth = 12;
    Chart.defaults.plugins.legend.labels.boxHeight = 12;
    Chart.defaults.plugins.tooltip.backgroundColor = p.ink;
    Chart.defaults.plugins.tooltip.titleColor = p.surface;
    Chart.defaults.plugins.tooltip.bodyColor = p.surface;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.cornerRadius = 8;
    Chart.defaults.elements.bar.borderRadius = 4;
    Chart.defaults.elements.point.radius = 0;
    Chart.defaults.elements.point.hoverRadius = 4;
    Chart.defaults.elements.line.borderWidth = 2;
  }
  function makeChart(id, config) {
    if (charts[id]) charts[id].destroy();
    charts[id] = new Chart(document.getElementById(id), config);
    return charts[id];
  }
  const gridY = (extra = {}) => ({ grid: { color: palette().line }, border: { display: false }, ticks: { callback: (v) => fmt(v) }, ...extra });
  const noGrid = (extra = {}) => ({ grid: { display: false }, border: { display: false }, ...extra });

  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    store.set("demand-theme", t);
    applyChartDefaults();
    renderAll();
  }
  function initTheme() {
    const saved = store.get("demand-theme", null);
    const sys = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    document.documentElement.dataset.theme = saved || sys;
    $("#theme-toggle").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  }

  // ---------------------------------------------------------------- вкладки
  let renderedTabs = new Set();
  function showTab(name) {
    $$(".tab").forEach((b) => { const on = b.dataset.tab === name; b.classList.toggle("active", on); b.setAttribute("aria-selected", on); });
    $$(".panel").forEach((p) => { const on = p.id === `tab-${name}`; p.hidden = !on; p.classList.toggle("active", on); });
    store.set("demand-tab", name);
    if (!renderedTabs.has(name)) { renderTab(name); renderedTabs.add(name); }
  }
  function renderTab(name) {
    if (name === "forecast" && FC) renderForecast();
    if (name === "data" && DASH) renderData();
    if (name === "quality" && DASH) renderQuality();
  }
  function renderAll() {
    renderedTabs = new Set([store.get("demand-tab", "forecast")]);
    renderTab(store.get("demand-tab", "forecast"));
  }

  // ================================================================ ПРОГНОЗ
  const state = { store: "all", item: "all", horizon: 30 };

  function setupForecastControls() {
    const ss = $("#sel-store"), si = $("#sel-item");
    INFO.stores.forEach((s) => ss.add(new Option(`Магазин ${s}`, s)));
    for (let i = INFO.items[0]; i <= INFO.items[1]; i++) si.add(new Option(`Товар ${i}`, i));
    const range = $("#horizon");
    const syncRange = () => {
      const v = +range.value; $("#h-val").textContent = v;
      range.style.setProperty("--fill", `${((v - range.min) / (range.max - range.min)) * 100}%`);
      $$("#h-presets button").forEach((b) => b.classList.toggle("on", +b.dataset.h === v));
    };
    const refresh = debounce(loadForecast, 180);
    ss.addEventListener("change", () => { state.store = ss.value; loadForecast(); });
    si.addEventListener("change", () => { state.item = si.value; loadForecast(); });
    range.addEventListener("input", () => { syncRange(); state.horizon = +range.value; refresh(); });
    $$("#h-presets button").forEach((b) => b.addEventListener("click", () => { range.value = b.dataset.h; syncRange(); state.horizon = +b.dataset.h; loadForecast(); }));
    $("#show-ly").addEventListener("change", renderForecast);
    $("#show-band").addEventListener("change", renderForecast);
    $("#btn-sim").addEventListener("click", simulateWeek);
    $("#btn-reset").addEventListener("click", resetData);
    syncRange();
  }

  async function loadForecast() {
    const body = { store: state.store === "all" ? "all" : +state.store, item: state.item === "all" ? "all" : +state.item, horizon: state.horizon };
    try {
      FC = await api("/forecast", body);
      renderForecast();
    } catch (e) { toast(`Помилка прогнозу: ${e.message}`); }
  }

  function selectionLabel() {
    const s = FC.selection;
    if (s.store === "all" && s.item === "all") return "уся мережа";
    if (s.store === "all") return `товар ${s.item}, усі магазини`;
    if (s.item === "all") return `магазин ${s.store}, усі товари`;
    return `магазин ${s.store}, товар ${s.item}`;
  }

  function renderForecast() {
    if (!FC) return;
    const p = palette();
    const d = FC;
    $("#k-total").textContent = fmt(d.total);
    $("#k-period").textContent = `${shortDate(d.start)} – ${shortDate(d.end)}`;
    $("#k-range").textContent = `${fmt(d.total_low)} – ${fmt(d.total_high)}`;
    const yoy = d.last_year.total ? (d.total / d.last_year.total - 1) * 100 : null;
    const ky = $("#k-yoy");
    ky.textContent = yoy == null ? "–" : `${yoy >= 0 ? "+" : "−"}${fmt(Math.abs(yoy), 1)}%`;
    ky.className = `kpi-value ${yoy == null ? "" : yoy >= 0 ? "up" : "down"}`;
    $("#k-ly").textContent = `торік: ${fmt(d.last_year.total)} од.`;
    $("#k-avg").textContent = fmt(d.total / d.horizon, d.total / d.horizon < 100 ? 1 : 0);
    const peakIdx = d.forecast.indexOf(Math.max(...d.forecast));
    $("#k-peak").textContent = `пік: ${shortDate(d.dates[peakIdx])} (${fmt(d.forecast[peakIdx])})`;
    $("#fc-title").textContent = `Історія продажів і прогноз — ${selectionLabel()}`;

    // основний графік: історія + прогноз + інтервал + торік
    // історію показуємо пропорційно горизонту: від 8 тижнів до півроку
    const keep = Math.min(d.history.dates.length, Math.max(56, d.horizon * 2));
    const hDates = d.history.dates.slice(-keep), hSales = d.history.sales.slice(-keep);
    const labels = [...hDates, ...d.dates];
    const nH = hDates.length;
    const pad = (arr, before) => [...Array(before).fill(null), ...arr];
    const hist = [...hSales, ...Array(d.dates.length).fill(null)];
    const fc = pad(d.forecast, nH); fc[nH - 1] = hSales[nH - 1];
    const ds = [
      { label: "Факт", data: hist, borderColor: p.hist, borderWidth: 1.5, order: 3 },
      { label: "Прогноз", data: fc, borderColor: p.s1, borderWidth: 2.5, order: 1 },
    ];
    if ($("#show-band").checked) {
      ds.push({ label: "Нижня межа 80%", data: pad(d.low, nH), borderWidth: 0, pointRadius: 0, fill: false, order: 4 });
      ds.push({ label: "Інтервал 80%", data: pad(d.high, nH), borderWidth: 0, pointRadius: 0, backgroundColor: alpha(p.s1, 0.16), fill: "-1", order: 4 });
    }
    if ($("#show-ly").checked) {
      ds.push({ label: "Торік", data: pad(d.last_year.sales, nH), borderColor: p.s2, borderWidth: 1.5, borderDash: [5, 4], order: 2 });
    }
    makeChart("ch-forecast", {
      type: "line", data: { labels, datasets: ds },
      options: {
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { filter: (it) => it.text !== "Нижня межа 80%", sort: (a, b) => a.datasetIndex - b.datasetIndex } },
          tooltip: { filter: (it) => it.raw != null && it.dataset.label !== "Нижня межа 80%",
            callbacks: { title: (it) => shortDate(it[0].label), label: (it) => ` ${it.dataset.label}: ${fmt(it.raw, d.selection.store !== "all" && d.selection.item !== "all" ? 1 : 0)}` } },
        },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 9, autoSkip: true, maxRotation: 0, callback(v) { return shortDate(this.getLabelForValue(v)); } } }), y: gridY({ beginAtZero: false }) },
      },
    });

    // розподіл за товарами / магазинами
    const by = d.by_item || d.by_store;
    const isItem = !!d.by_item;
    $("#by-title").textContent = isItem ? (d.selection.store === "all" ? "Прогноз за товарами" : `Товари магазину ${d.selection.store}`) : `Товар ${d.selection.item} у магазинах`;
    if (by) {
      const top = isItem ? by.slice(0, 15) : by;
      makeChart("ch-by", {
        type: "bar",
        data: { labels: top.map((r) => (isItem ? `т.${r.item}` : `маг. ${r.store}`)), datasets: [{ label: "Прогноз, од.", data: top.map((r) => r.total), backgroundColor: top.map((_, i) => (i < 3 ? p.s1 : alpha(p.s1, 0.45))) }] },
        options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => ` ${fmt(it.raw)} од.` } } },
          scales: { x: gridY(), y: noGrid({ ticks: { autoSkip: false } }) } },
      });
      if (isItem && by.length > 15) $("#by-title").textContent += " (топ-15)";
    } else {
      makeChart("ch-by", {
        type: "bar", data: { labels: ["Прогноз", "Торік"], datasets: [{ data: [d.total, d.last_year.total], backgroundColor: [p.s1, p.s2] }] },
        options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => ` ${fmt(it.raw)} од.` } } }, scales: { x: gridY(), y: noGrid() } },
      });
      $("#by-title").textContent = "Прогноз проти того самого періоду торік";
    }

    // за днями тижня
    const sums = Array(7).fill(0), cnt = Array(7).fill(0), lys = Array(7).fill(0), lyc = Array(7).fill(0);
    d.dates.forEach((s, i) => { const w = (new Date(`${s}T12:00:00`).getDay() + 6) % 7; sums[w] += d.forecast[i]; cnt[w]++; });
    d.last_year.dates.forEach((s, i) => { if (d.last_year.sales[i] == null) return; const w = (new Date(`${s}T12:00:00`).getDay() + 6) % 7; lys[w] += d.last_year.sales[i]; lyc[w]++; });
    makeChart("ch-fdow", {
      type: "bar",
      data: { labels: DOW, datasets: [
        { label: "Прогноз", data: sums.map((v, i) => (cnt[i] ? v / cnt[i] : null)), backgroundColor: DOW.map((_, i) => (i >= 5 ? p.s2 : p.s1)) },
        { label: "Торік", data: lys.map((v, i) => (lyc[i] ? v / lyc[i] : null)), backgroundColor: p.bar },
      ] },
      options: { plugins: { legend: { display: true }, tooltip: { callbacks: { label: (it) => ` ${it.dataset.label}: ${fmt(it.raw, 1)}` } } }, scales: { x: noGrid(), y: gridY({ beginAtZero: true }) } },
    });
    $("#last-date").textContent = shortDate(INFO.data_last_date);
  }

  async function refreshInfo() {
    INFO = await api("/model/info");
    const h = await api("/health");
    const b = $("#upd-status");
    b.textContent = h.appended_days ? `додано днів: ${h.appended_days} · дані до ${shortDate(h.last_date)}` : "історичні дані";
    b.classList.toggle("live", !!h.appended_days);
    $("#last-date").textContent = shortDate(INFO.data_last_date);
  }

  async function simulateWeek() {
    const btn = $("#btn-sim"); btn.disabled = true; btn.textContent = "Оновлення…";
    try {
      const r = await api("/data/append", { simulate_days: 7 });
      await refreshInfo(); await loadForecast();
      toast(`Додано ${fmt(r.added_rows)} записів; прогноз тепер починається з ${shortDate(r.forecast_start)}`);
    } catch (e) { toast(`Помилка: ${(e.data && e.data.details && e.data.details[0]) || e.message}`); }
    finally { btn.disabled = false; btn.textContent = "Додати тиждень нових продажів"; }
  }
  async function resetData() {
    try { await api("/data/reset", {}); await refreshInfo(); await loadForecast(); toast("Повернуто вихідні дані (до 31.12.2017)"); }
    catch (e) { toast(`Помилка: ${e.message}`); }
  }

  // ================================================================ АНАЛІЗ ДАНИХ
  let weeklyMode = "raw", itemsSort = "id";
  function renderData() {
    const p = palette(), ds = DASH.dataset;
    $("#d-rows").textContent = fmt(ds.n_rows);
    $("#d-period").textContent = `${shortDate(ds.start)} – ${shortDate(ds.end)}`;
    $("#d-series").textContent = `${ds.n_stores} × ${ds.n_items}`;
    $("#d-series-sub").textContent = `= ${ds.n_stores * ds.n_items} часових рядів`;
    $("#d-total").textContent = `${fmt(ds.total_sales / 1e6, 1)} млн`;

    const w = ds.weekly;
    const smooth = (arr, k) => arr.map((_, i) => (i < k - 1 ? null : arr.slice(i - k + 1, i + 1).reduce((a, b) => a + b, 0) / k));
    const wd = weeklyMode === "raw" ? w.sales : smooth(w.sales, 13);
    makeChart("ch-weekly", {
      type: "line",
      data: { labels: w.dates, datasets: [{ label: weeklyMode === "raw" ? "Продажі за тиждень" : "Середнє за 13 тижнів", data: wd, borderColor: p.s1, backgroundColor: alpha(p.s1, 0.1), fill: true, tension: 0.25 }] },
      options: { interaction: { mode: "index", intersect: false }, plugins: { legend: { display: false }, tooltip: { callbacks: { title: (it) => `тиждень до ${shortDate(it[0].label)}`, label: (it) => ` ${fmt(it.raw)} од.` } } },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 10, maxRotation: 0, callback(v) { const l = this.getLabelForValue(v); return l.slice(0, 7); } } }), y: gridY() } },
    });

    const years = Object.keys(ds.yearly), yv = Object.values(ds.yearly);
    makeChart("ch-years", {
      type: "bar", data: { labels: years, datasets: [{ data: yv.map((v) => v / 1e6), backgroundColor: years.map((_, i) => (i === years.length - 1 ? p.s1 : alpha(p.s1, 0.5))) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => { const i = it.dataIndex; const g = i ? ` (${yv[i] > yv[i - 1] ? "+" : ""}${fmt((yv[i] / yv[i - 1] - 1) * 100, 1)}%)` : ""; return ` ${fmt(it.raw, 2)} млн од.${g}`; } } } },
        scales: { x: noGrid(), y: gridY({ ticks: { callback: (v) => `${fmt(v, 1)} млн` } }) } },
    });
    makeChart("ch-dow", {
      type: "bar", data: { labels: DOW, datasets: [{ data: ds.dow, backgroundColor: DOW.map((_, i) => (i >= 5 ? p.s2 : p.s1)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => ` ${fmt(it.raw, 1)} од./день` } } }, scales: { x: noGrid(), y: gridY({ beginAtZero: true }) } },
    });
    const mMax = Math.max(...ds.month);
    makeChart("ch-month", {
      type: "bar", data: { labels: MON, datasets: [{ data: ds.month, backgroundColor: ds.month.map((v) => (v === mMax ? p.s2 : p.s1)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => ` ${fmt(it.raw, 1)} од./день` } } }, scales: { x: noGrid(), y: gridY({ beginAtZero: true }) } },
    });
    const st = Object.entries(ds.stores).sort((a, b) => b[1] - a[1]);
    makeChart("ch-stores", {
      type: "bar", data: { labels: st.map(([k]) => `маг. ${k}`), datasets: [{ data: st.map(([, v]) => v / 1e3), backgroundColor: st.map((_, i) => (i < 3 ? p.s1 : alpha(p.s1, 0.45))) }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (it) => ` ${fmt(it.raw)} тис. од.` } } }, scales: { x: gridY(), y: noGrid({ ticks: { autoSkip: false } }) } },
    });
    let it = Object.entries(ds.items).map(([k, v]) => [+k, v]);
    if (itemsSort === "val") it.sort((a, b) => b[1] - a[1]);
    makeChart("ch-items", {
      type: "bar", data: { labels: it.map(([k]) => k), datasets: [{ data: it.map(([, v]) => v / 1e3), backgroundColor: p.s1 }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (x) => `Товар ${x[0].label}`, label: (x) => ` ${fmt(x.raw)} тис. од.` } } },
        scales: { x: noGrid({ ticks: { autoSkip: true, maxRotation: 0 } }), y: gridY() } },
    });

    const pr = DASH.prophet;
    makeChart("ch-trend", {
      type: "line", data: { labels: pr.trend.dates, datasets: [{ data: pr.trend.values, borderColor: p.s1 }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (x) => shortDate(x[0].label), label: (x) => ` тренд: ${fmt(x.raw)} од./день` } } },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 6, maxRotation: 0, callback(v) { return this.getLabelForValue(v).slice(0, 7); } } }), y: gridY() } },
    });
    makeChart("ch-pweekly", {
      type: "bar", data: { labels: DOW, datasets: [{ data: pr.weekly.map((v) => v * 100), backgroundColor: pr.weekly.map((v) => (v >= 0 ? p.s1 : p.neg)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (x) => ` ${x.raw >= 0 ? "+" : ""}${fmt(x.raw, 1)}% до тренду` } } }, scales: { x: noGrid(), y: gridY({ ticks: { callback: (v) => `${v}%` } }) } },
    });
    const doyLabel = (doy) => { const dt = new Date(Date.UTC(2017, 0, doy)); return `${dt.getUTCDate()} ${MON[dt.getUTCMonth()].toLowerCase()}`; };
    makeChart("ch-pyearly", {
      type: "line", data: { labels: pr.yearly.doy.map(doyLabel), datasets: [{ data: pr.yearly.values.map((v) => v * 100), borderColor: p.s3, backgroundColor: alpha(p.s3, 0.12), fill: "origin", tension: 0.3 }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (x) => ` ${x.raw >= 0 ? "+" : ""}${fmt(x.raw, 1)}% до тренду` } } },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 7, maxRotation: 0 } }), y: gridY({ ticks: { callback: (v) => `${v}%` } }) } },
    });
  }

  // ================================================================ ЯКІСТЬ МОДЕЛІ
  let cmpMode = "test";
  const testShow = { hybrid: true, prophet: false, naive: false };
  const shortName = (n) => n.replace("Сезонний наївний (рік тому)", "Наївний (торік)").replace("Гібрид Prophet + LightGBM", "Гібрид").replace(" (top-down)", "");

  function renderQuality() {
    const p = palette(), M = DASH.models, best = M.best_name;
    const bt = M.test.find((r) => r.name === best) || M.test[0];
    const naive = M.test.find((r) => r.name.startsWith("Сезонний"));
    $("#q-smape").textContent = pct(bt["SMAPE, %"]);
    $("#q-smape-sub").textContent = naive ? `наївний прогноз: ${pct(naive["SMAPE, %"])}` : "тестовий квартал";
    $("#q-wape").textContent = pct(bt["WAPE, %"]);
    $("#q-chain").textContent = pct(INFO.metrics_test_chain["SMAPE, %"]);
    const bias = bt["Bias, %"]; $("#q-bias").textContent = `${bias >= 0 ? "+" : "−"}${fmt(Math.abs(bias), 2)}%`;

    // тестовий квартал
    const t = DASH.test;
    const ds = [{ label: "Факт", data: t.actual, borderColor: p.hist, borderWidth: 2 }];
    if (testShow.hybrid) ds.push({ label: "Гібрид Prophet + LightGBM", data: t.hybrid, borderColor: p.s1, borderWidth: 2.5 });
    if (testShow.prophet) ds.push({ label: "Prophet (top-down)", data: t.prophet, borderColor: p.s3, borderWidth: 1.5 });
    if (testShow.naive) ds.push({ label: "Наївний (торік)", data: t.naive, borderColor: p.s2, borderWidth: 1.5, borderDash: [5, 4] });
    makeChart("ch-test", {
      type: "line", data: { labels: t.dates, datasets: ds },
      options: { interaction: { mode: "index", intersect: false },
        plugins: { tooltip: { callbacks: { title: (x) => shortDate(x[0].label), label: (x) => ` ${x.dataset.label}: ${fmt(x.raw)}` } } },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 8, maxRotation: 0, callback(v) { return shortDate(this.getLabelForValue(v)); } } }), y: gridY() } },
    });

    // порівняння моделей
    const rows = cmpMode === "test" ? M.test.map((r) => ({ name: r.name, v: r["SMAPE, %"] })) : M.cv.map((r) => ({ name: r.name, v: r["CV SMAPE, %"], sd: r["CV SMAPE std"] }));
    rows.sort((a, b) => a.v - b.v);
    makeChart("ch-models", {
      type: "bar", data: { labels: rows.map((r) => shortName(r.name)), datasets: [{ data: rows.map((r) => r.v), backgroundColor: rows.map((r, i) => (i === 0 ? p.s1 : r.name.startsWith("Сезонний") ? p.bar : alpha(p.s1, 0.45))) }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (x) => ` SMAPE ${pct(x.raw, 3)}${rows[x.dataIndex].sd != null ? ` ± ${fmt(rows[x.dataIndex].sd, 3)}` : ""}` } } },
        scales: { x: gridY({ beginAtZero: true, ticks: { callback: (v) => `${v}%` } }), y: noGrid({ ticks: { autoSkip: false } }) } },
    });

    // фолди
    const models = [...new Set(M.cv_folds.map((r) => r.model))];
    const folds = [...new Set(M.cv_folds.map((r) => r.fold))].sort();
    const colors = [p.bar, p.s3, p.s4, p.s2, p.s1];
    const order = M.cv.map((r) => r.name).reverse();
    makeChart("ch-folds", {
      type: "bar",
      data: { labels: folds.map((f) => `Фолд ${f}`), datasets: order.filter((m) => models.includes(m)).map((m, i) => ({
        label: shortName(m), data: folds.map((f) => (M.cv_folds.find((r) => r.model === m && r.fold === f) || {}).smape), backgroundColor: colors[i % colors.length] })) },
      options: { plugins: { tooltip: { callbacks: { label: (x) => ` ${x.dataset.label}: ${pct(x.raw, 3)}` } } }, scales: { x: noGrid(), y: gridY({ beginAtZero: false, min: 10, ticks: { callback: (v) => `${v}%` } }) } },
    });

    // таблиця метрик
    const tbl = $("#tbl-models");
    if (cmpMode === "test") {
      $("#tbl-note").textContent = "тестовий квартал, рівень «товар у магазині»";
      tbl.innerHTML = `<thead><tr><th>Модель</th><th class="num">SMAPE, %</th><th class="num">WAPE, %</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">Bias, %</th></tr></thead><tbody>${
        M.test.map((r) => `<tr class="${r.name === best ? "best" : ""}"><td>${r.name}</td><td class="num">${fmt(r["SMAPE, %"], 3)}</td><td class="num">${fmt(r["WAPE, %"], 3)}</td><td class="num">${fmt(r.MAE, 3)}</td><td class="num">${fmt(r.RMSE, 3)}</td><td class="num">${fmt(r["Bias, %"], 2)}</td></tr>`).join("")}</tbody>`;
    } else {
      $("#tbl-note").textContent = "середнє за 3 фолдами крос-валідації";
      tbl.innerHTML = `<thead><tr><th>Модель</th><th class="num">CV SMAPE, %</th><th class="num">± std</th><th class="num">CV WAPE, %</th><th class="num">CV MAE</th><th class="num">CV RMSE</th><th class="num">CV Bias, %</th></tr></thead><tbody>${
        M.cv.map((r, i) => `<tr class="${i === 0 ? "best" : ""}"><td>${r.name}</td><td class="num">${fmt(r["CV SMAPE, %"], 3)}</td><td class="num">${fmt(r["CV SMAPE std"], 3)}</td><td class="num">${fmt(r["CV WAPE, %"], 3)}</td><td class="num">${fmt(r["CV MAE"], 3)}</td><td class="num">${fmt(r["CV RMSE"], 3)}</td><td class="num">${fmt(r["CV Bias, %"], 2)}</td></tr>`).join("")}</tbody>`;
    }

    // похибка за горизонтом / магазином / днем тижня
    makeChart("ch-horizon", {
      type: "line", data: { labels: t.by_horizon.map((_, i) => i + 1), datasets: [{ data: t.by_horizon, borderColor: p.s1, backgroundColor: alpha(p.s1, 0.1), fill: true, tension: 0.2 }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (x) => `${x[0].label}-й день наперед`, label: (x) => ` SMAPE ${pct(x.raw)}` } } },
        scales: { x: noGrid({ ticks: { maxTicksLimit: 8, maxRotation: 0 } }), y: gridY({ ticks: { callback: (v) => `${v}%` } }) } },
    });
    const bs = Object.entries(t.by_store);
    const bsMax = Math.max(...bs.map(([, v]) => v));
    makeChart("ch-qstore", {
      type: "bar", data: { labels: bs.map(([k]) => k), datasets: [{ data: bs.map(([, v]) => v), backgroundColor: bs.map(([, v]) => (v === bsMax ? p.s2 : p.s1)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (x) => `Магазин ${x[0].label}`, label: (x) => ` SMAPE ${pct(x.raw)}` } } },
        scales: { x: noGrid(), y: gridY({ beginAtZero: true, ticks: { callback: (v) => `${v}%` } }) } },
    });
    makeChart("ch-qdow", {
      type: "bar", data: { labels: DOW, datasets: [{ data: t.by_dow, backgroundColor: DOW.map((_, i) => (i >= 5 ? p.s2 : p.s1)) }] },
      options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (x) => ` SMAPE ${pct(x.raw)}` } } }, scales: { x: noGrid(), y: gridY({ beginAtZero: true, ticks: { callback: (v) => `${v}%` } }) } },
    });

    // важливість ознак
    const imp = [...DASH.importance].sort((a, b) => b.value - a.value);
    makeChart("ch-imp", {
      type: "bar", data: { labels: imp.map((r) => r.feature), datasets: [{ data: imp.map((r) => r.value * 100), backgroundColor: imp.map((r) => (r.feature === "prophet_base" ? p.s2 : p.s1)) }] },
      options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (x) => ` ${fmt(x.raw, 2)}% gain` } } },
        scales: { x: gridY({ ticks: { callback: (v) => `${v}%` } }), y: noGrid({ ticks: { autoSkip: false, font: { family: "ui-monospace, Menlo, Consolas, monospace", size: 11 } } }) } },
    });

    // інтервали
    const lvl = { item: "Товар у магазині", store: "Магазин (усі товари)", chain: "Уся мережа" };
    $("#tbl-int").innerHTML = `<thead><tr><th>Рівень</th><th class="num">Нижня межа</th><th class="num">Верхня межа</th><th class="num">Покриття на тесті</th></tr></thead><tbody>${
      Object.entries(DASH.intervals).map(([k, v]) => `<tr><td>${lvl[k] || k}</td><td class="num">×${fmt(v.low, 3)}</td><td class="num">×${fmt(v.high, 3)}</td><td class="num">${pct(v.test_coverage * 100, 1)}</td></tr>`).join("")}</tbody>`;

    // сітка гіперпараметрів
    const g = DASH.models.grid;
    $("#tbl-grid").innerHTML = `<thead><tr><th>№</th><th class="num">num_leaves</th><th class="num">learning_rate</th><th class="num">дерев</th><th class="num">min_child</th><th class="num">CV SMAPE</th></tr></thead><tbody>${
      g.map((r, i) => `<tr class="${i === 0 ? "best" : ""}"><td>${r["конфігурація"]}</td><td class="num">${r.num_leaves}</td><td class="num">${r.learning_rate}</td><td class="num">${r.n_estimators}</td><td class="num">${r.min_child_samples}</td><td class="num">${fmt(r["CV SMAPE, %"], 3)}%</td></tr>`).join("")}</tbody>`;
  }

  // ================================================================ API
  const EXAMPLES = {
    one: { method: "POST", path: "/forecast", body: { store: 1, item: 1, horizon: 14 } },
    store: { method: "POST", path: "/forecast", body: { store: 2, item: "all", horizon: 30 } },
    bad: { method: "POST", path: "/forecast", body: { store: 42, item: "x", horizon: 400 } },
    info: { method: "GET", path: "/model/info", body: null },
  };
  function setupApi() {
    const set = (k) => {
      const ex = EXAMPLES[k];
      $$("#api-examples button").forEach((b) => b.classList.toggle("on", b.dataset.ex === k));
      $("#api-method").textContent = ex.method; $("#api-method").className = `m ${ex.method.toLowerCase()}`;
      $("#api-path").textContent = ex.path;
      const ta = $("#api-body"); ta.value = ex.body ? JSON.stringify(ex.body, null, 2) : ""; ta.disabled = !ex.body;
      ta.placeholder = ex.body ? "" : "GET-запит без тіла";
    };
    $$("#api-examples button").forEach((b) => b.addEventListener("click", () => set(b.dataset.ex)));
    $("#api-send").addEventListener("click", async () => {
      const path = $("#api-path").textContent, method = $("#api-method").textContent, st = $("#api-status");
      let body;
      if (method === "POST") { try { body = JSON.parse($("#api-body").value); } catch { st.textContent = "Невалідний JSON"; st.className = "status err"; return; } }
      const t0 = performance.now();
      try {
        const r = await fetch(path, method === "POST" ? { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
        const data = await r.json();
        st.textContent = `${r.status} ${r.ok ? "OK" : "помилка"} · ${Math.round(performance.now() - t0)} мс`;
        st.className = `status ${r.ok ? "ok" : "err"}`;
        if (data.history) data.history = { dates: `[${data.history.dates.length} дат]`, sales: `[${data.history.sales.length} значень]` };
        if (data.last_year) data.last_year = { ...data.last_year, dates: `[${data.last_year.dates.length} дат]`, sales: `[${data.last_year.sales.length} значень]` };
        $("#api-resp").textContent = JSON.stringify(data, null, 2);
      } catch (e) { st.textContent = e.message; st.className = "status err"; }
    });
    set("one");
  }

  // ================================================================ старт
  async function init() {
    initTheme();
    applyChartDefaults();
    $$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
    $("#weekly-mode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; weeklyMode = b.dataset.m; $$("#weekly-mode button").forEach((x) => x.classList.toggle("on", x === b)); renderData(); });
    $("#items-sort").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; itemsSort = b.dataset.s; $$("#items-sort button").forEach((x) => x.classList.toggle("on", x === b)); renderData(); });
    $("#cmp-mode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; cmpMode = b.dataset.m; $$("#cmp-mode button").forEach((x) => x.classList.toggle("on", x === b)); renderQuality(); });
    $$("#test-toggles input").forEach((c) => c.addEventListener("change", () => { testShow[c.dataset.k] = c.checked; renderQuality(); }));
    setupApi();
    try {
      [INFO, DASH] = await Promise.all([api("/model/info"), api("/api/dashboard")]);
    } catch (e) { toast(`Не вдалося завантажити дані: ${e.message}`); return; }
    setupForecastControls();
    // нова версія моделі або нові продажі з вкладки «Навчання» -> оновити прогноз
    document.addEventListener("model-activated", async () => { await refreshInfo(); await loadForecast(); });
    document.addEventListener("data-appended", async () => { await refreshInfo(); await loadForecast(); });
    await refreshInfo();
    await loadForecast();
    renderedTabs.add("forecast");
    const saved = store.get("demand-tab", "forecast");
    showTab(["forecast", "data", "quality", "train", "api"].includes(saved) ? saved : "forecast");
  }
  document.addEventListener("DOMContentLoaded", init);
})();
