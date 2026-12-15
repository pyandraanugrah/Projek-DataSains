const $ = (sel) => document.querySelector(sel);
const FEATURE_DEFAULTS = [6, 148, 72, 35, 126, 33.6, 0.627, 50];
let meta = null;
let lastRows = [];

function parseRange(range) {
  const parts = range.split(/\s*[–-]\s*/).map(Number);
  return { min: parts[0], max: parts[1] };
}

function buildFeatureRows(features) {
  $("#feature-rows").innerHTML = features.map((f, i) => {
    const { min, max } = parseRange(f.range);
    return `<tr>
      <td class="num">${i + 1}</td>
      <td class="feature-name">${f.key}<br><span class="unit">${f.label}</span></td>
      <td class="range">${f.range}</td>
      <td><input type="number" step="any" min="${min}" max="${max}" value="${FEATURE_DEFAULTS[i]}" data-feature="${f.key}" aria-label="${f.key}"></td>
      <td class="unit">${f.unit}</td>
    </tr>`;
  }).join("");
}

function setTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t === tab);
        t.setAttribute("aria-selected", String(t === tab));
      });
      document.querySelectorAll(".panel").forEach((p) => {
        p.hidden = p.id !== `tab-${tab.dataset.tab}`;
        p.classList.toggle("active", !p.hidden);
      });
    });
  });
}

function showError(msg) {
  const el = $("#form-error");
  el.textContent = msg;
  el.hidden = !msg;
}

async function runPrediction() {
  showError("");
  const inputs = [...document.querySelectorAll("[data-feature]")];
  const payload = {};
  for (const input of inputs) {
    const value = Number(input.value);
    const { min, max } = parseRange(meta.features.find((f) => f.key === input.dataset.feature).range);
    if (input.value === "" || Number.isNaN(value) || value < min || value > max) {
      showError(`Nilai ${input.dataset.feature} harus antara ${min} dan ${max}.`);
      input.focus();
      return;
    }
    payload[input.dataset.feature] = value;
  }

  const button = $("#run");
  button.disabled = true;
  button.textContent = "Memproses…";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error((await res.json()).error || "Gagal memproses.");
    const data = await res.json();

    $("#result-empty").hidden = true;
    $("#result-body").hidden = false;
    $("#percent").textContent = data.percent.toFixed(2).replace(".", ",");
    const stamp = $("#stamp");
    stamp.textContent = data.class === 1 ? "TERINDIKASI DIABETES" : "TIDAK TERINDIKASI";
    stamp.classList.toggle("negative", data.class === 0);
    stamp.style.animation = "none";
    void stamp.offsetWidth;
    stamp.style.animation = "";
    $("#imputed").textContent = data.imputed.length ? data.imputed.join(", ") : "—";
    $("#trace").innerHTML = data.trace.map((v, i) => `
      <div class="trace-column" title="H${i + 1}: ${v}">
        <div class="trace-bar" style="height:${Math.max(2, v * 64)}px"></div>
        <span>H${i + 1}</span>
      </div>`).join("");
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Jalankan Klasifikasi <svg><use href="#i-stamp"/></svg>';
  }
}

function renderExperiments(experiments) {
  $("#experiment-rows").innerHTML = experiments.map((e) => `
    <tr${e.name === "Model 2" ? ' style="background:rgba(180,68,44,.06)"' : ""}>
      <td><strong>${e.name}</strong><br><span class="unit">${e.label}</span></td>
      <td class="num">${e.hidden_layer}</td><td class="range">${e.hidden_node}</td>
      <td>${e.activation}</td><td>${e.optimizer}</td><td>${e.lr}</td>
      <td class="num">${e.epoch}</td><td class="num">${e.batch}</td>
      <td class="num">${(e.colab_accuracy * 100).toFixed(2).replace(".", ",")}%</td>
      <td class="num">${(e.colab_precision * 100).toFixed(2).replace(".", ",")}%</td>
      <td class="num">${(e.colab_recall * 100).toFixed(2).replace(".", ",")}%</td>
      <td class="num">${e.colab_f1.toFixed(4).replace(".", ",")}</td>
    </tr>`).join("");
}

function renderColabConfusionMatrix(experiments) {
  // Output terbaru Colab mencetak CM untuk ketiga model.
  // Format scikit-learn [[TN, FP], [FN, TP]] ditampilkan sebagai TP | FN / FP | TN.
  const targets = [
    { name: "Model 1", id: "#cm-body-1" },
    { name: "Model 2", id: "#cm-body" },
    { name: "Model 3", id: "#cm-body-3" },
  ];
  targets.forEach(({ name, id }) => {
    const e = experiments.find(x => x.name === name && x.colab_confusion_matrix);
    const el = $(id);
    if (!el) return;
    if (!e) {
      el.innerHTML = `<div class="cm-pending">Confusion matrix belum tersedia</div>`;
      return;
    }
    const cm = e.colab_confusion_matrix;
    const tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];
    el.innerHTML = `
      <div class="cm-cell cm-correct"><span class="cm-abbr">TP</span><span class="cm-value">${tp}</span></div>
      <div class="cm-cell cm-incorrect"><span class="cm-abbr">FN</span><span class="cm-value">${fn}</span></div>
      <div class="cm-cell cm-incorrect"><span class="cm-abbr">FP</span><span class="cm-value">${fp}</span></div>
      <div class="cm-cell cm-correct"><span class="cm-abbr">TN</span><span class="cm-value">${tn}</span></div>`;
  });
}

function renderDeployedMetrics(deployed) {
  const m = deployed.metrics;
  $("#deployed-metrics").innerHTML = `
    <td class="num">${(m.accuracy * 100).toFixed(2).replace(".", ",")}%</td>
    <td class="num">${(m.precision * 100).toFixed(2).replace(".", ",")}%</td>
    <td class="num">${(m.recall * 100).toFixed(2).replace(".", ",")}%</td>
    <td class="num">${m.f1.toFixed(4).replace(".", ",")}</td>
    <td class="num">${m.auc.toFixed(4).replace(".", ",")}</td>`;
}

function renderArchitecture(arch) {
  const W = 720, H = 250, pad = 36;
  const cols = arch.length;
  const x = (i) => pad + i * (W - 2 * pad) / (cols - 1);
  const y = (i, j) => 40 + j * (H - 78) / Math.max(1, arch[i] - 1);
  const edges = [];
  for (let c = 0; c < cols - 1; c++) {
    for (let a = 0; a < arch[c]; a++) {
      for (let b = 0; b < arch[c + 1]; b++) {
        edges.push(`<line class="edge" x1="${x(c)}" y1="${y(c, a)}" x2="${x(c + 1)}" y2="${y(c + 1, b)}"/>`);
      }
    }
  }
  const nodes = arch.map((n, c) => Array.from({ length: n }, (_, j) => {
    const cls = c === cols - 1 ? "node-output" : "node";
    return `<rect class="${cls}" x="${x(c) - 5}" y="${y(c, j) - 5}" width="10" height="10"/>`;
  }).join("")).join("");
  const labels = ["Input", "Hidden 1", "Hidden 2", "Output"].map((name, c) =>
    `<text x="${x(c)}" y="${H - 12}" text-anchor="middle">${name} (${arch[c]})</text>`).join("");
  $("#architecture-diagram").innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Diagram arsitektur ${arch.join(" ke ")}">${edges.join("")}${nodes}${labels}</svg>`;
}

function renderLineChart(el, series, opts) {
  const W = 720, H = 240, pad = 40;
  const all = series.flatMap((s) => s.values);
  const max = Math.max(...all, 0.0001);
  const n = Math.max(...series.map((s) => s.values.length));
  const px = (i) => pad + i * (W - 2 * pad) / Math.max(1, n - 1);
  const py = (v) => pad + (1 - v / max) * (H - 2 * pad);
  const grid = [0, 0.25, 0.5, 0.75, 1].map((f) => `
    <line class="gridline" x1="${pad}" y1="${py(max * f)}" x2="${W - pad}" y2="${py(max * f)}"/>
    <text x="${pad - 6}" y="${py(max * f) + 4}" text-anchor="end">${(max * f).toFixed(2)}</text>`).join("");
  const lines = series.map((s) => `<polyline class="${s.cls}" points="${s.values.map((v, i) => `${px(i)},${py(v)}`).join(" ")}"/>`).join("");
  const legend = series.map((s, i) => `<text x="${pad + i * 120}" y="16">${s.label}</text>`).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opts.label}">
    ${grid}<line class="axis" x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}"/>
    <line class="axis" x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}"/>
    ${lines}${legend}<text x="${W - pad}" y="${H - 12}" text-anchor="end">${opts.xLabel}</text></svg>`;
}

function renderLoss(history) {
  renderLineChart($("#loss-chart"), [
    { values: history.train_loss, cls: "line-train", label: "Training" },
    { values: history.val_loss, cls: "line-val", label: "Validation" },
  ], { label: "Kurva loss training dan validation", xLabel: "Epoch" });
}

function renderROC(roc, auc) {
  const W = 720, H = 240, pad = 40;
  const px = (v) => pad + v * (W - 2 * pad);
  const py = (v) => pad + (1 - v) * (H - 2 * pad);
  const pts = roc.fpr.map((f, i) => `${px(f)},${py(roc.tpr[i])}`).join(" ");
  $("#roc-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Kurva ROC dengan AUC ${auc}">
    <line class="gridline" x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${pad}"/>
    <line class="axis" x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}"/>
    <line class="axis" x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}"/>
    <polyline class="line-val" points="${pts}"/>
    <text x="${pad}" y="16">True Positive Rate</text>
    <text x="${W - pad}" y="16" text-anchor="end">AUC = ${auc.toFixed(4).replace(".", ",")}</text>
    <text x="${W - pad}" y="${H - 12}" text-anchor="end">False Positive Rate</text></svg>`;
}

function renderBestNote(deployed, experiments) {
  const m = deployed.metrics;
  const bestColab = experiments.reduce((a, b) => (b.colab_f1 > a.colab_f1 ? b : a));
  $("#best-note-text").innerHTML =
    `Model yang dijalankan aplikasi: BPNN ${deployed.architecture.join(" → ")} ` +
    `(SGD lr 0,01, 200 epoch, batch 16). Metrik uji terpasang: akurasi ` +
    `${(m.accuracy * 100).toFixed(2).replace(".", ",")}%, F1 ${m.f1.toFixed(4).replace(".", ",")}. ` +
    `Sebagai perbandingan, eksperimen Colab ${bestColab.name} mencatat ` +
    `${(bestColab.colab_accuracy * 100).toFixed(2).replace(".", ",")}% / ` +
    `${bestColab.colab_f1.toFixed(4).replace(".", ",")}.`;
}

function renderReference(features) {
  $("#reference-rows").innerHTML = features.map((f) => `
    <tr><td class="feature-name">${f.key}</td><td>${f.description}</td>
    <td class="range">${f.range}</td><td class="unit">${f.unit}</td></tr>`).join("");
}

async function runBatch() {
  const file = $("#csv").files[0];
  if (!file) return;
  $("#batch-error").hidden = true;
  const button = $("#run-batch");
  button.disabled = true;
  button.textContent = "Memproses…";
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch("/api/predict-batch", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Gagal memproses CSV.");
    lastRows = data.rows;
    $("#batch-empty").hidden = true;
    $("#batch-result").hidden = false;
    $("#batch-total").textContent = `${data.total} baris berhasil diprediksi (maks. 100 ditampilkan).`;
    const cols = Object.keys(data.rows[0] || {});
    $("#batch-head").innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    $("#batch-body").innerHTML = data.rows.map((r) =>
      `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`).join("");
  } catch (err) {
    const el = $("#batch-error");
    el.textContent = err.message;
    el.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Jalankan Prediksi";
  }
}

function downloadCSV() {
  if (!lastRows.length) return;
  const cols = Object.keys(lastRows[0]);
  const csv = [cols.join(","), ...lastRows.map((r) => cols.map((c) => `"${r[c]}"`).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "hasil_prediksi_bpnn.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const btn = $("#theme-toggle");
  btn.setAttribute("aria-pressed", String(theme === "dark"));
  btn.setAttribute("aria-label", theme === "dark" ? "Aktifkan tema terang" : "Aktifkan tema gelap");
  btn.querySelector("use").setAttribute("href", theme === "dark" ? "#i-sun" : "#i-moon");
  try { localStorage.setItem("bpnn-theme", theme); } catch (e) { /* storage unavailable */ }
  // Jangan render konten di sini: initTheme() dipanggil sebelum /api/meta selesai dimuat.
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("bpnn-theme"); } catch (e) { /* storage unavailable */ }
  const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(theme);
  $("#theme-toggle").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

async function init() {
  setTabs();
  initTheme();
  try {
    meta = await (await fetch("/api/meta")).json();
    buildFeatureRows(meta.features);
    renderExperiments(meta.experiments);
    renderDeployedMetrics(meta.deployed);
    renderColabConfusionMatrix(meta.experiments);
    renderArchitecture(meta.deployed.architecture);
    renderLoss(meta.deployed.history);
    renderROC(meta.deployed.metrics.roc, meta.deployed.metrics.auc);
    renderBestNote(meta.deployed, meta.experiments);
    renderReference(meta.features);
  } catch (err) {
    showError("Gagal memuat metadata aplikasi: " + err.message);
  }
  $("#run").addEventListener("click", runPrediction);
  $("#reset").addEventListener("click", () => {
    document.querySelectorAll("[data-feature]").forEach((i) => { i.value = ""; });
    $("#result-body").hidden = true;
    $("#result-empty").hidden = false;
    showError("");
  });
  $("#csv").addEventListener("change", (e) => {
    const file = e.target.files[0];
    $("#file-name").textContent = file ? file.name : "Belum ada berkas dipilih.";
    $("#run-batch").disabled = !file;
  });
  $("#run-batch").addEventListener("click", runBatch);
  $("#download").addEventListener("click", downloadCSV);
}

init();
