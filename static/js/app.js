const $ = (id) => document.getElementById(id);
let currentSource = "";
let currentAnalysis = null;

function countWords(text) {
  return (text.trim().match(/[\p{L}\p{N}'-]+/gu) || []).length;
}
function updateCounter() {
  const text = $("sourceText").value;
  $("wordCount").textContent = `${countWords(text)} words · ${text.length} characters`;
}
function setStatus(message, isError = false) {
  const el = $("statusMessage");
  el.textContent = message;
  el.className = `status-message${isError ? " error" : ""}`;
}
async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}
function renderMetrics(a) {
  const metrics = [
    ["WORD COUNT", a.word_count, "Words in submitted text"],
    ["SENTENCES", a.sentence_count, `Average ${a.average_sentence_words} words`],
    ["WRITING SIGNALS", `${a.writing_signal_share}%`, `${a.sentences_with_writing_signals} sentence(s) to review`],
    ["AI CLASSIFIER", a.predicted_ai_sentence_share === null ? "N/A" : `${a.predicted_ai_sentence_share}%`, a.predicted_ai_sentence_share === null ? "No trained model configured" : "Above configured model threshold"]
  ];
  $("metricGrid").innerHTML = metrics.map(([label, value, sub]) => `
    <div class="metric-card"><div class="metric-label">${label}</div><div class="metric-value">${value}</div><div class="metric-sub">${sub}</div></div>
  `).join("");
}
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}[ch]));
}
function renderSentences(rows) {
  $("sentenceList").innerHTML = rows.map(row => {
    const signals = row.writing_signals || [];
    const classifier = row.ai_probability === null ? "Pattern review" : `${Math.round(row.ai_probability * 100)}% model score`;
    return `<article class="sentence-card">
      <div class="sentence-top"><span class="sentence-index">SENTENCE ${String(row.index).padStart(2,"0")} · ${row.word_count} WORDS</span><span class="sentence-badge ${signals.length ? "has-signals" : ""}">${signals.length ? `${signals.length} writing signal(s)` : "No listed pattern"}</span></div>
      <p class="sentence-text">${escapeHtml(row.text)}</p>
      ${signals.length ? `<div class="signal-list">${signals.map(s => `<span class="signal-tag">${escapeHtml(s)}</span>`).join("")}</div>` : ""}
      ${row.ai_probability !== null ? `<div class="metric-sub" style="margin-top:9px">${escapeHtml(classifier)} · ${escapeHtml(row.classifier_decision || "")}</div>` : ""}
    </article>`;
  }).join("") || '<p class="classifier-status">No sentences were found.</p>';
}
function renderAnalysis(a) {
  currentAnalysis = a;
  $("resultsSection").classList.remove("hidden");
  renderMetrics(a);
  renderSentences(a.sentences);
  $("classifierTitle").textContent = a.classifier_status === "ready" ? "Local model active" : "Classifier not ready";
  $("classifierStatus").textContent = a.classifier_message + " " + a.document_level_note;
  $("limitationsList").innerHTML = a.limitations.map(item => `<li>${escapeHtml(item)}</li>`).join("");
  $("originalPreview").textContent = currentSource;
  $("revisedText").value = "";
  $("improveMessage").textContent = "Run Improve draft to prepare a careful revision.";
  $("resultsSection").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("sourceText").addEventListener("input", updateCounter);
$("fileInput").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  setStatus(`Selected ${file.name}. It will be processed locally when you analyse it.`);
  if (file.name.toLowerCase().endsWith(".txt")) {
    $("sourceText").value = await file.text();
    updateCounter();
  }
});
$("clearBtn").addEventListener("click", () => {
  $("sourceText").value = "";
  $("fileInput").value = "";
  $("resultsSection").classList.add("hidden");
  currentSource = "";
  updateCounter();
  setStatus("");
});
$("analyzeBtn").addEventListener("click", async () => {
  const file = $("fileInput").files[0];
  const text = $("sourceText").value.trim();
  if (!file && !text) return setStatus("Paste some text or choose a document first.", true);
  const btn = $("analyzeBtn");
  btn.disabled = true;
  setStatus("Analysing document locally...");
  try {
    const form = new FormData();
    if (file) form.append("file", file);
    else form.append("text", text);
    const response = await fetch("/api/analyze", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Analysis failed");
    currentSource = data.source_text;
    renderAnalysis(data.analysis);
    setStatus("Analysis complete. Review the sentence notes before editing.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    btn.disabled = false;
  }
});
$("improveBtn").addEventListener("click", async () => {
  if (!currentSource) return;
  const btn = $("improveBtn");
  btn.disabled = true;
  $("improveMessage").textContent = "Preparing a meaning-preserving revision...";
  try {
    const data = await postJson("/api/improve", { text: currentSource, style: "academic" });
    $("revisedText").value = data.revised_text;
    $("improveMessage").textContent = `${data.message} Engine: ${data.engine}. ${data.changes.join(" ")}`;
    $("improvePanel").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    $("improveMessage").textContent = error.message;
  } finally {
    btn.disabled = false;
  }
});
async function exportDraft(format) {
  const text = $("revisedText").value.trim();
  if (!text) return setStatus("Run Improve draft or enter revised text before exporting.", true);
  try {
    const response = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, format })
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || "Export failed");
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = format === "docx" ? "humanwrite-revised.docx" : "humanwrite-revised.txt";
    link.click();
    URL.revokeObjectURL(url);
    setStatus(`${format.toUpperCase()} export created.`);
  } catch (error) {
    setStatus(error.message, true);
  }
}
$("exportTxtBtn").addEventListener("click", () => exportDraft("txt"));
$("exportDocxBtn").addEventListener("click", () => exportDraft("docx"));
updateCounter();
