let state = {
  models: [],
  downloaded: [],
  datasets: [],
  adapters: [],
  knowledge_bases: [],
  jobs: [],
  active_jobs: [],
};
let selectedModelId = "";
let selectedKnowledgeBase = "";
const watchedJobs = new Map();

const $ = (id) => document.getElementById(id);

function toast(message) {
  const box = $("toast");
  box.textContent = message;
  box.hidden = false;
  setTimeout(() => {
    box.hidden = true;
  }, 3800);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `Request failed: ${response.status}`);
  }
  return response.json();
}

async function refresh() {
  state = await api("/api/state");
  if (!selectedModelId && state.downloaded[0]) selectedModelId = state.downloaded[0].id;
  renderModels();
  renderDatasets();
  renderAdapters();
  renderKnowledgeBases();
  renderChatMode();
  renderJobs();
  watchActiveJobs();
}

function activeJobByKey(key) {
  return (state.active_jobs || []).find((job) => job.key === key);
}

function activeJobByKind(kind) {
  return (state.active_jobs || []).find((job) => job.kind === kind);
}

function renderModels() {
  $("modelCount").textContent = `${state.downloaded.length} ready`;
  $("modelList").innerHTML = "";
  for (const model of state.models) {
    const downloadJob = activeJobByKey(`download:${model.id}`);
    const busy = Boolean(downloadJob);
    const card = document.createElement("article");
    card.className = `modelCard ${selectedModelId === model.id ? "selected" : ""} ${busy ? "busy" : ""}`;
    card.innerHTML = `
      <div class="modelHead">
        <strong>${model.title}</strong>
        <span class="pill">${model.size}</span>
      </div>
      <div class="modelMeta">
        <div>${model.id}</div>
        <div>${model.use_case}</div>
        <div>${model.min_vram}</div>
        <div>${model.notes}</div>
      </div>
      <div class="modelActions">
        <button class="selectModel">${model.downloaded ? "Select" : "Select Pending"}</button>
        <button class="downloadModel secondary">${downloadLabel(model, downloadJob)}</button>
      </div>
      ${busy ? `<div class="inlineProgress" title="${downloadJob.message}"></div>` : ""}
    `;
    card.querySelector(".selectModel").addEventListener("click", () => {
      selectedModelId = model.id;
      renderModels();
      renderChatMode();
      toast(`Selected ${model.title}`);
    });
    const downloadBtn = card.querySelector(".downloadModel");
    downloadBtn.disabled = model.downloaded || busy;
    downloadBtn.addEventListener("click", async () => {
      downloadBtn.disabled = true;
      downloadBtn.textContent = "Starting...";
      const job = await api("/api/download", {
        method: "POST",
        body: JSON.stringify({ model_id: model.id }),
      });
      if (job.already_running) toast("That download is already running.");
      watchJob(job.id, "download");
      await refresh();
    });
    $("modelList").appendChild(card);
  }
}

function downloadLabel(model, job) {
  if (model.downloaded) return "Downloaded";
  if (job) return job.status === "queued" ? "Queued" : "Downloading...";
  return "Download";
}

function renderDatasets() {
  $("datasetCount").textContent = `${state.datasets.length} datasets`;
  const select = $("datasetSelect");
  select.innerHTML = "";
  for (const item of state.datasets) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = `${item.name} (${item.records} records)`;
    select.appendChild(option);
  }
}

function renderAdapters() {
  const select = $("adapterSelect");
  const current = select.value;
  select.innerHTML = "";
  const none = document.createElement("option");
  none.value = "";
  none.textContent = "Base model only";
  select.appendChild(none);
  for (const adapter of state.adapters) {
    const option = document.createElement("option");
    option.value = adapter.name;
    const steps = adapter.meta?.optimizer_steps;
    const dataset = adapter.meta?.dataset_name;
    option.textContent = steps
      ? `${adapter.name} (${steps} steps${dataset ? `, ${dataset}` : ""})`
      : adapter.name;
    select.appendChild(option);
  }
  if ([...select.options].some((option) => option.value === current)) select.value = current;
  renderChatMode();
}

function renderKnowledgeBases() {
  const select = $("knowledgeSelect");
  const current = selectedKnowledgeBase || select.value;
  select.innerHTML = "";

  const none = document.createElement("option");
  none.value = "";
  none.textContent = "No knowledge base";
  select.appendChild(none);

  for (const item of state.knowledge_bases || []) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = `${item.name} (${item.chunks} chunks)`;
    select.appendChild(option);
  }

  if ([...select.options].some((option) => option.value === current)) {
    select.value = current;
    selectedKnowledgeBase = current;
  }
  renderChatMode();
}

function selectedModelLabel() {
  const model = (state.models || []).find((item) => item.id === selectedModelId);
  return model ? model.title : selectedModelId || "No model selected";
}

function renderChatMode(response = null) {
  const box = $("chatMode");
  if (!box) return;
  const adapter = $("adapterSelect")?.value || "";
  const knowledge = selectedKnowledgeBase || "";
  const mode = response?.mode || (knowledge ? "grounded" : adapter ? "adapter" : "base");
  const adapterName = response?.adapter_name || adapter;
  const knowledgeName = response?.knowledge_base || knowledge;
  const modelLabel = response?.model_id || selectedModelLabel();
  const adapterLoaded = response?.adapter_loaded;

  const modeLabel = mode === "grounded" ? "Document grounded" : mode === "adapter" ? "PEFT adapter" : "Base model";
  const adapterLabel = adapterName ? `Adapter: ${adapterName}` : "No adapter";
  const loadedLabel = adapterLoaded === undefined ? "" : adapterLoaded ? "LoRA loaded" : "LoRA not loaded";
  const sourceLabel = knowledgeName ? `KB: ${knowledgeName}` : "No KB";

  box.innerHTML = `
    <span class="modePill primary">${modeLabel}</span>
    <span class="modePill">${modelLabel}</span>
    <span class="modePill">${adapterLabel}</span>
    ${loadedLabel ? `<span class="modePill ${adapterLoaded ? "loaded" : "notLoaded"}">${loadedLabel}</span>` : ""}
    <span class="modePill ${knowledgeName ? "grounded" : ""}">${sourceLabel}</span>
  `;
}

function renderJobs() {
  const list = $("jobList");
  const visibleJobs = (state.jobs || []).slice(0, 8);
  list.innerHTML = "";
  $("jobStatus").textContent = activeJobByKind("train")
    ? "Training"
    : activeJobByKind("knowledge")
      ? "Indexing"
      : activeJobByKind("download")
        ? "Downloading"
        : "Idle";

  if (!visibleJobs.length) {
    list.innerHTML = `<div class="jobMessage">No work yet.</div>`;
    return;
  }

  for (const job of visibleJobs) {
    const item = document.createElement("div");
    item.className = `jobItem ${job.status === "failed" ? "failed" : ""}`;
    item.innerHTML = `
      <div class="jobTop">
        <span>${job.kindLabel || job.kind}</span>
        <span>${job.status}</span>
      </div>
      ${(job.status === "queued" || job.status === "running") ? `<div class="inlineProgress"></div>` : ""}
      <div class="jobMessage">${job.error || job.message}</div>
      <div class="jobMeta">${job.key} - updated ${job.updated_at}</div>
    `;
    list.appendChild(item);
  }
}

async function watchJob(jobId, kind) {
  if (watchedJobs.has(jobId)) return;
  const label = kind === "train" ? $("jobStatus") : $("modelCount");
  label.textContent = "Running";
  const timer = setInterval(async () => {
    const job = await api(`/api/jobs/${jobId}`);
    label.textContent = `${job.status}: ${job.message}`;
    await refresh();
    if (job.status === "completed" || job.status === "failed") {
      clearInterval(timer);
      watchedJobs.delete(jobId);
      toast(job.status === "completed" ? `${kind} completed` : job.error || `${kind} failed`);
      await refresh();
    }
  }, 1600);
  watchedJobs.set(jobId, timer);
}

function watchActiveJobs() {
  for (const job of state.active_jobs || []) {
    watchJob(job.id, job.kind);
  }
}

function setTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  document.querySelectorAll(".tabPane").forEach((pane) => pane.classList.remove("active"));
  $(`tab${name[0].toUpperCase()}${name.slice(1)}`).classList.add("active");
}

function addQaRow(question = "", answer = "") {
  const row = document.createElement("div");
  row.className = "qaRow";
  row.innerHTML = `
    <textarea class="qaQuestion" placeholder="Question">${question}</textarea>
    <textarea class="qaAnswer" placeholder="Answer">${answer}</textarea>
    <button class="removeQa" title="Remove pair">X</button>
  `;
  row.querySelector(".removeQa").addEventListener("click", () => row.remove());
  $("qaRows").appendChild(row);
}

async function createTextDataset() {
  const dataset = await api("/api/datasets", {
    method: "POST",
    body: JSON.stringify({
      name: $("datasetName").value,
      mode: "text",
      text: $("plainText").value,
    }),
  });
  toast(`Created ${dataset.name}`);
  await refresh();
}

async function createQaDataset() {
  const qa_items = [...document.querySelectorAll(".qaRow")].map((row) => ({
    question: row.querySelector(".qaQuestion").value,
    answer: row.querySelector(".qaAnswer").value,
  }));
  const dataset = await api("/api/datasets", {
    method: "POST",
    body: JSON.stringify({ name: $("datasetName").value, mode: "qa", qa_items }),
  });
  toast(`Created ${dataset.name}`);
  await refresh();
}

async function createDocDataset() {
  const form = new FormData();
  form.append("name", $("datasetName").value);
  for (const file of $("docFiles").files) form.append("files", file);
  const dataset = await api("/api/datasets/upload", { method: "POST", body: form });
  toast(`Created ${dataset.name}`);
  await refresh();
}

async function buildKnowledgeBase() {
  if (!$("knowledgeFiles").files.length) throw new Error("Choose documents first.");
  const existingJob = activeJobByKey(`knowledge:${$("knowledgeName").value}`);
  if (existingJob) {
    toast("That knowledge base is already indexing.");
    return;
  }
  const button = $("buildKnowledgeBtn");
  button.disabled = true;
  button.textContent = "Indexing...";
  try {
    const form = new FormData();
    form.append("name", $("knowledgeName").value);
    for (const file of $("knowledgeFiles").files) form.append("files", file);
    const job = await api("/api/knowledge-bases/upload", { method: "POST", body: form });
    if (job.already_running) toast("That knowledge base is already indexing.");
    watchJob(job.id, "knowledge");
    await refresh();
  } finally {
    button.disabled = false;
    button.textContent = "Build Index";
  }
}

async function startTraining() {
  if (!selectedModelId) throw new Error("Choose a model first.");
  if (!$("datasetSelect").value) throw new Error("Create or choose a dataset first.");
  const trainJob = activeJobByKey(`train:${$("adapterName").value}`);
  if (trainJob) {
    toast("Training for this adapter is already running.");
    return;
  }
  $("trainBtn").disabled = true;
  $("trainBtn").textContent = "Starting...";
  try {
    const job = await api("/api/train", {
      method: "POST",
      body: JSON.stringify({
        model_id: selectedModelId,
        dataset_name: $("datasetSelect").value,
        adapter_name: $("adapterName").value,
        epochs: Number($("epochs").value),
        batch_size: Number($("batchSize").value),
        learning_rate: Number($("learningRate").value),
        max_length: Number($("maxLength").value),
      }),
    });
    if (job.already_running) toast("Training for this adapter is already running.");
    watchJob(job.id, "train");
    await refresh();
  } finally {
    $("trainBtn").disabled = false;
    $("trainBtn").textContent = "Start Training";
  }
}

function addMessage(role, text) {
  const item = document.createElement("div");
  item.className = `message ${role}`;
  item.textContent = text;
  $("chatLog").appendChild(item);
  $("chatLog").scrollTop = $("chatLog").scrollHeight;
}

function renderSources(sources = []) {
  const box = $("sourceLog");
  box.innerHTML = "";
  box.classList.toggle("active", Boolean(sources.length));
  for (const [index, source] of sources.entries()) {
    const item = document.createElement("div");
    item.className = "sourceItem";
    const preview = source.text.length > 260 ? `${source.text.slice(0, 260)}...` : source.text;
    item.innerHTML = `<strong>Source ${index + 1}: ${source.source}</strong> (${source.score.toFixed(3)})<br>${preview}`;
    box.appendChild(item);
  }
}

async function sendChat() {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  addMessage("user", prompt);
  $("prompt").value = "";
  $("chatStatus").textContent = "Generating";
  const response = await api("/api/chat", {
    method: "POST",
    body: JSON.stringify({
      model_id: selectedModelId || null,
      adapter_name: $("adapterSelect").value || null,
      knowledge_base: selectedKnowledgeBase || null,
      prompt,
    }),
  });
  addMessage("assistant", response.answer || "(empty response)");
  renderSources(response.sources || []);
  renderChatMode(response);
  $("chatStatus").textContent = response.low_confidence ? "No document match" : "Ready";
}

function bind() {
  $("refreshBtn").addEventListener("click", refresh);
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => setTab(tab.dataset.tab));
  });
  $("addQaRow").addEventListener("click", () => addQaRow());
  $("saveTextDataset").addEventListener("click", () => createTextDataset().catch((error) => toast(error.message)));
  $("saveQaDataset").addEventListener("click", () => createQaDataset().catch((error) => toast(error.message)));
  $("saveDocDataset").addEventListener("click", () => createDocDataset().catch((error) => toast(error.message)));
  $("buildKnowledgeBtn").addEventListener("click", () => buildKnowledgeBase().catch((error) => toast(error.message)));
  $("adapterSelect").addEventListener("change", renderChatMode);
  $("knowledgeSelect").addEventListener("change", () => {
    selectedKnowledgeBase = $("knowledgeSelect").value;
    renderChatMode();
    toast(selectedKnowledgeBase ? `Using ${selectedKnowledgeBase}` : "Using general chat");
  });
  $("clearKnowledgeSelection").addEventListener("click", () => {
    selectedKnowledgeBase = "";
    $("knowledgeSelect").value = "";
    renderSources([]);
    renderChatMode();
  });
  $("trainBtn").addEventListener("click", () => startTraining().catch((error) => toast(error.message)));
  $("sendChat").addEventListener("click", () => sendChat().catch((error) => {
    $("chatStatus").textContent = "Error";
    toast(error.message);
  }));
}

bind();
addQaRow("What should the assistant know?", "It should answer using my supplied local training material.");
refresh().catch((error) => toast(error.message));
