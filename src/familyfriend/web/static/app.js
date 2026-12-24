import { LANGUAGES, STRINGS, format, languageName, translateLog } from "./i18n.js";
import { drawPixelText } from "./pixels.js";

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const COLORS = { original: "--original", beep: "--beep", clone: "--clone", rewrite: "--rewrite" };
const POLL_MS = 600;
const PEAKS = 480;
const WORDS_KEY = "familyfriend-words";

const state = {
  info: null,
  upload: null, // { dataUrl, filename, url, peaks, duration, sampleRate }
  recorder: null,
  job: null, // id of the job being followed or shown
  running: false,
  result: null, // finished job's result
  logShown: 0,
  log: [], // { text, kind } as sent by the server, translated when shown
  verdict: { key: "waiting", vars: {}, kind: "" },
  players: [],
  transcripts: [], // { node, spec } of each card, to redraw them in fix mode
  fixing: false, // fix mode: click words to censor or restore them
  pending: {}, // mode -> Set of word indices (beep, clone) or region indices (rewrite)
  fixingModes: null, // modes being re-rendered by a fix job
  lang: pickLanguage(),
};

// --- Language -----------------------------------------------------------------------
// ?lang=pt in the URL wins, then the last choice, then the browser's language.
function pickLanguage() {
  const requested = new URLSearchParams(location.search).get("lang");
  if (LANGUAGES.includes(requested)) {
    localStorage.setItem("familyfriend-lang", requested); // the URL is rewritten later
    return requested;
  }
  const saved = localStorage.getItem("familyfriend-lang");
  if (LANGUAGES.includes(saved)) return saved;
  return navigator.language?.toLowerCase().startsWith("pt") ? "pt" : "en";
}

const L = () => STRINGS[state.lang];
const t = (key, vars) => format(L()[key], vars);

function setLanguage(lang) {
  state.lang = lang;
  localStorage.setItem("familyfriend-lang", lang);
  applyLanguage();
}

// Re-translates everything on screen, keeping the checked modes and slider values.
function applyLanguage() {
  document.documentElement.lang = state.lang === "pt" ? "pt-BR" : "en";
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-html]")) el.innerHTML = t(el.dataset.i18nHtml);
  for (const button of $("lang").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === state.lang));
  }
  const subtitle = $("subtitle");
  drawPixelText(subtitle, t("subtitle"), { scale: Number(subtitle.dataset.scale), color: subtitle.dataset.color });
  $("console").dataset.empty = t("consoleEmpty");
  if (!state.info) return;
  const device = state.info.device?.replace(/^NVIDIA\s+(GeForce\s+)?/i, "");
  $("device").textContent = device ? t("device", { device }) : t("noGpu");
  for (const label of $("modes").querySelectorAll(".mode")) {
    const mode = modeText(label.dataset.mode);
    label.title = mode.about;
    label.querySelector(".mode-name").textContent = mode.label;
    label.querySelector(".mode-engine").textContent = mode.engine;
  }
  for (const label of $("sliders").querySelectorAll("label")) {
    label.textContent = labelText(label.dataset.key);
  }
  $("sliders").querySelectorAll("input").forEach((slider) => slider.dispatchEvent(new Event("input")));
  showWordCount();
  $("fix").title = t("fixTitle");
  updateToolbar();
  if (state.recorder) $("record").textContent = t("stopRecording", { time: state.recordTime || "0:00" });
  showVerdict();
  renderConsole();
  showClip();
  renderCards();
}

// Mode names and toxicity labels come from the server in English.
const modeText = (key) => ({ ...state.info.modes.find((m) => m.key === key), ...L().modeInfo[key] });
const labelText = (key) => L().labels[key] || state.info.labels.find((l) => l.key === key).label;

// --- Setup ------------------------------------------------------------------------
async function start() {
  for (const canvas of document.querySelectorAll("canvas.pixel-title")) {
    drawPixelText(canvas, canvas.dataset.text, {
      scale: Number(canvas.dataset.scale || 4),
      color: canvas.dataset.color || undefined,
    });
  }
  for (const button of $("lang").querySelectorAll("button")) {
    button.addEventListener("click", () => setLanguage(button.dataset.lang));
  }
  applyLanguage();
  try {
    const response = await fetch("/api/info");
    if (!response.ok) throw new Error(`server answered ${response.status}`);
    state.info = await response.json();
  } catch {
    $("error-screen").hidden = false;
    return;
  }
  buildModes();
  buildSliders();
  bindWords();
  bindInput();
  $("go").addEventListener("click", submit);
  $("fix").addEventListener("click", toggleFixing);
  $("apply").addEventListener("click", applyFixes);
  $("main-screen").hidden = false;
  applyLanguage();
  window.addEventListener("resize", () => {
    clearTimeout(state.resizeTimer);
    state.resizeTimer = setTimeout(renderCards, 150);
  });

  // ?job=<id> shows a job that is still in the server's memory (e.g. after a reload).
  const job = new URLSearchParams(location.search).get("job");
  if (job) follow(job);
}

function buildModes() {
  for (const mode of state.info.modes) {
    const label = document.createElement("label");
    label.className = "mode";
    label.dataset.mode = mode.key;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = true;
    box.value = mode.key;
    box.addEventListener("change", () => {
      updateGo();
      if (!state.result) renderCards();
    });
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = css(COLORS[mode.key]);
    const name = document.createElement("span");
    name.className = "mode-name";
    const engine = document.createElement("span");
    engine.className = "mode-engine";
    label.append(box, swatch, name, engine);
    $("modes").append(label);
  }
}

function buildSliders() {
  const box = $("sliders");
  for (const item of state.info.labels) {
    const id = `t-${item.key}`;
    const name = document.createElement("label");
    name.htmlFor = id;
    name.dataset.key = item.key;
    const slider = document.createElement("input");
    slider.type = "range";
    slider.id = id;
    slider.min = "0.1";
    slider.max = String(state.info.disabled);
    slider.step = "0.05";
    slider.value = String(item.default);
    slider.dataset.key = item.key;
    const value = document.createElement("output");
    value.htmlFor = id;
    const show = () => {
      const v = Number(slider.value);
      value.textContent = v >= state.info.disabled ? t("off") : v.toFixed(2);
    };
    slider.addEventListener("input", show);
    show();
    box.append(name, slider, value);
  }
}

const selectedModes = () => [...$("modes").querySelectorAll("input:checked")].map((b) => b.value);

function thresholds() {
  const out = {};
  for (const slider of $("sliders").querySelectorAll("input")) out[slider.dataset.key] = Number(slider.value);
  return out;
}

// --- Your words: two boxes, kept in the browser ---------------------------------------
const wordLists = () => ({ censor: $("words-censor").value, allow: $("words-allow").value });

function bindWords() {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(WORDS_KEY)) || {};
  } catch {}
  for (const [key, id] of [["censor", "words-censor"], ["allow", "words-allow"]]) {
    $(id).value = typeof saved[key] === "string" ? saved[key] : "";
    $(id).addEventListener("input", () => {
      localStorage.setItem(WORDS_KEY, JSON.stringify(wordLists()));
      showWordCount();
    });
  }
  showWordCount();
}

function showWordCount() {
  if (!state.info) return;
  const lines = Object.values(wordLists()).flatMap((text) => text.split("\n"));
  const n = lines.filter((line) => line.split("#")[0].trim()).length;
  $("words-summary").textContent = n ? t("wordsCount", { n }) : t("words");
}

function updateGo() {
  $("go").disabled = !state.upload || !selectedModes().length || state.running || !!state.recorder;
}

// --- Input: file or microphone --------------------------------------------------------
function bindInput() {
  const zone = $("drop-zone");
  const input = $("file-input");
  input.addEventListener("change", () => input.files[0] && useFile(input.files[0], input.files[0].name));
  zone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input.click();
    }
  });
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    zone.classList.add("dragging");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("dragging");
    const file = event.dataTransfer.files[0];
    if (file) useFile(file, file.name);
  });
  $("record").addEventListener("click", toggleRecording);
}

async function useFile(blob, filename) {
  if (blob.type && !blob.type.startsWith("audio/") && !blob.type.startsWith("video/")) {
    setVerdict("notAudio", {}, "error");
    return;
  }
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
  if (state.upload?.url) URL.revokeObjectURL(state.upload.url);
  state.upload = { dataUrl, filename, url: URL.createObjectURL(blob), ...(await decodePreview(blob)) };
  state.result = null;
  state.pending = {};
  updateToolbar();
  if (!state.running) {
    state.job = null;
    history.replaceState(null, "", location.pathname);
    setVerdict("ready");
  }
  showClip();
  renderCards();
  updateGo();
}

function showClip() {
  const { upload } = state;
  $("clip").hidden = !upload;
  if (!upload) return;
  $("clip-name").textContent = upload.filename;
  $("clip-meta").textContent = upload.duration
    ? `${formatTime(upload.duration)} · ${upload.sampleRate} Hz`
    : t("noPreview");
}

// Decode in the browser to draw the original's waveform before anything is sent.
async function decodePreview(blob) {
  try {
    const context = new AudioContext();
    const audio = await context.decodeAudioData(await blob.arrayBuffer());
    context.close();
    return { peaks: peaksOf(audio.getChannelData(0)), duration: audio.duration, sampleRate: audio.sampleRate };
  } catch {
    return { peaks: [], duration: 0, sampleRate: 0 };
  }
}

function peaksOf(samples) {
  const peaks = [];
  const step = Math.max(1, Math.floor(samples.length / PEAKS));
  for (let i = 0; i < samples.length; i += step) {
    let peak = 0;
    for (let j = i; j < Math.min(i + step, samples.length); j++) peak = Math.max(peak, Math.abs(samples[j]));
    peaks.push(peak);
  }
  return peaks;
}

async function toggleRecording() {
  const button = $("record");
  if (state.recorder) {
    state.recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    setVerdict("micError", { error: error.message }, "error");
    return;
  }
  const recorder = new MediaRecorder(stream);
  const chunks = [];
  const started = Date.now();
  const tick = setInterval(() => {
    state.recordTime = formatTime((Date.now() - started) / 1000);
    button.textContent = t("stopRecording", { time: state.recordTime });
  }, 250);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => {
    clearInterval(tick);
    stream.getTracks().forEach((track) => track.stop());
    state.recorder = null;
    button.classList.remove("recording");
    button.textContent = t("record");
    const type = recorder.mimeType || "audio/webm";
    const extension = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
    useFile(new Blob(chunks, { type }), `recording.${extension}`);
  };
  state.recorder = recorder;
  stopPlayers();
  recorder.start();
  button.classList.add("recording");
  state.recordTime = "0:00";
  button.textContent = t("stopRecording", { time: state.recordTime });
  setVerdict("recording", {}, "working");
  updateGo();
}

// --- Jobs ---------------------------------------------------------------------------
async function submit() {
  stopPlayers();
  state.log = [];
  state.logShown = 0;
  renderConsole();
  state.result = null;
  state.pending = {};
  state.running = true;
  updateToolbar();
  showConsole();
  setVerdict("uploading", {}, "working");
  updateGo();
  renderCards();
  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audio: state.upload.dataUrl,
        filename: state.upload.filename,
        modes: selectedModes(),
        thresholds: thresholds(),
        vad: $("vad").checked,
        words: wordLists(),
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `server answered ${response.status}`);
    follow(data.id);
  } catch (error) {
    finish();
    setVerdict(null, { text: error.message }, "error");
  }
}

async function follow(id) {
  state.job = id;
  state.running = true;
  history.replaceState(null, "", `?job=${id}`);
  const busy = () => (state.fixingModes ? "refixing" : "censoring");
  setVerdict(busy(), {}, "working");
  updateGo();
  updateToolbar();
  renderCards();
  while (state.job === id) {
    let job;
    try {
      const response = await fetch(`/api/jobs/${id}`);
      job = await response.json();
      if (!response.ok) throw new Error(job.error || `server answered ${response.status}`);
    } catch (error) {
      history.replaceState(null, "", location.pathname);
      finish();
      setVerdict(null, { text: error.message }, "error");
      return;
    }
    showLog(job.log);
    if (job.status === "error") {
      logLine(job.error, "error");
      finish();
      setVerdict("failed", {}, "error");
      return;
    }
    if (job.status === "done") {
      state.result = job.result;
      finish();
      setVerdict("summary", {}, "done");
      return;
    }
    setVerdict(job.status === "queued" ? "queued" : busy(), {}, "working");
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
}

function finish() {
  state.running = false;
  state.fixingModes = null;
  updateGo();
  updateToolbar();
  renderCards();
}

// --- Fixing results by hand -------------------------------------------------------------
function updateToolbar() {
  const bar = $("toolbar");
  bar.hidden = !state.result;
  if (!state.result) return;
  const fix = $("fix");
  fix.setAttribute("aria-pressed", String(state.fixing));
  fix.disabled = state.running;
  const apply = $("apply");
  const n = pendingCount();
  apply.hidden = !state.fixing;
  apply.disabled = !n || state.running;
  apply.textContent = L().applyFixes(n);
  const zip = $("zip");
  zip.href = `/api/jobs/${state.job}/download.zip`;
  zip.toggleAttribute("aria-disabled", state.running);
}

const pendingCount = () => Object.values(state.pending).reduce((n, set) => n + set.size, 0);

function toggleFixing() {
  state.fixing = !state.fixing;
  state.pending = {};
  updateToolbar();
  refreshTranscripts();
}

function togglePending(mode, index) {
  const set = (state.pending[mode] ||= new Set());
  if (!set.delete(index)) set.add(index);
  updateToolbar();
  refreshTranscripts();
}

// The full selection each edited mode should have after the fix.
function fixSelection() {
  const fixes = {};
  for (const [mode, set] of Object.entries(state.pending)) {
    if (!set.size) continue;
    const tokens = state.result.outputs[mode].tokens;
    fixes[mode] = mode === "rewrite"
      ? tokens.filter((tok) => tok.kind === "rewrite" && !set.has(tok.region)).map((tok) => tok.region)
      : tokens.flatMap((tok, i) => ((tok.kind !== "word") !== set.has(i) ? [i] : []));
  }
  return fixes;
}

async function applyFixes() {
  const fixes = fixSelection();
  if (!Object.keys(fixes).length) return;
  stopPlayers();
  state.log = [];
  state.logShown = 0;
  renderConsole();
  state.fixingModes = Object.keys(fixes);
  state.running = true;
  showConsole();
  setVerdict("refixing", {}, "working");
  updateGo();
  updateToolbar();
  renderCards();
  try {
    const response = await fetch(`/api/jobs/${state.job}/fix`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fixes }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `server answered ${response.status}`);
    state.pending = {};
    follow(data.id);
  } catch (error) {
    finish();
    setVerdict(null, { text: error.message }, "error");
  }
}

function refreshTranscripts() {
  for (const entry of state.transcripts) {
    const fresh = transcript(entry.spec);
    fresh.style.cssText = entry.node.style.cssText;
    entry.node.replaceWith(fresh);
    fresh.scrollTop = entry.node.scrollTop;
    entry.node = fresh;
  }
}

function showLog(lines) {
  for (const line of lines.slice(state.logShown)) logLine(line);
  state.logShown = lines.length;
}

// Brings the log into view when a job starts, in case open panels pushed it down.
const showConsole = () => $("console").scrollIntoView({ block: "nearest" });

function logLine(text, kind = "") {
  state.log.push({ text, kind });
  renderConsole();
}

function renderConsole() {
  const console = $("console");
  console.replaceChildren(...state.log.map(({ text, kind }) => {
    const item = document.createElement("li");
    item.textContent = translateLog(text, state.lang);
    const warning = /^Warning|failed|fallback/i.test(text);
    if (kind || warning) item.className = kind || "warn";
    return item;
  }));
  console.scrollTop = console.scrollHeight;
}

// The verdict is kept as a key, so it can be re-translated; key null shows vars.text.
function setVerdict(key, vars = {}, kind = "") {
  state.verdict = { key, vars, kind };
  showVerdict();
}

function showVerdict() {
  const { key, vars, kind } = state.verdict;
  const el = $("verdict");
  el.textContent = key === null
    ? translateLog(vars.text, state.lang)
    : key === "summary" ? summary(state.result) : t(key, vars);
  el.className = `verdict ${kind}`;
}

function summary(result) {
  const outputs = Object.entries(result.outputs);
  const parts = outputs.every(([, o]) => o.count === 0)
    ? [t("clean")]
    : outputs.map(([mode, o]) => L().summary[mode](o.count));
  if (result.language) parts.push(t("notEnglish", { language: languageName(result.language, state.lang) }));
  return parts.join(" · ");
}

// --- Cards --------------------------------------------------------------------------
// Always on screen: idle before a job, pulsing while it runs, then the results.
function renderCards() {
  if (!state.info) return;
  stopPlayers();
  const cards = $("cards");
  cards.replaceChildren();
  state.transcripts = [];
  const { result, upload } = state;
  // Cards pop in when what they show changes, not on every redraw (language, resize, a job
  // starting: the waveform pulse already says that).
  const shown = [upload?.url, selectedModes()].join("|");
  cards.classList.toggle("still", shown === state.cardsShown && result === state.cardsResult);
  state.cardsShown = shown;
  state.cardsResult = result;

  if (result) {
    const stem = result.filename.replace(/\.[^.]+$/, "");
    cards.append(card({
      key: "original",
      title: t("originalOf", { name: result.filename }),
      note: `${formatTime(result.original.duration)} · ${result.sampleRate} Hz`,
      src: `/api/jobs/${state.job}/audio/original.wav`,
      download: `${stem}.wav`,
      ...result.original,
    }));
    for (const [mode, data] of Object.entries(result.outputs)) {
      cards.append(card({
        key: mode,
        title: modeText(mode).label,
        note: modeText(mode).engine,
        badge: data.count ? format(L().badge[mode], { n: data.count }) : t("nothing"),
        src: `/api/jobs/${state.job}/audio/${mode}.wav`,
        download: `${stem}_${mode}.wav`,
        status: state.fixingModes?.includes(mode) ? "working" : "ready",
        ...data,
      }));
    }
    requestAnimationFrame(snapTranscripts);
    return;
  }

  cards.append(card({
    key: "original",
    title: upload ? t("originalOf", { name: upload.filename }) : t("original"),
    note: upload?.duration ? `${formatTime(upload.duration)} · ${upload.sampleRate} Hz` : "",
    src: upload?.url,
    peaks: upload?.peaks,
    duration: upload?.duration,
    placeholder: upload ? t("transcriptLater") : t("startHint"),
    status: upload ? "ready" : "idle",
  }));
  for (const mode of selectedModes()) {
    cards.append(card({
      key: mode,
      title: modeText(mode).label,
      note: modeText(mode).engine,
      placeholder: modeText(mode).about,
      status: state.running ? "working" : "idle",
    }));
  }
  requestAnimationFrame(snapTranscripts);
}

const FILL_SCREEN = matchMedia("(min-width: 861px) and (min-height: 640px)");

// Shrinks each transcript to a whole number of lines, so no line shows cut in half
// at the bottom of a card; the rest scrolls. The progress log gets the same, in the
// full-window layout where the window, not the log, decides its height.
function snapTranscripts() {
  const log = $("console");
  log.style.removeProperty("height");
  log.style.removeProperty("flex");
  if (FILL_SCREEN.matches) {
    const style = getComputedStyle(log);
    const line = parseFloat(style.lineHeight);
    const border = parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
    const lines = Math.floor(log.clientHeight / line);
    if (line > 0 && lines > 0) {
      log.style.height = `${lines * line + border}px`;
      log.style.flex = "none";
      log.scrollTop = log.scrollHeight;
    }
  }
  for (const { node } of state.transcripts) {
    node.style.removeProperty("height");
    node.style.removeProperty("flex");
  }
  for (const { node } of state.transcripts) {
    const line = parseFloat(getComputedStyle(node).lineHeight);
    const height = node.clientHeight;
    if (line > 0 && node.scrollHeight > height + 1 && height > line) {
      node.style.height = `${Math.floor(height / line) * line}px`;
      node.style.flex = "none";
    }
  }
}

function card(spec) {
  const el = document.createElement("article");
  el.className = `card ${spec.status || "ready"}`;
  el.style.setProperty("--mode", css(COLORS[spec.key]));
  const head = document.createElement("div");
  head.className = "card-head";
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = css(COLORS[spec.key]);
  const title = document.createElement("span");
  title.className = "card-title";
  title.textContent = spec.title;
  title.title = spec.title;
  const note = document.createElement("span");
  note.className = "card-note";
  note.textContent = spec.note;
  head.append(swatch, title, note);
  if (spec.badge) {
    const badge = document.createElement("span");
    badge.className = "badge";
    if (spec.count) badge.style.background = css(COLORS[spec.key]);
    badge.textContent = spec.badge;
    head.append(badge);
  }
  const text = transcript(spec);
  state.transcripts.push({ node: text, spec });
  el.append(head, player(spec), text);
  return el;
}

function player({ key, src, download, waveform, peaks, regions = [], duration = 0 }) {
  const row = document.createElement("div");
  row.className = "player";
  const play = document.createElement("button");
  play.type = "button";
  play.className = "button play";
  play.textContent = "\u25B6";
  play.setAttribute("aria-label", t("play", { name: key }));
  const canvas = document.createElement("canvas");
  canvas.className = "wave";
  canvas.setAttribute("aria-label", t("waveform", { name: key }));
  const time = document.createElement("span");
  time.className = "time";
  const link = document.createElement("a");
  link.className = "download";
  link.textContent = "\u2913 wav";
  row.append(play, canvas, time, link);

  const bars = waveform || peaks || [];
  const color = css(COLORS[key]);
  const audio = src ? new Audio(src) : null;
  const draw = () => {
    const at = audio && duration ? audio.currentTime : 0;
    drawWave(canvas, bars, {
      color: key === "original" ? "#bfdccf" : "#8f86a8",
      regions,
      regionColor: color,
      duration: duration || 1,
      position: duration ? at / duration : 0,
    });
    time.textContent = `${formatTime(at)} / ${formatTime(duration)}`;
  };
  if (download && src) {
    link.href = src;
    link.download = download;
  } else link.setAttribute("aria-disabled", "true");
  if (!audio) {
    play.disabled = true;
    requestAnimationFrame(draw);
    return row;
  }

  audio.preload = "metadata";
  let frame = null;
  const loop = () => {
    draw();
    frame = audio.paused ? null : requestAnimationFrame(loop);
  };
  play.addEventListener("click", () => {
    if (audio.paused) {
      stopPlayers(audio);
      audio.play();
    } else audio.pause();
  });
  audio.addEventListener("play", () => {
    play.textContent = "\u275A\u275A";
    if (!frame) loop();
  });
  audio.addEventListener("pause", () => {
    play.textContent = "\u25B6";
    draw();
  });
  audio.addEventListener("ended", draw);
  canvas.addEventListener("click", (event) => {
    if (!duration) return;
    const box = canvas.getBoundingClientRect();
    audio.currentTime = ((event.clientX - box.left) / box.width) * duration;
    draw();
  });
  state.players.push(audio);
  requestAnimationFrame(draw);
  return row;
}

function stopPlayers(except = null) {
  for (const audio of state.players) if (audio !== except) audio.pause();
  if (!except) state.players = [];
}

function transcript({ key, tokens, placeholder }) {
  const p = document.createElement("p");
  p.className = "transcript";
  if (!tokens) {
    p.classList.add("placeholder");
    p.textContent = placeholder || "";
    return p;
  }
  if (!tokens.length) {
    p.classList.add("placeholder");
    p.textContent = t("noSpeech");
    return p;
  }
  // In fix mode, every word of the beep and clone cards and every rewrite can be clicked.
  const fixable = state.fixing && !state.running && !!state.result && key !== "original";
  const pending = state.pending[key] || new Set();
  tokens.forEach((token, i) => {
    if (i) p.append(" ");
    const id = key === "rewrite" ? token.region : i;
    const clickable = fixable && (key !== "rewrite" || token.kind === "rewrite");
    let node;
    if (clickable && pending.has(id)) {
      node = document.createElement("mark");
      const adding = token.kind === "word";
      node.className = `tok pending ${adding ? "add" : "restore"}`;
      node.textContent = adding ? token.text : token.original;
      node.title = adding ? t("willCensor") : t("willRestore");
    } else if (token.kind === "word") {
      if (!clickable) {
        p.append(token.text);
        return;
      }
      node = document.createElement("span");
      node.className = "w";
      node.textContent = token.text;
    } else {
      node = document.createElement("mark");
      node.className = `tok ${token.kind}`;
      node.title = t("said", { text: token.original });
      node.textContent = token.kind === "beep" ? "\u2588".repeat(Math.max(3, token.original.length)) : token.text;
    }
    if (clickable) {
      node.classList.add("fixable");
      node.tabIndex = 0;
      node.setAttribute("role", "button");
      node.addEventListener("click", () => togglePending(key, id));
      node.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          togglePending(key, id);
        }
      });
    }
    p.append(node);
  });
  return p;
}

// --- Drawing -------------------------------------------------------------------------
// A waveform drawn at low resolution and scaled up, so it stays pixelated: one column
// per bar, edits tinted in the mode's colour, the unplayed part dimmed while playing.
function drawWave(canvas, peaks, { color, regions = [], regionColor, duration = 1, position = 0 } = {}) {
  const box = canvas.getBoundingClientRect();
  const cols = Math.max(60, Math.round((box.width || 480) / 4));
  const rows = Math.max(8, Math.round((box.height || 44) / 4));
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = css("--ink");
  ctx.fillRect(0, 0, cols, rows);
  for (const [a, b] of regions) {
    const x0 = Math.floor((a / duration) * cols);
    const x1 = Math.max(x0 + 1, Math.ceil((b / duration) * cols));
    ctx.fillStyle = regionColor;
    ctx.globalAlpha = 0.3;
    ctx.fillRect(x0, 0, x1 - x0, rows);
  }
  ctx.globalAlpha = 1;
  if (!peaks.length) {
    ctx.fillStyle = "#3a3452";
    ctx.fillRect(0, Math.floor(rows / 2), cols, 1);
    return;
  }
  const inRegion = (t) => regions.some(([a, b]) => t >= a && t <= b);
  const max = Math.max(...peaks, 0.01);
  const playhead = position > 0 ? Math.floor(position * cols) : -1;
  for (let x = 0; x < cols; x++) {
    const from = Math.floor((x / cols) * peaks.length);
    const to = Math.max(from + 1, Math.floor(((x + 1) / cols) * peaks.length));
    const peak = Math.max(...peaks.slice(from, to));
    const height = Math.max(1, Math.round((peak / max) * (rows - 2)));
    ctx.fillStyle = inRegion(((x + 0.5) / cols) * duration) ? regionColor : color;
    ctx.globalAlpha = playhead >= 0 && x > playhead ? 0.55 : 1;
    ctx.fillRect(x, Math.floor((rows - height) / 2), 1, height);
  }
  ctx.globalAlpha = 1;
  if (playhead >= 0 && playhead < cols) {
    ctx.fillStyle = css("--accent");
    ctx.fillRect(playhead, 0, 1, rows);
  }
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return "0:00";
  const s = Math.floor(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

start();
