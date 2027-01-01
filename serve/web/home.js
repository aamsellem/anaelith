/* Anaelith's home page: pick a model, talk to it. The scene behind draws what the engine does, from the state it streams (api/state/stream):
   fibres run from the models to the card and from the card to the chat, light travels on them while a model loads or writes, and the
   ribbon below is the writing speed of the last two minutes. The light is cool, or ember while the uncensored side is picked.
   The words are in web/home-i18n.js. The full console is at ./console. */
"use strict";
(() => {
const API = window.BT_API_ORIGIN || "", $ = s => document.querySelector(s), esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const mem = { get: k => { try { return localStorage.getItem(k); } catch (_) { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch (_) { /* private mode */ } } };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const key = { get() { try { return sessionStorage.getItem("basalt.key") || ""; } catch (_) { return this.typed || ""; } }, set(k) { this.typed = k; try { sessionStorage.setItem("basalt.key", k); } catch (_) { /* private mode: for this page only */ } } };   // the console's key
const head = () => ({ "Content-Type": "application/json", ...(key.get() ? { Authorization: `Bearer ${key.get()}` } : {}) });
/* ---- the words ---- */
const WORDS = window.HOME_WORDS;
let lang = [mem.get("basalt-lang"), (navigator.language || "").toLowerCase().split("-")[0], "en"].find(l => WORDS[l]);
const t = (k, p = {}) => WORDS[lang][k].replace(/\{(\w)\}/g, (_, x) => p[x]);
const num = (v, d = 0) => v.toLocaleString(lang === "ar" ? "ar-u-nu-latn" : lang, { minimumFractionDigits: d, maximumFractionDigits: d });

/* ---- the state, live or played ---- */
let draft = null, applying = 0;                      // the settings being made: { id, and each of KEYS }; when some were sent: the server starts again
const broke = {};                                    // the last load of a model that failed: { id: why }
let M = null, pick = "", hot = mem.get("anaelith.uncensored") === "1", want = null;      // want: { id, at } a load asked for
const rows = () => (M && M.models) || [];
const shelf = id => (M && M.shelf || {})[id] || {};      // what is known of its pack: its size, whether memory takes it, whether the app found it
const mains = () => rows().filter(m => !m.parent).sort((a, b) => !!shelf(a.id).found - !!shelf(b.id).found || (a.id < b.id ? -1 : 1));      // always in the same place, whatever was used last
const twinOf = m => rows().find(x => x.parent === m.id && typeof x.uncensored === "boolean");
const onCard = m => m.status.value === "loaded" && m.parked_mib == null && !m.asleep;
const cur = () => mains().find(m => m.id === pick) || mains().find(onCard) || null;
const nameFor = m => { const w = twinOf(m); return !w ? m.id : w.uncensored === hot ? w.id : m.id; };
const pretty = id => id.replace(/-Uncensored$/, "").replace(/^NemoChonk-/, "NemoChonk ").replace(/^Muse-Glimmer-/, "Muse Glimmer ").replace(/^Qwen4-/, "Qwen4 ");
const loading = m => m.status.value === "loading" || !!(want && want.id === m.id && (want.again || !onCard(m)));

function choose(m) {
  if (isTwo(m.id) && !onCard(m) && !usable()) { openPair("pair"); return; }      // its other half does not answer: what to do about it
  pick = m.id;
  if (!onCard(m) && !(want && want.id === m.id)) { want = { id: m.id, at: performance.now() }; delete broke[m.id]; src.load(m.id); }
  paint();
}
function side(v) { hot = v; mem.set("anaelith.uncensored", v ? "1" : "0"); paint(); }

const marks = [];                                   // what happened on the ribbon's two minutes: { at, text }
function receive(s) {
  const had = !!M, before = M && mains().find(onCard); M = s;
  const now = mains().find(onCard);
  if (now && before && now.id !== before.id || now && !before && had) marks.push({ at: performance.now(), text: t("loaded", { n: pretty(now.id) }) });
  if (want && want.again) { if (!now || now.id !== want.id || M.startup && M.startup.state === "starting") want.again = false; }      // that model, once the server has started again
  if (want && !want.again && now && now.id === want.id) { applying = 0; const s1 = (performance.now() - want.at) / 1000; if (s1 > 9) mem.set(`anaelith.load.${want.id}`, Math.round(s1)); want = null; }
  if (want && performance.now() - want.at > 180000) want = null;
  if (!pick && now) pick = now.id;
  note(""); paint();
}
const note = s => { if ($("#note").textContent !== s) $("#note").textContent = s; };

/* the key, when the server asks for one: a form in the conversation's place until a key is typed */
let refused = false, locked = null;
function ask() {
  return new Promise(ok => {
    refused = !!key.get(); locked = v => { key.set(v); locked = null; $("#chat").classList.remove("locked"); hint(); ok(); }; $("#chat").classList.add("locked"); hint();
  });
}

const live = {
  async start() {
    for (;;) {
      try {
        const r = await fetch("api/state/stream", { cache: "no-store", headers: head() });
        if (r.status === 401) { await ask(); continue; }
        if (!r.ok) throw 0;
        const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
        for (;;) {
          const { value, done } = await rd.read(); if (done) throw 0;
          buf += dec.decode(value, { stream: true });
          let i; while ((i = buf.indexOf("\n\n")) >= 0) { const ev = buf.slice(0, i); buf = buf.slice(i + 2); const d = ev.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trim()).join(""); if (d.startsWith("{")) receive(JSON.parse(d)); }
        }
      } catch (_) { if (want) want.again = false; note(t(performance.now() - applying < 60000 && applying ? "applying" : "off")); await new Promise(r => setTimeout(r, 2000)); }
    }
  },
  load(id) { fetch("v1/load", { method: "POST", headers: head(), body: JSON.stringify({ model: id }) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }).catch(e => { want = null; broke[id] = e.message; note(e.message); paint(); }); },
  set(body) { return fetch("api/model-settings", { method: "POST", headers: head(), body: JSON.stringify(body) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }); },
  get(body) { return fetch("api/model-download", { method: "POST", headers: head(), body: JSON.stringify(body) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }); },
  pair(body) { return fetch("api/second", { method: "POST", headers: head(), body: JSON.stringify(body) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }); },
  quick(body) { return fetch("api/first-read", { method: "POST", headers: head(), body: JSON.stringify(body) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }); },
  async say(body, on, signal) {
    const r = await fetch(`${API}v1/chat/completions`, { method: "POST", signal, headers: head(), body: JSON.stringify({ ...body, stream: true }) });
    if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || `HTTP ${r.status}`);
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await rd.read(); if (done) return;
      buf += dec.decode(value, { stream: true }); const ls = buf.split("\n"); buf = ls.pop();
      for (const l of ls) { if (!l.startsWith("data: ") || l.includes("[DONE]")) continue; const d = JSON.parse(l.slice(6)); if (d.error) throw new Error(d.error.message); const x = ((d.choices || [])[0] || {}).delta || {}; on(x.content || "", x.reasoning_content || x.reasoning || "", d.timings); }
    }
  } };

const src = window.ANAELITH_PLAYED ? window.ANAELITH_PLAYED({ receive, marks, onCard, loaded: n => t("loaded", { n }) }) : live;

/* ---- the models and the card ---- */
let drawn = "", centred = "";
/* a model's settings, in the conversation's place while they are open; the arena shows what they take of the card: the model's blocks, then the context's */
const size = n => n >= 1048576 ? `${n / 1048576}M` : `${Math.round(n / 1024)}K`, SIZES = [16384, 32768, 65536, 131072, 262144, 524288, 1048576], KEYS = ["context", "pictures", "kv", "slots", "effort", "temperature", "cache_mib"];
const LEVELS = ["none", "low", "medium", "high", "xhigh", "max"], FINE = { fp16: "kvFine", int8: "kvEven", fp8: "kvEven", nvfp4: "kvTight" };
const rowOf = id => rows().find(m => m.id === id) || {}, same = (a, b) => KEYS.every(k => (a[k] ?? null) === (b[k] ?? null));
function offers(id) {                                // what this model takes: the engine's own lists, in the page's order
  const s = shelf(id).set, r = rowOf(id), kv = (r.kv || {}).supported || [], own = s.usual.kv || (r.kv || {}).default, even = ["int8", "fp8"].includes(own) ? own : ["int8", "fp8"].find(k => kv.includes(k));
  return { sizes: [...new Set([...SIZES.filter(n => n <= s.max), s.usual.context, s.now.context])].sort((a, b) => a - b), kv: ["fp16", even, "nvfp4"].filter(k => k && kv.includes(k)), own,
    effort: ((r.reasoning || {}).supported_efforts || []).slice().sort((a, b) => LEVELS.indexOf(a) - LEVELS.indexOf(b)), ownEffort: s.usual.effort || (r.reasoning || {}).default_effort };
}
function kits(id) {                                  // three ready-made choices
  const s = shelf(id).set, o = offers(id), least = o.effort.find(e => e !== "none");
  return { fast: { ...s.usual, context: Math.min(65536, s.max), slots: 1, ...(least ? { effort: least } : {}) }, usual: { ...s.usual }, long: { ...s.usual, context: s.max, slots: 1, ...(o.kv.includes("nvfp4") ? { kv: "nvfp4" } : {}) } };
}
function takes(id, d) {                              // GB of the card a full context takes with these settings; null when it is not known
  const s = shelf(id).set, k = s.kib[d.kv || offers(id).own], n = s.resident ? Math.min(d.context, s.resident) : d.context; return k ? k * n / 1048576 : null;
}
const CARD = 23.9;
function planned() {                                 // the arena's share where the context begins, while the settings are open
  if (!draft) return null; const g = takes(draft.id, draft), box = shelf(draft.id); if (g == null) return null;
  const full = box.dense ? Math.min(CARD, box.gib + g) : CARD; return { part: Math.max(.08, (full - Math.min(g, CARD * .8)) / CARD), fill: full / CARD };
}
/* the settings are instruments: the context is a crown around the arena, its light dragged along it; the others each draw what they do (gauge, below) */
const NAMES = { context: "setCtx", kv: "setKv", effort: "setEffort", temperature: "setTemp", slots: "setSlots", cache_mib: "setCache", pictures: "setPics" };
const ask1 = k => `<button type="button" class="ask1" data-k="why" data-v="${k}" aria-label="${esc(t("why", { n: t(NAMES[k]) }))}" title="${esc(t("why", { n: t(NAMES[k]) }))}">?</button>`;
/* the explanations: a scene in the arena's place for each setting (web/home-lessons.js), its words, and the setting itself to play with */
let lesson = null, lessonAt = 0, plays = {}, told = "";
const TOUR = ["context", "effort", "temperature", "kv", "slots", "cache_mib", "pictures"], tour = () => TOUR.filter(k => plays[k]);
function teach(k) { const was = lesson; lesson = k; if (k && k !== was) lessonAt = performance.now(); if (!k) lessonAt = 0; paint(); if (k && k !== was) { const e = $("#lesson").querySelector("h3"); if (e && e.focus) e.focus({ preventScroll: true }); } }
function explain() {
  const box = $("#lesson"), all = tour(); if (!draft || lesson && !plays[lesson]) lesson = null; box.hidden = !lesson; document.body.classList.toggle("learning", !!lesson); for (const e of document.querySelectorAll("#tune .tool")) e.classList.toggle("told", e.dataset.tool === lesson);
  if (!lesson) { told = ""; return; } const i = all.indexOf(lesson), p = plays[lesson];
  const html = `<div class="scene"><canvas aria-hidden="true"></canvas></div><div class="words"><h3 tabindex="-1">${esc(t(`l_${lesson}`))}</h3><p class="is">${esc(t(`l_${lesson}_is`))}</p><div class="play" role="radiogroup" aria-label="${esc(t(NAMES[lesson]))}"><span>${esc(t(NAMES[lesson]))}</span>${p.list.map(([v, x]) => `<button type="button" role="radio" data-k="${lesson}" data-v="${esc(String(v))}" aria-checked="${v === p.on}">${esc(x)}</button>`).join("")}</div>`
    + `<div class="ways"><p>${esc(t(`l_${lesson}_less`))}</p><p>${esc(t(`l_${lesson}_more`))}</p></div></div><nav>${all.map((k, j) => `<button type="button" class="dot" data-k="why" data-v="${k}" aria-label="${esc(t(NAMES[k]))}" title="${esc(t(NAMES[k]))}"${j === i ? ' aria-current="step"' : ""}></button>`).join("")}<span></span>${i ? `<button type="button" data-k="why" data-v="${all[i - 1]}">${esc(t("prev"))}</button>` : `<button type="button" data-k="learnt">${esc(t("close"))}</button>`}<button type="button" class="ok" data-k="${i < all.length - 1 ? "why" : "learnt"}" data-v="${all[i + 1] || ""}">${esc(t(i < all.length - 1 ? "next" : "learnt"))}</button></nav>`;
  if (html === told) return; const n = document.createElement("div"), was = box.querySelector(".scene canvas"), f = document.activeElement && document.activeElement.closest("#lesson") ? document.activeElement : null, sel = f && f.dataset.k && `[data-k="${f.dataset.k}"][data-v="${CSS.escape(f.dataset.v || "")}"]`, again = told.slice(0, 400) === html.slice(0, 400) && told.split("<nav>")[1] === html.split("<nav>")[1]; told = html;
  if (again && was) { n.innerHTML = html; const a = box.querySelector(".play"), b = n.querySelector(".play"); if (a && b) a.replaceWith(b); } else { n.innerHTML = html; const c = n.querySelector && n.querySelector(".scene canvas"); if (was && c) c.replaceWith(was); box.innerHTML = ""; if (n.childNodes) box.append(...n.childNodes); else box.innerHTML = html; }
  if (sel) { const e = box.querySelector(sel); if (e) e.focus(); }
}
let stage = null;
function scene(now, dt, lit) {
  if (!lesson || !window.HomeLessons) { stage = null; return; } const cv1 = $("#lesson").querySelector(".scene canvas"); if (!cv1) return; const w = cv1.clientWidth, h = cv1.clientHeight, d = Math.min(2, devicePixelRatio || 1); if (!w || !h) return;
  if (cv1.width !== Math.round(w * d) || cv1.height !== Math.round(h * d)) { cv1.width = Math.round(w * d); cv1.height = Math.round(h * d); } const to = plays[lesson].level; if (!stage || stage.k !== lesson) stage = { k: lesson, v: to }; stage.v += (to - stage.v) * (still ? 1 : 1 - Math.exp(-dt / .28));
  const c = cv1.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); c.globalCompositeOperation = "source-over"; c.clearRect(0, 0, w, h); if (lesson !== "pictures") c.globalCompositeOperation = "lighter"; c.lineCap = c.lineJoin = "round"; window.HomeLessons[lesson](c, w, h, stage.v, still ? 4 : (now - lessonAt) / 1000 + 2, still ? 1 : Math.min(1, (now - lessonAt) / 1300), lit);
}
const tool = (k, list, on, note, level) => `<div class="tool pane" data-tool="${k}" data-level="${level}" title="${esc(note || "")}"><canvas aria-hidden="true"></canvas>${ask1(k)}<p class="name">${esc(t(NAMES[k]))}</p><div class="opts" role="radiogroup" aria-label="${esc(t(NAMES[k]))}">${list.map(([v, text]) => `<button type="button" role="radio" data-k="${k}" data-v="${esc(String(v))}" aria-checked="${v === on}">${esc(text)}</button>`).join("")}</div></div>`;
let tuned = "";
function tune() {
  const box = $("#tune"), s = draft && shelf(draft.id).set; if (draft && !s) draft = null;
  document.body.classList.toggle("tuning", !!draft); box.hidden = !draft; if (!draft) { tuned = ""; plays = {}; explain(); return; }
  const id = draft.id, o = offers(id), k = kits(id), g = takes(id, draft), at = o.sizes.indexOf(draft.context), temp = draft.temperature ?? null, live = KEYS.every(x => x === "effort" || x === "temperature" || (draft[x] ?? null) === (s.now[x] ?? null)) && onCard(rowOf(id));
  const slots = [1, 2, 4, 8].concat([1, 2, 4, 8].includes(draft.slots) ? [] : [draft.slots]).sort((a, b) => a - b), cache = [...new Set([0, 4096, 8192, 16384, s.usual.cache_mib, draft.cache_mib])].sort((a, b) => a - b), temps = [[.3, t("calm")], [s.usual.temperature ?? null, t("asIs")], [1.3, t("bold")]];
  const share = (list, v) => { const i = list.indexOf(v); return list.length > 1 ? Math.max(0, i) / (list.length - 1) : 1; }, kv = draft.kv || o.own, effort = draft.effort || o.ownEffort;
  plays = { context: { list: o.sizes.map(n => [n, size(n)]), on: draft.context, level: share(o.sizes, draft.context) },
    ...(o.effort.length > 1 ? { effort: { list: o.effort.map(v => [v, t(`e_${v}`)]), on: effort, level: share(o.effort, effort) } } : {}),
    temperature: { list: temps, on: temp, level: temp == null || temp === s.usual.temperature ? .45 : temp < .6 ? .06 : 1 },
    ...(o.kv.length > 1 ? { kv: { list: o.kv.map(v => [v, t(FINE[v])]), on: kv, level: 1 - share(o.kv, kv), note: t("kvNote") } } : {}),
    ...(s.slots ? { slots: { list: slots.map(n => [n, String(n)]), on: draft.slots, level: draft.slots, note: draft.slots > 1 ? t("slotsNote") : t("slotOne") } } : {}),
    ...(s.cache ? { cache_mib: { list: cache.map(n => [n, n ? t("size", { n: num(n / 1024) }) : t("none0")]), on: draft.cache_mib, level: Math.min(1, draft.cache_mib / 16384), note: t("cacheNote") } } : {}),
    ...(s.sees ? { pictures: { list: [[false, t("no")], [true, t("yes")]], on: draft.pictures, level: draft.pictures ? 1 : 0 } } : {}) };
  explain();
  const html = `<div class="crown"><svg aria-hidden="true"></svg><p class="big">${size(draft.context)}</p><p class="pages">${esc(t("pages", { n: num(Number((draft.context / 400).toPrecision(2))) }))}</p>`
    + `<input type="range" data-k="context" min="0" max="${o.sizes.length - 1}" step="1" value="${at}" style="--at:${share(o.sizes, draft.context)}" aria-label="${esc(t("setCtx"))}" aria-valuetext="${size(draft.context)}"><div class="ticks" aria-hidden="true">${o.sizes.map((n, i) => `<i${i === at ? ' class="on"' : n === s.usual.context ? ' class="own"' : ""}>${size(n)}</i>`).join("")}</div></div>`
    + `<button type="button" class="learn pane" data-k="why" data-v="context"><i aria-hidden="true">?</i>${esc(t("learn"))}</button><div class="kits" role="group">${["fast", "usual", "long"].map(x => `<button type="button" class="pane" data-k="kit" data-v="${x}" aria-pressed="${same(k[x], draft)}"><b>${esc(t(`kit_${x}`))}</b><span>${esc(t(`kit_${x}_is`))}</span></button>`).join("")}</div>`
    + (g == null ? "" : `<p class="room"><i class="bar" style="--m:${planned().part};--f:${planned().fill}"></i>${esc(t("takes", { n: num(g, g < 10 ? 1 : 0) }))}</p>`)
    + `<div class="tools">`
    + ["effort", "temperature", "kv", "slots", "cache_mib"].filter(x => plays[x]).map(x => tool(x, plays[x].list, plays[x].on, plays[x].note, plays[x].level)).join("")
    + (s.sees ? `<label class="tool pane" data-tool="pictures" data-level="${draft.pictures ? 1 : 0}"><canvas aria-hidden="true"></canvas>${ask1("pictures")}<span class="name">${esc(t("setPics"))}</span><input type="checkbox" role="switch" data-k="pictures"${draft.pictures ? " checked" : ""}></label>` : "")
    + `</div><div class="do"><p>${esc(same(s.now, draft) ? "" : t(live ? "liveNote" : "setNote"))}</p><button type="button" class="shut" data-k="shut">${esc(t("close"))}</button>${same(s.now, s.usual) ? "" : `<button type="button" data-k="reset">${esc(t("setReset"))}</button>`}<button type="button" class="ok" data-k="apply"${same(s.now, draft) && onCard(rowOf(id)) ? " disabled" : ""}>${esc(t(live ? "setKeep" : "setApply"))}</button></div>`;
  if (html === tuned) return; const first = !tuned; tuned = html;
  const f = document.activeElement && document.activeElement.closest("#tune") ? document.activeElement : null, sel = f && f.dataset.k && `[data-k="${f.dataset.k}"]${f.dataset.v ? `[data-v="${CSS.escape(f.dataset.v)}"]` : ""}`;
  const parts = [".big", ".pages", ".ticks", ".room", ".kits", ".do"];
  if (!first && box.querySelector(".crown") && box.querySelectorAll) {      // the instruments go on moving: only the words around them change
    const n = document.createElement("div"); n.innerHTML = html;
    if (n.querySelectorAll && n.querySelectorAll(".tool").length === box.querySelectorAll(".tool").length) {
      for (const q of parts) { const a = box.querySelector(q), b = n.querySelector(q); if (a && b) a.replaceWith(b); }
      const was = [...box.querySelectorAll(".tool")]; n.querySelectorAll(".tool").forEach((b, i) => { const a = was[i]; a.dataset.level = b.dataset.level; a.title = b.title; const p = a.querySelector(".opts"), q = b.querySelector(".opts"); if (p && q) p.replaceWith(q); const c = a.querySelector("input"), d = b.querySelector("input"); if (c && d) c.checked = d.checked; });
      const r = box.querySelector("input[type=range]"); r.max = o.sizes.length - 1; r.value = at; r.style.setProperty("--at", share(o.sizes, draft.context)); r.setAttribute("aria-valuetext", size(draft.context));
      if (sel) { const e = box.querySelector(sel); if (e && e !== document.activeElement) e.focus(); } return;
    }
  }
  box.innerHTML = html; if (sel) { const e = box.querySelector(sel); if (e) e.focus(); }
}
/* the crown: stops on an arc of the floor outside the arena, from the left round the front to the right */
const A0 = Math.PI + .1, A1 = -.1, OUT = 1.13; let crownAt = null, glide = null;
const crownPoint = (k, r) => { const a = A0 + (A1 - A0) * k, e = core.edge(a, r); return [R.core.left + R.core.width / 2 + e[0] * R.rim, R.core.top + R.core.height / 2 + e[1] * R.rim]; };
function crown(now, dt, lit) {
  if (!draft || lesson || !core || !R.core.width) { glide = null; return; } const s = shelf(draft.id).set; if (!s) return;
  const sizes = offers(draft.id).sizes, n = sizes.length - 1, to = n ? sizes.indexOf(draft.context) / n : 1, usual = n ? sizes.indexOf(s.usual.context) / n : 1; glide = glide == null ? 0 : glide + (to - glide) * (still ? 1 : 1 - Math.exp(-dt / .11));
  const arc = (a, b, r, c, al, w) => { g.beginPath(); const m = Math.max(2, Math.ceil(Math.abs(b - a) * 90)); for (let i = 0; i <= m; i++) { const p = crownPoint(a + (b - a) * i / m, r); i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); } g.strokeStyle = rgba(c, al); g.lineWidth = w; g.stroke(); };
  g.lineCap = "round"; arc(0, 1, OUT, GREY, .2, 1); arc(0, 1, OUT + .115, GREY, .1, 1);
  for (let i = 0; i <= n * 8; i++) { const k = i / (n * 8 || 1), big = i % 8 === 0, on = k <= glide + .001, p = crownPoint(k, OUT + (big ? -.012 : .018)), q = crownPoint(k, OUT + (big ? .098 : .05)); g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.strokeStyle = rgba(on ? lit : GREY, on ? big ? .95 : .55 : big ? .42 : .17); g.lineWidth = big ? 1.7 : 1; g.stroke(); }
  for (const [w, a] of [[15, .07], [7, .16], [2.4, .95]]) arc(0, glide, OUT, lit, a, w);
  g.textAlign = "center"; g.textBaseline = "middle"; g.font = "400 14px Outfit, system-ui, sans-serif";
  sizes.forEach((v, i) => { const k = n ? i / n : 1, p = crownPoint(k, OUT + .225), here = v === draft.context; g.fillStyle = here ? "#fff" : rgba([157, 181, 186], k === usual ? 1 : .72); g.fillText(size(v), p[0], p[1]); if (k === usual && !here) { g.beginPath(); g.arc(p[0], p[1] + 13, 1.8, 0, 7); g.fillStyle = rgba(lit, .9); g.fill(); } });
  const ring1 = document.activeElement; if (ring1 && ring1.type === "range" && ring1.matches(":focus-visible")) { const p = crownPoint(glide, OUT); g.beginPath(); g.arc(p[0], p[1], 21, 0, 7); g.strokeStyle = rgba(lit, .9); g.lineWidth = 2; g.stroke(); }
  const h = crownPoint(glide, OUT), beat = 1 + (still ? 0 : .06 * Math.sin(now / 420)), z = 11 * beat; crownAt = h;
  const gl = g.createRadialGradient(h[0], h[1], 0, h[0], h[1], 46); gl.addColorStop(0, rgba(lit, .75)); gl.addColorStop(.35, rgba(lit, .2)); gl.addColorStop(1, rgba(lit, 0)); g.fillStyle = gl; g.beginPath(); g.arc(h[0], h[1], 46, 0, 7); g.fill();
  const c = [R.core.left + R.core.width / 2, R.core.top + R.core.height / 2], ray = g.createLinearGradient(h[0], h[1], c[0], c[1]); ray.addColorStop(0, rgba(lit, .5)); ray.addColorStop(.62, rgba(lit, 0)); g.beginPath(); g.moveTo(h[0], h[1]); g.lineTo(c[0], c[1]); g.strokeStyle = ray; g.lineWidth = 1.2; g.stroke();
  const face = (pts, col) => { g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(h[0] + p[0] * z, h[1] + p[1] * z) : g.moveTo(h[0] + p[0] * z, h[1] + p[1] * z)); g.closePath(); g.fillStyle = col; g.fill(); }, was = g.globalCompositeOperation; g.globalCompositeOperation = "source-over";
  face([[0, -1.25], [.86, -.1], [0, .16]], "#fff"); face([[0, -1.25], [-.86, -.1], [0, .16]], rgba(mix(lit, [255, 255, 255], .55), 1)); face([[-.86, -.1], [0, .16], [0, 1.25]], rgba(mix(lit, [10, 30, 36], .35), 1)); face([[.86, -.1], [0, .16], [0, 1.25]], rgba(lit, 1)); g.globalCompositeOperation = was;
}
function grab(e) {                                   // the stop nearest to the pointer
  const sizes = offers(draft.id).sizes, n = sizes.length - 1; let best = 0, d = 1e9; for (let i = 0; i <= n; i++) { const p = crownPoint(n ? i / n : 1, OUT + .05), q = Math.hypot(p[0] - e.clientX, p[1] - e.clientY); if (q < d) { d = q; best = i; } } return { i: best, d };
}
/* what each instrument draws: the setting's effect, live. v: its level, glided */
const gauge = {
  effort(c, w, h, v, s, lit) {                       // a thought on its way to the answer: the longer it thinks, the more loops it makes
    const loops = Math.round(v * 5), y = h * .74, seg1 = (w - 30) / Math.max(1, loops), r = Math.min(h * .27, seg1 * .42), path = k => { const x = 13 + k * (w - 30); if (!loops) return [x, y - h * .16 - Math.sin(k * Math.PI) * 4]; const p = Math.min(loops - 1e-6, k * loops), f = Math.min(1, Math.max(0, (p % 1 - .16) / .68)), a = Math.PI * 2 * f; return [x + Math.sin(a) * r, y - (1 - Math.cos(a)) * r]; };
    c.beginPath(); for (let i = 0; i <= 420; i++) { const p = path(i / 420); i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); } c.strokeStyle = rgba(lit, .34); c.lineWidth = 1.2; c.stroke();
    const at = s * (.62 - v * .3) % 1.15; for (let j = 0; j < 26; j++) { const k = at - j * .008; if (k < 0 || k > 1) continue; const p = path(k); c.beginPath(); c.arc(p[0], p[1], 2.6 * (1 - j / 30), 0, 7); c.fillStyle = rgba(j ? lit : [255, 255, 255], .9 * (1 - j / 26)); c.fill(); }
    c.beginPath(); c.arc(w - 13, path(1)[1], at > .97 ? 5.5 : 3, 0, 7); c.fillStyle = rgba(lit, .95); c.fill();
  },
  temperature(c, w, h, v, s, lit) {                  // a wave: still when precise, wild when inventive
    for (let l = 0; l < 7; l++) { const f = l / 6 - .5; c.beginPath(); for (let x = 8; x <= w - 8; x += 3) { const u = x / w, e = Math.sin(u * Math.PI), y = h * .5 + e * (h * (.05 + .07 * v) * Math.sin(u * 9 + s * 1.3) + f * h * .5 * v * Math.sin(u * (7 + l * 2.3) + s * (1 + l * .31) + l * 2) + h * .11 * v * v * Math.sin(u * 31 + s * 3.1 + l * 4)); x === 8 ? c.moveTo(x, y) : c.lineTo(x, y); } c.strokeStyle = rgba(l === 3 ? mix(lit, [255, 255, 255], .5) : lit, l === 3 ? .95 : .12 + .3 * v); c.lineWidth = l === 3 ? 1.8 : 1; c.stroke(); }
  },
  kv(c, w, h, v, s, lit) {                           // the same curve kept with more or fewer steps
    const n = Math.round(9 + v * v * 62), y = u => .5 + .3 * Math.sin(u * 6.2 + s * .5) * Math.cos(u * 2.4 - s * .22), q = 4 + Math.round(v * 40), d = (w - 24) / n; for (let i = 0; i < n; i++) { const a = Math.round(y((i + .5) / n) * q) / q, x = 12 + i * d, top = h * (.1 + .8 * (1 - a)); const gr = c.createLinearGradient(0, top, 0, h * .92); gr.addColorStop(0, rgba(lit, .5)); gr.addColorStop(1, rgba(lit, 0)); c.fillStyle = gr; c.fillRect(x, top, Math.max(1, d - Math.min(3, d * .3)), h * .92 - top); c.fillStyle = rgba(mix(lit, [255, 255, 255], .45), .95); c.fillRect(x, top, Math.max(1, d - Math.min(3, d * .3)), 1.6); }
  },
  slots(c, w, h, v, s, lit) {                        // the threads that run side by side
    const n = Math.max(1, Math.round(v)); for (let i = 0; i < n; i++) { const f = n > 1 ? i / (n - 1) - .5 : 0, y = k => h * .5 + f * h * .74 * Math.sin(Math.min(1, k * 2.6) * Math.PI / 2) + Math.sin(k * 7 + s + i) * 1.6; c.beginPath(); for (let k = 0; k <= 1.001; k += .02) { const x = 10 + k * (w - 20); k ? c.lineTo(x, y(k)) : c.moveTo(x, y(k)); } c.strokeStyle = rgba(lit, .34); c.lineWidth = n > 4 ? 1 : 1.5; c.stroke();
      const k = (s * (.5 - .035 * n) + seed(i + 5) * 1.3) % 1.1; for (let j = 0; j < 10; j++) { const z = k - j * .014; if (z < 0 || z > 1) continue; c.beginPath(); c.arc(10 + z * (w - 20), y(z), (n > 4 ? 1.9 : 2.6) * (1 - j / 12), 0, 7); c.fillStyle = rgba(j ? lit : [255, 255, 255], .95 * (1 - j / 10)); c.fill(); } }
  },
  cache_mib(c, w, h, v, s, lit) {                    // sheets of past conversations, kept one behind the other
    const n = 9, full = v * n; for (let i = n - 1; i >= 0; i--) { const on = Math.min(1, Math.max(0, full - i)), x = w * .17 + i * w * .055, y = h * .93 - i * h * .038, a = w * .24, b = h * .38, lift = on * 2 * Math.sin(s * 1.4 - i * .5); c.beginPath(); c.moveTo(x, y - lift); c.lineTo(x + a, y - h * .13 - lift); c.lineTo(x + a, y - h * .13 - b - lift); c.lineTo(x, y - b - lift); c.closePath(); c.fillStyle = on ? rgba(lit, .05 + .1 * on) : rgba(GREY, .02); c.fill(); c.strokeStyle = on ? rgba(lit, .25 + .6 * on) : rgba(GREY, .16); c.lineWidth = 1; c.stroke(); }
  },
  pictures(c, w, h, v, s, lit) {                     // an iris, open when it sees
    const x = w / 2, y = h * .5, r = h * .4, open = r * (.1 + .62 * v), n = 7; c.lineWidth = 1.1; c.beginPath(); c.arc(x, y, r, 0, 7); c.strokeStyle = rgba(lit, .3 + .4 * v); c.stroke(); if (v > .05) { const gl = c.createRadialGradient(x, y, 0, x, y, open); gl.addColorStop(0, rgba([255, 255, 255], .75 * v)); gl.addColorStop(.4, rgba(lit, .4 * v)); gl.addColorStop(1, rgba(lit, 0)); c.fillStyle = gl; c.beginPath(); c.arc(x, y, open, 0, 7); c.fill(); }
    for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2 + s * .12, b = a + 1.25 - .35 * v; c.beginPath(); c.moveTo(x + Math.cos(a) * r, y + Math.sin(a) * r); c.lineTo(x + Math.cos(b) * open, y + Math.sin(b) * open); const d = b + Math.PI * 2 / n; c.lineTo(x + Math.cos(d) * open, y + Math.sin(d) * open); c.strokeStyle = rgba(lit, .35 + .5 * v); c.stroke(); }
    if (v > .5) { const k = s * .35 % 1, yy = y - r + 2 * r * k, half = Math.sqrt(Math.max(0, r * r - (yy - y) ** 2)); c.beginPath(); c.moveTo(x - half, yy); c.lineTo(x + half, yy); c.strokeStyle = rgba([255, 255, 255], .5 * Math.sin(k * Math.PI)); c.stroke(); }
  } };
const levels = new WeakMap();
function instruments(now, dt, lit) {
  if (!draft) return; const d = Math.min(2, devicePixelRatio || 1);
  for (const e of document.querySelectorAll("#tune .tool")) {
    const cv1 = e.querySelector("canvas"), w = cv1.clientWidth, h = cv1.clientHeight; if (!w || !h) continue; if (cv1.width !== Math.round(w * d) || cv1.height !== Math.round(h * d)) { cv1.width = Math.round(w * d); cv1.height = Math.round(h * d); }
    const to = +e.dataset.level, v = levels.has(e) ? levels.get(e) + (to - levels.get(e)) * (still ? 1 : 1 - Math.exp(-dt / .16)) : to; levels.set(e, v);
    const c = cv1.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); c.globalCompositeOperation = "lighter"; c.lineCap = c.lineJoin = "round"; gauge[e.dataset.tool](c, w, h, v, still ? 3 : now / 1000, lit);
  }
}
function openTune(id) { joining = false; const s = shelf(id).set; draft = draft && draft.id === id || !s ? null : { id, ...s.now }; paint(); if (draft) { const e = $("#tune").querySelector("input[type=range]"); if (e && e.focus) e.focus({ preventScroll: true }); measure(); } }
function turnTo(k, v) {
  const s = shelf(draft.id).set, o = offers(draft.id);
  if (k === "kit") Object.assign(draft, kits(draft.id)[v]);
  else if (k === "context") draft.context = o.sizes.includes(+v) ? +v : o.sizes[+v]; else if (k === "pictures") draft.pictures = v === "true"; else if (k === "slots" || k === "cache_mib") draft[k] = +v; else if (k === "temperature") draft.temperature = v === "null" ? null : +v;
  else if (k === "kv") draft.kv = v === o.own ? s.usual.kv : v; else if (k === "effort") draft.effort = v === o.ownEffort ? s.usual.effort : v; else draft[k] = v;
  paint();
}
function settle(reset) {
  const { id, ...d } = draft, s = shelf(id).set, body = reset ? { model: id, reset: true } : { model: id, ...Object.fromEntries(KEYS.filter(k => (d[k] ?? null) !== (s.now[k] ?? null)).map(k => [k, d[k] ?? null])) };
  const to = reset ? s.usual : d, live = KEYS.every(x => x === "effort" || x === "temperature" || (to[x] ?? null) === (s.now[x] ?? null));
  draft = null; pick = id; delete broke[id];
  if (live && !reset && same(s.now, d)) { choose(rowOf(id)); return; }                                 // nothing changed: just load it
  if (!live) { applying = performance.now(); want = { id, at: applying, again: true }; }
  Promise.resolve(src.set && src.set(body)).then(() => { if (live && !onCard(rowOf(id))) choose(rowOf(id)); }).catch(e => { want = null; applying = 0; broke[id] = e.message; paint(); }); paint();
}
/* the models on their way: the server says why each is not served yet, {name: reason}; one that is off is not shown, a censored and uncensored pair is one */
function soon() {
  return Object.entries(M && M.coming || {}).filter(([id, why]) => !rows().some(m => m.id === id) && !/-Uncensored$/.test(id) && !/^it is off/.test(why) && !shelf(id).no && !shelf(id).offer).map(([id, why]) => {
    const p = /^downloading, (\d+) %/.exec(why);
    return { id, p: p ? +p[1] : null, is: p ? t("getP", { p: p[1] }) : /^waiting for its download/.test(why) ? t("get") : /^it joins/.test(why) ? t("soon") : why };
  });
}
/* the app's own models that are not on the disk: each with its download button, the smallest first. `taking`: what was just clicked, until the state says it */
const taking = {}; let coming1 = null;                // coming1: the one being downloaded now
function toTake() {
  const l = Object.entries(M && M.shelf || {}).filter(([id, s]) => s.offer && !rows().some(m => m.id === id)).map(([id, s]) => {
    const o = s.offer, why = (M.coming || {})[id] || "", p = /^downloading, (\d+) %/.exec(why); if (taking[id] && (taking[id].on === !!o.asked || performance.now() - taking[id].at > 8000)) delete taking[id];
    return { id, o, asked: taking[id] ? taking[id].on : !!o.asked, p: p ? +p[1] : null, soon: /^it joins/.test(why), bad: /^waiting, next try/.test(why) ? why : "" };
  }).sort((a, b) => a.o.gib - b.o.gib), one = l.find(x => x.asked && x.p != null); coming1 = one || null;
  return l.map(x => {
    const { id, o } = x, alone = isTwo(id) && !usable(), is = !x.asked ? t(`o_${o.is}`) : x.soon ? t("soon") : x.p != null ? t("getP", { p: x.p }) : one ? t("turn") : t("get"), part = o.left && o.left < o.gib;
    return `<article class="slab offer${x.asked ? " coming" : ""}"><div class="go"><h2>${esc(pretty(id))}</h2><p class="is">${esc(is)}</p><p class="can">${esc([t(o.video ? "vid" : "img"), t("ctx", { n: size(o.context) })].join(lang === "ar" ? "، " : lang === "zh" ? "，" : ", "))}</p>`
      + (x.asked && x.bad ? `<p class="why">${esc(x.bad)}</p>` : broke[id] ? `<p class="why">${esc(broke[id])}</p>` : "") + `</div>`
      + (alone ? `<button type="button" class="take" data-join="1">${esc(two().paired ? twoSays() : t("join"))}</button>` : x.asked ? x.soon ? "" : `<button type="button" class="take halt" data-halt="${esc(id)}">${esc(t("halt"))}</button>` : o.short ? `<p class="short">${esc(t("short", { n: num(o.short) }))}</p>` : `<button type="button" class="take" data-get="${esc(id)}">${esc(t(part ? "goOn" : "take", { n: num(part ? o.left : o.gib) }))}</button>`)
      + (x.asked && x.p != null ? `<div class="fill"><i style="width:${x.p}%"></i></div>` : "") + `</article>`;
  }).join("");
}
function take(id, on) { taking[id] = { on, at: performance.now() }; delete broke[id]; Promise.resolve(src.get(on ? { model: id } : { model: id, stop: true })).catch(e => { delete taking[id]; broke[id] = e.message; paint(); }); paint(); }
let bare = false;                                    // no model yet, only some to download: the conversation's place says what to do
function paint() {
  const c = cur(), L = M && M.live || {}, now = mains().find(onCard), pct = L.load && Number.isFinite(L.load.percent) ? L.load.percent : null;
  const pair = c && twinOf(c); document.body.classList.toggle("hot", !!pair && hot); document.body.classList.toggle("dark", !now);
  const nothing = !!M && (M.startup || {}).state === "waiting"; if (nothing !== bare) { bare = nothing; document.body.classList.toggle("bare", bare); hint(); }
  const gone = Object.entries(M && M.shelf || {}).filter(([, s]) => s.no).map(([id, s]) => `<article class="slab soon"><div class="go"><h2>${esc(pretty(id))}</h2><p class="is">${esc(t(`no_${s.no[0]}`, { n: s.no[1] }))}</p></div></article>`).join("");
  let named = false; const also = found => found && !named ? (named = true, `<p class="also">${esc(t("found"))}</p>`) : "";
  const html = mains().map(m => {
    const box = shelf(m.id), why = !onCard(m) && !loading(m) && (broke[m.id] || m.status.value === "failed" && m.status.error || box.undone) || "", far = box.duo && !onCard(m) && !usable();
    const w = twinOf(m), ld = loading(m), on = onCard(m), ins = (m.architecture || {}).input_modalities || [], k = m.context_length ? (m.context_length >= 1e6 ? `${Math.round(m.context_length / 1048576)}M` : `${Math.round(m.context_length / 1024)}K`) : "";
    const secs = mem.get(`anaelith.load.${m.id}`), is = ld ? (pct != null ? t("loadP", { p: pct }) : t("load")) : on ? t("on") : m.parked_mib != null || m.asleep ? t("parked") : secs ? t("awayT", { s: secs }) : t("away");
    return also(box.found) + `<article class="slab${box.set ? " can-set" : ""}${on ? " on" : ""}${ld ? " ld" : ""}" data-m="${esc(m.id)}"><button type="button" class="go" data-go="${esc(m.id)}"${on ? ' aria-current="true"' : ""}><h2>${esc(pretty(m.id))}</h2><p class="is">${esc(why ? t("broke") : is)}</p>${box.duo ? `<p class="can">${esc(t("two"))}</p>` : ""}`
      + `<p class="can">${esc([ins.includes("video") ? t("vid") : ins.includes("image") ? t("img") : "", k ? t("ctx", { n: k }) : "", box.gib ? t("size", { n: num(box.gib) }) : ""].filter(Boolean).join(lang === "ar" ? "، " : lang === "zh" ? "，" : ", "))}</p>`
      + (why ? `<p class="why">${esc(why)}</p>` : far ? `<p class="why">${esc(t("far"))}</p>` : box.ssd_gib ? `<p class="why">${esc(t("ssd", { n: box.ssd_gib }))}</p>` : "") + `</button>`
      + (box.set ? `<button type="button" class="gear" data-set="${esc(m.id)}" aria-pressed="${!!draft && draft.id === m.id}" aria-label="${esc(t("set"))}" title="${esc(t("set"))}"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 6.5h7M14.5 6.5H17M3 13.5h2.5M10 13.5h7"/><circle cx="12.2" cy="6.5" r="2.2"/><circle cx="7.7" cy="13.5" r="2.2"/></svg></button>` : "")
      + (w && c && c.id === m.id ? `<div class="sides" role="radiogroup" aria-label="${esc(pretty(m.id))}"><button type="button" role="radio" data-side="0" aria-checked="${!hot}">${esc(t("cen"))}</button><button type="button" role="radio" data-side="1" aria-checked="${hot}">${esc(t("unc"))}</button></div>` : "")
      + (ld ? `<div class="fill"><i style="width:${pct == null ? 12 : pct}%"></i></div>` : "") + `</article>`;
  }).join("") + soon().map(x => `<article class="slab soon"><div class="go"><h2>${esc(pretty(x.id))}</h2><p class="is">${esc(x.is)}</p></div>${x.p == null ? "" : `<div class="fill"><i style="width:${x.p}%"></i></div>`}</article>`).join("") + toTake() + (gone ? also(true) + gone : "");
  if (html !== drawn) {
    const f = document.activeElement && document.activeElement.closest("#models") ? document.activeElement : null, sel = f && (f.dataset.k ? `[data-k="${f.dataset.k}"]` : f.dataset.set ? `[data-set="${CSS.escape(f.dataset.set)}"]` : f.dataset.go ? `[data-go="${CSS.escape(f.dataset.go)}"]` : f.dataset.get || f.dataset.halt ? `:is([data-get="${CSS.escape(f.dataset.get || f.dataset.halt)}"], [data-halt="${CSS.escape(f.dataset.get || f.dataset.halt)}"])` : `[data-side="${f.dataset.side}"]`);
    const box = $("#models"), sx = box.scrollLeft, sy = box.scrollTop; box.innerHTML = html; drawn = html; box.scrollLeft = sx; box.scrollTop = sy; edges();
    if (c && c.id !== centred && box.scrollHeight > box.clientHeight + 1 && box.scrollWidth <= box.clientWidth) { centred = c.id; const e = box.querySelector(`[data-m="${CSS.escape(c.id)}"]`); box.scrollTo({ top: e.offsetTop - box.offsetTop - (box.clientHeight - e.offsetHeight) / 2, behavior: still ? "auto" : "smooth" }); }
    if (c && c.id !== centred && box.scrollWidth > box.clientWidth) { centred = c.id; const e = box.querySelector(`[data-m="${CSS.escape(c.id)}"]`); box.scrollTo({ left: e.offsetLeft - box.offsetLeft - (box.clientWidth - e.offsetWidth) / 2, behavior: still ? "auto" : "smooth" }); }
    if (sel) { const e = $("#models " + sel); if (e) e.focus(); }
  }
  tune(); mate();
  const g = M && M.hardware && (M.hardware.gpus || [])[0], ld = mains().find(loading);
  const put = (s, v) => { const e = $(s); if (e.textContent !== v) e.textContent = v; };
  put("#now", draft ? pretty(draft.id) : ld ? pretty(ld.id) : now ? pretty(now.id) : bare && coming1 ? pretty(coming1.id) : M ? t("none") : "");
  put("#fact", draft && takes(draft.id, draft) != null ? `${t("takes", { n: num(takes(draft.id, draft), takes(draft.id, draft) < 10 ? 1 : 0) })}\n${t("legend")}` : ld ? (isTwo(ld.id) && usable() ? t("both", { a: pct == null ? 0 : pct, b: Math.round(100 * (["ready", "linked"].includes((two().engine || {}).phase) ? 1 : (two().engine || {}).phase === "loading" ? twoShare() : 0)) }) : pct != null ? t("loadP", { p: pct }) : t("load")) : now && g ? t("fact", { a: num(g.mem_used / 2 ** 30, 1), b: num(g.mem_total / 2 ** 30), t: Math.round(g.temp) }) : bare ? coming1 ? t("getP", { p: coming1.p }) : t("firstPick") : M ? t("pick") : "");
  put("#speednote", L.queued ? t("queue", { n: L.queued }) : L.slots && L.slots.active > 1 ? t("many", { n: L.slots.active }) : L.state === "reading" ? t("reading") : "");
  document.querySelector(".pic").classList.toggle("no", !!c && !((c.architecture || {}).input_modalities || []).includes("image"));
}
function edges() { const b = $("#models"), room = b.scrollHeight - b.clientHeight; b.classList.toggle("above", room > 1 && b.scrollTop > 4); b.classList.toggle("below", room > 1 && b.scrollTop < room - 4); }      // the list goes on up or down: it fades there
$("#models").onscroll = edges;
$("#models").onclick = e => { const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.join) openPair("pair");
  else if (b.dataset.get || b.dataset.halt) take(b.dataset.get || b.dataset.halt, !!b.dataset.get);
  else if (b.dataset.set) openTune(b.dataset.set);
  else if (b.dataset.side) side(b.dataset.side === "1"); else choose(mains().find(m => m.id === b.dataset.go)); };

$("#lesson").onclick = $("#tune").onclick = e => { const b = e.target.closest("button"); if (!b || !draft) return; const k = b.dataset.k; if (k === "why") { e.preventDefault && e.preventDefault(); teach(b.dataset.v); } else if (k === "learnt") teach(null); else if (k === "shut") { draft = null; paint(); } else if (k === "apply") settle(false); else if (k === "reset") settle(true); else turnTo(k, b.dataset.v); };
$("#tune").oninput = e => { const x = e.target; if (!draft || !x.dataset) return; if (x.dataset.k === "context") { turnTo("context", x.value); } else if (x.dataset.k === "pictures") { draft.pictures = x.checked; paint(); } };
let held = false;
$("#tune").onpointerdown = e => { if (!draft || lesson || !core || !R.core.width || e.target.closest("button, .tool, input")) return; const p = grab(e); if (p.d > 90) return; held = true; $("#tune").setPointerCapture(e.pointerId); turnTo("context", p.i); };
$("#tune").onpointermove = e => { if (!draft || !core || !R.core.width) return; if (held) { const p = grab(e); if (offers(draft.id).sizes[p.i] !== draft.context) turnTo("context", p.i); } else $("#tune").classList.toggle("near", !lesson && !e.target.closest("button, .tool") && grab(e).d < 70); };
$("#tune").onpointerup = $("#tune").onpointercancel = () => { held = false; };
$("#lesson").onkeydown = $("#tune").onkeydown = e => { if (e.key === "Escape") { if (lesson) teach(null); else { draft = null; paint(); } } else if (lesson && /^Arrow(Left|Right)$/.test(e.key) && e.target.type !== "range") { const l = tour(), i = l.indexOf(lesson) + (e.key === "ArrowRight" ? 1 : -1); if (l[i]) teach(l[i]); } };

/* ---- the second One, for a model that runs on two: a small arena behind the first, filled as its half loads, and its page in the conversation's place ---- */
let joining = false, flip = null, refused2 = "", joined = "", askedFrom = null;
/* joining: what the conversation's place shows, "more" the advanced settings, "pair" the second One. Few have two: all of it waits for the switch there */
const duoOn = () => flip ? flip.on : !!two().on;
let fast = null;      // the answer to a long text's first read, as just asked for, until the server says it
function quick() { const on = !!(M && M.first_read && M.first_read.on); if (fast && (fast.on === on || performance.now() - fast.at > 4000)) fast = null; return fast ? fast.on : on; }
function flipFast(on) { const f = fast = { on, at: performance.now() }; refused2 = ""; Promise.resolve(src.quick({ on })).catch(x => { if (fast === f) fast = null; refused2 = x.message; joined = ""; }).then(paint); paint(); }
function flipDuo(on) { const f = flip = { on, at: performance.now() }; refused2 = ""; Promise.resolve(src.pair({ on })).catch(x => { if (flip === f) flip = null; refused2 = x.message; joined = ""; }).then(paint); if (on) openPair("pair"); else paint(); }
const two = () => M && M.second || {}, isTwo = id => !!shelf(id).duo, usable = () => two().state === "ok", half = () => Object.entries(two().packs || {}).find(([k]) => k === two().model) || Object.entries(two().packs || {})[0];
function twoShare() { const s = two(), e = s.engine || {}, p = (half() || [])[1] || {}; if (!usable()) return 0; if (["ready", "linked"].includes(e.phase)) return 1; if (e.phase === "loading") return (e.percent || 0) / 100; return p.state === "coming" && p.total ? p.done / p.total : 0; }
function twoSays() {                                 // one line: how it is
  const s = two(), e = s.engine || {}, p = (half() || [])[1] || {}, n = s.address || "";
  if (s.near && ["absent", "away"].includes(s.state)) return t("s_near", { n: s.near });
  if (s.state !== "ok") return t(`s_${["found", "away", "taken", "forgotten", "old", "clock", "refused"].includes(s.state) ? s.state : "absent"}`, { n, e: s.error || "" });
  if (e.phase === "failed") return t("s_failed"); if (e.phase === "held") return t("s_held"); if (e.phase === "loading") return t("s_load", { p: e.percent || 0 }); if (e.phase === "linked") return t("s_linked"); if (e.phase === "ready") return t("s_ready");
  if (p.state === "coming") return t("s_down", { p: Math.floor(100 * p.done / p.total) }); if (p.state === "error") return t("s_bad"); if (p.state === "wait") return t("s_wait"); return t(p.state === "ready" ? "s_rest" : "s_need");
}
function openPair(on) { joining = on; if (on) { draft = null; lesson = null; askedFrom = document.activeElement; } else { joined = ""; if (askedFrom && askedFrom.focus) askedFrom.focus(); } refused2 = ""; paint(); if (on) { const e = $("#pair").querySelector("input") || $("#pair").querySelector("h2"); if (e && e.focus) e.focus({ preventScroll: true }); } }
function mate() {
  const s = two(), box = $("#other"); if (flip && (!!s.on === flip.on || performance.now() - flip.at > 20000)) flip = null; const show = duoOn(), bad = !!s.near || ["away", "taken", "forgotten", "old", "clock", "refused"].includes(s.state) || (s.engine || {}).phase === "failed" || ((half() || [])[1] || {}).state === "error";
  if (box.hidden !== !show) { box.hidden = !show; document.body.classList.toggle("two", show); measure(); } box.classList.toggle("bad", bad); box.setAttribute("aria-expanded", String(joining === "pair"));
  if (show) { const b = box.querySelector("b"), i = box.querySelector("i"), say = twoSays(); if (b && b.textContent !== t("second")) b.textContent = t("second"); if (i && i.textContent !== say) i.textContent = say; }
  const bolt = $("#bolt"), gb = usable() ? s.thunderbolt : 0; bolt.hidden = !gb; if (gb) { const e = $("#bolt small"), v = gb >= 80 ? "Thunderbolt 5" : "Thunderbolt"; if (e.textContent !== v) e.textContent = v; bolt.title = `${gb} Gb/s`; }      // what the link is, as the machine tells it
  const more = $("#more"); more.hidden = !M || !(M.second || M.first_read); more.setAttribute("aria-expanded", String(joining === "more")); if (joining === "pair" && !show) joining = "more";
  document.body.classList.toggle("pairing", !!joining); const p = $("#pair"); p.hidden = !joining; if (!joining) return;
  const put = html => {
    if (html === joined) return; joined = html; const f = document.activeElement, was = f && f.closest && f.closest("#pair") ? f.dataset.k ? `[data-k="${f.dataset.k}"]` : "" : "";
    p.innerHTML = html; if (was) { const x = p.querySelector(was); if (x) x.focus(); }
  };
  if (joining === "more") return put(`<h2 tabindex="-1">${esc(t("adv"))}</h2>${M.first_read ? `<label class="sw"><span><b>${esc(t("fast_t"))}</b><i>${esc(t("fast_is"))}</i></span><input type="checkbox" role="switch" data-k="fast"${quick() ? " checked" : ""}></label>` : ""}`
    + (M.second ? `<label class="sw"><span><b>${esc(t("duo_t"))}</b><i>${esc(t("duo_is"))}</i></span><input type="checkbox" role="switch" data-k="duo"${show ? " checked" : ""}></label>` : "")
    + (show ? `<button type="button" class="ok more" data-k="pair">${esc(t(s.paired ? "second" : "join"))}</button><p class="keep">${esc(t("duo_keep"))}</p>` : "") + (refused2 ? `<p class="why" role="alert">${esc(refused2)}</p>` : "")
    + `<div class="do"><button type="button" data-k="shut">${esc(t("close"))}</button></div>`);
  const g = s.gpu || {}, r = s.ram || {}, d = s.disk || {}, h = (half() || [])[1] || {}, e = s.engine || {}, row = (k, v) => v ? `<div><dt>${esc(t(k))}</dt><dd>${esc(v)}</dd></div>` : "", why = e.phase === "failed" && e.error || h.state === "error" && h.error || "", on = usable();
  const left = h.state === "coming" && h.rate ? t("s_left", { n: num(h.rate / 1e6), m: num(Math.max(1, Math.ceil((h.total - h.done) / h.rate / 60))) }) : "";
  put(`<h2 tabindex="-1">${esc(t("second"))}</h2><p class="say${bad ? " bad" : ""}">${esc(twoSays())}</p>${left ? `<p class="left">${esc(left)}</p>` : ""}${why ? `<p class="why">${esc(why)}</p>` : ""}`
    + (on ? `<dl>${row("f_card", g.total ? t("fact", { a: num(g.used / 1024, 1), b: num(g.total / 1024), t: Math.round(g.temp || 0) }) : "")}${row("f_mem", r.total ? t("s_free", { a: num(r.free), b: num(r.total) }) : "")}${row("f_disk", d.total ? t("s_free", { a: num(d.free), b: num(d.total) }) : "")}${row("f_ms", s.ms ? t("s_ms", { n: num(s.ms, s.ms < 10 ? 1 : 0) }) : "")}</dl>` : "")
    + (s.near ? `<button type="button" class="ok more" data-k="net">${esc(t("p_net"))}</button><p class="keep">${esc(t("p_net_is"))}</p>` : "")
    + (s.state === "forgotten" ? `<button type="button" class="ok more" data-k="again">${esc(t("p_again"))}</button>` : "") + (refused2 ? `<p class="why" role="alert">${esc(refused2)}</p>` : "")
    + (!s.paired || s.near ? `${s.paired ? "" : `<p class="intro">${esc(t("p_intro"))}</p>`}<ol><li>${esc(t("p_1"))}</li><li>${esc(t("p_2"))} <a href="https://github.com/aamsellem/anaelith/blob/one/docs/thunderbolt.md" target="_blank" rel="noopener">${esc(t("p_guide"))}</a></li><li>${esc(t("p_3"))}</li></ol>` : "")
    + `<div class="do"><button type="button" data-k="shut">${esc(t("close"))}</button></div>`);
}
$("#other").onclick = () => openPair(joining === "pair" ? false : "pair");
$("#more").onclick = () => openPair(joining === "more" ? false : "more");
$("#pair").onchange = e => { const k = e.target.dataset.k; if (k === "duo") flipDuo(e.target.checked); else if (k === "fast") flipFast(e.target.checked); };
$("#pair").onclick = e => { const b = e.target.closest("button"), k = b && b.dataset.k; if (k === "shut") openPair(false); else if (k === "pair") openPair("pair"); else if (k === "again" || k === "net") Promise.resolve(src.pair(k === "net" ? { network: true } : { forget: true })).catch(x => { refused2 = x.message; paint(); }); };
$("#pair").onkeydown = e => { if (e.key === "Escape") openPair(false); };
let filled2 = 0;
function drawOther(now, dt, lit) {                   // its arena, seen from further: rings of blocks that stand up as it fills, and the beam that joins the two
  const box = $("#other"), c1 = box.hidden ? null : box.querySelector("canvas"); if (!c1 || lesson) return; const w = c1.clientWidth, h = c1.clientHeight, d = Math.min(2, devicePixelRatio || 1); if (!w || !h) return;
  if (c1.width !== Math.round(w * d) || c1.height !== Math.round(h * d)) { c1.width = Math.round(w * d); c1.height = Math.round(h * d); } const c = c1.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h);
  const s = two(), e = s.engine || {}, on = usable(), to = twoShare(), load = on && !["ready", "linked"].includes(e.phase), x = w / 2, y = h * .6, R1 = w * .46, tilt = .36, rings = 5; filled2 += (to - filled2) * (still ? 1 : 1 - Math.exp(-dt / .35));
  for (let half1 = 0; half1 < 2; half1++) for (let q = 0; q < rings; q++) {                             // the back first: the front stands before it
    const k = half1 ? q : rings - 1 - q, r = R1 * (.36 + .64 * (k + .5) / rings), n = 14 + k * 7, up1 = Math.min(1, Math.max(0, filled2 * rings - k));
    for (let i = 0; i < n; i++) { const f = i / n, a = f * Math.PI * 2 + now / 9000, sy = Math.sin(a); if (half1 ? sy < 0 : sy >= 0) continue; const stands = up1 > f || up1 >= 1, beat = e.phase === "linked" && !still ? .75 + .25 * Math.sin(now / 260 - k * 1.1) : 1, tall = stands ? (3 + 9 * seed(i * 7 + k * 31)) * beat : 1, px = x + Math.cos(a) * r, py = y + sy * r * tilt;
      c.beginPath(); c.moveTo(px, py); c.lineTo(px, py - tall); c.lineCap = "round"; c.lineWidth = 2.6; c.strokeStyle = stands ? rgba(mix(lit, [255, 255, 255], .15 + .25 * (sy + 1) / 2), load ? .72 : .92) : rgba(GREY, on ? .3 : .16); c.stroke(); }
  }
  const b = c1.getBoundingClientRect(), x0 = b.left + x, y0 = b.top + y + R1 * tilt, hold = on && ["ready", "linked"].includes(e.phase), cx = R.core.left + R.core.width / 2, cy = R.core.top + R.core.height / 2;
  if (R.core.width) for (let i = 0; i < 9; i++) {      // the cable: a sheaf of threads from its edge to the far edge of the first
    const f = i / 8 - .5, q = rimAt(cx, cy, -Math.PI / 2 + f * .5), p = [x0 + f * R1 * 1.1, y0, x0 + f * R1 * .5, y0 + (q[1] - y0) * .5, q[0] - f * 14, q[1] - (q[1] - y0) * .5, q[0], q[1]];
    if (!on) { if (i === 4) { g.setLineDash([2, 7]); strand(p, GREY, .3, 1, 1); g.setLineDash([]); } continue; } strand(p, hold ? lit : GREY, hold ? .16 + .22 * seed(i + 2) : .12, i === 4 ? 1.6 : .9, 1);
    if (e.phase === "linked" && comets.length < 200 && Math.random() < dt * ((M.live || {}).state === "generating" || ((M.live || {}).slots || {}).active ? 2.2 : .12)) comets.push({ p: Math.random() < .5 ? () => p : () => [p[6], p[7], p[4], p[5], p[2], p[3], p[0], p[1]], k: 0, v: 1.5 + Math.random(), s: 1.7 });
  }
}

/* ---- the conversation ---- */
let talk = [], ctl = null, pics = [], pulse = 0;
const md = s => {
  const out = [], code = []; s = s.replace(/```[^\n]*\n([\s\S]*?)(```|$)/g, (_, c) => { code.push(c); return `\u0000${code.length - 1}\u0000`; });
  const inl = x => esc(x).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  for (const b of s.replace(/\u0000\d+\u0000/g, "\n\n$&\n\n").split(/\n{2,}/)) {
    const c = /^\u0000(\d+)\u0000$/.exec(b.trim()), ls = b.split("\n").filter(l => l.trim()); if (!ls.length) continue;
    if (c) { out.push(`<pre><code>${esc(code[+c[1]])}</code></pre>`); continue; }
    if (ls.every(l => /^\s*[-*] /.test(l))) out.push(`<ul>${ls.map(l => `<li>${inl(l.replace(/^\s*[-*] /, ""))}</li>`).join("")}</ul>`);
    else if (ls.every(l => /^\s*\d+[.)] /.test(l))) out.push(`<ol>${ls.map(l => `<li>${inl(l.replace(/^\s*\d+[.)] /, ""))}</li>`).join("")}</ol>`);
    else out.push(`<p>${ls.map(l => /^#+ /.test(l) ? `<strong>${inl(l.replace(/^#+ /, ""))}</strong>` : inl(l)).join("<br>")}</p>`);
  }
  return out.join("");
};
function hint() {
  if (talk.length && !locked) return;
  $("#log").innerHTML = locked ? `<form class="hint" id="key"><p>${esc(t("key"))}</p><input type="password" autocomplete="off" aria-label="${esc(t("keyHint"))}" placeholder="${esc(t("keyHint"))}"><button>${esc(t("keyGo"))}</button>${refused ? `<p class="bad" role="alert">${esc(t("keyBad"))}</p>` : ""}</form>`
    : bare ? `<div class="hint">${esc(t("first"))}</div>` : `<div class="hint">${esc(t("hint"))}${["try1", "try2", "try3"].map(k => `<button type="button">${esc(t(k))}</button>`).join("")}</div>`;
  if (locked) { $("#key").onsubmit = e => { e.preventDefault(); const v = $("#key input").value.trim(); if (v) locked(v); }; $("#key input").focus(); }
}
$("#log").onclick = e => { const b = e.target.closest("div.hint button"); if (b) { $("#text").value = b.textContent; $("#ask").requestSubmit(); } };
const stick = f => { const l = $("#log"), end = l.scrollHeight - l.scrollTop - l.clientHeight < 60; f(); if (end) l.scrollTop = l.scrollHeight; };
const sendWord = () => { $("#send").textContent = t(ctl ? "stop" : "send"); };
function words() {                                  // every word of the page, in the language picked
  document.documentElement.lang = lang; document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = t(e.dataset.t); });
  $("#models").setAttribute("aria-label", t("models")); $("#lang").setAttribute("aria-label", t("lang")); $("#lang").value = lang;
  $("#text").placeholder = t("ask"); $("#text").setAttribute("aria-label", t("ask")); sendWord(); hint(); if (M) paint();
}
$("#lang").innerHTML = Object.entries(WORDS).map(([k, w]) => `<option value="${k}">${esc(w.name)}</option>`).join("");
$("#lang").onchange = e => { lang = e.target.value; mem.set("basalt-lang", lang); words(); };
words();
$("#text").oninput = e => { e.target.style.height = "auto"; e.target.style.height = `${Math.min(180, e.target.scrollHeight)}px`; };
$("#text").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!ctl) $("#ask").requestSubmit(); } };
$("#fresh").onclick = () => { if (ctl) ctl.abort(); talk = []; hint(); $("#text").focus(); };
$("#file").onchange = async e => { for (const f of e.target.files) pics.push(await new Promise(r => { const d = new FileReader(); d.onload = () => r(d.result); d.readAsDataURL(f); })); e.target.value = ""; $("#pics").innerHTML = pics.map(p => `<img src="${p}" alt="">`).join(""); };
$("#ask").onsubmit = async e => {
  e.preventDefault(); if (ctl) { ctl.abort(); return; }
  const text = $("#text").value.trim(), m = cur() || mains()[0]; if (!text && !pics.length || !m) return;
  if (!onCard(m)) choose(m);
  if (!talk.length) $("#log").innerHTML = "";
  const me = document.createElement("div"), it = document.createElement("div"); me.className = "me"; it.className = "it";
  me.innerHTML = pics.map(p => `<img src="${p}" alt="">`).join("") + esc(text);
  talk.push({ role: "user", content: pics.length ? [...pics.map(url => ({ type: "image_url", image_url: { url } })), { type: "text", text }] : text });
  pics = []; $("#pics").innerHTML = ""; $("#text").value = ""; $("#text").style.height = "";
  $("#log").append(me, it); $("#log").scrollTop = $("#log").scrollHeight;
  ctl = new AbortController(); sendWord(); const t0 = performance.now(); let a = "", th = "", first = 0, tm = null, queued = false, open = false;
  const draw = () => { queued = false; stick(() => { const d = it.querySelector("details"); if (d) open = d.open; it.innerHTML = (th ? `<details${open ? " open" : ""}><summary>${esc(t("think"))}</summary><div>${esc(th)}</div></details>` : "") + md(a); }); };
  try {
    await src.say({ model: nameFor(m), messages: talk }, (c, r, x) => { if ((c || r) && !first) first = performance.now(); a += c; th += r; if (x) tm = x; pulse += c || r ? 1 : 0; if (!queued) { queued = true; requestAnimationFrame(draw); } }, ctl.signal);
  } catch (err) { if (err.name !== "AbortError") { draw(); it.insertAdjacentHTML("beforeend", `<p class="bad">${esc(t("fail", { e: err.message }))}</p>`); } }
  draw(); if (a) talk.push({ role: "assistant", content: a });
  if (tm && tm.predicted_per_second) stick(() => it.insertAdjacentHTML("beforeend", `<p class="end">${esc(t("end", { r: num(tm.predicted_per_second), s: num((first - t0) / 1000, 1) }))}</p>`));
  ctl = null; sendWord();
};

/* ---- the scene ---- */
const cv = $("#scene"), g = cv.getContext("2d"); let W = 0, H = 0, R = {}, heat = hot ? 1 : 0, born = performance.now(), shown = 0;
const core = window.HomeCore ? window.HomeCore($("#core")) : null;     // the card's memory in 3D (web/home-core.js); without WebGL 2, a ring of ticks
const COOL = [127, 227, 230], DEEP = [58, 128, 168], EMBER = [255, 138, 60], ROSE = [206, 44, 92], GREY = [170, 200, 205];
const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k), rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`, ease = k => 1 - Math.pow(1 - Math.min(1, Math.max(0, k)), 3);
function measure() {
  edges();
  const d = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight; cv.width = W * d; cv.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
  R = { core: $(".core").getBoundingClientRect(), speed: $("#speed").getBoundingClientRect(), chat: $(document.body.classList.contains("pairing") && !$("#pair").hidden ? "#pair" : "#chat").getBoundingClientRect(), slabs: [] };
  const c = $("#card").getBoundingClientRect(), k = R.core; const wide = document.body.classList.contains("tuning") ? 1.33 : 1; R.rim = core ? Math.min((c.width / 2 - 8) / wide, (k.top + k.height / 2 - c.top + (document.body.classList.contains("two") ? -58 : 22)) / .82, ($("#now").getBoundingClientRect().top - k.top - k.height / 2 - 14) / .714 / wide, 340) : 86;
  if (core) $(".core").style.setProperty("--mark", `${Math.round(Math.min(124, Math.max(48, R.rim * .365)))}px`);
  if (core) { $("#tune").style.setProperty("--cx", `${k.left + k.width / 2}px`); $("#tune").style.setProperty("--cy", `${k.top + k.height / 2}px`); $("#tune").style.setProperty("--rim", `${Math.round(R.rim)}px`); }
  if (core) core.place(k.left + k.width / 2, k.top + k.height / 2, k.width ? R.rim : 0);
}
addEventListener("resize", measure);
const at = (p, k) => { const u = 1 - k; return [u * u * u * p[0] + 3 * u * u * k * p[2] + 3 * u * k * k * p[4] + k * k * k * p[6], u * u * u * p[1] + 3 * u * u * k * p[3] + 3 * u * k * k * p[5] + k * k * k * p[7]]; };
const comets = [];                                  // light on the fibres: { path(): curve, k: 0..1, v, c, s }
const seed = i => { const x = Math.sin(i * 127.1) * 43758.5453; return x - Math.floor(x); };
function fan(x0, y0, x1, y1, i, now) {               // fibre i of a bundle, from (x0, y0) to (x1, y1): it leaves and lands level
  const w = Math.sin(now / 2600 + i * .55) * 5, b = (x1 - x0) * (.42 + seed(i) * .14); return [x0, y0, x0 + b, y0 + w, x1 - b, y1 - w * .4, x1, y1];
}
const rimAt = (cx, cy, a) => { if (!core) return [cx + Math.cos(a) * 86, cy + Math.sin(a) * 8]; const e = core.edge(a); return [cx + e[0] * R.rim, cy + e[1] * R.rim]; };       // where a fibre meets the arena's edge
const lands = [];                                   // light that has just reached the arena: { x, y, at }
function strand(p, c, a, w, grow) {
  g.beginPath(); g.moveTo(p[0], p[1]);
  if (grow >= 1) g.bezierCurveTo(p[2], p[3], p[4], p[5], p[6], p[7]); else for (let k = .04; k <= grow; k += .04) { const q = at(p, k); g.lineTo(q[0], q[1]); }
  g.strokeStyle = rgba(c, a); g.lineWidth = w; g.stroke();
}
function lip(a0, a1, cx, cy, c, a) {                // the stretch of the edge a bundle meets, lit, fading out at both ends
  if (!core) return; const n = 22; g.lineCap = "round";
  for (let i = 0; i < n; i++) { const p = rimAt(cx, cy, a0 + (a1 - a0) * i / n), q = rimAt(cx, cy, a0 + (a1 - a0) * (i + 1) / n), k = Math.sin(Math.PI * (i + .5) / n); for (const [w, b] of [[5, .16], [1.4, .8]]) { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.strokeStyle = rgba(c, a * b * k); g.lineWidth = w; g.stroke(); } }
}
let last = 0, slabAt = 0;
function frame(now) {
  requestAnimationFrame(frame);
  if (document.hidden || !still && now - last < 6) return;
  if (still && now - last < 1000) return;
  const dt = Math.min(.05, (now - last) / 1000); last = now;
  if (now - slabAt > 200) { slabAt = now; measureSlabs(); }
  heat += ((document.body.classList.contains("hot") ? 1 : 0) - heat) * Math.min(1, dt * 3.2);
  g.clearRect(0, 0, W, H); const grow = still ? 1 : ease((now - born) / 1900), lit = mix(COOL, EMBER, heat), low = mix(DEEP, ROSE, heat), L = M && M.live || {};
  const cx = R.core.left + R.core.width / 2, cy = R.core.top + R.core.height / 2, now1 = mains().find(onCard), busy = L.state === "generating" || L.slots && L.slots.active > 0;
  g.globalCompositeOperation = "lighter"; drawOther(now, dt, lit); g.globalCompositeOperation = "source-over";
  if (R.core.width) {
    const reads = mains().some(loading), share = L.load && Number.isFinite(L.load.percent) ? Math.min(.99, L.load.percent / 100) : 0;   // before the first figure, the model that leaves empties the arena
    if (core) core.frame(now, dt, { fill: draft && planned() ? planned().fill : reads ? share : now1 ? 1 : 0, part: draft && planned() ? planned().part : null, on: !!now1, busy, loading: reads, hot: document.body.classList.contains("hot"), speed: speedNow(), still, grow });
    g.globalCompositeOperation = "lighter";
    /* models to the card */
    const BACK = -.24, FRONT = .84, part = (FRONT - BACK) / Math.max(1, R.slabs.length);      // the edge that faces a side, clear of the blocks at the back; the models share it
    for (const [k, s] of R.slabs.entries()) {
      const m = mains().find(x => x.id === s.id); if (!m || lesson) continue;
      const on = onCard(m), ld = loading(m), parked = !on && (m.parked_mib != null || m.asleep), n = on || ld ? 22 : parked ? 9 : 5, c = on || ld ? lit : GREY, a = on ? .27 : ld ? .2 : parked ? .13 : .07;
      const curve = i => { const f = (i + .5) / n, e = rimAt(cx, cy, Math.PI - BACK - part * (k + .06 + f * .88)); return fan(s.x, s.y + (f - .5) * s.h * .5, e[0], e[1], i, last); };
      if (on || ld) lip(Math.PI - BACK - part * k, Math.PI - BACK - part * (k + 1), cx, cy, lit, (ld ? .95 : .5) * grow);
      for (let i = 0; i < n; i++) strand(curve(i), on && i % 3 === 0 ? low : c, a * (.45 + seed(i + 3) * .8), i % 5 ? .8 : 1.3, grow);
      if (ld && Math.random() < dt * 24) { const i = Math.random() * n | 0; comets.push({ p: () => curve(i), in: true, k: 0, v: .75 + Math.random() * .5, s: 2.1 }); }
      else if (on && !busy && Math.random() < dt * .8) { const i = Math.random() * n | 0; comets.push({ p: () => curve(i), in: true, k: 0, v: .28, s: 1.3 }); }
    }
    /* the card to the conversation */
    const y1 = R.chat.top + R.chat.height * .46, sp = R.chat.height * .78, nf = 26, out = i => { const f = i / (nf - 1) - .5, e = rimAt(cx, cy, BACK + (f + .5) * (FRONT - BACK)); return fan(e[0], e[1], R.chat.left, y1 + f * sp, i, last); };
    if (now1 && !draft) lip(BACK, FRONT, cx, cy, lit, (busy ? .8 : .28) * grow);
    for (let i = 0; !draft && i < nf; i++) strand(out(i), i % 4 ? lit : low, (now1 ? busy ? .24 : .1 : .04) * (.4 + seed(i + 40)), i % 6 ? .8 : 1.3, grow);
    let due = Math.min(3, pulse); pulse = 0; if (busy && !due && Math.random() < dt * 14) due = 1; if (draft) due = 0;
    for (; due > 0 && comets.length < 220; due--) { const i = Math.random() * nf | 0; comets.push({ p: () => out(i), k: 0, v: .9 + Math.random() * .6, w: Math.random() < .4, s: 2 }); }
    for (let q = comets.length - 1; q >= 0; q--) {
      const o = comets[q]; o.k += dt * o.v; if (o.k >= 1) { if (o.in) { const e = o.p(); lands.push({ x: e[6], y: e[7], at: now, s: o.s }); } comets.splice(q, 1); continue; }
      const p = o.p(), c = o.w ? [255, 246, 232] : lit; g.lineCap = "round";
      for (let j = 0; j < 7; j++) { const a = at(p, Math.max(0, o.k - j * .013)), b = at(p, Math.max(0, o.k - (j + 1) * .013)); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.strokeStyle = rgba(c, .75 * (1 - j / 7)); g.lineWidth = o.s * (1 - j / 9); g.stroke(); }
      const h = at(p, o.k), gl = g.createRadialGradient(h[0], h[1], 0, h[0], h[1], o.s * 5); gl.addColorStop(0, rgba(c, .6)); gl.addColorStop(1, rgba(c, 0)); g.fillStyle = gl; g.beginPath(); g.arc(h[0], h[1], o.s * 5, 0, 7); g.fill();
    }
    for (let q = lands.length - 1; q >= 0; q--) {      // a light that arrives spreads on the edge for a moment
      const o = lands[q], k = (now - o.at) / 420; if (k >= 1) { lands.splice(q, 1); continue; }
      const rr = o.s * (5 + 9 * k), gl = g.createRadialGradient(0, 0, 0, 0, 0, rr); gl.addColorStop(0, rgba(lit, .7 * (1 - k) * (1 - k))); gl.addColorStop(1, rgba(lit, 0)); g.save(); g.translate(o.x, o.y); g.scale(1, .7); g.fillStyle = gl; g.beginPath(); g.arc(0, 0, rr, 0, 7); g.fill(); g.restore();
    }
    if (!core) ring(cx, cy, now, lit); if (!draft) ribbon(now, dt, lit, low, grow);
    crown(now, dt, lit);
    g.globalCompositeOperation = "source-over";
  }
  instruments(now, dt, lit); scene(now, dt, lit);
}
let used = 0;
function ring(cx, cy, now, lit) {                    // how full the card's memory is
  const gp = M && M.hardware && (M.hardware.gpus || [])[0]; used += ((gp ? gp.mem_used / gp.mem_total : 0) - used) * .06;
  const r = 74, n = 72; for (let i = 0; i < n; i++) { const a = -Math.PI / 2 + i / n * Math.PI * 2, f = i / n < used, r1 = r + (f ? 8 : 5); g.beginPath(); g.moveTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r); g.lineTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1); g.strokeStyle = f ? rgba(lit, .85) : rgba(GREY, .2); g.lineWidth = f ? 1.6 : 1; g.stroke(); }
}
/* The ribbon's speed: a line of its own, RATE points a second on the page's clock, so it glides whatever the rhythm of the server's messages. Two soft
   steps in a row follow the speed the engine says, so a rise or a fall has no corner; it is drawn two points late, where both neighbours are known. */
const N = 120, RATE = 5, STEP = 1000 / RATE, LEN = N * RATE + 4, SOFT = 1 - Math.exp(-1 / RATE / .9); let flow = null, laid = 0, f1 = 0, f2 = 0, top0 = 130, top1 = 130;
const follow = v => { f1 += (v - f1) * SOFT; return f2 += (f1 - f2) * SOFT; }, speedNow = () => M && M.live && M.live.tok_s || 0;
function lay(now) {
  if (!flow || now - laid > 2500) {                  // the first time, or back from a hidden tab: the server's two minutes
    if (!M) return;
    const h = M.history && M.history.tok_s || [], had = k => h[k] || 0; flow = new Float32Array(LEN); f1 = f2 = had(h.length - 1 - N);
    for (let i = 0; i < LEN; i++) { const k = Math.max(0, h.length - 1 - (LEN - 1 - i) / RATE), a = Math.floor(k); flow[i] = follow(had(a) + (had(a + 1) - had(a)) * (k - a)); }
    laid = now; top0 = top1 = peak(); return;
  }
  for (; now - laid >= STEP; laid += STEP) { flow.copyWithin(0, 1); flow[LEN - 1] = follow(speedNow()); }
}
const peak = () => { let m = Math.max(120, speedNow()); for (const v of flow) if (v > m) m = v; return m * 1.08; };
function flowAt(x, now) {                            // the speed at x (0: two minutes ago, 1: now); it spreads as it ages, so a rise or a fall rounds off
  const age = (1 - x) * N, f = LEN - 3 - age * RATE + (now - laid) / STEP, wide = (.25 + 2.5 * (1 - Math.exp(-age / 5))) * RATE; let sum = 0, all = 0;
  for (let j = Math.max(0, Math.ceil(f - 2.6 * wide)), end = Math.min(LEN - 1, f + 2.6 * wide); j <= end; j++) { const d = (j - f) / wide, q = d * d / 6.76, k = (1 - q) * (1 - q) * Math.exp(-d * d / 2); sum += flow[j] * k; all += k; }
  return all ? sum / all : 0;
}
function ribbon(now, dt, lit, low, grow) {           // the speed of the last two minutes, as a skein of threads that opens with it
  lay(now); if (!flow) return;
  const ease1 = 1 - Math.exp(-dt / .7); top0 += (peak() - top0) * ease1; top1 += (top0 - top1) * ease1;
  const x0 = R.speed.left, w = R.speed.width, mid = R.speed.top + 134, amp = 68, K = 44, slide = now / 1000 * w / N, val = x => flowAt(x, now) / top1;
  g.beginPath(); g.moveTo(x0, mid); g.lineTo(x0 + w * grow, mid); g.strokeStyle = rgba(GREY, .14); g.lineWidth = 1; g.stroke();
  // the threads' points ride along with the line instead of standing still under it: a steep rise keeps its shape as it glides
  const steps = Math.max(100, w / 5 | 0), dx = w / steps, off = slide % dx, xs = []; for (let s = 0; s <= steps + 1; s++) xs.push(Math.min(w, Math.max(0, s * dx - off)));
  const env = xs.map(x => val(x / w)), last1 = steps + 1;
  const wave = (s, f, k) => {                        // thread f (-.5 to .5) at step s: folds that cross each other, as wide as the speed
    const u = (xs[s] + slide) / 118, e = env[s];
    return mid - e * amp * (.3 * Math.sin(u * 1.15 + .8) + f * 1.5 * (.35 + .65 * Math.sin(u * 1.7 + 2 + f * 1.3)) + .24 * Math.sin(u * 3.3 + f * 5.5 + now / 2600) + .1 * Math.sin(u * 7.1 + k * .4)) - 9 * f * (.55 + .45 * Math.sin(u * .8 + now / 3100)) - 2.6 * Math.sin(u * 1.4 + f * 4 + now / 1700);
  };
  for (let k = -5; k < K; k++) {                     // five broad faint threads first: the haze around the others
    const haze = k < 0, f = haze ? (k + 3) / 5 : k / (K - 1) - .5, gr = g.createLinearGradient(x0, 0, x0 + w, 0), c = haze ? low : mix(low, lit, .4 + .6 * seed(k + 9)), a = haze ? .07 : .05 + .22 * seed(k);
    gr.addColorStop(0, rgba(c, 0)); gr.addColorStop(.14, rgba(c, a * .55)); gr.addColorStop(.82, rgba(c, a)); gr.addColorStop(1, rgba(mix(c, [255, 255, 255], haze ? 0 : .3), a * 1.8)); g.strokeStyle = gr; g.lineWidth = haze ? 13 : k % 8 ? .8 : 1.6; g.beginPath();
    for (let s = 0; s <= last1 * grow; s++) { const y = wave(s, f, k); s ? g.lineTo(x0 + xs[s], y) : g.moveTo(x0, y); }
    g.stroke();
  }
  const e = env[last1]; shown += (speedNow() - shown) * Math.min(1, dt * 5); const s = String(Math.round(shown)); if ($("#tps").textContent !== s) $("#tps").textContent = s;
  const gl = g.createRadialGradient(0, 0, 0, 0, 0, 1), hy = mid - e * amp * .3 * Math.sin((w + slide) / 118 * 1.15 + .8); gl.addColorStop(0, rgba(lit, .1 + e * .6)); gl.addColorStop(.35, rgba(lit, .03 + e * .2)); gl.addColorStop(1, rgba(lit, 0));
  g.save(); g.translate(x0 + w - 6, hy); g.scale(18 + e * 120, 10 + e * 44); g.fillStyle = gl; g.beginPath(); g.arc(0, 0, 1, 0, 7); g.fill(); g.restore();
  const ol = $("#marks"), keep = marks.filter(m => now - m.at < N * 1000 - 4000); marks.splice(0, marks.length, ...keep);
  while (ol.children.length > keep.length) ol.firstChild.remove(); while (ol.children.length < keep.length) ol.append(document.createElement("li"));
  for (let i = keep.length - 1, free = Infinity; i >= 0; i--) {      // newest first: an older one gives way where the two would overlap
    const m = keep[i], li = ol.children[i], x = 1 - (now - m.at) / (N * 1000); if (li.textContent !== m.text) li.textContent = m.text;
    const hw = li.offsetWidth / 2, at = Math.min(w - hw, Math.max(hw, x * w)), fits = at + hw < free - 12; if (fits) free = at - hw;
    li.style.left = `${at}px`; li.style.opacity = fits ? Math.min(1, x * 6, (1 - x) * 14) : 0;
  }
}
function measureSlabs() { const box = $("#models").getBoundingClientRect(); R.slabs = [...document.querySelectorAll(".slab[data-m]")].map(e => { const b = e.getBoundingClientRect(); return { id: e.dataset.m, x: b.right, y: b.top + b.height / 2, h: b.height }; }).filter(s => s.y > box.top && s.y < box.bottom); const c = $(".core").getBoundingClientRect(); if (c.top !== R.core.top || c.left !== R.core.left) measure(); }
addEventListener("load", measure); measure(); requestAnimationFrame(frame); src.start();
})();
